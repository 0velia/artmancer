//! MiniMax-H3 audio VAE decoder.
//!
//! Follows the decoder of diffusers' `AutoencoderKLMiniMaxH3Audio` (Apache-2.0, Copyright 2025
//! The MiniMax authors and The HuggingFace Team): a BigVGAN waveform decoder with SnakeBeta
//! activations, anti-aliased activation wrappers (Kaiser-window up/downsampling) and AMP
//! residual blocks. `[32, T]` latents at 40 Hz become mono 32 kHz waveforms (800 samples per
//! latent frame); stereo is two latents decoded separately and interleaved.

use std::path::Path;

use candle_core::{DType, Device, Module, Result, Tensor};
use candle_nn::conv::{Conv1d, Conv1dConfig, ConvTranspose1d, ConvTranspose1dConfig};
use krea2::weights::Weights;

pub const SAMPLE_RATE: u32 = 32_000;
pub const HOP: usize = 800;
const LATENTS: usize = 32;
const UPSAMPLE_RATES: [usize; 7] = [5, 5, 2, 2, 2, 2, 2];
const UPSAMPLE_KERNELS: [usize; 7] = [9, 9, 4, 4, 4, 4, 4];
const RESBLOCK_KERNELS: [usize; 3] = [3, 7, 11];
const DILATIONS: [usize; 3] = [1, 3, 5];
const ACTIVATION_RATIO: usize = 2;
const ACTIVATION_KERNEL: usize = 12;

fn conv1d(w: &mut Weights, name: &str, device: &Device, padding: usize, dilation: usize) -> Result<Conv1d> {
    let weight = w.take(&format!("{name}.weight"), DType::F32)?.to_device(device)?;
    let bias = w.take(&format!("{name}.bias"), DType::F32)?.to_device(device)?;
    Ok(Conv1d::new(weight, Some(bias), Conv1dConfig { padding, stride: 1, dilation, groups: 1, ..Default::default() }))
}

/// Concatenate `pad` copies of the edge along the last axis.
fn replicate_pad(x: &Tensor, left: usize, right: usize) -> Result<Tensor> {
    let (_, _, len) = x.dims3()?;
    let mut parts = Vec::with_capacity(3);
    if left > 0 {
        parts.push(x.narrow(2, 0, 1)?.repeat((1, 1, left))?);
    }
    parts.push(x.clone());
    if right > 0 {
        parts.push(x.narrow(2, len - 1, 1)?.repeat((1, 1, right))?);
    }
    Tensor::cat(&parts, 2)
}

/// `x + (exp(beta) + 1e-9)^-1 * sin(exp(alpha) * x)^2`, with `alpha` and `beta` per channel.
fn snake_beta(x: &Tensor, alpha: &Tensor, beta: &Tensor) -> Result<Tensor> {
    let c = x.dim(1)?;
    let a = alpha.exp()?.reshape((1, c, 1))?;
    let b = (beta.exp()?.reshape((1, c, 1))? + 1e-9)?;
    let y = a.broadcast_mul(x)?.sin()?.sqr()?;
    x + y.broadcast_div(&b)?
}

/// The depths of one BigVGAN anti-aliased activation: upsample, SnakeBeta, downsample.
struct AntiAliased {
    alpha: Tensor,
    beta: Tensor,
    up_filter: Tensor,
    down_filter: Tensor,
}

impl AntiAliased {
    fn load(w: &mut Weights, name: &str, device: &Device) -> Result<Self> {
        Ok(Self {
            alpha: w.take(&format!("{name}.act.alpha"), DType::F32)?.to_device(device)?,
            beta: w.take(&format!("{name}.act.beta"), DType::F32)?.to_device(device)?,
            up_filter: w.take(&format!("{name}.upsample.filter"), DType::F32)?.to_device(device)?,
            down_filter: w.take(&format!("{name}.downsample.lowpass.filter"), DType::F32)?.to_device(device)?,
        })
    }

    fn upsample(&self, x: &Tensor) -> Result<Tensor> {
        let ratio = ACTIVATION_RATIO;
        let k = ACTIVATION_KERNEL;
        let pad = k / ratio - 1;
        let pad_left = pad * ratio + (k - ratio) / 2;
        let pad_right = pad * ratio + (k - ratio + 1) / 2;
        let c = x.dim(1)?;
        let x = replicate_pad(x, pad, pad)?;
        let w = self.up_filter.broadcast_as((c, 1, k))?.contiguous()?;
        let y = x.conv_transpose1d(&w, 0, 0, ratio, 1, c)?;
        let y = (&y * ratio as f64)?;
        let keep = y.dim(2)? - pad_left - pad_right;
        y.narrow(2, pad_left, keep)?.contiguous()
    }

    fn downsample(&self, x: &Tensor) -> Result<Tensor> {
        let ratio = ACTIVATION_RATIO;
        let k = ACTIVATION_KERNEL;
        let even = k % 2 == 0;
        let pad_left = k / 2 - usize::from(even);
        let pad_right = k / 2;
        let c = x.dim(1)?;
        let x = replicate_pad(x, pad_left, pad_right)?;
        let w = self.down_filter.broadcast_as((c, 1, k))?.contiguous()?;
        x.conv1d(&w, 0, ratio, 1, c)
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let y = self.upsample(x)?;
        let y = snake_beta(&y, &self.alpha, &self.beta)?;
        self.downsample(&y)
    }
}

/// One dilated `(conv, conv)` pair with anti-aliased SnakeBeta before each.
struct AmpConv {
    conv1: Conv1d,
    conv2: Conv1d,
    act1: AntiAliased,
    act2: AntiAliased,
}

/// The three parallel AMP blocks (`kernels` 3, 7, 11) of one upsampling stage.
struct AmpBlock {
    convs: Vec<AmpConv>,
}

impl AmpBlock {
    fn load(w: &mut Weights, name: &str, kernel: usize, device: &Device) -> Result<Self> {
        let mut convs = Vec::with_capacity(DILATIONS.len());
        for d in 0..DILATIONS.len() {
            let conv1 = conv1d(w, &format!("{name}.convs1.{d}"), device, DILATIONS[d] * (kernel - 1) / 2, DILATIONS[d])?;
            let conv2 = conv1d(w, &format!("{name}.convs2.{d}"), device, (kernel - 1) / 2, 1)?;
            let act1 = AntiAliased::load(w, &format!("{name}.activations.{}", 2 * d), device)?;
            let act2 = AntiAliased::load(w, &format!("{name}.activations.{}", 2 * d + 1), device)?;
            convs.push(AmpConv { conv1, conv2, act1, act2 });
        }
        Ok(Self { convs })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mut h = x.clone();
        for c in &self.convs {
            let r = c.conv1.forward(&c.act1.forward(&h)?)?;
            let r = c.conv2.forward(&c.act2.forward(&r)?)?;
            h = (&h + r)?;
        }
        Ok(h)
    }
}

pub struct AudioVae {
    device: Device,
    mean: Tensor,
    std: Tensor,
    dec_in_proj: Conv1d,
    conv_pre: Conv1d,
    ups: Vec<ConvTranspose1d>,
    /// For each upsample stage, its three AMP blocks.
    stages: Vec<Vec<AmpBlock>>,
    activation_post: AntiAliased,
    conv_post: Conv1d,
}

impl AudioVae {
    pub fn load(file: &Path, device: &Device) -> Result<Self> {
        let mut w = Weights::open(&[file])?;
        let mean = w.take("latents_mean", DType::F32)?.to_device(device)?;
        let std = w.take("latents_std", DType::F32)?.to_device(device)?;
        let dec_in_proj = conv1d(&mut w, "dec_in_proj", device, 0, 1)?;
        let conv_pre = conv1d(&mut w, "decoder.conv_pre", device, 3, 1)?;
        let mut ups = Vec::with_capacity(UPSAMPLE_RATES.len());
        let mut stages = Vec::with_capacity(UPSAMPLE_RATES.len());
        let mut next_block = 0usize;
        for (i, (&rate, &kernel)) in UPSAMPLE_RATES.iter().zip(&UPSAMPLE_KERNELS).enumerate() {
            let weight = w.take(&format!("decoder.ups.{i}.0.weight"), DType::F32)?.to_device(device)?;
            let bias = w.take(&format!("decoder.ups.{i}.0.bias"), DType::F32)?.to_device(device)?;
            let config = ConvTranspose1dConfig {
                padding: (kernel - rate) / 2,
                output_padding: 0,
                stride: rate,
                dilation: 1,
                groups: 1,
            };
            ups.push(ConvTranspose1d::new(weight, Some(bias), config));
            let mut blocks = Vec::with_capacity(RESBLOCK_KERNELS.len());
            for kernel in RESBLOCK_KERNELS {
                let name = format!("decoder.resblocks.{next_block}");
                next_block += 1;
                blocks.push(AmpBlock::load(&mut w, &name, kernel, device)?);
            }
            stages.push(blocks);
        }
        let activation_post = AntiAliased::load(&mut w, "decoder.activation_post", device)?;
        let post_weight = w.take("decoder.conv_post.weight", DType::F32)?.to_device(device)?;
        let conv_post = Conv1d::new(post_weight, None, Conv1dConfig { padding: 3, ..Default::default() });
        Ok(Self { device: device.clone(), mean, std, dec_in_proj, conv_pre, ups, stages, activation_post, conv_post })
    }

    fn decoder(&self, latents: &Tensor) -> Result<Tensor> {
        let mut x = self.conv_pre.forward(&self.dec_in_proj.forward(latents)?)?;
        for (i, blocks) in self.stages.iter().enumerate() {
            x = self.ups[i].forward(&x)?;
            let mut sum: Option<Tensor> = None;
            for block in blocks {
                let y = block.forward(&x)?;
                sum = Some(match sum {
                    Some(s) => (&s + y)?,
                    None => y,
                });
            }
            x = (sum.expect("three blocks") / blocks.len() as f64)?;
        }
        let x = self.activation_post.forward(&x)?;
        let x = self.conv_post.forward(&x)?;
        x.clamp(-1f32, 1f32)
    }

    /// `[1, 32, T]` normalised latents -> `[1, 1, T * 800]` waveform in `[-1, 1]`.
    fn decode_mono(&self, latents: &Tensor) -> Result<Tensor> {
        let std = self.std.reshape((1, LATENTS, 1))?;
        let mean = self.mean.reshape((1, LATENTS, 1))?;
        let z = latents.to_dtype(DType::F32)?.to_device(&self.device)?;
        let z = z.broadcast_mul(&std)?.broadcast_add(&mean)?;
        self.decoder(&z)
    }

    /// `[1, 32, 2, T]` normalised latents -> interleaved stereo 16-bit samples at 32 kHz.
    pub fn decode(&self, latents: &Tensor) -> Result<Vec<i16>> {
        let (_, c, channels, t) = latents.dims4()?;
        if c != LATENTS {
            candle_core::bail!("audio latents have {c} channels, not {LATENTS}")
        }
        let mut decoded = Vec::with_capacity(channels);
        for ch in 0..channels {
            let mono = latents.narrow(2, ch, 1)?.squeeze(2)?;
            let wave = self.decode_mono(&mono)?.squeeze(0)?.squeeze(0)?.to_device(&Device::Cpu)?.to_vec1::<f32>()?;
            decoded.push(wave);
        }
        let frames = decoded.first().map_or(0, Vec::len);
        let mut out = Vec::with_capacity(frames * channels);
        for i in 0..frames {
            for ch in &decoded {
                let s = ch[i].clamp(-1.0, 1.0);
                out.push((s * 32767.0).round() as i16);
            }
        }
        let _ = t;
        Ok(out)
    }
}

/// Frames of audio a latent length makes, in samples per channel.
pub fn samples_for(latent_frames: usize) -> usize {
    latent_frames * HOP
}
