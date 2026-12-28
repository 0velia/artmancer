//! The MiniMax-H3 denoiser for text-to-video.
//!
//! The structure follows the diffusers `MiniMaxH3Transformer3DModel` (Apache-2.0, Copyright 2025
//! The MiniMax Team and The HuggingFace Team): one packed sequence of text, audio and video rows,
//! full self-attention over it, AdaLN modulation chosen per row by (timestep, modality), and one
//! output head per modality. The weights are the pruned INT8 ConvRot checkpoint. Its tensor names
//! and its time-conditioning table differ from diffusers, so the loader maps them onto this
//! structure and keeps the table as stored.

use std::path::Path;

use candle_core::{DType, Device, Module, Result, Tensor, D};
use krea2::attention::attention;
use krea2::laps::note;
use krea2::linear::Linear;
use krea2::stack::{self, Stack};
use krea2::weights::Weights;

pub const LAYERS: usize = 50;
pub const LATENTS: usize = 24;
pub const AUDIO_LATENTS: usize = 32;
const HIDDEN: usize = 5376;
const REFINER_LAYERS: usize = 2;
const HEADS: usize = 56;
const HEAD_DIM: usize = 128;
const ROTARY_PAIRS: usize = 48;
const CURVE_DIM: usize = 8;
const CURVE_GRID: usize = 1025;
const EPS: f64 = 1e-5;
const MAX_SCORES: usize = 1 << 27;
const PATCH: usize = 2;
/// Modulation rows per time index: video or vision text, word text, audio.
const MODALITIES: usize = 3;
const TIME_VIDEO: usize = 0;
const TIME_AUDIO: usize = 1;
const TAG_WORD: usize = 1;
const TAG_AUDIO: usize = 2;
/// Pixel frames per latent token along time: the first token covers one, the rest four, in
/// units of 5/3 of a frame.
const FRAME_RESCALE: f64 = 5.0 / 3.0;
const FRAME_PER_TOKEN: [f64; 5] = [1.0, 4.0, 4.0, 4.0, 4.0];

fn rms(x: &Tensor, scale: &Tensor) -> Result<Tensor> {
    let t = x.to_dtype(DType::F32)?;
    let r = (t.sqr()?.mean_keepdim(D::Minus1)? + EPS)?.sqrt()?;
    t.broadcast_div(&r)?.broadcast_mul(scale)?.to_dtype(x.dtype())
}

#[derive(Clone)]
struct Rms {
    scale: Tensor,
}

impl Rms {
    fn load(w: &mut Weights, name: &str, device: &Device) -> Result<Self> {
        Ok(Self { scale: w.take(&format!("{name}.weight"), DType::F32)?.to_device(device)? })
    }

    fn apply(&self, x: &Tensor) -> Result<Tensor> {
        rms(x, &self.scale)
    }
}

/// The AdaLN projection of one block: the 8-value time features to `parts` vectors for each
/// `(time, modality)` row.
#[derive(Clone)]
struct Adaln {
    weight: Tensor,
    bias: Tensor,
    parts: usize,
    modalities: usize,
}

impl Adaln {
    fn load(w: &mut Weights, name: &str, parts: usize, modalities: usize, device: &Device) -> Result<Self> {
        Ok(Self {
            weight: w.take(&format!("{name}.weight"), DType::F32)?.to_device(device)?,
            bias: w.take(&format!("{name}.bias"), DType::F32)?.to_device(device)?,
            parts,
            modalities,
        })
    }

    /// `time`: `[times, 8]` -> `parts` tensors of `[times * modalities, HIDDEN]`.
    fn forward(&self, time: &Tensor) -> Result<Vec<Tensor>> {
        let n = time.dim(0)?;
        let y = time.matmul(&self.weight.t()?)?.broadcast_add(&self.bias)?;
        y.reshape((n * self.modalities, self.parts * HIDDEN))?.chunk(self.parts, D::Minus1)
    }
}

/// The checkpoint's time-conditioning table, read as a piecewise-linear curve over `[0, 1]`.
struct TimeCurve {
    table: Vec<f32>,
}

impl TimeCurve {
    fn load(w: &mut Weights) -> Result<Self> {
        let t = w.take("adaln_t_table", DType::F32)?;
        let (grid, dim) = t.dims2()?;
        if grid != CURVE_GRID || dim != CURVE_DIM {
            candle_core::bail!("adaln_t_table is {grid} x {dim}, not {CURVE_GRID} x {CURVE_DIM}")
        }
        Ok(Self { table: t.flatten_all()?.to_vec1::<f32>()? })
    }

    /// `[n, 8]` features for the given times, clamped to `[0, 1]`.
    fn at(&self, times: &[f32], device: &Device) -> Result<Tensor> {
        let last = CURVE_GRID - 1;
        let mut out = Vec::with_capacity(times.len() * CURVE_DIM);
        for &t in times {
            let pos = t.clamp(0.0, 1.0) * last as f32;
            let i0 = (pos.floor() as usize).min(last - 1);
            let frac = pos - i0 as f32;
            for k in 0..CURVE_DIM {
                let a = self.table[i0 * CURVE_DIM + k];
                let b = self.table[(i0 + 1) * CURVE_DIM + k];
                out.push(a + (b - a) * frac);
            }
        }
        Tensor::from_vec(out, (times.len(), CURVE_DIM), device)
    }
}

/// Rotary angles for the three position axes, 16 frequencies each. Every pair of channels
/// `(i, i + 48)` of the first 96 channels of a head is turned by the angle for row `i`.
struct Rope {
    cos: Tensor,
    sin: Tensor,
}

impl Rope {
    fn new(positions: &[[f64; 3]], inv_freq: &[f32], device: &Device) -> Result<Self> {
        let n = positions.len();
        let mut cos = Vec::with_capacity(n * ROTARY_PAIRS);
        let mut sin = Vec::with_capacity(n * ROTARY_PAIRS);
        for p in positions {
            for &axis in p {
                for &f in inv_freq {
                    let a = axis as f32 * f;
                    cos.push(a.cos());
                    sin.push(a.sin());
                }
            }
        }
        Ok(Self {
            cos: Tensor::from_vec(cos, (n, ROTARY_PAIRS), device)?,
            sin: Tensor::from_vec(sin, (n, ROTARY_PAIRS), device)?,
        })
    }

    /// `x`: `[1, heads, S, HEAD_DIM]`.
    fn apply(&self, x: &Tensor) -> Result<Tensor> {
        let dt = x.dtype();
        let x = x.to_dtype(DType::F32)?;
        let a = x.narrow(3, 0, ROTARY_PAIRS)?;
        let b = x.narrow(3, ROTARY_PAIRS, ROTARY_PAIRS)?;
        let rot_a = (a.broadcast_mul(&self.cos)? - b.broadcast_mul(&self.sin)?)?;
        let rot_b = (b.broadcast_mul(&self.cos)? + a.broadcast_mul(&self.sin)?)?;
        let rest = x.narrow(3, 2 * ROTARY_PAIRS, HEAD_DIM - 2 * ROTARY_PAIRS)?;
        Tensor::cat(&[rot_a, rot_b, rest], 3)?.to_dtype(dt)
    }
}

#[derive(Clone)]
struct Attention {
    qkv: Linear,
    out: Linear,
    q_norm: Tensor,
    k_norm: Tensor,
}

impl Attention {
    fn load(w: &mut Weights, name: &str, device: &Device, int8: bool) -> Result<Self> {
        let lin = |w: &mut Weights, n: String| -> Result<Linear> {
            if int8 {
                Linear::load(w, &n, device)
            } else {
                Ok(Linear::new(w.take(&n, DType::BF16)?.to_device(device)?, None))
            }
        };
        Ok(Self {
            qkv: lin(w, format!("{name}.attn.qkv_proj.weight"))?,
            out: lin(w, format!("{name}.attn.out_proj.weight"))?,
            q_norm: w.take(&format!("{name}.attn.q_norm.weight"), DType::F32)?.to_device(device)?,
            k_norm: w.take(&format!("{name}.attn.k_norm.weight"), DType::F32)?.to_device(device)?,
        })
    }

    fn to_device(&self, d: &Device) -> Result<Self> {
        Ok(Self {
            qkv: self.qkv.to_device(d)?,
            out: self.out.to_device(d)?,
            q_norm: self.q_norm.to_device(d)?,
            k_norm: self.k_norm.to_device(d)?,
        })
    }

    fn size(&self) -> usize {
        self.qkv.size() + self.out.size() + (self.q_norm.elem_count() + self.k_norm.elem_count()) * 4
    }

    /// `x`: `[1, S, HIDDEN]`. `rope` is `None` for the token refiner.
    fn forward(&self, x: &Tensor, rope: Option<&Rope>) -> Result<Tensor> {
        let (_, s, _) = x.dims3()?;
        let parts = self.qkv.forward(x)?.chunk(3, D::Minus1)?;
        let heads = |t: &Tensor| -> Result<Tensor> { t.reshape((1, s, HEADS, HEAD_DIM))?.transpose(1, 2)?.contiguous() };
        let mut q = rms(&heads(&parts[0])?, &self.q_norm)?;
        let mut k = rms(&heads(&parts[1])?, &self.k_norm)?;
        let v = heads(&parts[2])?;
        if let Some(rope) = rope {
            q = rope.apply(&q)?;
            k = rope.apply(&k)?;
        }
        let y = attention(&q, &k, &v, MAX_SCORES)?.reshape((1, s, HEADS * HEAD_DIM))?;
        self.out.forward(&y)
    }
}

#[derive(Clone)]
struct Mlp {
    fc1: Linear,
    fc2: Linear,
}

impl Mlp {
    fn load(w: &mut Weights, name: &str, device: &Device, int8: bool) -> Result<Self> {
        if int8 {
            Ok(Self {
                fc1: Linear::load(w, &format!("{name}.fc1.weight"), device)?,
                fc2: Linear::load(w, &format!("{name}.fc2.weight"), device)?,
            })
        } else {
            Ok(Self {
                fc1: Linear::new(w.take(&format!("{name}.fc1.weight"), DType::BF16)?.to_device(device)?, None),
                fc2: Linear::new(w.take(&format!("{name}.fc2.weight"), DType::BF16)?.to_device(device)?, None),
            })
        }
    }

    fn to_device(&self, d: &Device) -> Result<Self> {
        Ok(Self { fc1: self.fc1.to_device(d)?, fc2: self.fc2.to_device(d)? })
    }

    fn size(&self) -> usize {
        self.fc1.size() + self.fc2.size()
    }

    /// The first half of `fc1`'s output is the gate for the second half, which is the value.
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let both = self.fc1.forward(x)?;
        let parts = both.chunk(2, D::Minus1)?;
        self.fc2.forward(&(parts[0].silu()? * &parts[1])?)
    }
}

/// Multiply each row segment by `1 + scale[row]` and add `shift[row]`, in f32.
fn modulate(x: &Tensor, scale: &Tensor, shift: &Tensor, segments: &[(usize, usize, usize)]) -> Result<Tensor> {
    let dt = x.dtype();
    let mut parts = Vec::with_capacity(segments.len());
    for &(a, b, row) in segments {
        let part = x.narrow(1, a, b - a)?.to_dtype(DType::F32)?;
        let s = (scale.narrow(0, row, 1)? + 1.0)?;
        let y = part.broadcast_mul(&s)?.broadcast_add(&shift.narrow(0, row, 1)?)?;
        parts.push(y.to_dtype(dt)?);
    }
    Tensor::cat(&parts, 1)
}

/// `x + gate[row] * other` for each row segment.
fn gated_add(x: &Tensor, other: &Tensor, gate: &Tensor, segments: &[(usize, usize, usize)]) -> Result<Tensor> {
    let dt = x.dtype();
    let mut parts = Vec::with_capacity(segments.len());
    for &(a, b, row) in segments {
        let g = gate.narrow(0, row, 1)?.to_dtype(dt)?;
        let o = other.narrow(1, a, b - a)?.broadcast_mul(&g)?;
        parts.push((x.narrow(1, a, b - a)? + o)?);
    }
    Tensor::cat(&parts, 1)
}

#[derive(Clone)]
pub struct Block {
    norm1: Rms,
    norm2: Rms,
    attn: Attention,
    mlp: Mlp,
    adaln: Adaln,
}

impl Block {
    fn load(w: &mut Weights, i: usize, device: &Device) -> Result<Self> {
        let name = format!("blocks.{i}");
        Ok(Self {
            norm1: Rms::load(w, &format!("{name}.norm1"), device)?,
            norm2: Rms::load(w, &format!("{name}.norm2"), device)?,
            attn: Attention::load(w, &name, device, true)?,
            mlp: Mlp::load(w, &format!("{name}.mlp"), device, true)?,
            adaln: Adaln::load(w, &format!("{name}.adaln_proj.linear"), 6, MODALITIES, device)?,
        })
    }

    /// `x`: `[1, S, HIDDEN]`. `time`: `[times, 8]`. `segments` are `(start, stop, row)`.
    fn forward(&self, x: &Tensor, time: &Tensor, segments: &[(usize, usize, usize)], rope: &Rope) -> Result<Tensor> {
        let m = self.adaln.forward(time)?;
        let (shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp) = (&m[0], &m[1], &m[2], &m[3], &m[4], &m[5]);
        let h = modulate(&self.norm1.apply(x)?, scale_msa, shift_msa, segments)?;
        let a = self.attn.forward(&h, Some(rope))?;
        let x = gated_add(x, &a, gate_msa, segments)?;
        let h = modulate(&self.norm2.apply(&x)?, scale_mlp, shift_mlp, segments)?;
        let f = self.mlp.forward(&h)?;
        gated_add(&x, &f, gate_mlp, segments)
    }
}

impl stack::Block for Block {
    fn to_device(&self, d: &Device) -> Result<Self> {
        Ok(Self {
            norm1: Rms { scale: self.norm1.scale.to_device(d)? },
            norm2: Rms { scale: self.norm2.scale.to_device(d)? },
            attn: self.attn.to_device(d)?,
            mlp: self.mlp.to_device(d)?,
            adaln: Adaln {
                weight: self.adaln.weight.to_device(d)?,
                bias: self.adaln.bias.to_device(d)?,
                parts: self.adaln.parts,
                modalities: self.adaln.modalities,
            },
        })
    }

    fn size(&self) -> usize {
        self.attn.size() + self.mlp.size() + HIDDEN * 2 * 2 + 8 * 6 * HIDDEN * MODALITIES * 4
    }
}

#[derive(Clone)]
struct RefinerBlock {
    norm1: Rms,
    norm2: Rms,
    attn: Attention,
    mlp: Mlp,
}

impl RefinerBlock {
    fn load(w: &mut Weights, i: usize, device: &Device) -> Result<Self> {
        let name = format!("token_refiner.blocks.{i}");
        Ok(Self {
            norm1: Rms::load(w, &format!("{name}.norm1"), device)?,
            norm2: Rms::load(w, &format!("{name}.norm2"), device)?,
            attn: Attention::load(w, &name, device, false)?,
            mlp: Mlp::load(w, &format!("{name}.mlp"), device, false)?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let x = (x + self.attn.forward(&self.norm1.apply(x)?, None)?)?;
        &x + self.mlp.forward(&self.norm2.apply(&x)?)?
    }
}

struct Ends {
    video_patch: Linear,
    audio_patch: Linear,
    condition: Linear,
    refiner: Vec<RefinerBlock>,
    refiner_norm: Rms,
    final_norm: Rms,
    final_adaln: Adaln,
    video_out: Linear,
    audio_out: Linear,
    inv_freq: Vec<f32>,
    curve: TimeCurve,
}

impl Ends {
    fn load(w: &mut Weights, device: &Device) -> Result<Self> {
        let linear_f32 = |w: &mut Weights, weight: &str, bias: &str| -> Result<Linear> {
            Ok(Linear::new(
                w.take(weight, DType::F32)?.to_device(device)?,
                Some(w.take(bias, DType::F32)?.to_device(device)?),
            ))
        };
        let mut refiner = Vec::with_capacity(REFINER_LAYERS);
        let video_patch = linear_f32(w, "video_patch_proj.weight", "video_patch_proj.bias")?;
        let audio_patch = linear_f32(w, "audio_patch_proj.weight", "audio_patch_proj.bias")?;
        let condition = Linear::new(
            w.take("condition_proj.weight", DType::BF16)?.to_device(device)?,
            Some(w.take("condition_proj.bias", DType::BF16)?.to_device(device)?),
        );
        for i in 0..REFINER_LAYERS {
            refiner.push(RefinerBlock::load(w, i, device)?);
        }
        Ok(Self {
            video_patch,
            audio_patch,
            condition,
            refiner,
            refiner_norm: Rms::load(w, "token_refiner.final_norm", device)?,
            final_norm: Rms::load(w, "final_layer.norm", device)?,
            final_adaln: Adaln::load(w, "final_layer.adaln_proj.linear", 2, 1, device)?,
            video_out: linear_f32(w, "final_layer.video_out.weight", "final_layer.video_out.bias")?,
            audio_out: linear_f32(w, "final_layer.audio_out.weight", "final_layer.audio_out.bias")?,
            inv_freq: w.take("rope.inv_freq", DType::F32)?.to_vec1::<f32>()?,
            curve: TimeCurve::load(w)?,
        })
    }
}

pub struct Dit {
    device: Device,
    ends: Ends,
    blocks: Stack<Block>,
}

impl Dit {
    /// Reads the pruned INT8 ConvRot checkpoint. Blocks stay in main memory; `resident` of
    /// them live on the GPU at once.
    pub fn load(files: &[impl AsRef<Path>], resident: usize, device: &Device, mut tell: impl FnMut(f32)) -> Result<Self> {
        let mut w = Weights::open(files)?;
        let ends = Ends::load(&mut w, device)?;
        let mut blocks = Vec::with_capacity(LAYERS);
        for i in 0..LAYERS {
            tell(i as f32 / LAYERS as f32);
            blocks.push(Block::load(&mut w, i, device)?);
            if i == 0 {
                w.nothing_new(&["blocks."])?;
            }
        }
        if let Some(name) = w.unused().next() {
            candle_core::bail!("the model file has parts this app does not know, such as {name}")
        }
        note(format!(
            "MiniMax-H3: {LAYERS} blocks loaded, reading {:.1} s, converting {:.1} s",
            w.time.reading.as_secs_f32(),
            w.time.converting.as_secs_f32()
        ));
        Ok(Self { device: device.clone(), ends, blocks: Stack::new(blocks, resident, device) })
    }

    pub fn blocks(&mut self) -> &mut Stack<Block> {
        &mut self.blocks
    }

    pub fn wake(&mut self) -> Result<()> {
        self.blocks.wake()
    }

    pub fn sleep(&mut self) -> Result<()> {
        self.blocks.sleep();
        self.device.synchronize()
    }

    /// `[1, L, 5120]` text states -> `[1, L, HIDDEN]` refined text rows.
    fn refine_text(&self, text: &Tensor) -> Result<Tensor> {
        let mut x = self.ends.condition.forward(&text.to_dtype(DType::BF16)?)?;
        for block in &self.ends.refiner {
            x = block.forward(&x)?;
        }
        self.ends.refiner_norm.apply(&x)
    }
}

/// The packed sequence's fixed structure: text rows, then audio rows (channel-major), then
/// video rows, with their rotary positions and modulation segments.
struct Layout {
    positions: Vec<[f64; 3]>,
    segments: Vec<(usize, usize, usize)>,
    audio_span: (usize, usize),
    video_span: (usize, usize),
}

/// Two-axis sample grid of one latent frame, in the coordinates the rotary embedding uses.
fn frame_grid(latent_h: usize, latent_w: usize) -> (Vec<[f64; 2]>, Vec<f64>) {
    let area = ((latent_h * latent_w) as f64).sqrt();
    let axis = |dim: usize| -> Vec<f64> {
        let ratio = dim as f64 / area;
        let n = dim / PATCH;
        (0..n).map(|i| (i as f64 * (ratio / n as f64) + (1.0 - ratio) / 2.0) * 32.0).collect()
    };
    let (hh, ww) = (axis(latent_h), axis(latent_w));
    let mut frame = Vec::with_capacity(hh.len() * ww.len());
    for &y in &hh {
        for &x in &ww {
            frame.push([y, x]);
        }
    }
    (frame, ww)
}

fn video_times(n: usize, origin: f64) -> Vec<f64> {
    let mut t = origin;
    (0..n)
        .map(|k| {
            let now = t;
            t += FRAME_RESCALE * FRAME_PER_TOKEN[k % 5];
            now
        })
        .collect()
}

impl Layout {
    fn new(text_tags: Option<&[u8]>, text_len: usize, audio_t: usize, latent_t: usize, latent_h: usize, latent_w: usize) -> Self {
        let (frame, ww) = frame_grid(latent_h, latent_w);
        let mut positions: Vec<[f64; 3]> = (0..text_len).map(|i| [i as f64, 0.0, 0.0]).collect();
        let mut segments = Vec::new();

        let mut start = 0;
        match text_tags {
            Some(tags) => {
                for i in 1..=text_len {
                    if i == text_len || tags[i] != tags[start] {
                        segments.push((start, i, TIME_VIDEO * MODALITIES + tags[start] as usize));
                        start = i;
                    }
                }
            }
            None => segments.push((0, text_len, TIME_VIDEO * MODALITIES + TAG_WORD)),
        }

        let cursor = text_len as f64;
        let audio_start = text_len;
        let audio_end = audio_start + 2 * audio_t;
        let (w_low, w_high) = (ww[0], *ww.last().expect("grid has columns"));
        for w in [w_low, w_high] {
            for i in 0..audio_t {
                positions.push([cursor + i as f64, 0.0, w]);
            }
        }
        segments.push((audio_start, audio_end, TIME_AUDIO * MODALITIES + TAG_AUDIO));

        let video_end = audio_end + latent_t * frame.len();
        for t in video_times(latent_t, cursor) {
            for p in &frame {
                positions.push([t, p[0], p[1]]);
            }
        }
        segments.push((audio_end, video_end, TIME_VIDEO * MODALITIES));

        Self {
            positions,
            segments,
            audio_span: (audio_start, audio_end),
            video_span: (audio_end, video_end),
        }
    }
}

pub struct ForwardInput<'a> {
    /// `[1, 24, T, H, W]` video latent being denoised, `H` and `W` even.
    pub video: &'a Tensor,
    /// `[1, 32, 2, A]` audio latent being denoised.
    pub audio: &'a Tensor,
    /// `[1, L, 5120]` text states.
    pub text: &'a Tensor,
    /// Per text token: 1 for a word, 0 for a vision row. `None` means all words.
    pub text_tags: Option<&'a [u8]>,
    /// The video sigma of this step.
    pub sigma_video: f32,
    /// The audio sigma of this step.
    pub sigma_audio: f32,
}

pub struct ForwardOutput {
    /// Velocity `dx/dt` of the video latent, same shape as `ForwardInput::video`.
    pub video: Tensor,
    /// Velocity `dx/dt` of the audio latent, same shape as `ForwardInput::audio`.
    pub audio: Tensor,
}

/// `[C, T, H, W]` latent -> rows of `T * (H/2) * (W/2)`, each `C * 2 * 2` values.
fn patchify(latent: &Tensor) -> Result<Tensor> {
    let (c, t, h, w) = latent.dims4()?;
    latent
        .reshape((c, t, h / PATCH, PATCH, w / PATCH, PATCH))?
        .permute((1, 2, 4, 0, 3, 5))?
        .contiguous()?
        .reshape((t * (h / PATCH) * (w / PATCH), c * PATCH * PATCH))
}

/// Rows from [`patchify`] back to `[1, C, T, H, W]`.
fn unpatchify(rows: &Tensor, t: usize, h: usize, w: usize) -> Result<Tensor> {
    rows.reshape((t, h / PATCH, w / PATCH, LATENTS, PATCH, PATCH))?
        .permute((3, 0, 1, 4, 2, 5))?
        .contiguous()?
        .reshape((1, LATENTS, t, h, w))
}

impl Dit {
    /// One denoising step: the velocity of both latents at the given sigmas.
    pub fn forward(&self, input: &ForwardInput) -> Result<ForwardOutput> {
        let (_, _, latent_t, latent_h, latent_w) = input.video.dims5()?;
        let audio_t = input.audio.dim(3)?;
        let text_len = input.text.dim(1)?;
        if latent_h % PATCH != 0 || latent_w % PATCH != 0 {
            candle_core::bail!("the latent sides must be even, not {latent_h} x {latent_w}")
        }
        if let Some(tags) = input.text_tags {
            if tags.len() != text_len {
                candle_core::bail!("{} text tags for {text_len} text states", tags.len())
            }
        }
        let layout = Layout::new(input.text_tags, text_len, audio_t, latent_t, latent_h, latent_w);

        // Time index 0 is the video's (and the text's), index 1 the audio's.
        let times = [1.0 - input.sigma_video, 1.0 - input.sigma_audio];
        let time = self.ends.curve.at(&times, &self.device)?;

        let text = self.refine_text(input.text)?;
        let video_rows = patchify(&input.video.squeeze(0)?.to_dtype(DType::F32)?)?;
        let video = self.ends.video_patch.forward(&video_rows.unsqueeze(0)?)?.to_dtype(DType::BF16)?;
        let audio_rows = input
            .audio
            .to_dtype(DType::F32)?
            .squeeze(0)?
            .permute((1, 2, 0))?
            .reshape((2 * audio_t, AUDIO_LATENTS))?;
        let audio = self.ends.audio_patch.forward(&audio_rows.unsqueeze(0)?)?.to_dtype(DType::BF16)?;
        let h = Tensor::cat(&[&text, &audio, &video], 1)?;

        let rope = Rope::new(&layout.positions, &self.ends.inv_freq, &self.device)?;
        let x = self.blocks.run(h, None, |block, x| block.forward(x, &time, &layout.segments, &rope))?;

        let m = self.ends.final_adaln.forward(&time)?;
        let (shift, scale) = (&m[0], &m[1]);
        let head = |span: (usize, usize), time_index: usize, proj: &Linear| -> Result<Tensor> {
            let rows = self.ends.final_norm.apply(&x.narrow(1, span.0, span.1 - span.0)?)?.to_dtype(DType::F32)?;
            let s = (scale.narrow(0, time_index, 1)? + 1.0)?;
            let y = rows.broadcast_mul(&s)?.broadcast_add(&shift.narrow(0, time_index, 1)?)?;
            proj.forward(&y)
        };

        let video_out = head(layout.video_span, TIME_VIDEO, &self.ends.video_out)?.squeeze(0)?;
        let video = unpatchify(&video_out, latent_t, latent_h, latent_w)?;

        let audio_out = head(layout.audio_span, TIME_AUDIO, &self.ends.audio_out)?.squeeze(0)?;
        let audio = audio_out.reshape((2, audio_t, AUDIO_LATENTS))?.permute((2, 0, 1))?.unsqueeze(0)?;

        Ok(ForwardOutput { video, audio })
    }
}
