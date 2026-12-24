//! Turns the latent of Qwen Image 2.1 into a picture, and a picture into a latent. Follows the diffusers library
//! (Apache-2.0) at 0.43.0.
//!
//! Related to the VAE of Qwen Image and Wan (`vae.rs`), but every convolution is flat, and
//! beside each doubling of the size runs a way that only copies.

use candle_core::{DType, Device, Module, Result, Tensor};

use crate::conv::Conv;
use crate::vae::{in_bands, Loader, Middle, Norm, Res};
use crate::weights::Weights;

const CHANNELS: usize = 64;
#[allow(clippy::approx_constant)] // not a part of pi
const MEAN: [f32; CHANNELS] = [
    0.5126, 0.7721, -0.0631, 1.3506, -0.7855, -2.1025, -0.3458, 1.3722, 1.8873, -1.7177, -0.6510, 0.2732, 0.7562, -0.6163, -1.0277, 3.8363,
    2.0210, 0.0472, 0.9320, 2.0087, 2.4954, -0.1391, -1.4249, 1.8464, -0.5236, 1.2826, 3.7046, -1.3035, 2.7286, -1.4518, -1.9036, -1.9955,
    -0.0342, -1.0265, -0.7636, 3.0555, 0.0746, -3.0751, -0.1076, 1.7376, -1.0914, -1.9435, -0.2784, -1.3680, 0.4809, -0.4433, 0.3764, 0.5729,
    -2.0595, 1.0960, -1.3260, -2.0211, -5.0179, 0.5275, 4.0162, 1.8505, 0.3026, 1.9373, 1.4937, 0.2632, 0.5547, -1.7121, -0.1562, 0.0304,
];
const STD: [f32; CHANNELS] = [
    3.2001, 3.2936, 3.4321, 3.0091, 3.1061, 4.0379, 4.0705, 3.7910, 3.0785, 3.6500, 3.9308, 3.0904, 2.8778, 3.7675, 3.7320, 5.0756,
    3.2864, 4.0397, 3.1317, 4.0443, 2.9249, 3.9454, 3.0988, 4.2489, 3.4896, 3.8513, 3.9323, 3.4719, 3.7498, 4.2830, 3.5694, 4.2467,
    3.9037, 3.2947, 5.0770, 3.5075, 3.2700, 3.4767, 2.8063, 5.1125, 3.5327, 4.7833, 3.1286, 4.1819, 3.8527, 3.8312, 3.5605, 4.3875,
    3.9624, 4.0168, 3.5643, 4.0550, 5.5614, 4.2963, 4.4080, 3.4959, 3.8747, 3.7608, 3.5735, 3.1490, 3.7662, 3.6746, 3.4563, 3.8161,
];
/// Blocks after the middle one. All but the last double the size.
const BLOCKS: usize = 5;

/// The name in ComfyUI's file for a name in the official file.
pub fn comfy_name(official: &str) -> String {
    if let Some(rest) = official.strip_prefix("quant_conv.") {
        return format!("conv1.{rest}");
    }
    if let Some(rest) = official.strip_prefix("encoder.") {
        // Both halves are built alike.
        let mirrored = rest.replacen("down_blocks.", "up_blocks.", 1);
        let name = if let Some((block, rest)) = mirrored.strip_prefix("up_blocks.").and_then(|r| r.split_once(".downsampler.")) {
            return format!("encoder.downsamples.{block}.downsamples.2.{rest}");
        } else {
            comfy_name(&format!("decoder.{mirrored}"))
        };
        return name.replacen("decoder.", "encoder.", 1).replace("upsamples.", "downsamples.");
    }
    let Some(rest) = official.strip_prefix("decoder.up_blocks.") else { return crate::vae::comfy_name(official) };
    let (block, rest) = rest.split_once('.').expect("a part of a block");
    if let Some(rest) = rest.strip_prefix("upsampler.") {
        return format!("decoder.upsamples.{block}.upsamples.3.{rest}");
    }
    // Inside a residual block the names are the same as in the other VAE's first one.
    let (number, part) = rest.strip_prefix("resnets.").and_then(|r| r.split_once('.')).expect("a residual block");
    let part = crate::vae::comfy_name(&format!("decoder.up_blocks.0.resnets.0.{part}"));
    format!("decoder.upsamples.{block}.upsamples.{number}.{}", part.strip_prefix("decoder.upsamples.0.").expect("the first block"))
}

struct Up {
    blocks: Vec<Res>,
    grow: Option<Conv>,
    /// Which channel to copy for each of the four new pixels of every new channel.
    copies: Option<Tensor>,
}

impl Up {
    fn forward(&self, x: &Tensor, strip: usize) -> Result<Tensor> {
        let mut y = x.clone();
        for r in &self.blocks {
            y = r.forward(&y, strip)?;
        }
        let (Some(conv), Some(copies)) = (&self.grow, &self.copies) else { return Ok(y) };
        let (_, _, h, w) = y.dims4()?;
        let y = conv.forward(&y.upsample_nearest2d(2 * h, 2 * w)?, strip)?;
        y + candle_nn::ops::pixel_shuffle(&x.index_select(copies, 1)?, 2)?
    }
}

pub struct Decoder {
    post: Conv,
    conv_in: Conv,
    mid: Middle,
    up: Vec<Up>,
    norm_out: Norm,
    conv_out: Conv,
    strip: usize,
}

impl Decoder {
    /// Takes the official file or ComfyUI's. `strip` limits the memory.
    pub fn load(w: &mut Weights, strip: usize, device: &Device) -> Result<Self> {
        let other = if w.has("post_quant_conv.weight") { None } else { Some(comfy_name as fn(&str) -> String) };
        let mut l = Loader { w, other, device };
        let conv_in = l.conv("decoder.conv_in")?;
        if conv_in.weight.dim(1)? != CHANNELS {
            candle_core::bail!("this is not the VAE of Qwen Image 2.1")
        }
        let (mut up, mut before) = (Vec::with_capacity(BLOCKS), conv_in.weight.dim(0)?);
        for i in 0..BLOCKS {
            let blocks = (0..3).map(|j| l.res(&format!("decoder.up_blocks.{i}.resnets.{j}"))).collect::<Result<Vec<_>>>()?;
            let last = i + 1 == BLOCKS;
            let grow = if last { None } else { Some(l.conv(&format!("decoder.up_blocks.{i}.upsampler.resample.1"))?) };
            let mut copies = None;
            if let Some(conv) = &grow {
                let after = conv.weight.dim(0)?;
                // For films, all but the last doubling also make two frames of one. A
                // picture is the second of them.
                let frames = if i + 2 < BLOCKS { 2 } else { 1 };
                let from = |new: usize| (new / 4 * 4 * frames + 4 * (frames - 1) + new % 4) * before / (4 * frames * after);
                copies = Some(Tensor::from_iter((0..4 * after).map(|n| from(n) as u32), device)?);
                before = after;
            }
            up.push(Up { blocks, grow, copies });
        }
        Ok(Self {
            post: l.conv("post_quant_conv")?,
            conv_in,
            mid: l.middle("decoder")?,
            up,
            norm_out: l.norm("decoder.norm_out")?,
            conv_out: l.conv("decoder.conv_out")?,
            strip,
        })
    }

    /// (1, 64, h, w) to (1, 4, 16h, 16w), from -1 to 1: colours, and how solid they are.
    ///
    /// Works on about `area` latent pixels at a time, after the first `whole` blocks. That
    /// changes nothing in the result, which is in main memory. The first blocks are small,
    /// and what the rest needs around each piece shrinks with every one of them.
    pub fn decode(&self, latent: &Tensor, area: usize, whole: usize) -> Result<Tensor> {
        let s = self.strip;
        let row = |v: &[f32]| Tensor::from_slice(v, (1, CHANNELS, 1, 1), latent.device());
        let x = latent.to_dtype(DType::F32)?.broadcast_mul(&row(&STD)?)?.broadcast_add(&row(&MEAN)?)?;
        let x = self.conv_in.forward(&self.post.forward(&x, s)?, s)?;
        let mut x = self.mid.forward(&x, s)?;
        let (first, rest) = self.up.split_at(whole);
        for up in first {
            x = up.forward(&x, s)?;
            x.device().synchronize()?;
        }
        in_bands(&x, area.saturating_mul(1 << (2 * whole)), |x| {
            let mut x = x.clone();
            for up in rest {
                x = up.forward(&x, s)?;
            }
            self.conv_out.forward(&self.norm_out.forward(&x)?.silu()?, s)?.clamp(-1f32, 1f32)
        })
    }
}

struct Down {
    blocks: Vec<Res>,
    shrink: Option<Conv>,
    /// What the way beside it averages: that many frames, of which only the last is there.
    frames: usize,
}

impl Down {
    fn forward(&self, x: &Tensor, strip: usize) -> Result<Tensor> {
        let mut y = x.clone();
        for r in &self.blocks {
            y = r.forward(&y, strip)?;
        }
        let Some(conv) = &self.shrink else { return y + x };
        let y = conv.halve(&y, strip)?;
        let (_, new, h, w) = y.dims4()?;
        // Every square of four pixels, below each other.
        let squares = candle_nn::ops::pixel_unshuffle(x, 2)?.reshape((x.dim(1)?, 1, 4, h, w))?;
        let nothing = Tensor::zeros((x.dim(1)?, self.frames - 1, 4, h, w), x.dtype(), x.device())?;
        let all = if self.frames > 1 { Tensor::cat(&[nothing, squares], 1)? } else { squares };
        y + all.reshape((1, new, (), h * w))?.mean(2)?.reshape((1, new, h, w))?
    }
}

/// Pixels along one side of a latent pixel.
const SCALE: usize = 16;
/// Latent rows above and below that a latent row depends on, before the middle block:
/// four layers at each of 1, 2, 4, 8 and 16 pixels, and the halvings between.
const REACH: usize = 10;

pub struct Encoder {
    conv_in: Conv,
    down: Vec<Down>,
    mid: Middle,
    norm_out: Norm,
    conv_out: Conv,
    post: Conv,
    strip: usize,
}

impl Encoder {
    /// From the same file as the decoder.
    pub fn load(w: &mut Weights, strip: usize, device: &Device) -> Result<Self> {
        let other = if w.has("quant_conv.weight") { None } else { Some(comfy_name as fn(&str) -> String) };
        if !w.has("quant_conv.weight") && !w.has("encoder.conv1.weight") {
            candle_core::bail!("this VAE cannot read images, because that part is missing from its file. Choose another one to edit images")
        }
        let mut l = Loader { w, other, device };
        let mut down = Vec::with_capacity(BLOCKS);
        for i in 0..BLOCKS {
            down.push(Down {
                blocks: (0..2).map(|j| l.res(&format!("encoder.down_blocks.{i}.resnets.{j}"))).collect::<Result<_>>()?,
                shrink: if i + 1 < BLOCKS { Some(l.conv(&format!("encoder.down_blocks.{i}.downsampler.resample.1"))?) } else { None },
                frames: if i == 0 { 1 } else { 2 },
            });
        }
        Ok(Self {
            conv_in: l.conv("encoder.conv_in")?,
            down,
            mid: l.middle("encoder")?,
            norm_out: l.norm("encoder.norm_out")?,
            conv_out: l.conv("encoder.conv_out")?,
            post: l.conv("quant_conv")?,
            strip,
        })
    }

    /// (1, 4, 16h, 16w), from -1 to 1, to (1, 64, h, w). Works on about `area` latent
    /// pixels at a time, which changes nothing in the result.
    pub fn encode(&self, picture: &Tensor, area: usize) -> Result<Tensor> {
        let (s, device) = (self.strip, &self.conv_in.weight.device().clone());
        let (_, _, h, w) = picture.dims4()?;
        if h % SCALE != 0 || w % SCALE != 0 {
            candle_core::bail!("a picture of {w} x {h} cannot be cut into squares of {SCALE}")
        }
        let (h, w) = (h / SCALE, w / SCALE);
        let rows = (area / w).saturating_sub(2 * REACH).clamp(8.min(h), h);
        let mut parts = Vec::with_capacity(h.div_ceil(rows));
        for top in (0..h).step_by(rows) {
            let bottom = (top + rows).min(h);
            let (from, to) = (top.saturating_sub(REACH), (bottom + REACH).min(h));
            let x = picture.narrow(2, from * SCALE, (to - from) * SCALE)?.to_device(device)?.to_dtype(DType::F32)?.contiguous()?;
            let mut x = self.conv_in.forward(&x, s)?;
            for d in &self.down {
                x = d.forward(&x, s)?;
            }
            parts.push(x.narrow(2, top - from, bottom - top)?.contiguous()?);
            device.synchronize()?;
        }
        let x = self.mid.forward(&Tensor::cat(&parts, 2)?, s)?;
        let x = self.conv_out.forward(&self.norm_out.forward(&x)?.silu()?, s)?;
        // The second half says how unsure it is.
        let x = self.post.forward(&x, s)?.narrow(1, 0, CHANNELS)?;
        let row = |v: &[f32]| Tensor::from_slice(v, (1, CHANNELS, 1, 1), device);
        x.broadcast_sub(&row(&MEAN)?)?.broadcast_div(&row(&STD)?)
    }
}
