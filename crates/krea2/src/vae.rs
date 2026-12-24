//! Turns the finished latent into a picture, and a picture into a latent: the Qwen Image
//! VAE.
//!
//! It is a video model. For a single frame the frames before it are zeros, so of
//! each 3x3x3 kernel only the last time slice counts, and the layers that make
//! extra frames are never used. What is left is an ordinary 2D model.

use candle_core::{DType, Device, Module, Result, Tensor};

use crate::attention::attention;
use crate::conv::Conv;
use crate::laps::note;
use crate::weights::Weights;

const MEAN: [f32; 16] = [
    -0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508, 0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503,
    -0.2921,
];
const STD: [f32; 16] = [
    2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743, 3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160,
];

/// Latent rows above and below that a row of the picture depends on, after the
/// middle block, which looks at the whole picture: each 3x3 layer reaches one row
/// further, at 1, 2, 4 and then 8 rows of its own for one of the latent.
const REACH: usize = 13;
/// The same for the encoder, before its middle block: four layers at each of 1, 2, 4 and
/// 8 pixels, the first layer and the halvings.
const REACH_BACK: usize = 9;
/// Pixels along one side of a latent pixel.
const SCALE: usize = 8;

/// The name in ComfyUI's file (the original one) for a name in the official file.
pub fn comfy_name(official: &str) -> String {
    if let Some(rest) = official.strip_prefix("post_quant_conv.") {
        return format!("conv2.{rest}");
    }
    if let Some(rest) = official.strip_prefix("quant_conv.") {
        return format!("conv1.{rest}");
    }
    if let Some(rest) = official.strip_prefix("encoder.") {
        // Both halves are built alike, but here the parts are already counted in one row.
        return match rest.strip_prefix("down_blocks.").and_then(|r| r.split_once('.')) {
            Some((number, part)) => {
                let part = comfy_name(&format!("decoder.up_blocks.0.resnets.0.{part}"));
                format!("encoder.downsamples.{number}.{}", part.strip_prefix("decoder.upsamples.0.").expect("the first block"))
            }
            None => comfy_name(&format!("decoder.{rest}")).replacen("decoder.", "encoder.", 1),
        };
    }
    let name = official.strip_prefix("decoder.").expect("a decoder name");
    let parts: Vec<&str> = name.split('.').collect();
    let inside = |rest: &[&str]| {
        let (part, tail) = (rest[0], rest[1..].join("."));
        match part {
            "norm1" => format!("residual.0.{tail}"),
            "conv1" => format!("residual.2.{tail}"),
            "norm2" => format!("residual.3.{tail}"),
            "conv2" => format!("residual.6.{tail}"),
            "conv_shortcut" => format!("shortcut.{tail}"),
            _ => rest.join("."),
        }
    };
    let new = match parts[0] {
        "conv_in" => format!("conv1.{}", parts[1]),
        "norm_out" => format!("head.0.{}", parts[1]),
        "conv_out" => format!("head.2.{}", parts[1]),
        "mid_block" if parts[1] == "attentions" => format!("middle.1.{}", parts[3..].join(".")),
        "mid_block" => format!("middle.{}.{}", if parts[2] == "0" { 0 } else { 2 }, inside(&parts[3..])),
        _ => {
            let block: usize = parts[1].parse().expect("a number");
            let index = if parts[2] == "upsamplers" { 3 } else { parts[3].parse().expect("a number") };
            format!("upsamples.{}.{}", block * 4 + index, inside(&parts[4..]))
        }
    };
    format!("decoder.{new}")
}

pub(crate) struct Loader<'a> {
    pub(crate) w: &'a mut Weights,
    /// Finds the name in this file for an official one, if the file has others.
    pub(crate) other: Option<fn(&str) -> String>,
    pub(crate) device: &'a Device,
}

impl Loader<'_> {
    fn name(&self, official: &str) -> String {
        self.other.map_or_else(|| official.to_string(), |f| f(official))
    }

    fn get(&mut self, name: &str) -> Result<Tensor> {
        self.w.take(&self.name(name), DType::F32)?.to_device(self.device)
    }

    pub(crate) fn conv(&mut self, name: &str) -> Result<Conv> {
        let mut weight = self.get(&format!("{name}.weight"))?;
        if weight.rank() == 5 {
            weight = weight.narrow(2, weight.dim(2)? - 1, 1)?.squeeze(2)?.contiguous()?;
        }
        let bias = self.get(&format!("{name}.bias"))?.reshape((1, (), 1, 1))?;
        Ok(Conv { weight, bias })
    }

    pub(crate) fn norm(&mut self, name: &str) -> Result<Norm> {
        let gamma = self.get(&format!("{name}.gamma"))?.reshape((1, (), 1, 1))?;
        Ok(Norm((&gamma * (gamma.elem_count() as f64).sqrt())?))
    }

    pub(crate) fn res(&mut self, name: &str) -> Result<Res> {
        let short = format!("{name}.conv_shortcut");
        let has = self.w.has(&self.name(&format!("{short}.weight")));
        Ok(Res {
            norm1: self.norm(&format!("{name}.norm1"))?,
            conv1: self.conv(&format!("{name}.conv1"))?,
            norm2: self.norm(&format!("{name}.norm2"))?,
            conv2: self.conv(&format!("{name}.conv2"))?,
            shortcut: if has { Some(self.conv(&short)?) } else { None },
        })
    }

    /// The middle block, which looks at the whole picture.
    pub(crate) fn middle(&mut self, half: &str) -> Result<Middle> {
        let attn = &format!("{half}.mid_block.attentions.0");
        let attn = Attn { norm: self.norm(&format!("{attn}.norm"))?, qkv: self.conv(&format!("{attn}.to_qkv"))?, proj: self.conv(&format!("{attn}.proj"))? };
        Ok(Middle(self.res(&format!("{half}.mid_block.resnets.0"))?, attn, self.res(&format!("{half}.mid_block.resnets.1"))?))
    }
}

pub(crate) struct Middle(Res, Attn, Res);

impl Middle {
    pub(crate) fn forward(&self, x: &Tensor, strip: usize) -> Result<Tensor> {
        let x = self.0.forward(x, strip)?;
        self.2.forward(&self.1.forward(&x, strip)?, strip)
    }
}

/// Each pixel's channels scaled to length 1, then by gamma.
pub(crate) struct Norm(Tensor);

impl Module for Norm {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let length = x.sqr()?.sum_keepdim(1)?.sqrt()?.clamp(1e-12, f64::INFINITY)?;
        x.broadcast_div(&length)?.broadcast_mul(&self.0)
    }
}

pub(crate) struct Res {
    norm1: Norm,
    conv1: Conv,
    norm2: Norm,
    conv2: Conv,
    shortcut: Option<Conv>,
}

impl Res {
    pub(crate) fn forward(&self, x: &Tensor, strip: usize) -> Result<Tensor> {
        let y = self.conv1.forward(&self.norm1.forward(x)?.silu()?, strip)?;
        let y = self.conv2.forward(&self.norm2.forward(&y)?.silu()?, strip)?;
        match &self.shortcut {
            Some(s) => y + s.forward(x, strip)?,
            None => y + x,
        }
    }
}

struct Attn {
    norm: Norm,
    qkv: Conv,
    proj: Conv,
}

impl Attn {
    fn forward(&self, x: &Tensor, strip: usize) -> Result<Tensor> {
        let (b, c, h, w) = x.dims4()?;
        let qkv = self.qkv.forward(&self.norm.forward(x)?, strip)?.reshape((b, 3, c, h * w))?.transpose(2, 3)?;
        let part = |i| qkv.narrow(1, i, 1);
        let y = attention(&part(0)?, &part(1)?, &part(2)?, strip)?;
        x + self.proj.forward(&y.transpose(1, 2)?.reshape((b, c, h, w))?, strip)?
    }
}

pub struct Decoder {
    post: Conv,
    conv_in: Conv,
    mid: Middle,
    /// Residual blocks, then a doubling of the size in all but the last.
    up: Vec<(Vec<Res>, Option<Conv>)>,
    norm_out: Norm,
    conv_out: Conv,
    strip: usize,
}

impl Decoder {
    /// Takes the official file or ComfyUI's. `strip` limits the memory: 2^25 is
    /// about 1.2 GB at the widest point.
    pub fn load(w: &mut Weights, strip: usize, device: &Device) -> Result<Self> {
        let other = if w.has("post_quant_conv.weight") { None } else { Some(comfy_name as fn(&str) -> String) };
        let mut l = Loader { w, other, device };
        let mut up = Vec::new();
        for i in 0..4 {
            let res = (0..3).map(|j| l.res(&format!("decoder.up_blocks.{i}.resnets.{j}"))).collect::<Result<_>>()?;
            let grow = if i < 3 { Some(l.conv(&format!("decoder.up_blocks.{i}.upsamplers.0.resample.1"))?) } else { None };
            up.push((res, grow));
        }
        Ok(Self {
            post: l.conv("post_quant_conv")?,
            conv_in: l.conv("decoder.conv_in")?,
            mid: l.middle("decoder")?,
            up,
            norm_out: l.norm("decoder.norm_out")?,
            conv_out: l.conv("decoder.conv_out")?,
            strip,
        })
    }

    /// (1, 16, h, w) to (1, 3, 8h, 8w), from -1 to 1. Files that double the
    /// picture's size give (1, 3, 16h, 16w).
    ///
    /// Works on about `area` latent pixels at a time. That changes nothing in the
    /// result, which is in main memory.
    pub fn decode(&self, latent: &Tensor, area: usize) -> Result<Tensor> {
        let s = self.strip;
        let row = |v: &[f32]| Tensor::from_slice(v, (1, 16, 1, 1), latent.device());
        let x = latent.to_dtype(DType::F32)?.broadcast_mul(&row(&STD)?)?.broadcast_add(&row(&MEAN)?)?;
        let mut x = self.conv_in.forward(&self.post.forward(&x, s)?, s)?;
        x = self.mid.forward(&x, s)?;
        in_bands(&x, area, |x| self.grow(x))
    }

    /// The part after the middle block.
    fn grow(&self, x: &Tensor) -> Result<Tensor> {
        let s = self.strip;
        let mut x = x.clone();
        for (blocks, grow) in &self.up {
            for r in blocks {
                x = r.forward(&x, s)?;
            }
            if let Some(conv) = grow {
                let (_, _, h, w) = x.dims4()?;
                x = conv.forward(&x.upsample_nearest2d(2 * h, 2 * w)?, s)?;
            }
        }
        let y = self.conv_out.forward(&self.norm_out.forward(&x)?.silu()?, s)?.clamp(-1f32, 1f32)?;
        // Four values for each colour make a square of 2 x 2 pixels.
        if y.dim(1)? == 12 {
            candle_nn::ops::pixel_shuffle(&y, 2)
        } else {
            Ok(y)
        }
    }
}

/// What `grow` makes of `x`, from bands of about `area` latent pixels, put together in
/// main memory. Each band also gets the rows that its edges depend on.
pub(crate) fn in_bands(x: &Tensor, area: usize, grow: impl Fn(&Tensor) -> Result<Tensor>) -> Result<Tensor> {
    let (_, _, h, w) = x.dims4()?;
    let rows = (area / w).saturating_sub(2 * REACH).clamp(8.min(h), h);
    let mut parts = Vec::with_capacity(h.div_ceil(rows));
    for top in (0..h).step_by(rows) {
        let bottom = (top + rows).min(h);
        let (from, to) = (top.saturating_sub(REACH), (bottom + REACH).min(h));
        let y = grow(&x.narrow(2, from, to - from)?.contiguous()?)?;
        let scale = y.dim(2)? / (to - from);
        parts.push(y.narrow(2, (top - from) * scale, (bottom - top) * scale)?.contiguous()?.to_device(&Device::Cpu)?);
        y.device().synchronize()?;
    }
    if parts.len() > 1 {
        note(format!("decoded in {} tiles", parts.len()));
    }
    Tensor::cat(&parts, 2)
}

pub struct Encoder {
    conv_in: Conv,
    /// Two residual blocks, then a halving of the size in all but the last.
    down: Vec<([Res; 2], Option<Conv>)>,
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
        let mut down = Vec::with_capacity(4);
        for i in 0..4 {
            let part = |j| format!("encoder.down_blocks.{}", 3 * i + j);
            let blocks = [l.res(&part(0))?, l.res(&part(1))?];
            down.push((blocks, if i < 3 { Some(l.conv(&format!("{}.resample.1", part(2)))?) } else { None }));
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

    /// (1, 3, 8h, 8w), from -1 to 1, to (1, 16, h, w). Works on about `area` latent
    /// pixels at a time, which changes nothing in the result.
    pub fn encode(&self, picture: &Tensor, area: usize) -> Result<Tensor> {
        let (s, device) = (self.strip, &self.conv_in.weight.device().clone());
        let x = shrink_in_bands(picture, (SCALE, REACH_BACK), area, device, |x| {
            let mut x = self.conv_in.forward(x, s)?;
            for (blocks, shrink) in &self.down {
                for r in blocks {
                    x = r.forward(&x, s)?;
                }
                if let Some(conv) = shrink {
                    x = conv.halve(&x, s)?;
                }
            }
            Ok(x)
        })?;
        let x = self.conv_out.forward(&self.norm_out.forward(&self.mid.forward(&x, s)?)?.silu()?, s)?;
        // The second half says how unsure it is.
        let x = self.post.forward(&x, s)?.narrow(1, 0, 16)?;
        let row = |v: &[f32]| Tensor::from_slice(v, (1, 16, 1, 1), device);
        x.broadcast_sub(&row(&MEAN)?)?.broadcast_div(&row(&STD)?)
    }
}

/// What `shrink` makes of a picture, `scale` pixels to one, from bands of about `area`
/// latent pixels. Each band also gets the `reach` latent rows that its edges depend on.
pub(crate) fn shrink_in_bands(
    picture: &Tensor,
    (scale, reach): (usize, usize),
    area: usize,
    device: &Device,
    shrink: impl Fn(&Tensor) -> Result<Tensor>,
) -> Result<Tensor> {
    let (_, _, h, w) = picture.dims4()?;
    if h % scale != 0 || w % scale != 0 {
        candle_core::bail!("a picture of {w} x {h} cannot be cut into squares of {scale}")
    }
    let (h, w) = (h / scale, w / scale);
    let rows = (area / w).saturating_sub(2 * reach).clamp(8.min(h), h);
    let mut parts = Vec::with_capacity(h.div_ceil(rows));
    for top in (0..h).step_by(rows) {
        let bottom = (top + rows).min(h);
        let (from, to) = (top.saturating_sub(reach), (bottom + reach).min(h));
        let x = picture.narrow(2, from * scale, (to - from) * scale)?.to_device(device)?.to_dtype(DType::F32)?.contiguous()?;
        parts.push(shrink(&x)?.narrow(2, top - from, bottom - top)?.contiguous()?);
        device.synchronize()?;
    }
    Tensor::cat(&parts, 2)
}

/// (1, 3, h, w) from -1 to 1, as rows of RGB bytes.
pub fn to_rgb(x: &Tensor) -> Result<Vec<u8>> {
    let x = ((x.squeeze(0)?.permute((1, 2, 0))? * 0.5)? + 0.5)?;
    // Cut off, not rounded, as Krea's code does.
    (x * 255.0)?.to_dtype(DType::U8)?.flatten_all()?.to_vec1()
}
