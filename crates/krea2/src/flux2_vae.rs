//! Turns a latent into a picture: the decoder of the FLUX.2 VAE or of its smaller version,
//! for MOSS-Image, and of the FLUX.1 VAE, for Z-Image. Follows the diffusers library (Apache-2.0).

use candle_core::{DType, Device, Result, Tensor};

use crate::attention::attention;
use crate::conv::{Conv, GroupNorm};
use crate::weights::Weights;

const GROUPS: usize = 32;
/// What the latent of FLUX.1 is measured in.
pub const FLUX1_SCALE: f64 = 0.3611;
pub const FLUX1_SHIFT: f64 = 0.1159;

/// The name in ComfyUI's file (the original one) for a name in the official file.
pub fn comfy_name(official: &str, blocks: usize) -> String {
    let (half, rest) = match (official.strip_prefix("decoder."), official.strip_prefix("encoder.")) {
        (Some(rest), _) => ("decoder", rest),
        (_, Some(rest)) => ("encoder", rest),
        _ => return official.to_string(),
    };
    let rest = rest.replace("conv_norm_out", "norm_out").replace("conv_shortcut", "nin_shortcut");
    let parts: Vec<&str> = rest.split('.').collect();
    let new = match parts[0] {
        "mid_block" if parts[1] == "attentions" => {
            let part = match parts[3] {
                "group_norm" => "norm",
                "to_out" => "proj_out",
                other => other.strip_prefix("to_").expect("a part of attention"),
            };
            format!("mid.attn_1.{part}.{}", parts[parts.len() - 1])
        }
        "mid_block" => format!("mid.block_{}.{}", if parts[2] == "0" { 1 } else { 2 }, parts[3..].join(".")),
        "down_blocks" if parts[2] == "downsamplers" => format!("down.{}.downsample.{}", parts[1], parts[4..].join(".")),
        "down_blocks" => format!("down.{}.block.{}", parts[1], parts[3..].join(".")),
        "up_blocks" => {
            // Counted from the picture's side.
            let block = blocks - 1 - parts[1].parse::<usize>().expect("a number");
            if parts[2] == "upsamplers" { format!("up.{block}.upsample.{}", parts[4..].join(".")) } else { format!("up.{block}.block.{}", parts[3..].join(".")) }
        }
        _ => rest,
    };
    format!("{half}.{new}")
}

struct Loader<'a> {
    w: &'a mut Weights,
    /// How many blocks make the picture larger, if the names are ComfyUI's.
    comfy: Option<usize>,
    device: &'a Device,
}

impl Loader<'_> {
    fn name(&self, official: &str) -> String {
        let name = self.comfy.map_or_else(|| official.to_string(), |blocks| comfy_name(official, blocks));
        // The original file counts these to the two halves.
        let half = if name.starts_with("post_quant_conv") { "decoder" } else { "encoder" };
        if name.contains("quant_conv") && !self.w.has(&name) { format!("{half}.{name}") } else { name }
    }

    fn has(&self, official: &str) -> bool {
        self.w.has(&self.name(official))
    }

    fn get(&mut self, official: &str) -> Result<Tensor> {
        self.w.take(&self.name(official), DType::F32)?.to_device(self.device)
    }

    fn conv(&mut self, name: &str) -> Result<Conv> {
        let mut weight = self.get(&format!("{name}.weight"))?;
        if weight.rank() == 2 {
            weight = weight.unsqueeze(2)?.unsqueeze(3)?;
        }
        Ok(Conv { weight, bias: self.get(&format!("{name}.bias"))?.reshape((1, (), 1, 1))? })
    }

    fn norm(&mut self, name: &str) -> Result<GroupNorm> {
        let mut get = |part: &str| self.get(&format!("{name}.{part}"))?.reshape((1, (), 1, 1));
        Ok(GroupNorm { scale: get("weight")?, shift: get("bias")?, groups: GROUPS })
    }

    fn res(&mut self, name: &str) -> Result<Res> {
        let short = format!("{name}.conv_shortcut");
        Ok(Res {
            norm1: self.norm(&format!("{name}.norm1"))?,
            conv1: self.conv(&format!("{name}.conv1"))?,
            norm2: self.norm(&format!("{name}.norm2"))?,
            conv2: self.conv(&format!("{name}.conv2"))?,
            shortcut: if self.has(&format!("{short}.weight")) { Some(self.conv(&short)?) } else { None },
        })
    }
}

impl Loader<'_> {
    /// Attention between two residual blocks, as in both halves.
    fn middle(&mut self, half: &str) -> Result<(Res, Attn, Res)> {
        let attn = format!("{half}.mid_block.attentions.0");
        let attn = Attn {
            norm: self.norm(&format!("{attn}.group_norm"))?,
            ask: [self.conv(&format!("{attn}.to_q"))?, self.conv(&format!("{attn}.to_k"))?, self.conv(&format!("{attn}.to_v"))?],
            out: self.conv(&format!("{attn}.to_out.0"))?,
        };
        Ok((self.res(&format!("{half}.mid_block.resnets.0"))?, attn, self.res(&format!("{half}.mid_block.resnets.1"))?))
    }

    fn measure(&mut self) -> Result<Measure> {
        let mean = self.get("bn.running_mean")?.reshape((1, (), 1, 1))?;
        Ok((mean, (self.get("bn.running_var")? + 1e-4)?.sqrt()?.reshape((1, (), 1, 1))?))
    }

    /// The residual blocks of one step.
    fn blocks(&mut self, at: &str) -> Result<Vec<Res>> {
        let mut res = Vec::new();
        while self.has(&format!("{at}.resnets.{}.norm1.weight", res.len())) {
            res.push(self.res(&format!("{at}.resnets.{}", res.len()))?);
        }
        Ok(res)
    }
}

/// Both (1, channels, 1, 1): what the latent of FLUX.2 is measured in.
type Measure = (Tensor, Tensor);

struct Res {
    norm1: GroupNorm,
    conv1: Conv,
    norm2: GroupNorm,
    conv2: Conv,
    shortcut: Option<Conv>,
}

/// Norm, SiLU and convolution. Only `x` and the result are ever there as a whole: at
/// full size, each is some gigabytes. `finish` as in `Conv::in_pieces`.
fn step(norm: &GroupNorm, conv: &Conv, x: &Tensor, strip: usize, finish: impl Fn(Tensor, usize) -> Result<Tensor>) -> Result<Tensor> {
    let (_, _, h, w) = x.dims4()?;
    let norm = norm.measured(x)?;
    conv.in_pieces((h, w), strip, |from, to| norm.silu(&x.narrow(2, from, to - from)?), finish)
}

impl Res {
    fn forward(&self, x: &Tensor, strip: usize) -> Result<Tensor> {
        let y = step(&self.norm1, &self.conv1, x, strip, |y, _| Ok(y))?;
        step(&self.norm2, &self.conv2, &y, strip, |y, top| {
            let x = x.narrow(2, top, y.dim(2)?)?;
            match &self.shortcut {
                Some(s) => y + s.forward(&x.contiguous()?, strip)?,
                None => y + x,
            }
        })
    }
}

struct Attn {
    norm: GroupNorm,
    ask: [Conv; 3],
    out: Conv,
}

impl Attn {
    fn forward(&self, x: &Tensor, strip: usize) -> Result<Tensor> {
        let (b, c, h, w) = x.dims4()?;
        let y = self.norm.forward(x)?;
        let part = |i: usize| self.ask[i].forward(&y, strip)?.reshape((b, 1, c, h * w))?.transpose(2, 3);
        let y = attention(&part(0)?, &part(1)?, &part(2)?, strip)?;
        x + self.out.forward(&y.transpose(1, 2)?.contiguous()?.reshape((b, c, h, w))?, strip)?
    }
}

pub struct Decoder {
    measure: Option<Measure>,
    post: Option<Conv>,
    conv_in: Conv,
    mid: (Res, Attn, Res),
    /// Residual blocks, then a doubling of the size in all but the last.
    up: Vec<(Vec<Res>, Option<Conv>)>,
    norm_out: GroupNorm,
    conv_out: Conv,
    strip: usize,
}

impl Decoder {
    /// Takes the official file or ComfyUI's. `strip` limits the memory.
    pub fn load(w: &mut Weights, strip: usize, device: &Device) -> Result<Self> {
        let count = |start: &str, end: &str| (0..).take_while(|i| w.has(&format!("{start}.{i}.{end}.0.norm1.weight"))).count();
        let (comfy, official) = (count("decoder.up", "block"), count("decoder.up_blocks", "resnets"));
        let mut l = Loader { w, comfy: (comfy > 0).then_some(comfy), device };
        let newer = l.has("bn.running_mean");
        let measure = if newer { Some(l.measure()?) } else { None };
        let conv_in = l.conv("decoder.conv_in")?;
        let mut up = Vec::new();
        for i in 0..comfy.max(official) {
            let at = format!("decoder.up_blocks.{i}");
            let res = l.blocks(&at)?;
            let grow = format!("{at}.upsamplers.0.conv");
            up.push((res, if l.has(&format!("{grow}.weight")) { Some(l.conv(&grow)?) } else { None }));
        }
        Ok(Self {
            measure,
            post: if l.has("post_quant_conv.weight") { Some(l.conv("post_quant_conv")?) } else { None },
            conv_in,
            mid: l.middle("decoder")?,
            up,
            norm_out: l.norm("decoder.conv_norm_out")?,
            conv_out: l.conv("decoder.conv_out")?,
            strip,
        })
    }

    /// (1, 128, h, w) to (1, 3, 16h, 16w), from -1 to 1. With FLUX.1, (1, 16, h, w) to
    /// (1, 3, 8h, 8w).
    pub fn decode(&self, latent: &Tensor) -> Result<Tensor> {
        self.smaller(latent, 1)
    }

    /// The picture from a latent `shrink` times smaller: quick, and good for a first look.
    pub fn smaller(&self, latent: &Tensor, shrink: usize) -> Result<Tensor> {
        let s = self.strip;
        let x = latent.to_dtype(DType::F32)?;
        let mut x = match &self.measure {
            // Four values for each channel make a square of 2 x 2.
            Some((mean, size)) => candle_nn::ops::pixel_shuffle(&x.broadcast_mul(size)?.broadcast_add(mean)?, 2)?,
            None => ((x / FLUX1_SCALE)? + FLUX1_SHIFT)?,
        };
        if shrink > 1 {
            x = x.avg_pool2d(shrink)?;
        }
        if let Some(post) = &self.post {
            x = post.forward(&x, s)?;
        }
        x = self.conv_in.forward(&x, s)?;
        x = self.mid.0.forward(&x, s)?;
        x = self.mid.1.forward(&x, s)?;
        x = self.mid.2.forward(&x, s)?;
        for (blocks, grow) in &self.up {
            for r in blocks {
                x = r.forward(&x, s)?;
            }
            if let Some(conv) = grow {
                let (_, _, h, w) = x.dims4()?;
                let small = x;
                x = conv.in_pieces(
                    (2 * h, 2 * w),
                    s,
                    |from, to| {
                        let (first, last) = (from / 2, to.div_ceil(2));
                        let large = small.narrow(2, first, last - first)?.contiguous()?.upsample_nearest2d(2 * (last - first), 2 * w)?;
                        large.narrow(2, from - 2 * first, to - from)?.contiguous()
                    },
                    |y, _| Ok(y),
                )?;
            }
        }
        step(&self.norm_out, &self.conv_out, &x, s, |y, _| Ok(y))?.clamp(-1f32, 1f32)
    }
}

/// The other way around, for pictures to edit or to start from.
pub struct Encoder {
    measure: Option<Measure>,
    conv_in: Conv,
    /// Residual blocks, then half the size in all but the last.
    down: Vec<(Vec<Res>, Option<Conv>)>,
    mid: (Res, Attn, Res),
    norm_out: GroupNorm,
    conv_out: Conv,
    after: Option<Conv>,
    strip: usize,
}

impl Encoder {
    /// Takes the official file or ComfyUI's. `strip` limits the memory.
    pub fn load(w: &mut Weights, strip: usize, device: &Device) -> Result<Self> {
        if !w.has("encoder.conv_in.weight") {
            candle_core::bail!("this VAE can only make images, not read them. Pick the full VAE for that")
        }
        let comfy = w.has("encoder.down.0.block.0.norm1.weight");
        let mut l = Loader { w, comfy: comfy.then_some(0), device };
        let newer = l.has("bn.running_mean");
        let measure = if newer { Some(l.measure()?) } else { None };
        let conv_in = l.conv("encoder.conv_in")?;
        let mut down = Vec::new();
        while l.has(&format!("encoder.down_blocks.{}.resnets.0.norm1.weight", down.len())) {
            let at = format!("encoder.down_blocks.{}", down.len());
            let (blocks, shrink) = (l.blocks(&at)?, format!("{at}.downsamplers.0.conv"));
            down.push((blocks, if l.has(&format!("{shrink}.weight")) { Some(l.conv(&shrink)?) } else { None }));
        }
        Ok(Self {
            measure,
            conv_in,
            down,
            mid: l.middle("encoder")?,
            norm_out: l.norm("encoder.conv_norm_out")?,
            conv_out: l.conv("encoder.conv_out")?,
            after: if l.has("quant_conv.weight") { Some(l.conv("quant_conv")?) } else { None },
            strip,
        })
    }

    /// (1, 3, 16h, 16w) from -1 to 1, to (1, 128, h, w). With FLUX.1, (1, 3, 8h, 8w) to
    /// (1, 16, h, w).
    pub fn encode(&self, picture: &Tensor) -> Result<Tensor> {
        let s = self.strip;
        let mut x = self.conv_in.forward(&picture.to_dtype(DType::F32)?.contiguous()?, s)?;
        for (blocks, shrink) in &self.down {
            for r in blocks {
                x = r.forward(&x, s)?;
            }
            if let Some(conv) = shrink {
                x = conv.halve(&x, s)?;
            }
        }
        x = self.mid.0.forward(&x, s)?;
        x = self.mid.1.forward(&x, s)?;
        x = self.mid.2.forward(&x, s)?;
        x = step(&self.norm_out, &self.conv_out, &x, s, |y, _| Ok(y))?;
        if let Some(after) = &self.after {
            x = after.forward(&x, s)?;
        }
        // The second half would say how sure it is.
        let x = x.narrow(1, 0, x.dim(1)? / 2)?.contiguous()?;
        match &self.measure {
            Some((mean, size)) => candle_nn::ops::pixel_unshuffle(&x, 2)?.broadcast_sub(mean)?.broadcast_div(size),
            None => (x - FLUX1_SHIFT)? * FLUX1_SCALE,
        }
    }
}
