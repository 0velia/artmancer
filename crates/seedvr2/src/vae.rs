//! SeedVR2's own video autoencoder, for a single picture.
//!
//! Its convolutions also look back in time. Before the first frame they see copies
//! of it, so for one picture a kernel is the sum of its slices in time, and the
//! whole network has only two dimensions.

use candle_core::{DType, Device, Result, Tensor};
use krea2::attention::attention;
use krea2::conv::{Conv, GroupNorm};
use krea2::laps::lap;
use krea2::weights::Weights;

/// Latents are multiplied by this for the network that works on them.
pub const SCALE: f64 = 0.9152;

struct Loader<'a> {
    w: &'a mut Weights,
    groups: usize,
    device: &'a Device,
}

impl Loader<'_> {
    fn get(&mut self, name: &str) -> Result<Tensor> {
        self.w.take(name, DType::F32)?.to_device(self.device)
    }

    fn conv(&mut self, name: &str) -> Result<Conv> {
        let weight = self.get(&format!("{name}.weight"))?.sum(2)?;
        Ok(Conv { weight, bias: self.get(&format!("{name}.bias"))?.reshape((1, (), 1, 1))? })
    }

    fn norm(&mut self, name: &str) -> Result<GroupNorm> {
        let mut get = |part| self.get(&format!("{name}.{part}"))?.reshape((1, (), 1, 1));
        Ok(GroupNorm { scale: get("weight")?, shift: get("bias")?, groups: self.groups })
    }

    fn res(&mut self, name: &str) -> Result<Res> {
        let short = format!("{name}.conv_shortcut");
        Ok(Res {
            norm1: self.norm(&format!("{name}.norm1"))?,
            conv1: self.conv(&format!("{name}.conv1"))?,
            norm2: self.norm(&format!("{name}.norm2"))?,
            conv2: self.conv(&format!("{name}.conv2"))?,
            shortcut: if self.w.has(&format!("{short}.weight")) { Some(self.conv(&short)?) } else { None },
        })
    }

    fn middle(&mut self, side: &str) -> Result<(Res, Attn, Res)> {
        let name = format!("{side}.mid_block.attentions.0");
        let mut linear = |part: &str| -> Result<(Tensor, Tensor)> {
            let mut get = |kind| self.get(&format!("{name}.{part}.{kind}"));
            Ok((get("weight")?.t()?.contiguous()?, get("bias")?))
        };
        let (q, k, v, out) = (linear("to_q")?, linear("to_k")?, linear("to_v")?, linear("to_out.0")?);
        let attn = Attn { norm: self.norm(&format!("{name}.group_norm"))?, q, k, v, out };
        Ok((self.res(&format!("{side}.mid_block.resnets.0"))?, attn, self.res(&format!("{side}.mid_block.resnets.1"))?))
    }

    /// The conv that makes four times the channels, which then become twice the size.
    fn grow(&mut self, name: &str) -> Result<Conv> {
        let (mut weight, mut bias) = (self.get(&format!("{name}.weight"))?, self.get(&format!("{name}.bias"))?);
        let (many, channels) = (weight.dim(0)?, weight.dim(1)?);
        let frames = many / (4 * channels);
        // Two frames come out where it also grows in time. The first one counts.
        weight = weight.reshape((4, frames, channels, channels, 1, 1))?.narrow(1, 0, 1)?.contiguous()?.reshape((4 * channels, channels, 1, 1))?;
        bias = bias.reshape((4, frames, channels))?.narrow(1, 0, 1)?.contiguous()?.reshape((1, 4 * channels, 1, 1))?;
        Ok(Conv { weight, bias })
    }
}

struct Res {
    norm1: GroupNorm,
    conv1: Conv,
    norm2: GroupNorm,
    conv2: Conv,
    shortcut: Option<Conv>,
}

impl Res {
    fn forward(&self, x: &Tensor, strip: usize) -> Result<Tensor> {
        let mut y = x.clone();
        for (norm, conv) in [(&self.norm1, &self.conv1), (&self.norm2, &self.conv2)] {
            y = norm.silu(&y)?;
            lap("norms")?;
            y = conv.forward(&y, strip)?;
            lap("convolutions")?;
        }
        let y = match &self.shortcut {
            Some(s) => y + s.forward(x, strip)?,
            None => y + x,
        };
        lap("shortcuts")?;
        y
    }
}

struct Attn {
    norm: GroupNorm,
    q: (Tensor, Tensor),
    k: (Tensor, Tensor),
    v: (Tensor, Tensor),
    out: (Tensor, Tensor),
}

impl Attn {
    fn forward(&self, x: &Tensor, strip: usize) -> Result<Tensor> {
        let (b, c, h, w) = x.dims4()?;
        let y = self.norm.forward(x)?.reshape((b * c, h * w))?.t()?.contiguous()?;
        let linear = |x: &Tensor, (weight, bias): &(Tensor, Tensor)| x.matmul(weight)?.broadcast_add(bias);
        let head = |l| linear(&y, l)?.reshape((b, 1, h * w, c));
        let y = attention(&head(&self.q)?, &head(&self.k)?, &head(&self.v)?, strip)?.reshape((h * w, c))?;
        let y = x + linear(&y, &self.out)?.t()?.contiguous()?.reshape((b, c, h, w))?;
        lap("attention")?;
        y
    }
}

pub struct Vae {
    encoder: Encoder,
    decoder: Decoder,
    strip: usize,
}

struct Encoder {
    conv_in: Conv,
    down: Vec<(Vec<Res>, Option<Conv>)>,
    mid: (Res, Attn, Res),
    norm_out: GroupNorm,
    conv_out: Conv,
}

/// Four times the channels, which become twice the size, then an ordinary conv.
struct Grow {
    more: Conv,
    conv: Conv,
}

struct Decoder {
    conv_in: Conv,
    mid: (Res, Attn, Res),
    up: Vec<(Vec<Res>, Option<Grow>)>,
    norm_out: GroupNorm,
    conv_out: Conv,
}

impl Vae {
    /// `strip` limits the memory of a convolution, in input values.
    pub fn load(w: &mut Weights, groups: usize, strip: usize, device: &Device) -> Result<Self> {
        let mut l = Loader { w, groups, device };
        let mut down = Vec::new();
        for i in 0..4 {
            let res = (0..2).map(|j| l.res(&format!("encoder.down_blocks.{i}.resnets.{j}"))).collect::<Result<_>>()?;
            down.push((res, if i < 3 { Some(l.conv(&format!("encoder.down_blocks.{i}.downsamplers.0.conv"))?) } else { None }));
        }
        let encoder = Encoder {
            conv_in: l.conv("encoder.conv_in")?,
            down,
            mid: l.middle("encoder")?,
            norm_out: l.norm("encoder.conv_norm_out")?,
            conv_out: l.conv("encoder.conv_out")?,
        };
        let mut up = Vec::new();
        for i in 0..4 {
            let res = (0..3).map(|j| l.res(&format!("decoder.up_blocks.{i}.resnets.{j}"))).collect::<Result<_>>()?;
            let name = format!("decoder.up_blocks.{i}.upsamplers.0");
            up.push((res, if i < 3 { Some(Grow { more: l.grow(&format!("{name}.upscale_conv"))?, conv: l.conv(&format!("{name}.conv"))? }) } else { None }));
        }
        let decoder = Decoder {
            conv_in: l.conv("decoder.conv_in")?,
            mid: l.middle("decoder")?,
            up,
            norm_out: l.norm("decoder.conv_norm_out")?,
            conv_out: l.conv("decoder.conv_out")?,
        };
        Ok(Self { encoder, decoder, strip })
    }

    /// (1, 3, h, w) from -1 to 1, to (1, 16, h/8, w/8).
    pub fn encode(&self, x: &Tensor) -> Result<Tensor> {
        let (e, s) = (&self.encoder, self.strip);
        let mut x = e.conv_in.forward(x, s)?;
        for (blocks, shrink) in &e.down {
            for r in blocks {
                x = r.forward(&x, s)?;
            }
            if let Some(conv) = shrink {
                x = halve(conv, &x, s)?;
            }
        }
        x = e.mid.2.forward(&e.mid.1.forward(&e.mid.0.forward(&x, s)?, s)?, s)?;
        let x = e.conv_out.forward(&e.norm_out.silu(&x)?, s)?;
        // The second half says how unsure it is.
        x.narrow(1, 0, x.dim(1)? / 2)?.contiguous()
    }

    /// The way back.
    pub fn decode(&self, x: &Tensor) -> Result<Tensor> {
        let (d, s) = (&self.decoder, self.strip);
        let x = d.conv_in.forward(x, s)?;
        let mut x = d.mid.2.forward(&d.mid.1.forward(&d.mid.0.forward(&x, s)?, s)?, s)?;
        for (blocks, grow) in &d.up {
            for r in blocks {
                x = r.forward(&x, s)?;
            }
            if let Some(Grow { more, conv }) = grow {
                let (b, c, h, w) = x.dims4()?;
                let y = more.forward(&x, s)?.reshape((b, 2, 2, c, h, w))?;
                x = y.permute((0, 3, 4, 1, 5, 2))?.contiguous()?.reshape((b, c, 2 * h, 2 * w))?;
                x = conv.forward(&x, s)?;
                lap("growing")?;
            }
        }
        d.conv_out.forward(&d.norm_out.silu(&x)?, s)
    }
}

/// Every second pixel, with one row and column of zeros after the last ones. Works
/// in strips, as `Conv::forward` does.
fn halve(conv: &Conv, x: &Tensor, strip: usize) -> Result<Tensor> {
    let (_, c, h, w) = x.dims4()?;
    let rows = (strip / (c * w)).clamp(2, h.max(2)) / 2 * 2;
    let mut parts = Vec::with_capacity(h.div_ceil(rows));
    for top in (0..h).step_by(rows) {
        let bottom = (top + rows).min(h);
        let to = (bottom + 1).min(h);
        let piece = x.narrow(2, top, to - top)?.contiguous()?.pad_with_zeros(2, 0, bottom + 1 - to)?.pad_with_zeros(3, 0, 1)?;
        parts.push(piece.conv2d(&conv.weight, 0, 2, 1, 1)?.broadcast_add(&conv.bias)?);
    }
    Tensor::cat(&parts, 2)
}
