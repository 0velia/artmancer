//! The network that turns a tile of a blurred picture into a sharp one, in a single
//! step. It reads no text: what an empty prompt does was worked out by its makers for
//! 26 moments between sharp and noise, and is in the file as tables.

use candle_core::{DType, Device, Module, Result, Tensor, D};
use krea2::attention::attention;
use krea2::laps::note;
use krea2::linear::Linear;
use krea2::weights::Weights;

/// The moments the tables are for. The first files have only the last 19 of them.
pub const TIMES: [f64; 26] = [
    0.005, 0.01, 0.015, 0.02, 0.025, 0.035, 0.05, 0.07, 0.086, 0.1, 0.118, 0.134, 0.15, 0.17, 0.18, 0.1885, 0.207, 0.21, 0.2255, 0.244, 0.27, 0.278, 0.3, 0.312, 0.346,
    0.38,
];

#[derive(Clone, Debug)]
pub struct Config {
    pub dim: usize,
    pub head_dim: usize,
    pub layers: usize,
    /// Pairs that turn with the row, and as many with the column. Those before them
    /// belong to time, where a picture is always at 0.
    pub pairs: usize,
    /// Keep the matrices as Q8 or int8, about 4 GB.
    pub squeeze: bool,
}

impl Config {
    pub fn kandinsky_4b() -> Self {
        Self { dim: 2560, head_dim: 128, layers: 50, pairs: 24, squeeze: true }
    }
}

/// Attention scores held at once where flash attention does not work.
const MAX_SCORES: usize = 1 << 28;

fn norm(x: &Tensor) -> Result<Tensor> {
    let x = x.to_dtype(DType::F32)?;
    let x = x.broadcast_sub(&x.mean_keepdim(D::Minus1)?)?;
    x.broadcast_div(&(x.sqr()?.mean_keepdim(D::Minus1)? + 1e-5)?.sqrt()?)
}

fn rms(x: &Tensor, scale: &Tensor) -> Result<Tensor> {
    let y = x.to_dtype(DType::F32)?;
    let y = y.broadcast_div(&(y.sqr()?.mean_keepdim(D::Minus1)? + f32::EPSILON as f64)?.sqrt()?)?;
    y.broadcast_mul(scale)?.to_dtype(x.dtype())
}

#[derive(Clone)]
struct Block {
    qkv: [Linear; 3],
    out: Linear,
    up: Linear,
    down: Linear,
    norms: [Tensor; 2],
    /// For each moment: shift, scale and gate of the attention, then of the
    /// feed-forward part.
    ada: Tensor,
    /// For each moment, what the empty prompt adds.
    words: Tensor,
}

impl Block {
    /// `times` is one row for each moment, for files that still have the layer behind the
    /// tables.
    fn load(w: &mut Weights, block: usize, times: &Tensor, squeeze: Option<&Device>, dtype: DType) -> Result<Self> {
        let at = format!("visual_transformer_blocks.{block}");
        let mut linear = |part: &str, bias: bool| {
            let name = format!("{at}.{part}");
            let bias = if bias { Some(w.take(&format!("{name}.bias"), dtype)?) } else { None };
            let weight = format!("{name}.weight");
            Ok::<_, candle_core::Error>(match squeeze {
                Some(device) => Linear::load(w, &weight, device)?.with_bias(bias),
                None => Linear::new(w.take(&weight, dtype)?, bias),
            })
        };
        let qkv = [linear("self_attention.to_query", true)?, linear("self_attention.to_key", true)?, linear("self_attention.to_value", true)?];
        let (out, up, down) = (linear("self_attention.out_layer", true)?, linear("feed_forward.in_layer", false)?, linear("feed_forward.out_layer", false)?);
        let written_out = w.has(&format!("{at}.visual_modulation_table"));
        let mut plain = |part: &str| w.take(&format!("{at}.{part}"), DType::F32);
        let ada = if written_out {
            plain("visual_modulation_table")?
        } else {
            let layer = Linear::new(plain("visual_modulation.out_layer.weight")?, Some(plain("visual_modulation.out_layer.bias")?));
            let all = layer.forward(&times.silu()?.unsqueeze(0)?)?.squeeze(0)?;
            // The middle third belongs to the text, which `words` has already.
            let third = all.dim(1)? / 3;
            Tensor::cat(&[all.narrow(1, 0, third)?, all.narrow(1, 2 * third, third)?], 1)?
        };
        Ok(Self {
            qkv,
            out,
            up,
            down,
            norms: [plain("self_attention.query_norm.weight")?, plain("self_attention.key_norm.weight")?],
            ada,
            words: plain("xattn_bias_table")?,
        })
    }

    fn to_device(&self, d: &Device) -> Result<Self> {
        let [q, k, v] = &self.qkv;
        Ok(Self {
            qkv: [q.to_device(d)?, k.to_device(d)?, v.to_device(d)?],
            out: self.out.to_device(d)?,
            up: self.up.to_device(d)?,
            down: self.down.to_device(d)?,
            norms: [self.norms[0].to_device(d)?, self.norms[1].to_device(d)?],
            ada: self.ada.to_device(d)?,
            words: self.words.to_device(d)?,
        })
    }

    /// `x` is (1, tokens, dim) and stays in f32 from block to block.
    fn forward(&self, x: &Tensor, moment: usize, (cos, sin): &(Tensor, Tensor), head_dim: usize, dtype: DType) -> Result<Tensor> {
        let (b, len, dim) = x.dims3()?;
        let ada = self.ada.get(moment)?.reshape((6, dim))?;
        let enter = |x: &Tensor, part: usize| norm(x)?.broadcast_mul(&(ada.get(3 * part + 1)? + 1.0)?)?.broadcast_add(&ada.get(3 * part)?)?.to_dtype(dtype);
        let add = |x: &Tensor, y: Tensor, part: usize| x + y.to_dtype(DType::F32)?.broadcast_mul(&ada.get(3 * part + 2)?)?;

        let y = enter(x, 0)?;
        let part = |i: usize| self.qkv[i].forward(&y)?.reshape((b, len, dim / head_dim, head_dim))?.transpose(1, 2)?.contiguous();
        let (q, k, v) = (rms(&part(0)?, &self.norms[0])?, rms(&part(1)?, &self.norms[1])?, part(2)?);
        let y = attention(&turn(&q, cos, sin)?, &turn(&k, cos, sin)?, &v, MAX_SCORES)?;
        let x = add(x, self.out.forward(&y.contiguous()?)?, 0)?;
        let x = x.broadcast_add(&self.words.get(moment)?)?;
        let y = self.down.forward(&self.up.forward(&enter(&x, 1)?)?.gelu_erf()?)?;
        add(&x, y, 1)
    }
}

/// Cosines and sines, (tokens, pairs), without those of time.
fn positions(cfg: &Config, rows: usize, cols: usize, device: &Device) -> Result<(Tensor, Tensor)> {
    let speeds: Vec<f64> = (0..cfg.pairs).map(|i| (-(1e4f64.ln()) * i as f64 / cfg.pairs as f64).exp()).collect();
    let mut angles = Vec::with_capacity(rows * cols * 2 * cfg.pairs);
    for y in 0..rows {
        for x in 0..cols {
            for at in [y, x] {
                angles.extend(speeds.iter().map(|s| (at as f64 * s) as f32));
            }
        }
    }
    let angles = Tensor::from_vec(angles, (rows * cols, 2 * cfg.pairs), device)?;
    Ok((angles.cos()?, angles.sin()?))
}

/// Turns the last pairs of `x` (batch, heads, tokens, dim), and leaves those of time.
fn turn(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    let (b, h, l, d) = x.dims4()?;
    let turned = 2 * cos.dim(1)?;
    let pairs = x.narrow(3, d - turned, turned)?.to_dtype(DType::F32)?.reshape((b, h, l, turned / 2, 2))?;
    let (re, im) = (pairs.narrow(4, 0, 1)?.squeeze(4)?, pairs.narrow(4, 1, 1)?.squeeze(4)?);
    let new_re = (re.broadcast_mul(cos)? - im.broadcast_mul(sin)?)?;
    let new_im = (re.broadcast_mul(sin)? + im.broadcast_mul(cos)?)?;
    let new = Tensor::stack(&[new_re, new_im], 4)?.reshape((b, h, l, turned))?.to_dtype(x.dtype())?;
    Tensor::cat(&[x.narrow(3, 0, d - turned)?, new], 3)
}

pub struct Dit {
    cfg: Config,
    dtype: DType,
    /// Which of `TIMES` its tables begin with.
    first: usize,
    picture_in: Linear,
    blocks: Vec<Block>,
    /// For each moment, shift and scale of the way out.
    leave: Tensor,
    picture_out: Linear,
}

impl Dit {
    /// `w` is on the CPU, and all of it stays there until `on` brings it to a card.
    /// `tell` hears how much is loaded, from 0 to 1.
    pub fn load(cfg: Config, w: &mut Weights, dtype: DType, device: &Device, mut tell: impl FnMut(f32)) -> Result<Self> {
        let squeeze = cfg.squeeze.then_some(device);
        let times = w.take("time_embed_table", DType::F32)?;
        let first = match times.dim(0)? {
            26 => 0,
            19 => 7,
            n => candle_core::bail!("this Kandinsky file is of an unknown kind, with {n} moments"),
        };
        let blocks = (0..cfg.layers)
            .map(|i| {
                tell(i as f32 / cfg.layers as f32);
                Block::load(w, i, &times, squeeze, dtype)
            })
            .collect::<Result<_>>()?;
        note(format!("reading the upscaler {:.1} s, converting {:.1} s", w.time.reading.as_secs_f32(), w.time.converting.as_secs_f32()));
        let mut linear = |name: &str| -> Result<Linear> {
            let mut get = |part: &str| w.take(&format!("{name}.{part}"), DType::F32);
            Ok(Linear::new(get("weight")?, Some(get("bias")?)))
        };
        let (picture_in, picture_out) = (linear("visual_embeddings.in_layer")?, linear("out_layer.out_layer")?);
        let out = linear("out_layer.modulation.out_layer")?;
        let leave = out.forward(&times.silu()?.unsqueeze(0)?)?.squeeze(0)?;
        let rest: Vec<&str> = w.unused().collect();
        if let Some(first) = rest.first() {
            note(format!("left out {} parts of the upscaler's file, such as {first}", rest.len()));
        }
        Ok(Self { cfg, dtype, first, picture_in, blocks, leave, picture_out })
    }

    pub fn layers(&self) -> usize {
        self.blocks.len()
    }

    /// The whole network on a card, to use it for many tiles. It takes the size of
    /// the file there.
    pub fn on(&self, d: &Device) -> Result<Self> {
        Ok(Self {
            cfg: self.cfg.clone(),
            dtype: self.dtype,
            first: self.first,
            picture_in: self.picture_in.to_device(d)?,
            blocks: self.blocks.iter().map(|b| b.to_device(d)).collect::<Result<_>>()?,
            leave: self.leave.to_device(d)?,
            picture_out: self.picture_out.to_device(d)?,
        })
    }

    /// `x` is (height, width, channels), `moment` a place in `TIMES`. Layers that are
    /// not where `x` is are copied for their turn. `tell` hears how many blocks are
    /// done, and stops the work by returning false.
    pub fn forward(&self, x: &Tensor, moment: usize, mut tell: impl FnMut(usize) -> bool) -> Result<Option<Tensor>> {
        let Some(moment) = moment.checked_sub(self.first) else { candle_core::bail!("this Kandinsky file is an older one, without the lowest values") };
        let device = x.device();
        let (h, w, c) = x.dims3()?;
        let (rows, cols) = (h / 2, w / 2);
        let x = x.reshape((rows, 2, cols, 2, c))?.permute((0, 2, 1, 3, 4))?.reshape((1, rows * cols, 4 * c))?;
        let mut x = self.picture_in.to_device(device)?.forward(&x.to_dtype(DType::F32)?)?;
        let places = positions(&self.cfg, rows, cols, device)?;
        for (i, block) in self.blocks.iter().enumerate() {
            if !tell(i) {
                return Ok(None);
            }
            x = block.to_device(device)?.forward(&x, moment, &places, self.cfg.head_dim, self.dtype)?;
        }
        let leave = self.leave.get(moment)?.to_device(device)?.reshape((2, self.cfg.dim))?;
        let x = norm(&x)?.broadcast_mul(&(leave.get(1)? + 1.0)?)?.broadcast_add(&leave.get(0)?)?;
        let x = self.picture_out.to_device(device)?.forward(&x)?;
        // On the way out the channels come first, unlike on the way in.
        Ok(Some(x.reshape((rows, cols, (), 2, 2))?.permute((0, 3, 1, 4, 2))?.reshape((h, w, ()))?))
    }
}
