//! The network that turns noise and a blurred picture into a sharp one, in a
//! single step. Picture and text have their own weights in every block, and meet
//! in the attention, window by window.

use std::f64::consts::PI;

use candle_core::{DType, Device, Module, Result, Tensor, D};
use krea2::attention::attention;
use krea2::laps::note;
use krea2::linear::Linear;
use krea2::weights::Weights;

use crate::windows::Windows;

#[derive(Clone, Debug)]
pub struct Config {
    pub dim: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub layers: usize,
    /// Keep the matrices as Q8 or int8, about 9 GB for the 7B model.
    pub squeeze: bool,
    /// Tokens worked on at once. Changes the memory, not the result.
    pub piece: usize,
}

impl Config {
    pub fn seedvr2_7b() -> Self {
        Self { dim: 3072, heads: 24, head_dim: 128, layers: 36, squeeze: true, piece: 16384 }
    }
}

const EPS: f64 = 1e-5;
/// Attention scores held at once where flash attention does not work.
const MAX_SCORES: usize = 1 << 28;

/// Divides by the root of the mean square, in f32.
fn rms(x: &Tensor) -> Result<Tensor> {
    let x = x.to_dtype(DType::F32)?;
    x.broadcast_div(&(x.sqr()?.mean_keepdim(D::Minus1)? + EPS)?.sqrt()?)
}

/// The weights of one of the two streams in a block.
#[derive(Clone)]
struct Stream {
    qkv: Linear,
    out: Linear,
    up: Linear,
    down: Linear,
    qnorm: Tensor,
    knorm: Tensor,
    /// Shift, scale and gate of the attention, then of the feed-forward part.
    ada: Tensor,
}

impl Stream {
    fn load(w: &mut Weights, block: usize, stream: &str, squeeze: Option<&Device>, dtype: DType) -> Result<Self> {
        let mut linear = |part: &str, bias: bool| {
            let name = format!("blocks.{block}.{part}");
            let bias = if bias { Some(w.take(&format!("{name}.bias"), dtype)?) } else { None };
            let weight = format!("{name}.weight");
            Ok::<_, candle_core::Error>(match squeeze {
                Some(device) => Linear::load(w, &weight, device)?.with_bias(bias),
                None => Linear::new(w.take(&weight, dtype)?, bias),
            })
        };
        let (qkv, out) = (linear(&format!("attn.proj_qkv.{stream}"), false)?, linear(&format!("attn.proj_out.{stream}"), true)?);
        let (up, down) = (linear(&format!("mlp.{stream}.proj_in"), true)?, linear(&format!("mlp.{stream}.proj_out"), true)?);
        let mut plain = |part: &str| w.take(&format!("blocks.{block}.{part}"), DType::F32);
        let parts = ["attn_shift", "attn_scale", "attn_gate", "mlp_shift", "mlp_scale", "mlp_gate"];
        let ada = parts.iter().map(|p| plain(&format!("ada.{stream}.{p}"))).collect::<Result<Vec<_>>>()?;
        Ok(Self {
            qkv,
            out,
            up,
            down,
            qnorm: plain(&format!("attn.norm_q.{stream}.weight"))?,
            knorm: plain(&format!("attn.norm_k.{stream}.weight"))?,
            ada: Tensor::stack(&ada, 0)?,
        })
    }

    fn to_device(&self, d: &Device) -> Result<Self> {
        Ok(Self {
            qkv: self.qkv.to_device(d)?,
            out: self.out.to_device(d)?,
            up: self.up.to_device(d)?,
            down: self.down.to_device(d)?,
            qnorm: self.qnorm.to_device(d)?,
            knorm: self.knorm.to_device(d)?,
            ada: self.ada.to_device(d)?,
        })
    }

    /// `x` made ready for the attention (`part` 0) or the feed-forward (1).
    fn enter(&self, x: &Tensor, time: &Tensor, part: usize) -> Result<Tensor> {
        let row = |i: usize| self.ada.get(3 * part + i)? + time.get(3 * part + i)?;
        rms(x)?.broadcast_mul(&row(1)?)?.broadcast_add(&row(0)?)?.to_dtype(x.dtype())
    }

    fn gate(&self, x: &Tensor, time: &Tensor, part: usize) -> Result<Tensor> {
        x.broadcast_mul(&(self.ada.get(3 * part + 2)? + time.get(3 * part + 2)?)?.to_dtype(x.dtype())?)
    }

    /// (batch, tokens, dim) to three of (batch, heads, tokens, head dim).
    fn qkv(&self, x: &Tensor, head_dim: usize) -> Result<[Tensor; 3]> {
        let (b, l, _) = x.dims3()?;
        let y = self.qkv.forward(x)?.reshape((b, l, 3, (), head_dim))?;
        let part = |i: usize| y.narrow(2, i, 1)?.squeeze(2)?.transpose(1, 2);
        let norm = |t: Tensor, scale: &Tensor| rms(&t)?.broadcast_mul(scale)?.to_dtype(x.dtype());
        Ok([norm(part(0)?, &self.qnorm)?, norm(part(1)?, &self.knorm)?, part(2)?])
    }

    /// Adds the feed-forward part, a piece at a time.
    fn feed(&self, x: &Tensor, time: &Tensor, piece: usize) -> Result<Tensor> {
        let len = x.dim(1)?;
        let mut parts = Vec::with_capacity(len.div_ceil(piece));
        for start in (0..len).step_by(piece) {
            let x = x.narrow(1, start, piece.min(len - start))?;
            let y = self.down.forward(&self.up.forward(&self.enter(&x, time, 1)?)?.gelu()?)?;
            parts.push((x + self.gate(&y, time, 1)?)?);
        }
        Tensor::cat(&parts, 1)
    }
}

#[derive(Clone)]
struct Block {
    picture: Stream,
    text: Stream,
}

/// Windows of one size, a handful at a time.
struct Batch {
    /// The places of their tokens in the picture, one window after the other.
    tokens: Tensor,
    count: usize,
    cos: Tensor,
    sin: Tensor,
}

/// How the picture is cut in one kind of layer.
struct Layout {
    batches: Vec<Batch>,
    /// Puts the tokens of all batches back in the order of the picture.
    back: Tensor,
    windows: usize,
}

impl Layout {
    fn new(cfg: &Config, (h, w): (usize, usize), text: usize, shifted: bool, device: &Device) -> Result<Self> {
        let windows = Windows::new(h, w, shifted);
        let mut batches = Vec::new();
        let mut back = vec![0u32; h * w];
        let mut place = 0;
        for ((rows, cols), list) in windows.by_size(w) {
            let (cos, sin) = positions(cfg.head_dim, rows, cols, device)?;
            for some in list.chunks((cfg.piece / (rows * cols + text)).max(1)) {
                let tokens = some.concat();
                for &t in &tokens {
                    back[t as usize] = place;
                    place += 1;
                }
                batches.push(Batch { tokens: Tensor::new(tokens, device)?, count: some.len(), cos: cos.clone(), sin: sin.clone() });
            }
        }
        Ok(Self { batches, back: Tensor::new(back, device)?, windows: windows.count() })
    }
}

/// Cosines and sines for one window, (tokens, pairs). Each axis runs from -1 to 1
/// inside the window. The first is time, where a picture is always at -1.
fn positions(head_dim: usize, rows: usize, cols: usize, device: &Device) -> Result<(Tensor, Tensor)> {
    let pairs = head_dim / 2 / 3 / 2;
    let speeds: Vec<f64> = (0..pairs).map(|i| PI * (1.0 + 127.0 * i as f64 / (pairs - 1) as f64)).collect();
    let at = |i: usize, n: usize| if n > 1 { 2.0 * i as f64 / (n - 1) as f64 - 1.0 } else { -1.0 };
    let (mut cos, mut sin) = (Vec::new(), Vec::new());
    for y in 0..rows {
        for x in 0..cols {
            for p in [-1.0, at(y, rows), at(x, cols)] {
                for s in &speeds {
                    cos.push((p * s).cos() as f32);
                    sin.push((p * s).sin() as f32);
                }
            }
        }
    }
    let shape = (rows * cols, 3 * pairs);
    Ok((Tensor::from_vec(cos, shape, device)?, Tensor::from_vec(sin, shape, device)?))
}

/// Turns the first pairs of `x` (batch, heads, tokens, dim), and leaves the rest.
fn turn(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    let (b, h, l, d) = x.dims4()?;
    let turned = 2 * cos.dim(1)?;
    let pairs = x.narrow(3, 0, turned)?.to_dtype(DType::F32)?.reshape((b, h, l, turned / 2, 2))?;
    let (re, im) = (pairs.narrow(4, 0, 1)?.squeeze(4)?, pairs.narrow(4, 1, 1)?.squeeze(4)?);
    let new_re = (re.broadcast_mul(cos)? - im.broadcast_mul(sin)?)?;
    let new_im = (re.broadcast_mul(sin)? + im.broadcast_mul(cos)?)?;
    let new = Tensor::stack(&[new_re, new_im], 4)?.reshape((b, h, l, turned))?.to_dtype(x.dtype())?;
    Tensor::cat(&[new, x.narrow(3, turned, d - turned)?], 3)
}

impl Block {
    fn to_device(&self, d: &Device) -> Result<Self> {
        Ok(Self { picture: self.picture.to_device(d)?, text: self.text.to_device(d)? })
    }

    fn forward(&self, cfg: &Config, x: &Tensor, text: &Tensor, time: &Tensor, layout: &Layout) -> Result<(Tensor, Tensor)> {
        let (len, dim) = (text.dim(1)?, cfg.dim);
        let words = self.text.qkv(&self.text.enter(text, time, 0)?, cfg.head_dim)?;
        let mut parts = Vec::with_capacity(layout.batches.len());
        let mut heard: Option<Tensor> = None;
        for batch in &layout.batches {
            let n = batch.count;
            // Every window has all of the text behind its own tokens.
            let with_words = |t: Tensor, words: &Tensor| {
                let (_, heads, l, d) = words.dims4()?;
                Tensor::cat(&[t, words.expand((n, heads, l, d))?.contiguous()?], 2)
            };
            let own = x.index_select(&batch.tokens, 1)?;
            let y = self.picture.enter(&own, time, 0)?.reshape((n, (), dim))?;
            let tokens = y.dim(1)?;
            let [q, k, v] = self.picture.qkv(&y, cfg.head_dim)?;
            let (q, k) = (turn(&q, &batch.cos, &batch.sin)?, turn(&k, &batch.cos, &batch.sin)?);
            let y = attention(&with_words(q, &words[0])?, &with_words(k, &words[1])?, &with_words(v, &words[2])?, MAX_SCORES)?;
            // The text takes the mean of what it hears in all windows.
            let sum = y.narrow(1, tokens, len)?.to_dtype(DType::F32)?.sum_keepdim(0)?;
            heard = Some(match heard {
                Some(h) => (h + sum)?,
                None => sum,
            });
            let y = self.picture.out.forward(&y.narrow(1, 0, tokens)?.contiguous()?)?.reshape((1, n * tokens, dim))?;
            parts.push((own + self.picture.gate(&y, time, 0)?)?);
        }
        let x = Tensor::cat(&parts, 1)?;
        drop(parts);
        let x = x.index_select(&layout.back, 1)?;
        let Some(heard) = heard else { candle_core::bail!("an empty picture") };
        let heard = (heard / layout.windows as f64)?.to_dtype(text.dtype())?;
        let text = (text + self.text.gate(&self.text.out.forward(&heard)?, time, 0)?)?;
        Ok((self.picture.feed(&x, time, cfg.piece)?, self.text.feed(&text, time, cfg.piece)?))
    }
}

pub struct Dit {
    cfg: Config,
    device: Device,
    dtype: DType,
    /// All layers wait in main memory. With a single step each one is needed once,
    /// so it is copied for its turn.
    picture_in: Linear,
    text_in: Linear,
    time: [Linear; 3],
    blocks: Vec<Block>,
    picture_out: Linear,
}

impl Dit {
    /// `w` has the official names and is on the CPU. `tell` hears how much is
    /// loaded, from 0 to 1.
    pub fn load(cfg: Config, w: &mut Weights, dtype: DType, device: &Device, mut tell: impl FnMut(f32)) -> Result<Self> {
        let squeeze = cfg.squeeze.then_some(device);
        let blocks = (0..cfg.layers)
            .map(|i| {
                tell(i as f32 / cfg.layers as f32);
                Ok(Block { picture: Stream::load(w, i, "vid", squeeze, dtype)?, text: Stream::load(w, i, "txt", squeeze, dtype)? })
            })
            .collect::<Result<_>>()?;
        note(format!("reading the upscaler {:.1} s, converting {:.1} s", w.time.reading.as_secs_f32(), w.time.converting.as_secs_f32()));
        // The little that is left stays exact, as it costs next to nothing.
        let mut linear = |name: &str| -> Result<Linear> {
            let mut get = |part: &str| w.take(&format!("{name}.{part}"), DType::F32);
            Ok(Linear::new(get("weight")?, Some(get("bias")?)))
        };
        let (picture_in, picture_out, text_in) = (linear("vid_in.proj")?, linear("vid_out.proj")?, linear("txt_in")?);
        let time = [linear("emb_in.proj_in")?, linear("emb_in.proj_hid")?, linear("emb_in.proj_out")?];
        // Everything the network needs was there. Some files list the speeds of the
        // positions too, which are worked out here, and those for ComfyUI bring the
        // texts, which this crate has already.
        let known = |n: &str| n.ends_with("rope.freqs") || ["positive_conditioning", "negative_conditioning"].contains(&n);
        let rest: Vec<&str> = w.unused().filter(|n| !known(n)).collect();
        if let Some(first) = rest.first() {
            note(format!("left out {} parts of the upscaler's file, such as {first}", rest.len()));
        }
        Ok(Self { cfg, device: device.clone(), dtype, picture_in, text_in, time, blocks, picture_out })
    }

    pub fn dim(&self) -> usize {
        self.cfg.dim
    }

    pub fn layers(&self) -> usize {
        self.blocks.len()
    }

    /// `x` is (height, width, channels), `text` (tokens, width). `tell` hears how
    /// many blocks are done, and stops the work by returning false.
    pub fn forward(&self, x: &Tensor, text: &Tensor, time: f64, mut tell: impl FnMut(usize) -> bool) -> Result<Option<Tensor>> {
        let (h, w, c) = x.dims3()?;
        let (rows, cols) = (h / 2, w / 2);
        let x = x.reshape((rows, 2, cols, 2, c))?.permute((0, 2, 1, 3, 4))?.reshape((1, rows * cols, 4 * c))?;
        let mut x = self.picture_in.to_device(&self.device)?.forward(&x.to_dtype(DType::F32)?)?.to_dtype(self.dtype)?;
        let mut text = self.text_in.to_device(&self.device)?.forward(&text.to_dtype(DType::F32)?.unsqueeze(0)?)?.to_dtype(self.dtype)?;

        let angles: Vec<f64> = (0..128).map(|i| time * (-(1e4f64.ln()) * i as f64 / 128.0).exp()).collect();
        let wave: Vec<f32> = angles.iter().map(|a| a.sin() as f32).chain(angles.iter().map(|a| a.cos() as f32)).collect();
        let [a, b, z] = &self.time;
        let (a, b, z) = (a.to_device(&self.device)?, b.to_device(&self.device)?, z.to_device(&self.device)?);
        let wave = a.forward(&Tensor::from_vec(wave, (1, 1, 256), &self.device)?)?.silu()?;
        // One row for each of: attention's shift, scale and gate, the same for feed-forward.
        let time = z.forward(&b.forward(&wave)?.silu()?)?.reshape((self.cfg.dim, 6))?.t()?.contiguous()?;

        let layout = |shifted| Layout::new(&self.cfg, (rows, cols), text.dim(1)?, shifted, &self.device);
        let layouts = [layout(false)?, layout(true)?];
        for (i, block) in self.blocks.iter().enumerate() {
            if !tell(i) {
                return Ok(None);
            }
            (x, text) = block.to_device(&self.device)?.forward(&self.cfg, &x, &text, &time, &layouts[i % 2])?;
        }
        let x = self.picture_out.to_device(&self.device)?.forward(&x.to_dtype(DType::F32)?)?;
        let c = x.dim(2)? / 4;
        Ok(Some(x.reshape((rows, cols, 2, 2, c))?.permute((0, 2, 1, 3, 4))?.reshape((h, w, c))?))
    }
}
