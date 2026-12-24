//! Qwen3.5 as a writer of prompts, from 0.8B to 27B. Three of four layers have no
//! attention: they keep a table of what they read so far, forget a little of it with
//! every word and correct it with the new one ("gated delta net"). Follows the
//! transformers library (Apache-2.0).

use std::time::Instant;

use candle_core::{DType, Device, Module, Result, Tensor, D};

use crate::gpu;
use crate::laps::note;
use crate::linear::Linear;
use crate::pipeline::is_full;
use crate::text::{attend, causal_mask, put_in, root, Norm, Position};
use crate::vision::Sight;
use crate::weights::Weights;
use crate::write::Mind;

#[derive(Clone, Debug)]
pub struct Config {
    pub theta: f64,
    pub eps: f64,
    /// The width of a key in the tables. The rest can be seen from the file.
    pub key: usize,
    /// Attention scores held at once.
    pub max_scores: usize,
}

impl Config {
    pub fn usual() -> Self {
        Self { theta: 1e7, eps: 1e-6, key: 128, max_scores: 1 << 25 }
    }
}

/// Rows of the short convolution, which sees a word and the three before it.
const BEFORE: usize = 3;
/// Words whose corrections are worked out together.
const CHUNK: usize = 64;
/// Words that go through the layers together. A picture is a thousand of them, and all
/// at once would need a gigabyte beside the 9B, which leaves little of a card with 12.
const PIECE: usize = 256;
/// What reading and writing need beside the model on a graphics card.
const ROOM: usize = 1 << 30;

enum Mixer {
    Attention { q: Linear, k: Linear, v: Linear, o: Linear, q_norm: Norm, k_norm: Norm },
    Table { qkv: Linear, gate: Linear, correct: Linear, forget: Linear, o: Linear, conv: Tensor, forget_more: Tensor, speed: Tensor, norm: Norm },
}

struct Layer {
    norm1: Norm,
    mixer: Mixer,
    norm2: Norm,
    gate: Linear,
    up: Linear,
    down: Linear,
}

enum Remembered {
    /// Keys and values.
    Attention(Tensor, Tensor),
    /// The last rows before the convolution, and the table.
    Table(Tensor, Tensor),
}

/// What every layer remembers of the words so far.
#[derive(Default)]
pub struct Memory {
    words: usize,
    layers: Vec<Remembered>,
}

pub struct Qwen35 {
    cfg: Config,
    /// Stays on the CPU.
    embed: Tensor,
    layers: Vec<Layer>,
    norm: Norm,
    /// Only to write. Stays in main memory when the GPU has no room.
    head: Option<(Linear, Device)>,
    dtype: DType,
    device: Device,
}

/// Whether this file is a Qwen3.5, by its first layer.
pub fn is_here(w: &Weights) -> bool {
    root(w).is_ok_and(|r| w.has(&format!("{r}.layers.0.linear_attn.A_log")))
}

impl Qwen35 {
    /// To write. On a graphics card in 8 bits, whatever the file has.
    pub fn load(cfg: Config, w: &mut Weights, device: &Device) -> Result<Self> {
        let mut new = Self::reader(cfg, w, device)?;
        let head = ["lm_head.weight", "model.lm_head.weight"].into_iter().find(|n| w.has(n));
        let load = |w: &mut Weights, device: &Device| match head {
            Some(name) => matrix(w, name, device),
            // The small ones answer with their word table, the large ones would write nonsense.
            None if new.embed.dim(1)? < 4096 => Ok(Linear::new(new.embed.to_device(device)?, None)),
            None => candle_core::bail!("this model cannot write, because its last layer is missing from the file. Choose another one for Enhance prompt"),
        };
        let mut head = match load(w, device) {
            Err(e) if is_full(&e) => None,
            head => Some(head?),
        };
        device.synchronize()?;
        if gpu::memory(device).is_some_and(|(free, _)| free < ROOM) {
            head = None;
        }
        new.head = Some(match head {
            Some(head) => (head, device.clone()),
            None => {
                device.synchronize()?;
                note("the writer's last layer stays in main memory, to leave room on the GPU".into());
                (load(w, &Device::Cpu)?, Device::Cpu)
            }
        });
        Ok(new)
    }

    /// Only to read, as an image model's text encoder.
    pub fn reader(cfg: Config, w: &mut Weights, device: &Device) -> Result<Self> {
        let time = Instant::now();
        let root = root(w)?;
        let dtype = if device.is_cpu() { DType::F32 } else { DType::BF16 };
        let eps = cfg.eps;
        let embed = w.take(&format!("{root}.embed_tokens.weight"), dtype)?;
        let mut layers = Vec::new();
        while w.has(&format!("{root}.layers.{}.input_layernorm.weight", layers.len())) {
            let at = format!("{root}.layers.{}", layers.len());
            let table = w.has(&format!("{at}.linear_attn.A_log"));
            let mut small = |name: &str| w.take(&format!("{at}.{name}"), DType::F32)?.to_device(device);
            // These are stored as the difference from one, that of the tables is not.
            let mut norm = |name: &str| Ok::<_, candle_core::Error>(Norm { scale: (small(&format!("{name}.weight"))? + 1.0)?, eps });
            let (norm1, norm2) = (norm("input_layernorm")?, norm("post_attention_layernorm")?);
            let mixer = if table {
                let norm = Norm { scale: small("linear_attn.norm.weight")?, eps };
                let conv = small("linear_attn.conv1d.weight")?.squeeze(1)?;
                let (forget_more, speed) = (small("linear_attn.dt_bias")?, small("linear_attn.A_log")?.exp()?.neg()?);
                // Tiny, and they decide what is forgotten: not in 8 bits.
                let (correct, forget) = (small("linear_attn.in_proj_b.weight")?, small("linear_attn.in_proj_a.weight")?);
                let mut large = |name: &str| matrix(w, &format!("{at}.linear_attn.{name}.weight"), device);
                Mixer::Table {
                    qkv: large("in_proj_qkv")?,
                    gate: large("in_proj_z")?,
                    o: large("out_proj")?,
                    correct: Linear::new(correct, None),
                    forget: Linear::new(forget, None),
                    conv,
                    forget_more,
                    speed,
                    norm,
                }
            } else {
                let (q_norm, k_norm) = (norm("self_attn.q_norm")?, norm("self_attn.k_norm")?);
                let mut large = |name: &str| matrix(w, &format!("{at}.self_attn.{name}_proj.weight"), device);
                Mixer::Attention { q: large("q")?, k: large("k")?, v: large("v")?, o: large("o")?, q_norm, k_norm }
            };
            let mut large = |name: &str| matrix(w, &format!("{at}.mlp.{name}_proj.weight"), device);
            layers.push(Layer { norm1, mixer, norm2, gate: large("gate")?, up: large("up")?, down: large("down")? });
        }
        let norm = Norm { scale: (w.take(&format!("{root}.norm.weight"), DType::F32)?.to_device(device)? + 1.0)?, eps };
        note(format!("the text encoder was loaded in {:.1} s", time.elapsed().as_secs_f32()));
        Ok(Self { cfg, embed, layers, norm, head: None, dtype, device: device.clone() })
    }
}

fn matrix(w: &mut Weights, name: &str, device: &Device) -> Result<Linear> {
    if device.is_cpu() { Ok(Linear::new(w.take(name, DType::F32)?, None)) } else { Linear::load(w, name, device)?.to_device(device) }
}

impl Mind for Qwen35 {
    type Memory = Memory;

    fn score(&self, ids: &[u32], positions: &[Position], picture: Option<(&Sight, usize)>, memory: &mut Memory) -> Result<Vec<f32>> {
        let x = self.think(ids, positions, picture, memory)?;
        let x = self.norm.forward(&x.narrow(1, ids.len() - 1, 1)?)?;
        let Some((head, device)) = &self.head else { candle_core::bail!("loaded only to read") };
        let x = if device.is_cpu() { x.to_device(device)?.to_dtype(DType::F32)? } else { x };
        head.forward(&x)?.flatten_all()?.to_dtype(DType::F32)?.to_vec1()
    }
}

impl Qwen35 {
    /// What the last layer makes of each word: (1, words, width).
    pub fn encode(&self, ids: &[u32]) -> Result<Tensor> {
        let positions: Vec<Position> = (0..ids.len()).map(|p| [p; 3]).collect();
        self.norm.forward(&self.think(ids, &positions, None, &mut Memory::default())?)
    }

    fn think(&self, ids: &[u32], positions: &[Position], picture: Option<(&Sight, usize)>, memory: &mut Memory) -> Result<Tensor> {
        let mut x = self.embed.index_select(&Tensor::new(ids, &Device::Cpu)?, 0)?.unsqueeze(0)?.to_device(&self.device)?;
        if let Some((sight, at)) = picture {
            x = put_in(&x, &sight.tokens, at)?;
        }
        let mut read = Vec::new();
        for start in (0..ids.len()).step_by(PIECE) {
            let n = PIECE.min(ids.len() - start);
            read.push(self.go_on(x.narrow(1, start, n)?.contiguous()?, &positions[start..start + n], memory)?);
        }
        Tensor::cat(&read, 1)
    }

    /// All layers, for the next few words.
    fn go_on(&self, mut x: Tensor, positions: &[Position], memory: &mut Memory) -> Result<Tensor> {
        let n = positions.len();
        let mask = causal_mask(memory.words, n, &self.device)?;
        for (i, l) in self.layers.iter().enumerate() {
            let y = l.norm1.forward(&x)?;
            let old = memory.layers.get(i);
            let (y, new) = match &l.mixer {
                Mixer::Attention { .. } => self.attention(&l.mixer, &y, positions, &mask, old)?,
                Mixer::Table { .. } => self.table(&l.mixer, &y, old)?,
            };
            if i < memory.layers.len() { memory.layers[i] = new } else { memory.layers.push(new) }
            x = (x + y)?;
            let y = l.norm2.forward(&x)?;
            x = (&x + l.down.forward(&(l.gate.forward(&y)?.silu()? * l.up.forward(&y)?)?)?)?;
            if n > 1 {
                // What a layer no longer needs is free only once the GPU has caught up.
                self.device.synchronize()?;
            }
        }
        memory.words += n;
        Ok(x)
    }

    fn attention(&self, m: &Mixer, x: &Tensor, positions: &[Position], mask: &Tensor, old: Option<&Remembered>) -> Result<(Tensor, Remembered)> {
        let Mixer::Attention { q, k, v, o, q_norm, k_norm } = m else { unreachable!("asked for by its kind") };
        let (n, width) = (x.dim(1)?, q_norm.scale.dim(0)?);
        // Each head's question has its own gate behind it.
        let asked = q.forward(x)?.reshape((1, n, (), 2 * width))?;
        let gate = asked.narrow(3, width, width)?.flatten_from(2)?;
        let q = q_norm.forward(&asked.narrow(3, 0, width)?.contiguous()?)?.transpose(1, 2)?;
        let k = k_norm.forward(&k.forward(x)?.reshape((1, n, (), width))?)?.transpose(1, 2)?;
        let v = v.forward(x)?.reshape((1, n, (), width))?.transpose(1, 2)?;
        // Only a quarter of a head is turned by its place.
        let half = width / 8;
        let angles = |f: fn(f64) -> f64| -> Result<Tensor> {
            let v: Vec<f32> =
                positions.iter().flat_map(|p| (0..half).map(move |i| f(p[i % 3] as f64 / self.cfg.theta.powf(i as f64 / half as f64)) as f32)).collect();
            Tensor::from_vec(v, (n, half), &self.device)
        };
        let (cos, sin) = (angles(f64::cos)?, angles(f64::sin)?);
        let turn = |x: &Tensor| -> Result<Tensor> {
            let part = |i| x.narrow(3, i * half, half)?.to_dtype(DType::F32);
            let (a, b) = (part(0)?, part(1)?);
            let new_a = (a.broadcast_mul(&cos)? - b.broadcast_mul(&sin)?)?.to_dtype(x.dtype())?;
            let new_b = (b.broadcast_mul(&cos)? + a.broadcast_mul(&sin)?)?.to_dtype(x.dtype())?;
            Tensor::cat(&[&new_a, &new_b, &x.narrow(3, 2 * half, width - 2 * half)?], 3)
        };
        let (q, mut k, mut v) = (turn(&q)?, turn(&k)?, v.contiguous()?);
        if let Some(Remembered::Attention(old_k, old_v)) = old {
            (k, v) = (Tensor::cat(&[old_k, &k], 2)?, Tensor::cat(&[old_v, &v], 2)?);
        }
        let y = attend(&q, &k, &v, mask, self.cfg.max_scores)?;
        Ok((o.forward(&(y * sigmoid(&gate)?)?)?, Remembered::Attention(k, v)))
    }

    fn table(&self, m: &Mixer, x: &Tensor, old: Option<&Remembered>) -> Result<(Tensor, Remembered)> {
        let Mixer::Table { qkv, gate, correct, forget, o, conv, forget_more, speed, norm } = m else { unreachable!("asked for by its kind") };
        let (n, heads) = (x.dim(1)?, speed.dim(0)?);
        let x32 = x.to_dtype(DType::F32)?;
        // From here on in f32: many small steps add up.
        let raw = qkv.forward(x)?.squeeze(0)?.to_dtype(DType::F32)?;
        let all = raw.dim(1)?;
        let before = match old {
            Some(Remembered::Table(rows, _)) => rows.clone(),
            _ => Tensor::zeros((BEFORE, all), DType::F32, &self.device)?,
        };
        let rows = Tensor::cat(&[&before, &raw], 0)?;
        let mut mixed = raw.zeros_like()?;
        for j in 0..=BEFORE {
            mixed = (mixed + rows.narrow(0, j, n)?.broadcast_mul(&conv.narrow(1, j, 1)?.t()?)?)?;
        }
        let mixed = mixed.silu()?;

        let z = gate.forward(x)?.squeeze(0)?.to_dtype(DType::F32)?;
        let values = z.dim(1)?;
        let keys = (all - values) / 2;
        let (width, key_heads) = (values / heads, keys / self.cfg.key);
        // (heads, words, width), with keys that several value heads share.
        let split = |start: usize, count: usize, h: usize| mixed.narrow(1, start, count)?.reshape((n, h, count / h))?.transpose(0, 1)?.contiguous();
        let shared = |t: Tensor| -> Result<Tensor> {
            // Of length one, then as the standard scaling asks.
            let t = t.broadcast_div(&(t.sqr()?.sum_keepdim(D::Minus1)? + 1e-6)?.sqrt()?)?;
            t.unsqueeze(1)?.expand((key_heads, heads / key_heads, n, self.cfg.key))?.reshape((heads, n, self.cfg.key))
        };
        let q = (shared(split(0, keys, key_heads)?)? * (self.cfg.key as f64).powf(-0.5))?;
        let k = shared(split(keys, keys, key_heads)?)?;
        let v = split(2 * keys, values, heads)?;
        let correct = sigmoid(&correct.forward(&x32)?.squeeze(0)?.t()?.contiguous()?)?;
        let forget = softplus(&forget.forward(&x32)?.squeeze(0)?.broadcast_add(forget_more)?)?.broadcast_mul(speed)?.t()?.contiguous()?;
        let mut table = match old {
            Some(Remembered::Table(_, t)) => t.clone(),
            _ => Tensor::zeros((heads, self.cfg.key, width), DType::F32, &self.device)?,
        };
        let mut read = Vec::with_capacity(n.div_ceil(CHUNK));
        for start in (0..n).step_by(CHUNK) {
            let part = |t: &Tensor| t.narrow(1, start, CHUNK.min(n - start))?.contiguous();
            let (y, new) = chunk(&part(&q)?, &part(&k)?, &part(&v)?, &part(&correct)?, &part(&forget)?, &table)?;
            read.push(y);
            table = new;
        }
        let y = Tensor::cat(&read, 1)?.transpose(0, 1)?.contiguous()?;
        let y = (norm.forward(&y)? * z.reshape((n, heads, width))?.silu()?)?;
        let y = o.forward(&y.reshape((1, n, values))?.to_dtype(self.dtype)?)?;
        Ok((y, Remembered::Table(rows.narrow(0, n, BEFORE)?.contiguous()?, table)))
    }
}

/// Reads the table for each word, after the words before it have changed it, without
/// going word by word: what each correction depends on is a triangle of equations.
/// Everything is (heads, words, width); `table` is (heads, key width, value width).
fn chunk(q: &Tensor, k: &Tensor, v: &Tensor, correct: &Tensor, forget: &Tensor, table: &Tensor) -> Result<(Tensor, Tensor)> {
    let (n, device) = (q.dim(1)?, q.device());
    let correct = correct.unsqueeze(2)?;
    let (new_k, new_v) = (k.broadcast_mul(&correct)?, v.broadcast_mul(&correct)?);
    // How much is left at each word of the table from before.
    let sum = forget.cumsum(1)?;
    let left = sum.exp()?.unsqueeze(2)?;
    // And of what a word of the chunk wrote, for each later one.
    let later: Vec<f32> = (0..n * n).map(|i| if i % n > i / n { f32::NEG_INFINITY } else { 0.0 }).collect();
    let later = Tensor::from_vec(later, (n, n), device)?;
    let between = sum.unsqueeze(2)?.broadcast_sub(&sum.unsqueeze(1)?)?.broadcast_add(&later)?.exp()?;
    let kt = k.transpose(1, 2)?.contiguous()?;
    let undo = undo_triangle(&(new_k.matmul(&kt)? * &between)?)?;
    let new_v = undo.matmul(&new_v)?;
    let seen = undo.matmul(&new_k.broadcast_mul(&left)?)?;
    let written = (new_v - seen.matmul(table)?)?;
    let inside = (q.matmul(&kt)? * between)?;
    let y = (q.broadcast_mul(&left)?.matmul(table)? + inside.matmul(&written)?)?;
    let last = sum.narrow(1, n - 1, 1)?;
    let k = k.broadcast_mul(&last.broadcast_sub(&sum)?.exp()?.unsqueeze(2)?)?;
    let table = (table.broadcast_mul(&last.exp()?.unsqueeze(2)?)? + k.transpose(1, 2)?.contiguous()?.matmul(&written)?)?;
    Ok((y, table))
}

/// The inverse of a lower triangle whose diagonal counts as ones: of blocks of 1, then
/// of 2, 4 and so on, each from the two halves.
fn undo_triangle(t: &Tensor) -> Result<Tensor> {
    let (heads, n, _) = t.dims3()?;
    let mut undo = Tensor::eye(n, DType::F32, t.device())?.unsqueeze(0)?.expand((heads, n, n))?.contiguous()?;
    let mut half = 1;
    while half < n {
        let below = |i: usize| (i / n) / (2 * half) == (i % n) / (2 * half) && (i / n) / half % 2 == 1 && ((i % n) / half).is_multiple_of(2);
        let mask: Vec<f32> = (0..n * n).map(|i| if below(i) { 1.0 } else { 0.0 }).collect();
        let corner = t.broadcast_mul(&Tensor::from_vec(mask, (n, n), t.device())?)?;
        undo = (&undo - undo.matmul(&corner)?.matmul(&undo)?)?;
        half *= 2;
    }
    Ok(undo)
}

fn sigmoid(x: &Tensor) -> Result<Tensor> {
    candle_nn::ops::sigmoid(x)
}

/// ln(1 + e^x), in a form that stays exact for large numbers.
fn softplus(x: &Tensor) -> Result<Tensor> {
    x.relu()? + (x.abs()?.neg()?.exp()? + 1.0)?.log()?
}
