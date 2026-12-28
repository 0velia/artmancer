//! The MiniMax-H3 audio-video DiT, ported from ComfyUI's `comfy/ldm/minimax/model.py`.
//!
//! Single-stream packed-token transformer: `[text | keyframes? | audio | video]`.
//! Weights are the pruned INT8 ConvRot safetensors files (`minimax_h3_*_pruned_int8_convrot`),
//! whose AdaLN projections read a shared time-embedding curve table (`adaln_t_table`, 8 values).

use std::f64::consts::PI;
use std::path::Path;

use candle_core::{DType, Device, Module, Result, Tensor, D};
use krea2::attention::attention;
use krea2::laps::note;
use krea2::linear::Linear;
use krea2::stack::{self, Stack};
use krea2::weights::Weights;

pub const HIDDEN: usize = 5376;
pub const LAYERS: usize = 50;
pub const REFINER_LAYERS: usize = 2;
pub const HEADS: usize = 56;
pub const HEAD_DIM: usize = 128;
pub const FFN: usize = 14336;
pub const LATENTS: usize = 24;
pub const AUDIO_LATENTS: usize = 32;
pub const TEXT_DIM: usize = 5120;
pub const ROPE_LEN: usize = 16;
pub const CURVE_GRID: usize = 1025;
pub const CURVE_DIM: usize = 8;
pub const FRAME_RESCALE: f64 = 5.0 / 3.0;
const FRAME_PER_TOKEN: [f64; 5] = [1.0, 4.0, 4.0, 4.0, 4.0];
const EPS: f64 = 1e-5;
const MAX_SCORES: usize = 1 << 27;

pub const SIGMA_SHIFT_VIDEO: f32 = 12.0;
pub const SIGMA_SHIFT_AUDIO: f32 = 3.0;
const VISUAL_COND_TIMESTEP: f32 = 0.999;
const AUDIO_COND_TIMESTEP: f32 = 1.0;

/// ComfyUI's `time_shift_sigma`: moves a sigma from one flow shift's grid to another's.
pub fn time_shift_sigma(sigma: f32, from: f32, to: f32) -> f32 {
    let base = sigma / (from + sigma * (1.0 - from));
    to * base / (1.0 + (to - 1.0) * base)
}

#[derive(Clone)]
struct Rms {
    scale: Tensor,
    eps: f64,
}

impl Rms {
    fn load(w: &mut Weights, name: &str) -> Result<Self> {
        Ok(Self { scale: w.take(&format!("{name}.weight"), DType::F32)?, eps: EPS })
    }
    fn to_device(&self, d: &Device) -> Result<Self> {
        Ok(Self { scale: self.scale.to_device(d)?, eps: self.eps })
    }
    /// RMSNorm over the last axis, in f32, back in the type it came.
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        rms(x, &self.scale, self.eps)
    }
}

fn rms(x: &Tensor, scale: &Tensor, eps: f64) -> Result<Tensor> {
    let t = x.to_dtype(DType::F32)?;
    let r = (t.sqr()?.mean_keepdim(D::Minus1)? + eps)?.sqrt()?;
    t.broadcast_div(&r)?.broadcast_mul(scale)?.to_dtype(x.dtype())
}

fn rms_on(t: Tensor, scale: &Tensor, eps: f64) -> Result<Tensor> {
    let x = t.to_dtype(DType::F32)?;
    let r = (x.sqr()?.mean_keepdim(D::Minus1)? + eps)?.sqrt()?;
    x.broadcast_div(&r)?.broadcast_mul(scale)?.to_dtype(t.dtype())
}

/// One AdaLN projection: `abslut` (F32) from the 8-value time curve to `expand` vectors
/// for `modalities` streams.
#[derive(Clone)]
struct Adaln {
    weight: Tensor,
    bias: Tensor,
    expand: usize,
    modalities: usize,
}

impl Adaln {
    fn load(w: &mut Weights, name: &str, expand: usize, modalities: usize) -> Result<Self> {
        Ok(Self {
            weight: w.take(&format!("{name}.weight"), DType::F32)?,
            bias: w.take(&format!("{name}.bias"), DType::F32)?,
            expand,
            modalities,
        })
    }
    fn to_device(&self, d: &Device) -> Result<Self> {
        Ok(Self { weight: self.weight.to_device(d)?, bias: self.bias.to_device(d)?, ..self.clone() })
    }
    /// t_emb: [M, 8] f32 -> `expand` tensors of [M * modalities, hidden], f32.
    fn forward(&self, t_emb: &Tensor) -> Result<Vec<Tensor>> {
        let m = t_emb.dim(0)?;
        let y = t_emb.matmul(&self.weight.t()?)?.broadcast_add(&self.bias)?;
        let y = y.reshape((m * self.modalities, self.expand * HIDDEN))?;
        y.chunk(self.expand, D::Minus1)
    }
}

/// The pruned checkpoint's shared time-embedding curve, kept on the CPU.
struct TimeCurve {
    table: Vec<f32>,
    grid: usize,
}

impl TimeCurve {
    fn load(w: &mut Weights) -> Result<Self> {
        let t = w.take("adaln_t_table", DType::F32)?;
        let (grid, dim) = t.dims2()?;
        if dim != CURVE_DIM {
            candle_core::bail!("adaln_t_table has {dim} columns, not {CURVE_DIM}")
        }
        Ok(Self { table: t.flatten_all()?.to_vec1::<f32>()?, grid })
    }
    /// For each t in [0, 1], lerp between neighbouring grid rows, clamped at both ends.
    fn embed(&self, ts: &[f32], device: &Device) -> Result<Tensor> {
        let mut out = Vec::with_capacity(ts.len() * CURVE_DIM);
        let last = self.grid - 1;
        for &t in ts {
            let pos = t.clamp(0.0, 1.0) * last as f32;
            let i0 = (pos.floor() as usize).min(last - 1);
            let frac = pos - i0 as f32;
            for k in 0..CURVE_DIM {
                let a = self.table[i0 * CURVE_DIM + k];
                let b = self.table[(i0 + 1) * CURVE_DIM + k];
                out.push(a + (b - a) * frac);
            }
        }
        Tensor::from_vec(out, (ts.len(), CURVE_DIM), device)
    }
}

/// Split-half partial RoPE: the first 96 of 128 head dims are turned in pairs
/// `(i, i + 48)` by the 48 angles (16 time, 16 height, 16 width).
struct Rope {
    cos: Tensor,
    sin: Tensor,
}

impl Rope {
    fn new(positions: &[[f64; 3]], inv_freq: &Tensor, device: &Device) -> Result<Self> {
        let inv = inv_freq.to_vec1::<f32>()?;
        let n = positions.len();
        let mut cos = Vec::with_capacity(n * 48);
        let mut sin = Vec::with_capacity(n * 48);
        for p in positions {
            for axis in 0..3 {
                let pos = p[axis] as f32;
                for &f in &inv {
                    let a = pos * f;
                    cos.push(a.cos());
                    sin.push(a.sin());
                }
            }
        }
        Ok(Self {
            cos: Tensor::from_vec(cos, (n, 48), device)?,
            sin: Tensor::from_vec(sin, (n, 48), device)?,
        })
    }

    fn turn(&self, x: &Tensor) -> Result<Tensor> {
        let dt = x.dtype();
        let xf = x.to_dtype(DType::F32)?;
        let a = xf.narrow(3, 0, 48)?;
        let b = xf.narrow(3, 48, 48)?;
        let na = (a.broadcast_mul(&self.cos)? - b.broadcast_mul(&self.sin)?)?;
        let nb = (b.broadcast_mul(&self.cos)? + a.broadcast_mul(&self.sin)?)?;
        let turned = Tensor::cat(&[na, nb], 3)?;
        let rest = xf.narrow(3, 96, HEAD_DIM - 96)?;
        Tensor::cat(&[turned, rest], 3)?.to_dtype(dt)
    }
}

#[derive(Clone)]
struct Attention {
    qkv: Linear,
    q_norm: Tensor,
    k_norm: Tensor,
    out: Linear,
    heads: usize,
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
        let qkv = lin(w, format!("{name}.attn.qkv_proj.weight"))?;
        let out = lin(w, format!("{name}.attn.out_proj.weight"))?;
        let q_norm = w.take(&format!("{name}.attn.q_norm.weight"), DType::F32)?.to_device(device)?;
        let k_norm = w.take(&format!("{name}.attn.k_norm.weight"), DType::F32)?.to_device(device)?;
        Ok(Self { qkv, q_norm, k_norm, out, heads: HEADS })
    }

    fn to_device(&self, d: &Device) -> Result<Self> {
        Ok(Self {
            qkv: self.qkv.to_device(d)?,
            out: self.out.to_device(d)?,
            q_norm: self.q_norm.to_device(d)?,
            k_norm: self.k_norm.to_device(d)?,
            heads: self.heads,
        })
    }

    fn size(&self) -> usize {
        self.qkv.size() + self.out.size() + (self.q_norm.elem_count() + self.k_norm.elem_count()) * 4
    }

    /// x: [1, S, H]. `rope`: None for the token refiner.
    fn forward(&self, x: &Tensor, rope: Option<&Rope>) -> Result<Tensor> {
        let (_, s, _) = x.dims3()?;
        let inner = self.heads * HEAD_DIM;
        let qkv = self.qkv.forward(x)?;
        let parts = qkv.chunk(3, D::Minus1)?;
        let split = |t: &Tensor| -> Result<Tensor> {
            Ok(t.reshape((1, s, self.heads, HEAD_DIM))?.transpose(1, 2)?.contiguous()?)
        };
        let mut q = rms_on(split(&parts[0])?, &self.q_norm, EPS)?;
        let mut k = rms_on(split(&parts[1])?, &self.k_norm, EPS)?;
        let v = split(&parts[2])?;
        if let Some(rope) = rope {
            q = rope.turn(&q)?;
            k = rope.turn(&k)?;
        }
        let y = attention(&q, &k, &v, MAX_SCORES)?;
        let y = y.reshape((1, s, inner))?;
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
            Ok(Self { fc1: Linear::load(w, &format!("{name}.fc1.weight"), device)?, fc2: Linear::load(w, &format!("{name}.fc2.weight"), device)? })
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
    /// ComfyUI swiglu: fc1's rows are `[gate; up]`, output `silu(gate) * up`.
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let both = self.fc1.forward(x)?;
        let parts = both.chunk(2, D::Minus1)?;
        let y = (parts[0].silu()? * &parts[1])?;
        self.fc2.forward(&y)
    }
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
            norm1: Rms::load(w, &format!("{name}.norm1"))?,
            norm2: Rms::load(w, &format!("{name}.norm2"))?,
            attn: Attention::load(w, &name, device, true)?,
            mlp: Mlp::load(w, &format!("{name}.mlp"), device, true)?,
            adaln: Adaln::load(w, &format!("{name}.adaln_proj.linear"), 6, 3)?,
        })
    }

    /// x: [1, S, H]; t_emb: [M, 8]; segments: `(start, stop, mod_row)` with
    /// `mod_row = t_index * 3 + tag` (0 video, 1 text, 2 audio).
    fn forward(&self, x: &Tensor, t_emb: &Tensor, segments: &[(usize, usize, usize)], rope: &Rope) -> Result<Tensor> {
        let m = self.adaln.forward(t_emb)?;
        let (shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp) = (&m[0], &m[1], &m[2], &m[3], &m[4], &m[5]);
        let h = modulate(&self.norm1.forward(x)?, scale_msa, shift_msa, segments)?;
        let a = self.attn.forward(&h, Some(rope))?;
        let x = gated_add(x, &a, gate_msa, segments)?;
        let h = modulate(&self.norm2.forward(&x)?, scale_mlp, shift_mlp, segments)?;
        let f = self.mlp.forward(&h)?;
        gated_add(&x, &f, gate_mlp, segments)
    }
}

impl stack::Block for Block {
    fn to_device(&self, d: &Device) -> Result<Self> {
        Ok(Self {
            norm1: self.norm1.to_device(d)?,
            norm2: self.norm2.to_device(d)?,
            attn: self.attn.to_device(d)?,
            mlp: self.mlp.to_device(d)?,
            adaln: self.adaln.to_device(d)?,
        })
    }
    fn size(&self) -> usize {
        self.attn.size() + self.mlp.size() + HIDDEN * 2 * 2 + 8 * 6 * HIDDEN * 3 * 4
    }
}

/// Per-segment AdaLN modulation in f32, back to x's dtype.
fn modulate(x: &Tensor, scale: &Tensor, shift: &Tensor, segments: &[(usize, usize, usize)]) -> Result<Tensor> {
    let dt = x.dtype();
    let mut parts = Vec::with_capacity(segments.len());
    for &(a, b, row) in segments {
        let len = b - a;
        let part = x.narrow(1, a, len)?.to_dtype(DType::F32)?;
        let s = scale.narrow(0, row, 1)?;
        let sh = shift.narrow(0, row, 1)?;
        let y = part.broadcast_mul(&(s + 1.0)?)?.broadcast_add(&sh)?;
        parts.push(y.to_dtype(dt)?);
    }
    Tensor::cat(&parts, 1)
}

fn gated_add(x: &Tensor, other: &Tensor, gate: &Tensor, segments: &[(usize, usize, usize)]) -> Result<Tensor> {
    let dt = x.dtype();
    let mut parts = Vec::with_capacity(segments.len());
    for &(a, b, row) in segments {
        let len = b - a;
        let g = gate.narrow(0, row, 1)?.to_dtype(dt)?;
        let o = other.narrow(1, a, len)?.broadcast_mul(&g)?;
        parts.push((x.narrow(1, a, len)? + o)?);
    }
    Tensor::cat(&parts, 1)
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
            norm1: Rms::load(w, &format!("{name}.norm1"))?.to_device(device)?,
            norm2: Rms::load(w, &format!("{name}.norm2"))?.to_device(device)?,
            attn: Attention::load(w, &name, device, false)?,
            mlp: Mlp::load(w, &format!("{name}.mlp"), device, false)?,
        })
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let y = self.attn.forward(&self.norm1.forward(x)?, None)?;
        let x = (x + y)?;
        let y = self.mlp.forward(&self.norm2.forward(&x)?)?;
        x + y
    }
}

struct FinalLayer {
    norm: Rms,
    adaln: Adaln,
    video: Linear,
    audio: Linear,
}

struct Ends {
    video_patch: Linear,
    audio_patch: Linear,
    condition: Linear,
    refiner: Vec<RefinerBlock>,
    refiner_norm: Rms,
    final_layer: FinalLayer,
    inv_freq: Tensor,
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
        let video_patch = linear_f32(w, "video_patch_proj.weight", "video_patch_proj.bias")?;
        let audio_patch = linear_f32(w, "audio_patch_proj.weight", "audio_patch_proj.bias")?;
        let condition = Linear::new(
            w.take("condition_proj.weight", DType::BF16)?.to_device(device)?,
            Some(w.take("condition_proj.bias", DType::BF16)?.to_device(device)?),
        );
        let mut refiner = Vec::with_capacity(REFINER_LAYERS);
        for i in 0..REFINER_LAYERS {
            refiner.push(RefinerBlock::load(w, i, device)?);
        }
        let refiner_norm = Rms::load(w, "token_refiner.final_norm")?.to_device(device)?;
        let final_layer = FinalLayer {
            norm: Rms::load(w, "final_layer.norm")?.to_device(device)?,
            adaln: Adaln::load(w, "final_layer.adaln_proj.linear", 2, 1)?.to_device(device)?,
            video: linear_f32(w, "final_layer.video_out.weight", "final_layer.video_out.bias")?,
            audio: linear_f32(w, "final_layer.audio_out.weight", "final_layer.audio_out.bias")?,
        };
        let inv_freq = w.take("rope.inv_freq", DType::F32)?.to_device(device)?;
        let curve = TimeCurve::load(w)?;
        Ok(Self { video_patch, audio_patch, condition, refiner, refiner_norm, final_layer, inv_freq, curve })
    }
}

pub struct Dit {
    device: Device,
    ends: Ends,
    blocks: Stack<Block>,
    inv_freq: Tensor,
}

impl Dit {
    /// Reads the pruned INT8 ConvRot checkpoint. Blocks stay in main memory; `resident`
    /// of them live on the GPU at once.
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
        note(format!("MiniMax-H3: {LAYERS} blocks loaded, reading {:.1} s, converting {:.1} s", w.time.reading.as_secs_f32(), w.time.converting.as_secs_f32()));
        let inv_freq = ends.inv_freq.clone();
        Ok(Self { device: device.clone(), ends, blocks: Stack::new(blocks, resident, device), inv_freq })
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

    fn token_refiner(&self, text: &Tensor) -> Result<Tensor> {
        // text: [1, L, 5120] -> [1, L, HIDDEN]
        let x = self.ends.condition.forward(&text.to_dtype(DType::BF16)?)?;
        let mut x = x;
        for block in &self.ends.refiner {
            x = block.forward(&x)?;
        }
        self.ends.refiner_norm.forward(&x)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SegKind {
    Text,
    Cond,
    CondAudio,
    Audio,
    Video,
}

#[derive(Clone, Debug)]
pub struct Segment {
    pub start: usize,
    pub stop: usize,
    pub kind: SegKind,
}

/// A keyframe's encoded latent: pixels divided by 16, `aug` is the condition noise mix.
pub struct Keyframe<'a> {
    /// Pixel frame index: 0 for the first frame, `frame_count - 1` for the last.
    pub frame_index: usize,
    /// [24, T, H, W] (T is 1 for one picture) raw VAE latent, not yet normalised.
    pub latent: &'a Tensor,
}

/// The packed sequence's fixed structure for one shape and conditioning.
pub struct Layout {
    pub segments: Vec<Segment>,
    pub positions: Vec<[f64; 3]>,
    pub seq_len: usize,
    pub text_len: usize,
    pub latent_t: usize,
    pub latent_h: usize,
    pub latent_w: usize,
    pub audio_t: usize,
    /// (frame_index, number of patch rows) for every keyframe video condition block.
    pub cond: Vec<(usize, usize)>,
}

fn axis_from_sqrt_area(dim: usize, patch: usize, sqrt_area: f64) -> Vec<f64> {
    let ratio = dim as f64 / sqrt_area;
    let n = dim / patch;
    (0..n).map(|i| (i as f64 * (ratio / n as f64) + (1.0 - ratio) / 2.0) * 32.0).collect()
}

fn frame_grid(latent_h: usize, latent_w: usize) -> (Vec<[f64; 2]>, Vec<f64>) {
    let area = ((latent_h * latent_w) as f64).sqrt();
    let hh = axis_from_sqrt_area(latent_h, 2, area);
    let ww = axis_from_sqrt_area(latent_w, 2, area);
    let mut frame = Vec::with_capacity(hh.len() * ww.len());
    for &y in &hh {
        for &x in &ww {
            frame.push([y, x]);
        }
    }
    (frame, ww)
}

fn video_t_grid(n: usize, origin: f64) -> Vec<f64> {
    let mut out = Vec::with_capacity(n);
    let mut t = origin;
    for k in 0..n {
        out.push(t);
        t += FRAME_RESCALE * FRAME_PER_TOKEN[k % 5];
    }
    out
}

fn audio_grid(cursor: f64, t: usize, w_low: f64, w_high: f64) -> Vec<[f64; 3]> {
    let mut out = Vec::with_capacity(t * 2);
    for ch in 0..2 {
        for i in 0..t {
            let w = if ch == 0 { w_low } else { w_high };
            out.push([cursor + i as f64, 0.0, w]);
        }
    }
    out
}

impl Layout {
    pub fn new(
        text_len: usize,
        latent_t: usize,
        latent_h: usize,
        latent_w: usize,
        audio_t: usize,
        frame_count: Option<usize>,
        keyframes: &[Keyframe],
    ) -> Result<Self> {
        let (frame, w_grid) = frame_grid(latent_h, latent_w);
        let frame_rows = frame.len();
        let mut segments = vec![Segment { start: 0, stop: text_len, kind: SegKind::Text }];
        let mut positions: Vec<[f64; 3]> = (0..text_len).map(|i| [i as f64, 0.0, 0.0]).collect();
        let mut row = text_len;
        let audio_w = (w_grid[0], *w_grid.last().unwrap());
        let cursor = text_len as f64;
        let mut cond = Vec::new();

        // keyframes (fl2va) sit right after the text, sharing the target spatial grid
        if let Some(frames) = frame_count {
            for kf in keyframes {
                let (c, vt, h, w) = kf.latent.dims4()?;
                if c != LATENTS || h != latent_h || w != latent_w {
                    candle_core::bail!("a keyframe latent is ({c}, {vt}, {h}, {w}), expected ({LATENTS}, _, {latent_h}, {latent_w})")
                }
                let cond_t = cursor + FRAME_RESCALE * kf.frame_index as f64;
                let n = vt * frame_rows;
                segments.push(Segment { start: row, stop: row + n, kind: SegKind::Cond });
                let tgrid = video_t_grid(vt, 0.0);
                for f in 0..vt {
                    let t = cond_t + tgrid[f];
                    for p in &frame {
                        positions.push([t, p[0], p[1]]);
                    }
                }
                cond.push((kf.frame_index.min(frames.saturating_sub(1)), n));
                row += n;
            }
        }

        // target audio, channel-major (channel 0 then channel 1)
        if audio_t > 0 {
            let n = audio_t * 2;
            segments.push(Segment { start: row, stop: row + n, kind: SegKind::Audio });
            positions.extend(audio_grid(cursor, audio_t, audio_w.0, audio_w.1));
            row += n;
        }

        // target video, always last
        let vt = video_t_grid(latent_t, cursor);
        let n = latent_t * frame_rows;
        segments.push(Segment { start: row, stop: row + n, kind: SegKind::Video });
        for &t in &vt {
            for p in &frame {
                positions.push([t, p[0], p[1]]);
            }
        }
        row += n;

        Ok(Self { segments, positions, seq_len: row, text_len, latent_t, latent_h, latent_w, audio_t, cond })
    }
}

pub struct ForwardInput<'a> {
    /// [1, 24, T, H/16, W/16] (patch grid), any float dtype; standard-normalised
    pub video: &'a Tensor,
    /// [1, 32, 2, audio_t] (or empty if audio_t == 0)
    pub audio: Option<&'a Tensor>,
    /// [1, L, 5120] Qwen3-VL layer-50 states
    pub text: &'a Tensor,
    /// Per text token modality: 1 for words, 0 for vision rows. None = all words.
    pub text_tags: Option<&'a [u8]>,
    /// Video flow sigma (the sampler's current sigma, 1 -> 0).
    pub sigma: f32,
    /// Encoded keyframe latents, raw [24, T, H/16, W/16] from the video VAE.
    pub keyframes: &'a [Keyframe<'a>],
    /// Total pixel frames of the clip, for keyframe time positions.
    pub frame_count: Option<usize>,
    pub seed: u64,
    pub visual_cond_noise_aug: f32,
}

pub struct ForwardOutput {
    /// Negative velocity for the video latent, [1, 24, T, H/16, W/16] in f32.
    pub video: Tensor,
    /// Negative velocity for the audio latent, [1, 32, 2, audio_t] in f32.
    pub audio: Option<Tensor>,
}

/// Patchify [C, T, H, W] latent into rows of `C * pt * ph * pw` (pt = 1, ph = pw = 2).
fn patchify_video(latent: &Tensor) -> Result<Tensor> {
    let (c, t, h, w) = latent.dims4()?;
    let (ht, wt) = ((h / 2), (w / 2));
    let x = latent.reshape((c, t, ht, 2, wt, 2))?;
    // -> [t, ht, wt, c, 2, 2]
    let x = x.permute((1, 2, 4, 0, 3, 5))?.contiguous()?.reshape((t * ht * wt, c * 4))?;
    Ok(x)
}

fn unpatchify_video(rows: &Tensor, t: usize, ht: usize, wt: usize) -> Result<Tensor> {
    // rows: [t*ht*wt, 24*4] -> [1, 24, t, ht*2, wt*2]
    let x = rows.reshape(vec![t, ht, wt, LATENTS, 1, 2, 2])?;
    // memory order needed by the reshape: (C, t, pt, ht, ph, wt, pw)
    let x = x.permute(vec![3, 0, 4, 1, 5, 2, 6])?.contiguous()?.reshape((1, LATENTS, t, ht * 2, wt * 2))?;
    Ok(x)
}

/// Deterministic standard-normal noise on the CPU for keyframe condition augmentation
/// (ComfyUI uses a CPU torch.Generator, same seed for every keyframe block, restarted).
fn cpu_noise(shape: &[usize], seed: u64) -> Result<Tensor> {
    // SplitMix64 -> Box-Muller, matching torch's CPU generator stream well enough for
    // augmentation noise (not bit-identical to torch, which only affects 0.1% of the keyframe).
    let n: usize = shape.iter().product();
    let mut state = seed.wrapping_add(0x9e3779b97f4a7c15);
    let mut next = || -> f64 {
        state = state.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^= z >> 31;
        (z >> 11) as f64 / (1u64 << 53) as f64
    };
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        let u1 = next().max(1e-12);
        let u2 = next();
        let r = (-2.0 * u1.ln()).sqrt();
        let a = 2.0 * PI * u2;
        out.push((r * a.cos()) as f32);
        out.push((r * a.sin()) as f32);
    }
    out.truncate(n);
    Tensor::from_vec(out, shape, &Device::Cpu)
}

impl Dit {
    /// One transformer forward (one denoising step) for the given state.
    pub fn forward(&self, input: &ForwardInput) -> Result<ForwardOutput> {
        let (_, _, orig_t, orig_h, orig_w) = input.video.dims5()?;
        let latent_t = orig_t;
        let latent_h = orig_h.div_ceil(2) * 2;
        let latent_w = orig_w.div_ceil(2) * 2;
        let audio_t = input.audio.map_or(0, |a| a.dim(3).unwrap_or(0));
        let text_len = input.text.dim(1)?;

        let layout = Layout::new(text_len, latent_t, latent_h, latent_w, audio_t, input.frame_count, input.keyframes)?;

        let sigma_v = input.sigma.max(1e-6);
        let sigma_a = time_shift_sigma(sigma_v, SIGMA_SHIFT_VIDEO, SIGMA_SHIFT_AUDIO);
        let t_v = 1.0 - sigma_v;
        let t_a = 1.0 - sigma_a;
        let seg_t = |kind: SegKind| -> f32 {
            match kind {
                SegKind::Text | SegKind::Video => t_v,
                SegKind::Audio => t_a,
                SegKind::Cond => t_v.max(VISUAL_COND_TIMESTEP),
                SegKind::CondAudio => t_a.max(AUDIO_COND_TIMESTEP),
            }
        };
        let mut unique = vec![t_v, t_a];
        for s in &layout.segments {
            unique.push(seg_t(s.kind));
        }
        unique.sort_by(|a, b| a.partial_cmp(b).unwrap());
        unique.dedup();
        let t_row = |t: f32| unique.iter().position(|&u| u == t).expect("present");

        // modality tag per packed row: 0 video/cond, 1 text, 2 audio
        let mut mod_segments: Vec<(usize, usize, usize)> = Vec::new();
        for s in &layout.segments {
            let base = t_row(seg_t(s.kind)) * 3;
            let tag = match s.kind {
                SegKind::Text => 1,
                SegKind::Audio | SegKind::CondAudio => 2,
                SegKind::Video | SegKind::Cond => 0,
            };
            if s.kind == SegKind::Text {
                if let Some(tags) = input.text_tags {
                    let mut a = s.start;
                    for i in s.start + 1..=s.stop {
                        let end = i == s.stop;
                        if end || tags.get(i).copied() != tags.get(a).copied() {
                            let t = tags.get(a).copied().unwrap_or(1) as usize;
                            mod_segments.push((a, i, base + t));
                            a = i;
                        }
                    }
                } else {
                    mod_segments.push((s.start, s.stop, base + 1));
                }
            } else {
                mod_segments.push((s.start, s.stop, base + tag));
            }
        }

        // --- embeddings ---
        // text rows: refine the 5120-wide Qwen states into 5376
        let text = self.token_refiner(input.text)?;

        // Video rows (target + keyframe conditions)
        let mut video_rows_list: Vec<(usize, usize, Tensor)> = Vec::new(); // (start, stop, embed)
        let mut kf_iter = input.keyframes.iter().enumerate();
        for seg in &layout.segments {
            match seg.kind {
                SegKind::Cond => {
                    let (_, kf) = kf_iter.next().expect("one keyframe per cond segment");
                    let z = kf.latent.to_dtype(DType::F32)?.to_device(&self.device)?;
                    let mut r = patchify_video(&z)?;
                    if input.visual_cond_noise_aug < 1.0 {
                        let noise = cpu_noise(r.dims(), input.seed)?.to_device(&self.device)?.to_dtype(DType::F32)?;
                        r = ((r * input.visual_cond_noise_aug as f64)? + (noise * (1.0 - input.visual_cond_noise_aug) as f64)?)?;
                    }
                    let e = self.ends.video_patch.forward(&r.unsqueeze(0)?)?.squeeze(0)?.to_dtype(DType::BF16)?;
                    video_rows_list.push((seg.start, seg.stop, e));
                }
                SegKind::Video => {
                    let v = input.video.squeeze(0)?.to_dtype(DType::F32)?.to_device(&self.device)?;
                    let r = patchify_video(&v)?;
                    let e = self.ends.video_patch.forward(&r.unsqueeze(0)?)?.squeeze(0)?.to_dtype(DType::BF16)?;
                    video_rows_list.push((seg.start, seg.stop, e));
                }
                _ => {}
            }
        }

        // Audio rows
        let mut audio_rows: Option<Tensor> = None;
        if let Some(a) = input.audio {
            if audio_t > 0 {
                // [1, 32, 2, T] -> [2*T, 32] channel-major
                let a = a.to_dtype(DType::F32)?.to_device(&self.device)?;
                let (_, c, ch, t) = a.dims4()?;
                let rows = a.squeeze(0)?.permute((1, 2, 0))?.reshape((ch * t, c))?;
                let e = self.ends.audio_patch.forward(&rows.unsqueeze(0)?)?.squeeze(0)?.to_dtype(DType::BF16)?;
                audio_rows = Some(e);
            }
        }

        // assemble h by rows
        let mut pieces: Vec<Tensor> = Vec::new();
        for seg in &layout.segments {
            let n = seg.stop - seg.start;
            match seg.kind {
                SegKind::Text => pieces.push(text.narrow(1, seg.start, n)?),
                SegKind::Cond | SegKind::Video => {
                    let (_, _, e) = video_rows_list.iter().find(|(a, b, _)| *a == seg.start && *b == seg.stop).expect("video rows");
                    pieces.push(e.narrow(0, 0, n)?.unsqueeze(0)?);
                }
                SegKind::Audio => {
                    let e = audio_rows.as_ref().expect("audio rows");
                    pieces.push(e.narrow(0, 0, n)?.unsqueeze(0)?);
                }
                SegKind::CondAudio => candle_core::bail!("keyframe audio conditions are not supported yet"),
            }
        }
        let h = Tensor::cat(&pieces, 1)?;
        let _ = h;

        // --- time embedding ---
        let t_emb = self.ends.curve.embed(&unique, &self.device)?;

        // --- rope ---
        let rope = Rope::new(&layout.positions, &self.inv_freq, &self.device)?;

        // --- blocks (Stack streams blocks that do not fit on the card from main memory) ---
        let x = self.blocks.run(h, None, |block, x| block.forward(x, &t_emb, &mod_segments, &rope))?;

        // --- final layer ---
        let (shift, scale) = {
            let m = self.ends.final_layer.adaln.forward(&t_emb)?;
            (m[0].clone(), m[1].clone())
        };
        let head = |kind: SegKind| -> Result<Tensor> {
            let seg = layout.segments.iter().find(|s| s.kind == kind).expect("segment");
            let row = t_row(seg_t(kind));
            let a = seg.start;
            let len = seg.stop - seg.start;
            let xn = self.ends.final_layer.norm.forward(&x.narrow(1, a, len)?)?;
            let xf = xn.to_dtype(DType::F32)?;
            let sh = shift.narrow(0, row, 1)?;
            let sc = scale.narrow(0, row, 1)?;
            let y = xf.broadcast_mul(&(sc + 1.0)?)?.broadcast_add(&sh)?;
            let head = if kind == SegKind::Video { &self.ends.final_layer.video } else { &self.ends.final_layer.audio };
            head.forward(&y)
        };
        let video_out_rows = head(SegKind::Video)?;
        let ht = latent_h / 2;
        let wt = latent_w / 2;
        let video = unpatchify_video(&video_out_rows.squeeze(0)?, latent_t, ht, wt)?;
        let video = (video * -1.0)?;
        let audio = if audio_t > 0 {
            let a = head(SegKind::Audio)?;
            // rows [2*T, 32] -> [1, 32, 2, T]
            let rows = a.squeeze(0)?;
            let t = rows.dim(0)? / 2;
            let c = rows.dim(1)?;
            let a = rows.reshape((2, t, c))?.permute((2, 0, 1))?.unsqueeze(0)?;
            Some((a * -1.0)?)
        } else {
            None
        };
        Ok(ForwardOutput { video, audio })
    }
}
