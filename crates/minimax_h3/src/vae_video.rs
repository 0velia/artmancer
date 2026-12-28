//! MiniMax-H3 video VAE decoder, ported from ComfyUI's `comfy/ldm/minimax/vae.py`.
//!
//! Decodes normalised 24-channel video latents to RGB frames through the 36-layer
//! ViT3D decoder. The causal 3D CNN encoder (used for I2V keyframes) is a separate
//! module to come. Temporal chunking follows the reference exactly: 17-frame clips,
//! 5 tokens per chunk, 2 overlap tokens, 3 frame pre-padding.

use std::path::Path;

use candle_core::{DType, Device, Module, Result, Tensor, D};
use krea2::attention::attention;
use krea2::linear::Linear;
use krea2::weights::Weights;

const DIM: usize = 2048;
const HEADS: usize = 32;
const HEAD_DIM: usize = 64;
const LAYERS: usize = 36;
const PATCH: usize = 16;
const PATCH_T: usize = 4;
const OUT_CHANNELS: usize = 3;
const LATENT_CHANNELS: usize = 24;
const REGISTERS: usize = 4;
const EPS: f64 = 1e-5;
const MAX_SCORES: usize = 1 << 27;

const CLIP_LENGTH: usize = 17;
const TOKEN_DROP: usize = 3;
const RATIO_T: usize = 4;
const TOKENS_CHUNK: usize = 5; // ceil(17 / 4)
const FRAME_PRE_PADDING: usize = 3; // (-17) % 4
const TOKEN_OVERLAP: usize = 2; // (-3) % 5
const FRAME_OVERLAP: usize = 5; // 2 * 4 - 3

const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];

pub struct DecodedVideo {
    pub width: usize,
    pub height: usize,
    /// One RGB frame at a time, `width * height * 3` bytes each.
    pub frames: Vec<Vec<u8>>,
}

fn linear(w: &mut Weights, name: &str, device: &Device) -> Result<Linear> {
    let weight = w.take(&format!("{name}.weight"), DType::BF16)?.to_device(device)?;
    let bias = w.take(&format!("{name}.bias"), DType::BF16)?.to_device(device)?;
    Ok(Linear::new(weight, Some(bias)))
}

fn rms_norm(x: &Tensor, weight: Option<&Tensor>, eps: f64) -> Result<Tensor> {
    let xf = x.to_dtype(DType::F32)?;
    let r = (xf.sqr()?.mean_keepdim(D::Minus1)? + eps)?.sqrt()?;
    let mut y = xf.broadcast_div(&r)?;
    if let Some(w) = weight {
        y = y.broadcast_mul(&w.to_dtype(DType::F32)?)?;
    }
    y.to_dtype(x.dtype())
}

fn layer_norm(x: &Tensor, weight: &Tensor, bias: &Tensor, eps: f64) -> Result<Tensor> {
    let xf = x.to_dtype(DType::F32)?;
    let mean = xf.mean_keepdim(D::Minus1)?;
    let c = xf.broadcast_sub(&mean)?;
    let var = c.sqr()?.mean_keepdim(D::Minus1)?;
    let y = c.broadcast_div(&(var + eps)?.sqrt()?)?;
    y.broadcast_mul(&weight.to_dtype(DType::F32)?)?.broadcast_add(&bias.to_dtype(DType::F32)?)?.to_dtype(x.dtype())
}

struct Block {
    norm1: Tensor,
    qkv: Linear,
    out: Linear,
    scale1: Tensor,
    norm2: Tensor,
    w1: Linear,
    w2: Linear,
    scale2: Tensor,
}

impl Block {
    fn load(w: &mut Weights, i: usize, device: &Device) -> Result<Self> {
        let n = format!("decoder.transformer_blocks.{i}");
        let t = |w: &mut Weights, name: String| w.take(&name, DType::BF16).and_then(|x| x.to_device(device));
        Ok(Self {
            norm1: t(w, format!("{n}.norm1.weight"))?,
            qkv: linear(w, &format!("{n}.attn.to_qkv"), device)?,
            out: linear(w, &format!("{n}.attn.to_out"), device)?,
            scale1: t(w, format!("{n}.scale1"))?,
            norm2: t(w, format!("{n}.norm2.weight"))?,
            w1: linear(w, &format!("{n}.ff.w1"), device)?,
            w2: linear(w, &format!("{n}.ff.w2"), device)?,
            scale2: t(w, format!("{n}.scale2"))?,
        })
    }

    fn forward(&self, x: &Tensor, rope: &Rope) -> Result<Tensor> {
        let (_, s, _) = x.dims3()?;
        let h = rms_norm(x, Some(&self.norm1), EPS)?;
        let qkv = self.qkv.forward(&h)?;
        // The reference views qkv as [B, S, heads, 3 * dim_head] and chunks the last
        // axis: each head's 192 columns are [q(64), k(64), v(64)] in turn.
        let qkv = qkv.reshape((1, s, HEADS, 3, HEAD_DIM))?;
        let split = |i: usize| -> Result<Tensor> {
            Ok(qkv.narrow(3, i, 1)?.squeeze(3)?.transpose(1, 2)?.contiguous()?)
        };
        let q = rope.turn(&rms_norm(&split(0)?, None, EPS)?)?;
        let k = rope.turn(&rms_norm(&split(1)?, None, EPS)?)?;
        let v = split(2)?;
        // Flash attention in Artmancer is for 128-wide heads: pad 64 -> 128 with zeros.
        let pad = |t: &Tensor| -> Result<Tensor> {
            let z = Tensor::zeros((1, HEADS, s, 128 - HEAD_DIM), t.dtype(), t.device())?;
            Tensor::cat(&[t, &z], 3)
        };
        let (qp, kp, vp) = (pad(&q)?, pad(&k)?, pad(&v)?);
        let y = attention(&qp, &kp, &vp, MAX_SCORES)?;
        let y = y.reshape((1, s, HEADS, 128))?.narrow(3, 0, HEAD_DIM)?.contiguous()?.reshape((1, s, DIM))?;
        let a = self.out.forward(&y)?;
        let x = (x + a.broadcast_mul(&self.scale1)?)?;
        let h = rms_norm(&x, Some(&self.norm2), EPS)?;
        let h = self.w1.forward(&h)?;
        let parts = h.chunk(2, D::Minus1)?;
        let h = (parts[0].silu()? * &parts[1])?;
        let f = self.w2.forward(&h)?;
        &x + f.broadcast_mul(&self.scale2)?
    }
}

/// ViT3D decoder's 3-D RoPE (48-wide head, split-half over the full width).
struct Rope {
    cos: Tensor,
    sin: Tensor,
}

impl Rope {
    fn new(t: usize, h: usize, w: usize, device: &Device) -> Result<Self> {
        // inv_freq = 1 / 100 ** arange(0, 1, 0.125), 8 values per axis
        let inv: Vec<f64> = (0..8).map(|i| 100f64.powf(-(i as f64) * 0.125)).collect();
        let count = t * h * w + 1 + REGISTERS;
        let mut cos = Vec::with_capacity(count * 24);
        let mut sin = Vec::with_capacity(count * 24);
        let coord = |i: usize, n: usize| -> f64 { 2.0 * ((i as f64 + 0.5) / n as f64) - 1.0 };
        for idx in 0..count {
            let (tt, hh, ww) = if idx < t * h * w {
                let ti = idx / (h * w);
                let hi = (idx / w) % h;
                let wi = idx % w;
                (coord(ti, t), coord(hi, h), coord(wi, w))
            } else {
                (0.0, 0.0, 0.0)
            };
            for &p in &[tt, hh, ww] {
                for &f in &inv {
                    let a = 2.0 * std::f64::consts::PI * p * f;
                    cos.push(a.cos() as f32);
                    sin.push(a.sin() as f32);
                }
            }
        }
        Ok(Self {
            cos: Tensor::from_vec(cos, (count, 24), device)?,
            sin: Tensor::from_vec(sin, (count, 24), device)?,
        })
    }

    fn turn(&self, x: &Tensor) -> Result<Tensor> {
        let dt = x.dtype();
        let xf = x.to_dtype(DType::F32)?;
        let a = xf.narrow(3, 0, 24)?;
        let b = xf.narrow(3, 24, 24)?;
        let na = (a.broadcast_mul(&self.cos)? - b.broadcast_mul(&self.sin)?)?;
        let nb = (b.broadcast_mul(&self.cos)? + a.broadcast_mul(&self.sin)?)?;
        let rot = Tensor::cat(&[na, nb], 3)?;
        let rest = xf.narrow(3, 48, HEAD_DIM - 48)?;
        Tensor::cat(&[rot, rest], 3)?.to_dtype(dt)
    }
}

pub struct VideoVaeDecoder {
    device: Device,
    /// 1x1 post-quant conv as a 24 -> 24 matrix.
    post: Linear,
    x_embed: Linear,
    registers: Tensor,
    blocks: Vec<Block>,
    norm_out_w: Tensor,
    norm_out_b: Tensor,
    proj_out: Linear,
    mean: Tensor,
    std: Tensor,
}

impl VideoVaeDecoder {
    pub fn load(file: &Path, device: &Device) -> Result<Self> {
        let mut w = Weights::open(&[file])?;
        let mean = w.take("latents_mean", DType::F32)?.to_device(device)?;
        let std = w.take("latents_std", DType::F32)?.to_device(device)?;
        // post_quant_conv.weight is [24, 24, 1, 1, 1]
        let pw = w.take("post_quant_conv.weight", DType::BF16)?.reshape((LATENT_CHANNELS, LATENT_CHANNELS))?.to_device(device)?;
        let pb = w.take("post_quant_conv.bias", DType::BF16)?.to_device(device)?;
        let post = Linear::new(pw, Some(pb));
        let x_embed = linear(&mut w, "decoder.x_embedder", device)?;
        let registers = w.take("decoder.register_tokens", DType::BF16)?.to_device(device)?;
        let mut blocks = Vec::with_capacity(LAYERS);
        for i in 0..LAYERS {
            blocks.push(Block::load(&mut w, i, device)?);
        }
        let norm_out_w = w.take("decoder.norm_out.weight", DType::BF16)?.to_device(device)?;
        let norm_out_b = w.take("decoder.norm_out.bias", DType::BF16)?.to_device(device)?;
        let proj_out = linear(&mut w, "decoder.proj_out", device)?;
        Ok(Self { device: device.clone(), post, x_embed, registers, blocks, norm_out_w, norm_out_b, proj_out, mean, std })
    }

    /// [1, 24, T, H, W] normalised latent -> raw decoder output [1, 3, T*4, H*16, W*16] in F32.
    fn decode_pixels(&self, z: &Tensor) -> Result<Tensor> {
        let (_, _, t, h, w) = z.dims5()?;
        // post-quant 1x1 conv over channels
        let x = z.to_dtype(DType::BF16)?.permute((0, 2, 3, 4, 1))?.contiguous()?;
        let (_, tt, hh, ww, c) = x.dims5()?;
        let flat = x.reshape((1, tt * hh * ww, c))?;
        let flat = self.post.forward(&flat)?;
        let x = flat.reshape((1, tt, hh, ww, LATENT_CHANNELS))?;
        // tokens are [t, h, w] with channels last (already so after the permute)
        let tokens = x.reshape((1, tt * hh * ww, LATENT_CHANNELS))?;
        let mut hseq = self.x_embed.forward(&tokens)?;
        let s = hseq.dim(1)?;
        let suffix = Tensor::zeros((1, 1, DIM), DType::BF16, &self.device)?;
        hseq = Tensor::cat(&[hseq, self.registers.clone(), suffix], 1)?;
        let rope = Rope::new(t, h, w, &self.device)?;
        let mut x = hseq;
        for (i, block) in self.blocks.iter().enumerate() {
            x = block.forward(&x, &rope)?;
            if i % 12 == 11 {
                krea2::laps::note(format!("video VAE block {} done", i + 1));
            }
        }
        // drop the register and zero suffix tokens before the head
        let x = x.narrow(1, 0, s)?;
        let y = layer_norm(&x, &self.norm_out_w, &self.norm_out_b, EPS)?;
        let y = self.proj_out.forward(&y)?.to_dtype(DType::F32)?.squeeze(0)?;
        // [T, H, W, 3, pt, ph, pw] -> [up, c, t, pt, h, ph, w, pw]
        let y = y.reshape(vec![t, h, w, OUT_CHANNELS, PATCH_T, PATCH, PATCH])?;
        let out = y.permute(vec![3, 0, 4, 1, 5, 2, 6])?.contiguous()?.reshape((1, OUT_CHANNELS, t * PATCH_T, h * PATCH, w * PATCH))?;
        Ok(out.to_dtype(DType::F32)?)
    }

    /// The number of real pixel frames a latent of `z_len` frames decodes to.
    fn expected_frames(z_len: usize) -> usize {
        if z_len == 1 {
            return 1;
        }
        let pseudo = z_len + TOKEN_DROP;
        let mut pad = (TOKENS_CHUNK - pseudo % TOKENS_CHUNK) % TOKENS_CHUNK;
        let mut pseudo = pseudo + pad;
        let mut chunks = pseudo / TOKENS_CHUNK - usize::from(TOKEN_DROP > 0);
        if chunks < 1 {
            pad += TOKENS_CHUNK;
            pseudo += TOKENS_CHUNK;
            chunks += 1;
        }
        let _ = pseudo;
        let chunk_dec = TOKENS_CHUNK * RATIO_T;
        let mut total = 0usize;
        let mut overlap = 0usize;
        for i in 0..chunks {
            let start = i * TOKENS_CHUNK;
            let end = start + TOKENS_CHUNK + TOKEN_OVERLAP;
            let clip = end.min(z_len + pad).saturating_sub(start.min(z_len + pad));
            let frames = clip * RATIO_T;
            let j0 = chunk_dec.min(frames).saturating_sub(FRAME_PRE_PADDING);
            total += j0;
            let j1 = (chunk_dec * 2).min(frames).saturating_sub(chunk_dec + FRAME_PRE_PADDING);
            overlap = j1;
        }
        total += overlap;
        let pad_frames = if pad == 0 {
            0
        } else {
            let intra_tail = CLIP_LENGTH % RATIO_T;
            (0..pad).map(|k| if (z_len + k) % TOKENS_CHUNK == 0 { intra_tail } else { RATIO_T }).sum::<usize>()
        };
        total - pad_frames
    }

    fn decode_chunk(&self, z: &Tensor) -> Result<Tensor> {
        let (_, _, t, h, w) = z.dims5()?;
        if t == 1 {
            // still latent: decoded as a full clip of copies, keep its first real frame
            let z = z.repeat((1, 1, TOKENS_CHUNK, 1, 1))?;
            let dec = self.decode_pixels(&z)?;
            return dec.narrow(2, FRAME_PRE_PADDING, 1);
        }
        self.decode_pixels(z)
    }

    fn decode_temporal(&self, z: &Tensor) -> Result<Vec<Tensor>> {
        let z_len = z.dim(2)?;
        let mut pseudo = z_len + TOKEN_DROP;
        let mut pad_tokens = (TOKENS_CHUNK - pseudo % TOKENS_CHUNK) % TOKENS_CHUNK;
        pseudo += pad_tokens;
        let mut num_chunks = pseudo / TOKENS_CHUNK - usize::from(TOKEN_DROP > 0);
        if num_chunks < 1 {
            // too few tokens for one chunk (e.g. T_lat == 2): pad an extra chunk
            pad_tokens += TOKENS_CHUNK;
            num_chunks += 1;
        }
        let z = if pad_tokens > 0 {
            let last = z.narrow(2, z_len - 1, 1)?;
            let pad = last.repeat((1, 1, pad_tokens, 1, 1))?;
            Tensor::cat(&[z, &pad], 2)?
        } else {
            z.clone()
        };
        let z_len_pad = z.dim(2)?;
        let chunk_dec = TOKENS_CHUNK * RATIO_T; // 20
        let mut out_chunks: Vec<Tensor> = Vec::new();
        let mut overlap: Option<Tensor> = None;
        for i in 0..num_chunks {
            let start = i * TOKENS_CHUNK;
            let end = (start + TOKENS_CHUNK + TOKEN_OVERLAP).min(z_len_pad);
            let clip_z = z.narrow(2, start, end - start)?;
            let dec = self.decode_chunk(&clip_z)?; // [1,3,clip_frames,H,W]
            let frames = dec.dim(2)?;
            // j = 0: frames 0..20, then trim the 3 padding frames
            let j0_end = chunk_dec.min(frames);
            let mut part0 = if j0_end > FRAME_PRE_PADDING { dec.narrow(2, FRAME_PRE_PADDING, j0_end - FRAME_PRE_PADDING)?.contiguous()? } else { dec.narrow(2, 0, 0)? };
            if let Some(prev) = overlap.take() {
                part0 = blend(&prev, &part0, FRAME_OVERLAP)?;
            }
            if part0.dim(2)? > 0 {
                out_chunks.push(part0);
            }
            // j = 1: frames 20..min(40, frames), trim the 3 padding frames
            let j1_start = chunk_dec;
            let j1_end = (chunk_dec * 2).min(frames);
            if j1_end > j1_start + FRAME_PRE_PADDING {
                overlap = Some(dec.narrow(2, j1_start + FRAME_PRE_PADDING, j1_end - j1_start - FRAME_PRE_PADDING)?.contiguous()?);
            }
            if i == num_chunks - 1 {
                if let Some(last) = overlap.take() {
                    if last.dim(2)? > 0 {
                        out_chunks.push(last);
                    }
                }
            }
        }
        Ok(out_chunks)
    }

    /// z: [1, 24, T, H, W] normalised latents -> RGB frames in [0, 1] as bytes.
    pub fn decode(&self, z: &Tensor) -> Result<DecodedVideo> {
        let (_, _, t, h, w) = z.dims5()?;
        let std = self.std.reshape((1, LATENT_CHANNELS, 1, 1, 1))?;
        let mean = self.mean.reshape((1, LATENT_CHANNELS, 1, 1, 1))?;
        let z = z.to_dtype(DType::F32)?.to_device(&self.device)?;
        let z = z.broadcast_mul(&std)?.broadcast_add(&mean)?;
        let chunks = if t == 1 { vec![self.decode_chunk(&z)?] } else { self.decode_temporal(&z)? };
        let width = w * PATCH;
        let height = h * PATCH;
        let mut frames = Vec::new();
        for chunk in chunks {
            let c = chunk.to_dtype(DType::F32)?.to_device(&Device::Cpu)?;
            let frames_n = c.dim(2)?;
            let data = c.flatten_all()?.to_vec1::<f32>()?;
            let per_frame = OUT_CHANNELS * height * width;
            for f in 0..frames_n {
                let base = f * per_frame;
                let mut rgb = vec![0u8; width * height * 3];
                for i in 0..width * height {
                    for ch in 0..3 {
                        let v = data[base + ch * width * height + i] * IMAGENET_STD[ch] + IMAGENET_MEAN[ch];
                        rgb[i * 3 + ch] = (v.clamp(0.0, 1.0) * 255.0).round() as u8;
                    }
                }
                frames.push(rgb);
            }
        }
        frames.truncate(Self::expected_frames(t));
        Ok(DecodedVideo { width, height, frames })
    }
}

/// Blend the tail of `a` into the head of `b` over `extent` frames along the time axis.
fn blend(a: &Tensor, b: &Tensor, extent: usize) -> Result<Tensor> {
    let (a_f, b_f) = (a.dim(2)?, b.dim(2)?);
    if a_f == 0 || b_f == 0 {
        return b.clone().contiguous();
    }
    let n = extent.min(a_f).min(b_f);
    let a_tail = a.narrow(2, a_f - n, n)?;
    let b_head = b.narrow(2, 0, n)?;
    let mut weights_a = Vec::with_capacity(n);
    let mut weights_b = Vec::with_capacity(n);
    for i in 0..n {
        let pos = i as f32 / n as f32;
        weights_a.push(1.0 - pos);
        weights_b.push(pos);
    }
    let wa = Tensor::from_vec(weights_a, (1, 1, n, 1, 1), &b.device())?;
    let wb = Tensor::from_vec(weights_b, (1, 1, n, 1, 1), &b.device())?;
    let mixed = (a_tail.to_dtype(DType::F32)?.broadcast_mul(&wa)? + b_head.to_dtype(DType::F32)?.broadcast_mul(&wb)?)?;
    let mixed = mixed.to_dtype(b.dtype())?;
    let rest = if b_f > n { b.narrow(2, n, b_f - n)? } else { b.narrow(2, 0, 0)? };
    Tensor::cat(&[mixed, rest], 2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn temporal_chunks_give_the_trained_frame_count() {
        // 37 latent frames -> 7 chunks of 5 with 2 overlap tokens (16) -> 124 frames
        let total = |z_len: usize| -> usize {
            let pseudo = z_len + TOKEN_DROP;
            let pad = (TOKENS_CHUNK - pseudo % TOKENS_CHUNK) % TOKENS_CHUNK;
            let pseudo = pseudo + pad;
            let chunks = (pseudo / TOKENS_CHUNK - 1).max(1);
            let mut frames = 0usize;
            let mut overlap = 0usize;
            for i in 0..chunks {
                let start = i * TOKENS_CHUNK;
                let len = (start + TOKENS_CHUNK + TOKEN_OVERLAP).min(z_len) - start.min(z_len);
                let clip = len * RATIO_T;
                let j0 = chunk_dec_frames(clip, 0);
                frames += j0;
                overlap = chunk_dec_frames(clip, 1);
            }
            frames + overlap
        };
        fn chunk_dec_frames(clip: usize, j: usize) -> usize {
            let start = j * (TOKENS_CHUNK * RATIO_T);
            let end = (start + TOKENS_CHUNK * RATIO_T).min(clip);
            (end.saturating_sub(start)).saturating_sub(FRAME_PRE_PADDING)
        }
        assert_eq!(total(37), 124);
        assert_eq!(CLIP_LENGTH % RATIO_T, 1);
    }
}

