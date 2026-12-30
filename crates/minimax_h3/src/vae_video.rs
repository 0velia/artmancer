//! MiniMax-H3 video VAE: decoder and encoder.
//!
//! Follows diffusers' `AutoencoderKLMiniMaxH3` (Apache-2.0, Copyright 2026 The MiniMax and
//! HuggingFace Teams). The decoder is a 36-layer ViT over one token per latent voxel with 3-D
//! rotary positions, spatial tiling (256 px tiles, 64 px minimum overlap, blended) and the
//! temporal chunking that turns `5k + 2` latent frames into `17k + 5` pixel frames. The encoder
//! is a causal 3D CNN with per-frame GroupNorm, reflect-padded 3x3 convolutions, temporal and
//! spatial downsampling, and the same spatial tiling; a single picture goes through it as one
//! frame and gives one latent frame. The weights are read by their checkpoint names.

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

/// Spatial tile size and minimum overlap between tiles, in pixels.
const TILE: usize = 256;
const TILE_OVERLAP: usize = 64;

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
        // The checkpoint stores each head's 192 columns as [q(64), k(64), v(64)].
        let qkv = qkv.reshape((1, s, HEADS, 3, HEAD_DIM))?;
        let split = |i: usize| -> Result<Tensor> { qkv.narrow(3, i, 1)?.squeeze(3)?.transpose(1, 2)?.contiguous() };
        let q = rope.turn(&rms_norm(&split(0)?, None, EPS)?)?;
        let k = rope.turn(&rms_norm(&split(1)?, None, EPS)?)?;
        let v = split(2)?;
        // Flash attention is compiled for 128-wide heads, so pad 64 -> 128 with zeros and
        // pre-scale q: 1/sqrt(128) * sqrt(2) = 1/sqrt(64), the reference's softmax scale.
        let q = (&q * std::f64::consts::SQRT_2)?;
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

/// ViT3D decoder's 3-D RoPE: 8 frequencies per axis, rotating the first 48 of 64 channels in
/// split halves, cosine for the `(t, h, w)` coordinates normalised to `[-1, 1)`.
struct Rope {
    cos: Tensor,
    sin: Tensor,
}

impl Rope {
    fn new(t: usize, h: usize, w: usize, device: &Device) -> Result<Self> {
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

    /// `[1, 24, T, H, W]` denormalised latent -> raw decoder output `[1, 3, T*4, H*16, W*16]` in f32.
    fn decode_pixels(&self, z: &Tensor) -> Result<Tensor> {
        let (_, _, t, h, w) = z.dims5()?;
        let tokens = z.to_dtype(DType::BF16)?.permute((0, 2, 3, 4, 1))?.contiguous()?.reshape((1, t * h * w, LATENT_CHANNELS))?;
        let tokens = self.post.forward(&tokens)?;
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
        // The register and zero suffix tokens are dropped before the head.
        let x = x.narrow(1, 0, s)?;
        let y = layer_norm(&x, &self.norm_out_w, &self.norm_out_b, EPS)?;
        let y = self.proj_out.forward(&y)?.to_dtype(DType::F32)?.squeeze(0)?;
        // [T, H, W, 3, pt, ph, pw] -> [3, T, pt, H, ph, W, pw]
        let y = y.reshape(vec![t, h, w, OUT_CHANNELS, PATCH_T, PATCH, PATCH])?;
        y.permute(vec![3, 0, 4, 1, 5, 2, 6])?.contiguous()?.reshape((1, OUT_CHANNELS, t * PATCH_T, h * PATCH, w * PATCH))
    }

    /// The pixel frames that `t` latent frames decode to: `17k + 5` pixel frames for `5k + 2`
    /// latent frames, or 1 for a picture.
    pub fn frames_for(t: usize) -> usize {
        if t == 1 {
            1
        } else {
            (t - 2) / TOKENS_CHUNK * CLIP_LENGTH + 5
        }
    }

    /// One temporal clip, decoded tile by tile in space and stitched with blended overlaps.
    fn decode_clip(&self, z: &Tensor) -> Result<Tensor> {
        let (_, _, _, h_lat, w_lat) = z.dims5()?;
        let (y_starts, y_lens, y_overlaps) = split_tiles(h_lat * PATCH, TILE, TILE_OVERLAP);
        let (x_starts, x_lens, x_overlaps) = split_tiles(w_lat * PATCH, TILE, TILE_OVERLAP);
        let mut tiles: Vec<Vec<Tensor>> = Vec::with_capacity(y_starts.len());
        for (i, &y0) in y_starts.iter().enumerate() {
            let mut row = Vec::with_capacity(x_starts.len());
            for (j, &x0) in x_starts.iter().enumerate() {
                let tile = z.narrow(3, y0 / PATCH, y_lens[i] / PATCH)?.narrow(4, x0 / PATCH, x_lens[j] / PATCH)?;
                row.push(self.decode_pixels(&tile)?);
            }
            tiles.push(row);
        }
        stitch_tiles(&tiles, &y_overlaps, &x_overlaps)
    }

    /// Chunked temporal decode: `[1, 24, T, H, W]` denormalised latent -> `[1, 3, frames, H*16, W*16]`.
    fn decode_temporal(&self, z: &Tensor) -> Result<Tensor> {
        let z_len = z.dim(2)?;
        let num_tokens = z_len + TOKEN_DROP;
        let mut pad_tokens = (TOKENS_CHUNK - num_tokens % TOKENS_CHUNK) % TOKENS_CHUNK;
        // The first chunk's pre-padding frames are dropped, so one chunk fewer than the token count.
        let mut num_chunks = (num_tokens + pad_tokens) / TOKENS_CHUNK - 1;
        if num_chunks < 1 {
            // Too few tokens for one chunk: repeat the last latent frame by a whole chunk.
            pad_tokens += TOKENS_CHUNK;
            num_chunks += 1;
        }
        let z = if pad_tokens > 0 {
            let last = z.narrow(2, z_len - 1, 1)?;
            Tensor::cat(&[z, &last.repeat((1, 1, pad_tokens, 1, 1))?], 2)?
        } else {
            z.clone()
        };
        let padded_len = z.dim(2)?;
        let chunk_frames = TOKENS_CHUNK * RATIO_T; // 20
        let mut pieces: Vec<Tensor> = Vec::new();
        let mut overlap: Option<Tensor> = None;
        for i in 0..num_chunks {
            let start = i * TOKENS_CHUNK;
            let end = (start + TOKENS_CHUNK + TOKEN_OVERLAP).min(padded_len);
            let clip = self.decode_clip(&z.narrow(2, start, end - start)?)?;
            let frames = clip.dim(2)?;
            for j in 0..2 {
                let frame_start = j * chunk_frames;
                let frame_end = (frame_start + chunk_frames).min(frames);
                if frame_end <= frame_start + FRAME_PRE_PADDING {
                    continue;
                }
                let chunk = clip.narrow(2, frame_start + FRAME_PRE_PADDING, frame_end - frame_start - FRAME_PRE_PADDING)?;
                if j == 0 {
                    let chunk = match overlap.take() {
                        Some(prev) => blend(&prev, &chunk, FRAME_OVERLAP, 2)?,
                        None => chunk.contiguous()?,
                    };
                    pieces.push(chunk);
                } else {
                    overlap = Some(chunk.contiguous()?);
                }
            }
        }
        if let Some(last) = overlap.take() {
            pieces.push(last);
        }
        let dec = Tensor::cat(&pieces, 2)?;
        if pad_tokens > 0 {
            // Frames produced from repeated trailing latent frames were never requested.
            let intra_tail = CLIP_LENGTH % RATIO_T;
            let pad_frames: usize = (0..pad_tokens)
                .map(|k| if intra_tail > 0 && (z_len + k) % TOKENS_CHUNK == 0 { intra_tail } else { RATIO_T })
                .sum();
            let keep = dec.dim(2)?.saturating_sub(pad_frames);
            return dec.narrow(2, 0, keep)?.contiguous();
        }
        Ok(dec)
    }

    /// `z`: `[1, 24, T, H, W]` normalised latents -> RGB frames in `[0, 1]` as bytes.
    pub fn decode(&self, z: &Tensor) -> Result<DecodedVideo> {
        let (_, _, t, h, w) = z.dims5()?;
        if t != 1 && t % TOKENS_CHUNK != 2 {
            candle_core::bail!("a video latent has 5k + 2 frames, or 1 for a picture, not {t}")
        }
        let std = self.std.reshape((1, LATENT_CHANNELS, 1, 1, 1))?;
        let mean = self.mean.reshape((1, LATENT_CHANNELS, 1, 1, 1))?;
        let z = z.to_dtype(DType::F32)?.to_device(&self.device)?;
        let z = z.broadcast_mul(&std)?.broadcast_add(&mean)?;
        let chunks = if t == 1 {
            // A picture has no temporal extent: run a full chunk of copies, keep one real frame.
            let clip = self.decode_clip(&z.repeat((1, 1, TOKENS_CHUNK, 1, 1))?)?;
            vec![clip.narrow(2, FRAME_PRE_PADDING, 1)?]
        } else {
            vec![self.decode_temporal(&z)?]
        };
        let (width, height) = (w * PATCH, h * PATCH);
        let rgb_mean = Tensor::new(&IMAGENET_MEAN, &self.device)?.reshape((1, OUT_CHANNELS, 1, 1, 1))?;
        let rgb_std = Tensor::new(&IMAGENET_STD, &self.device)?.reshape((1, OUT_CHANNELS, 1, 1, 1))?;
        let per_frame = width * height * 3;
        let mut frames = Vec::with_capacity(Self::frames_for(t));
        for chunk in chunks {
            let bytes = chunk
                .broadcast_mul(&rgb_std)?
                .broadcast_add(&rgb_mean)?
                .clamp(0f64, 1f64)?
                .affine(255.0, 0.5)?
                .floor()?
                .to_dtype(DType::U8)?
                .permute((0, 2, 3, 4, 1))?
                .contiguous()?
                .flatten_all()?
                .to_vec1::<u8>()?;
            frames.extend(bytes.chunks_exact(per_frame).map(<[u8]>::to_vec));
        }
        frames.truncate(Self::frames_for(t));
        Ok(DecodedVideo { width, height, frames })
    }
}

/// Lay `tile_size`-wide tiles over `length`, overlapping by at least `min_overlap`. Extra overlap
/// is spread over the gaps in whole 16-pixel patches so every tile boundary maps onto latents.
fn split_tiles(length: usize, tile_size: usize, min_overlap: usize) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
    if tile_size >= length {
        return (vec![0], vec![length], Vec::new());
    }
    let mut num_tiles = length.div_ceil(tile_size);
    while tile_size * num_tiles < length + min_overlap * (num_tiles - 1) {
        num_tiles += 1;
    }
    let mut overlaps = vec![min_overlap; num_tiles - 1];
    let remaining = tile_size * num_tiles - overlaps.iter().sum::<usize>() - length;
    for i in 0..remaining / PATCH {
        overlaps[i % (num_tiles - 1)] += PATCH;
    }
    let mut starts = vec![0];
    for i in 0..num_tiles - 1 {
        starts.push(starts[i] + tile_size - overlaps[i]);
    }
    (starts, vec![tile_size; num_tiles], overlaps)
}

/// Blend the tail of `a` into the head of `b` over `extent` positions along `axis`, keeping the
/// rest of `b`. The weights ramp linearly from all-`a` to all-`b`.
fn blend(a: &Tensor, b: &Tensor, extent: usize, axis: usize) -> Result<Tensor> {
    let (a_len, b_len) = (a.dim(axis)?, b.dim(axis)?);
    let n = extent.min(a_len).min(b_len);
    if n == 0 {
        return b.contiguous();
    }
    let a_tail = a.narrow(axis, a_len - n, n)?;
    let b_head = b.narrow(axis, 0, n)?;
    let mut shape = vec![1usize; a.rank()];
    shape[axis] = n;
    let pos: Vec<f32> = (0..n).map(|i| i as f32 / n as f32).collect();
    let weight_a = Tensor::from_vec(pos.iter().map(|p| 1.0 - p).collect(), shape.clone(), b.device())?;
    let weight_b = Tensor::from_vec(pos, shape, b.device())?;
    let mixed = (a_tail.to_dtype(DType::F32)?.broadcast_mul(&weight_a)?
        + b_head.to_dtype(DType::F32)?.broadcast_mul(&weight_b)?)?
    .to_dtype(b.dtype())?;
    if n == b_len {
        return mixed.contiguous();
    }
    Tensor::cat(&[mixed, b.narrow(axis, n, b_len - n)?], axis)
}

/// Join a grid of `[1, 3, F, H, W]` tiles into one clip: blend each tile's top/left edge into its
/// neighbour, then trim the overlap from every tile that has a neighbour after it.
fn stitch_tiles(tiles: &[Vec<Tensor>], height_overlaps: &[usize], width_overlaps: &[usize]) -> Result<Tensor> {
    let rows = tiles.len();
    let cols = tiles[0].len();
    let mut out_rows: Vec<Tensor> = Vec::with_capacity(rows);
    for i in 0..rows {
        let mut out_row: Vec<Tensor> = Vec::with_capacity(cols);
        for j in 0..cols {
            let mut tile = tiles[i][j].clone();
            if i > 0 {
                tile = blend(&tiles[i - 1][j], &tile, height_overlaps[i - 1], 3)?;
            }
            if j > 0 {
                tile = blend(&tiles[i][j - 1], &tile, width_overlaps[j - 1], 4)?;
            }
            if i < rows - 1 {
                let keep = tile.dim(3)? - height_overlaps[i];
                tile = tile.narrow(3, 0, keep)?.contiguous()?;
            }
            if j < cols - 1 {
                let keep = tile.dim(4)? - width_overlaps[j];
                tile = tile.narrow(4, 0, keep)?.contiguous()?;
            }
            out_row.push(tile);
        }
        out_rows.push(Tensor::cat(&out_row, 4)?);
    }
    Tensor::cat(&out_rows, 3)
}

// ---------------------------------------------------------------------------------------------
// Encoder: a causal 3D CNN for keyframe pictures.
// ---------------------------------------------------------------------------------------------

const ENC_CHANNELS: [usize; 6] = [128, 256, 256, 512, 512, 1024];
const SPATIAL_STRIDE: [usize; 6] = [2, 2, 2, 2, 1, 1];
const TEMPORAL_STRIDE: [usize; 6] = [1, 2, 2, 1, 1, 1];
const LAYERS_PER_BLOCK: usize = 2;
const GROUPS: usize = 32;
const GN_EPS: f64 = 1e-6;

/// Spatial reflection of a 5D `[N, C, T, H, W]` tensor: `(top, bottom, left, right)`.
fn reflect_pad_spatial(x: &Tensor, top: usize, bottom: usize, left: usize, right: usize) -> Result<Tensor> {
    let mut t = x.clone();
    if top > 0 {
        let edge = t.narrow(3, 1, top)?.contiguous()?.flip(&[3])?;
        t = Tensor::cat(&[&edge, &t], 3)?;
    }
    if bottom > 0 {
        let h = t.dim(3)?;
        let edge = t.narrow(3, h - 1 - bottom, bottom)?.contiguous()?.flip(&[3])?;
        t = Tensor::cat(&[&t, &edge], 3)?;
    }
    if left > 0 {
        let edge = t.narrow(4, 1, left)?.contiguous()?.flip(&[4])?;
        t = Tensor::cat(&[&edge, &t], 4)?;
    }
    if right > 0 {
        let w = t.dim(4)?;
        let edge = t.narrow(4, w - 1 - right, right)?.contiguous()?.flip(&[4])?;
        t = Tensor::cat(&[&t, &edge], 4)?;
    }
    Ok(t)
}

/// A causal 3D convolution: `kt - 1` zero frames in front along time, no padding behind.
/// Weight is `[out, in, kt, kh, kw]`, and each temporal tap is a plain 2D convolution.
struct CausalConv3d {
    weight: Tensor,
    bias: Option<Tensor>,
}

impl CausalConv3d {
    fn load(w: &mut Weights, name: &str, device: &Device) -> Result<Self> {
        Ok(Self {
            weight: w.take(&format!("{name}.weight"), DType::F32)?.to_device(device)?,
            bias: Some(w.take(&format!("{name}.bias"), DType::F32)?.to_device(device)?),
        })
    }

    /// `x` is `[N, C, T, H, W]`; `spatial_pad` was already applied by the caller.
    fn forward(&self, x: &Tensor, stride_t: usize, stride_s: usize) -> Result<Tensor> {
        let (n, _, t_in, _, _) = x.dims5()?;
        let (cout, _, kt, _, _) = self.weight.dims5()?;
        let tp = kt - 1;
        let t_out = (t_in + tp - kt) / stride_t + 1;
        let bias = match &self.bias {
            Some(b) => Some(b.reshape((1, cout, 1, 1))?),
            None => None,
        };
        let mut outputs = Vec::with_capacity(t_out);
        for to in 0..t_out {
            let mut sum: Option<Tensor> = None;
            for dt in 0..kt {
                let ti = to * stride_t + dt;
                if ti < tp {
                    continue;
                }
                let ti = ti - tp;
                if ti >= t_in {
                    continue;
                }
                let frame = x.narrow(2, ti, 1)?.squeeze(2)?.contiguous()?;
                let kernel = self.weight.narrow(2, dt, 1)?.squeeze(2)?.contiguous()?;
                let y = frame.conv2d(&kernel, 0, stride_s, 1, 1)?;
                sum = Some(match sum {
                    Some(s) => (&s + y)?,
                    None => y,
                });
            }
            let mut y = sum.expect("at least the last tap is in range");
            if let Some(b) = &bias {
                y = y.broadcast_add(b)?;
            }
            outputs.push(y.unsqueeze(2)?);
        }
        let _ = n;
        Tensor::cat(&outputs, 2)
    }

    /// The usual causal 3x3 convolution: reflect-pad the sides by one, then convolve.
    fn forward_padded(&self, x: &Tensor, stride_t: usize, stride_s: usize) -> Result<Tensor> {
        let padded = reflect_pad_spatial(x, 1, 1, 1, 1)?;
        self.forward(&padded, stride_t, stride_s)
    }
}

/// GroupNorm over each frame on its own (`use_t_isolated_gn`), affine per channel.
#[derive(Clone)]
struct FrameGroupNorm {
    weight: Tensor,
    bias: Tensor,
}

impl FrameGroupNorm {
    fn load(w: &mut Weights, name: &str, device: &Device) -> Result<Self> {
        Ok(Self {
            weight: w.take(&format!("{name}.weight"), DType::F32)?.to_device(device)?,
            bias: w.take(&format!("{name}.bias"), DType::F32)?.to_device(device)?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (n, c, t, h, w) = x.dims5()?;
        let xf = x.to_dtype(DType::F32)?;
        let frames = xf.permute((0, 2, 1, 3, 4))?.contiguous()?.reshape((n * t, GROUPS, (c / GROUPS) * h * w))?;
        let mean = frames.mean_keepdim(2)?;
        let centered = frames.broadcast_sub(&mean)?;
        let var = centered.sqr()?.mean_keepdim(2)?;
        let norm = centered.broadcast_div(&(var + GN_EPS)?.sqrt()?)?;
        let norm = norm.reshape((n, t, c, h, w))?.permute((0, 2, 1, 3, 4))?.contiguous()?;
        let weight = self.weight.reshape((1, c, 1, 1, 1))?;
        let bias = self.bias.reshape((1, c, 1, 1, 1))?;
        norm.broadcast_mul(&weight)?.broadcast_add(&bias)
    }
}

struct EncResnet {
    norm1: FrameGroupNorm,
    conv1: CausalConv3d,
    norm2: FrameGroupNorm,
    conv2: CausalConv3d,
    shortcut: Option<CausalConv3d>,
}

impl EncResnet {
    fn load(w: &mut Weights, name: &str, in_channels: usize, out_channels: usize, device: &Device) -> Result<Self> {
        let shortcut = if in_channels != out_channels {
            Some(CausalConv3d::load(w, &format!("{name}.nin_shortcut"), device)?)
        } else {
            None
        };
        Ok(Self {
            norm1: FrameGroupNorm::load(w, &format!("{name}.norm1"), device)?,
            conv1: CausalConv3d::load(w, &format!("{name}.conv1"), device)?,
            norm2: FrameGroupNorm::load(w, &format!("{name}.norm2"), device)?,
            conv2: CausalConv3d::load(w, &format!("{name}.conv2"), device)?,
            shortcut,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = self.norm1.forward(x)?.silu()?;
        let h = self.conv1.forward_padded(&h, 1, 1)?;
        let h = self.norm2.forward(&h)?.silu()?;
        let h = self.conv2.forward_padded(&h, 1, 1)?;
        let residual = match &self.shortcut {
            Some(c) => c.forward(x, 1, 1)?,
            None => x.clone(),
        };
        &residual + h
    }
}

struct EncDownBlock {
    resnets: Vec<EncResnet>,
    /// The strided causal convolution that halves the frame and possibly the time axis.
    downsample: Option<CausalConv3d>,
    temporal_stride: usize,
    spatial_stride: usize,
}

impl EncDownBlock {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mut h = x.clone();
        for r in &self.resnets {
            h = r.forward(&h)?;
        }
        if let Some(conv) = &self.downsample {
            let h = if self.spatial_stride == 2 { reflect_pad_spatial(&h, 0, 1, 0, 1)? } else { h };
            conv.forward(&h, self.temporal_stride, self.spatial_stride)
        } else {
            Ok(h)
        }
    }
}

pub struct VideoVaeEncoder {
    device: Device,
    mean: Tensor,
    std: Tensor,
    conv_in: CausalConv3d,
    blocks: Vec<EncDownBlock>,
    norm_out: FrameGroupNorm,
    conv_out: CausalConv3d,
    quant_conv: CausalConv3d,
}

impl VideoVaeEncoder {
    pub fn load(file: &Path, device: &Device) -> Result<Self> {
        let mut w = Weights::open(&[file])?;
        let mean = w.take("latents_mean", DType::F32)?.to_device(device)?;
        let std = w.take("latents_std", DType::F32)?.to_device(device)?;
        let conv_in = CausalConv3d::load(&mut w, "encoder.conv_in", device)?;
        let mut blocks = Vec::with_capacity(ENC_CHANNELS.len());
        let mut input_channels = ENC_CHANNELS[0];
        for i in 0..ENC_CHANNELS.len() {
            let out = ENC_CHANNELS[i];
            let mut resnets = Vec::with_capacity(LAYERS_PER_BLOCK);
            for j in 0..LAYERS_PER_BLOCK {
                let name = format!("encoder.down.{i}.block.{j}");
                let from = if j == 0 { input_channels } else { out };
                resnets.push(EncResnet::load(&mut w, &name, from, out, device)?);
            }
            let downsample = if TEMPORAL_STRIDE[i] * SPATIAL_STRIDE[i] > 1 {
                Some(CausalConv3d::load(&mut w, &format!("encoder.down.{i}.downsample.conv"), device)?)
            } else {
                None
            };
            blocks.push(EncDownBlock { resnets, downsample, temporal_stride: TEMPORAL_STRIDE[i], spatial_stride: SPATIAL_STRIDE[i] });
            input_channels = out;
        }
        let norm_out = FrameGroupNorm::load(&mut w, "encoder.norm_out", device)?;
        let conv_out = CausalConv3d::load(&mut w, "encoder.conv_out", device)?;
        let quant_conv = CausalConv3d::load(&mut w, "quant_conv", device)?;
        Ok(Self { device: device.clone(), mean, std, conv_in, blocks, norm_out, conv_out, quant_conv })
    }

    /// `[N, 3, T, H, W]` ImageNet-normalised pixels -> `[N, 24, T/4, H/16, W/16]` raw mean.
    fn encoder(&self, x: &Tensor) -> Result<Tensor> {
        let mut h = self.conv_in.forward_padded(x, 1, 1)?;
        for block in &self.blocks {
            h = block.forward(&h)?;
        }
        let h = self.norm_out.forward(&h)?.silu()?;
        let h = self.conv_out.forward_padded(&h, 1, 1)?;
        let moments = self.quant_conv.forward(&h, 1, 1)?;
        moments.narrow(1, 0, LATENT_CHANNELS)?.contiguous()
    }

    fn encode_clip(&self, x: &Tensor) -> Result<Tensor> {
        let (_, _, _, height, width) = x.dims5()?;
        let (y_starts, y_lens, y_overlaps) = split_tiles(height, TILE, TILE_OVERLAP);
        let (x_starts, x_lens, x_overlaps) = split_tiles(width, TILE, TILE_OVERLAP);
        if y_starts.len() == 1 && x_starts.len() == 1 {
            return self.encoder(x);
        }
        let mut tiles: Vec<Vec<Tensor>> = Vec::with_capacity(y_starts.len());
        for (i, &y0) in y_starts.iter().enumerate() {
            let mut row = Vec::with_capacity(x_starts.len());
            for (j, &x0) in x_starts.iter().enumerate() {
                let tile = x.narrow(3, y0, y_lens[i])?.narrow(4, x0, x_lens[j])?;
                row.push(self.encoder(&tile)?);
            }
            tiles.push(row);
        }
        let y_lat: Vec<usize> = y_overlaps.iter().map(|o| o / PATCH).collect();
        let x_lat: Vec<usize> = x_overlaps.iter().map(|o| o / PATCH).collect();
        stitch_tiles(&tiles, &y_lat, &x_lat)
    }

    /// One picture as RGB bytes in `[0, 1]`, `[1, 3, 1, H, W]` after ImageNet normalisation,
    /// becomes `[1, 24, 1, H/16, W/16]`: the mean latent, normalised with `latents_mean` and
    /// `latents_std` as the DiT expects its latents.
    pub fn encode_frame(&self, rgb: &[u8], width: usize, height: usize) -> Result<Tensor> {
        if rgb.len() != width * height * 3 {
            candle_core::bail!("a picture of {width} x {height} needs {} bytes, not {}", width * height * 3, rgb.len())
        }
        let count = width * height;
        let mut plane = vec![0f32; 3 * count];
        for (i, px) in rgb.chunks_exact(3).enumerate() {
            for c in 0..3 {
                plane[c * count + i] = (px[c] as f32 / 255.0 - IMAGENET_MEAN[c]) / IMAGENET_STD[c];
            }
        }
        let x = Tensor::from_vec(plane, (1, 3, 1, height, width), &self.device)?;
        let z = self.encode_clip(&x)?;
        let std = self.std.reshape((1, LATENT_CHANNELS, 1, 1, 1))?;
        let mean = self.mean.reshape((1, LATENT_CHANNELS, 1, 1, 1))?;
        z.broadcast_sub(&mean)?.broadcast_div(&std)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frames_follow_17k_plus_5() {
        assert_eq!(VideoVaeDecoder::frames_for(1), 1);
        assert_eq!(VideoVaeDecoder::frames_for(2), 5);
        assert_eq!(VideoVaeDecoder::frames_for(7), 22);
        assert_eq!(VideoVaeDecoder::frames_for(37), 124);
        assert_eq!(CLIP_LENGTH % RATIO_T, 1);
    }

    #[test]
    fn tiles_cover_the_frame_exactly() {
        for (length, tiles, overlaps) in [
            (256, vec![0], vec![]),
            (384, vec![0, 128], vec![128]),
            (512, vec![0, 128, 256], vec![128, 128]),
            (1024, vec![0, 192, 384, 576, 768], vec![64, 64, 64, 64]),
        ] {
            let (starts, lens, ovs) = split_tiles(length, TILE, TILE_OVERLAP);
            assert_eq!(starts, tiles);
            assert_eq!(ovs, overlaps);
            let end = starts.last().unwrap() + lens.last().unwrap();
            assert_eq!(end, length);
        }
    }
}
