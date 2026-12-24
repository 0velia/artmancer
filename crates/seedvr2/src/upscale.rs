//! A picture in, the same picture several times as large out.

use std::ops::Range;
use std::path::PathBuf;
use std::time::Instant;

use candle_core::{DType, Device, Result, Tensor};
use krea2::laps::{self, note};
use krea2::pipeline::is_full;
use krea2::weights::Weights;
use krea2::{conv, gpu, noise, vae::to_rgb};

use crate::dit::{Config, Dit};
use crate::vae::{Vae, SCALE};

/// The network reads a text too, always the same one. These are the numbers of the
/// official `pos_emb.pt`, half precision.
const TEXT: &[u8] = include_bytes!("../assets/pos_emb.bin");
const TEXT_WIDTH: usize = 5120;

/// The only step it takes starts from pure noise.
const START: f64 = 1000.0;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Files {
    pub model: PathBuf,
    pub vae: PathBuf,
}

pub struct Picture {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
}

/// The network waits in main memory between pictures. The autoencoder is small, and
/// is read for each one.
pub struct Upscaler {
    files: Files,
    dit: Dit,
    text: Tensor,
    device: Device,
}

fn official_text(device: &Device) -> Result<Tensor> {
    let numbers: Vec<f32> = TEXT.chunks_exact(2).map(|b| half::bf16::from_le_bytes([b[0], b[1]]).to_f32()).collect();
    let tokens = numbers.len() / TEXT_WIDTH;
    Tensor::from_vec(numbers, (tokens, TEXT_WIDTH), device)
}

impl Upscaler {
    /// Everything goes to main memory, so the GPU may be at work in the meantime.
    pub fn load(files: Files, device: &Device, tell: impl FnMut(f32)) -> Result<Self> {
        let dtype = if device.is_cpu() { DType::F32 } else { DType::BF16 };
        let dit = Dit::load(Config::seedvr2_7b(), &mut Weights::open(&[&files.model])?, dtype, device, tell)?;
        // Read once, so that Windows has it ready when a picture needs it.
        std::io::copy(&mut std::fs::File::open(&files.vae)?, &mut std::io::sink())?;
        Ok(Self { files, dit, text: official_text(&Device::Cpu)?, device: device.clone() })
    }

    pub fn files(&self) -> &Files {
        &self.files
    }

    /// `tell` hears how much is done, from 0 to 1, and stops the work by returning
    /// false. Then the result is `None`.
    pub fn picture(&self, rgb: &[u8], width: usize, height: usize, times: usize, seed: u64, tell: impl FnMut(f32) -> bool) -> Result<Option<Picture>> {
        // About 1.2 GB for a convolution at most.
        let start = Instant::now();
        let vae = Vae::load(&mut Weights::open(&[&self.files.vae])?, 32, 1 << 25, &self.device)?;
        note(format!("loading the upscaler's VAE {:.1} s", start.elapsed().as_secs_f32()));
        conv::quick(&self.device);
        upscale(&self.dit, vae, &self.text.to_device(&self.device)?, (rgb, width, height), times, seed, tell)
    }
}

/// How the time is shared, more or less: the way in, the network, the way out.
const SHARES: [f32; 3] = [0.25, 0.4, 0.35];

pub fn upscale(dit: &Dit, vae: Vae, text: &Tensor, (rgb, width, height): (&[u8], usize, usize), times: usize, seed: u64, mut tell: impl FnMut(f32) -> bool) -> Result<Option<Picture>> {
    let (device, start) = (text.device().clone(), Instant::now());
    let time = |what: &str| note(format!("{:.1} s after the VAE: {what}{}", start.elapsed().as_secs_f32(), gpu::memory(&device).map_or(String::new(), |m| format!(", {:.1} GB free", m.0 as f64 / 1e9))));
    let (new_w, new_h) = (width * times, height * times);
    // The network wants sides that 16 divides, and is a little wrong at the very
    // edge. So the edge is repeated all around, and cut off in the end.
    let (pad_w, pad_h) = ((new_w + 2 * AROUND).next_multiple_of(16), (new_h + 2 * AROUND).next_multiple_of(16));
    let x = Tensor::from_slice(rgb, (height, width, 3), &device)?.permute((2, 0, 1))?.contiguous()?;
    let x = ((x.to_dtype(DType::F32)? / 127.5)? - 1.0)?;
    let blurry = enlarge(&x, times, pad_h, pad_w)?.clamp(-1f32, 1f32)?.to_device(&Device::Cpu)?;
    device.synchronize()?;

    time("enlarged without details");

    let (h, w) = (pad_h / 8, pad_w / 8);
    let encoded = tiled(&device, (h, w), 1, |rows, cols| {
        let tile = blurry.narrow(1, 8 * rows.start, 8 * rows.len())?.narrow(2, 8 * cols.start, 8 * cols.len())?;
        vae.encode(&tile.contiguous()?.unsqueeze(0)?.to_device(&device)?)?.squeeze(0).map(Some)
    }, |done| tell(SHARES[0] * done))?;
    let Some(encoded) = encoded else { return Ok(None) };

    time("encoded");
    let encoded = (encoded.to_device(&device)?.permute((1, 2, 0))? * SCALE)?;
    let channels = encoded.dim(2)?;
    let noise = Tensor::from_vec(noise::torch_randn(seed, h * w * channels), (h, w, channels), &device)?;
    let known = Tensor::ones((h, w, 1), DType::F32, &device)?;
    let x = Tensor::cat(&[&noise, &encoded, &known], 2)?;
    // Without this, the memory of the last tile still counts as taken.
    device.synchronize()?;
    let mut side = dit_side(gpu::memory(&device).map(|m| m.0), dit.dim(), h, w);
    let way = loop {
        let mut before = SHARES[0];
        let count = (cut(h, side).len() * cut(w, side).len()) as f32;
        let made = in_tiles(side, (h, w), 1, &mut |rows, cols| {
            let tile = x.narrow(0, rows.start, rows.len())?.narrow(1, cols.start, cols.len())?.contiguous()?;
            let share = SHARES[1] / count;
            let way = dit.forward(&tile, text, START, |n| tell(before + share * n as f32 / dit.layers() as f32))?;
            before += share;
            way.map(|w| w.permute((2, 0, 1))?.contiguous()).transpose()
        }, &mut |_| true);
        match made {
            Err(e) if is_full(&e) && side > SMALLEST => {
                device.synchronize()?;
                side = (side.min(h.max(w)) / 2).next_multiple_of(8).max(SMALLEST);
                note(format!("the GPU is too full, now in parts of {}", 8 * side));
            }
            done => break done?,
        }
    };
    let Some(way) = way else { return Ok(None) };
    time("the network is done");
    let sharp = ((noise.permute((2, 0, 1))? - way.to_device(&device)?)? / SCALE)?;
    device.synchronize()?;

    let mut first = true;
    let made = tiled(&device, (h, w), 8, |rows, cols| {
        let tile = sharp.narrow(1, rows.start, rows.len())?.narrow(2, cols.start, cols.len())?;
        if std::mem::take(&mut first) {
            laps::start(&device)?;
        }
        let made = vae.decode(&tile.contiguous()?.unsqueeze(0)?)?.squeeze(0).map(Some);
        laps::stop();
        made
    }, |done| tell(SHARES[0] + SHARES[1] + SHARES[2] * done))?;
    let Some(made) = made else { return Ok(None) };
    time("decoded");
    drop(vae);
    device.synchronize()?;

    let cut = |t: &Tensor| t.narrow(1, AROUND, new_h)?.narrow(2, AROUND, new_w);
    Ok(Some(Picture { width: new_w, height: new_h, rgb: with_colours_of(&cut(&made)?, &cut(&blurry)?, &device)? }))
}

/// Pixels of the large picture that are added on each side.
const AROUND: usize = 32;

/// Bicubic, as Pillow does it, with `AROUND` on the left and on top. Beyond the edge,
/// the picture goes on in its colour.
fn enlarge(x: &Tensor, times: usize, new_h: usize, new_w: usize) -> Result<Tensor> {
    // How much of each old pixel is in each new one, (old, new).
    let weights = |old: usize, new: usize| -> Result<Tensor> {
        let mut all = vec![0f32; old * new];
        for n in 0..new {
            let at = (n as f64 - AROUND as f64 + 0.5) / times as f64 - 0.5;
            for i in at.floor() as isize - 1..=at.floor() as isize + 2 {
                let d = (at - i as f64).abs();
                let share = if d < 1.0 { (1.5 * d - 2.5) * d * d + 1.0 } else if d < 2.0 { ((-0.5 * d + 2.5) * d - 4.0) * d + 2.0 } else { 0.0 };
                all[i.clamp(0, old as isize - 1) as usize * new + n] += share as f32;
            }
        }
        Tensor::from_vec(all, (old, new), x.device())
    };
    let (c, h, w) = x.dims3()?;
    let wide = x.reshape((c * h, w))?.matmul(&weights(w, new_w)?)?.reshape((c, h, new_w))?;
    let down = weights(h, new_h)?.t()?.contiguous()?;
    let parts = (0..c).map(|i| down.matmul(&wide.get(i)?)).collect::<Result<Vec<_>>>()?;
    Tensor::stack(&parts, 0)
}

/// The smallest part of a latent that the network gets, about 1000 pixels wide.
const SMALLEST: usize = 128;

/// Side of the parts of the latent that the network works on. Its windows are small,
/// so it can take a very large picture whole, as long as the memory is there.
fn dit_side(free: Option<usize>, dim: usize, h: usize, w: usize) -> usize {
    let Some(free) = free else { return h.max(w) };
    // Five copies of all tokens in half precision, and the work on a piece of them.
    let tokens = free.saturating_sub(2_500_000_000) / (5 * 2 * dim);
    if h * w / 4 <= tokens {
        return h.max(w);
    }
    (2 * (tokens as f64).sqrt() as usize / 8 * 8).max(SMALLEST)
}

/// Sides of a tile in latent pixels, with the memory a GPU should have free for it.
const TILES: [(usize, usize); 3] = [(128, 8_500_000_000), (64, 3_000_000_000), (32, 0)];

/// Runs the autoencoder over a latent of (h, w) in tiles that melt into each
/// other. The result, (channels, h, w) times `scale`, is in main memory.
fn tiled(device: &Device, (h, w): (usize, usize), scale: usize, mut work: impl FnMut(&Range<usize>, &Range<usize>) -> Result<Option<Tensor>>, mut tell: impl FnMut(f32) -> bool) -> Result<Option<Tensor>> {
    device.synchronize()?;
    let free = gpu::memory(device).map_or(usize::MAX, |(free, _)| free);
    for (side, needs) in TILES {
        if free < needs {
            continue;
        }
        match in_tiles(side, (h, w), scale, &mut work, &mut tell) {
            Err(e) if is_full(&e) && side > TILES[2].0 => {
                device.synchronize()?;
                note(format!("the GPU is too full for tiles of {}", 8 * side));
            }
            done => return done,
        }
    }
    unreachable!("the last tile size returns")
}

fn in_tiles(side: usize, (h, w): (usize, usize), scale: usize, work: &mut impl FnMut(&Range<usize>, &Range<usize>) -> Result<Option<Tensor>>, tell: &mut impl FnMut(f32) -> bool) -> Result<Option<Tensor>> {
    let (rows, cols) = (cut(h, enough(h, side)), cut(w, enough(w, side)));
    let (count, mut done, mut all, mut channels) = (rows.len() * cols.len(), 0, Vec::new(), 0);
    let wide = w * scale;
    for (row, row_shares) in rows.iter().zip(shares(&rows, scale)) {
        for (col, col_shares) in cols.iter().zip(shares(&cols, scale)) {
            if !tell(done as f32 / count as f32) {
                return Ok(None);
            }
            let Some(tile) = work(row, col)? else { return Ok(None) };
            let (c, th, tw) = tile.dims3()?;
            let tile = tile.flatten_all()?.to_vec1::<f32>()?;
            if all.is_empty() {
                (all, channels) = (vec![0f32; c * h * scale * wide], c);
            }
            for (i, line) in tile.chunks_exact(tw).enumerate() {
                let (channel, y) = (i / th, i % th);
                let start = (channel * h * scale + row.start * scale + y) * wide + col.start * scale;
                for ((o, x), share) in all[start..start + tw].iter_mut().zip(line).zip(&col_shares) {
                    *o += x * share * row_shares[y];
                }
            }
            done += 1;
        }
    }
    if count > 1 {
        note(format!("{} tiles of up to {} x {}", count, 8 * cols[0].len(), 8 * rows[0].len()));
    }
    Ok(Some(Tensor::from_vec(all, (channels, h * scale, wide), &Device::Cpu)?))
}

/// The shortest side that needs no more tiles than `side` does, so that they share
/// no more than they have to.
fn enough(len: usize, side: usize) -> usize {
    let count = cut(len, side).len();
    (16..side).step_by(8).find(|s| cut(len, *s).len() == count).unwrap_or(side)
}

/// An eighth of a tile is shared with the next one at least.
fn cut(len: usize, side: usize) -> Vec<Range<usize>> {
    if len <= side {
        return Vec::from([Range { start: 0, end: len }]);
    }
    let shared = side / 8;
    let count = (len - shared).div_ceil(side - shared);
    (0..count).map(|i| i * (len - side) / (count - 1)).map(|start| start..start + side).collect()
}

/// How much of the result comes from each tile, along one side. One tile fades
/// into the next in the middle of what they share, away from their edges.
fn shares(tiles: &[Range<usize>], scale: usize) -> Vec<Vec<f32>> {
    let fade = tiles[0].len() * scale / 8;
    // How far the change from tile `i` to the next has come at `at`.
    let next = |i: usize, at: usize| {
        let middle = (tiles[i].end + tiles[i + 1].start) as f32 * scale as f32 / 2.0;
        ((at as f32 + 0.5 - middle) / fade as f32 + 0.5).clamp(0.0, 1.0)
    };
    let share = |i: usize, at: usize| {
        let before = if i > 0 { next(i - 1, at) } else { 1.0 };
        let after = if i + 1 < tiles.len() { next(i, at) } else { 0.0 };
        before - after
    };
    tiles.iter().enumerate().map(|(i, t)| (t.start * scale..t.end * scale).map(|at| share(i, at)).collect()).collect()
}

/// Rows of the picture that get their colours at once.
const ROWS: usize = 1024;

/// The network may change colours a little, and each tile in its own way. So the
/// details come from `made`, and what is left after much blurring from `colours`.
/// This is the official wavelet fix, written as one sum.
fn with_colours_of(made: &Tensor, colours: &Tensor, device: &Device) -> Result<Vec<u8>> {
    const REACH: usize = 1 + 2 + 4 + 8 + 16;
    let h = made.dim(1)?;
    let mut rgb = Vec::with_capacity(made.elem_count());
    for top in (0..h).step_by(ROWS) {
        let bottom = (top + ROWS).min(h);
        let (from, to) = (top.saturating_sub(REACH), (bottom + REACH).min(h));
        let part = |t: &Tensor| t.narrow(1, from, to - from)?.contiguous()?.to_device(device);
        let made = part(made)?;
        let mut off = (part(colours)? - &made)?;
        for step in [1, 2, 4, 8, 16] {
            off = blur(&blur(&off, 1, step)?, 2, step)?;
        }
        let fixed = (made + off)?.narrow(1, top - from, bottom - top)?.clamp(-1f32, 1f32)?;
        rgb.extend(to_rgb(&fixed.unsqueeze(0)?)?);
    }
    Ok(rgb)
}

/// A quarter of the pixels `step` away on both sides, and half of the one itself.
fn blur(x: &Tensor, dim: usize, step: usize) -> Result<Tensor> {
    let len = x.dim(dim)?;
    let wide = x.pad_with_same(dim, step, step)?;
    let sides = (wide.narrow(dim, 0, len)? + wide.narrow(dim, 2 * step, len)?)?;
    (sides * 0.25)? + (x * 0.5)?
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiles_cover_everything_evenly() {
        for len in [1, 60, 128, 129, 200, 241, 432, 1000] {
            let tiles = cut(len, 128);
            assert_eq!((tiles[0].start, tiles.last().unwrap().end), (0, len));
            for scale in [1, 8] {
                let mut sum = vec![0f32; len * scale];
                for (t, s) in tiles.iter().zip(shares(&tiles, scale)) {
                    assert!(s.iter().all(|s| (0.0..=1.0).contains(s)));
                    sum[t.start * scale..].iter_mut().zip(s).for_each(|(a, s)| *a += s);
                }
                assert!(sum.iter().all(|s| (s - 1.0).abs() < 1e-4), "{len}");
            }
        }
    }

    #[test]
    fn enlarges_as_pillow_does() -> Result<()> {
        // Image.fromarray(..., "F").resize((8, 4), BICUBIC), away from the edges.
        let x = Tensor::from_vec((0..32).map(|i| (i % 8 * (i / 8)) as f32).collect::<Vec<_>>(), (1, 4, 8), &Device::Cpu)?;
        let y = enlarge(&x, 2, 8 + 2 * AROUND, 16 + 2 * AROUND)?.squeeze(0)?.to_vec2::<f32>()?;
        // The product of two straight lines stays one.
        for (r, c) in [(3, 5), (4, 8), (3, 11)] {
            let at = |i: usize| (i as f32 + 0.5) / 2.0 - 0.5;
            assert!((y[AROUND + r][AROUND + c] - at(r) * at(c)).abs() < 1e-5);
        }
        assert!((y[AROUND + 7][0] - y[AROUND + 7][20]).abs() < 1e-5, "the edge goes on");
        Ok(())
    }

    #[test]
    fn colours_come_back() -> Result<()> {
        let colours = Tensor::rand(-0.5f32, 0.5f32, (3, 1100, 40), &Device::Cpu)?;
        // The same picture, but too bright: only that is put right, across strips.
        let rgb = with_colours_of(&(&colours + 0.3)?, &colours, &Device::Cpu)?;
        for (a, b) in rgb.iter().zip(to_rgb(&colours.unsqueeze(0)?)?) {
            assert!(a.abs_diff(b) <= 1);
        }
        Ok(())
    }

    #[test]
    fn tiles_are_no_larger_than_they_have_to_be() {
        assert_eq!((enough(520, 128), enough(520, 400), enough(100, 128)), (120, 280, 104));
        for len in 1..700 {
            for side in [32, 64, 128, 400] {
                let s = enough(len, side);
                assert!(s <= side && cut(len, s).len() == cut(len, side).len());
            }
        }
    }

    #[test]
    fn large_pictures_in_parts() {
        let free = Some(11_000_000_000);
        // Four times a usual picture goes in whole, eight times a large one does not.
        assert_eq!(dit_side(free, 3072, 576, 432), 576);
        let side = dit_side(free, 3072, 2368, 1776);
        assert!(side.is_multiple_of(8) && (700..1200).contains(&side), "{side}");
        assert_eq!(dit_side(Some(0), 3072, 576, 432), SMALLEST);
        assert_eq!(dit_side(None, 3072, 2368, 1776), 2368);
    }

    #[test]
    fn the_official_text() -> Result<()> {
        assert_eq!(official_text(&Device::Cpu)?.dims(), [58, 5120]);
        Ok(())
    }
}
