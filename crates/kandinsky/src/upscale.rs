//! A picture in, the same picture several times as large out.

use std::path::PathBuf;
use std::time::Instant;

use candle_core::{DType, Device, Result, Tensor};
use krea2::flux2_vae::{Decoder, Encoder, FLUX1_SCALE, FLUX1_SHIFT};
use krea2::laps::note;
use krea2::pipeline::is_full;
use krea2::weights::Weights;
use krea2::{conv, gpu};

use crate::dit::{Config, Dit, TIMES};

/// Side of the squares it makes, in pixels. The network knows no other size.
pub const TILE: usize = 1024;
/// How many levels there are from true to the picture to inventive, and the usual one.
pub const LEVELS: usize = 9;
pub const USUAL: usize = 4;

/// How far the picture counts as noise at each level: the more, the more is new.
fn moment(times: usize, creativity: usize) -> Result<usize> {
    let levels: [f64; LEVELS] = match times {
        1 => [0.005, 0.015, 0.025, 0.035, 0.05, 0.07, 0.086, 0.1, 0.118],
        2 => [0.07, 0.086, 0.118, 0.134, 0.15, 0.18, 0.21, 0.27, 0.3],
        4 => [0.17, 0.1885, 0.207, 0.2255, 0.244, 0.278, 0.312, 0.346, 0.38],
        _ => candle_core::bail!("Kandinsky can make a picture 2 or 4 times as large, not {times}"),
    };
    let t = levels[creativity.min(LEVELS - 1)];
    Ok(TIMES.iter().position(|x| *x == t).expect("one of the moments in the file"))
}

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
    device: Device,
}

/// What the card should have free to keep the network there for all tiles.
const ROOMY: usize = 7_500_000_000;
/// How many values the autoencoder works on at a time.
const STRIPS: [usize; 2] = [1 << 25, 1 << 22];

impl Upscaler {
    /// Everything goes to main memory, so the GPU may be at work in the meantime.
    pub fn load(files: Files, device: &Device, tell: impl FnMut(f32)) -> Result<Self> {
        let dtype = if device.is_cpu() { DType::F32 } else { DType::BF16 };
        let dit = Dit::load(Config::kandinsky_4b(), &mut Weights::open(&[&files.model])?, dtype, device, tell)?;
        // Read once, so that Windows has it ready when a picture needs it.
        std::io::copy(&mut std::fs::File::open(&files.vae)?, &mut std::io::sink())?;
        Ok(Self { files, dit, device: device.clone() })
    }

    pub fn files(&self) -> &Files {
        &self.files
    }

    /// The same picture always gives the same result. `creativity` goes from 0 to 8.
    /// `tell` hears how much is done, from 0 to 1, and stops the work by returning
    /// false. Then the result is `None`.
    pub fn picture(&self, rgb: &[u8], width: usize, height: usize, times: usize, creativity: usize, mut tell: impl FnMut(f32) -> bool) -> Result<Option<Picture>> {
        let (device, moment, start) = (&self.device, moment(times, creativity)?, Instant::now());
        conv::quick(device);
        let roomy = gpu::memory(device).is_some_and(|(free, _)| free > ROOMY);
        let there = if roomy { Some(self.dit.on(device)?) } else { None };
        let dit = there.as_ref().unwrap_or(&self.dit);
        for strip in STRIPS {
            let mut w = Weights::open(&[&self.files.vae])?;
            let vae = (Encoder::load(&mut w, strip, device)?, Decoder::load(&mut w, strip, device)?);
            let layers = dit.layers() as f32;
            let made = in_tiles(rgb, (width, height), times, |tile, done, count| {
                let mut tell = |part: f32| tell((done as f32 + part) / count as f32);
                let latent = encode(&vae.0, &tile.to_device(device)?)?;
                let x = latent.squeeze(0)?.permute((1, 2, 0))?.contiguous()?;
                let Some(way) = dit.forward(&x, moment, |i| tell(0.2 + 0.5 * i as f32 / layers))? else { return Ok(None) };
                let sharp = (x - (way * TIMES[moment])?)?.permute((2, 0, 1))?.contiguous()?.unsqueeze(0)?;
                let made = decode(&vae.1, &sharp)?.to_device(&Device::Cpu)?;
                device.synchronize()?;
                Ok(tell(1.0).then_some(made))
            });
            match made {
                Err(e) if is_full(&e) && strip > STRIPS[STRIPS.len() - 1] => {
                    device.synchronize()?;
                    note("the GPU is too full, now in smaller strips".into());
                }
                Err(e) => return Err(e),
                Ok(made) => {
                    note(format!("upscaled in {:.1} s{}", start.elapsed().as_secs_f32(), if roomy { "" } else { ", with the network in main memory" }));
                    return made.map(|x| Ok(Picture { width: width * times, height: height * times, rgb: to_rgb(&x)? })).transpose();
                }
            }
        }
        unreachable!("the last strip size returns")
    }
}

/// The network was trained without the shift that FLUX.1 itself uses.
const NO_SHIFT: f64 = FLUX1_SHIFT * FLUX1_SCALE;

/// (1, 3, h, w) from 0 to 1.
pub fn encode(vae: &Encoder, picture: &Tensor) -> Result<Tensor> {
    vae.encode(&((picture * 2.0)? - 1.0)?)? + NO_SHIFT
}

pub fn decode(vae: &Decoder, latent: &Tensor) -> Result<Tensor> {
    (vae.decode(&(latent - NO_SHIFT)?)? + 1.0)? * 0.5
}

fn to_rgb(x: &Tensor) -> Result<Vec<u8>> {
    let numbers = x.permute((1, 2, 0))?.flatten_all()?.to_vec1::<f32>()?;
    Ok(numbers.into_iter().map(|v| (v * 255.0).round().clamp(0.0, 255.0) as u8).collect())
}

/// Cuts the picture, lets `work` make each tile (1, 3, side, side) large and sharp, and
/// melts them into each other. `work` also hears how many are done, and of how many.
/// All of it is on the CPU, from 0 to 1, and the result is (3, height, width).
pub fn in_tiles(rgb: &[u8], (width, height): (usize, usize), times: usize, mut work: impl FnMut(&Tensor, usize, usize) -> Result<Option<Tensor>>) -> Result<Option<Tensor>> {
    let side = TILE / times;
    // A small picture goes on in the colour of its edge.
    let (w, h) = (width.max(side), height.max(side));
    let (tops, lefts) = (places(h, side), places(w, side));
    let count = tops.len() * lefts.len();
    let (big_w, big_h) = (width * times, height * times);
    let (mut all, mut weight) = (vec![0f32; 3 * big_w * big_h], vec![0f32; big_w * big_h]);
    let bicubic = if times > 1 { Some(enlarging(side, times)?) } else { None };
    for (row, top) in tops.iter().enumerate() {
        for (col, left) in lefts.iter().enumerate() {
            let mut tile = Vec::with_capacity(3 * side * side);
            for c in 0..3 {
                for y in *top..top + side {
                    let line = y.min(height - 1) * width;
                    tile.extend((*left..left + side).map(|x| rgb[3 * (line + x.min(width - 1)) + c] as f32 / 255.0));
                }
            }
            let mut tile = Tensor::from_vec(tile, (3, side, side), &Device::Cpu)?;
            if let Some(m) = &bicubic {
                let wide = tile.reshape((3 * side, side))?.matmul(m)?.reshape((3, side, TILE))?;
                let tall = wide.transpose(1, 2)?.contiguous()?.reshape((3 * TILE, side))?.matmul(m)?;
                tile = tall.reshape((3, TILE, TILE))?.transpose(1, 2)?.contiguous()?.clamp(0f32, 1f32)?;
            }
            let Some(made) = work(&tile.unsqueeze(0)?, row * lefts.len() + col, count)? else { return Ok(None) };
            let made = made.flatten_all()?.to_vec1::<f32>()?;
            let (down, across) = (share(row, tops.len()), share(col, lefts.len()));
            let (top, left) = (top * times, left * times);
            let cols = TILE.min(big_w - left);
            for y in 0..TILE.min(big_h - top) {
                let at = (top + y) * big_w + left;
                for (o, s) in weight[at..at + cols].iter_mut().zip(&across) {
                    *o += s * down[y];
                }
                for c in 0..3 {
                    let line = &made[(c * TILE + y) * TILE..][..cols];
                    for ((o, v), s) in all[c * big_w * big_h + at..][..cols].iter_mut().zip(line).zip(&across) {
                        *o += v * s * down[y];
                    }
                }
            }
        }
    }
    for colour in all.chunks_exact_mut(big_w * big_h) {
        for (v, w) in colour.iter_mut().zip(&weight) {
            *v /= w.max(1e-6);
        }
    }
    if count > 1 {
        note(format!("{count} tiles"));
    }
    Ok(Some(Tensor::from_vec(all, (3, big_h, big_w), &Device::Cpu)?))
}

/// Where tiles start along one side. They share a quarter, the last two maybe more.
fn places(len: usize, side: usize) -> Vec<usize> {
    if len <= side {
        return Vec::from([0]);
    }
    let mut starts: Vec<usize> = (0..len - side).step_by(side * 3 / 4).collect();
    if starts[starts.len() - 1] + side < len {
        starts.push(len - side);
    }
    starts
}

/// How much each line of tile `i` of `count` counts: less to where another tile is.
fn share(i: usize, count: usize) -> Vec<f32> {
    let edge = |y: usize| if y < TILE / 2 { i == 0 } else { i + 1 == count };
    let wave = |y: usize| 0.5 - 0.5 * (2.0 * std::f64::consts::PI * y as f64 / TILE as f64).cos();
    (0..TILE).map(|y| if edge(y) { 1.0 } else { wave(y) as f32 }).collect()
}

/// How much of each old pixel is in each new one, (old, new): bicubic as in PyTorch.
fn enlarging(old: usize, times: usize) -> Result<Tensor> {
    const A: f64 = -0.75;
    let new = old * times;
    let mut all = vec![0f32; old * new];
    for n in 0..new {
        let at = (n as f64 + 0.5) / times as f64 - 0.5;
        for i in at.floor() as isize - 1..=at.floor() as isize + 2 {
            let d = (at - i as f64).abs();
            let share = if d < 1.0 { ((A + 2.0) * d - (A + 3.0)) * d * d + 1.0 } else if d < 2.0 { ((A * d - 5.0 * A) * d + 8.0 * A) * d - 4.0 * A } else { 0.0 };
            all[i.clamp(0, old as isize - 1) as usize * new + n] += share as f32;
        }
    }
    Tensor::from_vec(all, (old, new), &Device::Cpu)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_level_is_in_the_file() {
        for times in [1, 2, 4] {
            let all: Vec<usize> = (0..LEVELS).map(|c| moment(times, c).expect("known")).collect();
            assert!(all.windows(2).all(|w| w[0] < w[1]), "{all:?}");
        }
        assert!(moment(3, USUAL).is_err());
    }
}
