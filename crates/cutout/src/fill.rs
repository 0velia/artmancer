//! Paints the background where something was taken out of a picture. The model is LaMa by Roman
//! Suvorov and others (Apache 2.0, 206 MB). It knows no words and invents no things: it carries on
//! what is around the hole, on the processor.
//!
//! Its layers have a local part, which are usual convolutions, and a global part, which works on
//! the frequencies of the whole picture. That is how it carries on a pattern over a large hole.

use std::io::Read;
use std::path::Path;

use candle_core::{bail, DType, Device, Result, Tensor, D};
use image::imageops::FilterType;
use image::{GrayImage, Rgb, RgbImage};

/// The model learned with pictures of 256 and is good up to about this on the longer side.
const SIDE: u32 = 768;
/// The sides have to be divisible by this.
const STEP: u32 = 8;
const LOCAL: usize = 128;
const GLOBAL: usize = 384;
const HALF: usize = GLOBAL / 2;
const BLOCKS: usize = 18;

pub struct Fill {
    first: Conv,
    down: [Conv; 2],
    split: [Conv; 2],
    blocks: Vec<[Both; 2]>,
    up: Vec<(Tensor, Tensor, Norm)>,
    last: (Tensor, Tensor),
}

/// The numbers in the file, one array after the other. It is a PyTorch program, of which only the
/// weights are read.
struct File {
    zip: zip::ZipArchive<std::fs::File>,
    next: usize,
}

impl File {
    fn tensor(&mut self, shape: &[usize]) -> Result<Tensor> {
        let name = format!("big-lama/data/{}", self.next);
        self.next += 1;
        let wrong = |e: String| candle_core::Error::Msg(format!("{name}: {e}"));
        let mut entry = self.zip.by_name(&name).map_err(|e| wrong(e.to_string()))?;
        let size = 4 * shape.iter().product::<usize>();
        if entry.size() != size as u64 {
            bail!("{name} has {} bytes and not {size}", entry.size())
        }
        let mut bytes = Vec::with_capacity(size);
        entry.read_to_end(&mut bytes).map_err(|e| wrong(e.to_string()))?;
        Tensor::from_raw_buffer(&bytes, DType::F32, shape, &Device::Cpu)
    }

    fn norm(&mut self, n: usize) -> Result<Norm> {
        let [weight, bias, mean, var] = [self.tensor(&[n])?, self.tensor(&[n])?, self.tensor(&[n])?, self.tensor(&[n])?];
        // How many pictures it has learned from.
        self.next += 1;
        let times = (weight / (var + 1e-5)?.sqrt()?)?;
        let plus = (bias - (mean * &times)?)?;
        Ok(Norm(times.reshape((1, n, 1, 1))?, plus.reshape((1, n, 1, 1))?))
    }

    fn conv(&mut self, from: usize, to: usize, kernel: usize) -> Result<Conv> {
        Ok(Conv(self.tensor(&[to, from, kernel, kernel])?, self.norm(to)?))
    }

    fn both(&mut self) -> Result<Both> {
        Ok(Both {
            near: self.tensor(&[LOCAL, LOCAL, 3, 3])?,
            near_to_far: self.tensor(&[GLOBAL, LOCAL, 3, 3])?,
            far_to_near: self.tensor(&[LOCAL, GLOBAL, 3, 3])?,
            into: Conv(self.tensor(&[HALF, GLOBAL, 1, 1])?, self.norm(HALF)?),
            waves: Conv(self.tensor(&[GLOBAL, GLOBAL, 1, 1])?, self.norm(GLOBAL)?),
            out: self.tensor(&[GLOBAL, HALF, 1, 1])?,
            norms: [self.norm(LOCAL)?, self.norm(GLOBAL)?],
        })
    }
}

/// What the original calls BatchNorm, as a factor and a sum.
struct Norm(Tensor, Tensor);

impl Norm {
    fn run(&self, x: &Tensor) -> Result<Tensor> {
        x.broadcast_mul(&self.0)?.broadcast_add(&self.1)?.relu()
    }
}

struct Conv(Tensor, Norm);

impl Conv {
    fn run(&self, x: &Tensor, stride: usize) -> Result<Tensor> {
        self.1.run(&conv(x, &self.0, stride)?)
    }
}

/// The picture goes on as in a mirror at its edges.
fn mirrored(x: &Tensor, by: usize) -> Result<Tensor> {
    let mut x = x.clone();
    for side in [2, 3] {
        let n = x.dim(side)?;
        let places: Vec<u32> = (0..n + 2 * by).map(|i| {
            let i = i as i64 - by as i64;
            let i = i.abs();
            (if i >= n as i64 { 2 * (n as i64 - 1) - i } else { i }) as u32
        }).collect();
        x = x.index_select(&Tensor::new(places, x.device())?, side)?;
    }
    x.contiguous()
}

fn conv(x: &Tensor, weight: &Tensor, stride: usize) -> Result<Tensor> {
    let kernel = weight.dim(2)?;
    if kernel == 1 {
        // The same as a product, which is faster.
        let (n, c, h, w) = x.dims4()?;
        let to = weight.dim(0)?;
        return weight.reshape((to, c))?.matmul(&x.reshape((c, n * h * w))?)?.reshape((n, to, h, w));
    }
    mirrored(x, kernel / 2)?.conv2d(weight, 0, stride, 1, 1)
}

/// The local and the global part, which tell each other what they see.
struct Both {
    near: Tensor,
    near_to_far: Tensor,
    far_to_near: Tensor,
    into: Conv,
    waves: Conv,
    out: Tensor,
    norms: [Norm; 2],
}

impl Both {
    fn run(&self, near: &Tensor, far: &Tensor, waves: &Waves) -> Result<[Tensor; 2]> {
        let to_near = (conv(near, &self.near, 1)? + conv(far, &self.far_to_near, 1)?)?;
        let x = self.into.run(far, 1)?;
        let there = self.waves.run(&waves.there(&x)?, 1)?;
        let whole = conv(&(&x + waves.back(&there)?)?, &self.out, 1)?;
        let to_far = (conv(near, &self.near_to_far, 1)? + whole)?;
        Ok([self.norms[0].run(&to_near)?, self.norms[1].run(&to_far)?])
    }
}

/// A Fourier transform and its way back. For sides of about a hundred, products of matrices are as
/// fast as anything.
struct Waves {
    /// Cosine and sine, for the width with only half of the frequencies.
    wide: [Tensor; 2],
    high: [Tensor; 2],
    /// The way back over the width, where all but the first and the last frequency count twice.
    narrow: [Tensor; 2],
}

impl Waves {
    fn new(h: usize, w: usize) -> Result<Self> {
        let table = |rows: usize, columns: usize, n: usize, f: &dyn Fn(f64, usize) -> f64| {
            let all: Vec<f32> = (0..rows * columns).map(|i| {
                let (row, column) = (i / columns, i % columns);
                // The remainder first, or the angle gets inexact.
                (f(std::f64::consts::TAU * ((row * column) % n) as f64 / n as f64, column) / (n as f64).sqrt()) as f32
            }).collect();
            Tensor::from_vec(all, (rows, columns), &Device::Cpu)
        };
        let half = w / 2 + 1;
        let twice = |k: usize| if k == 0 || 2 * k == w { 1.0 } else { 2.0 };
        Ok(Self {
            wide: [table(w, half, w, &|a, _| a.cos())?, table(w, half, w, &|a, _| a.sin())?],
            high: [table(h, h, h, &|a, _| a.cos())?, table(h, h, h, &|a, _| a.sin())?],
            narrow: [table(w, half, w, &|a, k| a.cos() * twice(k))?.t()?.contiguous()?, table(w, half, w, &|a, k| a.sin() * twice(k))?.t()?.contiguous()?],
        })
    }

    /// The real and the imaginary part of each channel, one after the other.
    fn there(&self, x: &Tensor) -> Result<Tensor> {
        let (_, c, h, w) = x.dims4()?;
        let x = x.reshape((c * h, w))?;
        let rows = |t: &Tensor| -> Result<Tensor> { x.matmul(t)?.reshape((c, h, ()))?.transpose(1, 2)?.contiguous() };
        // e^-ia is cos a - i sin a.
        let (re, im) = (rows(&self.wide[0])?, rows(&self.wide[1])?.neg()?);
        let half = re.dim(1)?;
        let flat = |t: &Tensor| t.reshape((c * half, h));
        let (re, im) = (flat(&re)?, flat(&im)?);
        let [cos, sin] = &self.high;
        let real = (re.matmul(cos)? + im.matmul(sin)?)?;
        let imaginary = (im.matmul(cos)? - re.matmul(sin)?)?;
        let back = |t: Tensor| t.reshape((c, half, h))?.transpose(1, 2);
        Tensor::stack(&[back(real)?, back(imaginary)?], 1)?.reshape((1, 2 * c, h, half))
    }

    fn back(&self, x: &Tensor) -> Result<Tensor> {
        let (_, c, h, half) = x.dims4()?;
        let x = x.reshape((c / 2, 2, h, half))?.transpose(2, 3)?.contiguous()?;
        let part = |i: usize| x.narrow(1, i, 1)?.reshape((c / 2 * half, h));
        let (re, im) = (part(0)?, part(1)?);
        let [cos, sin] = &self.high;
        let rows = |t: Tensor| t.reshape((c / 2, half, h))?.transpose(1, 2)?.contiguous()?.reshape((c / 2 * h, half));
        let real = rows((re.matmul(cos)? - im.matmul(sin)?)?)?;
        let imaginary = rows((im.matmul(cos)? + re.matmul(sin)?)?)?;
        (real.matmul(&self.narrow[0])? - imaginary.matmul(&self.narrow[1])?)?.reshape((1, c / 2, h, ()))
    }
}

/// Twice as large, as a transposed convolution with 3 x 3 places does it.
fn larger(x: &Tensor, weight: &Tensor, bias: &Tensor) -> Result<Tensor> {
    x.conv_transpose2d(weight, 1, 1, 2, 1)?.broadcast_add(bias)
}

impl Fill {
    pub fn open(path: &Path) -> Result<Self> {
        let zip = zip::ZipArchive::new(std::fs::File::open(path)?).map_err(|e| candle_core::Error::Msg(e.to_string()))?;
        let mut f = File { zip, next: 0 };
        let first = f.conv(4, 64, 7)?;
        let down = [f.conv(64, 128, 3)?, f.conv(128, 256, 3)?];
        let split = [f.tensor(&[LOCAL, 256, 3, 3])?, f.tensor(&[GLOBAL, 256, 3, 3])?];
        let [near, far] = split;
        let split = [Conv(near, f.norm(LOCAL)?), Conv(far, f.norm(GLOBAL)?)];
        let blocks = (0..BLOCKS).map(|_| Ok([f.both()?, f.both()?])).collect::<Result<_>>()?;
        let mut up = Vec::new();
        for n in [256, 128, 64] {
            up.push((f.tensor(&[2 * n, n, 3, 3])?, f.tensor(&[n])?.reshape((1, n, 1, 1))?, f.norm(n)?));
        }
        let last = (f.tensor(&[3, 64, 7, 7])?, f.tensor(&[3])?.reshape((1, 3, 1, 1))?);
        Ok(Self { first, down, split, blocks, up, last })
    }

    /// `picture` from 0 to 1, and `hole` 1 where it is to be painted. Gives all of it anew.
    fn run(&self, picture: &Tensor, hole: &Tensor) -> Result<Tensor> {
        let rest = picture.broadcast_mul(&(1.0 - hole)?)?;
        let mut x = self.first.run(&Tensor::cat(&[&rest, hole], 1)?, 1)?;
        for d in &self.down {
            x = d.run(&x, 2)?;
        }
        let (mut near, mut far) = (self.split[0].run(&x, 2)?, self.split[1].run(&x, 2)?);
        let waves = Waves::new(near.dim(2)?, near.dim(D::Minus1)?)?;
        for [one, two] in &self.blocks {
            let [n, f] = one.run(&near, &far, &waves)?;
            let [n, f] = two.run(&n, &f, &waves)?;
            (near, far) = ((near + n)?, (far + f)?);
        }
        let mut x = Tensor::cat(&[near, far], 1)?;
        for (weight, bias, norm) in &self.up {
            x = norm.run(&larger(&x, weight, bias)?)?;
        }
        candle_nn::ops::sigmoid(&conv(&x, &self.last.0, 1)?.broadcast_add(&self.last.1)?)
    }

    /// The picture without what is white in `hole`, which is as large. The rest stays the same to
    /// the pixel.
    pub fn paint(&self, picture: &RgbImage, hole: &GrayImage) -> Result<RgbImage> {
        if picture.dimensions() != hole.dimensions() {
            bail!("the hole is not as large as the picture")
        }
        let Some([left, top, w, h]) = around(hole) else { return Ok(picture.clone()) };
        let part = image::imageops::crop_imm(picture, left, top, w, h).to_image();
        let holes = image::imageops::crop_imm(hole, left, top, w, h).to_image();
        let scale = (SIDE as f32 / w.max(h) as f32).min(1.0);
        let side = |v: u32| ((v as f32 * scale / STEP as f32).round() as u32).max(4) * STEP;
        let (sw, sh) = (side(w), side(h));
        let small = image::imageops::resize(&part, sw, sh, FilterType::Triangle);
        // Whatever touches the hole belongs to it, or the edge of the thing shines through.
        let small_hole = image::imageops::resize(&holes, sw, sh, FilterType::Triangle);
        let x = small.pixels().flat_map(|p| p.0).map(|v| v as f32 / 255.0).collect::<Vec<_>>();
        let x = Tensor::from_vec(x, (1, sh as usize, sw as usize, 3), &Device::Cpu)?.permute((0, 3, 1, 2))?.contiguous()?;
        let m = small_hole.pixels().map(|p| if p.0[0] > 0 { 1f32 } else { 0.0 }).collect::<Vec<_>>();
        let m = Tensor::from_vec(m, (1, 1, sh as usize, sw as usize), &Device::Cpu)?;
        let new = (self.run(&x, &m)? * 255.0)?.permute((0, 2, 3, 1))?.flatten_all()?.to_vec1::<f32>()?;
        let new = RgbImage::from_raw(sw, sh, new.into_iter().map(|v| v.round().clamp(0.0, 255.0) as u8).collect()).expect("as many as asked for");
        let new = image::imageops::resize(&new, w, h, FilterType::CatmullRom);
        let mut all = picture.clone();
        for (x, y, Rgb(p)) in new.enumerate_pixels() {
            if holes.get_pixel(x, y).0[0] > 0 {
                all.put_pixel(left + x, top + y, Rgb(*p));
            }
        }
        Ok(all)
    }
}

/// The hole with enough around it to know what goes on there: left, top, width, height.
fn around(hole: &GrayImage) -> Option<[u32; 4]> {
    let (w, h) = hole.dimensions();
    let mut found: Option<[u32; 4]> = None;
    for (x, y, p) in hole.enumerate_pixels() {
        if p.0[0] > 0 {
            let [l, t, r, b] = found.unwrap_or([x, y, x, y]);
            found = Some([l.min(x), t.min(y), r.max(x), b.max(y)]);
        }
    }
    let [l, t, r, b] = found?;
    let more = ((r - l).max(b - t) / 2).max(64);
    let (l, t) = (l.saturating_sub(more), t.saturating_sub(more));
    Some([l, t, (r + more + 1).min(w) - l, (b + more + 1).min(h) - t])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn waves_come_back() -> Result<()> {
        for (h, w) in [(6, 8), (5, 7), (12, 10)] {
            let x = Tensor::randn(0f32, 1.0, (1, 3, h, w), &Device::Cpu)?;
            let waves = Waves::new(h, w)?;
            let there = waves.there(&x)?;
            assert_eq!(there.dims(), [1, 6, h, w / 2 + 1]);
            // The first is the sum of all, by the root of how many there are.
            let sum = x.narrow(1, 0, 1)?.sum_all()?.to_scalar::<f32>()? / ((h * w) as f32).sqrt();
            assert!((there.flatten_all()?.get(0)?.to_scalar::<f32>()? - sum).abs() < 1e-4);
            let far = (waves.back(&there)? - &x)?.abs()?.max_all()?.to_scalar::<f32>()?;
            assert!(far < 1e-4, "{far}");
        }
        Ok(())
    }

    #[test]
    fn looks_around_the_hole() {
        let hole = GrayImage::from_fn(1000, 800, |x, y| image::Luma([if (400..500).contains(&x) && (700..800).contains(&y) { 255 } else { 0 }]));
        assert_eq!(around(&hole), Some([336, 636, 228, 164]));
        assert_eq!(around(&GrayImage::new(10, 10)), None);
    }

    /// LAMA is the model. LAMA_SAME is a folder with i.f32, m.f32 and r.f32, 512 x 512, from the
    /// original.
    #[test]
    #[ignore]
    fn same_as_the_original() -> Result<()> {
        let model = Fill::open(Path::new(&std::env::var("LAMA").expect("LAMA")))?;
        let folder = std::env::var("LAMA_SAME").expect("LAMA_SAME");
        let read = |name: &str, c: usize| Tensor::from_raw_buffer(&std::fs::read(format!("{folder}/{name}.f32"))?, DType::F32, &[1, c, 512, 512], &Device::Cpu);
        let start = std::time::Instant::now();
        let (picture, hole) = (read("i", 3)?, read("m", 1)?);
        let new = model.run(&picture, &hole)?;
        println!("{:?}", start.elapsed());
        // The other one gives whole numbers up to 255.
        let far = ((new * 255.0)? - read("r", 3)?)?.abs()?.broadcast_mul(&hole)?;
        println!("at most {}, on average {}", far.max_all()?.to_scalar::<f32>()?, far.mean_all()?.to_scalar::<f32>()?);
        assert!(far.max_all()?.to_scalar::<f32>()? < 1.5);
        Ok(())
    }

    /// LAMA is the model, LAMA_AT "picture hole out", several with ;
    #[test]
    #[ignore]
    fn takes_out() -> Result<()> {
        let model = Fill::open(Path::new(&std::env::var("LAMA").expect("LAMA")))?;
        for all in std::env::var("LAMA_AT").expect("LAMA_AT").split(';') {
            let [picture, hole, out] = all.split_whitespace().collect::<Vec<_>>()[..] else { bail!("three files") };
            let picture = image::open(picture).expect("a picture").into_rgb8();
            let hole = image::open(hole).expect("a picture").into_luma8();
            let hole = image::imageops::resize(&hole, picture.width(), picture.height(), FilterType::Nearest);
            let start = std::time::Instant::now();
            model.paint(&picture, &hole)?.save(out).expect("to write");
            println!("{:?}", start.elapsed());
        }
        Ok(())
    }
}
