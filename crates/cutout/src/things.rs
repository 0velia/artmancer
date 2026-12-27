//! Finds whatever stands out in a picture, a person or a thing, so that the background can go.
//! The model is BiRefNet by Peng Zheng and others, the small one with a Swin-T backbone (MIT,
//! 178 MB). It runs on the processor and takes some seconds.

use std::path::Path;

use candle_core::{bail, DType, Device, Result, Tensor, D};
use candle_nn::ops::{sigmoid, softmax};
use candle_nn::VarBuilder;
use image::imageops::FilterType;
use image::{GrayImage, Luma, RgbImage};

/// The sides of the picture that the model sees.
const SIDE: usize = 1024;
const WINDOW: usize = 7;
const DEPTHS: [usize; 4] = [2, 2, 6, 2];
const HEADS: [usize; 4] = [3, 6, 12, 24];
const WIDTH: usize = 96;
/// Channels between the two outer layers of a block.
const INNER: usize = 64;
const BRANCH: usize = 256;

pub struct Things {
    swin: Swin,
    squeeze: Block,
    /// From the smallest picture to the largest.
    blocks: Vec<Block>,
    laterals: Vec<Conv>,
    /// They look at the picture itself again.
    looks: Vec<(Conv, Conv)>,
    attention: Vec<(Conv, Norm, Conv)>,
    last: Conv,
}

struct Conv {
    weight: Tensor,
    bias: Option<Tensor>,
}

impl Conv {
    fn new(vb: VarBuilder, from: usize, to: usize, kernel: usize, bias: bool) -> Result<Self> {
        let bias = if bias { Some(vb.get(to, "bias")?.reshape((1, to, 1, 1))?) } else { None };
        Ok(Self { weight: vb.get((to, from, kernel, kernel), "weight")?, bias })
    }

    /// As large as before.
    fn run(&self, x: &Tensor) -> Result<Tensor> {
        self.step(x, self.weight.dim(2)? / 2, 1)
    }

    fn step(&self, x: &Tensor, padding: usize, stride: usize) -> Result<Tensor> {
        let x = x.contiguous()?.conv2d(&self.weight, padding, stride, 1, 1)?;
        match &self.bias {
            Some(b) => x.broadcast_add(b),
            None => Ok(x),
        }
    }
}

/// Batch normalisation as it is after the training: a factor and a shift for each channel.
struct Norm(Tensor, Tensor);

impl Norm {
    fn new(vb: VarBuilder, n: usize) -> Result<Self> {
        let get = |name| vb.get(n, name)?.reshape((1, n, 1, 1));
        let scale = (get("weight")? / (get("running_var")? + 1e-5)?.sqrt()?)?;
        let shift = (get("bias")? - (get("running_mean")? * &scale)?)?;
        Ok(Self(scale, shift))
    }

    fn run(&self, x: &Tensor) -> Result<Tensor> {
        x.broadcast_mul(&self.0)?.broadcast_add(&self.1)
    }
}

/// A layer that looks for each place at other places, which it chooses itself.
struct Bent {
    offset: Conv,
    share: Conv,
    /// Channels out x (channels in * places).
    weight: Tensor,
    kernel: usize,
    norm: Norm,
}

impl Bent {
    fn new(vb: VarBuilder, kernel: usize) -> Result<Self> {
        let (conv, places) = (vb.pp("atrous_conv"), kernel * kernel);
        Ok(Self {
            offset: Conv::new(conv.pp("offset_conv"), INNER, 2 * places, kernel, true)?,
            share: Conv::new(conv.pp("modulator_conv"), INNER, places, kernel, true)?,
            weight: conv.pp("regular_conv").get((BRANCH, INNER, kernel, kernel), "weight")?.reshape((BRANCH, INNER * places))?,
            kernel,
            norm: Norm::new(vb.pp("bn"), BRANCH)?,
        })
    }

    fn run(&self, x: &Tensor) -> Result<Tensor> {
        let (_, c, h, w) = x.dims4()?;
        let places = self.kernel * self.kernel;
        let by_place = |t: Tensor| t.permute((0, 2, 3, 1))?.flatten_all()?.to_vec1::<f32>();
        let offset = by_place(self.offset.run(x)?)?;
        let share = by_place((sigmoid(&self.share.run(x)?)? * 2.0)?)?;
        let seen = by_place(x.clone())?;
        let half = (self.kernel / 2) as f32;
        // One line at a time would be slow, and all at once needs a gigabyte.
        let mut out = Vec::new();
        let high = (1 << 25) / (w * c * places).max(1);
        for top in (0..h).step_by(high.max(1)) {
            let lines = high.max(1).min(h - top);
            let mut all = vec![0f32; lines * w * c * places];
            in_parallel(&mut all, w * c * places, |line, row| {
                let y = top + line;
                let (mut four, mut one) = ([0f32; 4], [None; 4]);
                for (x, cell) in row.chunks_exact_mut(c * places).enumerate() {
                    let at = y * w + x;
                    for k in 0..places {
                        let by = &offset[(at * places + k) * 2..][..2];
                        let py = y as f32 + (k / self.kernel) as f32 - half + by[0];
                        let px = x as f32 + (k % self.kernel) as f32 - half + by[1];
                        let (fy, fx) = (py.floor(), px.floor());
                        let (dy, dx) = (py - fy, px - fx);
                        let much = share[at * places + k];
                        for (i, (oy, ox)) in [(0, 0), (0, 1), (1, 0), (1, 1)].into_iter().enumerate() {
                            let (sy, sx) = (fy as i64 + oy, fx as i64 + ox);
                            let inside = (0..h as i64).contains(&sy) && (0..w as i64).contains(&sx);
                            one[i] = inside.then(|| (sy as usize * w + sx as usize) * c);
                            four[i] = much * if oy == 0 { 1.0 - dy } else { dy } * if ox == 0 { 1.0 - dx } else { dx };
                        }
                        for (from, much) in one.iter().zip(four) {
                            let Some(from) = from else { continue };
                            for (ch, v) in seen[*from..*from + c].iter().enumerate() {
                                cell[ch * places + k] += v * much;
                            }
                        }
                    }
                }
            });
            out.push(Tensor::from_vec(all, (lines * w, c * places), x.device())?.matmul(&self.weight.t()?)?);
        }
        let out = Tensor::cat(&out, 0)?.reshape((1, h, w, BRANCH))?.permute((0, 3, 1, 2))?.contiguous()?;
        self.norm.run(&out)?.relu()
    }
}

/// Each piece of `all` with its number, on all processors.
fn in_parallel(all: &mut [f32], piece: usize, work: impl Fn(usize, &mut [f32]) + Sync) {
    let count = all.len() / piece;
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let each = count.div_ceil(threads).max(1);
    std::thread::scope(|s| {
        for (i, part) in all.chunks_mut(each * piece).enumerate() {
            let work = &work;
            s.spawn(move || part.chunks_exact_mut(piece).enumerate().for_each(|(j, p)| work(i * each + j, p)));
        }
    });
}

/// What the original calls BasicDecBlk with ASPPDeformable.
struct Block {
    first: (Conv, Norm),
    branches: Vec<Bent>,
    whole: (Conv, Norm),
    together: (Conv, Norm),
    last: (Conv, Norm),
}

impl Block {
    fn new(vb: VarBuilder, from: usize, to: usize) -> Result<Self> {
        let att = vb.pp("dec_att");
        let mut branches = vec![Bent::new(att.pp("aspp1"), 1)?];
        for (i, kernel) in [1, 3, 7].into_iter().enumerate() {
            branches.push(Bent::new(att.pp("aspp_deforms").pp(i), kernel)?);
        }
        Ok(Self {
            first: (Conv::new(vb.pp("conv_in"), from, INNER, 3, true)?, Norm::new(vb.pp("bn_in"), INNER)?),
            branches,
            whole: (Conv::new(att.pp("global_avg_pool.1"), INNER, BRANCH, 1, false)?, Norm::new(att.pp("global_avg_pool.2"), BRANCH)?),
            together: (Conv::new(att.pp("conv1"), 5 * BRANCH, INNER, 1, false)?, Norm::new(att.pp("bn1"), INNER)?),
            last: (Conv::new(vb.pp("conv_out"), INNER, to, 3, true)?, Norm::new(vb.pp("bn_out"), to)?),
        })
    }

    fn run(&self, x: &Tensor) -> Result<Tensor> {
        let through = |(conv, norm): &(Conv, Norm), x: &Tensor| norm.run(&conv.run(x)?);
        let x = through(&self.first, x)?.relu()?;
        let mut all = self.branches.iter().map(|b| b.run(&x)).collect::<Result<Vec<_>>>()?;
        let mean = x.mean_keepdim((2, 3))?;
        all.push(through(&self.whole, &mean)?.relu()?.broadcast_as(all[0].shape())?.contiguous()?);
        let x = through(&self.together, &Tensor::cat(&all, 1)?)?.relu()?;
        through(&self.last, &x)
    }
}

struct Linear {
    weight: Tensor,
    bias: Option<Tensor>,
}

impl Linear {
    fn new(vb: VarBuilder, from: usize, to: usize, bias: bool) -> Result<Self> {
        Ok(Self { weight: vb.get((to, from), "weight")?.t()?.contiguous()?, bias: if bias { Some(vb.get(to, "bias")?) } else { None } })
    }

    fn run(&self, x: &Tensor) -> Result<Tensor> {
        let mut shape = x.dims().to_vec();
        let from = shape.pop().unwrap_or(1);
        shape.push(self.weight.dim(1)?);
        let x = x.reshape(((), from))?.matmul(&self.weight)?;
        let x = if let Some(b) = &self.bias { x.broadcast_add(b)? } else { x };
        x.reshape(shape)
    }
}

/// Layer normalisation.
struct Even(Tensor, Tensor);

impl Even {
    fn new(vb: VarBuilder, n: usize) -> Result<Self> {
        Ok(Self(vb.get(n, "weight")?, vb.get(n, "bias")?))
    }

    fn run(&self, x: &Tensor) -> Result<Tensor> {
        let x = x.broadcast_sub(&x.mean_keepdim(D::Minus1)?)?;
        let spread = (x.sqr()?.mean_keepdim(D::Minus1)? + 1e-5)?.sqrt()?;
        x.broadcast_div(&spread)?.broadcast_mul(&self.0)?.broadcast_add(&self.1)
    }
}

/// One layer of the backbone: each place looks at the others in its window.
struct Windows {
    norms: (Even, Even),
    qkv: Linear,
    out: Linear,
    /// How much places look at each other for how they lie to each other.
    lie: Tensor,
    wide: (Linear, Linear),
    heads: usize,
    shift: usize,
}

impl Windows {
    fn new(vb: VarBuilder, dim: usize, heads: usize, shift: usize) -> Result<Self> {
        let n = WINDOW * WINDOW;
        let steps = 2 * WINDOW - 1;
        let table = vb.pp("attn").get((steps * steps, heads), "relative_position_bias_table")?;
        let which: Vec<u32> = (0..n * n)
            .map(|i| {
                let (a, b) = (i / n, i % n);
                let gap = |a: usize, b: usize| a + WINDOW - 1 - b;
                (gap(a / WINDOW, b / WINDOW) * steps + gap(a % WINDOW, b % WINDOW)) as u32
            })
            .collect();
        let lie = table.index_select(&Tensor::new(which, vb.device())?, 0)?.reshape((n, n, heads))?.permute((2, 0, 1))?.unsqueeze(0)?.contiguous()?;
        Ok(Self {
            norms: (Even::new(vb.pp("norm1"), dim)?, Even::new(vb.pp("norm2"), dim)?),
            qkv: Linear::new(vb.pp("attn.qkv"), dim, 3 * dim, true)?,
            out: Linear::new(vb.pp("attn.proj"), dim, dim, true)?,
            lie,
            wide: (Linear::new(vb.pp("mlp.fc1"), dim, 4 * dim, true)?, Linear::new(vb.pp("mlp.fc2"), 4 * dim, dim, true)?),
            heads,
            shift,
        })
    }

    /// `x` is 1 x lines x columns x channels.
    fn run(&self, x: &Tensor, apart: &Tensor) -> Result<Tensor> {
        let (_, h, w, c) = x.dims4()?;
        let (hp, wp, n) = (h.next_multiple_of(WINDOW), w.next_multiple_of(WINDOW), WINDOW * WINDOW);
        let mut y = self.norms.0.run(x)?.pad_with_zeros(1, 0, hp - h)?.pad_with_zeros(2, 0, wp - w)?;
        if self.shift > 0 {
            y = y.roll(-(self.shift as i32), 1)?.roll(-(self.shift as i32), 2)?;
        }
        let y = y.reshape((hp / WINDOW, WINDOW, wp / WINDOW, WINDOW, c))?.transpose(1, 2)?.reshape(((), n, c))?;
        let count = y.dim(0)?;
        let qkv = self.qkv.run(&y)?.reshape((count, n, 3, self.heads, c / self.heads))?.permute((2, 0, 3, 1, 4))?;
        let part = |i| qkv.get(i)?.contiguous();
        let q = (part(0)? * ((c / self.heads) as f64).powf(-0.5))?;
        let mut look = q.matmul(&part(1)?.t()?.contiguous()?)?.broadcast_add(&self.lie)?;
        if self.shift > 0 {
            look = look.broadcast_add(apart)?;
        }
        let y = softmax(&look, D::Minus1)?.matmul(&part(2)?)?.transpose(1, 2)?.reshape((count, n, c))?;
        let y = self.out.run(&y)?.reshape((hp / WINDOW, wp / WINDOW, WINDOW, WINDOW, c))?.transpose(1, 2)?.reshape((1, hp, wp, c))?;
        let y = if self.shift > 0 { y.roll(self.shift as i32, 1)?.roll(self.shift as i32, 2)? } else { y };
        let x = (x + y.narrow(1, 0, h)?.narrow(2, 0, w)?)?;
        let y = self.wide.1.run(&self.wide.0.run(&self.norms.1.run(&x)?)?.gelu_erf()?)?;
        x + y
    }
}

/// Places that came next to each other only by the shift don't look at each other.
fn apart(h: usize, w: usize, device: &Device) -> Result<Tensor> {
    let (h, w, n) = (h.next_multiple_of(WINDOW), w.next_multiple_of(WINDOW), WINDOW * WINDOW);
    let piece = |v: usize, all: usize| if v < all - WINDOW { 0 } else if v < all - WINDOW / 2 { 1 } else { 2 };
    let mut out = Vec::with_capacity(h * w * n);
    for i in 0..h * w / n {
        let (top, left) = (i / (w / WINDOW) * WINDOW, i % (w / WINDOW) * WINDOW);
        let of = |k: usize| (piece(top + k / WINDOW, h), piece(left + k % WINDOW, w));
        out.extend((0..n * n).map(|k| if of(k / n) == of(k % n) { 0f32 } else { f32::NEG_INFINITY }));
    }
    Tensor::from_vec(out, (h * w / n, 1, n, n), device)
}

struct Swin {
    patches: (Conv, Even),
    stages: Vec<Vec<Windows>>,
    /// Between two stages, four places become one.
    merges: Vec<(Even, Linear)>,
    norms: Vec<Even>,
}

impl Swin {
    fn new(vb: VarBuilder) -> Result<Self> {
        let mut all = Self { patches: (Conv::new(vb.pp("patch_embed.proj"), 3, WIDTH, 4, true)?, Even::new(vb.pp("patch_embed.norm"), WIDTH)?), stages: vec![], merges: vec![], norms: vec![] };
        for (i, (depth, heads)) in DEPTHS.into_iter().zip(HEADS).enumerate() {
            let (dim, layer) = (WIDTH << i, vb.pp("layers").pp(i));
            all.stages.push((0..depth).map(|j| Windows::new(layer.pp("blocks").pp(j), dim, heads, if j % 2 == 0 { 0 } else { WINDOW / 2 })).collect::<Result<_>>()?);
            if i + 1 < DEPTHS.len() {
                all.merges.push((Even::new(layer.pp("downsample.norm"), 4 * dim)?, Linear::new(layer.pp("downsample.reduction"), 4 * dim, 2 * dim, false)?));
            }
            all.norms.push(Even::new(vb.pp(format!("norm{i}")), dim)?);
        }
        Ok(all)
    }

    /// Four pictures of the picture, each half as large as the one before.
    fn run(&self, x: &Tensor) -> Result<Vec<Tensor>> {
        let mut x = self.patches.1.run(&self.patches.0.step(x, 0, 4)?.permute((0, 2, 3, 1))?)?;
        let mut out = Vec::new();
        for (i, stage) in self.stages.iter().enumerate() {
            let (_, h, w, c) = x.dims4()?;
            let apart = apart(h, w, x.device())?;
            for layer in stage {
                x = layer.run(&x, &apart)?;
            }
            out.push(self.norms[i].run(&x)?.permute((0, 3, 1, 2))?.contiguous()?);
            if let Some((norm, less)) = self.merges.get(i) {
                // Sides are even, because the picture has 1024 or 512 pixels.
                let four = x.reshape((h / 2, 2, w / 2, 2, c))?.permute((0, 2, 3, 1, 4))?.reshape((1, h / 2, w / 2, 4 * c))?;
                x = less.run(&norm.run(&four)?)?;
            }
        }
        Ok(out)
    }
}

/// The corners stay in the corners.
fn resized(x: &Tensor, side: usize) -> Result<Tensor> {
    let (_, _, h, w) = x.dims4()?;
    if (h, w) == (side, side) {
        return Ok(x.clone());
    }
    let along = |x: &Tensor, dim: usize, from: usize| -> Result<Tensor> {
        let (mut low, mut high, mut much) = (vec![], vec![], vec![]);
        for i in 0..side {
            let at = i as f32 * (from - 1) as f32 / (side - 1) as f32;
            let floor = (at as usize).min(from - 1);
            low.push(floor as u32);
            high.push((floor + 1).min(from - 1) as u32);
            much.push(at - floor as f32);
        }
        let get = |which: Vec<u32>| x.index_select(&Tensor::new(which, x.device())?, dim);
        let (low, high) = (get(low)?, get(high)?);
        let mut shape = [1, 1, 1, 1];
        shape[dim] = side;
        let much = Tensor::new(much, x.device())?.reshape(&shape)?;
        &low + (high - &low)?.broadcast_mul(&much)?
    };
    along(&along(x, 2, h)?, 3, w)
}

/// The picture as squares that lie on top of each other, so many on each side. They come column
/// by column, as when these weights were made. The makers' newer code goes line by line.
fn stacked(x: &Tensor, count: usize) -> Result<Tensor> {
    let (_, c, h, w) = x.dims4()?;
    x.reshape((c, count, h / count, count, w / count))?.permute((3, 1, 0, 2, 4))?.reshape((1, c * count * count, h / count, w / count))
}

impl Things {
    /// The file as its makers give it out, from PyTorch.
    pub fn open(path: &Path) -> Result<Self> {
        let all = candle_core::pickle::read_all(path)?.into_iter().map(|(name, t)| Ok((name, if t.dtype() == DType::I64 { t } else { t.to_dtype(DType::F32)? }))).collect::<Result<_>>()?;
        Self::new(VarBuilder::from_tensors(all, DType::F32, &Device::Cpu))
    }

    fn new(vb: VarBuilder) -> Result<Self> {
        // Twice as many as the backbone has, because it looks at the picture in two sizes.
        let n: Vec<usize> = (0..4).map(|i| (WIDTH << (3 - i)) * 2).collect();
        let (dec, to) = (vb.pp("decoder"), [n[1], n[2], n[3], n[3] / 2]);
        let mut all = Self {
            swin: Swin::new(vb.pp("bb"))?,
            squeeze: Block::new(vb.pp("squeeze_module.0"), n.iter().sum(), n[0])?,
            blocks: vec![],
            laterals: vec![],
            looks: vec![],
            attention: vec![],
            last: Conv::new(dec.pp("conv_out1.0"), to[3] + n[3] / 8, 1, 1, true)?,
        };
        for i in 0..4 {
            let look = n[i.max(1) - 1] / 8;
            all.blocks.push(Block::new(dec.pp(format!("decoder_block{}", 4 - i)), n[i] + look, to[i])?);
            if i < 3 {
                all.laterals.push(Conv::new(dec.pp(format!("lateral_block{}.conv", 4 - i)), n[i + 1], to[i], 1, true)?);
                let gdt = |name: &str| dec.pp(format!("gdt_convs_{name}{}", 4 - i));
                all.attention.push((Conv::new(gdt("").pp(0), to[i], 16, 3, true)?, Norm::new(gdt("").pp(1), 16)?, Conv::new(gdt("attn_").pp(0), 16, 1, 1, true)?));
            }
        }
        for (i, count) in [32, 16, 8, 4, 1].into_iter().enumerate() {
            let vb = dec.pp(format!("ipt_blk{}", 5 - i));
            all.looks.push((Conv::new(vb.pp("conv1"), 3 * count * count, INNER, 3, true)?, Conv::new(vb.pp("conv_out"), INNER, n[i.max(1) - 1] / 8, 3, true)?));
        }
        Ok(all)
    }

    /// For a picture of 1024 x 1024, 1 x 3 x lines x columns, with the usual mean and spread.
    fn run(&self, x: &Tensor) -> Result<Tensor> {
        let side = x.dim(2)?;
        let (large, small) = (self.swin.run(x)?, self.swin.run(&resized(x, side / 2)?)?);
        let mut seen = large.iter().zip(&small).map(|(l, s)| Tensor::cat(&[l, &resized(s, l.dim(2)?)?], 1)).collect::<Result<Vec<_>>>()?;
        let Some(top) = seen.pop() else { bail!("the backbone saw nothing") };
        let least = top.dim(2)?;
        let mut all = seen.iter().map(|s| resized(s, least)).collect::<Result<Vec<_>>>()?;
        all.push(top);
        let look = |i: usize, x4: &Tensor| -> Result<Tensor> {
            let count = side / x4.dim(2)?;
            let (a, b) = &self.looks[i];
            Tensor::cat(&[x4, &b.run(&a.run(&stacked(x, count)?)?)?], 1)
        };
        let mut p = self.squeeze.run(&Tensor::cat(&all, 1)?)?;
        for i in 0..4 {
            p = self.blocks[i].run(&look(i, &p)?)?;
            if let (Some((conv, norm, one)), Some(side)) = (self.attention.get(i), seen.pop()) {
                p = p.broadcast_mul(&sigmoid(&one.run(&norm.run(&conv.run(&p)?)?.relu()?)?)?)?;
                p = (resized(&p, side.dim(2)?)? + self.laterals[i].run(&side)?)?;
            }
        }
        self.last.run(&look(4, &resized(&p, side)?)?)
    }

    /// White where something stands out, with soft edges, as large as the picture. `None` if
    /// nothing does.
    pub fn mask(&self, picture: &RgbImage) -> Result<Option<GrayImage>> {
        let small = image::imageops::resize(picture, SIDE as u32, SIDE as u32, FilterType::Triangle);
        let norm = [(0.485, 0.229), (0.456, 0.224), (0.406, 0.225)];
        let rgb: Vec<f32> = norm.iter().enumerate().flat_map(|(c, (mean, spread))| small.pixels().map(move |p| (p.0[c] as f32 / 255.0 - mean) / spread)).collect();
        let out = sigmoid(&self.run(&Tensor::from_vec(rgb, (1, 3, SIDE, SIDE), &Device::Cpu)?)?)?.flatten_all()?.to_vec1::<f32>()?;
        let bytes = out.iter().map(|v| (v * 255.0).round() as u8).collect();
        let Some(mask) = GrayImage::from_raw(SIDE as u32, SIDE as u32, bytes) else { bail!("the result has another size") };
        if mask.pixels().filter(|p| p.0[0] > 127).count() < SIDE * SIDE / 2000 {
            return Ok(None);
        }
        let mut mask = image::imageops::resize(&mask, picture.width(), picture.height(), FilterType::Triangle);
        // What is as good as nothing would stay as a haze.
        mask.pixels_mut().for_each(|p| *p = Luma([if p.0[0] < 8 { 0 } else if p.0[0] > 247 { 255 } else { p.0[0] }]));
        Ok(Some(mask))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Against the makers' own ONNX file: THINGS is the model, THINGS_IN 1 x 3 x 1024 x 1024
    /// numbers, THINGS_OUT what came out there.
    #[test]
    #[ignore]
    fn same_as_the_original() -> Result<()> {
        let env = |name: &str| std::env::var(name).expect(name);
        let read = |file: String| -> Vec<f32> { std::fs::read(file).expect("a file").chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect() };
        let model = Things::open(Path::new(&env("THINGS")))?;
        let x = Tensor::from_vec(read(env("THINGS_IN")), (1, 3, SIDE, SIDE), &Device::Cpu)?;
        let start = std::time::Instant::now();
        let ours = model.run(&x)?.flatten_all()?.to_vec1::<f32>()?;
        println!("{:?}", start.elapsed());
        let sure = |v: f32| 1.0 / (1.0 + (-v).exp());
        let far = ours.iter().zip(read(env("THINGS_OUT"))).map(|(a, b)| (sure(*a) - sure(b)).abs());
        let (most, sum) = far.fold((0f32, 0f64), |(m, s), d| (m.max(d), s + d as f64));
        println!("farthest {most}, mean {}", sum / ours.len() as f64);
        assert!(most < 0.02);
        Ok(())
    }

    /// Writes what stands out in each of THINGS_PICTURES (a;b) beside it.
    #[test]
    #[ignore]
    fn cuts_out() -> Result<()> {
        let model = Things::open(Path::new(&std::env::var("THINGS").expect("THINGS")))?;
        for file in std::env::var("THINGS_PICTURES").expect("THINGS_PICTURES").split(';') {
            let picture = image::open(file).expect("a picture").into_rgb8();
            let start = std::time::Instant::now();
            let mask = model.mask(&picture)?;
            println!("{file}: {:?}, {:?}", mask.is_some(), start.elapsed());
            if let Some(mask) = mask {
                mask.save(format!("{file}.mask.png")).expect("to write");
            }
        }
        Ok(())
    }
}
