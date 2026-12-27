//! The kinds of layers that the network has. Numbers are in the order of TensorFlow Lite:
//! picture, row, column, channel.

use candle_core::{bail, Device, Result, Tensor};

use crate::file::Table;

pub struct Array {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

impl Array {
    pub fn new(shape: Vec<usize>, data: Vec<f32>) -> Result<Self> {
        if shape.iter().product::<usize>() != data.len() {
            bail!("{} numbers don't make {shape:?}", data.len())
        }
        Ok(Self { shape, data })
    }

    fn four(&self) -> Result<[usize; 4]> {
        match self.shape[..] {
            [a, b, c, d] if self.data.len() == a * b * c * d => Ok([a, b, c, d]),
            _ => bail!("a layer got {:?}", self.shape),
        }
    }

    fn numbers(&self) -> Vec<usize> {
        self.data.iter().map(|v| *v as usize).collect()
    }
}

/// What is done to every number at the end of a layer.
#[derive(Clone, Copy)]
pub enum After {
    Nothing,
    Relu,
    Relu6,
}

impl After {
    fn read(kind: u8) -> Result<Self> {
        Ok(match kind {
            0 => After::Nothing,
            1 => After::Relu,
            3 => After::Relu6,
            other => bail!("the ending {other} of a layer is not known here"),
        })
    }

    fn done(self, mut a: Array) -> Array {
        match self {
            After::Nothing => {}
            After::Relu => a.data.iter_mut().for_each(|v| *v = v.max(0.0)),
            After::Relu6 => a.data.iter_mut().for_each(|v| *v = v.clamp(0.0, 6.0)),
        }
        a
    }
}

/// How a window moves over the picture.
#[derive(Clone, Copy)]
pub struct Moves {
    /// Zeros around it, so that the result only gets smaller by the steps.
    same: bool,
    down: usize,
    across: usize,
}

impl Moves {
    fn read(t: &Table) -> Result<Self> {
        let step = |n: i32| (n > 0).then_some(n as usize);
        let (Some(across), Some(down)) = (step(t.int(1, 0)?), step(t.int(2, 0)?)) else { bail!("a layer doesn't move") };
        Ok(Self { same: t.byte(0)? == 0, down, across })
    }

    /// The size of the result, and the zeros before the first row or column.
    fn along(&self, size: usize, window: usize, step: usize) -> Result<(usize, usize)> {
        if self.same {
            let new = size.div_ceil(step);
            return Ok((new, ((new - 1) * step + window).saturating_sub(size) / 2));
        }
        match (size + step).checked_sub(window) {
            Some(n) => Ok((n / step, 0)),
            None => bail!("a window is larger than the picture"),
        }
    }
}

pub enum Layer {
    Add(After),
    Mul(After),
    Conv(Moves, After),
    /// Every channel on its own.
    Depthwise(Moves, After),
    /// Backwards: each place is spread over a window.
    Spread(Moves, After),
    /// The largest number under each window.
    Most(Moves, [usize; 2], After),
    /// Nothing to do any more, because the file is read as numbers of 32 bits.
    Same,
    /// One behind the other, along this axis.
    Join(i32),
    /// Channels become places: blocks of this size.
    Unfold(usize),
    /// Zeros around it.
    Pad,
    Logistic,
    /// What is below zero goes, or gets smaller by a number for each channel.
    Relu,
    Less,
    /// To this shape, if the layer isn't given another one.
    Reshape(Vec<f32>),
    Transpose,
    Sum,
    /// The mean along some axes, which go away or stay with a single place.
    Mean { keep: bool },
    Subtract(After),
    Divide(After),
    /// How far apart two are, squared.
    Apart,
    Negate,
    Root,
    /// One divided by the root.
    OverRoot,
    /// A part of it. The numbers say, bit by bit, which axes are taken whole and which go away.
    Slice { from_start: i32, to_end: i32, gone: i32 },
    /// Every number of the result comes from all numbers.
    Full(After),
    Softmax(f32),
    /// `half` measures from the middle of each place.
    Smooth { corners: bool, half: bool },
    Nearest { corners: bool, half: bool },
}

impl Layer {
    pub fn read(code: i32, t: Option<Table>) -> Result<Self> {
        let need = || t.ok_or_else(|| candle_core::Error::msg("a layer has no settings"));
        let ending = |n| t.map_or(Ok(After::Nothing), |t| After::read(t.byte(n)?));
        let near = |t: &Table| Ok::<_, candle_core::Error>(t.int(4, 1)? == 1 && t.int(5, 1)? == 1);
        Ok(match code {
            0 => Layer::Add(ending(0)?),
            2 => Layer::Join(need()?.int(0, 0)?),
            5 => Layer::Unfold(need()?.int(0, 0)?.max(1) as usize),
            6 | 124 => Layer::Same,
            9 if need()?.byte(1)? == 0 => Layer::Full(ending(0)?),
            14 => Layer::Logistic,
            41 => Layer::Subtract(ending(0)?),
            42 => Layer::Divide(ending(0)?),
            45 if need()?.int(2, 0)? == 0 && need()?.int(3, 0)? == 0 => Layer::Slice { from_start: need()?.int(0, 0)?, to_end: need()?.int(1, 0)?, gone: need()?.int(4, 0)? },
            59 => Layer::Negate,
            75 => Layer::Root,
            76 => Layer::OverRoot,
            99 => Layer::Apart,
            40 => Layer::Mean { keep: need()?.byte(0)? != 0 },
            17 => {
                let t = need()?;
                Layer::Most(Moves::read(&t)?, [t.int(4, 0)?.max(1) as usize, t.int(3, 0)?.max(1) as usize], ending(5)?)
            }
            34 => Layer::Pad,
            3 if near(&need()?)? => Layer::Conv(Moves::read(&need()?)?, ending(3)?),
            4 if need()?.int(3, 0)? == 1 && need()?.int(5, 1)? == 1 && need()?.int(6, 1)? == 1 => Layer::Depthwise(Moves::read(&need()?)?, ending(4)?),
            19 => Layer::Relu,
            54 => Layer::Less,
            18 => Layer::Mul(ending(0)?),
            22 => Layer::Reshape(t.map_or(Ok(Vec::new()), |t| t.ints(0))?.into_iter().map(|n| n as f32).collect()),
            23 => Layer::Smooth { corners: need()?.byte(2)? != 0, half: need()?.byte(3)? != 0 },
            25 => Layer::Softmax(f32::from_bits(need()?.int(0, 0)? as u32)),
            39 => Layer::Transpose,
            67 => Layer::Spread(Moves::read(&need()?)?, ending(3)?),
            74 => Layer::Sum,
            97 => Layer::Nearest { corners: t.map_or(Ok(0), |t| t.byte(0))? != 0, half: t.map_or(Ok(0), |t| t.byte(1))? != 0 },
            other => bail!("a layer of the kind {other} is not known here"),
        })
    }

    pub fn run(&self, from: &[&Array]) -> Result<Array> {
        match (self, from) {
            (Layer::Add(after), [a, b]) => Ok(after.done(each(a, b, |a, b| a + b)?)),
            (Layer::Mul(after), [a, b]) => Ok(after.done(each(a, b, |a, b| a * b)?)),
            (Layer::Conv(moves, after), [x, w, rest @ ..]) => Ok(after.done(conv(x, w, rest.first(), moves)?)),
            (Layer::Depthwise(moves, after), [x, w, rest @ ..]) => Ok(after.done(depthwise(x, w, rest.first(), moves)?)),
            (Layer::Spread(moves, after), [shape, w, x, rest @ ..]) => Ok(after.done(spread(shape, w, x, rest.first(), moves)?)),
            (Layer::Most(moves, window, after), [x]) => Ok(after.done(most(x, *window, moves)?)),
            (Layer::Same, [x]) => Array::new(x.shape.clone(), x.data.clone()),
            (Layer::Join(axis), all) => join(all, *axis),
            (Layer::Unfold(n), [x]) => unfold(x, *n),
            (Layer::Pad, [x, by]) => pad(x, &by.numbers()),
            (Layer::Logistic, [x]) => Array::new(x.shape.clone(), x.data.iter().map(|v| 1.0 / (1.0 + (-v).exp())).collect()),
            (Layer::Relu, [x]) => Array::new(x.shape.clone(), x.data.iter().map(|v| v.max(0.0)).collect()),
            (Layer::Less, [x, by]) => each(x, by, |x, by| if x < 0.0 { x * by } else { x }),
            (Layer::Reshape(own), [x, given @ ..]) => {
                let shape = given.first().map_or(own, |g| &g.data);
                // One of them can be left open, as -1.
                let known: usize = shape.iter().filter(|n| **n > 0.0).map(|n| *n as usize).product();
                let shape = shape.iter().map(|n| if *n > 0.0 { *n as usize } else { x.data.len() / known.max(1) }).collect();
                Array::new(shape, x.data.clone())
            }
            (Layer::Transpose, [x, order]) => transpose(x, &order.numbers()),
            (Layer::Sum, [x, axis]) => sum(x, &axis.data),
            (Layer::Subtract(after), [a, b]) => Ok(after.done(each(a, b, |a, b| a - b)?)),
            (Layer::Divide(after), [a, b]) => Ok(after.done(each(a, b, |a, b| a / b)?)),
            (Layer::Apart, [a, b]) => each(a, b, |a, b| (a - b) * (a - b)),
            (Layer::Negate, [x]) => Array::new(x.shape.clone(), x.data.iter().map(|v| -v).collect()),
            (Layer::Root, [x]) => Array::new(x.shape.clone(), x.data.iter().map(|v| v.sqrt()).collect()),
            (Layer::OverRoot, [x]) => Array::new(x.shape.clone(), x.data.iter().map(|v| 1.0 / v.sqrt()).collect()),
            (Layer::Slice { from_start, to_end, gone }, [x, from, to, step]) => {
                if step.data.iter().any(|s| *s != 1.0) || from.data.len() != x.shape.len() || to.data.len() != x.shape.len() {
                    bail!("only parts in one piece")
                }
                let bit = |of: i32, i: usize| of >> i & 1 == 1;
                let end = |v: f32, n: usize| (if v < 0.0 { v + n as f32 } else { v }).clamp(0.0, n as f32) as usize;
                let parts = x.shape.iter().enumerate().map(|(i, n)| {
                    let a = if bit(*from_start, i) { 0 } else { end(from.data[i], *n) };
                    let b = if bit(*gone, i) { a + 1 } else if bit(*to_end, i) { *n } else { end(to.data[i], *n) };
                    if a < b && b <= *n { Ok((a, b - a)) } else { bail!("a part that isn't there") }
                }).collect::<Result<Vec<_>>>()?;
                let shape: Vec<usize> = parts.iter().map(|p| p.1).collect();
                let mut place = vec![0; shape.len()];
                let data = (0..shape.iter().product()).map(|_| {
                    let at = place.iter().zip(&parts).zip(&x.shape).fold(0, |at, ((p, part), n)| at * n + p + part.0);
                    step_on(&mut place, &shape);
                    x.data[at]
                }).collect();
                Array::new(shape.iter().enumerate().filter(|(i, _)| !bit(*gone, *i)).map(|(_, n)| *n).collect(), data)
            }
            (Layer::Mean { keep }, [x, axes]) => mean(x, &axes.data, *keep),
            (Layer::Full(after), [x, w, rest @ ..]) => Ok(after.done(full(x, w, rest.first())?)),
            (Layer::Softmax(beta), [x]) => softmax(x, *beta),
            (Layer::Smooth { corners, half }, [x, size]) => smooth(x, &size.numbers(), *corners, *half),
            (Layer::Nearest { corners, half }, [x, size]) => nearest(x, &size.numbers(), *corners, *half),
            _ => bail!("a layer got {} things", from.len()),
        }
    }
}

/// Two arrays, number by number. Where one has only one, that one counts for all.
fn each(a: &Array, b: &Array, f: impl Fn(f32, f32) -> f32) -> Result<Array> {
    if a.shape == b.shape {
        return Array::new(a.shape.clone(), a.data.iter().zip(&b.data).map(|(a, b)| f(*a, *b)).collect());
    }
    let long = a.shape.len().max(b.shape.len());
    let full = |s: &[usize]| [vec![1; long - s.len()], s.to_vec()].concat();
    let (sa, sb) = (full(&a.shape), full(&b.shape));
    let shape: Vec<usize> = sa.iter().zip(&sb).map(|(a, b)| *a.max(b)).collect();
    if (0..long).any(|i| [sa[i], sb[i]].iter().any(|n| *n != 1 && *n != shape[i])) {
        bail!("{:?} and {:?} don't fit together", a.shape, b.shape)
    }
    let steps = |s: &[usize]| {
        let mut step = 1;
        let mut all: Vec<usize> = s.iter().rev().map(|n| { let this = if *n == 1 { 0 } else { step }; step *= n; this }).collect();
        all.reverse();
        all
    };
    let (ta, tb) = (steps(&sa), steps(&sb));
    let mut place = vec![0; long];
    let data = (0..shape.iter().product()).map(|_| {
        let at = |t: &[usize]| place.iter().zip(t).map(|(p, t)| p * t).sum::<usize>();
        let v = f(a.data[at(&ta)], b.data[at(&tb)]);
        step_on(&mut place, &shape);
        v
    }).collect();
    Array::new(shape, data)
}

fn step_on(place: &mut [usize], shape: &[usize]) {
    for (p, n) in place.iter_mut().zip(shape).rev() {
        *p += 1;
        if *p < *n {
            return;
        }
        *p = 0;
    }
}

fn add_each(data: &mut [f32], bias: Option<&&Array>, channels: usize) -> Result<()> {
    let Some(bias) = bias else { return Ok(()) };
    if bias.data.len() != channels {
        bail!("a layer has {} numbers to add for {channels} channels", bias.data.len())
    }
    data.chunks_exact_mut(channels).for_each(|c| c.iter_mut().zip(&bias.data).for_each(|(v, b)| *v += b));
    Ok(())
}

/// Every window becomes a row, and the rows are multiplied with the weights at once.
fn conv(x: &Array, w: &Array, bias: Option<&&Array>, moves: &Moves) -> Result<Array> {
    let ([1, h, wide, c], [new, wh, ww, wc]) = (x.four()?, w.four()?) else { bail!("only one picture at once") };
    if c != wc {
        bail!("weights for {wc} channels, but there are {c}")
    }
    let ((down, top), (across, left)) = (moves.along(h, wh, moves.down)?, moves.along(wide, ww, moves.across)?);
    let window = wh * ww * c;
    let rows = if (wh, ww, moves.down, moves.across) == (1, 1, 1, 1) {
        x.data.clone()
    } else {
        let mut rows = vec![0.0; down * across * window];
        for (i, row) in rows.chunks_exact_mut(window).enumerate() {
            let (y, x0) = (i / across * moves.down, i % across * moves.across);
            for (j, part) in row.chunks_exact_mut(c).enumerate() {
                let (sy, sx) = ((y + j / ww).wrapping_sub(top), (x0 + j % ww).wrapping_sub(left));
                if sy < h && sx < wide {
                    part.copy_from_slice(&x.data[(sy * wide + sx) * c..][..c]);
                }
            }
        }
        rows
    };
    let rows = Tensor::from_vec(rows, (down * across, window), &Device::Cpu)?;
    let w = Tensor::from_slice(&w.data, (new, window), &Device::Cpu)?;
    let mut data = rows.matmul(&w.t()?)?.flatten_all()?.to_vec1()?;
    add_each(&mut data, bias, new)?;
    Array::new(vec![1, down, across, new], data)
}

fn depthwise(x: &Array, w: &Array, bias: Option<&&Array>, moves: &Moves) -> Result<Array> {
    let ([1, h, wide, c], [1, wh, ww, wc]) = (x.four()?, w.four()?) else { bail!("only one picture at once") };
    if c != wc {
        bail!("weights for {wc} channels, but there are {c}")
    }
    let ((down, top), (across, left)) = (moves.along(h, wh, moves.down)?, moves.along(wide, ww, moves.across)?);
    let mut data = vec![0.0; down * across * c];
    for (i, new) in data.chunks_exact_mut(c).enumerate() {
        let (y, x0) = (i / across * moves.down, i % across * moves.across);
        for (j, w) in w.data.chunks_exact(c).enumerate() {
            let (sy, sx) = ((y + j / ww).wrapping_sub(top), (x0 + j % ww).wrapping_sub(left));
            if sy < h && sx < wide {
                let old = &x.data[(sy * wide + sx) * c..][..c];
                new.iter_mut().zip(old).zip(w).for_each(|((new, old), w)| *new += old * w);
            }
        }
    }
    add_each(&mut data, bias, c)?;
    Array::new(vec![1, down, across, c], data)
}

fn spread(shape: &Array, w: &Array, x: &Array, bias: Option<&&Array>, moves: &Moves) -> Result<Array> {
    let ([1, h, wide, c], [new, wh, ww, wc]) = (x.four()?, w.four()?) else { bail!("only one picture at once") };
    let [1, down, across, out] = shape.numbers()[..] else { bail!("only one picture at once") };
    if c != wc || out != new {
        bail!("weights from {wc} to {new} channels, but they are {c} and {out}")
    }
    let zeros = |size: usize, window: usize, step: usize, new: usize| if moves.same { ((size - 1) * step + window).saturating_sub(new) / 2 } else { 0 };
    let (top, left) = (zeros(h, wh, moves.down, down), zeros(wide, ww, moves.across, across));
    let mut data = vec![0.0; down * across * new];
    for (i, old) in x.data.chunks_exact(c).enumerate() {
        let (y, x0) = (i / wide * moves.down, i % wide * moves.across);
        for (j, w) in w.data.chunks_exact(c).enumerate() {
            let (channel, j) = (j / (wh * ww), j % (wh * ww));
            let (sy, sx) = ((y + j / ww).wrapping_sub(top), (x0 + j % ww).wrapping_sub(left));
            if sy < down && sx < across {
                data[(sy * across + sx) * new + channel] += old.iter().zip(w).map(|(a, b)| a * b).sum::<f32>();
            }
        }
    }
    add_each(&mut data, bias, new)?;
    Array::new(vec![1, down, across, new], data)
}

fn most(x: &Array, [wh, ww]: [usize; 2], moves: &Moves) -> Result<Array> {
    let [1, h, wide, c] = x.four()? else { bail!("only one picture at once") };
    let ((down, top), (across, left)) = (moves.along(h, wh, moves.down)?, moves.along(wide, ww, moves.across)?);
    let mut data = vec![f32::MIN; down * across * c];
    for (i, new) in data.chunks_exact_mut(c).enumerate() {
        let (y, x0) = (i / across * moves.down, i % across * moves.across);
        for j in 0..wh * ww {
            let (sy, sx) = ((y + j / ww).wrapping_sub(top), (x0 + j % ww).wrapping_sub(left));
            if sy < h && sx < wide {
                new.iter_mut().zip(&x.data[(sy * wide + sx) * c..][..c]).for_each(|(new, old)| *new = new.max(*old));
            }
        }
    }
    Array::new(vec![1, down, across, c], data)
}

fn join(all: &[&Array], axis: i32) -> Result<Array> {
    let Some(first) = all.first() else { bail!("nothing to join") };
    let axis = if axis < 0 { first.shape.len() as i32 + axis } else { axis } as usize;
    let rest = |a: &Array| a.shape.iter().enumerate().filter(|(i, _)| *i != axis).map(|(_, n)| *n).collect::<Vec<_>>();
    if axis >= first.shape.len() || all.iter().any(|a| a.shape.len() != first.shape.len() || rest(a) != rest(first)) {
        bail!("things that don't fit can't be joined")
    }
    let mut shape = first.shape.clone();
    shape[axis] = all.iter().map(|a| a.shape[axis]).sum();
    let mut data = Vec::with_capacity(shape.iter().product());
    for i in 0..shape[..axis].iter().product() {
        for a in all {
            let long: usize = a.shape[axis..].iter().product();
            data.extend_from_slice(&a.data[i * long..][..long]);
        }
    }
    Array::new(shape, data)
}

fn unfold(x: &Array, n: usize) -> Result<Array> {
    let [1, h, w, c] = x.four()? else { bail!("only one picture at once") };
    if !c.is_multiple_of(n * n) {
        bail!("{c} channels don't make blocks of {n}")
    }
    let new = c / (n * n);
    let mut data = Vec::with_capacity(x.data.len());
    for y in 0..h * n {
        for i in 0..w * n {
            let at = ((y / n * w) + i / n) * c + (y % n * n + i % n) * new;
            data.extend_from_slice(&x.data[at..][..new]);
        }
    }
    Array::new(vec![1, h * n, w * n, new], data)
}

/// `by`: how many zeros before and after, for each axis.
fn pad(x: &Array, by: &[usize]) -> Result<Array> {
    if by.len() != 2 * x.shape.len() {
        bail!("zeros for other axes than {:?}", x.shape)
    }
    let shape: Vec<usize> = x.shape.iter().zip(by.chunks_exact(2)).map(|(n, b)| n + b[0] + b[1]).collect();
    let mut out = vec![0.0; shape.iter().product()];
    let mut place = vec![0; x.shape.len()];
    for v in &x.data {
        let at = place.iter().zip(&shape).zip(by.chunks_exact(2)).fold(0, |at, ((p, n), b)| at * n + p + b[0]);
        out[at] = *v;
        step_on(&mut place, &x.shape);
    }
    Array::new(shape, out)
}

fn transpose(x: &Array, order: &[usize]) -> Result<Array> {
    let mut seen = order.to_vec();
    seen.sort_unstable();
    if seen != (0..x.shape.len()).collect::<Vec<_>>() {
        bail!("{order:?} is no order for {:?}", x.shape)
    }
    let shape: Vec<usize> = order.iter().map(|i| x.shape[*i]).collect();
    let steps: Vec<usize> = order.iter().map(|i| x.shape[i + 1..].iter().product()).collect();
    let mut place = vec![0; shape.len()];
    let data = (0..x.data.len()).map(|_| {
        let v = x.data[place.iter().zip(&steps).map(|(p, s)| p * s).sum::<usize>()];
        step_on(&mut place, &shape);
        v
    }).collect();
    Array::new(shape, data)
}

/// Along one axis, which stays there with a single place.
fn sum(x: &Array, axis: &[f32]) -> Result<Array> {
    let [axis] = axis else { bail!("a sum along several axes") };
    let axis = if *axis < 0.0 { (x.shape.len() as f32 + axis) as usize } else { *axis as usize };
    if axis >= x.shape.len() {
        bail!("a sum along an axis that isn't there")
    }
    let (n, after): (usize, usize) = (x.shape[axis], x.shape[axis + 1..].iter().product());
    let mut shape = x.shape.clone();
    shape[axis] = 1;
    let mut data = Vec::with_capacity(x.data.len() / n.max(1));
    for part in x.data.chunks_exact((n * after).max(1)) {
        let mut all = vec![0.0; after];
        part.chunks_exact(after).for_each(|p| all.iter_mut().zip(p).for_each(|(a, p)| *a += p));
        data.extend(all);
    }
    Array::new(shape, data)
}

fn mean(x: &Array, axes: &[f32], keep: bool) -> Result<Array> {
    let long = x.shape.len();
    let axes: Vec<usize> = axes.iter().map(|a| if *a < 0.0 { (*a + long as f32) as usize } else { *a as usize }).collect();
    if axes.iter().any(|a| *a >= long) || x.data.is_empty() {
        bail!("a mean along an axis that isn't there")
    }
    let shape: Vec<usize> = x.shape.iter().enumerate().map(|(i, n)| if axes.contains(&i) { 1 } else { *n }).collect();
    let mut data = vec![0.0; shape.iter().product()];
    let mut place = vec![0; long];
    for v in &x.data {
        data[place.iter().zip(&shape).fold(0, |at, (p, n)| at * n + if *n == 1 { 0 } else { *p })] += v;
        step_on(&mut place, &x.shape);
    }
    let count = (x.data.len() / data.len()) as f32;
    data.iter_mut().for_each(|v| *v /= count);
    Array::new(shape.into_iter().enumerate().filter(|(i, _)| keep || !axes.contains(i)).map(|(_, n)| n).collect(), data)
}

fn full(x: &Array, w: &Array, bias: Option<&&Array>) -> Result<Array> {
    let [new, old] = w.shape[..] else { bail!("weights of the shape {:?}", w.shape) };
    if old == 0 || new == 0 || !x.data.len().is_multiple_of(old) {
        bail!("weights for {old} numbers, but there are {}", x.data.len())
    }
    let mut data: Vec<f32> = x.data.chunks_exact(old).flat_map(|x| w.data.chunks_exact(old).map(move |w| x.iter().zip(w).map(|(a, b)| a * b).sum())).collect();
    add_each(&mut data, bias, new)?;
    Array::new(vec![x.data.len() / old, new], data)
}

fn softmax(x: &Array, beta: f32) -> Result<Array> {
    let last = x.shape.last().copied().unwrap_or(1).max(1);
    let mut data = x.data.clone();
    for part in data.chunks_exact_mut(last) {
        let most = part.iter().copied().fold(f32::MIN, f32::max);
        part.iter_mut().for_each(|v| *v = ((*v - most) * beta).exp());
        let all: f32 = part.iter().sum();
        part.iter_mut().for_each(|v| *v /= all);
    }
    Array::new(x.shape.clone(), data)
}

/// Which place of the old size belongs to one of the new.
fn back(at: usize, old: usize, new: usize, corners: bool, half: bool) -> f32 {
    let scale = if corners && new > 1 { (old - 1) as f32 / (new - 1) as f32 } else { old as f32 / new as f32 };
    if half { (at as f32 + 0.5) * scale - 0.5 } else { at as f32 * scale }
}

fn resized(x: &Array, size: &[usize]) -> Result<([usize; 3], [usize; 2])> {
    match (x.four()?, size) {
        ([1, h, w, c], [down, across]) if h * w * c * down * across > 0 => Ok(([h, w, c], [*down, *across])),
        _ => bail!("{:?} can't be made {size:?}", x.shape),
    }
}

fn smooth(x: &Array, size: &[usize], corners: bool, half: bool) -> Result<Array> {
    let ([h, w, c], [down, across]) = resized(x, size)?;
    let around = |at, old, new| {
        let at = back(at, old, new, corners, half);
        let low = at.floor().max(0.0);
        (low as usize, ((at.floor() + 1.0).max(0.0) as usize).min(old - 1), (at - low).max(0.0))
    };
    let columns: Vec<_> = (0..across).map(|i| around(i, w, across)).collect();
    let mut data = Vec::with_capacity(down * across * c);
    for (y0, y1, fy) in (0..down).map(|i| around(i, h, down)) {
        for (x0, x1, fx) in &columns {
            let get = |y: usize, column: usize| &x.data[(y * w + column) * c..][..c];
            let (a, b, d, e) = (get(y0, *x0), get(y0, *x1), get(y1, *x0), get(y1, *x1));
            data.extend((0..c).map(|i| (a[i] * (1.0 - fx) + b[i] * fx) * (1.0 - fy) + (d[i] * (1.0 - fx) + e[i] * fx) * fy));
        }
    }
    Array::new(vec![1, down, across, c], data)
}

fn nearest(x: &Array, size: &[usize], corners: bool, half: bool) -> Result<Array> {
    let ([h, w, c], [down, across]) = resized(x, size)?;
    let place = |at, old: usize, new| {
        let at = back(at, old, new, corners, false) + if half { 0.5 * old as f32 / new as f32 } else { 0.0 };
        (if corners { at.round() } else { at.floor() } as usize).min(old - 1)
    };
    let mut data = Vec::with_capacity(down * across * c);
    for y in 0..down {
        let y = place(y, h, down);
        (0..across).for_each(|i| data.extend_from_slice(&x.data[(y * w + place(i, w, across)) * c..][..c]));
    }
    Array::new(vec![1, down, across, c], data)
}
