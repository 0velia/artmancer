//! The image model: one stream of text and picture tokens through 28 blocks.
//!
//! The official code pads the text to 512 tokens and masks the padding. Here the
//! padding is left out, which gives the same result: masked tokens reach nothing,
//! and every text token has position 0.

use std::ops::Range;

use candle_core::quantized::GgmlDType;
use candle_core::{DType, Device, Module, Result, Tensor, D};

use crate::attention::attention;
use crate::fused::{self, Rope};
use crate::laps::{lap, note};
use crate::linear::Linear;
use crate::lora;
use crate::stack::{self, Stack};
use crate::weights::Weights;

#[derive(Clone, Debug)]
pub struct Config {
    pub features: usize,
    pub tdim: usize,
    pub txtdim: usize,
    pub heads: usize,
    pub kvheads: usize,
    pub layers: usize,
    pub patch: usize,
    pub channels: usize,
    pub txtheads: usize,
    pub txtkvheads: usize,
    pub theta: f64,
    /// Attention scores held at once. 2^29 is 2 GB in f32.
    pub max_scores: usize,
}

impl Config {
    pub fn krea2() -> Self {
        Self {
            features: 6144,
            tdim: 256,
            txtdim: 2560,
            heads: 48,
            kvheads: 12,
            layers: 28,
            patch: 2,
            channels: 16,
            txtheads: 20,
            txtkvheads: 20,
            theta: 1e3,
            max_scores: 1 << 28,
        }
    }
}

fn linear(w: &mut Weights, name: &str, bias: bool, dtype: DType) -> Result<Linear> {
    let weight = w.take(&format!("{name}.weight"), dtype)?;
    let bias = if bias { Some(w.take(&format!("{name}.bias"), dtype)?) } else { None };
    Ok(Linear::new(weight, bias))
}

/// Below the root, so that nothing is divided by zero.
const EPS: f64 = 1e-5;

/// Normalises in f32. The file stores the scale minus one.
#[derive(Clone)]
struct RmsNorm(Tensor);

impl RmsNorm {
    fn load(w: &mut Weights, name: &str) -> Result<Self> {
        Ok(Self((w.take(&format!("{name}.scale"), DType::F32)? + 1.0)?))
    }
}

impl RmsNorm {
    /// With `(scale, shift)`, times one plus the scale, plus the shift.
    fn adjusted(&self, x: &Tensor, adjust: Option<(&Tensor, &Tensor)>) -> Result<Tensor> {
        fused::norm(x, &self.0, EPS, adjust)
    }
}

impl Module for RmsNorm {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.adjusted(x, None)
    }
}

/// A picture to edit, or to take things from, as the image model sees it.
pub struct Seen {
    /// (1, tokens, 64), without noise. Only those that are shown.
    pub tokens: Tensor,
    /// Rows and columns of tokens in the whole picture.
    pub grid: (usize, usize),
    /// Which of them are shown, row by row. All without it.
    pub mask: Option<Vec<bool>>,
    /// How many times the new picture looks at it, at least once.
    pub pull: usize,
}

impl Seen {
    /// Takes the tokens of the whole picture. Those that the mask leaves out are not there at
    /// all, so they can't be copied, and the others keep their size and their place.
    pub fn new(tokens: Tensor, grid: (usize, usize), mask: Option<Vec<bool>>, pull: usize) -> Result<Self> {
        let tokens = match &mask {
            None => tokens,
            Some(m) => {
                let shown: Vec<u32> = (0u32..).zip(m).filter(|(_, on)| **on).map(|(i, _)| i).collect();
                if m.len() != grid.0 * grid.1 || shown.is_empty() {
                    candle_core::bail!("a mask with {} of {} places doesn't fit a picture of {grid:?}", shown.len(), m.len())
                }
                let shown = Tensor::new(shown, tokens.device())?;
                tokens.index_select(&shown, 1)?
            }
        };
        Ok(Self { tokens, grid, mask, pull })
    }
}

/// The place of each token: the text at 0, then the rows and columns of the pictures to
/// edit, and those of the new one. Pictures of another size lie in its middle, each in a
/// layer of its own.
fn positions(text: usize, seen: &[Seen], grid: (usize, usize)) -> Vec<[f64; 3]> {
    let middle = |new: usize, old: usize| new.saturating_sub(old) as f64 / 2.0;
    let old = seen.iter().enumerate().map(|(i, s)| ((i + 1) as f64, s.grid, (middle(grid.0, s.grid.0), middle(grid.1, s.grid.1)), s.mask.as_ref()));
    let mut all = vec![[0.0; 3]; text];
    for (layer, (rows, cols), (top, left), mask) in old.chain([(0.0, grid, (0.0, 0.0), None)]) {
        let shown = (0..rows * cols).filter(|i| mask.is_none_or(|m| m[*i]));
        all.extend(shown.map(|i| [layer, top + (i / cols) as f64, left + (i % cols) as f64]));
    }
    all
}

fn places(cfg: &Config, text: usize, seen: &[Seen], grid: (usize, usize), device: &Device) -> Result<Rope> {
    let all = positions(text, seen, grid);
    let dim = cfg.features / cfg.heads;
    let side = 6 * (dim / 16);
    let axes = [dim - 2 * side, side, side];
    let (mut cos, mut sin) = (Vec::with_capacity(all.len() * dim / 2), Vec::with_capacity(all.len() * dim / 2));
    for pos in &all {
        for (p, d) in pos.iter().zip(axes) {
            for k in (0..d).step_by(2) {
                let angle = p / cfg.theta.powf(k as f64 / d as f64);
                cos.push(angle.cos() as f32);
                sin.push(angle.sin() as f32);
            }
        }
    }
    let shape = (all.len(), dim / 2);
    Rope::new(&Tensor::from_vec(cos, shape, device)?, &Tensor::from_vec(sin, shape, device)?, true)
}

/// Words that the new picture is turned away from.
struct Against {
    /// Ready for the blocks, (1, tokens, width).
    tokens: Tensor,
    /// Which of the tokens, and how hard.
    parts: Vec<Stress>,
}

/// Tokens that the new picture, which comes last, looks at more than once, or whose
/// effect on it is turned around.
struct Pull<'a> {
    /// How many tokens at the start belong to `against`.
    apart: usize,
    against: &'a [Stress],
    /// The first token of any picture, and of the new one.
    pictures: usize,
    new: usize,
    /// Which tokens, and how many times in all.
    parts: Vec<(Range<usize>, usize)>,
}

impl<'a> Pull<'a> {
    /// `None` if nothing counts more or less than usual.
    fn of(against: Option<&'a Against>, text: usize, seen: &[Seen]) -> Result<Option<Self>> {
        let apart = against.map_or(Ok(0), |a| a.tokens.dim(1))?;
        let (mut new, mut parts) = (apart + text, Vec::new());
        for s in seen {
            let part = new..new + s.tokens.dim(1)?;
            new = part.end;
            if s.pull > 1 {
                parts.push((part, s.pull));
            }
        }
        let against = against.map_or(&[][..], |a| &a.parts);
        Ok(if parts.is_empty() && apart == 0 { None } else { Some(Self { apart, against, pictures: apart + text, new, parts }) })
    }

    /// Attention where a token that is there twice gets exactly twice as much of it.
    ///
    /// The words to stay away from see themselves and the pictures, as a prompt of their
    /// own would. Of the rest, only the new picture sees them, and takes the opposite of what
    /// they say: Value Sign Flip (arXiv 2508.10931).
    fn attention(&self, q: &Tensor, k: &Tensor, v: &Tensor, max_scores: usize) -> Result<Tensor> {
        let end = q.dim(2)?;
        let rows = |t: &Tensor, part: Range<usize>| t.narrow(2, part.start, part.len())?.contiguous();
        let usual = |t: &Tensor| if self.apart == 0 { Ok(t.clone()) } else { rows(t, self.apart..end) };
        let (usual_k, usual_v) = (usual(k)?, usual(v)?);
        let more = |t: &Tensor, usual: &Tensor, flip: bool| -> Result<Tensor> {
            let mut all = vec![usual.clone()];
            for (part, times) in &self.parts {
                let part = t.narrow(2, part.start, part.len())?;
                all.extend(std::iter::repeat_n(part, times - 1));
            }
            for (part, weight) in self.against {
                let part = t.narrow(2, part.start, part.len())?;
                all.push(if flip { (part * -weight)? } else { part });
            }
            Tensor::cat(&all, 2)
        };
        let mut out = Vec::with_capacity(3);
        if self.apart > 0 {
            let own = |t: &Tensor| Tensor::cat(&[t.narrow(2, 0, self.apart)?, t.narrow(2, self.pictures, end - self.pictures)?], 2);
            out.push(attention(&rows(q, 0..self.apart)?, &own(k)?, &own(v)?, max_scores)?);
        }
        out.push(attention(&rows(q, self.apart..self.new)?, &usual_k, &usual_v, max_scores)?);
        out.push(attention(&rows(q, self.new..end)?, &more(k, &usual_k, false)?, &more(v, &usual_v, true)?, max_scores)?);
        Tensor::cat(&out, 1)
    }
}

/// The attention and feed-forward parts that every block has.
#[derive(Clone)]
struct Core {
    prenorm: RmsNorm,
    postnorm: RmsNorm,
    qnorm: RmsNorm,
    knorm: RmsNorm,
    /// wq, wk, wv, gate, wo
    attn: [Linear; 5],
    /// gate, up, down
    mlp: [Linear; 3],
    kvheads: usize,
    max_scores: usize,
}

impl Core {
    /// With `squeeze` the matrices come out compressed, for use on that device.
    fn load(w: &mut Weights, name: &str, kvheads: usize, max_scores: usize, dtype: DType, squeeze: Option<(GgmlDType, &Device)>) -> Result<Self> {
        let mut l = |part: &str| {
            let name = format!("{name}.{part}");
            let Some((kind, device)) = squeeze else { return linear(w, &name, false, dtype) };
            if kind == GgmlDType::Q8_0 {
                return Linear::load(w, &format!("{name}.weight"), device);
            }
            // Compressed files are expanded first: do not round in between.
            let mut l = linear(w, &name, false, DType::F32)?;
            l.quantize(kind)?;
            Ok(l)
        };
        let attn = [l("attn.wq")?, l("attn.wk")?, l("attn.wv")?, l("attn.gate")?, l("attn.wo")?];
        let mlp = [l("mlp.gate")?, l("mlp.up")?, l("mlp.down")?];
        let mut n = |part: &str| RmsNorm::load(w, &format!("{name}.{part}"));
        Ok(Self {
            prenorm: n("prenorm")?,
            postnorm: n("postnorm")?,
            qnorm: n("attn.qknorm.qnorm")?,
            knorm: n("attn.qknorm.knorm")?,
            attn,
            mlp,
            kvheads,
            max_scores,
        })
    }

    fn attend(&self, x: &Tensor, rope: Option<&Rope>, pull: Option<&Pull>) -> Result<Tensor> {
        let [wq, wk, wv, gate, wo] = &self.attn;
        let (b, l, _) = x.dims3()?;
        let (q, k) = (wq.forward(x)?, wk.forward(x)?);
        let v = wv.forward(x)?.reshape((b, l, self.kvheads, ()))?.transpose(1, 2)?;
        lap("attention's layers")?;
        let q = fused::place(&q, &self.qnorm.0, EPS, rope)?;
        let k = fused::place(&k, &self.knorm.0, EPS, rope)?;
        lap("positions")?;
        let out = match pull {
            Some(pull) => pull.attention(&q, &k, &v, self.max_scores)?,
            None => attention(&q, &k, &v, self.max_scores)?,
        };
        lap("attention")?;
        let y = wo.forward(&(out * candle_nn::ops::sigmoid(&gate.forward(x)?)?)?)?;
        lap("attention's layers")?;
        Ok(y)
    }

    fn feed(&self, x: &Tensor) -> Result<Tensor> {
        let [gate, up, down] = &self.mlp;
        down.forward(&(gate.forward(x)?.silu()? * up.forward(x)?)?)
    }

    /// Without modulation, as in the text part.
    fn plain(&self, x: &Tensor) -> Result<Tensor> {
        let x = (x + self.attend(&self.prenorm.forward(x)?, None, None)?)?;
        &x + self.feed(&self.postnorm.forward(&x)?)?
    }

    fn to_device(&self, d: &Device) -> Result<Self> {
        let mut new = self.clone();
        for n in [&mut new.prenorm, &mut new.postnorm, &mut new.qnorm, &mut new.knorm] {
            n.0 = n.0.to_device(d)?;
        }
        for l in new.attn.iter_mut().chain(&mut new.mlp) {
            *l = l.to_device(d)?;
        }
        Ok(new)
    }
}

#[derive(Clone)]
pub struct Block {
    modulation: Tensor,
    core: Core,
}

impl Block {
    fn forward(&self, x: &Tensor, vec: &Tensor, rope: &Rope, pull: Option<&Pull>) -> Result<Tensor> {
        let m = vec.broadcast_add(&self.modulation)?.chunk(6, D::Minus1)?;
        let a = self.core.attend(&self.core.prenorm.adjusted(x, Some((&m[0], &m[1])))?, Some(rope), pull)?;
        let x = fused::add(x, &a, &m[2])?;
        let y = self.core.postnorm.adjusted(&x, Some((&m[3], &m[4])))?;
        lap("norms")?;
        let f = self.core.feed(&y)?;
        lap("feed-forward")?;
        fused::add(&x, &f, &m[5])
    }
}

impl stack::Block for Block {
    fn to_device(&self, d: &Device) -> Result<Self> {
        Ok(Self { modulation: self.modulation.to_device(d)?, core: self.core.to_device(d)? })
    }

    fn size(&self) -> usize {
        self.core.attn.iter().chain(&self.core.mlp).map(Linear::size).sum()
    }
}

/// The layers before and after the blocks, about 1.3 GB.
#[derive(Clone)]
struct Ends {
    first: Linear,
    tmlp: [Linear; 2],
    tproj: Linear,
    layerwise: Vec<Core>,
    projector: Linear,
    refiner: Vec<Core>,
    txtnorm: RmsNorm,
    txtmlp: [Linear; 2],
    last_norm: RmsNorm,
    last_mod: Tensor,
    last: Linear,
}

impl Ends {
    fn to_device(&self, d: &Device) -> Result<Self> {
        let mut new = self.clone();
        for l in [&mut new.first, &mut new.tproj, &mut new.projector, &mut new.last].into_iter().chain(&mut new.tmlp).chain(&mut new.txtmlp) {
            *l = l.to_device(d)?;
        }
        for c in new.layerwise.iter_mut().chain(&mut new.refiner) {
            *c = c.to_device(d)?;
        }
        for t in [&mut new.txtnorm.0, &mut new.last_norm.0, &mut new.last_mod] {
            *t = t.to_device(d)?;
        }
        Ok(new)
    }
}

/// What `Dit::boost` does to the text encoder's layers, two parts for each of the 12.
const BOOSTED: [f64; 12] = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.5, 5.0, 1.1, 4.0, 1.0];
const BOOST: f64 = 15.0;
/// The most that it changes a token, compared with the token's own size.
const MOST_BOOST: f64 = 0.75;

pub struct Dit {
    cfg: Config,
    device: Device,
    dtype: DType,
    /// In main memory, like the blocks.
    ends: Ends,
    /// The copy on the GPU, there for as long as a picture is made.
    ends_awake: Option<Ends>,
    blocks: Stack<Block>,
    /// How much harder than usual the model leans on the prompt, from 0 to 2.
    pub boost: f64,
    /// Rows of the text to use, in this order, instead of each one once.
    pub rows: Option<Vec<u32>>,
    /// What `set_against` got.
    against: Option<Against>,
}

/// The rows of a text of `all`, with those in `part` used `weight` times, at least once
/// each. All text stands at the same place, so a row that is there twice is looked at
/// exactly twice as much. For a weight between two whole ones, some of the rows are used
/// once more than others, evenly spread.
pub fn weighted(all: usize, part: Range<usize>, weight: f64) -> Vec<u32> {
    each_weighted(all, &[(part, weight)])
}

/// The same with several parts, each with its own weight.
pub fn each_weighted(all: usize, parts: &[Stress]) -> Vec<u32> {
    let times = |i: usize| match parts.iter().find(|(part, _)| part.contains(&i)) {
        Some((part, weight)) => {
            let j = (i - part.start) as f64;
            ((j + 1.0) * weight + 1e-6).floor() as usize - (j * weight + 1e-6).floor() as usize
        }
        None => 1,
    };
    (0..all).flat_map(|i| std::iter::repeat_n(i as u32, times(i).max(1))).collect()
}

/// Which tokens of a text count more than once, and how many times.
pub type Stress = (Range<usize>, f64);

/// The rows of the keys and values of `all` tokens, the first word of which is `first`.
pub(crate) fn stressed(all: usize, first: usize, stress: &[Stress], device: &Device) -> Result<Option<Tensor>> {
    if stress.is_empty() {
        return Ok(None);
    }
    let parts: Vec<Stress> = stress.iter().map(|(part, weight)| (part.start + first..part.end + first, *weight)).collect();
    Tensor::new(each_weighted(all, &parts), device).map(Some)
}

/// Keys or values, (1, heads, tokens, head), in these rows.
pub(crate) fn in_rows(x: Tensor, rows: Option<&Tensor>) -> Result<Tensor> {
    match rows {
        Some(rows) => x.contiguous()?.index_select(rows, 2),
        None => Ok(x),
    }
}

/// Words to stay away from, at the end of all tokens, for the models that keep the words
/// of a prompt beside the picture in every block.
pub(crate) struct Flip<'a> {
    /// Their first token.
    pub from: usize,
    /// The tokens of the new picture, and those of all pictures.
    pub new: Range<usize>,
    pub pictures: Range<usize>,
    /// Which of the words, and how hard.
    pub parts: &'a [Stress],
}

/// Attention with the keys and values in `taken` rows, if not each of them once. With
/// `flip`, the words at the end see themselves and the pictures, as a prompt of their own
/// would. Of the rest, only the new picture sees them, and takes the opposite of what they
/// say: Value Sign Flip (arXiv 2508.10931).
pub(crate) fn looked(q: &Tensor, k: Tensor, v: Tensor, taken: Option<&Tensor>, flip: Option<&Flip>, max_scores: usize) -> Result<Tensor> {
    let Some(f) = flip else { return attention(q, &in_rows(k, taken)?, &in_rows(v, taken)?, max_scores) };
    let end = q.dim(2)?;
    let part = |t: &Tensor, r: Range<usize>| t.narrow(2, r.start, r.len());
    let usual = |t: &Tensor| match taken {
        Some(_) => in_rows(t.clone(), taken),
        None => part(t, 0..f.from)?.contiguous(),
    };
    let (usual_k, usual_v) = (usual(&k)?, usual(&v)?);
    let more = |t: &Tensor, usual: &Tensor, flip: bool| {
        let mut all = vec![usual.clone()];
        for (words, weight) in f.parts {
            let words = part(t, f.from + words.start..f.from + words.end)?;
            all.push(if flip { (words * -weight)? } else { words });
        }
        Tensor::cat(&all, 2)
    };
    let own = |t: &Tensor| Tensor::cat(&[part(t, f.pictures.clone())?, part(t, f.from..end)?], 2);
    let mut out = Vec::with_capacity(4);
    for (rows, k, v) in [
        (0..f.new.start, usual_k.clone(), usual_v.clone()),
        (f.new.clone(), more(&k, &usual_k, false)?, more(&v, &usual_v, true)?),
        (f.new.end..f.from, usual_k, usual_v),
        (f.from..end, own(&k)?, own(&v)?),
    ] {
        if !rows.is_empty() {
            out.push(attention(&part(q, rows)?.contiguous()?, &k, &v, max_scores)?);
        }
    }
    Tensor::cat(&out, 1)
}

impl Dit {
    /// `weights` has the official names and is on the CPU. All of it
    /// stays in main memory; `wake` puts the first `resident` blocks on `device`. `tell`
    /// hears how much is loaded, from 0 to 1.
    pub fn load(cfg: Config, mut weights: Weights, dtype: DType, squeeze: Option<GgmlDType>, resident: usize, device: &Device, mut tell: impl FnMut(f32)) -> Result<Self> {
        let w = &mut weights;
        let core = |w: &mut Weights, name: String| Core::load(w, &name, cfg.txtkvheads, cfg.max_scores, dtype, None);
        let layerwise = (0..2).map(|i| core(w, format!("txtfusion.layerwise_blocks.{i}"))).collect::<Result<_>>()?;
        let refiner = (0..2).map(|i| core(w, format!("txtfusion.refiner_blocks.{i}"))).collect::<Result<_>>()?;
        let mut l = |name: &str, bias| linear(w, name, bias, dtype);
        let (first, projector, last) = (l("first", true)?, l("txtfusion.projector", false)?, l("last.linear", true)?);
        let tmlp = [l("tmlp.0", true)?, l("tmlp.2", true)?];
        let tproj = l("tproj.1", true)?;
        let txtmlp = [l("txtmlp.1", true)?, l("txtmlp.3", true)?];
        let (txtnorm, last_norm) = (RmsNorm::load(w, "txtmlp.0")?, RmsNorm::load(w, "last.norm")?);
        let last_mod = w.take("last.modulation.lin", dtype)?;
        w.nothing_new(&["blocks."])?;
        let mut blocks = Vec::with_capacity(cfg.layers);
        for i in 0..cfg.layers {
            tell(i as f32 / cfg.layers as f32);
            let name = format!("blocks.{i}");
            blocks.push(Block {
                modulation: w.take(&format!("{name}.mod.lin"), dtype)?,
                core: Core::load(w, &name, cfg.kvheads, cfg.max_scores, dtype, squeeze.map(|kind| (kind, device)))?,
            });
            if i == 0 {
                w.nothing_new(&[])?;
            }
        }
        note(format!("reading the file {:.1} s, converting {:.1} s", w.time.reading.as_secs_f32(), w.time.converting.as_secs_f32()));
        if let Some(name) = w.unused().next() {
            candle_core::bail!("the model file has parts this app does not know, such as {name}")
        }
        let ends = Ends { first, tmlp, tproj, layerwise, projector, refiner, txtnorm, txtmlp, last_norm, last_mod, last };
        Ok(Self { cfg, device: device.clone(), dtype, ends, ends_awake: None, blocks: Stack::new(blocks, resident, device), boost: 0.0, rows: None, against: None })
    }

    pub fn config(&self) -> &Config {
        &self.cfg
    }

    pub fn blocks(&mut self) -> &mut Stack<Block> {
        &mut self.blocks
    }

    /// Brings what every picture needs, before anyone counts the memory for blocks.
    pub fn wake_ends(&mut self) -> Result<()> {
        if self.ends_awake.is_none() {
            self.ends_awake = Some(self.ends.to_device(&self.device)?);
        }
        Ok(())
    }

    /// Those on the GPU, or a copy for once.
    fn ends(&self) -> Result<Ends> {
        self.ends_awake.clone().map_or_else(|| self.ends.to_device(&self.device), Ok)
    }

    /// Fills the GPU before a picture.
    pub fn wake(&mut self) -> Result<()> {
        self.wake_ends()?;
        self.blocks.wake()
    }

    /// Leaves the GPU to the text encoder, the decoder or the upscaler.
    pub fn sleep(&mut self) -> Result<()> {
        self.forget_copies();
        self.device.synchronize()
    }

    fn forget_copies(&mut self) {
        self.blocks.sleep();
        self.ends_awake = None;
    }

    /// A layer by its official name, such as `blocks.3.attn.wq`.
    pub fn layer_mut(&mut self, name: &str) -> Option<&mut Linear> {
        self.forget_copies(); // they would miss the change
        let ends = &mut self.ends;
        match name {
            "first" => return Some(&mut ends.first),
            "tmlp.0" => return Some(&mut ends.tmlp[0]),
            "tmlp.2" => return Some(&mut ends.tmlp[1]),
            "tproj.1" => return Some(&mut ends.tproj),
            "txtmlp.1" => return Some(&mut ends.txtmlp[0]),
            "txtmlp.3" => return Some(&mut ends.txtmlp[1]),
            "txtfusion.projector" => return Some(&mut ends.projector),
            "last.linear" => return Some(&mut ends.last),
            _ => {}
        }
        let (group, rest) = name.split_once("blocks.")?;
        let (index, part) = rest.split_once('.')?;
        let index = index.parse::<usize>().ok()?;
        let core = match group {
            "" => &mut self.blocks.all_mut().get_mut(index)?.core,
            "txtfusion.layerwise_" => ends.layerwise.get_mut(index)?,
            "txtfusion.refiner_" => ends.refiner.get_mut(index)?,
            _ => return None,
        };
        let find = |names: &[&str], part: &str| names.iter().position(|n| *n == part);
        match part.split_once('.')? {
            ("attn", p) => find(&["wq", "wk", "wv", "gate", "wo"], p).map(|i| &mut core.attn[i]),
            ("mlp", p) => find(&["gate", "up", "down"], p).map(|i| &mut core.mlp[i]),
            _ => None,
        }
    }

    /// Takes every LoRA off again.
    pub fn clear_loras(&mut self) {
        self.forget_copies();
        let ends = &mut self.ends;
        let cores = self.blocks.all_mut().iter_mut().map(|b| &mut b.core).chain(&mut ends.layerwise).chain(&mut ends.refiner);
        let inside = cores.flat_map(|c| c.attn.iter_mut().chain(&mut c.mlp));
        let single = [&mut ends.first, &mut ends.tproj, &mut ends.projector, &mut ends.last];
        inside.chain(&mut ends.tmlp).chain(&mut ends.txtmlp).chain(single).for_each(Linear::clear_loras);
    }

    /// Adds one LoRA beside the weights.
    pub fn add_lora(&mut self, layers: &[lora::Layer], strength: f64) -> Result<()> {
        for l in layers {
            // Layers wait in main memory, and take their LoRAs along when they move.
            let change = l.change.to(&Device::Cpu, self.dtype)?;
            let Some(layer) = self.layer_mut(l.name) else { candle_core::bail!("this model has no {}", l.name) };
            layer.add_lora(&change, strength)?;
        }
        Ok(())
    }

    /// Merges the text encoder's layers, (1, tokens, layers, width), into one
    /// row per token. The same for every step, so it is done once.
    pub fn prepare_text(&self, context: &Tensor) -> Result<Tensor> {
        let ends = self.ends()?;
        let context = context.to_dtype(self.dtype)?;
        let mut x = self.fuse(&ends, &context)?;
        if self.boost != 0.0 {
            x = self.boosted(&ends, &context, &x)?;
        }
        let x = Self::finish(&ends, &x)?;
        match &self.rows {
            Some(rows) => x.index_select(&Tensor::new(&rows[..], x.device())?, 1),
            None => Ok(x),
        }
    }

    fn finish(ends: &Ends, x: &Tensor) -> Result<Tensor> {
        let [a, z] = &ends.txtmlp;
        z.forward(&a.forward(&ends.txtnorm.forward(x)?)?.gelu()?)
    }

    /// Turns new pictures away from some of the tokens of a text, the more the larger
    /// their weight, until this is called again. The text is as for `prepare_text`.
    pub fn set_against(&mut self, text: Option<(&Tensor, &[Stress])>) -> Result<()> {
        self.against = match text {
            Some((context, parts)) => {
                let ends = self.ends()?;
                let tokens = Self::finish(&ends, &self.fuse(&ends, &context.to_dtype(self.dtype)?)?)?;
                Some(Against { tokens, parts: parts.to_vec() })
            }
            None => None,
        };
        Ok(())
    }

    /// Follows the prompt more closely: the Krea2T Enhancer by capitan01R, as it is
    /// in ComfyUI-Pixaroma (MIT, see assets/krea2t-enhancer-LICENSE.txt). The text is
    /// merged once more with its layers made much stronger, and part of the difference
    /// is added to `usual`.
    fn boosted(&self, ends: &Ends, context: &Tensor, usual: &Tensor) -> Result<Tensor> {
        let (b, l, n, d) = context.dims4()?;
        let parts = 2 * BOOSTED.len();
        let all = 1.0 + self.boost * (BOOST - 1.0);
        let gains: Vec<f32> = (0..parts).map(|i| ((1.0 + self.boost * (BOOSTED[i % BOOSTED.len()] - 1.0)) * all) as f32).collect();
        let gains = Tensor::from_vec(gains, (parts, 1), context.device())?;
        let strong = context.to_dtype(DType::F32)?.reshape((b, l, parts, n * d / parts))?.broadcast_mul(&gains)?;
        let strong = self.fuse(ends, &strong.reshape((b, l, n, d))?.to_dtype(self.dtype)?)?.to_dtype(DType::F32)?;
        let usual = usual.to_dtype(DType::F32)?;
        let change = (strong - &usual)?;
        let size = |t: &Tensor| t.sqr()?.mean_keepdim(D::Minus1)?.sqrt()?.maximum(1e-8);
        let share = ((size(&usual)? * MOST_BOOST)? / size(&change)?)?.minimum(1.0)?;
        (usual + change.broadcast_mul(&share)?)?.to_dtype(self.dtype)
    }

    /// The text encoder's layers in one.
    fn fuse(&self, ends: &Ends, context: &Tensor) -> Result<Tensor> {
        let (b, l, n, d) = context.dims4()?;
        let mut x = context.reshape((b * l, n, d))?;
        for block in &ends.layerwise {
            x = block.plain(&x)?;
        }
        let x = x.reshape((b * l, n, d))?.transpose(1, 2)?.contiguous()?;
        let mut x = ends.projector.forward(&x)?.reshape((b, l, d))?;
        for block in &ends.refiner {
            x = block.plain(&x)?;
        }
        Ok(x)
    }

    /// One look at the noisy picture `img` (1, tokens, 64) at time `t`, beside those in
    /// `seen`.
    pub fn velocity(&self, img: &Tensor, text: &Tensor, t: f64, grid: (usize, usize), seen: &[Seen]) -> Result<Tensor> {
        let ends = self.ends()?;
        let half = self.cfg.tdim / 2;
        let args: Vec<f32> = (0..half).map(|i| (t * 1e3) as f32 * (-(1e4f64.ln()) * i as f64 / half as f64).exp() as f32).collect();
        let wave: Vec<f32> = args.iter().map(|a| a.cos()).chain(args.iter().map(|a| a.sin())).collect();
        let wave = Tensor::from_vec(wave, (1, 1, 2 * half), &self.device)?.to_dtype(self.dtype)?;
        let [a, z] = &ends.tmlp;
        let t = z.forward(&a.forward(&wave)?.gelu()?)?;
        let vec = ends.tproj.forward(&t.gelu()?)?;

        let (textlen, imglen) = (text.dim(1)?, img.dim(1)?);
        let pull = Pull::of(self.against.as_ref(), textlen, seen)?;
        let rope = places(&self.cfg, pull.as_ref().map_or(0, |p| p.apart) + textlen, seen, grid, &self.device)?;
        let mut parts: Vec<Tensor> = self.against.iter().map(|a| a.tokens.clone()).collect();
        parts.push(text.clone());
        for tokens in seen.iter().map(|s| &s.tokens).chain([img]) {
            parts.push(ends.first.forward(&tokens.to_dtype(self.dtype)?)?);
        }
        let x = Tensor::cat(&parts, 1)?;
        let x = self.blocks.run(x, None, |block, x| block.forward(x, &vec, &rope, pull.as_ref()))?;
        let x = x.narrow(1, x.dim(1)? - imglen, imglen)?;
        let m = t.broadcast_add(&ends.last_mod)?;
        let (scale, shift) = (m.narrow(1, 0, 1)?, m.narrow(1, 1, 1)?);
        ends.last.forward(&ends.last_norm.adjusted(&x, Some((&scale, &shift)))?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{Device, IndexOp};

    /// What a mask shows stays where it was, and the rest is gone.
    #[test]
    fn masks_a_part() -> Result<()> {
        let tokens = Tensor::arange(0f32, 24., &Device::Cpu)?.reshape((1, 12, 2))?;
        let whole = Seen::new(tokens.clone(), (4, 3), None, 1)?;
        let inside = [1usize, 5, 7, 8];
        let mask = (0..12).map(|i| inside.contains(&i)).collect();
        let part = Seen::new(tokens.clone(), (4, 3), Some(mask), 1)?;
        assert_eq!(part.tokens.i(0)?.to_vec2::<f32>()?, inside.map(|i| vec![2.0 * i as f32, 2.0 * i as f32 + 1.0]));
        let (all, some) = (positions(2, &[whole], (6, 6)), positions(2, &[part], (6, 6)));
        assert_eq!(some[2..6], inside.map(|i| all[2 + i]));
        assert_eq!(some[6..], all[14..]);
        assert!(Seen::new(tokens, (4, 3), Some(vec![true; 11]), 1).is_err());
        Ok(())
    }

    /// The same as one attention with a mask, and with the opposite values for the picture.
    #[test]
    fn looks_away() -> Result<()> {
        let cpu = &Device::Cpu;
        let make = |n| Tensor::randn(0f32, 1., (1, 2, n, 4), cpu);
        // Words 0..2, the new picture 2..5, another picture 5..7, words to avoid 7..10.
        let (q, k, v) = (make(10)?, make(10)?, make(10)?);
        let parts = [(1..3, 2.5)];
        let flip = Flip { from: 7, new: 2..5, pictures: 2..7, parts: &parts };
        let ours = looked(&q, k.clone(), v.clone(), None, Some(&flip), usize::MAX)?;
        for row in 0..10 {
            let cols: Vec<u32> = match row {
                2..=4 => (0..7).chain(8..10).collect(),
                7..=9 => (2..10).collect(),
                _ => (0..7).collect(),
            };
            let cols = Tensor::new(cols, cpu)?;
            let (k, mut v) = (k.index_select(&cols, 2)?, v.index_select(&cols, 2)?);
            if (2..5).contains(&row) {
                v = Tensor::cat(&[v.narrow(2, 0, 7)?, (v.narrow(2, 7, 2)? * -2.5)?], 2)?;
            }
            let one = attention(&q.narrow(2, row, 1)?.contiguous()?, &k, &v, usize::MAX)?;
            let d = (ours.narrow(1, row, 1)? - one)?.abs()?.max_all()?.to_scalar::<f32>()?;
            assert!(d < 1e-5, "row {row}: {d}");
        }
        Ok(())
    }
}
