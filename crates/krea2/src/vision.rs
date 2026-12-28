//! The eyes of Qwen3-VL and Qwen3.5: a picture becomes tokens that stand among the words of a
//! prompt. Some layers on the way pass on what they see too, for the first layers
//! of the text model.

use std::f64::consts::PI;

use candle_core::{DType, Device, Module, Result, Tensor, D};

use crate::attention::attention;
use crate::linear::Linear;
use crate::text::Position;
use crate::weights::Weights;

#[derive(Clone, Debug)]
pub struct Config {
    pub heads: usize,
    /// Pixels along the side of a patch.
    pub patch: usize,
    /// Layers, counted from 0, whose view also goes to the text model.
    pub deep: Vec<usize>,
}

impl Config {
    pub fn qwen3_vl_4b() -> Self {
        Self { heads: 16, patch: 16, deep: vec![5, 11, 17] }
    }

    pub fn qwen3_vl_8b() -> Self {
        Self { heads: 16, patch: 16, deep: vec![8, 16, 24] }
    }

    pub fn qwen35() -> Self {
        Self { heads: 16, patch: 16, deep: vec![] }
    }

    /// Both sides of a picture must be a multiple of this.
    pub fn step(&self) -> usize {
        2 * self.patch
    }
}

/// Attention scores held at once.
const MAX_SCORES: usize = 1 << 27;

/// What the model sees in a picture.
pub struct Sight {
    /// (tokens, width of the text model)
    pub(crate) tokens: Tensor,
    /// The same shape, one for each of its first layers.
    pub(crate) deep: Vec<Tensor>,
    /// Rows and columns of tokens.
    pub(crate) grid: (usize, usize),
}

impl Sight {
    pub fn tokens(&self) -> &Tensor {
        &self.tokens
    }

    pub fn deep(&self) -> &[Tensor] {
        &self.deep
    }
}

/// Where all `count` tokens are, with pictures from the given ones on. The words after a
/// picture go on from its longer side.
pub(crate) fn positions(pictures: &[(&Sight, usize)], count: usize) -> Vec<Position> {
    let mut all: Vec<Position> = Vec::with_capacity(count);
    let mut next = 0;
    let words = |all: &mut Vec<Position>, until: usize, next: &mut usize| {
        while all.len() < until {
            all.push([*next; 3]);
            *next += 1;
        }
    };
    for (sight, at) in pictures {
        words(&mut all, *at, &mut next);
        let (rows, cols) = sight.grid;
        all.extend((0..rows * cols).map(|i| [next, next + i / cols, next + i % cols]));
        next += rows.max(cols);
    }
    words(&mut all, count, &mut next);
    all
}

struct LayerNorm {
    scale: Tensor,
    shift: Tensor,
}

impl LayerNorm {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let x = x.broadcast_sub(&x.mean_keepdim(D::Minus1)?)?;
        let size = (x.sqr()?.mean_keepdim(D::Minus1)? + 1e-6)?.sqrt()?;
        x.broadcast_div(&size)?.broadcast_mul(&self.scale)?.broadcast_add(&self.shift)
    }
}

struct Block {
    norm1: LayerNorm,
    qkv: Linear,
    proj: Linear,
    norm2: LayerNorm,
    up: Linear,
    down: Linear,
}

/// Four neighbouring patches become one token.
struct Merger {
    norm: LayerNorm,
    /// Whether the four are joined before the norm.
    joined_first: bool,
    a: Linear,
    b: Linear,
}

impl Merger {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (_, n, width) = x.dims3()?;
        let join = |x: &Tensor| x.reshape((1, n / 4, 4 * width));
        let x = if self.joined_first { self.norm.forward(&join(x)?)? } else { join(&self.norm.forward(x)?)? };
        self.b.forward(&self.a.forward(&x)?.gelu_erf()?)?.squeeze(0)
    }
}

/// Works in f32: it is small, and gone before the text model needs the room.
pub struct Eyes {
    cfg: Config,
    /// A patch of (3 colours, side, side) to the model's width.
    first: Linear,
    /// Learned for a square of places.
    places: Tensor,
    blocks: Vec<Block>,
    merger: Merger,
    deep: Vec<Merger>,
    device: Device,
}

/// Where the names of this part start, in files that have it.
fn root(w: &Weights) -> Option<&'static str> {
    ["model.visual", "visual"].into_iter().find(|r| w.has(&format!("{r}.patch_embed.proj.weight")))
}

impl Eyes {
    pub fn load(cfg: Config, w: &mut Weights, device: &Device) -> Result<Self> {
        let Some(root) = root(w) else {
            candle_core::bail!("the text model cannot see images, because that part is missing from its file. Choose another one, or remove the image")
        };
        let mut get = |name: String| w.take(&format!("{root}.{name}"), DType::F32)?.to_device(device);
        let weight = get("patch_embed.proj.weight".into())?;
        // It is made for video, and gets the same picture as two frames.
        let weight = weight.sum(2)?.flatten_from(1)?;
        let first = Linear::new(weight, Some(get("patch_embed.proj.bias".into())?));
        let places = get("pos_embed.weight".into())?;
        let mut count = 0;
        while w.has(&format!("{root}.blocks.{count}.norm1.weight")) {
            count += 1;
        }
        let mut get = |name: String| w.take(&format!("{root}.{name}"), DType::F32)?.to_device(device);
        let mut blocks = Vec::with_capacity(count);
        crate::laps::progress("Loading the image reader", 0, count);
        for i in 0..count {
            let mut part = |name: &str| Ok::<_, candle_core::Error>((get(format!("blocks.{i}.{name}.weight"))?, get(format!("blocks.{i}.{name}.bias"))?));
            let mut linear = |name: &str| part(name).map(|(w, b)| Linear::new(w, Some(b)));
            let (qkv, proj, up, down) = (linear("attn.qkv")?, linear("attn.proj")?, linear("mlp.linear_fc1")?, linear("mlp.linear_fc2")?);
            let mut norm = |name: &str| part(name).map(|(scale, shift)| LayerNorm { scale, shift });
            blocks.push(Block { norm1: norm("norm1")?, qkv, proj, norm2: norm("norm2")?, up, down });
            crate::laps::progress("Loading the image reader", i + 1, count);
        }
        let mut merger = |name: String, joined_first| -> Result<Merger> {
            let mut part = |p: &str| Ok::<_, candle_core::Error>((get(format!("{name}.{p}.weight"))?, get(format!("{name}.{p}.bias"))?));
            let ((scale, shift), a, b) = (part("norm")?, part("linear_fc1")?, part("linear_fc2")?);
            Ok(Merger { norm: LayerNorm { scale, shift }, joined_first, a: Linear::new(a.0, Some(a.1)), b: Linear::new(b.0, Some(b.1)) })
        };
        let deep = (0..cfg.deep.len()).map(|i| merger(format!("deepstack_merger_list.{i}"), true)).collect::<Result<_>>()?;
        let merger = merger("merger".into(), false)?;
        Ok(Self { cfg, first, places, blocks, merger, deep, device: device.clone() })
    }

    /// `picture` is (3, height, width) from -1 to 1. Both sides are a multiple of
    /// `Config::step`.
    pub fn look(&self, picture: &Tensor) -> Result<Sight> {
        let (c, h, w) = picture.dims3()?;
        let (p, step) = (self.cfg.patch, self.cfg.step());
        if h % step != 0 || w % step != 0 {
            candle_core::bail!("a picture of {w} x {h} cannot be cut into squares of {step}")
        }
        let (rows, cols) = (h / p, w / p);
        // Patches in groups of 2 x 2, which become one token in the end.
        let x = picture.to_device(&self.device)?.reshape(vec![c, rows / 2, 2, p, cols / 2, 2, p])?;
        let x = x.permute(vec![1, 4, 2, 5, 0, 3, 6])?.contiguous()?.reshape((1, rows * cols, c * p * p))?;
        let order: Vec<(usize, usize)> = (0..rows * cols)
            .map(|i| {
                let (group, inside) = (i / 4, i % 4);
                (group / (cols / 2) * 2 + inside / 2, group % (cols / 2) * 2 + inside % 2)
            })
            .collect();
        let mut x = (self.first.forward(&x)? + self.places(&order, rows, cols)?)?;

        let width = x.dim(2)?;
        let head = width / self.cfg.heads;
        let quarter = head / 4;
        let angle = |at: usize, i: usize| at as f64 / 1e4f64.powf(i as f64 / quarter as f64);
        let angles: Vec<f64> = order.iter().flat_map(|&(y, x)| (0..head / 2).map(move |i| if i < quarter { angle(y, i) } else { angle(x, i - quarter) })).collect();
        let table = |f: fn(f64) -> f64| Tensor::from_vec(angles.iter().map(|a| f(a % (2.0 * PI)) as f32).collect::<Vec<_>>(), (order.len(), head / 2), &self.device);
        let (cos, sin) = (table(f64::cos)?, table(f64::sin)?);
        let turn = |x: &Tensor| -> Result<Tensor> {
            let (a, b) = (x.narrow(3, 0, head / 2)?, x.narrow(3, head / 2, head / 2)?);
            Tensor::cat(&[(a.broadcast_mul(&cos)? - b.broadcast_mul(&sin)?)?, (b.broadcast_mul(&cos)? + a.broadcast_mul(&sin)?)?], 3)
        };
        let mut deep = Vec::with_capacity(self.deep.len());
        crate::laps::progress("Looking at a reference image", 0, self.blocks.len());
        for (i, block) in self.blocks.iter().enumerate() {
            let qkv = block.qkv.forward(&block.norm1.forward(&x)?)?.reshape((1, order.len(), 3, self.cfg.heads, head))?;
            let part = |i: usize| qkv.narrow(2, i, 1)?.squeeze(2)?.transpose(1, 2)?.contiguous();
            let y = attention(&turn(&part(0)?)?, &turn(&part(1)?)?, &part(2)?, MAX_SCORES)?;
            x = (x + block.proj.forward(&y)?)?;
            x = (&x + block.down.forward(&block.up.forward(&block.norm2.forward(&x)?)?.gelu()?)?)?;
            if let Some(n) = self.cfg.deep.iter().position(|d| *d == i) {
                deep.push(self.deep[n].forward(&x)?);
            }
            crate::laps::progress("Looking at a reference image", i + 1, self.blocks.len());
        }
        Ok(Sight { tokens: self.merger.forward(&x)?, deep, grid: (rows / 2, cols / 2) })
    }

    /// The learned places, stretched over the picture from edge to edge.
    fn places(&self, order: &[(usize, usize)], rows: usize, cols: usize) -> Result<Tensor> {
        let (count, width) = self.places.dims2()?;
        let side = (count as f64).sqrt().round() as usize;
        let mut sum = Tensor::zeros((1, order.len(), width), DType::F32, &self.device)?;
        let at = |i: usize, n: usize| if n > 1 { i as f64 * (side - 1) as f64 / (n - 1) as f64 } else { 0.0 };
        for (down, right) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
            let (mut which, mut share) = (Vec::with_capacity(order.len()), Vec::with_capacity(order.len()));
            for &(y, x) in order {
                let (y, x) = (at(y, rows), at(x, cols));
                let corner = |v: f64, next: usize| ((v as usize + next).min(side - 1), if next == 0 { 1.0 - v.fract() } else { v.fract() });
                let ((row, a), (col, b)) = (corner(y, down), corner(x, right));
                which.push((row * side + col) as u32);
                share.push((a * b) as f32);
            }
            let share = Tensor::from_vec(share, (order.len(), 1), &self.device)?;
            sum = (sum + self.places.index_select(&Tensor::new(which, &self.device)?, 0)?.broadcast_mul(&share)?.unsqueeze(0)?)?;
        }
        Ok(sum)
    }
}
