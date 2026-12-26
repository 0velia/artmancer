//! FLUX.2 Klein, in both sizes: words and picture go through a few blocks with layers of
//! their own, and then together through the others. Pictures to edit stand beside the new
//! one. Follows the diffusers library (Apache-2.0) at 0.43.0; the names are those of the
//! official file, which ComfyUI uses, too.

use candle_core::{DType, Device, Module, Result, Tensor, D};

use crate::dit::{looked, stressed, Flip, Stress};
use crate::fused::{self, Rope};
use crate::laps::{lap, note};
use crate::linear::{Change, Linear};
use crate::lora;
use crate::stack::{self, Stack};
use crate::weights::Weights;

const THETA: f64 = 2000.0;
const EPS: f64 = 1e-6;
const WAVES: usize = 256;
/// From one picture to edit to the next, where the new one stands at 0.
const APART: usize = 10;
/// Attention scores held at once. 2^28 is 1 GB in f32.
const MAX_SCORES: usize = 1 << 28;

/// Which picture, down, to the right, and how far on in the text.
type Position = [usize; 4];

/// Each of the four has a quarter of the head.
fn turns(head: usize, places: &[Position], device: &Device) -> Result<Rope> {
    let half = head / 8;
    let speeds: Vec<f64> = (0..half).map(|i| THETA.powf(-(i as f64 / half as f64))).collect();
    let angles = |f: fn(f64) -> f64| -> Result<Tensor> {
        let all: Vec<f32> = places.iter().flat_map(|p| p.iter().flat_map(|at| speeds.iter().map(move |s| f(*at as f64 * s) as f32))).collect();
        Tensor::from_vec(all, (places.len(), head / 2), device)
    };
    Rope::new(&angles(f64::cos)?, &angles(f64::sin)?, true)
}

fn on_grid(which: usize, (rows, cols): (usize, usize)) -> impl Iterator<Item = Position> {
    (0..rows * cols).map(move |i| [which, i / cols, i % cols, 0])
}

/// (1, channels, rows, columns) as tokens.
fn flat(x: &Tensor, dtype: DType) -> Result<Tensor> {
    x.to_dtype(dtype)?.flatten_from(2)?.transpose(1, 2)?.contiguous()
}

/// Shift, scale and size of what a part of a block adds.
type Adjust = [Tensor; 3];

/// What the time says to every block.
struct Time {
    picture: [Adjust; 2],
    words: [Adjust; 2],
    single: Adjust,
}

fn adjusts<const N: usize>(all: &Tensor) -> Result<[Adjust; N]> {
    let parts = all.chunk(3 * N, D::Minus1)?;
    Ok(std::array::from_fn(|i| std::array::from_fn(|j| parts[3 * i + j].clone())))
}

fn normed(x: &Tensor, [shift, scale, _]: &Adjust) -> Result<Tensor> {
    fused::moved_norm(x, EPS, scale, shift)
}

/// The layers that picture and words each have for themselves in a double block.
#[derive(Clone)]
pub struct Side {
    ask: Linear,
    q_norm: Tensor,
    k_norm: Tensor,
    out: Linear,
    up: Linear,
    down: Linear,
}

impl Side {
    fn load(w: &mut Weights, name: &str, device: &Device) -> Result<Self> {
        let at = format!("{name}_attn");
        Ok(Self {
            ask: linear(w, &format!("{at}.qkv"), device)?,
            q_norm: gain(w, &format!("{at}.norm.query_norm"))?,
            k_norm: gain(w, &format!("{at}.norm.key_norm"))?,
            out: linear(w, &format!("{at}.proj"), device)?,
            up: linear(w, &format!("{name}_mlp.0"), device)?,
            down: linear(w, &format!("{name}_mlp.2"), device)?,
        })
    }

    fn layers_mut(&mut self) -> [&mut Linear; 4] {
        [&mut self.ask, &mut self.out, &mut self.up, &mut self.down]
    }

    fn feed(&self, x: &Tensor, m: &Adjust) -> Result<Tensor> {
        let y = normed(x, m)?;
        lap("norms")?;
        let y = self.down.forward(&fused::silu_gated(&self.up.forward(&y)?)?)?;
        lap("feed-forward")?;
        fused::add(x, &y, &m[2])
    }
}

/// Queries, keys and values, each (1, heads, tokens, head), out of rows that begin with
/// them.
fn asked(all: &Tensor, width: usize, q_norm: &Tensor, k_norm: &Tensor, rope: &Rope) -> Result<[Tensor; 3]> {
    let part = |i: usize| all.narrow(2, i * width, width)?.contiguous();
    let (n, head) = (all.dim(1)?, q_norm.dim(0)?);
    let q = fused::place(&part(0)?, q_norm, EPS, Some(rope))?;
    let k = fused::place(&part(1)?, k_norm, EPS, Some(rope))?;
    let v = part(2)?.reshape((1, n, (), head))?.transpose(1, 2)?;
    lap("positions")?;
    Ok([q, k, v])
}

#[derive(Clone)]
pub enum Block {
    /// The picture's side, then that of the words.
    Double(Box<[Side; 2]>),
    Single { ask: Linear, q_norm: Tensor, k_norm: Tensor, out: Linear },
}

impl Block {
    fn layers_mut(&mut self) -> Vec<&mut Linear> {
        match self {
            Block::Double(sides) => sides.iter_mut().flat_map(|s| s.layers_mut()).collect(),
            Block::Single { ask, out, .. } => vec![ask, out],
        }
    }

    fn norms_mut(&mut self) -> Vec<&mut Tensor> {
        match self {
            Block::Double(sides) => sides.iter_mut().flat_map(|s| [&mut s.q_norm, &mut s.k_norm]).collect(),
            Block::Single { q_norm, k_norm, .. } => vec![q_norm, k_norm],
        }
    }

    fn add_lora(&mut self, name: &str, change: &Change, strength: f64) -> Result<()> {
        let missing = || candle_core::Error::msg(format!("this model has no {name}"));
        let layer = match self {
            Block::Single { ask, out, .. } => match name {
                "linear1" => ask,
                "linear2" => out,
                _ => return Err(missing()),
            },
            Block::Double(sides) => {
                let (side, part) = name.split_once('_').ok_or_else(missing)?;
                let side = &mut sides[if side == "img" { 0 } else { 1 }];
                match part {
                    "attn.qkv" => &mut side.ask,
                    "attn.proj" => &mut side.out,
                    "mlp.0" => &mut side.up,
                    "mlp.2" => &mut side.down,
                    // Some trainers have a layer for each.
                    _ => {
                        let i = ["attn.q", "attn.k", "attn.v"].iter().position(|n| *n == part).ok_or_else(missing)?;
                        return side.ask.add_lora(&change.within(i, 3)?, strength);
                    }
                }
            }
        };
        layer.add_lora(change, strength)
    }

    /// `x` has the words first, then the pictures, then the words to stay away from. `ropes`
    /// are for these three, and all. `taken` are the rows of the keys and values, if not each
    /// of them once.
    fn forward(&self, x: &Tensor, time: &Time, ropes: &[Rope; 4], taken: Option<&Tensor>, flip: Option<&Flip>) -> Result<Tensor> {
        let (_, n, width) = x.dims3()?;
        match self {
            Block::Double(sides) => {
                let [picture, words] = &**sides;
                let (count, end) = (ropes[0].len()?, flip.map_or(n, |f| f.from));
                let mut parts = vec![(words, &time.words, 0, count, &ropes[0]), (picture, &time.picture, count, end - count, &ropes[1])];
                if end < n {
                    parts.push((words, &time.words, end, n - end, &ropes[2]));
                }
                let (mut xs, mut all) = (Vec::with_capacity(3), Vec::with_capacity(3));
                for &(side, m, from, long, rope) in &parts {
                    let x = x.narrow(1, from, long)?.contiguous()?;
                    let y = side.ask.forward(&normed(&x, &m[0])?)?;
                    lap("attention's layers")?;
                    all.push(asked(&y, width, &side.q_norm, &side.k_norm, rope)?);
                    xs.push(x);
                }
                let both = |i: usize| Tensor::cat(&all.iter().map(|a: &[Tensor; 3]| &a[i]).collect::<Vec<_>>(), 2);
                let y = looked(&both(0)?, both(1)?, both(2)?, taken, flip, MAX_SCORES)?;
                drop(all);
                lap("attention")?;
                let mut done = Vec::with_capacity(3);
                for ((side, m, from, long, _), x) in parts.into_iter().zip(xs) {
                    let y = side.out.forward(&y.narrow(1, from, long)?.contiguous()?)?;
                    let x = fused::add(&x, &y, &m[0][2])?;
                    done.push(side.feed(&x, &m[1])?);
                }
                Tensor::cat(&done, 1)
            }
            Block::Single { ask, q_norm, k_norm, out } => {
                let y = ask.forward(&normed(x, &time.single)?)?;
                lap("attention's layers")?;
                let [q, k, v] = asked(&y, width, q_norm, k_norm, &ropes[3])?;
                let fed = fused::silu_gated(&y.narrow(2, 3 * width, y.dim(2)? - 3 * width)?.contiguous()?)?;
                drop(y);
                lap("feed-forward")?;
                let y = looked(&q, k, v, taken, flip, MAX_SCORES)?;
                lap("attention")?;
                let y = out.forward(&Tensor::cat(&[y, fed], 2)?)?;
                lap("attention's layers")?;
                fused::add(x, &y, &time.single[2])
            }
        }
    }
}

impl stack::Block for Block {
    fn to_device(&self, d: &Device) -> Result<Self> {
        let mut new = self.clone();
        for n in new.norms_mut() {
            *n = n.to_device(d)?;
        }
        for l in new.layers_mut() {
            *l = l.to_device(d)?;
        }
        Ok(new)
    }

    fn size(&self) -> usize {
        self.clone().layers_mut().iter().map(|l| l.size()).sum()
    }
}

/// The layers before and after the blocks.
#[derive(Clone)]
struct Ends {
    first: Linear,
    text: Linear,
    time: [Linear; 2],
    /// For the picture, the words, and the single blocks.
    adjust: [Linear; 3],
    last_adjust: Linear,
    last: Linear,
}

impl Ends {
    fn layers_mut(&mut self) -> impl Iterator<Item = &mut Linear> {
        [&mut self.first, &mut self.text, &mut self.last_adjust, &mut self.last].into_iter().chain(&mut self.time).chain(&mut self.adjust)
    }

    fn to_device(&self, d: &Device) -> Result<Self> {
        let mut new = self.clone();
        for l in new.layers_mut() {
            *l = l.to_device(d)?;
        }
        Ok(new)
    }
}

fn gain(w: &mut Weights, name: &str) -> Result<Tensor> {
    let scale = format!("{name}.scale");
    let at = if w.has(&scale) { scale } else { format!("{name}.weight") };
    w.take(&at, DType::F32)
}

/// On the CPU as it is, for a graphics card in 8 bits.
fn linear(w: &mut Weights, name: &str, device: &Device) -> Result<Linear> {
    let weight = format!("{name}.weight");
    if device.is_cpu() { Ok(Linear::new(w.take(&weight, DType::F32)?, None)) } else { Linear::load(w, &weight, device) }
}

/// The few layers outside the blocks stay in 16 bits.
fn whole(w: &mut Weights, name: &str, device: &Device) -> Result<Linear> {
    let dtype = if device.is_cpu() { DType::F32 } else { DType::BF16 };
    Ok(Linear::new(w.take(&format!("{name}.weight"), dtype)?, None))
}

/// Everything that stays the same in all steps.
pub struct Read {
    words: Tensor,
    /// The pictures to edit, as tokens.
    seen: Vec<Tensor>,
    places: Vec<Position>,
    stress: Option<Stress>,
    /// Words to stay away from, which of their tokens, and how hard.
    against: Option<(Tensor, Vec<Stress>)>,
}

impl Read {
    /// Lets the picture look at some of the words `weight` times, at least once.
    pub fn stress(&mut self, stress: Option<Stress>) {
        self.stress = stress;
    }

    /// Turns the picture away from some of the tokens of `other`, the more the larger their
    /// weight.
    pub fn avoid(&mut self, other: &Read, parts: &[Stress]) {
        self.against = Some((other.words.clone(), parts.to_vec()));
    }
}

pub struct Klein {
    device: Device,
    dtype: DType,
    /// In main memory, like the blocks.
    ends: Ends,
    /// The copy on the card, there for as long as a picture is made.
    ends_awake: Option<Ends>,
    blocks: Stack<Block>,
    head: usize,
    text_width: usize,
}

impl Klein {
    /// All of it stays in main memory; `wake` puts the first `resident` blocks on
    /// `device`. `tell` hears how much is loaded, from 0 to 1.
    pub fn load(mut weights: Weights, resident: usize, device: &Device, mut tell: impl FnMut(f32)) -> Result<Self> {
        let w = &mut weights;
        let count = |group: &str, layer: &str| (0..).take_while(|i| w.has(&format!("{group}.{i}.{layer}.weight"))).count();
        let (doubles, singles) = (count("double_blocks", "img_attn.qkv"), count("single_blocks", "linear1"));
        if doubles == 0 || singles == 0 || !w.has("double_stream_modulation_img.lin.weight") || w.has("guidance_in.in_layer.weight") {
            candle_core::bail!("this file does not hold FLUX.2 Klein")
        }
        let mut l = |name: &str| whole(w, name, device);
        let ends = Ends {
            first: l("img_in")?,
            text: l("txt_in")?,
            time: [l("time_in.in_layer")?, l("time_in.out_layer")?],
            adjust: [l("double_stream_modulation_img.lin")?, l("double_stream_modulation_txt.lin")?, l("single_stream_modulation.lin")?],
            last_adjust: l("final_layer.adaLN_modulation.1")?,
            last: l("final_layer.linear")?,
        };
        w.nothing_new(&["double_blocks.", "single_blocks."])?;
        let mut blocks = Vec::with_capacity(doubles + singles);
        for i in 0..doubles + singles {
            tell(i as f32 / (doubles + singles) as f32);
            blocks.push(if i < doubles {
                let mut side = |name: &str| Side::load(w, &format!("double_blocks.{i}.{name}"), device);
                Block::Double(Box::new([side("img")?, side("txt")?]))
            } else {
                let at = format!("single_blocks.{}", i - doubles);
                Block::Single {
                    ask: linear(w, &format!("{at}.linear1"), device)?,
                    q_norm: gain(w, &format!("{at}.norm.query_norm"))?,
                    k_norm: gain(w, &format!("{at}.norm.key_norm"))?,
                    out: linear(w, &format!("{at}.linear2"), device)?,
                }
            });
            if i == 0 {
                w.nothing_new(&["single_blocks."])?;
            } else if i == doubles {
                w.nothing_new(&[])?;
            }
        }
        note(format!("reading the file {:.1} s, converting {:.1} s", w.time.reading.as_secs_f32(), w.time.converting.as_secs_f32()));
        let text_width = w.shape("txt_in.weight").and_then(|s| s.get(1).copied()).unwrap_or(0);
        if let Some(name) = w.unused().next() {
            candle_core::bail!("the model file has parts this app does not know, such as {name}")
        }
        let head = match &blocks[0] {
            Block::Double(sides) => sides[0].q_norm.dim(0)?,
            Block::Single { q_norm, .. } => q_norm.dim(0)?,
        };
        let dtype = if device.is_cpu() { DType::F32 } else { DType::BF16 };
        Ok(Self { device: device.clone(), dtype, ends, ends_awake: None, blocks: Stack::new(blocks, resident, device), head, text_width })
    }

    pub fn clear_loras(&mut self) {
        self.ends_awake = None;
        self.blocks.all_mut().iter_mut().flat_map(Block::layers_mut).for_each(Linear::clear_loras);
        self.ends.layers_mut().for_each(Linear::clear_loras);
    }

    /// Adds one LoRA beside the weights.
    pub fn add_lora(&mut self, layers: &[lora::Layer], strength: f64) -> Result<()> {
        self.ends_awake = None;
        let doubles = self.blocks.all_mut().iter().filter(|b| matches!(b, Block::Double(_))).count();
        for l in layers {
            let change = l.change.to(&Device::Cpu, self.dtype)?;
            let missing = || candle_core::Error::msg(format!("this model has no {}", l.name));
            let ends = &mut self.ends;
            let layer = match l.name {
                "img_in" => &mut ends.first,
                "txt_in" => &mut ends.text,
                "time_in.in_layer" => &mut ends.time[0],
                "time_in.out_layer" => &mut ends.time[1],
                "double_stream_modulation_img.lin" => &mut ends.adjust[0],
                "double_stream_modulation_txt.lin" => &mut ends.adjust[1],
                "single_stream_modulation.lin" => &mut ends.adjust[2],
                "final_layer.adaLN_modulation.1" => &mut ends.last_adjust,
                "final_layer.linear" => &mut ends.last,
                _ => {
                    let mut parts = l.name.splitn(3, '.');
                    let (Some(group), Some(i), Some(part)) = (parts.next(), parts.next().and_then(|i| i.parse::<usize>().ok()), parts.next()) else { return Err(missing()) };
                    let i = match group {
                        "double_blocks" if i < doubles => i,
                        "single_blocks" => doubles + i,
                        _ => return Err(missing()),
                    };
                    self.blocks.all_mut().get_mut(i).ok_or_else(missing)?.add_lora(part, &change, strength)?;
                    continue;
                }
            };
            layer.add_lora(&change, strength)?;
        }
        Ok(())
    }

    pub fn blocks(&mut self) -> &mut Stack<Block> {
        &mut self.blocks
    }

    /// How wide the text has to be.
    pub fn text_width(&self) -> usize {
        self.text_width
    }

    /// Brings what every picture needs, before anyone counts the memory for blocks.
    pub fn wake_ends(&mut self) -> Result<()> {
        if self.ends_awake.is_none() {
            self.ends_awake = Some(self.ends.to_device(&self.device)?);
        }
        Ok(())
    }

    /// Fills the card before a picture.
    pub fn wake(&mut self) -> Result<()> {
        self.wake_ends()?;
        self.blocks.wake()
    }

    /// Leaves the card to others.
    pub fn sleep(&mut self) -> Result<()> {
        self.blocks.sleep();
        self.ends_awake = None;
        self.device.synchronize()
    }

    fn ends(&self) -> Result<Ends> {
        self.ends_awake.clone().map_or_else(|| self.ends.to_device(&self.device), Ok)
    }

    /// `text` is (1, tokens, width) from the text encoder, and each picture to edit a
    /// latent (1, channels, rows, columns).
    pub fn read(&self, text: &Tensor, edited: &[Tensor]) -> Result<Read> {
        let ends = self.ends()?;
        let words = ends.text.forward(&text.to_dtype(self.dtype)?.contiguous()?)?;
        let mut places: Vec<Position> = (0..words.dim(1)?).map(|i| [0, 0, 0, i]).collect();
        let mut seen = Vec::with_capacity(edited.len());
        for (i, latent) in edited.iter().enumerate() {
            let (_, _, rows, cols) = latent.dims4()?;
            seen.push(ends.first.forward(&flat(latent, self.dtype)?)?);
            places.extend(on_grid(APART * (i + 1), (rows, cols)));
        }
        Ok(Read { words, seen, places, stress: None, against: None })
    }

    fn time(&self, ends: &Ends, t: f64) -> Result<(Time, Tensor)> {
        let half = WAVES / 2;
        let args = (0..half).map(|i| t * 1e3 * (-(1e4f64.ln()) * i as f64 / half as f64).exp());
        let wave: Vec<f32> = args.clone().map(|a| a.cos() as f32).chain(args.map(|a| a.sin() as f32)).collect();
        let wave = Tensor::from_vec(wave, (1, 1, WAVES), &self.device)?.to_dtype(self.dtype)?;
        let time = ends.time[1].forward(&ends.time[0].forward(&wave)?.silu()?)?.silu()?;
        let [picture, words, single] = &ends.adjust;
        let [single] = adjusts::<1>(&single.forward(&time)?)?;
        Ok((Time { picture: adjusts(&picture.forward(&time)?)?, words: adjusts(&words.forward(&time)?)?, single }, ends.last_adjust.forward(&time)?))
    }

    /// One look at the noisy picture `x` (1, channels, rows, columns) at time `t`, from 1
    /// (all noise) to 0. The result points from the picture to the noise.
    pub fn velocity(&self, x: &Tensor, read: &Read, t: f64) -> Result<Tensor> {
        let ends = self.ends()?;
        let (_, channels, rows, cols) = x.dims4()?;
        let (time, last) = self.time(&ends, t)?;
        let (words, new) = (read.words.dim(1)?, rows * cols);
        let new_one = ends.first.forward(&flat(x, self.dtype)?)?;
        let y = Tensor::cat(&[&read.words, &new_one].into_iter().chain(&read.seen).chain(read.against.iter().map(|a| &a.0)).collect::<Vec<_>>(), 1)?;
        let mut places: Vec<Position> = read.places[..words].iter().copied().chain(on_grid(0, (rows, cols))).chain(read.places[words..].iter().copied()).collect();
        let end = places.len();
        let apart = read.against.as_ref().map_or(Ok(0), |a| a.0.dim(1))?;
        places.extend((0..apart).map(|i| [0, 0, 0, i]));
        let flip = read.against.as_ref().map(|a| Flip { from: end, new: words..words + new, pictures: words..end, parts: &a.1 });
        let all = turns(self.head, &places, &self.device)?;
        let ropes = [all.part(0, words)?, all.part(words, end - words)?, all.part(end, apart)?, all];
        let taken = stressed(end, 0, read.stress.as_ref(), &self.device)?;
        let y = self.blocks.run(y, None, |b, x| b.forward(x, &time, &ropes, taken.as_ref(), flip.as_ref()))?;
        let y = y.narrow(1, words, new)?.contiguous()?;
        let m = last.chunk(2, D::Minus1)?;
        let y = ends.last.forward(&fused::moved_norm(&y, EPS, &m[1], &m[0])?)?;
        y.transpose(1, 2)?.contiguous()?.reshape((1, channels, rows, cols))
    }
}
