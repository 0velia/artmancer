//! Z-Image: picture and text go through two blocks of their own, and then together
//! through 30 more. Follows the diffusers library (Apache-2.0) at 0.43.0.

use candle_core::{DType, Device, Module, Result, Tensor, D};

use crate::dit::{looked, stressed, Flip, Stress};
use crate::fused::{self, Rope};
use crate::laps::{lap, note};
use crate::linear::{Change, Linear};
use crate::lora;
use crate::sampling::{patchify, unpatchify};
use crate::stack::{self, Stack};
use crate::weights::Weights;

const THETA: f64 = 256.0;
const EPS: f64 = 1e-5;
const WAVES: usize = 256;
/// Both picture and text are filled up to a multiple of this.
const FULL: usize = 32;
/// Latent pixels on each side of a token.
const PATCH: usize = 2;
/// Attention scores held at once. 2^28 is 1 GB in f32.
const MAX_SCORES: usize = 1 << 28;

/// Where a token is: how far on in the text, and down and to the right in the picture.
type Position = [usize; 3];

/// Normalises in f32.
#[derive(Clone)]
struct Norm(Tensor);

impl Norm {
    /// Times one plus `scale`.
    fn scaled(&self, x: &Tensor, scale: &Tensor) -> Result<Tensor> {
        fused::norm(x, &self.0, EPS, Some((scale, &scale.zeros_like()?)))
    }
}

impl Module for Norm {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        fused::norm(x, &self.0, EPS, None)
    }
}

/// A quarter of each head turns with the place in the text, and three eighths each with
/// row and column.
fn turns(head: usize, places: &[Position], device: &Device) -> Result<Rope> {
    let widths = [head / 4, head / 8 * 3, head / 8 * 3];
    let speeds: Vec<(usize, f64)> =
        widths.into_iter().enumerate().flat_map(|(axis, d)| (0..d / 2).map(move |i| (axis, THETA.powf(-((2 * i) as f64 / d as f64))))).collect();
    let angles = |f: fn(f64) -> f64| -> Result<Tensor> {
        let all: Vec<f32> = places.iter().flat_map(|p| speeds.iter().map(move |(axis, s)| f(p[*axis] as f64 * s) as f32)).collect();
        Tensor::from_vec(all, (places.len(), head / 2), device)
    };
    Rope::new(&angles(f64::cos)?, &angles(f64::sin)?, true)
}

/// Queries, keys and values: some files have one matrix for all three.
#[derive(Clone)]
enum Asking {
    Together(Linear),
    Apart([Linear; 3]),
}

#[derive(Clone)]
pub struct Block {
    /// Before and after the attention, then before and after the feed-forward part.
    norms: [Norm; 4],
    q_norm: Norm,
    k_norm: Norm,
    ask: Asking,
    out: Linear,
    gate: Linear,
    up: Linear,
    down: Linear,
    /// The text on its own does without the time.
    adjust: Option<Linear>,
}

impl Block {
    fn load(w: &mut Weights, name: &str, device: &Device) -> Result<Self> {
        let mut norm = |ours: &str, other: &str| {
            let at = [ours, other].map(|n| format!("{name}.{n}.weight")).into_iter().find(|n| w.has(n)).unwrap_or_else(|| format!("{name}.{ours}.weight"));
            Ok::<_, candle_core::Error>(Norm(w.take(&at, DType::F32)?))
        };
        let norms = [norm("attention_norm1", "")?, norm("attention_norm2", "")?, norm("ffn_norm1", "")?, norm("ffn_norm2", "")?];
        let (q_norm, k_norm) = (norm("attention.q_norm", "attention.norm_q")?, norm("attention.k_norm", "attention.norm_k")?);
        let together = w.has(&format!("{name}.attention.qkv.weight"));
        let mut l = |part: &str| linear(w, &format!("{name}.{part}"), device);
        let (ask, out) = if together {
            (Asking::Together(l("attention.qkv")?), l("attention.out")?)
        } else {
            (Asking::Apart([l("attention.to_q")?, l("attention.to_k")?, l("attention.to_v")?]), l("attention.to_out.0")?)
        };
        let (gate, down, up) = (l("feed_forward.w1")?, l("feed_forward.w2")?, l("feed_forward.w3")?);
        let adjust = format!("{name}.adaLN_modulation.0");
        let adjust = if w.has(&format!("{adjust}.weight")) { Some(whole(w, &adjust, device)?) } else { None };
        Ok(Self { norms, q_norm, k_norm, ask, out, gate, up, down, adjust })
    }

    fn layers_mut(&mut self) -> impl Iterator<Item = &mut Linear> {
        let ask: &mut [Linear] = match &mut self.ask {
            Asking::Together(l) => std::slice::from_mut(l),
            Asking::Apart(l) => l,
        };
        ask.iter_mut().chain([&mut self.out, &mut self.gate, &mut self.up, &mut self.down]).chain(&mut self.adjust)
    }

    fn add_lora(&mut self, name: &str, change: &Change, strength: f64) -> Result<()> {
        let missing = || candle_core::Error::msg(format!("this model has no {name}"));
        let layer = match (name, &mut self.ask) {
            ("qkv", Asking::Together(all)) => all,
            ("qkv", Asking::Apart(each)) => {
                for (i, l) in each.iter_mut().enumerate() {
                    l.add_lora(&change.only(i, 3)?, strength)?;
                }
                return Ok(());
            }
            ("q" | "k" | "v", ask) => {
                let i = ["q", "k", "v"].iter().position(|n| *n == name).expect("one of them");
                match ask {
                    Asking::Together(all) => return all.add_lora(&change.within(i, 3)?, strength),
                    Asking::Apart(each) => &mut each[i],
                }
            }
            ("out", _) => &mut self.out,
            ("w1", _) => &mut self.gate,
            ("w2", _) => &mut self.down,
            ("w3", _) => &mut self.up,
            ("adjust", _) => self.adjust.as_mut().ok_or_else(missing)?,
            _ => return Err(missing()),
        };
        layer.add_lora(change, strength)
    }

    /// `taken` are the rows of the keys and values, if not each of them once.
    fn attend(&self, x: &Tensor, rope: &Rope, taken: Option<&Tensor>, flip: Option<&Flip>) -> Result<Tensor> {
        let (b, n, _) = x.dims3()?;
        let head = self.q_norm.0.dim(0)?;
        let [q, k, v] = match &self.ask {
            Asking::Together(all) => {
                let all = all.forward(x)?;
                let width = all.dim(2)? / 3;
                [all.narrow(2, 0, width)?, all.narrow(2, width, width)?, all.narrow(2, 2 * width, width)?]
            }
            Asking::Apart([q, k, v]) => [q.forward(x)?, k.forward(x)?, v.forward(x)?],
        };
        lap("attention's layers")?;
        let q = fused::place(&q.contiguous()?, &self.q_norm.0, EPS, Some(rope))?;
        let k = fused::place(&k.contiguous()?, &self.k_norm.0, EPS, Some(rope))?;
        lap("positions")?;
        let v = v.reshape((b, n, (), head))?.transpose(1, 2)?;
        let y = looked(&q, k, v, taken, flip, MAX_SCORES)?;
        lap("attention")?;
        let y = self.out.forward(&y)?;
        lap("attention's layers")?;
        Ok(y)
    }

    fn feed(&self, x: &Tensor) -> Result<Tensor> {
        let y = Tensor::cat(&[self.gate.forward(x)?, self.up.forward(x)?], D::Minus1)?;
        let y = self.down.forward(&fused::silu_gated(&y)?)?;
        lap("feed-forward")?;
        Ok(y)
    }

    /// `time` is there for all but the text on its own.
    fn forward(&self, x: &Tensor, time: Option<&Tensor>, rope: &Rope, taken: Option<&Tensor>, flip: Option<&Flip>) -> Result<Tensor> {
        let [before, after, before_feed, after_feed] = &self.norms;
        let Some(adjust) = &self.adjust else {
            let x = (x + after.forward(&self.attend(&before.forward(x)?, rope, taken, flip)?)?)?;
            return &x + after_feed.forward(&self.feed(&before_feed.forward(&x)?)?)?;
        };
        let Some(time) = time else { candle_core::bail!("this block needs the time") };
        let m = adjust.forward(time)?.chunk(4, D::Minus1)?;
        let y = after.forward(&self.attend(&before.scaled(x, &m[0])?, rope, taken, flip)?)?;
        let x = fused::add(x, &y, &m[1].tanh()?)?;
        let y = before_feed.scaled(&x, &m[2])?;
        lap("norms")?;
        let y = after_feed.forward(&self.feed(&y)?)?;
        fused::add(&x, &y, &m[3].tanh()?)
    }
}

impl stack::Block for Block {
    fn to_device(&self, d: &Device) -> Result<Self> {
        let mut new = self.clone();
        for n in new.norms.iter_mut().chain([&mut new.q_norm, &mut new.k_norm]) {
            n.0 = n.0.to_device(d)?;
        }
        for l in new.layers_mut() {
            *l = l.to_device(d)?;
        }
        Ok(new)
    }

    fn size(&self) -> usize {
        self.clone().layers_mut().map(|l| l.size()).sum()
    }
}

/// The layers before and after the blocks.
#[derive(Clone)]
struct Ends {
    first: Linear,
    picture_blocks: Vec<Block>,
    /// What fills up the picture, and the text.
    fill: [Tensor; 2],
    text_norm: Norm,
    text: Linear,
    text_blocks: Vec<Block>,
    time: [Linear; 2],
    last_adjust: Linear,
    last: Linear,
}

impl Ends {
    fn layers_mut(&mut self) -> impl Iterator<Item = &mut Linear> {
        [&mut self.first, &mut self.text, &mut self.last_adjust, &mut self.last].into_iter().chain(&mut self.time)
    }

    fn to_device(&self, d: &Device) -> Result<Self> {
        let mut new = self.clone();
        for l in new.layers_mut() {
            *l = l.to_device(d)?;
        }
        for b in new.picture_blocks.iter_mut().chain(&mut new.text_blocks) {
            *b = stack::Block::to_device(b, d)?;
        }
        for t in new.fill.iter_mut().chain([&mut new.text_norm.0]) {
            *t = t.to_device(d)?;
        }
        Ok(new)
    }
}

/// On the CPU as it is, for a graphics card in 8 bits.
fn linear(w: &mut Weights, name: &str, device: &Device) -> Result<Linear> {
    let weight = format!("{name}.weight");
    if device.is_cpu() { Ok(Linear::new(w.take(&weight, DType::F32)?, None)) } else { Linear::load(w, &weight, device) }
}

/// The few layers outside the blocks stay in 16 bits: they are small, and an error in
/// the time or in the last layer reaches every pixel.
fn whole(w: &mut Weights, name: &str, device: &Device) -> Result<Linear> {
    let dtype = if device.is_cpu() { DType::F32 } else { DType::BF16 };
    let bias = Some(w.take(&format!("{name}.bias"), dtype)?);
    Ok(Linear::new(w.take(&format!("{name}.weight"), dtype)?, bias))
}

/// The text as the blocks need it, ready for every step.
pub struct Read {
    words: Tensor,
    stress: Option<Stress>,
    /// Words to stay away from, which of their tokens, and how hard.
    against: Option<(Tensor, Vec<Stress>)>,
}

impl Read {
    /// Lets the picture look at some of the tokens `weight` times, at least once.
    pub fn stress(&mut self, stress: Option<Stress>) {
        self.stress = stress;
    }

    /// Turns the picture away from some of the tokens of `other`, the more the larger their
    /// weight.
    pub fn avoid(&mut self, other: &Read, parts: &[Stress]) {
        self.against = Some((other.words.clone(), parts.to_vec()));
    }
}

/// Some files have this norm, which the model never uses.
const SPARE: &str = "norm_final.weight";

pub struct ZImage {
    device: Device,
    dtype: DType,
    /// In main memory, like the blocks.
    ends: Ends,
    /// The copy on the card, there for as long as a picture is made.
    ends_awake: Option<Ends>,
    blocks: Stack<Block>,
}

impl ZImage {
    /// All of it stays in main memory; `wake` puts the first `resident` blocks on
    /// `device`. `tell` hears how much is loaded, from 0 to 1.
    pub fn load(mut weights: Weights, resident: usize, device: &Device, mut tell: impl FnMut(f32)) -> Result<Self> {
        let w = &mut weights;
        let count = |w: &Weights, group: &str| (0..).take_while(|i| w.has(&format!("{group}.{i}.attention_norm1.weight"))).count();
        let layers = count(w, "layers");
        if layers == 0 || !w.has("cap_pad_token") {
            candle_core::bail!("this file does not hold Z-Image")
        }
        let dtype = if device.is_cpu() { DType::F32 } else { DType::BF16 };
        let mut group = |name: &str| (0..count(w, name)).map(|i| Block::load(w, &format!("{name}.{i}"), device)).collect::<Result<Vec<_>>>();
        let (picture_blocks, text_blocks) = (group("noise_refiner")?, group("context_refiner")?);
        // The official file has a name for every size of patch.
        let official = w.has("all_x_embedder.2-1.weight");
        let (first, last) = if official { ("all_x_embedder.2-1", "all_final_layer.2-1") } else { ("x_embedder", "final_layer") };
        let ends = Ends {
            first: whole(w, first, device)?,
            picture_blocks,
            fill: [w.take("x_pad_token", dtype)?, w.take("cap_pad_token", dtype)?],
            text_norm: Norm(w.take("cap_embedder.0.weight", DType::F32)?),
            text: whole(w, "cap_embedder.1", device)?,
            text_blocks,
            time: [whole(w, "t_embedder.mlp.0", device)?, whole(w, "t_embedder.mlp.2", device)?],
            last_adjust: whole(w, &format!("{last}.adaLN_modulation.1"), device)?,
            last: whole(w, &format!("{last}.linear"), device)?,
        };
        w.nothing_new(&["layers.", SPARE])?;
        let mut blocks = Vec::with_capacity(layers);
        for i in 0..layers {
            tell(i as f32 / layers as f32);
            blocks.push(Block::load(w, &format!("layers.{i}"), device)?);
            if i == 0 {
                w.nothing_new(&[SPARE])?;
            }
        }
        note(format!("reading the file {:.1} s, converting {:.1} s", w.time.reading.as_secs_f32(), w.time.converting.as_secs_f32()));
        if let Some(name) = w.unused().find(|n| *n != SPARE) {
            candle_core::bail!("the model file has parts this app does not know, such as {name}")
        }
        Ok(Self { device: device.clone(), dtype, ends, ends_awake: None, blocks: Stack::new(blocks, resident, device) })
    }

    pub fn clear_loras(&mut self) {
        self.ends_awake = None;
        let blocks = self.blocks.all_mut().iter_mut().chain(&mut self.ends.picture_blocks).chain(&mut self.ends.text_blocks);
        blocks.flat_map(Block::layers_mut).for_each(Linear::clear_loras);
        self.ends.layers_mut().for_each(Linear::clear_loras);
    }

    /// Adds one LoRA beside the weights.
    pub fn add_lora(&mut self, layers: &[lora::Layer], strength: f64) -> Result<()> {
        self.ends_awake = None;
        for l in layers {
            let change = l.change.to(&Device::Cpu, self.dtype)?;
            let missing = || candle_core::Error::msg(format!("this model has no {}", l.name));
            let ends = &mut self.ends;
            let layer = match l.name {
                "x_embedder" => &mut ends.first,
                "cap_embedder.1" => &mut ends.text,
                "t_embedder.mlp.0" => &mut ends.time[0],
                "t_embedder.mlp.2" => &mut ends.time[1],
                "final_layer.adaLN_modulation.1" => &mut ends.last_adjust,
                "final_layer.linear" => &mut ends.last,
                _ => {
                    let mut parts = l.name.splitn(3, '.');
                    let (Some(group), Some(i), Some(part)) = (parts.next(), parts.next().and_then(|i| i.parse::<usize>().ok()), parts.next()) else { return Err(missing()) };
                    let block = match group {
                        "layers" => self.blocks.all_mut().get_mut(i),
                        "noise_refiner" => ends.picture_blocks.get_mut(i),
                        "context_refiner" => ends.text_blocks.get_mut(i),
                        _ => None,
                    };
                    block.ok_or_else(missing)?.add_lora(part, &change, strength)?;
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

    fn head(&self) -> Result<usize> {
        self.ends.text_blocks.first().map_or_else(|| candle_core::bail!("this model reads no text"), |b| b.q_norm.0.dim(0))
    }

    /// `text` is (1, tokens, width) from the text encoder.
    pub fn read(&self, text: &Tensor) -> Result<Read> {
        let ends = self.ends()?;
        let x = ends.text.forward(&ends.text_norm.forward(&text.to_dtype(self.dtype)?)?)?;
        let mut x = filled(&x, &ends.fill[1])?;
        // Counted from 1, also where it is only filled up.
        let places: Vec<Position> = (1..=x.dim(1)?).map(|i| [i, 0, 0]).collect();
        let rope = turns(self.head()?, &places, &self.device)?;
        for b in &ends.text_blocks {
            x = b.forward(&x, None, &rope, None, None)?;
        }
        Ok(Read { words: x, stress: None, against: None })
    }

    /// One look at the noisy picture `x` (1, channels, rows, columns) at time `t`, from 1
    /// (all noise) to 0. The result points from the picture to the noise.
    pub fn velocity(&self, x: &Tensor, text: &Read, t: f64) -> Result<Tensor> {
        let ends = self.ends()?;
        let (_, _, h, w) = x.dims4()?;
        let (rows, cols) = (h / PATCH, w / PATCH);

        // This model counts from the noise to the picture.
        let half = WAVES / 2;
        let args = (0..half).map(|i| (1.0 - t) * 1e3 * (-(1e4f64.ln()) * i as f64 / half as f64).exp());
        let wave: Vec<f32> = args.clone().map(|a| a.cos() as f32).chain(args.map(|a| a.sin() as f32)).collect();
        let wave = Tensor::from_vec(wave, (1, 1, WAVES), &self.device)?.to_dtype(self.dtype)?;
        let [a, z] = &ends.time;
        let time = z.forward(&a.forward(&wave)?.silu()?)?;

        // Each token has its channels last.
        let c = x.dim(1)?;
        let tokens = patchify(&x.to_dtype(self.dtype)?, PATCH)?.reshape((1, rows * cols, c, PATCH * PATCH))?.transpose(2, 3)?;
        let mut picture = filled(&ends.first.forward(&tokens.contiguous()?.flatten_from(2)?)?, &ends.fill[0])?;
        let (pixels, words) = (picture.dim(1)?, text.words.dim(1)?);
        let apart = text.against.as_ref().map_or(Ok(0), |a| a.0.dim(1))?;
        let flip = text.against.as_ref().map(|a| Flip { from: pixels + words, new: 0..pixels, pictures: 0..pixels, parts: &a.1 });
        // The picture stands right after the text, and what fills it up nowhere.
        let place = (0..pixels).map(|i| if i < rows * cols { [words + 1, i / cols, i % cols] } else { [0; 3] });
        let places: Vec<Position> = place.chain((1..=words).chain(1..=apart).map(|i| [i, 0, 0])).collect();
        let rope = turns(self.head()?, &places, &self.device)?;
        let own = rope.part(0, pixels)?;
        for b in &ends.picture_blocks {
            picture = b.forward(&picture, Some(&time), &own, None, None)?;
        }
        let taken = stressed(pixels + words, pixels, text.stress.as_slice(), &self.device)?;
        let mut all = vec![&picture, &text.words];
        all.extend(text.against.iter().map(|a| &a.0));
        let y = self.blocks.run(Tensor::cat(&all, 1)?, None, |b, x| b.forward(x, Some(&time), &rope, taken.as_ref(), flip.as_ref()))?;
        let y = y.narrow(1, 0, rows * cols)?.contiguous()?;
        let y = ends.last.forward(&fused::centred_norm(&y, 1e-6, &ends.last_adjust.forward(&time.silu()?)?)?)?;
        let y = y.reshape((1, rows * cols, PATCH * PATCH, c))?.transpose(2, 3)?.contiguous()?.flatten_from(2)?;
        unpatchify(&y, PATCH, h, w)?.neg()
    }
}

/// With `more` at the end, up to a multiple of FULL.
fn filled(x: &Tensor, more: &Tensor) -> Result<Tensor> {
    let (_, n, width) = x.dims3()?;
    match n.next_multiple_of(FULL) - n {
        0 => Ok(x.clone()),
        missing => Tensor::cat(&[x, &more.reshape((1, 1, width))?.expand((1, missing, width))?.contiguous()?], 1),
    }
}
