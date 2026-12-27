//! MOSS-Image: one stream of picture and text tokens through 42 blocks. Ported from
//! https://github.com/OpenMOSS/MOSS-Image (Apache-2.0) at a8b4ca1.

use candle_core::{DType, Device, Module, Result, Tensor, D};

use crate::dit::{looked, stressed, Flip, Stress};
use crate::fused::{self, Rope};
use crate::laps::{lap, note};
use crate::linear::{Change, Linear};
use crate::lora;
use crate::stack::{self, Stack};
use crate::weights::Weights;

/// Layers that the text goes through before it meets the picture.
const TEXT_BLOCKS: usize = 2;
const THETA: f32 = 1e4;
/// Below the root, so that nothing is divided by zero.
const EPS: f64 = 1e-6;
const WAVES: usize = 256;
/// Attention scores held at once. 2^28 is 1 GB in f32.
const MAX_SCORES: usize = 1 << 28;

/// Normalises in f32.
#[derive(Clone)]
struct Norm(Tensor);

impl Norm {
    fn load(w: &mut Weights, name: &str) -> Result<Self> {
        Ok(Self(w.take(&format!("{name}.weight"), DType::F32)?))
    }
}

impl Norm {
    /// With `(shift, scale)`, times one plus the scale, plus the shift.
    fn adjusted(&self, x: &Tensor, shift: &Tensor, scale: &Tensor) -> Result<Tensor> {
        fused::norm(x, &self.0, EPS, Some((scale, shift)))
    }
}

impl Module for Norm {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        fused::norm(x, &self.0, EPS, None)
    }
}

/// The picture first, then the text, then `more` text of its own. Four coordinates take turns of `head / 8` speeds
/// each: one that is never used, the place in the text (the picture stands at its
/// end), and row and column from the picture's middle.
fn places(head: usize, (rows, cols): (usize, usize), text: usize, more: usize, device: &Device) -> Result<Rope> {
    let speeds: Vec<f32> = (0..head / 8).map(|i| 1.0 / THETA.powf(i as f32 / (head / 8) as f32)).collect();
    let middle = |n: usize| (n as f32 - 1.0) / 2.0;
    let picture = (0..rows * cols).map(|i| [0.0, text as f32, (i / cols) as f32 - middle(rows), (i % cols) as f32 - middle(cols)]);
    let angles: Vec<f32> = picture.chain((0..text).chain(0..more).map(|i| [0.0, i as f32, 0.0, 0.0])).flat_map(|p| p.map(|v| speeds.iter().map(move |s| v * s))).flatten().collect();
    let angles = Tensor::from_vec(angles, (rows * cols + text + more, head / 2), device)?;
    Rope::new(&angles.cos()?, &angles.sin()?, false)
}

/// Queries, keys and values: some files have one matrix for all three.
#[derive(Clone)]
enum Asking {
    Together(Linear),
    Apart([Linear; 3]),
}

/// The attention and feed-forward parts, the same for text alone and for both.
#[derive(Clone)]
pub struct Block {
    norm1: Norm,
    norm2: Norm,
    q_norm: Norm,
    k_norm: Norm,
    ask: Asking,
    out: Linear,
    /// Up and gate in one, or up and gate.
    up: Vec<Linear>,
    down: Linear,
}

impl Block {
    fn load(w: &mut Weights, name: &str, both: bool, device: &Device) -> Result<Self> {
        let norm = |w: &mut Weights, part: &str| Norm::load(w, &format!("{name}.{part}"));
        let (norm1, norm2, q_norm, k_norm) = (norm(w, "norm1")?, norm(w, "norm2")?, norm(w, "q_norm")?, norm(w, "k_norm")?);
        let together = w.has(&format!("{name}.proj.qkv.weight"));
        let mut l = |part: &str| linear(w, &format!("{name}.{part}"), device);
        let (ask, out, up, down) = if both {
            let ask = if together { Asking::Together(l("proj.qkv")?) } else { Asking::Apart([l("proj.q")?, l("proj.k")?, l("proj.v")?]) };
            (ask, l("proj.o")?, vec![l("proj.ffn_up_gate")?], l("proj.ffn_down")?)
        } else {
            (Asking::Together(l("qkv")?), l("proj")?, vec![l("ffn_up")?, l("ffn_gate")?], l("ffn_down")?)
        };
        Ok(Self { norm1, norm2, q_norm, k_norm, ask, out, up, down })
    }

    fn layers_mut(&mut self) -> impl Iterator<Item = &mut Linear> {
        let ask: &mut [Linear] = match &mut self.ask {
            Asking::Together(l) => std::slice::from_mut(l),
            Asking::Apart(l) => l,
        };
        ask.iter_mut().chain(&mut self.up).chain([&mut self.out, &mut self.down])
    }

    fn add_lora(&mut self, name: &str, change: &Change, strength: f64) -> Result<()> {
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
            ("o" | "proj", _) => &mut self.out,
            ("ffn_up_gate" | "ffn_up", _) => &mut self.up[0],
            ("ffn_gate", _) => &mut self.up[1],
            ("ffn_down", _) => &mut self.down,
            _ => candle_core::bail!("this model has no {name}"),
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
        let y = match &self.up[..] {
            [both] => both.forward(x)?,
            both => Tensor::cat(&[both[0].forward(x)?, both[1].forward(x)?], 2)?,
        };
        let y = fused::gated(&y)?;
        let y = self.down.forward(&y)?;
        lap("feed-forward")?;
        Ok(y)
    }

    /// For the text on its own.
    fn plain(&self, x: &Tensor, rope: &Rope) -> Result<Tensor> {
        let x = (x + self.attend(&self.norm1.forward(x)?, rope, None, None)?)?;
        &x + self.feed(&self.norm2.forward(&x)?)?
    }

    /// `m` is shift, scale and size of the attention, then of the feed-forward part.
    fn forward(&self, x: &Tensor, m: &[Tensor], rope: &Rope, taken: Option<&Tensor>, flip: Option<&Flip>) -> Result<Tensor> {
        let y = self.attend(&self.norm1.adjusted(x, &m[0], &m[1])?, rope, taken, flip)?;
        let x = fused::add(x, &y, &m[2])?;
        let y = self.norm2.adjusted(&x, &m[3], &m[4])?;
        lap("norms")?;
        fused::add(&x, &self.feed(&y)?, &m[5])
    }
}

impl stack::Block for Block {
    fn to_device(&self, d: &Device) -> Result<Self> {
        let mut new = self.clone();
        for n in [&mut new.norm1, &mut new.norm2, &mut new.q_norm, &mut new.k_norm] {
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
    text: Linear,
    text_blocks: Vec<Block>,
    time: [Linear; 2],
    adjust: Linear,
    last_adjust: Linear,
    last_norm: Norm,
    last: Linear,
}

impl Ends {
    fn layers_mut(&mut self) -> impl Iterator<Item = &mut Linear> {
        [&mut self.first, &mut self.text, &mut self.adjust, &mut self.last_adjust, &mut self.last].into_iter().chain(&mut self.time)
    }

    fn to_device(&self, d: &Device) -> Result<Self> {
        let mut new = self.clone();
        for l in new.layers_mut() {
            *l = l.to_device(d)?;
        }
        for b in &mut new.text_blocks {
            *b = stack::Block::to_device(b, d)?;
        }
        new.last_norm.0 = new.last_norm.0.to_device(d)?;
        Ok(new)
    }
}

/// On the CPU as it is, for a graphics card in 8 bits.
fn linear(w: &mut Weights, name: &str, device: &Device) -> Result<Linear> {
    let (weight, bias) = (format!("{name}.weight"), format!("{name}.bias"));
    let layer = if device.is_cpu() { Linear::new(w.take(&weight, DType::F32)?, None) } else { Linear::load(w, &weight, device)? };
    let dtype = if device.is_cpu() { DType::F32 } else { DType::BF16 };
    Ok(if w.has(&bias) { layer.with_bias(Some(w.take(&bias, dtype)?)) } else { layer })
}

/// The few layers outside the blocks stay in 16 bits: they are small, and an error in
/// the time or in the last layer reaches every pixel.
fn whole(w: &mut Weights, name: &str, device: &Device) -> Result<Linear> {
    let dtype = if device.is_cpu() { DType::F32 } else { DType::BF16 };
    let bias = format!("{name}.bias");
    let bias = if w.has(&bias) { Some(w.take(&bias, dtype)?) } else { None };
    Ok(Linear::new(w.take(&format!("{name}.weight"), dtype)?, bias))
}

/// The speeds of the positions, which are calculated here.
const SPEEDS: &str = "rope.bands";

pub struct Moss {
    device: Device,
    dtype: DType,
    /// In main memory, like the blocks.
    ends: Ends,
    /// The copy on the card, there for as long as a picture is made.
    ends_awake: Option<Ends>,
    blocks: Stack<Block>,
}

impl Moss {
    /// All of it stays in main memory; `wake` puts the first `resident` blocks on
    /// `device`. `tell` hears how much is loaded, from 0 to 1.
    pub fn load(mut weights: Weights, resident: usize, device: &Device, mut tell: impl FnMut(f32)) -> Result<Self> {
        let w = &mut weights;
        let layers = (0..).take_while(|i| w.has(&format!("layers.{i}.norm1.weight"))).count();
        if layers == 0 {
            candle_core::bail!("this file does not hold MOSS-Image")
        }
        let ends = Ends {
            first: whole(w, "video_embedder", device)?,
            text: whole(w, "text_embedder.proj", device)?,
            text_blocks: (0..TEXT_BLOCKS).map(|i| Block::load(w, &format!("text_embedder.blocks.{i}"), false, device)).collect::<Result<_>>()?,
            time: [whole(w, "time_embedding.0", device)?, whole(w, "time_embedding.2", device)?],
            adjust: whole(w, "shared_block_modulation", device)?,
            last_adjust: whole(w, "video_head_modulation", device)?,
            last_norm: Norm::load(w, "final_norm_video")?,
            last: whole(w, "final_linear_video", device)?,
        };
        w.nothing_new(&["layers.", SPEEDS])?;
        let mut blocks = Vec::with_capacity(layers);
        for i in 0..layers {
            tell(i as f32 / layers as f32);
            blocks.push(Block::load(w, &format!("layers.{i}"), true, device)?);
            if i == 0 {
                w.nothing_new(&[SPEEDS])?;
            }
        }
        note(format!("reading the file {:.1} s, converting {:.1} s", w.time.reading.as_secs_f32(), w.time.converting.as_secs_f32()));
        if let Some(name) = w.unused().find(|n| *n != SPEEDS) {
            candle_core::bail!("the model file has parts this app does not know, such as {name}")
        }
        let dtype = if device.is_cpu() { DType::F32 } else { DType::BF16 };
        Ok(Self { device: device.clone(), dtype, ends, ends_awake: None, blocks: Stack::new(blocks, resident, device) })
    }

    pub fn clear_loras(&mut self) {
        self.ends_awake = None;
        let blocks = self.blocks.all_mut().iter_mut().chain(&mut self.ends.text_blocks).flat_map(Block::layers_mut);
        blocks.for_each(Linear::clear_loras);
        self.ends.layers_mut().for_each(Linear::clear_loras);
    }

    /// Adds one LoRA beside the weights.
    pub fn add_lora(&mut self, layers: &[lora::Layer], strength: f64) -> Result<()> {
        self.ends_awake = None;
        for l in layers {
            let change = l.change.to(&Device::Cpu, self.dtype)?;
            let missing = || candle_core::Error::msg(format!("this model has no {}", l.name));
            let (at, name) = match l.name.split_once(".proj.") {
                Some((at, name)) => (at, name),
                None => l.name.rsplit_once('.').unwrap_or(("", l.name)),
            };
            let number = |start: &str| at.strip_prefix(start)?.parse::<usize>().ok();
            let block = match (number("layers."), number("text_embedder.blocks.")) {
                (Some(i), _) => self.blocks.all_mut().get_mut(i),
                (_, Some(i)) => self.ends.text_blocks.get_mut(i),
                _ => {
                    let ends = &mut self.ends;
                    let layer = match l.name {
                        "video_embedder" => &mut ends.first,
                        "text_embedder.proj" => &mut ends.text,
                        "time_embedding.0" => &mut ends.time[0],
                        "time_embedding.2" => &mut ends.time[1],
                        "shared_block_modulation" => &mut ends.adjust,
                        "video_head_modulation" => &mut ends.last_adjust,
                        "final_linear_video" => &mut ends.last,
                        _ => return Err(missing()),
                    };
                    layer.add_lora(&change, strength)?;
                    continue;
                }
            };
            block.ok_or_else(missing)?.add_lora(name, &change, strength)?;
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

    /// One look at the noisy picture `x` (1, channels, rows, columns) at time `t`, from 1
    /// (all noise) to 0. `text` is (1, tokens, width) from the text encoder, and the
    /// result points from the picture to the noise. `against` is another text, and which of its
    /// tokens the picture is turned away from, and how hard. `skip` leaves a block out, which
    /// makes a worse picture to steer away from.
    pub fn velocity(&self, x: &Tensor, text: &Tensor, stress: Option<&Stress>, against: Option<(&Tensor, &[Stress])>, t: f64, skip: Option<usize>) -> Result<Tensor> {
        let ends = self.ends()?;
        let (_, channels, rows, cols) = x.dims4()?;
        let (pixels, words) = (rows * cols, text.dim(1)?);
        let head = ends.text_blocks[0].q_norm.0.dim(0)?;
        let apart = against.map_or(Ok(0), |a| a.0.dim(1))?;
        let rope = places(head, (rows, cols), words, apart, &self.device)?;

        let half = WAVES / 2;
        let args = (0..half).map(|i| t * 1e3 * (-(1e4f64.ln()) * i as f64 / half as f64).exp());
        let wave: Vec<f32> = args.clone().map(|a| a.cos() as f32).chain(args.map(|a| a.sin() as f32)).collect();
        let wave = Tensor::from_vec(wave, (1, 1, WAVES), &self.device)?.to_dtype(self.dtype)?;
        let [a, z] = &ends.time;
        let time = z.forward(&a.forward(&wave)?.silu()?)?;
        let m = ends.adjust.forward(&time)?.chunk(6, D::Minus1)?;

        let read = |text: &Tensor, from: usize| {
            let mut x = ends.text.forward(&text.to_dtype(self.dtype)?)?;
            let place = rope.part(from, text.dim(1)?)?;
            for b in &ends.text_blocks {
                x = b.plain(&x, &place)?;
            }
            Ok::<_, candle_core::Error>(x)
        };
        let words_in = read(text, pixels)?;
        let picture = ends.first.forward(&x.to_dtype(self.dtype)?.flatten_from(2)?.transpose(1, 2)?.contiguous()?)?;
        let taken = stressed(pixels + words, pixels, stress.map_or(&[], std::slice::from_ref), &self.device)?;
        let mut all = vec![picture, words_in];
        if let Some((other, _)) = against {
            all.push(read(other, pixels + words)?);
        }
        let flip = against.map(|(_, parts)| Flip { from: pixels + words, new: 0..pixels, pictures: 0..pixels, parts });
        let y = self.blocks.run(Tensor::cat(&all, 1)?, skip, |b, x| b.forward(x, &m, &rope, taken.as_ref(), flip.as_ref()))?;
        let m = ends.last_adjust.forward(&time)?.chunk(2, D::Minus1)?;
        let y = ends.last.forward(&ends.last_norm.adjusted(&y.narrow(1, 0, pixels)?, &m[0], &m[1])?)?;
        y.transpose(1, 2)?.reshape((1, channels, rows, cols))
    }
}
