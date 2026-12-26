//! Qwen Image 2.1: one stream of text and picture tokens through 32 blocks. Follows the
//! diffusers library (Apache-2.0) at 0.43.0.
//!
//! A word sees only the words before it, never the picture, and always as at time 0. So
//! the text goes through the blocks once, and its keys and values serve every step. So
//! does a picture to edit, which stands among the words. Its tokens see each other.

use std::cell::RefCell;
use std::ops::Range;

use candle_core::{DType, Device, Module, Result, Tensor, D};

use crate::attention::attention;
use crate::dit::weighted;
use crate::fused::{self, Rope};
use crate::gpu;
use crate::laps::{lap, note};
use crate::linear::{Change, Linear};
use crate::lora;
use crate::stack::{self, Stack};
use crate::text::{attend, causal_mask};
use crate::weights::Weights;

const THETA: f64 = 1e4;
const EPS: f64 = 1e-6;
const WAVES: usize = 256;
/// Attention scores held at once. 2^28 is 1 GB in f32.
const MAX_SCORES: usize = 1 << 28;

/// The words stand on a line through all three axes. A picture is at one point of it, and
/// its rows and columns count from the middle.
type Position = [f64; 3];

fn on_line(from: usize, words: usize) -> impl Iterator<Item = Position> {
    (from..from + words).map(|i| [i as f64; 3])
}

fn on_grid(at: usize, (rows, cols): (usize, usize)) -> impl Iterator<Item = Position> {
    let from_middle = |i: usize, n: usize| i as f64 - (n - n / 2) as f64;
    (0..rows * cols).map(move |i| [at as f64, from_middle(i / cols, rows), from_middle(i % cols, cols)])
}

fn rope(head: usize, positions: Vec<Position>, device: &Device) -> Result<Rope> {
    let side = head * 7 / 16;
    let axes = [head - 2 * side, side, side];
    let angles: Vec<f64> = positions
        .iter()
        .flat_map(|p| p.iter().zip(axes).flat_map(|(p, d)| (0..d / 2).map(move |k| p / THETA.powf(2.0 * k as f64 / d as f64))))
        .collect();
    let table = |f: fn(f64) -> f64| Tensor::from_iter(angles.iter().map(|a| f(*a) as f32), device)?.reshape((positions.len(), head / 2));
    Rope::new(&table(f64::cos)?, &table(f64::sin)?, true)
}

/// Keys and values of the words in one block.
type Words = (Tensor, Tensor);

/// A picture to edit.
pub struct Edited {
    /// (1, channels, rows, columns), all of it as at time 0.
    pub latent: Tensor,
    /// Its first token in the text. There is one for every 2 x 2 latent pixels, whose
    /// place they take.
    pub at: usize,
}

impl Edited {
    fn tokens(&self) -> usize {
        self.latent.elem_count() / self.latent.dims()[1]
    }
}

/// Where a part of the text is once the pictures have taken their places there.
pub(crate) fn shifted(edited: &[Edited], part: Range<usize>) -> Range<usize> {
    let more: usize = edited.iter().filter(|e| part.start > e.at).map(|e| e.tokens() - e.tokens() / 4).sum();
    part.start + more..part.end + more
}

/// What is read before the picture is made.
enum Seen<'a> {
    /// Each piece ends here, and is words or a picture.
    Pieces(&'a [(usize, bool)]),
    Before(&'a Words),
}

#[derive(Clone)]
pub struct Block {
    q_norm: Tensor,
    k_norm: Tensor,
    ask: [Linear; 3],
    out: Linear,
    /// Gate and up in one, or gate and up.
    up: Vec<Linear>,
    down: Linear,
}

impl Block {
    fn load(w: &mut Weights, name: &str, device: &Device) -> Result<Self> {
        let mut norm = |part: &str| w.take(&format!("{name}.attn.{part}.weight"), DType::F32);
        let (q_norm, k_norm) = (norm("norm_q")?, norm("norm_k")?);
        // ComfyUI saves it like this.
        let together = w.has(&format!("{name}.img_mlp.gate_up.weight"));
        let mut l = |part: &str| linear(w, &format!("{name}.{part}"), device);
        Ok(Self {
            q_norm,
            k_norm,
            ask: [l("attn.to_q")?, l("attn.to_k")?, l("attn.to_v")?],
            out: l("attn.to_out.0")?,
            up: if together { vec![l("img_mlp.gate_up")?] } else { vec![l("img_mlp.gate_layer")?, l("img_mlp.proj")?] },
            down: l("img_mlp.out")?,
        })
    }

    fn layers_mut(&mut self) -> impl Iterator<Item = &mut Linear> {
        self.ask.iter_mut().chain(&mut self.up).chain([&mut self.out, &mut self.down])
    }

    fn add_lora(&mut self, part: &str, change: &Change, strength: f64) -> Result<()> {
        let half = ["img_mlp.gate_layer", "img_mlp.proj"].iter().position(|n| *n == part);
        let layer = match (part, half, &mut self.up[..]) {
            (_, Some(i), [both]) => return both.add_lora(&change.within(i, 2)?, strength),
            (_, Some(i), each) => &mut each[i],
            ("img_mlp.gate_up", _, [both]) => both,
            ("img_mlp.gate_up", _, each) => {
                for (i, l) in each.iter_mut().enumerate() {
                    l.add_lora(&change.only(i, 2)?, strength)?;
                }
                return Ok(());
            }
            ("attn.to_q", ..) => &mut self.ask[0],
            ("attn.to_k", ..) => &mut self.ask[1],
            ("attn.to_v", ..) => &mut self.ask[2],
            ("attn.to_out.0", ..) => &mut self.out,
            ("img_mlp.out", ..) => &mut self.down,
            _ => candle_core::bail!("this model has no {part}"),
        };
        layer.add_lora(change, strength)
    }

    /// Also gives back keys and values, for those who come later.
    fn attend(&self, x: &Tensor, rope: &Rope, seen: &Seen) -> Result<(Tensor, Words)> {
        let (b, n, _) = x.dims3()?;
        let head = self.q_norm.dim(0)?;
        let [q, k, v] = &self.ask;
        let (q, k, v) = (q.forward(x)?, k.forward(x)?, v.forward(x)?);
        lap("attention's layers")?;
        let q = fused::place(&q, &self.q_norm, EPS, Some(rope))?;
        let k = fused::place(&k, &self.k_norm, EPS, Some(rope))?;
        let v = v.reshape((b, n, (), head))?.transpose(1, 2)?;
        lap("positions")?;
        let (y, all) = match seen {
            Seen::Pieces(pieces) => {
                let (q, k, v) = (q.contiguous()?, k.contiguous()?, v.contiguous()?);
                let (mut parts, mut start) = (Vec::with_capacity(pieces.len()), 0);
                for &(end, words) in *pieces {
                    let q = q.narrow(2, start, end - start)?.contiguous()?;
                    let (k, v) = (k.narrow(2, 0, end)?.contiguous()?, v.narrow(2, 0, end)?.contiguous()?);
                    parts.push(if words {
                        attend(&q, &k, &v, &causal_mask(start, end - start, x.device())?, MAX_SCORES)?
                    } else {
                        attention(&q, &k, &v, MAX_SCORES)?
                    });
                    start = end;
                }
                (Tensor::cat(&parts, 1)?, (k, v))
            }
            Seen::Before((old_k, old_v)) => {
                let on = |t: &Tensor| t.to_device(x.device());
                let (k, v) = (Tensor::cat(&[&on(old_k)?, &k], 2)?, Tensor::cat(&[&on(old_v)?, &v], 2)?);
                (attention(&q, &k, &v, MAX_SCORES)?, (k, v))
            }
        };
        lap("attention")?;
        let y = self.out.forward(&y)?;
        lap("attention's layers")?;
        Ok((y, all))
    }

    fn feed(&self, x: &Tensor) -> Result<Tensor> {
        let y = match &self.up[..] {
            [both] => both.forward(x)?,
            both => Tensor::cat(&[both[0].forward(x)?, both[1].forward(x)?], 2)?,
        };
        let y = self.down.forward(&fused::silu_gated(&y)?)?;
        lap("feed-forward")?;
        Ok(y)
    }

    /// `m` is scale and size of the attention, then of the feed-forward part.
    fn forward(&self, x: &Tensor, m: &[Tensor], rope: &Rope, seen: &Seen) -> Result<(Tensor, Words)> {
        let y = fused::centred_norm(x, EPS, &m[0])?;
        lap("norms")?;
        let (y, words) = self.attend(&y, rope, seen)?;
        let x = fused::add(x, &y, &m[1])?;
        let y = fused::centred_norm(&x, EPS, &m[2])?;
        lap("norms")?;
        Ok((fused::add(&x, &self.feed(&y)?, &m[3])?, words))
    }
}

impl stack::Block for Block {
    fn to_device(&self, d: &Device) -> Result<Self> {
        let mut new = self.clone();
        new.q_norm = new.q_norm.to_device(d)?;
        new.k_norm = new.k_norm.to_device(d)?;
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
    text_norm: Tensor,
    text: [Linear; 2],
    time: [Linear; 2],
    adjust: Linear,
    last_adjust: Linear,
    last: Linear,
}

impl Ends {
    /// With their official names.
    fn layers_mut(&mut self) -> [(&'static str, &mut Linear); 8] {
        let ([text_in, text_out], [time_in, time_out]) = (&mut self.text, &mut self.time);
        [
            ("img_in", &mut self.first),
            ("txt_in.in_layer", text_in),
            ("txt_in.out_layer", text_out),
            ("time_text_embed.timestep_embedder.linear_1", time_in),
            ("time_text_embed.timestep_embedder.linear_2", time_out),
            ("modulation.1", &mut self.adjust),
            ("norm_out.linear", &mut self.last_adjust),
            ("proj_out", &mut self.last),
        ]
    }

    fn to_device(&self, d: &Device) -> Result<Self> {
        let mut new = self.clone();
        for (_, l) in new.layers_mut() {
            *l = l.to_device(d)?;
        }
        new.text_norm = new.text_norm.to_device(d)?;
        Ok(new)
    }

    fn time(&self, t: f64, dtype: DType, device: &Device) -> Result<Tensor> {
        let half = WAVES / 2;
        let args = (0..half).map(|i| t * 1e3 * (-(1e4f64.ln()) * i as f64 / half as f64).exp());
        let wave: Vec<f32> = args.clone().map(|a| a.cos() as f32).chain(args.map(|a| a.sin() as f32)).collect();
        let wave = Tensor::from_vec(wave, (1, 1, WAVES), device)?.to_dtype(dtype)?;
        let [a, z] = &self.time;
        z.forward(&a.forward(&wave)?.silu()?)?.silu()
    }

    /// What every block does to its tokens at this time.
    fn adjust(&self, time: &Tensor) -> Result<Vec<Tensor>> {
        let mut m = self.adjust.forward(time)?.chunk(4, D::Minus1)?;
        for i in [1, 3] {
            m[i] = m[i].tanh()?;
        }
        Ok(m)
    }
}

/// A latent as a row of tokens.
fn flat(x: &Tensor, dtype: DType) -> Result<Tensor> {
    x.to_dtype(dtype)?.flatten_from(2)?.transpose(1, 2)?.contiguous()
}

/// On the CPU as it is, for a graphics card in 8 bits.
fn linear(w: &mut Weights, name: &str, device: &Device) -> Result<Linear> {
    let name = format!("{name}.weight");
    if device.is_cpu() { Ok(Linear::new(w.take(&name, DType::F32)?, None)) } else { Linear::load(w, &name, device) }
}

/// A prompt after its one way through the blocks.
pub struct Read {
    words: Vec<Words>,
    /// Where the line of the words has come to.
    end: usize,
}

impl Read {
    /// Lets the picture look at some of the tokens `weight` times, at least once.
    pub fn stress(&mut self, part: Range<usize>, weight: f64) -> Result<()> {
        for (k, v) in &mut self.words {
            let rows = Tensor::new(weighted(k.dim(2)?, part.clone(), weight), k.device())?;
            (*k, *v) = (k.index_select(&rows, 2)?, v.index_select(&rows, 2)?);
        }
        Ok(())
    }

    /// Turns the picture away from some of the tokens of `other`, the more the larger
    /// their weight: it looks at them like at all others, but takes the opposite of what
    /// they say. This is Value Sign Flip (arXiv 2508.10931), and costs no second look.
    pub fn avoid(&mut self, other: &Read, parts: &[(Range<usize>, f64)]) -> Result<()> {
        for ((k, v), (other_k, other_v)) in self.words.iter_mut().zip(&other.words) {
            let (mut ks, mut vs) = (vec![k.clone()], vec![v.clone()]);
            for (part, weight) in parts {
                ks.push(other_k.narrow(2, part.start, part.len())?.to_device(k.device())?);
                vs.push((other_v.narrow(2, part.start, part.len())?.to_device(v.device())? * -weight)?);
            }
            (*k, *v) = (Tensor::cat(&ks, 2)?, Tensor::cat(&vs, 2)?);
        }
        Ok(())
    }
}

pub struct Qwen21 {
    device: Device,
    dtype: DType,
    /// In main memory, like the blocks.
    ends: Ends,
    /// The copy on the card, there for as long as a picture is made.
    ends_awake: Option<Ends>,
    blocks: Stack<Block>,
}

impl Qwen21 {
    /// All of it stays in main memory; `wake` puts the first `resident` blocks on
    /// `device`. `tell` hears how much is loaded, from 0 to 1.
    pub fn load(mut weights: Weights, resident: usize, device: &Device, mut tell: impl FnMut(f32)) -> Result<Self> {
        let w = &mut weights;
        let layers = (0..).take_while(|i| w.has(&format!("transformer_blocks.{i}.attn.norm_q.weight"))).count();
        if layers == 0 || !w.has("txt_in.text_norm.weight") {
            candle_core::bail!("this file does not hold Qwen Image 2.1")
        }
        let dtype = if device.is_cpu() { DType::F32 } else { DType::BF16 };
        // These stay in 16 bits: they are small, and an error in the time or in the last
        // layer reaches every pixel.
        let mut whole = |name: &str| Ok::<_, candle_core::Error>(Linear::new(w.take(&format!("{name}.weight"), dtype)?, None));
        let ends = Ends {
            first: whole("img_in")?,
            text: [whole("txt_in.in_layer")?, whole("txt_in.out_layer")?],
            time: [whole("time_text_embed.timestep_embedder.linear_1")?, whole("time_text_embed.timestep_embedder.linear_2")?],
            adjust: whole("modulation.1")?,
            last_adjust: whole("norm_out.linear")?,
            last: whole("proj_out")?,
            // Stored as the difference from one.
            text_norm: (w.take("txt_in.text_norm.weight", DType::F32)? + 1.0)?,
        };
        w.nothing_new(&["transformer_blocks."])?;
        let mut blocks = Vec::with_capacity(layers);
        for i in 0..layers {
            tell(i as f32 / layers as f32);
            blocks.push(Block::load(w, &format!("transformer_blocks.{i}"), device)?);
            if i == 0 {
                w.nothing_new(&[])?;
            }
        }
        note(format!("reading the file {:.1} s, converting {:.1} s", w.time.reading.as_secs_f32(), w.time.converting.as_secs_f32()));
        if let Some(name) = w.unused().next() {
            candle_core::bail!("the model file has parts this app does not know, such as {name}")
        }
        Ok(Self { device: device.clone(), dtype, ends, ends_awake: None, blocks: Stack::new(blocks, resident, device) })
    }

    pub fn clear_loras(&mut self) {
        self.ends_awake = None;
        self.blocks.all_mut().iter_mut().flat_map(Block::layers_mut).for_each(Linear::clear_loras);
        self.ends.layers_mut().into_iter().for_each(|(_, l)| l.clear_loras());
    }

    /// Adds one LoRA beside the weights.
    pub fn add_lora(&mut self, layers: &[lora::Layer], strength: f64) -> Result<()> {
        self.ends_awake = None;
        for l in layers {
            let change = l.change.to(&Device::Cpu, self.dtype)?;
            let missing = || candle_core::Error::msg(format!("this model has no {}", l.name));
            if let Some((number, part)) = l.name.strip_prefix("transformer_blocks.").and_then(|r| r.split_once('.')) {
                let block = number.parse::<usize>().ok().and_then(|i| self.blocks.all_mut().get_mut(i));
                block.ok_or_else(missing)?.add_lora(part, &change, strength)?;
            } else {
                let layer = self.ends.layers_mut().into_iter().find(|(name, _)| *name == l.name);
                layer.ok_or_else(missing)?.1.add_lora(&change, strength)?;
            }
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

    /// `text` is (1, tokens, width) from the text encoder. The pictures are in the order
    /// of their places in it.
    pub fn read(&self, text: &Tensor, edited: &[Edited]) -> Result<Read> {
        let ends = self.ends()?;
        let tokens = text.dim(1)?;
        let x = fused::norm(&text.to_dtype(self.dtype)?.contiguous()?, &ends.text_norm, EPS, None)?;
        let words = ends.text[1].forward(&ends.text[0].forward(&x)?.gelu()?)?;
        // Words and pictures take turns. `next` is how far the line of the words has come.
        let (mut parts, mut positions, mut pieces) = (Vec::new(), Vec::new(), Vec::new());
        let (mut done, mut next) = (0, 0);
        for (until, picture) in edited.iter().map(|e| (e.at, Some(e))).chain([(tokens, None)]) {
            if until < done {
                candle_core::bail!("the text has no room for all pictures")
            }
            if until > done {
                parts.push(words.narrow(1, done, until - done)?);
                positions.extend(on_line(next, until - done));
                pieces.push((positions.len(), true));
                next += until - done;
            }
            done = until;
            if let Some(e) = picture {
                let (_, _, rows, cols) = e.latent.dims4()?;
                if rows * cols % 4 != 0 {
                    candle_core::bail!("a picture of {rows} x {cols} does not fit in the text")
                }
                parts.push(ends.first.forward(&flat(&e.latent, self.dtype)?)?);
                positions.extend(on_grid(next, (rows, cols)));
                pieces.push((positions.len(), false));
                next += rows.max(cols);
                done += rows * cols / 4;
            }
        }
        let (x, end) = (Tensor::cat(&parts, 1)?, next);
        // With a large picture these are gigabytes, more than the card can spare.
        let bytes = 2 * self.blocks.len() * x.elem_count() * self.dtype.size_in_bytes();
        let far = gpu::memory(&self.device).is_some_and(|(free, _)| bytes > free / 4);
        if far {
            note(format!("what is read of the images, {:.1} GB, waits in main memory", bytes as f64 / 1e9));
        }
        let m = ends.adjust(&ends.time(0.0, self.dtype, &self.device)?)?;
        let rope = rope(self.head()?, positions, &self.device)?;
        let words = RefCell::new(Vec::new());
        self.blocks.run(x, None, |b, x| {
            let (x, new) = b.forward(x, &m, &rope, &Seen::Pieces(&pieces))?;
            words.borrow_mut().push(if far { (new.0.to_device(&Device::Cpu)?, new.1.to_device(&Device::Cpu)?) } else { new });
            Ok(x)
        })?;
        Ok(Read { words: words.into_inner(), end })
    }

    fn head(&self) -> Result<usize> {
        self.blocks.first().map_or(Ok(0), |b| b.q_norm.dim(0))
    }

    /// One look at the noisy picture `x` (1, channels, rows, columns) at time `t`, from 1
    /// (all noise) to 0. The result points from the picture to the noise.
    pub fn velocity(&self, x: &Tensor, text: &Read, t: f64) -> Result<Tensor> {
        let ends = self.ends()?;
        let (_, channels, rows, cols) = x.dims4()?;
        let rope = rope(self.head()?, on_grid(text.end, (rows, cols)).collect(), &self.device)?;
        let time = ends.time(t, self.dtype, &self.device)?;
        let m = ends.adjust(&time)?;
        let x = ends.first.forward(&flat(x, self.dtype)?)?;
        let mut words = text.words.iter();
        let words = RefCell::new(&mut words);
        let y = self.blocks.run(x, None, |b, x| {
            let words = words.borrow_mut().next().expect("one for each block");
            Ok(b.forward(x, &m, &rope, &Seen::Before(words))?.0)
        })?;
        let y = ends.last.forward(&fused::centred_norm(&y, EPS, &ends.last_adjust.forward(&time)?)?)?;
        y.transpose(1, 2)?.reshape((1, channels, rows, cols))
    }
}
