//! Reads the prompt: the language half of Qwen3-VL-4B. Krea uses what twelve of
//! its layers think about each word, not the words it would answer. `write.rs`
//! lets it answer. Qwen Image 2.1 reads with the 8B, and uses only its last layer.

use std::ops::Range;
use std::time::Instant;

use candle_core::{DType, Device, Module, Result, Tensor, D};
use tokenizers::Tokenizer;

use crate::attention::softmax_rows;
use crate::laps::note;
use crate::linear::Linear;
use crate::vision::{positions, Sight};
use crate::weights::Weights;

const PREFIX: &str = "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, spatial relationships of the objects and background:<|im_end|>\n<|im_start|>user\n";
const SUFFIX: &str = "<|im_end|>\n<|im_start|>assistant\n";
/// Tokens in PREFIX, whose results are thrown away.
const PREFIX_LEN: usize = 34;
/// Prefix and prompt together. Krea cuts longer prompts here.
const MAX_LEN: usize = 512 + PREFIX_LEN - 5;
/// Tokens that the 8B reads of a prompt for Qwen Image 2.1. The model has no limit of its
/// own, but each one stays on the card while the picture is made.
const QWEN21_MAX: usize = 1024;

/// Stands where a picture is.
pub(crate) const PICTURE: &str = "<|image_pad|>";

/// What Krea 2's encoder reads, with room for pictures of `seen` tokens. They have no names:
/// the first one is the scene, the second one goes into it.
fn asked_of_krea(prompt: &str, seen: &[usize]) -> String {
    let pictures: String = seen.iter().map(|n| format!("<|vision_start|>{}<|vision_end|>", PICTURE.repeat(*n))).collect();
    format!("{PREFIX}{pictures}{prompt}")
}

/// How many tokens Krea 2's encoder reads of that, with a sign around each picture.
fn most_for_krea(seen: &[usize]) -> usize {
    MAX_LEN + seen.iter().map(|n| n + 2).sum::<usize>()
}

/// What the user says to the 8B, with room for pictures of `seen` tokens.
fn asked_of_qwen21(prompt: &str, seen: &[usize]) -> String {
    // Its script gives an empty prompt one space.
    let prompt = if prompt.is_empty() { " " } else { prompt };
    let pictures = seen.iter().enumerate().map(|(i, n)| format!("<image{}><|vision_start|>{}<|vision_end|>", i + 1, PICTURE.repeat(*n)));
    format!("<|im_start|>user\n{}{prompt}", pictures.collect::<Vec<_>>().join(" "))
}

pub const QWEN35_TOKENIZER_JSON: &[u8] = include_bytes!("../assets/qwen35-tokenizer.json");

pub struct Prompts(Tokenizer);

impl Prompts {
    /// With Qwen's word list, which is built in: model files do not hold it.
    pub fn new() -> Result<Self> {
        Self::of(include_bytes!("../assets/qwen-tokenizer.json"))
    }

    /// Qwen3.5 has a longer list.
    pub fn qwen35() -> Result<Self> {
        Self::of(QWEN35_TOKENIZER_JSON)
    }

    pub(crate) fn id(&self, word: &str) -> Result<u32> {
        self.0.token_to_id(word).ok_or_else(|| candle_core::Error::msg(format!("the word list has no {word}")))
    }

    pub fn from_bytes(list: &[u8]) -> Result<Self> {
        Self::of(list)
    }

    fn of(list: &[u8]) -> Result<Self> {
        let mut t = Tokenizer::from_bytes(list).map_err(candle_core::Error::msg)?;
        t.with_padding(None);
        t.with_truncation(None).map_err(candle_core::Error::msg)?;
        Ok(Self(t))
    }

    /// The tokens for Qwen Image 2.1, how many of them are only instructions, and whether
    /// the prompt was too long and lost its end. Each picture to edit gets as many
    /// tokens as `seen` says, all of them PICTURE.
    pub fn for_qwen21(&self, prompt: &str, seen: &[usize]) -> Result<(Vec<u32>, usize, bool)> {
        let mut ids = self.ids("<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n")?;
        let skip = ids.len();
        ids.extend(self.ids(&asked_of_qwen21(prompt, seen))?);
        let most = skip + seen.iter().sum::<usize>() + QWEN21_MAX;
        let cut = ids.len() > most;
        ids.truncate(most);
        ids.extend(self.ids(SUFFIX)?);
        Ok((ids, skip, cut))
    }

    pub fn ids(&self, text: &str) -> Result<Vec<u32>> {
        Ok(self.0.encode(text, false).map_err(candle_core::Error::msg)?.get_ids().to_vec())
    }

    pub(crate) fn words(&self, ids: &[u32]) -> Result<String> {
        self.0.decode(ids, true).map_err(candle_core::Error::msg)
    }

    /// Which tokens of the prompt hold these words, counted as in what the text encoder
    /// returns. `None` if they are not in it, or were cut off. `seen` is as in `encode`.
    pub fn place(&self, prompt: &str, seen: &[usize], words: &str) -> Result<Option<Range<usize>>> {
        let skip = Config::qwen3_vl_4b().skip;
        Ok(self.find(&asked_of_krea(prompt, seen), prompt, words, most_for_krea(seen))?.map(|p| p.start - skip..p.end - skip))
    }

    /// The same for Qwen Image 2.1.
    pub fn place_qwen21(&self, prompt: &str, seen: &[usize], words: &str) -> Result<Option<Range<usize>>> {
        self.find(&asked_of_qwen21(prompt, seen), prompt, words, seen.iter().sum::<usize>() + QWEN21_MAX)
    }

    /// Among the first `most` tokens of a text that ends with the prompt.
    pub(crate) fn find(&self, text: &str, prompt: &str, words: &str, most: usize) -> Result<Option<Range<usize>>> {
        let Some(start) = prompt.find(words).filter(|_| !words.is_empty()).map(|i| i + text.len() - prompt.len()) else { return Ok(None) };
        let end = start + words.len();
        let all = self.0.encode(text, false).map_err(candle_core::Error::msg)?;
        let mut inside = (0..all.len().min(most)).filter(|i| {
            let (a, b) = all.get_offsets()[*i];
            a < end && b > start
        });
        let Some(first) = inside.next() else { return Ok(None) };
        let last = inside.next_back().unwrap_or(first);
        Ok(Some(first..last + 1))
    }

    /// The tokens, and whether the prompt was too long and lost its end. Each picture to
    /// edit gets as many tokens as `seen` says, all of them PICTURE.
    pub fn encode(&self, prompt: &str, seen: &[usize]) -> Result<(Vec<u32>, bool)> {
        let mut ids = self.ids(&asked_of_krea(prompt, seen))?;
        let most = most_for_krea(seen);
        let cut = ids.len() > most;
        ids.truncate(most);
        ids.extend(self.ids(SUFFIX)?);
        Ok((ids, cut))
    }
}

#[derive(Clone, Debug)]
pub struct Config {
    /// In the file. Reading a prompt needs one less.
    pub layers: usize,
    pub hidden: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub theta: f64,
    pub eps: f64,
    /// Layers whose result is used, counted from 1.
    pub select: Vec<usize>,
    pub skip: usize,
    /// Turning speeds, of each half of a head, that say how far down a token is in a
    /// picture. As many say how far right, and the rest is for time.
    pub places: usize,
    /// Attention scores held at once. 2^25 is 128 MB in f32, several times over.
    pub max_scores: usize,
    /// Keep the layers in main memory and copy one at a time to the card, for models
    /// larger than the card. Layers must be plain or int8 weights.
    pub stream: bool,
}

/// Where a token is: in time, down and to the right. Words have the same in all three.
pub type Position = [usize; 3];

impl Config {
    pub fn qwen3_vl_4b() -> Self {
        Self {
            layers: 36,
            hidden: 2560,
            heads: 32,
            kv_heads: 8,
            head_dim: 128,
            theta: 5e6,
            eps: 1e-6,
            select: (2..=35).step_by(3).collect(),
            skip: PREFIX_LEN,
            places: 20,
            max_scores: 1 << 25,
            stream: false,
        }
    }

    /// `skip` is the number of tokens that are only instructions.
    pub fn qwen3_vl_8b(skip: usize) -> Self {
        Self { hidden: 4096, select: vec![36], skip, ..Self::qwen3_vl_4b() }
    }

    /// Qwen3-VL-32B as MiniMax-H3 uses it: only its first 50 layers are in the file, and
    /// the unnormalised result of layer 50 is what the DiT reads. The layers do not fit
    /// on a 16 GB card together, so they stay in main memory and go up one by one.
    pub fn qwen3_vl_32b() -> Self {
        Self {
            layers: 50,
            hidden: 5120,
            heads: 64,
            kv_heads: 8,
            head_dim: 128,
            theta: 5e6,
            eps: 1e-6,
            select: vec![50],
            skip: 0,
            places: 20,
            max_scores: 1 << 25,
            stream: true,
        }
    }

    /// Plain Qwen3, which reads for Z-Image: all but its last layer.
    pub fn qwen3_4b() -> Self {
        Self { theta: 1e6, select: vec![35], skip: 0, places: 0, ..Self::qwen3_vl_4b() }
    }

    /// Whether the matrices have to be in 8 bits on a graphics card: in 16, those of the
    /// 8B take 16 GB.
    fn large(&self) -> bool {
        self.hidden > 2560
    }
}

/// Each token sees those before it and itself: (new tokens, all of them).
pub(crate) fn causal_mask(before: usize, n: usize, device: &Device) -> Result<Tensor> {
    let all = before + n;
    let mask: Vec<f32> = (0..n * all).map(|i| if i % all > before + i / all { f32::NEG_INFINITY } else { 0.0 }).collect();
    Tensor::from_vec(mask, (n, all), device)
}

/// Puts the rows of `new` in the place of tokens from `start` on.
pub(crate) fn put_in(x: &Tensor, new: &Tensor, start: usize) -> Result<Tensor> {
    let end = start + new.dim(0)?;
    let new = new.unsqueeze(0)?.to_dtype(x.dtype())?.to_device(x.device())?;
    Tensor::cat(&[&x.narrow(1, 0, start)?, &new, &x.narrow(1, end, x.dim(1)? - end)?], 1)
}

/// Attention with a mask over (1, heads, tokens, width), where several heads of `q`
/// share one of `k` and `v`. The heads come back next to each other.
pub(crate) fn attend(q: &Tensor, k: &Tensor, v: &Tensor, mask: &Tensor, max_scores: usize) -> Result<Tensor> {
    let (_, heads, n, width) = q.dims4()?;
    let (_, kv_heads, all, _) = k.dims4()?;
    let repeat = |t: &Tensor| t.unsqueeze(2)?.expand((1, kv_heads, heads / kv_heads, all, width))?.reshape((1, heads, all, width));
    let (q, k, v) = ((q * (width as f64).powf(-0.5))?, repeat(k)?.transpose(2, 3)?.contiguous()?, repeat(v)?);
    // Some of the tokens at a time: a long request would need gigabytes.
    let rows = (max_scores / (heads * all)).clamp(1, n);
    let part = |start: usize| -> Result<Tensor> {
        let count = rows.min(n - start);
        let scores = q.narrow(2, start, count)?.contiguous()?.matmul(&k)?;
        softmax_rows(&scores, Some(&mask.narrow(0, start, count)?))?.matmul(&v)
    };
    let out = Tensor::cat(&(0..n).step_by(rows).map(part).collect::<Result<Vec<_>>>()?, 2)?;
    out.transpose(1, 2)?.reshape((1, n, heads * width))
}

#[derive(Clone)]
pub(crate) struct Norm {
    pub(crate) scale: Tensor,
    pub(crate) eps: f64,
}

impl Module for Norm {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let t = x.to_dtype(DType::F32)?;
        let rms = (t.sqr()?.mean_keepdim(D::Minus1)? + self.eps)?.sqrt()?;
        t.broadcast_div(&rms)?.broadcast_mul(&self.scale)?.to_dtype(x.dtype())
    }
}

#[derive(Clone)]
struct Layer {
    norm1: Norm,
    norm2: Norm,
    q_norm: Norm,
    k_norm: Norm,
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    gate: Linear,
    up: Linear,
    down: Linear,
}

impl Layer {
    fn to_device(&self, d: &Device) -> Result<Self> {
        let norm = |n: &Norm| -> Result<Norm> { Ok(Norm { scale: n.scale.to_device(d)?, eps: n.eps }) };
        Ok(Self {
            norm1: norm(&self.norm1)?,
            norm2: norm(&self.norm2)?,
            q_norm: norm(&self.q_norm)?,
            k_norm: norm(&self.k_norm)?,
            q: self.q.to_device(d)?,
            k: self.k.to_device(d)?,
            v: self.v.to_device(d)?,
            o: self.o.to_device(d)?,
            gate: self.gate.to_device(d)?,
            up: self.up.to_device(d)?,
            down: self.down.to_device(d)?,
        })
    }
}

/// Where the text model's names start in this file.
pub(crate) fn root(w: &Weights) -> Result<&'static str> {
    let roots = ["model.language_model", "language_model.model", "model"];
    let found = roots.into_iter().find(|r| w.has(&format!("{r}.embed_tokens.weight")));
    found.ok_or_else(|| candle_core::Error::msg("this file does not hold the Qwen3-VL text model"))
}

pub struct TextEncoder {
    cfg: Config,
    pub(crate) embed: Tensor,
    layers: Vec<Layer>,
    pub(crate) device: Device,
}

/// What every layer remembers of the tokens so far: keys and values.
#[derive(Default)]
pub struct Memory(Vec<(Tensor, Tensor)>);

impl TextEncoder {
    /// Reads only the layers that a prompt needs.
    pub fn load(cfg: Config, w: &mut Weights, dtype: DType, device: &Device) -> Result<Self> {
        let count = cfg.select.iter().copied().max().unwrap_or(0);
        let time = Instant::now();
        let new = Self::load_layers(cfg, w, count, dtype, device)?;
        note(format!("the text encoder was loaded in {:.1} s", time.elapsed().as_secs_f32()));
        Ok(new)
    }

    pub(crate) fn load_layers(cfg: Config, w: &mut Weights, count: usize, dtype: DType, device: &Device) -> Result<Self> {
        let root = root(w)?;
        // Stays on the CPU: a prompt needs a few hundred of its 151,936 rows.
        let embed = w.take(&format!("{root}.embed_tokens.weight"), dtype)?;
        if embed.dim(1)? != cfg.hidden {
            candle_core::bail!("this text encoder is not the right size: its words are {} numbers wide, not {}", embed.dim(1)?, cfg.hidden)
        }
        let squeeze = cfg.large() && !device.is_cpu();
        let mut layers = Vec::with_capacity(count);
        for i in 0..count {
            let mut get = |name: &str, dtype| w.take(&format!("{root}.layers.{i}.{name}.weight"), dtype);
            let mut norm = |name: &str| Ok::<_, candle_core::Error>(Norm { scale: get(name, DType::F32)?, eps: cfg.eps });
            let norms = (norm("input_layernorm")?, norm("post_attention_layernorm")?, norm("self_attn.q_norm")?, norm("self_attn.k_norm")?);
            let mut linear = |name: &str| -> Result<Linear> {
                if squeeze {
                    return Linear::load(w, &format!("{root}.layers.{i}.{name}.weight"), device);
                }
                Ok(Linear::new(w.take(&format!("{root}.layers.{i}.{name}.weight"), dtype)?, None))
            };
            let layer = Layer {
                norm1: norms.0,
                norm2: norms.1,
                q_norm: norms.2,
                k_norm: norms.3,
                q: linear("self_attn.q_proj")?,
                k: linear("self_attn.k_proj")?,
                v: linear("self_attn.v_proj")?,
                o: linear("self_attn.o_proj")?,
                gate: linear("mlp.gate_proj")?,
                up: linear("mlp.up_proj")?,
                down: linear("mlp.down_proj")?,
            };
            layers.push(if cfg.stream { layer } else { layer.to_device(device)? });
        }
        Ok(Self { cfg, embed, layers, device: device.clone() })
    }

    /// (1, tokens after the instructions, layers, width).
    pub fn encode(&self, ids: &[u32]) -> Result<Tensor> {
        self.encode_at(ids, &(0..ids.len()).collect::<Vec<_>>())
    }

    /// With a position for every token. Krea's script pads the prompt before the
    /// closing tokens, and newer versions of the library count that padding.
    pub fn encode_at(&self, ids: &[u32], positions: &[usize]) -> Result<Tensor> {
        self.keep(ids, &positions.iter().map(|p| [*p; 3]).collect::<Vec<_>>(), &[])
    }

    /// `encode` for tokens with pictures among them, each from the given one on.
    pub fn encode_seeing(&self, ids: &[u32], pictures: &[(Sight, usize)]) -> Result<Tensor> {
        let pictures: Vec<_> = pictures.iter().map(|(s, at)| (s, *at)).collect();
        self.keep(ids, &positions(&pictures, ids.len()), &pictures)
    }

    /// `encode` with `fill` at the end, up to `long` tokens. Nothing pays attention to
    /// those, but they are in the result, as FLUX.2 Klein learned it.
    pub fn encode_filled(&self, ids: &[u32], fill: u32, long: usize) -> Result<Tensor> {
        let real = ids.len();
        let ids: Vec<u32> = ids.iter().copied().chain(std::iter::repeat_n(fill, long.saturating_sub(real))).collect();
        self.keep_first(&ids, real, &(0..ids.len()).map(|p| [p; 3]).collect::<Vec<_>>(), &[])
    }

    fn keep(&self, ids: &[u32], positions: &[Position], pictures: &[(&Sight, usize)]) -> Result<Tensor> {
        self.keep_first(ids, ids.len(), positions, pictures)
    }

    fn keep_first(&self, ids: &[u32], real: usize, positions: &[Position], pictures: &[(&Sight, usize)]) -> Result<Tensor> {
        let cfg = &self.cfg;
        let mut kept = Vec::with_capacity(cfg.select.len());
        self.forward_first(ids, real, positions, None, pictures, |i, x| {
            if cfg.select.contains(&(i + 1)) {
                kept.push(x.narrow(1, cfg.skip, ids.len() - cfg.skip)?);
            }
            Ok(())
        })?;
        Tensor::stack(&kept, 2)
    }

    /// The result of the last layer, (1, tokens, width). `each` sees every layer's.
    /// With a memory, `ids` go on after the tokens that are in it. Pictures take the
    /// place of the tokens from the given ones on.
    pub(crate) fn forward(
        &self,
        ids: &[u32],
        positions: &[Position],
        memory: Option<&mut Memory>,
        pictures: &[(&Sight, usize)],
        each: impl FnMut(usize, &Tensor) -> Result<()>,
    ) -> Result<Tensor> {
        self.forward_first(ids, ids.len(), positions, memory, pictures, each)
    }

    /// `forward` where nothing sees more than the first `real` ones of these tokens.
    fn forward_first(
        &self,
        ids: &[u32],
        real: usize,
        positions: &[Position],
        mut memory: Option<&mut Memory>,
        pictures: &[(&Sight, usize)],
        mut each: impl FnMut(usize, &Tensor) -> Result<()>,
    ) -> Result<Tensor> {
        let (cfg, n, half) = (&self.cfg, ids.len(), self.cfg.head_dim / 2);
        // They take turns: time, down, right.
        let axis = |i: usize| if i < 3 * cfg.places { i % 3 } else { 0 };
        let angles = |f: fn(f64) -> f64| -> Result<Tensor> {
            let v: Vec<f32> = positions
                .iter()
                .flat_map(|p| (0..half).map(move |i| f(p[axis(i)] as f64 / cfg.theta.powf(i as f64 / half as f64)) as f32))
                .collect();
            Tensor::from_vec(v, (n, half), &self.device)
        };
        let (cos, sin) = (angles(f64::cos)?, angles(f64::sin)?);
        // Here the pairs are (i, i + half), unlike in the image model.
        let turn = |x: &Tensor| -> Result<Tensor> {
            let x32 = x.to_dtype(DType::F32)?;
            let (a, b) = (x32.narrow(3, 0, half)?, x32.narrow(3, half, half)?);
            let new_a = (a.broadcast_mul(&cos)? - b.broadcast_mul(&sin)?)?;
            let new_b = (b.broadcast_mul(&cos)? + a.broadcast_mul(&sin)?)?;
            Tensor::cat(&[new_a, new_b], 3)?.to_dtype(x.dtype())
        };
        let before = match &memory {
            Some(m) if !m.0.is_empty() => m.0[0].0.dim(2)?,
            _ => 0,
        };
        let mut mask = causal_mask(before, n, &self.device)?;
        if real < n {
            let hidden = Tensor::full(f32::NEG_INFINITY, (n, n - real), &self.device)?;
            mask = Tensor::cat(&[mask.narrow(1, 0, before + real)?, hidden], 1)?;
        }

        let rows = Tensor::new(ids, &Device::Cpu)?;
        let mut x = self.embed.index_select(&rows, 0)?.unsqueeze(0)?.to_device(&self.device)?;
        for &(sight, start) in pictures {
            x = put_in(&x, &sight.tokens, start)?;
        }
        for (i, stored) in self.layers.iter().enumerate() {
            let moved;
            let l = if cfg.stream {
                moved = stored.to_device(&self.device)?;
                &moved
            } else {
                stored
            };
            let probe = |tag: &str, t: &Tensor| -> Result<()> {
                if std::env::var("H3_DEBUG_TEXT").is_ok_and(|v| v == "all" || v == i.to_string()) {
                    let flat = t.to_dtype(DType::F32)?.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?;
                    let bad = flat.iter().filter(|v| !v.is_finite()).count();
                    let mean = flat.iter().filter(|v| v.is_finite()).sum::<f32>() / flat.len() as f32;
                    let rms = (flat.iter().filter(|v| v.is_finite()).map(|v| v * v).sum::<f32>() / flat.len() as f32).sqrt();
                    let most = flat.iter().filter(|v| v.is_finite()).fold(0f32, |a, v| a.max(v.abs()));
                    eprintln!("  [{i}] {tag}: mean {mean:.4} rms {rms:.4} max {most:.3} bad {bad}");
                }
                Ok(())
            };
            let y = l.norm1.forward(&x)?;
            probe("norm1", &y)?;
            let split = |t: Tensor, heads| t.reshape((1, n, heads, cfg.head_dim))?.transpose(1, 2);
            let q_raw = l.q.forward(&y)?;
            let k_raw = l.k.forward(&y)?;
            let v_raw = l.v.forward(&y)?;
            probe("q_raw", &q_raw)?;
            probe("k_raw", &k_raw)?;
            probe("v_raw", &v_raw)?;
            let q = turn(&l.q_norm.forward(&split(q_raw, cfg.heads)?)?)?;
            let mut k = turn(&l.k_norm.forward(&split(k_raw, cfg.kv_heads)?)?)?;
            let mut v = split(v_raw, cfg.kv_heads)?;
            probe("k", &k)?;
            probe("v", &v)?;
            if i == 1 {
                let yc = y.to_dtype(DType::F32)?.to_device(&Device::Cpu)?.to_dtype(DType::BF16)?;
                let v_cpu = stored.v.forward(&yc)?;
                probe("v_cpu", &v_cpu)?;
            }
            if let Some(m) = &mut memory {
                if let Some((old_k, old_v)) = m.0.get(i) {
                    (k, v) = (Tensor::cat(&[old_k, &k], 2)?, Tensor::cat(&[old_v, &v], 2)?);
                    m.0[i] = (k.clone(), v.clone());
                } else {
                    m.0.push((k.contiguous()?, v.contiguous()?));
                }
            }
            let out = attend(&q, &k, &v, &mask, cfg.max_scores)?;
            probe("attn_out", &out)?;
            let o = l.o.forward(&out)?;
            probe("o_proj", &o)?;
            x = (x + o)?;
            let y = l.norm2.forward(&x)?;
            probe("norm2", &y)?;
            let gate = l.gate.forward(&y)?;
            probe("gate", &gate)?;
            let up = l.up.forward(&y)?;
            probe("up", &up)?;
            let down = l.down.forward(&(gate.silu()? * up)?)?;
            probe("down", &down)?;
            x = (&x + down)?;
            for &(sight, start) in pictures.iter().filter(|(s, _)| i < s.deep.len()) {
                let more = &sight.deep[i];
                let old = x.narrow(1, start, more.dim(0)?)?.squeeze(0)?;
                x = put_in(&x, &(old + more.to_dtype(x.dtype())?.to_device(&self.device)?)?, start)?;
            }
            each(i, &x)?;
            if n > 1 {
                // What a layer no longer needs is free only once the GPU has caught up.
                self.device.synchronize()?;
            }
            if std::env::var_os("H3_DEBUG_TEXT").is_some() {
                let flat = x.to_dtype(DType::F32)?.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?;
                let bad = flat.iter().filter(|v| !v.is_finite()).count();
                let mean = flat.iter().filter(|v| v.is_finite()).sum::<f32>() / flat.len() as f32;
                let norm = (flat.iter().filter(|v| v.is_finite()).map(|v| v * v).sum::<f32>() / flat.len() as f32).sqrt();
                eprintln!("text layer {i}: mean {mean:.4} rms {norm:.4} bad {bad}");
            }
        }
        Ok(x)
    }
}
