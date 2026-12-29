//! Turns a few words into a full prompt, with the same Qwen3-VL-4B that reads the
//! prompt for the image model, or with a Qwen3.5, which only writes.

use std::path::PathBuf;
use std::time::Instant;

use candle_core::{DType, Device, Module, Result, Tensor};

use crate::gpu;
use crate::laps::note;
use crate::pipeline::{is_full, ReadPrompt};
use crate::qwen35::{self, Qwen35};
use crate::text::{root, Config, Memory, Norm, Position, Prompts, TextEncoder};
use crate::vision::{self, Eyes, Sight};
use crate::weights::Weights;

/// From the preset "Krea 2 - prompt from an idea" in ComfyUI-Pixaroma (MIT, see
/// assets/pixaroma-LICENSE.txt), which builds on Krea's published expansion prompt.
/// So are the settings of `choose`. The idea follows it.
pub const TASK: &str = include_str!("../assets/enhance.txt");
/// The preset "Krea 2 - prompt from an image" of the same pack, for a reference picture.
const TASK_PICTURE: &str = include_str!("../assets/enhance-picture.txt");
/// Our own: only the pose, or only the surroundings, of a reference picture.
pub const TASK_POSE: &str = include_str!("../assets/enhance-pose.txt");
pub const TASK_PLACE: &str = include_str!("../assets/enhance-place.txt");
/// Our own: the instructions for a video prompt, for MiniMax H3.
pub const TASK_VIDEO: &str = include_str!("../assets/enhance-video.txt");
const PROMPT_FIRST: &str = "\n\nTHE USER ALSO WROTE WHAT THEY WANT, AND THEIR WORDS COME FIRST. The subject, action, place and everything else in their words must be in your paragraph, exactly as they ask. Take only the look from the picture: its medium and style, its colours, its light and mood, and how it treats surfaces, faces and detail. Leave out the people and things in the picture that their words do not ask for.";
const PICTURE_FIRST: &str = "\n\nTHE USER ALSO WROTE WHAT TO CHANGE, AND THE PICTURE COMES FIRST. Describe the picture as above, with the same subject, pose, clothing, setting, style and light, but work the change into it as if it had always been there. If their words say blonde hair and the hair in the picture is black, write blonde hair, and never mention the old colour.";

// With instructions that say themselves what to take from the picture.
const WORDS_WIN: &str = "\n\nWhere the picture and the user's words differ, their words win.";
const PICTURE_WINS: &str = "\n\nWhere the picture and the user's words differ, the picture wins.";

/// A request with what the picture should not have. The writer only sees words, and would
/// otherwise ask for the very thing that the image model is kept away from.
fn without(request: String, avoid: &str) -> String {
    let avoid = avoid.trim();
    if avoid.is_empty() {
        return request;
    }
    format!("{request}\n\nTHE PICTURE MUST STAY AWAY FROM THIS: {avoid}\nNever name it or anything like it in your paragraph. Describe what is there in its place: if an empty background is on that list, fill the background with what belongs to the place in the idea, and if a realistic look is, write of simple shapes and flat colours.")
}

/// A request with what only the image model gets to see, and what to leave to it.
fn knowing(request: String, more: &str) -> String {
    let more = more.trim();
    if more.is_empty() {
        return request;
    }
    format!("{request}\n\nTHIS COUNTS MORE THAN ALL OF THE ABOVE: {more}")
}

/// Which one wins where a reference picture and the user's words differ.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum First {
    Prompt,
    Picture,
}

/// A picture to write from, in rows of RGB bytes.
pub struct Reference {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
    pub first: First,
}

/// Both sides of a picture that the model looks at are a multiple of this. More than
/// about a megapixel only takes longer.
pub const REFERENCE_STEP: usize = 32;

/// The words of a prompt, at least and at most, that the built-in instructions ask for.
pub const USUAL_WORDS: (usize, usize) = (60, 110);

/// The built-in instructions for another length.
fn sized(task: &str, words: (usize, usize)) -> String {
    let (least, most) = words;
    let mut task = task.trim_end().replace("between 60 and 110 words", &format!("between {least} and {most} words"));
    task = task.replace("Stop when you reach 110", &format!("Stop when you reach {most}")).replace("needs about 60", &format!("needs about {least}"));
    if least > USUAL_WORDS.1 {
        // Or it would fill the space with things nobody asked for.
        let more = "Use the length to say more about what is already there: its shapes, surfaces, colours and small details, and how the light falls on each.\n\nWrite ONE flowing paragraph";
        task = task.replacen("Write ONE flowing paragraph", more, 1);
    }
    task
}

/// The instructions for a video prompt, with the length chosen in the app.
pub fn video_task(text: &str, words: (usize, usize)) -> String {
    sized(text, words)
}

/// The instructions, the user's own or the built-in ones, then their words. The
/// length is only for the built-in ones.
fn request(own: Option<&str>, words: (usize, usize), idea: &str, first: Option<First>) -> String {
    let own = own.map(str::trim_end).filter(|t| !t.trim().is_empty());
    let Some(first) = first else { return format!("{}\n{idea}", own.map_or_else(|| sized(TASK, words), String::from)) };
    let task = own.map_or_else(|| sized(TASK_PICTURE, words), String::from);
    if idea.is_empty() {
        let task = task.trim_end_matches("THE USER'S WORDS:").trim_end();
        return format!("{task}\n\nWrite the paragraph for the picture above.");
    }
    let rule = match (own, first) {
        (None, First::Prompt) => PROMPT_FIRST,
        (None, First::Picture) => PICTURE_FIRST,
        (Some(_), First::Prompt) => WORDS_WIN,
        (Some(_), First::Picture) => PICTURE_WINS,
    };
    // Some instructions end with this line already.
    let task = task.trim_end_matches("THE USER'S WORDS:").trim_end();
    format!("{task}{rule}\n\nTHE USER'S WORDS:\n{idea}")
}

/// Tokens it may write: about what the image model reads of a prompt. The built-in
/// instructions ask for much less, the user's own may ask for more.
const MOST: usize = 500;

/// A model that goes on with a text.
pub trait Mind {
    /// What it keeps of the words so far.
    type Memory: Default;

    /// How likely each word of the list is to come after `ids`, not yet as a
    /// probability. A picture takes the place of the tokens from the given one on.
    fn score(&self, ids: &[u32], positions: &[Position], picture: Option<(&Sight, usize)>, memory: &mut Self::Memory) -> Result<Vec<f32>>;

    /// The same for plain words, of which `before` are in the memory.
    fn next(&self, ids: &[u32], before: usize, memory: &mut Self::Memory) -> Result<Vec<f32>> {
        let positions: Vec<Position> = (before..before + ids.len()).map(|p| [p; 3]).collect();
        self.score(ids, &positions, None, memory)
    }

    /// The same for the start of a request, with a picture in the place of the
    /// tokens from `at` on. Also says which position comes next.
    fn next_after(&self, ids: &[u32], sight: &Sight, at: usize, memory: &mut Self::Memory) -> Result<(Vec<f32>, usize)> {
        let positions = vision::positions(&[(sight, at)], ids.len());
        let next = positions.last().map_or(0, |p| p[0] + 1);
        Ok((self.score(ids, &positions, Some((sight, at)), memory)?, next))
    }
}

pub struct Writer {
    model: TextEncoder,
    norm: Norm,
    /// One row for each word of the list. Also in main memory, when the GPU has no room.
    head: Tensor,
}

impl Writer {
    pub fn load(cfg: Config, w: &mut Weights, dtype: DType, device: &Device) -> Result<Self> {
        let (root, count, eps) = (root(w)?, cfg.layers, cfg.eps);
        let norm = Norm { scale: w.take(&format!("{root}.norm.weight"), DType::F32)?.to_device(device)?, eps };
        let own = if w.has("lm_head.weight") { Some(w.take("lm_head.weight", dtype)?) } else { None };
        let model = TextEncoder::load_layers(cfg, w, count, dtype, device)?;
        // Most files leave it out, because it is the same as the word table.
        let head = own.unwrap_or_else(|| model.embed.clone());
        let head = match head.to_device(device) {
            Err(e) if is_full(&e) => head.to_dtype(DType::F32)?,
            head => head?,
        };
        Ok(Self { model, norm, head })
    }
}

impl Mind for Writer {
    type Memory = Memory;

    fn score(&self, ids: &[u32], positions: &[Position], picture: Option<(&Sight, usize)>, memory: &mut Memory) -> Result<Vec<f32>> {
        let x = self.model.forward(ids, positions, Some(memory), picture.as_slice(), |_, _| Ok(()))?;
        let x = self.norm.forward(&x.narrow(1, ids.len() - 1, 1)?)?.squeeze(0)?;
        let x = x.to_device(self.head.device())?.to_dtype(self.head.dtype())?;
        x.matmul(&self.head.t()?)?.squeeze(0)?.to_dtype(DType::F32)?.to_vec1()
    }
}

/// How a model wants its words.
struct Speech {
    prompts: Prompts,
    /// Before the answer.
    start: &'static str,
}

impl Speech {
    /// `each` sees the text so far and returns false to stop.
    fn write<M: Mind>(&self, mind: &M, request: &str, sight: Option<&Sight>, seed: u64, mut each: impl FnMut(&str) -> bool) -> Result<Option<String>> {
        let prompts = &self.prompts;
        let ends = [prompts.id("<|im_end|>")?, prompts.id("<|endoftext|>")?];
        let mut start = prompts.ids("<|im_start|>user\n")?;
        let picture = start.len() + 1;
        if let Some(s) = sight {
            start.push(prompts.id("<|vision_start|>")?);
            start.extend(std::iter::repeat_n(prompts.id("<|image_pad|>")?, s.tokens.dim(0)?));
            start.push(prompts.id("<|vision_end|>")?);
        }
        start.extend(prompts.ids(&format!("{request}<|im_end|>\n<|im_start|>assistant\n{}", self.start))?);
        let (mut memory, mut random) = (M::Memory::default(), Random(seed));
        let mut words = Vec::new();
        let (mut scores, after) = match sight {
            Some(s) => mind.next_after(&start, s, picture, &mut memory)?,
            None => (mind.next(&start, 0, &mut memory)?, start.len()),
        };
        while words.len() < MOST {
            let word = choose(&mut scores, &words, random.next());
            if ends.contains(&word) {
                break;
            }
            words.push(word);
            if !each(prompts.words(&words)?.trim()) {
                return Ok(None);
            }
            scores = mind.next(&[word], after + words.len() - 1, &mut memory)?;
        }
        Ok(Some(prompts.words(&words)?.trim().to_string()))
    }
}

pub struct Enhanced {
    pub text: String,
    /// Already read for the image model too, if the writer is its text encoder: then
    /// that does not have to be loaded again.
    pub read: Option<ReadPrompt>,
}

/// Writes a full prompt from an idea, a picture or both. `task` has the user's own
/// instructions, `words` is the length for the built-in ones, `avoid` is what the picture should not have,
/// and `more` what the writer must know besides. `None` when `each` stopped it.
#[allow(clippy::too_many_arguments)]
pub fn enhance(
    text_encoder: &[PathBuf],
    task: Option<&str>,
    words: (usize, usize),
    idea: &str,
    avoid: &str,
    more: &str,
    reference: Option<&Reference>,
    seed: u64,
    device: &Device,
    each: impl FnMut(&str) -> bool,
) -> Result<Option<Enhanced>> {
    let dtype = if device.is_cpu() { DType::F32 } else { DType::BF16 };
    let own = qwen35::is_here(&Weights::open(text_encoder)?);
    // The eyes leave before the rest needs the room.
    let eyes = if own { vision::Config::qwen35() } else { vision::Config::qwen3_vl_4b() };
    let sight = reference.map(|r| see(text_encoder, eyes, r, device)).transpose()?;
    let request = knowing(without(request(task, words, idea.trim(), reference.map(|r| r.first)), avoid), more);
    device.synchronize()?;
    let start = Instant::now();
    if own {
        let mut w = Weights::open(text_encoder)?;
        let mind = Qwen35::load(qwen35::Config::usual(), &mut w, device)?;
        device.synchronize()?;
        loaded(&w, start);
        beside(device);
        // The empty thought tells it to answer at once.
        let speech = Speech { prompts: Prompts::qwen35()?, start: "<think>\n\n</think>\n\n" };
        let text = speech.write(&mind, &request, sight.as_ref(), seed, each)?;
        drop(mind);
        device.synchronize()?;
        return Ok(text.map(|text| Enhanced { text, read: None }));
    }
    let mut w = Weights::open(text_encoder)?;
    let writer = Writer::load(Config::qwen3_vl_4b(), &mut w, dtype, device)?;
    device.synchronize()?;
    loaded(&w, start);
    beside(device);
    let speech = Speech { prompts: Prompts::new()?, start: "" };
    let Some(text) = speech.write(&writer, &request, sight.as_ref(), seed, each)? else { return Ok(None) };
    let (ids, _) = speech.prompts.encode(&text, &[])?;
    let read = ReadPrompt { model: text_encoder.to_vec(), context: writer.model.encode(&ids)?, ids, seen: Vec::new() };
    drop(writer);
    device.synchronize()?;
    Ok(Some(Enhanced { text, read: Some(read) }))
}

fn loaded(w: &Weights, start: Instant) {
    let time = [start.elapsed(), w.time.reading, w.time.converting].map(|t| t.as_secs_f32());
    note(format!("the writer was loaded in {:.1} s: reading its matrices {:.1} s, converting {:.1} s", time[0], time[1], time[2]));
}

fn beside(device: &Device) {
    if let Some((free, _)) = gpu::memory(device) {
        note(format!("{:.1} GB free beside the writer", free as f64 / 1e9));
    }
}

fn see(text_encoder: &[PathBuf], cfg: vision::Config, r: &Reference, device: &Device) -> Result<Sight> {
    let eyes = Eyes::load(cfg, &mut Weights::open(text_encoder)?, device)?;
    let x = Tensor::from_slice(&r.rgb, (r.height, r.width, 3), device)?.permute((2, 0, 1))?.contiguous()?;
    eyes.look(&((x.to_dtype(DType::F32)? / 127.5)? - 1.0)?)
}

/// Picks the next word: a little less likely if it was there before, then one of
/// the best 64, none below a twentieth of the best, and only the likeliest that
/// make up 95% together. Low temperature, or the model starts to invent things.
fn choose(scores: &mut [f32], before: &[u32], random: f32) -> u32 {
    const TEMPERATURE: f32 = 0.3;
    let mut seen = before.to_vec();
    seen.sort_unstable();
    seen.dedup();
    for w in seen {
        let s = &mut scores[w as usize];
        *s = if *s > 0.0 { *s / 1.05 } else { *s * 1.05 };
    }
    let mut best: Vec<u32> = (0..scores.len() as u32).collect();
    let order = |a: &u32, b: &u32| scores[*b as usize].total_cmp(&scores[*a as usize]);
    if best.len() > 64 {
        best.select_nth_unstable_by(63, order);
        best.truncate(64);
    }
    best.sort_unstable_by(order);
    let top = scores[best[0] as usize];
    let chance: Vec<f32> = best.iter().map(|w| ((scores[*w as usize] - top) / TEMPERATURE).exp()).collect();
    let all: f32 = chance.iter().sum();
    let (mut kept, mut sum) = (0, 0.0);
    for c in &chance {
        if kept > 0 && (sum >= 0.95 * all || *c < 0.05) {
            break;
        }
        sum += c;
        kept += 1;
    }
    let mut left = random * sum;
    for (w, c) in best.iter().zip(&chance[..kept]) {
        left -= c;
        if left < 0.0 {
            return *w;
        }
    }
    best[kept - 1]
}

/// SplitMix64, as numbers from 0 to 1.
struct Random(u64);

impl Random {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 40) as f32 / (1 << 24) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn requests() -> Result<()> {
        let request = |own, idea, first| super::request(own, USUAL_WORDS, idea, first);
        assert_eq!(request(None, "a cat", None), format!("{}\na cat", TASK.trim_end()));
        assert_eq!(request(Some("Mine.\n"), "a cat", None), "Mine.\na cat");
        assert_eq!(request(Some("  "), "a cat", None), request(None, "a cat", None));
        assert!(!request(None, "", Some(First::Prompt)).contains("USER"));
        assert_eq!(without("a cat".into(), " "), "a cat");
        assert!(without("a cat".into(), "text, fish").starts_with("a cat\n\nTHE PICTURE MUST STAY AWAY FROM THIS: text, fish\n"));
        let both = [First::Prompt, First::Picture].map(|f| request(Some("Mine."), "blonde hair", Some(f)));
        assert!(both[0].contains("their words win") && both[1].contains("the picture wins"));
        let usual = [First::Prompt, First::Picture].map(|f| request(None, "blonde hair", Some(f)));
        assert!(usual[0].contains("THEIR WORDS COME FIRST") && usual[1].contains("THE PICTURE COMES FIRST"));
        for task in [TASK_POSE, TASK_PLACE] {
            for r in [request(Some(task), "a knight", None), request(Some(task), "a knight", Some(First::Prompt))] {
                assert!(r.matches("THE USER'S WORDS:").count() == 1 && r.ends_with("THE USER'S WORDS:\na knight"));
            }
            assert!(!request(Some(task), "", Some(First::Prompt)).contains("THE USER'S WORDS:"));
        }
        assert!(both.iter().all(|r| r.starts_with("Mine.") && r.ends_with("\nblonde hair")));
        let ids = Prompts::new()?.ids("<|vision_start|><|image_pad|><|vision_end|>")?;
        assert_eq!(ids, [151_652, 151_655, 151_653]);
        let ids = Prompts::qwen35()?.ids("<|vision_start|><|image_pad|><|vision_end|><|im_end|>")?;
        assert_eq!(ids, [248_053, 248_056, 248_054, Prompts::qwen35()?.id("<|im_end|>")?]);
        Ok(())
    }

    #[test]
    fn asks_for_a_length() {
        for (task, places) in [(TASK, 2), (TASK_PICTURE, 4)] {
            assert_eq!(sized(task, USUAL_WORDS), task.trim_end());
            let long = sized(task, (151, 252));
            assert_eq!(long.matches("151").count() + long.matches("252").count(), places);
            assert!(!long.contains("110") && !long.contains("60") && long.contains("Use the length"));
        }
        assert_eq!(super::request(Some("Mine, 60 words."), (150, 250), "a cat", None), "Mine, 60 words.\na cat");
    }

    #[test]
    fn chooses_among_the_likely_words() {
        let mut counts = [0; 5];
        let mut random = Random(7);
        for _ in 0..4000 {
            counts[choose(&mut [1.0, 2.0, 1.8, -3.0, 1.5], &[], random.next()) as usize] += 1;
        }
        // exp(-0.2 / 0.3) = 0.51 and exp(-0.5 / 0.3) = 0.19 times as often as the
        // best; the others are too unlikely.
        assert!(counts[0] == 0 && counts[3] == 0, "{counts:?}");
        assert!((2200..2500).contains(&counts[1]) && (1100..1320).contains(&counts[2]) && (380..520).contains(&counts[4]), "{counts:?}");
        // One that was there before loses a close race.
        assert_eq!(choose(&mut [2.0, 1.95], &[0], 0.0), 1);
    }
}
