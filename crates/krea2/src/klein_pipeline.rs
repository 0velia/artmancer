//! A prompt in, a picture out, with FLUX.2 Klein, which also edits pictures. Its three
//! models take turns on the GPU.

use std::ops::Range;
use std::path::{Path, PathBuf};
use std::time::Instant;

use candle_core::{DType, Device, Error, Result, Tensor};

use crate::flux2_vae::{Decoder, Encoder};
use crate::klein::Klein;
use crate::laps::note;
use crate::pipeline::{fitting, is_full, shrink, Files, Picture, Preview, Progress};
use crate::qwen21_pipeline::{images, over_white, ToEdit};
use crate::sampling::{self, Asked, Redo, Without};
use crate::text::{Config, Prompts, TextEncoder};
use crate::weights::Weights;
use crate::{conv, lora, noise, vae};

/// Tokens that the image model gets, always.
const LONG: usize = 512;
/// Stands where a short prompt has none.
const FILL: &str = "<|endoftext|>";
const CHANNELS: usize = 128;
/// Pixels to one place of the latent.
const COMPRESSION: usize = 16;
/// How many values the VAE works on at a time.
const STRIPS: [usize; 2] = [1 << 25, 1 << 22];
/// Layers of the text encoder that the image model reads, counted from 1.
const LAYERS: [usize; 3] = [9, 18, 27];

/// Where the answer would come.
const END: &str = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";

fn asked(prompt: &str) -> String {
    format!("<|im_start|>user\n{}", prompt)
}

/// What the text encoder is told, and whether the prompt was too long and lost its end.
fn ids(prompts: &Prompts, prompt: &str) -> Result<(Vec<u32>, bool)> {
    let end = prompts.ids(END)?;
    let mut ids = prompts.ids(&asked(prompt))?;
    let cut = ids.len() + end.len() > LONG;
    ids.truncate(LONG - end.len());
    ids.extend(end);
    Ok((ids, cut))
}

/// Which of those tokens hold these words, `None` if they were cut off or are not there.
fn place(prompts: &Prompts, prompt: &str, words: &str) -> Result<Option<Range<usize>>> {
    prompts.find(&asked(prompt), prompt, words, LONG - prompts.ids(END)?.len())
}

/// Plain Qwen3 4B for the smaller Klein, whose text is 7680 numbers wide, and the 8B for
/// the larger one.
fn reader(width: usize) -> Config {
    Config { hidden: width / LAYERS.len(), select: LAYERS.to_vec(), ..Config::qwen3_4b() }
}

/// The latent of a picture, made by the encoder in this file of a FLUX VAE, with less at a
/// time when the GPU is full.
pub(crate) fn read_picture(vae: &Path, picture: &ToEdit, device: &Device) -> Result<Tensor> {
    let time = Instant::now();
    let picture = picture.in_steps(16)?;
    let solid = ((picture.narrow(1, 3, 1)? + 1.0)? * 0.5)?;
    let picture = over_white(&picture, &solid)?;
    let encoded = |strip, device: &Device| Encoder::load(&mut Weights::open(&[vae])?, strip, device)?.encode(&picture.to_device(device)?);
    let mut latent = None;
    for strip in STRIPS {
        match encoded(strip, device) {
            Err(e) if is_full(&e) => {
                device.synchronize()?;
                note(format!("the GPU is too full to read the image with {strip} values at a time"));
            }
            done => {
                latent = Some(done?);
                break;
            }
        }
    }
    let latent = match latent {
        Some(l) => l,
        None => encoded(STRIPS[0], &Device::Cpu)?.to_device(device)?,
    };
    device.synchronize()?;
    note(format!("the VAE read the image in {:.1} s", time.elapsed().as_secs_f32()));
    Ok(latent)
}

pub struct KleinPipeline {
    files: Files,
    prompts: Prompts,
    model: Klein,
    device: Device,
    loras: Vec<(PathBuf, f64)>,
    /// Words of the prompt that count more than once, and how many times.
    stress: Option<(String, f64)>,
    unwanted: String,
    /// Words to stay away from, and how hard.
    against: Vec<(String, f64)>,
    without: Option<Without>,
    /// The last prompt and what was unwanted, already read.
    read: Vec<(Vec<u32>, Tensor)>,
    /// The latents of the last pictures to edit.
    edited: Vec<(u64, Tensor)>,
}

impl KleinPipeline {
    pub fn load(files: Files, device: &Device, tell: impl FnMut(f32)) -> Result<Self> {
        let model = Klein::load(Weights::open(&[&files.image_model])?, 0, device, tell)?;
        Ok(Self { files, prompts: Prompts::new()?, model, device: device.clone(), loras: Vec::new(), stress: None, unwanted: String::new(), against: Vec::new(), without: None, read: Vec::new(), edited: Vec::new() })
    }

    pub fn files(&self) -> &Files {
        &self.files
    }

    /// Blocks that stayed on the GPU for the last picture.
    pub fn resident(&mut self) -> usize {
        self.model.blocks().resident()
    }

    /// The LoRAs to use from now on, each with its strength.
    pub fn set_loras(&mut self, loras: &[(PathBuf, f64)]) -> Result<()> {
        if self.loras == loras {
            return Ok(());
        }
        self.model.clear_loras();
        self.loras.clear();
        for (path, strength) in loras {
            let name = path.file_name().unwrap_or_default().to_string_lossy();
            let added = lora::open(path).and_then(|l| self.model.add_lora(&l, *strength));
            added.map_err(|e| Error::msg(format!("{name}: {e}")))?;
            self.loras.push((path.clone(), *strength));
        }
        Ok(())
    }

    /// What the pictures should not have, the negative prompt. It only counts with guidance:
    /// the model steers away from these words then, instead of from nothing.
    pub fn set_unwanted(&mut self, words: String) {
        self.unwanted = words;
    }

    /// Keeps these words out of the picture from now on, the harder the larger their weight.
    pub fn set_against(&mut self, words: Vec<(String, f64)>) {
        self.against = words;
    }

    /// These words of the prompt count `weight` times, for a style.
    pub fn set_stress(&mut self, words: Option<(String, f64)>) {
        self.stress = words.filter(|(_, weight)| *weight > 1.0);
    }

    /// Leaves some pictures out in a part of the steps.
    pub fn set_without(&mut self, without: Option<Without>) {
        self.without = without;
    }

    /// What the text encoder makes of each prompt. It is only loaded for new ones.
    fn read(&mut self, wanted: Vec<Vec<u32>>) -> Result<Vec<Tensor>> {
        let known = |ids: &Vec<u32>| self.read.iter().find(|(old, _)| old == ids).map(|(_, t)| t.clone());
        let mut found: Vec<Option<Tensor>> = wanted.iter().map(known).collect();
        if found.iter().any(Option::is_none) {
            self.model.sleep()?;
            let dtype = if self.device.is_cpu() { DType::F32 } else { DType::BF16 };
            let fill = self.prompts.id(FILL)?;
            let reader = TextEncoder::load(reader(self.model.text_width()), &mut Weights::open(&self.files.text_encoder)?, dtype, &self.device)?;
            for (ids, t) in wanted.iter().zip(&mut found).filter(|(_, t)| t.is_none()) {
                *t = Some(reader.encode_filled(ids, fill, LONG)?.flatten_from(2)?);
            }
        }
        let found: Vec<Tensor> = found.into_iter().flatten().collect();
        self.read = wanted.into_iter().zip(found.iter().cloned()).collect();
        self.device.synchronize()?;
        Ok(found)
    }

    /// The latent of a picture to edit.
    fn encode(&mut self, picture: &ToEdit) -> Result<Tensor> {
        let key = picture.key();
        if let Some((_, latent)) = self.edited.iter().find(|(k, _)| *k == key) {
            return Ok(latent.clone());
        }
        self.model.sleep()?;
        let latent = read_picture(&self.files.decoder, picture, &self.device)?;
        self.edited.push((key, latent.clone()));
        Ok(latent)
    }

    /// `edit` has pictures to change or to take things from, instead of a new one from
    /// nothing. `redo` is as with `QwenImage21::picture`.
    ///
    /// `guidance` is how hard it steers away from a picture of nothing, which takes
    /// twice the time: 1 is off, as the usual Klein needs it. `None` when `tell`
    /// returned false. `show` gets a preview after some of the steps.
    #[allow(clippy::too_many_arguments)]
    pub fn picture(
        &mut self,
        prompt: &str,
        edit: &[ToEdit],
        redo: Redo,
        width: usize,
        height: usize,
        steps: usize,
        guidance: f64,
        seed: u64,
        mut tell: impl FnMut(Progress) -> bool,
        mut show: impl FnMut(Preview),
    ) -> Result<Option<Picture>> {
        if !width.is_multiple_of(16) || !height.is_multiple_of(16) {
            candle_core::bail!("both sides must be a multiple of 16, not {width} x {height}")
        }
        let (h, w) = (height / COMPRESSION, width / COMPRESSION);
        redo.check(edit.first().map(|e| (e.width, e.height)), width, height)?;
        if !tell(Progress::Reading) {
            return Ok(None);
        }
        let (words, prompt_was_cut) = ids(&self.prompts, prompt)?;
        let mut wanted = vec![words];
        if guidance != 1.0 {
            wanted.push(ids(&self.prompts, &self.unwanted)?.0);
        }
        // The prompt of the steps that go without some of the pictures.
        let without = self.without.clone().filter(|l| l.is_needed() && l.pictures < edit.len());
        if let Some(l) = &without {
            wanted.push(ids(&self.prompts, &l.prompt)?.0);
        }
        let keys: Vec<u64> = edit.iter().chain(redo.over.map(|o| o.0)).map(ToEdit::key).collect();
        self.edited.retain(|(key, _)| keys.contains(key));
        let edited = edit.iter().map(|e| self.encode(e)).collect::<Result<Vec<_>>>()?;
        if !edit.is_empty() {
            note(format!("editing {}", images(edit.len())));
        }
        let over = redo.over.map(|(p, _)| self.encode(p)).transpose()?;
        let stress = |prompt: &str| match &self.stress {
            Some((words, weight)) => Ok::<_, Error>(place(&self.prompts, prompt, words)?.map(|part| (part, *weight))),
            None => Ok(None),
        };
        let stresses = (stress(prompt)?, without.as_ref().map(|l| stress(&l.prompt)).transpose()?.flatten());
        let kept = redo.kept(over.as_ref().or(edited.first()), 1)?;
        let against = self.against.iter().map(|(w, _)| w.as_str()).collect::<Vec<_>>().join(", ");
        let mut places = Vec::new();
        for (words, weight) in &self.against {
            places.extend(place(&self.prompts, &against, words)?.map(|part| (part, *weight)));
        }
        if !places.is_empty() {
            wanted.push(ids(&self.prompts, &against)?.0);
        }
        let long = wanted.last().map_or(0, Vec::len);
        let mut texts = self.read(wanted)?;
        let against = if places.is_empty() { None } else { texts.pop() };
        // They don't need what fills up a prompt.
        let against = against.map(|t| t.narrow(1, 0, long.min(t.dim(1)?))).transpose()?;
        let against = against.as_ref().map(|t| (t, &places[..]));

        let start = Tensor::from_vec(noise::torch_randn(seed, CHANNELS * h * w), (1, CHANNELS, h, w), &self.device)?;
        // Stays for the previews, so it comes before the blocks are counted, as do the ends.
        let mut decoder = Some(self.decoder(STRIPS[0], &self.device)?);
        conv::quick(&self.device);
        self.model.wake_ends()?;
        // Pictures to edit come along in every block.
        let known: usize = edit.iter().map(|e| e.width * e.height).sum();
        let size = self.model.blocks().block_size();
        self.model.blocks().set_resident(fitting(&self.device, size, width * height + known));
        let device = &self.device;
        // Many of them would cost more time than they are worth.
        let every = steps.div_ceil(12);
        let unwanted = (guidance != 1.0).then(|| (&texts[1], guidance));
        let asked = Asked { text: &texts[0], stress: stresses.0, unwanted, against, edited: &edited };
        let without = without.as_ref().map(|l| (Asked { text: &texts[texts.len() - 1], stress: stresses.1, unwanted, against, edited: &edited[..l.pictures] }, l));
        let latent = sampling::sample_klein(&mut self.model, &start, asked, without, kept.as_ref(), steps, true, |n, guess| {
            let go_on = tell(Progress::Step(n));
            if let (true, true, Some(d), Some(guess)) = (go_on, n < steps && n % every == 0, &decoder, guess) {
                let time = Instant::now();
                // The decoder's own latent has twice the rows and columns.
                match d.smaller(guess, shrink(2 * h, 2 * w)).and_then(|i| Preview::of(&i)) {
                    Ok(p) => {
                        note(format!("a preview took {:.2} s", time.elapsed().as_secs_f32()));
                        show(p);
                    }
                    // Only a preview: the picture itself goes on without them.
                    Err(e) => {
                        note(format!("no more previews: {e}"));
                        decoder = None;
                        let _ = device.synchronize();
                    }
                }
            }
            go_on
        })?;
        self.model.sleep()?;
        let Some(latent) = latent else { return Ok(None) };

        if !tell(Progress::Decoding) {
            return Ok(None);
        }
        let image = self.decode(&latent, decoder)?;
        let (_, _, height, width) = image.dims4()?;
        Ok(Some(Picture { width, height, rgb: vae::to_rgb(&image)?, prompt_was_cut }))
    }

    fn decoder(&self, strip: usize, device: &Device) -> Result<Decoder> {
        Decoder::load(&mut Weights::open(&[&self.files.decoder])?, strip, device)
    }

    /// With less at a time when the GPU is full, and in the end without it: by now the
    /// picture is nearly there, and must not get lost.
    fn decode(&self, latent: &Tensor, mut ready: Option<Decoder>) -> Result<Tensor> {
        for strip in STRIPS {
            let decoder = ready.take().map_or_else(|| self.decoder(strip, &self.device), Ok);
            match decoder.and_then(|d| d.decode(latent)) {
                Err(e) if is_full(&e) => {
                    self.device.synchronize()?;
                    note(format!("the GPU is too full to make the picture with {strip} values at a time"));
                }
                done => return done,
            }
        }
        note("making the picture without the GPU".into());
        self.decoder(STRIPS[0], &Device::Cpu)?.decode(&latent.to_device(&Device::Cpu)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn long_prompts_keep_their_end() -> Result<()> {
        let prompts = Prompts::new()?;
        let (short, cut) = ids(&prompts, "a cat")?;
        assert_eq!(short, [151644, 872, 198, 64, 8251, 151645, 198, 151644, 77091, 198, 151667, 271, 151668, 271]);
        assert!(!cut);
        let (long, cut) = ids(&prompts, &"a cat ".repeat(4000))?;
        assert!(cut && long.len() == LONG);
        assert_eq!(long[LONG - 9..], short[short.len() - 9..]);
        assert_eq!(prompts.id(FILL)?, 151643);
        Ok(())
    }
}
