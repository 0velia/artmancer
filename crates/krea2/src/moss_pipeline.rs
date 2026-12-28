//! A prompt in, a picture out, with MOSS-Image. Its three models take turns on the GPU.

use std::ops::Range;
use std::path::PathBuf;
use std::time::Instant;

use candle_core::{Device, Error, Result, Tensor};

use crate::flux2_vae::Decoder;
use crate::klein_pipeline::read_picture;
use crate::laps::note;
use crate::moss::Moss;
use crate::pipeline::{fitting, is_full, shrink, Files, Picture, Preview, Progress};
use crate::qwen35::{Config, Qwen35};
use crate::sampling::{self, Redo, MOSS_COMPRESSION};
use crate::text::Prompts;
use crate::weights::Weights;
use crate::{conv, lora, noise, vae};

const LONGEST: usize = 4096;
const WIDTH: usize = 4096;
const CHANNELS: usize = 128;
/// How many values the decoder works on at a time.
const STRIPS: [usize; 2] = [1 << 25, 1 << 22];

/// Where the answer would come.
const END: &str = "<|im_end|>\n<|im_start|>assistant\n<think>\n";

fn asked(prompt: &str) -> String {
    format!("<|im_start|>user\n{}", prompt.trim())
}

/// What the text encoder is told, with room for the answer that it never writes.
fn ids(prompts: &Prompts, prompt: &str) -> Result<(Vec<u32>, bool)> {
    let end = prompts.ids(END)?;
    let mut ids = prompts.ids(&asked(prompt))?;
    let cut = ids.len() + end.len() > LONGEST;
    ids.truncate(LONGEST - end.len());
    ids.extend(end);
    Ok((ids, cut))
}

/// Which of those tokens hold these words, `None` if they were cut off or are not there.
fn place(prompts: &Prompts, prompt: &str, words: &str) -> Result<Option<Range<usize>>> {
    prompts.find(&asked(prompt), prompt.trim(), words, LONGEST - prompts.ids(END)?.len())
}

pub struct MossImage {
    files: Files,
    prompts: Prompts,
    moss: Moss,
    device: Device,
    loras: Vec<(PathBuf, f64)>,
    /// Words of the prompt that count more than once, and how many times.
    stress: Option<(String, f64)>,
    unwanted: String,
    /// Words to stay away from, and how hard.
    against: Vec<(String, f64)>,
    /// The last prompt and what was unwanted, already read.
    read: Vec<(Vec<u32>, Tensor)>,
    /// The latent of the last picture to start from.
    began: Option<(u64, Tensor)>,
}

impl MossImage {
    pub fn load(files: Files, device: &Device, tell: impl FnMut(f32)) -> Result<Self> {
        let moss = Moss::load(Weights::open(&[&files.image_model])?, 0, device, tell)?;
        Ok(Self { files, prompts: Prompts::qwen35()?, moss, device: device.clone(), loras: Vec::new(), stress: None, unwanted: String::new(), against: Vec::new(), read: Vec::new(), began: None })
    }

    pub fn files(&self) -> &Files {
        &self.files
    }

    /// Blocks that stayed on the GPU for the last picture.
    pub fn resident(&mut self) -> usize {
        self.moss.blocks().resident()
    }

    /// The LoRAs to use from now on, each with its strength.
    pub fn set_loras(&mut self, loras: &[(PathBuf, f64)]) -> Result<()> {
        if self.loras == loras {
            return Ok(());
        }
        self.moss.clear_loras();
        self.loras.clear();
        for (path, strength) in loras {
            let name = path.file_name().unwrap_or_default().to_string_lossy();
            let added = lora::open(path).and_then(|l| self.moss.add_lora(&l, *strength));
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

    /// What the text encoder makes of each prompt. It is only loaded for new ones.
    fn read(&mut self, wanted: Vec<Vec<u32>>) -> Result<Vec<Tensor>> {
        let known = |ids: &Vec<u32>| self.read.iter().find(|(old, _)| old == ids).map(|(_, t)| t.clone());
        let mut found: Vec<Option<Tensor>> = wanted.iter().map(known).collect();
        if found.iter().any(Option::is_none) {
            self.moss.sleep()?;
            let reader = Qwen35::reader(Config::usual(), &mut Weights::open(&self.files.text_encoder)?, &self.device)?;
            for (ids, t) in wanted.iter().zip(&mut found).filter(|(_, t)| t.is_none()) {
                let read = reader.encode(ids)?;
                if read.dim(2)? != WIDTH {
                    candle_core::bail!("MOSS-Image reads prompts with Qwen3.5 9B, and this text encoder is another size")
                }
                *t = Some(read);
            }
        }
        let found: Vec<Tensor> = found.into_iter().flatten().collect();
        self.read = wanted.into_iter().zip(found.iter().cloned()).collect();
        self.device.synchronize()?;
        Ok(found)
    }

    /// `redo` starts from an older picture, or makes a part of it new.
    ///
    /// `guidance` is how hard it steers away from a picture of nothing, which takes
    /// twice the time: 1 is off, for the LoRAs that need few steps. `None` when `tell`
    /// returned false. `show` gets a preview after some of the steps.
    #[allow(clippy::too_many_arguments)]
    pub fn picture(
        &mut self,
        prompt: &str,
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
        redo.check(None, width, height)?;
        crate::laps::doing("Preparing: turning your words into tokens");
        if !tell(Progress::Reading) {
            return Ok(None);
        }
        let (words, prompt_was_cut) = ids(&self.prompts, prompt)?;
        let mut wanted = vec![words];
        if guidance != 1.0 {
            wanted.push(ids(&self.prompts, &self.unwanted)?.0);
        }
        if let Some((picture, key)) = redo.over.map(|(p, _)| (p, p.key())).filter(|(_, key)| self.began.as_ref().is_none_or(|b| b.0 != *key)) {
            self.moss.sleep()?;
            self.began = Some((key, read_picture(&self.files.decoder, picture, &self.device)?));
        }
        let stress = match &self.stress {
            Some((words, weight)) => place(&self.prompts, prompt, words)?.map(|part| (part, *weight)),
            None => None,
        };
        let kept = redo.kept(self.began.as_ref().map(|b| &b.1), 1)?;
        let against = self.against.iter().map(|(w, _)| w.as_str()).collect::<Vec<_>>().join(", ");
        let mut places = Vec::new();
        for (words, weight) in &self.against {
            places.extend(place(&self.prompts, &against, words)?.map(|part| (part, *weight)));
        }
        if !places.is_empty() {
            wanted.push(ids(&self.prompts, &against)?.0);
        }
        crate::laps::doing("Text encoder: turns the prompt into what the image model understands (loaded from disk if needed)");
        let mut texts = self.read(wanted)?;
        let against = if places.is_empty() { None } else { texts.pop() };
        let against = against.as_ref().map(|t| (t, &places[..]));

        let (h, w) = (height / MOSS_COMPRESSION, width / MOSS_COMPRESSION);
        let start = Tensor::from_vec(noise::torch_randn(seed, CHANNELS * h * w), (1, CHANNELS, h, w), &self.device)?;
        // Stays for the previews, so it comes before the blocks are counted, as do the ends.
        let mut decoder = Some(self.decoder(STRIPS[0], &self.device)?);
        conv::quick(&self.device);
        crate::laps::doing("Image model: moving its parts onto the graphics card");
        self.moss.wake_ends()?;
        let size = self.moss.blocks().block_size();
        self.moss.blocks().set_resident(fitting(&self.device, size, width * height));
        let device = &self.device;
        // Fifty of them would cost more time than they are worth.
        let every = steps.div_ceil(12);
        let unwanted = texts.get(1).map(|t| (t, guidance));
        let latent = sampling::sample_moss(&mut self.moss, &start, &texts[0], stress, against, unwanted, kept.as_ref(), steps, true, |n, guess| {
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
        self.moss.sleep()?;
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
        let prompts = Prompts::qwen35()?;
        let (short, cut) = ids(&prompts, " a cat ")?;
        assert!(!cut && short == ids(&prompts, "a cat")?.0);
        // <|im_start|>user, a line, <|im_end|>, and <think> with a line at the end.
        assert_eq!((short[0], short[short.len() - 2]), (248045, 248068));
        let (long, cut) = ids(&prompts, &"a cat ".repeat(4000))?;
        assert!(cut && long.len() == LONGEST);
        assert_eq!(long[LONGEST - 6..], short[short.len() - 6..]);
        Ok(())
    }

    #[test]
    fn finds_a_style_in_the_prompt() -> Result<()> {
        let prompts = Prompts::qwen35()?;
        let style = "A loose watercolor painting, 夜 café";
        let prompt = format!(" {style}, showing a cat ");
        let there = place(&prompts, &prompt, style)?.expect("it is there");
        assert_eq!(ids(&prompts, &prompt)?.0[there], prompts.ids(style)?);
        assert!(place(&prompts, "a cat", style)?.is_none());
        Ok(())
    }
}
