//! A prompt in, a picture out, with Krea 2. The three models take turns on the GPU.

use std::path::PathBuf;
use std::time::Instant;

use candle_core::quantized::GgmlDType;
use candle_core::{DType, Device, Error, Result, Tensor};

use crate::dit::{self, Dit};
use crate::laps::note;
use crate::qwen21_pipeline::{images, over_white, ToEdit, EDIT_STEP};
use crate::sampling::Redo;
use crate::text::{self, Prompts, TextEncoder, PICTURE};
use crate::vae::{self, Decoder, Encoder};
use crate::vision::{self, Eyes, Sight};
use crate::weights::Weights;
use crate::{conv, gpu, lora, noise, sampling, variety};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Files {
    pub image_model: PathBuf,
    /// One file, or the parts of a split one.
    pub text_encoder: Vec<PathBuf>,
    pub decoder: PathBuf,
}

#[derive(Clone, Copy, Debug)]
pub struct Memory {
    /// How the image model is compressed, or `None` for its full size.
    pub squeeze: Option<GgmlDType>,
    /// Blocks of the image model, of 28, that stay on the GPU during a picture,
    /// or `None` for as many as fit.
    pub resident: Option<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Progress {
    Reading,
    /// Steps done.
    Step(usize),
    Decoding,
}

/// The size may be twice what was asked for: some decoders do that.
pub struct Picture {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
    /// The prompt was longer than the model reads.
    pub prompt_was_cut: bool,
}

/// A small, early look at a picture.
pub struct Preview {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
}

/// About how many latent pixels a preview has: small enough to cost next to nothing.
const PREVIEW: usize = 4000;

/// How many times smaller a latent of this size becomes for a preview.
pub(crate) fn shrink(h: usize, w: usize) -> usize {
    (((h * w) as f64 / PREVIEW as f64).sqrt().round() as usize).max(1)
}

impl Preview {
    pub(crate) fn of(image: &Tensor) -> Result<Self> {
        let (_, _, height, width) = image.dims4()?;
        Ok(Self { width, height, rgb: vae::to_rgb(image)? })
    }
}

fn preview(decoder: &Decoder, latent: &Tensor) -> Result<Preview> {
    let (_, _, h, w) = latent.dims4()?;
    let shrink = shrink(h, w);
    let small = if shrink > 1 { latent.avg_pool2d(shrink)? } else { latent.clone() };
    Preview::of(&decoder.decode(&small, usize::MAX)?)
}

/// What the text encoder made of a prompt.
pub struct ReadPrompt {
    /// The files of the text encoder.
    pub model: Vec<PathBuf>,
    pub ids: Vec<u32>,
    /// The keys of the pictures among them.
    pub seen: Vec<u64>,
    pub context: Tensor,
}

/// A picture to edit, or to take things from. Krea 2 needs a LoRA that taught it how, such
/// as the Identity Edit ones by conradlocke.
pub struct Beside {
    /// What goes beside the new picture: of its size, or smaller. Both sides are a multiple
    /// of 16.
    pub pixels: ToEdit,
    /// What the text encoder sees of it. Both sides are a multiple of 32.
    pub view: ToEdit,
    /// How many times the new picture looks at it, as the LoRA needs it. At 0 only the text
    /// encoder does, which needs no LoRA and keeps less of it.
    pub pull: usize,
    /// Which squares of 16 of `pixels` the image model sees, row by row. All without it.
    pub mask: Option<Vec<bool>>,
}

pub struct Krea2 {
    files: Files,
    prompts: Prompts,
    dit: Dit,
    device: Device,
    dtype: DType,
    resident: Option<usize>,
    loras: Vec<(PathBuf, f64)>,
    variety: f64,
    /// Words of the prompt that count more, and how much.
    stress: Option<(String, f64)>,
    /// Words to stay away from, and how hard.
    against: Vec<(String, f64)>,
    /// What the text encoder made of the last ones.
    avoided: Option<(Vec<u32>, Tensor)>,
    /// The last prompt, already read.
    read: Option<ReadPrompt>,
    /// The latents of the last pictures to edit.
    edited: Vec<(u64, Tensor)>,
}

/// Blocks that fit beside the work itself, which needs about 2.5 GB and 1 GB
/// more for every million pixels. A careful guess for the first step: after it,
/// `Stack::adapt` knows better.
pub(crate) fn fitting(device: &Device, block: usize, pixels: usize) -> usize {
    let Some((free, _)) = gpu::memory(device) else { return usize::MAX };
    let work = 2_500_000_000 + 1_000 * pixels;
    free.saturating_sub(work) / block.max(1)
}

pub fn is_full(e: &Error) -> bool {
    let e = e.to_string().to_lowercase();
    e.contains("out_of_memory") || e.contains("out of memory")
}

/// How much the decoder does at a time, inside its layers and in latent pixels.
const PARTS: [(usize, usize); 2] = [(1 << 25, 1 << 14), (1 << 23, 1 << 12)];

/// Colours on white, where the picture is not solid.
fn colours(picture: &Tensor) -> Result<Tensor> {
    over_white(picture, &((picture.narrow(1, 3, 1)? + 1.0)? * 0.5)?)
}

impl Krea2 {
    pub fn load(files: Files, memory: Memory, device: &Device, tell: impl FnMut(f32)) -> Result<Self> {
        let dtype = if device.is_cpu() { DType::F32 } else { DType::BF16 };
        let prompts = Prompts::new()?;
        let weights = Weights::open(&[&files.image_model])?;
        let dit = Dit::load(dit::Config::krea2(), weights, dtype, memory.squeeze, memory.resident.unwrap_or(0), device, tell)?;
        Ok(Self { files, prompts, dit, device: device.clone(), dtype, resident: memory.resident, loras: Vec::new(), variety: 0.0, stress: None, against: Vec::new(), avoided: None, read: None, edited: Vec::new() })
    }

    pub fn files(&self) -> &Files {
        &self.files
    }

    /// Uses this if the next prompt is the same one, and was read by the same model.
    pub fn remember(&mut self, read: ReadPrompt) {
        self.read = Some(read);
    }

    /// Blocks that stayed on the GPU for the last picture.
    pub fn resident(&mut self) -> usize {
        self.dit.blocks().resident()
    }

    /// The LoRAs to use from now on, each with its strength.
    pub fn set_loras(&mut self, loras: &[(PathBuf, f64)]) -> Result<()> {
        if self.loras == loras {
            return Ok(());
        }
        self.dit.clear_loras();
        self.loras.clear();
        for (path, strength) in loras {
            let name = path.file_name().unwrap_or_default().to_string_lossy();
            let added = lora::open(path).and_then(|l| self.dit.add_lora(&l, *strength));
            added.map_err(|e| Error::msg(format!("{name}: {e}")))?;
            self.loras.push((path.clone(), *strength));
        }
        Ok(())
    }

    /// Follows the prompt more closely than usual from now on, from 0 (not) to 2.
    pub fn set_boost(&mut self, strength: f64) {
        self.dit.boost = strength;
    }

    /// Lets seeds differ more from now on, from 0 (as the model is) to 3.
    pub fn set_variety(&mut self, strength: f64) {
        self.variety = strength;
    }

    /// From now on, these words count this many times, wherever they are in a prompt.
    pub fn set_stress(&mut self, words: Option<(String, f64)>) {
        self.stress = words.filter(|(_, weight)| *weight > 1.0);
    }

    /// Keeps these words out of the picture from now on, the harder the larger their weight.
    pub fn set_against(&mut self, words: Vec<(String, f64)>) {
        self.against = words;
    }

    /// What the text encoder makes of these tokens, with the pictures in `edit` among them.
    /// Those in `avoid` are read as well while it is there, for `avoided`.
    fn read(&mut self, ids: Vec<u32>, edit: &[Beside], avoid: Option<Vec<u32>>) -> Result<Tensor> {

        let seen: Vec<u64> = edit.iter().map(|e| e.view.key()).collect();
        let old = self.read.take().filter(|old| old.ids == ids && old.seen == seen && old.model == self.files.text_encoder);
        let avoid = avoid.filter(|ids| self.avoided.as_ref().is_none_or(|a| a.0 != *ids));
        let context = if let (Some(old), None) = (&old, &avoid) {
            old.context.clone()
        } else {
            self.dit.sleep()?;
            let sights = if edit.is_empty() || old.is_some() { Vec::new() } else { self.see(&ids, edit)? };
            let mut w = Weights::open(&self.files.text_encoder)?;
            let encoder = TextEncoder::load(text::Config::qwen3_vl_4b(), &mut w, self.dtype, &self.device)?;
            if let Some(ids) = avoid {
                let context = encoder.encode(&ids)?;
                self.avoided = Some((ids, context));
            }
            match old {
                Some(old) => old.context,
                None => encoder.encode_seeing(&ids, &sights)?,
            }
        };
        self.read = Some(ReadPrompt { model: self.files.text_encoder.clone(), ids, seen, context: context.clone() });
        self.device.synchronize()?;
        Ok(context)
    }

    /// What the eyes of the text encoder make of the pictures, each with its first token.
    fn see(&self, ids: &[u32], edit: &[Beside]) -> Result<Vec<(Sight, usize)>> {
        let time = Instant::now();
        let mark = self.prompts.id(PICTURE)?;
        // Something stands between any two of them.
        let starts = (1..ids.len()).filter(|i| ids[*i] == mark && ids[i - 1] != mark);
        let eyes = Eyes::load(vision::Config::qwen3_vl_4b(), &mut Weights::open(&self.files.text_encoder)?, &self.device)?;
        let look = |(e, at): (&Beside, usize)| Ok((eyes.look(&colours(&e.view.tensor()?)?.squeeze(0)?)?, at));
        let sights = edit.iter().zip(starts).map(look).collect::<Result<Vec<_>>>()?;
        drop(eyes);
        self.device.synchronize()?;
        note(format!("the text encoder looked at {} for {:.1} s", images(edit.len()), time.elapsed().as_secs_f32()));
        Ok(sights)
    }

    /// The latent of a picture to edit, with less at a time when the GPU is full.
    fn encode(&mut self, picture: &ToEdit) -> Result<Tensor> {
        let key = picture.key();
        if let Some((_, latent)) = self.edited.iter().find(|(k, _)| *k == key) {
            return Ok(latent.clone());
        }
        self.dit.sleep()?;
        let time = Instant::now();
        let pixels = colours(&picture.in_steps(16)?)?;
        let encoded = |strip, area, device: &Device| Encoder::load(&mut Weights::open(&[&self.files.decoder])?, strip, device)?.encode(&pixels, area);
        let mut latent = None;
        for (strip, area) in PARTS {
            match encoded(strip, area, &self.device) {
                Err(e) if is_full(&e) => {
                    self.device.synchronize()?;
                    note(format!("the GPU is too full to read the image with {area} latent pixels at a time"));
                }
                done => {
                    latent = Some(done?);
                    break;
                }
            }
        }
        let latent = match latent {
            Some(l) => l,
            None => encoded(PARTS[0].0, PARTS[0].1, &Device::Cpu)?.to_device(&self.device)?,
        };
        self.device.synchronize()?;
        note(format!("the VAE read the image in {:.1} s", time.elapsed().as_secs_f32()));
        self.edited.push((key, latent.clone()));
        Ok(latent)
    }

    /// `edit` has pictures to change or to take things from, instead of a new one from
    /// nothing: the scene first, then what goes into it.
    ///
    /// `redo` makes only a part of an older picture new, or starts from one. What stays is
    /// only nearly as before: whoever needs it exact puts the old pixels back.
    ///
    /// `None` when `tell` returned false, which stops the work. `show` gets a
    /// preview after each step but the last.
    #[allow(clippy::too_many_arguments)]
    pub fn picture(
        &mut self,
        prompt: &str,
        edit: &[Beside],
        redo: Redo,
        width: usize,
        height: usize,
        steps: usize,
        seed: u64,
        mut tell: impl FnMut(Progress) -> bool,
        mut show: impl FnMut(Preview),
    ) -> Result<Option<Picture>> {
        if !width.is_multiple_of(16) || !height.is_multiple_of(16) {
            candle_core::bail!("both sides must be a multiple of 16, not {width} x {height}")
        }
        let (h, w) = (height / sampling::COMPRESSION, width / sampling::COMPRESSION);
        redo.check(edit.first().map(|e| (e.pixels.width, e.pixels.height)), width, height)?;
        crate::laps::doing("Preparing: turning your words into tokens");
        if !tell(Progress::Reading) {
            return Ok(None);
        }
        let seen: Vec<usize> = edit.iter().map(|e| e.view.width * e.view.height / (EDIT_STEP * EDIT_STEP)).collect();
        let (ids, prompt_was_cut) = self.prompts.encode(prompt, &seen)?;
        let beside = || edit.iter().filter(|e| e.pull > 0);
        let keys: Vec<u64> = beside().map(|e| &e.pixels).chain(redo.over.map(|o| o.0)).map(ToEdit::key).collect();
        self.edited.retain(|(key, _)| keys.contains(key));
        let edited = beside().map(|e| Ok((self.encode(&e.pixels)?, e.pull, e.mask.clone()))).collect::<Result<Vec<_>>>()?;
        let over = redo.over.map(|(p, _)| self.encode(p)).transpose()?;
        // Four latent pixels for each square.
        let kept = redo.kept(over.as_ref().or(edited.first().map(|e| &e.0)), 2)?;
        let against = self.against.iter().map(|(w, _)| w.as_str()).collect::<Vec<_>>().join(", ");
        let mut places = Vec::new();
        for (words, weight) in &self.against {
            places.extend(self.prompts.place(&against, &[], words)?.map(|part| (part, *weight)));
        }
        let avoid = if places.is_empty() { None } else { Some(self.prompts.encode(&against, &[])?.0) };
        self.dit.set_against(None)?;
        crate::laps::doing("Text encoder: turns the prompt into what the image model understands (loaded from disk if needed)");
        let context = self.read(ids, edit, avoid)?;
        self.dit.rows = match &self.stress {
            Some((words, weight)) => self.prompts.place(prompt, &seen, words)?.map(|part| dit::weighted(context.dim(1).unwrap_or(0), part, *weight)),
            None => None,
        };

        let start = Tensor::from_vec(noise::torch_randn(seed, 16 * h * w), (1, 16, h, w), &self.device)?;
        // Stays for the previews, so it comes before the blocks are counted, as do the ends.
        let mut decoder = Some(Decoder::load(&mut Weights::open(&[&self.files.decoder])?, PARTS[0].0, &self.device)?);
        conv::quick(&self.device);
        crate::laps::doing("Image model: moving its parts onto the graphics card");
        self.dit.wake_ends()?;
        if let Some((_, words)) = self.avoided.as_ref().filter(|_| !places.is_empty()) {
            self.dit.set_against(Some((words, &places)))?;
        }
        // Pictures to edit come along in every block.
        let known: usize = beside().map(|e| e.mask.as_ref().map_or(e.pixels.width * e.pixels.height, |m| 256 * m.iter().filter(|on| **on).count())).sum();
        let size = self.dit.blocks().block_size();
        self.dit.blocks().set_resident(self.resident.unwrap_or_else(|| fitting(&self.device, size, width * height + known)));
        let shaken = if self.variety > 0.0 { Some(variety::shaken(&context, self.variety, seed)?) } else { None };
        let early = shaken.as_ref().map(|s| (s, variety::steps(steps)));
        let device = &self.device;
        let latent = sampling::sample_edit(&mut self.dit, &start, &context, early, &edited, kept.as_ref(), steps, sampling::TURBO_MU, self.resident.is_none(), |n, guess| {
            let go_on = tell(Progress::Step(n));
            if let (true, true, Some(d), Some(guess)) = (go_on, n < steps, &decoder, guess) {
                let time = Instant::now();
                match preview(d, guess) {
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
        self.dit.sleep()?;
        let Some(latent) = latent else { return Ok(None) };

        if !tell(Progress::Decoding) {
            return Ok(None);
        }
        let image = self.decode(&latent, decoder)?;
        let (_, _, height, width) = image.dims4()?;
        Ok(Some(Picture { width, height, rgb: vae::to_rgb(&image)?, prompt_was_cut }))
    }

    /// In smaller parts when the GPU is full, and in the end without it: by now
    /// the picture is nearly there, and must not get lost.
    fn decode(&self, latent: &Tensor, mut ready: Option<Decoder>) -> Result<Tensor> {
        let mut decode = |device: &Device, strip, area| {
            let decoder = match ready.take() {
                Some(d) => d,
                None => Decoder::load(&mut Weights::open(&[&self.files.decoder])?, strip, device)?,
            };
            decoder.decode(&latent.to_device(device)?, area)
        };
        for (strip, area) in PARTS {
            match decode(&self.device, strip, area) {
                Err(e) if is_full(&e) => {
                    self.device.synchronize()?;
                    note(format!("the GPU is too full to make the picture {area} at a time"));
                }
                done => return done,
            }
        }
        note("making the picture without the GPU".into());
        decode(&Device::Cpu, PARTS[0].0, PARTS[0].1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn previews_are_small_and_keep_the_shape() -> Result<()> {
        let mut w = Weights::open(&[concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/tiny-vae.safetensors")])?;
        let decoder = Decoder::load(&mut w, usize::MAX, &Device::Cpu)?;
        for (h, w, size) in [(8, 12, (96, 64)), (144, 108, (432, 576)), (296, 222, (440, 592))] {
            let p = preview(&decoder, &Tensor::randn(0f32, 1f32, (1, 16, h, w), &Device::Cpu)?)?;
            assert_eq!((p.width, p.height), size);
            assert_eq!(p.rgb.len(), 3 * p.width * p.height);
        }
        Ok(())
    }
}
