//! A prompt in, a picture out, with Qwen Image 2.1. Its three models take turns on the GPU.

use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::PathBuf;
use std::time::Instant;

use candle_core::{DType, Device, Error, Result, Tensor};

use crate::laps::note;
use crate::pipeline::{fitting, is_full, shrink, Files, Picture, Preview, Progress};
use crate::qwen21::{Edited, Qwen21};
use crate::qwen21_vae::{self, Decoder, Encoder};
use crate::sampling::{self, Asked, Pace, Redo, Without, QWEN21_COMPRESSION};
use crate::text::{Config, Prompts, TextEncoder, PICTURE};
use crate::vision::{self, Eyes, Sight};
use crate::weights::Weights;
use crate::{conv, lora, noise, vae};

const CHANNELS: usize = 64;
/// How many values the decoder works on at a time in its layers, how many latent pixels
/// in all, and how many of its blocks take the whole picture.
const PARTS: [(usize, usize, usize); 3] = [(1 << 25, 1 << 12, 2), (1 << 25, 1 << 12, 0), (1 << 22, 1 << 11, 0)];
/// The same for the encoder, which has fewer channels.
const PARTS_IN: [(usize, usize); 2] = [(1 << 25, 1 << 13), (1 << 22, 1 << 11)];

/// Both sides of a picture to edit are a multiple of this.
pub const EDIT_STEP: usize = 32;

/// A picture to change as the prompt says. The model is used to one with about as many
/// pixels as the new picture.
#[derive(Hash)]
pub struct ToEdit {
    pub width: usize,
    pub height: usize,
    /// Rows of red, green, blue, and how solid the pixel is.
    pub rgba: Vec<u8>,
}

impl ToEdit {
    /// (1, 4, height, width) from -1 to 1.
    pub(crate) fn tensor(&self) -> Result<Tensor> {
        self.in_steps(EDIT_STEP)
    }

    /// The same, where both sides are a multiple of `step`.
    pub(crate) fn in_steps(&self, step: usize) -> Result<Tensor> {
        let (w, h) = (self.width, self.height);
        if w == 0 || h == 0 || !w.is_multiple_of(step) || !h.is_multiple_of(step) {
            candle_core::bail!("both sides of the image to edit must be a multiple of {step}, not {w} x {h}")
        }
        let x = Tensor::from_slice(&self.rgba, (h, w, 4), &Device::Cpu)?.permute((2, 0, 1))?.to_dtype(DType::F32)?;
        ((x * (2.0 / 255.0))? - 1.0)?.unsqueeze(0)?.contiguous()
    }

    pub(crate) fn key(&self) -> u64 {
        let mut h = DefaultHasher::new();
        self.hash(&mut h);
        h.finish()
    }
}

pub(crate) fn images(count: usize) -> String {
    if count == 1 { "the image".into() } else { format!("{count} images") }
}

/// The prompt with other names for its pictures, by their number. A picture is <image_1>,
/// <image1> or <Image 1> there, also without the end.
pub fn rename(prompt: &str, mut name: impl FnMut(usize) -> String) -> String {
    let (mut new, mut rest) = (String::with_capacity(prompt.len()), prompt);
    while let Some(i) = rest.find('<') {
        let (before, tag) = rest.split_at(i);
        new += before;
        let inside = tag.get(1..6).filter(|w| w.eq_ignore_ascii_case("image")).map(|_| tag[6..].trim_start_matches(['_', ' ', '-']));
        let known = inside.and_then(|t| {
            let end = t.find(|c: char| !c.is_ascii_digit()).unwrap_or(t.len());
            Some((t[..end].parse().ok()?, &t[end..]))
        });
        match known {
            Some((number, after)) => {
                new += &name(number);
                rest = after.strip_prefix('>').unwrap_or(after);
            }
            None => {
                new.push('<');
                rest = &tag[1..];
            }
        }
    }
    new + rest
}

/// Colours on white, by how solid each pixel is, from 0 to 1.
pub(crate) fn over_white(picture: &Tensor, solid: &Tensor) -> Result<Tensor> {
    picture.narrow(1, 0, 3)?.broadcast_mul(solid)?.broadcast_add(&(1.0 - solid)?)
}

/// Colours on white, where the picture is not solid. Its solid parts are never quite so.
fn on_white(picture: &Tensor) -> Result<Tensor> {
    let solid = ((picture.narrow(1, 3, 1)? + 1.0)? * (0.5 / 0.98))?.clamp(0f32, 1f32)?;
    over_white(picture, &solid)
}

pub struct QwenImage21 {
    files: Files,
    prompts: Prompts,
    model: Qwen21,
    device: Device,
    loras: Vec<(PathBuf, f64)>,
    /// Words that count more than once, and how many times.
    stress: Vec<(String, f64)>,
    unwanted: String,
    /// Words whose effect is turned around, each with its weight.
    against: Vec<(String, f64)>,
    without: Option<Without>,
    /// The last prompt and what was unwanted, already read, each with the keys of the
    /// pictures to edit.
    read: Vec<(Vec<u32>, Vec<u64>, Tensor)>,
    /// The latents of the last pictures to edit.
    edited: Vec<(u64, Tensor)>,
}

impl QwenImage21 {
    pub fn load(files: Files, device: &Device, tell: impl FnMut(f32)) -> Result<Self> {
        let model = Qwen21::load(Weights::open(&[&files.image_model])?, 0, device, tell)?;
        Ok(Self { files, prompts: Prompts::new()?, model, device: device.clone(), loras: Vec::new(), stress: Vec::new(), unwanted: String::new(), against: Vec::new(), without: None, read: Vec::new(), edited: Vec::new() })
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

    /// What the pictures should not have, each with how much it is to be avoided. Unlike
    /// `set_unwanted`, this needs no guidance and takes no time.
    pub fn set_against(&mut self, words: Vec<(String, f64)>) {
        self.against = words;
    }

    /// From now on, these words count this many times, wherever they are in a prompt.
    pub fn set_stress(&mut self, words: Vec<(String, f64)>) {
        self.stress = words.into_iter().filter(|(_, weight)| *weight > 1.0).collect();
    }

    /// Leaves some pictures out in a part of the steps.
    pub fn set_without(&mut self, without: Option<Without>) {
        self.without = without;
    }

    /// What the text encoder makes of each prompt. It is only loaded for new ones. Each
    /// picture comes with its key and its first token.
    fn read(&mut self, wanted: Vec<(Vec<u32>, usize)>, skip: usize, pictures: &[(Tensor, u64, usize)]) -> Result<Vec<Tensor>> {
        let keys: Vec<u64> = pictures.iter().map(|p| p.1).collect();
        let known = |(ids, n): &(Vec<u32>, usize)| self.read.iter().find(|(old, k, _)| old == ids && k == &keys[..*n]).map(|r| r.2.clone());
        let mut found: Vec<Option<Tensor>> = wanted.iter().map(known).collect();
        if found.iter().any(Option::is_none) {
            self.model.sleep()?;
            let dtype = if self.device.is_cpu() { DType::F32 } else { DType::BF16 };
            let most = wanted.iter().zip(&found).filter(|(_, t)| t.is_none()).map(|(w, _)| w.1).max().unwrap_or(0);
            let sights = if most == 0 { Vec::new() } else { self.see(&pictures[..most])? };
            let reader = TextEncoder::load(Config::qwen3_vl_8b(skip), &mut Weights::open(&self.files.text_encoder)?, dtype, &self.device)?;
            for ((ids, n), t) in wanted.iter().zip(&mut found).filter(|(_, t)| t.is_none()) {
                *t = Some(reader.encode_seeing(ids, &sights[..*n])?.squeeze(2)?);
            }
        }
        let found: Vec<Tensor> = found.into_iter().flatten().collect();
        self.read = wanted.into_iter().zip(&found).map(|((ids, n), t)| (ids, keys[..n].to_vec(), t.clone())).collect();
        self.device.synchronize()?;
        Ok(found)
    }

    /// What the eyes of the text encoder make of the pictures, each with its first token.
    fn see(&self, pictures: &[(Tensor, u64, usize)]) -> Result<Vec<(Sight, usize)>> {
        let time = Instant::now();
        let eyes = Eyes::load(vision::Config::qwen3_vl_8b(), &mut Weights::open(&self.files.text_encoder)?, &self.device)?;
        let mut sights = Vec::with_capacity(pictures.len());
        for (picture, _, at) in pictures {
            let solid = ((picture.narrow(1, 3, 1)? + 1.0)? * 0.5)?;
            sights.push((eyes.look(&over_white(picture, &solid)?.squeeze(0)?)?, *at));
            self.device.synchronize()?;
        }
        drop(eyes);
        self.device.synchronize()?;
        note(format!("the text encoder looked at {} for {:.1} s", images(pictures.len()), time.elapsed().as_secs_f32()));
        Ok(sights)
    }

    /// The latent of a picture to edit, with less at a time when the GPU is full.
    fn encode(&mut self, picture: &Tensor, key: u64) -> Result<Tensor> {
        if let Some((_, latent)) = self.edited.iter().find(|(k, _)| *k == key) {
            return Ok(latent.clone());
        }
        self.model.sleep()?;
        let time = Instant::now();
        let encoded = |strip, area, device: &Device| Encoder::load(&mut Weights::open(&[&self.files.decoder])?, strip, device)?.encode(picture, area);
        let mut latent = None;
        for (strip, area) in PARTS_IN {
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
            None => encoded(PARTS_IN[0].0, PARTS_IN[0].1, &Device::Cpu)?.to_device(&self.device)?,
        };
        self.device.synchronize()?;
        note(format!("the VAE read the image in {:.1} s", time.elapsed().as_secs_f32()));
        self.edited.push((key, latent.clone()));
        Ok(latent)
    }

    /// What the VAE made of a picture that was just edited, before anything is evened out:
    /// the shape, and the numbers. This is how ComfyUI keeps it.
    pub fn reading(&self, picture: &ToEdit) -> Result<Option<(Vec<usize>, Vec<f32>)>> {
        let key = picture.key();
        let Some((_, latent)) = self.edited.iter().find(|(k, _)| *k == key) else { return Ok(None) };
        let latent = qwen21_vae::as_read(latent)?;
        Ok(Some((latent.dims().to_vec(), latent.flatten_all()?.to_vec1()?)))
    }

    /// `edit` has pictures to change or to take things from, instead of a new one from
    /// nothing. The prompt can call them <image1>, <image2> and so on.
    ///
    /// `redo` makes only a part of an older picture new, or starts from one. What stays is
    /// only nearly as before: whoever needs it exact puts the old pixels back.
    ///
    /// `guidance` is how hard it steers away from a picture of nothing, which takes
    /// twice the time: 1 is off, as the model is meant to be used. `None` when `tell`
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
        pace: Pace,
        guidance: f64,
        seed: u64,
        mut tell: impl FnMut(Progress) -> bool,
        mut show: impl FnMut(Preview),
    ) -> Result<Option<Picture>> {
        if !width.is_multiple_of(16) || !height.is_multiple_of(16) {
            candle_core::bail!("both sides must be a multiple of 16, not {width} x {height}")
        }
        let (h, w) = (height / QWEN21_COMPRESSION, width / QWEN21_COMPRESSION);
        redo.check(edit.first().map(|e| (e.width, e.height)), width, height)?;
        crate::laps::doing("Preparing: turning your words into tokens");
        if !tell(Progress::Reading) {
            return Ok(None);
        }
        let seen: Vec<usize> = edit.iter().map(|e| e.width * e.height / (EDIT_STEP * EDIT_STEP)).collect();
        let (words, skip, prompt_was_cut) = self.prompts.for_qwen21(prompt, &seen)?;
        let stress = |prompt: &str, seen: &[usize]| {
            let mut parts = Vec::new();
            for (words, weight) in &self.stress {
                parts.extend(self.prompts.place_qwen21(prompt, seen, words)?.map(|part| (part, *weight)));
            }
            Ok::<_, Error>(parts)
        };
        // The prompt of the steps that go without some of the pictures.
        let without = self.without.clone().filter(|l| l.is_needed() && l.pictures < edit.len());
        let stresses = (stress(prompt, &seen)?, without.as_ref().map(|l| stress(&l.prompt, &seen[..l.pictures])).transpose()?.unwrap_or_default());
        let mark = self.prompts.id(PICTURE)?;
        // Something stands between any two of them.
        let starts: Vec<usize> = (1..words.len()).filter(|i| words[*i] == mark && words[i - 1] != mark).collect();
        let mut wanted = vec![(words, seen.len())];
        if guidance != 1.0 {
            wanted.push((self.prompts.for_qwen21(&self.unwanted, &seen)?.0, seen.len()));
        }
        if let Some(l) = &without {
            let seen = &seen[..l.pictures];
            wanted.push((self.prompts.for_qwen21(&l.prompt, seen)?.0, seen.len()));
            if guidance != 1.0 {
                wanted.push((self.prompts.for_qwen21(&self.unwanted, seen)?.0, seen.len()));
            }
        }
        let against = self.against.iter().map(|(w, _)| w.as_str()).collect::<Vec<_>>().join(", ");
        let mut places = Vec::new();
        for (words, weight) in &self.against {
            places.extend(self.prompts.place_qwen21(&against, &[], words)?.map(|part| (part, *weight)));
        }
        if !places.is_empty() {
            wanted.push((self.prompts.for_qwen21(&against, &[])?.0, 0));
        }
        let pictures = edit.iter().zip(starts).map(|(e, at)| Ok((e.tensor()?, e.key(), at))).collect::<Result<Vec<_>>>()?;
        let over = redo.over.map(|(p, _)| Ok::<_, Error>((p.in_steps(16)?, p.key()))).transpose()?;
        self.edited.retain(|(key, _)| pictures.iter().any(|p| p.1 == *key) || over.as_ref().is_some_and(|o| o.1 == *key));
        let mut edited = Vec::with_capacity(pictures.len());
        for (n, (picture, key, at)) in pictures.iter().enumerate() {
            crate::laps::doing(&format!("VAE is encoding reference image {} of {}", n + 1, pictures.len()));
            edited.push(Edited { latent: self.encode(picture, *key)?, at: at - skip });
        }
        let over = over.map(|(picture, key)| self.encode(&picture, key)).transpose()?;
        let kept = redo.kept(over.as_ref().or(edited.first().map(|e| &e.latent)), 1)?;
        crate::laps::doing("Text encoder: turns the prompt into what the image model understands (loaded from disk if needed)");
        let mut texts = self.read(wanted, skip, &pictures)?;
        let against = if places.is_empty() { None } else { texts.pop() };
        let against = against.as_ref().map(|t| (t, &places[..]));

        let start = Tensor::from_vec(noise::torch_randn(seed, CHANNELS * h * w), (1, CHANNELS, h, w), &self.device)?;
        // Stays for the previews, so it comes before the blocks are counted, as do the ends.
        let mut decoder = Some(self.decoder(PARTS[0].0, &self.device)?);
        conv::quick(&self.device);
        crate::laps::doing("Image model: moving its parts onto the graphics card");
        self.model.wake_ends()?;
        // What is known of the pictures to edit comes along in every block.
        let known: usize = edit.iter().map(|e| e.width * e.height).sum();
        let size = self.model.blocks().block_size();
        self.model.blocks().set_resident(fitting(&self.device, size, width * height + known / 8));
        let device = &self.device;
        // Many of them would cost more time than they are worth.
        let every = steps.div_ceil(12);
        // Each prompt, and after it what is unwanted.
        let mut texts = texts.chunks(if guidance == 1.0 { 1 } else { 2 });
        let mut ask = |stress, edited| {
            let texts = texts.next().expect("read above");
            Asked { text: &texts[0], stress, unwanted: texts.get(1).map(|t| (t, guidance)), against, edited }
        };
        let asked = ask(stresses.0, &edited[..]);
        let without = without.as_ref().map(|l| (ask(stresses.1, &edited[..l.pictures]), l));
        let latent = sampling::sample_qwen21(&mut self.model, &start, asked, without, kept.as_ref(), steps, pace, true, |n, guess| {
            let go_on = tell(Progress::Step(n));
            if let (true, true, Some(d), Some(guess)) = (go_on, n < steps && n % every == 0, &decoder, guess) {
                let time = Instant::now();
                // One pixel of this latent is as much of the picture as four of Krea 2's.
                let shrink = shrink(2 * h, 2 * w);
                let small = if shrink > 1 { guess.avg_pool2d(shrink) } else { Ok(guess.clone()) };
                match small.and_then(|x| d.decode(&x, usize::MAX, 0)).and_then(|i| Preview::of(&on_white(&i)?)) {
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
        let image = on_white(&self.decode(&latent, decoder)?)?;
        let (_, _, height, width) = image.dims4()?;
        Ok(Some(Picture { width, height, rgb: vae::to_rgb(&image)?, prompt_was_cut }))
    }

    fn decoder(&self, strip: usize, device: &Device) -> Result<Decoder> {
        Decoder::load(&mut Weights::open(&[&self.files.decoder])?, strip, device)
    }

    /// With less at a time when the GPU is full, and in the end without it: by now the
    /// picture is nearly there, and must not get lost.
    fn decode(&self, latent: &Tensor, mut ready: Option<Decoder>) -> Result<Tensor> {
        for (strip, area, whole) in PARTS {
            let decoder = ready.take().map_or_else(|| self.decoder(strip, &self.device), Ok);
            match decoder.and_then(|d| d.decode(latent, area, whole)) {
                Err(e) if is_full(&e) => {
                    self.device.synchronize()?;
                    note(format!("the GPU is too full to make the picture with {area} latent pixels at a time"));
                }
                done => return done,
            }
        }
        note("making the picture without the GPU".into());
        self.decoder(PARTS[0].0, &Device::Cpu)?.decode(&latent.to_device(&Device::Cpu)?, PARTS[0].1, PARTS[0].2)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calls_pictures_by_their_names() {
        let typed = "the woman from <image_1> in the dress from <Image 2> with the bag from <image_3, in <image4>, a < b <imagine 5>";
        let known = "the woman from <image1> in the dress from <image2> with the bag from <image3>, in <image4>, a < b <imagine 5>";
        let names = |prompt| rename(prompt, |n| format!("<image{n}>"));
        assert_eq!(names(typed), known);
        assert_eq!(names("é<é <image"), "é<é <image");
    }

    #[test]
    fn clear_parts_become_white() -> Result<()> {
        // Solid, nearly solid, and clear.
        let x = Tensor::new(&[[0.2f32, 0.2, 0.2], [-0.4, -0.4, -0.4], [-1.0, -1.0, -1.0], [1.0, 0.97, -1.0]], &Device::Cpu)?.reshape((1, 4, 1, 3))?;
        let y = on_white(&x)?.reshape((3, 3))?.to_vec2::<f32>()?;
        assert_eq!(y[0], [0.2, 0.2, 1.0]);
        assert_eq!(y[2], [-1.0, -1.0, 1.0]);
        Ok(())
    }
}
