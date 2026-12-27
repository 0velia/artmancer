//! From noise to latent, in plain Euler steps.

use std::sync::atomic::{AtomicBool, Ordering};

use candle_core::{DType, Device, Result, Tensor};

use crate::dit::{self, Dit, Seen, Stress};
use crate::klein::{self, Klein};
use crate::laps::{self, note};
use crate::moss::{self, Moss};
use crate::pipeline::{fitting, is_full};
use crate::qwen21::{self, Edited, Qwen21};
use crate::qwen21_pipeline::ToEdit;
use crate::stack::{Block, Stack};
use crate::zimage::{self, ZImage};

pub const TURBO_STEPS: usize = 8;
/// Turbo was trained at this fixed shift, whatever the size.
pub const TURBO_MU: f64 = 1.15;
/// VAE factor 8.
pub const COMPRESSION: usize = 8;

/// `steps + 1` times, from 1 to 0.
pub fn timesteps(steps: usize, mu: f64) -> Vec<f64> {
    (0..=steps)
        .map(|i| {
            let t = 1.0 - i as f64 / steps as f64;
            if t == 0.0 {
                0.0
            } else {
                mu.exp() / (mu.exp() + (1.0 / t - 1.0))
            }
        })
        .collect()
}

/// (b, c, h, w) to (b, h/p * w/p, c * p * p)
pub fn patchify(x: &Tensor, p: usize) -> Result<Tensor> {
    let (b, c, h, w) = x.dims4()?;
    x.reshape(&[b, c, h / p, p, w / p, p][..])?.permute(vec![0, 2, 4, 1, 3, 5])?.reshape((b, (h / p) * (w / p), c * p * p))
}

pub fn unpatchify(x: &Tensor, p: usize, h: usize, w: usize) -> Result<Tensor> {
    let (b, _, d) = x.dims3()?;
    let c = d / (p * p);
    x.reshape(&[b, h / p, w / p, c, p, p][..])?.permute(vec![0, 3, 1, 4, 2, 5])?.reshape((b, c, h, w))
}

/// A model that takes steps, larger than the graphics card.
pub trait Stepper {
    type Block: Block;
    fn blocks(&mut self) -> &mut Stack<Self::Block>;
    /// Fills the card.
    fn wake(&mut self) -> Result<()>;
}

impl Stepper for Dit {
    type Block = dit::Block;

    fn blocks(&mut self) -> &mut Stack<dit::Block> {
        self.blocks()
    }

    fn wake(&mut self) -> Result<()> {
        self.wake()
    }
}

impl Stepper for Moss {
    type Block = moss::Block;

    fn blocks(&mut self) -> &mut Stack<moss::Block> {
        self.blocks()
    }

    fn wake(&mut self) -> Result<()> {
        self.wake()
    }
}

impl Stepper for Qwen21 {
    type Block = qwen21::Block;

    fn blocks(&mut self) -> &mut Stack<qwen21::Block> {
        self.blocks()
    }

    fn wake(&mut self) -> Result<()> {
        self.wake()
    }
}

impl Stepper for Klein {
    type Block = klein::Block;

    fn blocks(&mut self) -> &mut Stack<klein::Block> {
        self.blocks()
    }

    fn wake(&mut self) -> Result<()> {
        self.wake()
    }
}

impl Stepper for ZImage {
    type Block = zimage::Block;

    fn blocks(&mut self) -> &mut Stack<zimage::Block> {
        self.blocks()
    }

    fn wake(&mut self) -> Result<()> {
        self.wake()
    }
}

/// Tries again with fewer blocks on the GPU while it is full. Blocks left out for lack of
/// room come back here, or one at a time.
fn with_room<M: Stepper, T>(model: &mut M, device: &Device, work: impl Fn(&M) -> Result<T>) -> Result<T> {
    loop {
        match model.wake().and_then(|()| work(model)) {
            Err(e) if is_full(&e) && model.blocks().resident() > 0 => {
                note(format!("the GPU was full with {} blocks: again with half", model.blocks().resident()));
                let half = model.blocks().resident() / 2;
                model.blocks().set_resident(half);
                device.synchronize()?;
            }
            done => return done,
        }
    }
}

/// What stays of an older picture.
pub struct Kept {
    /// Like the noise.
    pub latent: Tensor,
    /// (1, 1, height, width): 1 where it stays, 0 where a new one is made.
    pub places: Tensor,
    /// What is made anew starts from nothing at 1. Below that it starts from the older
    /// picture, with less noise the lower this is: the `denoise` of ComfyUI.
    pub strength: f64,
}

/// The older picture that a new one starts from, and which part of it is made new.
#[derive(Clone, Copy, Default)]
pub struct Redo<'a> {
    /// For each square of 16 x 16 pixels, row by row. All of it without that.
    pub renew: Option<&'a [bool]>,
    /// The picture, in the size of the new one, with `Kept::strength`. Without it, `renew`
    /// is about the first picture to edit.
    pub over: Option<(&'a ToEdit, f64)>,
}

impl Redo<'_> {
    /// `first` is the size of the first picture to edit.
    pub(crate) fn check(&self, first: Option<(usize, usize)>, width: usize, height: usize) -> Result<()> {
        let size = self.over.map(|(p, _)| (p.width, p.height)).or(first);
        let part = self.renew.is_some_and(|r| r.len() != width * height / 256);
        if part || (self.renew.is_some() || self.over.is_some()) && size != Some((width, height)) {
            candle_core::bail!("the image to start from does not fit the new one")
        }
        Ok(())
    }

    /// `latent` is of the picture that this is about, with `per` rows for each square.
    pub(crate) fn kept(&self, latent: Option<&Tensor>, per: usize) -> Result<Option<Kept>> {
        let Some(latent) = latent.filter(|_| self.renew.is_some() || self.over.is_some()) else { return Ok(None) };
        let (_, _, h, w) = latent.dims4()?;
        let new = |i: usize| self.renew.is_none_or(|r| r[i / w / per * (w / per) + i % w / per]);
        let places: Vec<f32> = (0..h * w).map(|i| if new(i) { 0.0 } else { 1.0 }).collect();
        Ok(Some(Kept { latent: latent.to_dtype(DType::F32)?, places: Tensor::from_vec(places, (1, 1, h, w), latent.device())?, strength: self.over.map_or(1.0, |o| o.1) }))
    }
}

/// The last `steps` steps of a longer way, which starts at about `strength` of it.
fn times_from(kept: Option<&Kept>, steps: usize, all: impl Fn(usize) -> Vec<f64>) -> Vec<f64> {
    let strength = kept.map_or(1.0, |k| k.strength).clamp(0.05, 1.0);
    let mut times = all((steps as f64 / strength) as usize);
    times.split_off(times.len().saturating_sub(steps + 1))
}

impl Kept {
    /// The new picture with the old one around it, as noisy as at that time.
    fn around(&self, new: &Tensor, noise: &Tensor, time: f64) -> Result<Tensor> {
        let old = ((&self.latent * (1.0 - time))? + (noise * time)?)?;
        new.broadcast_mul(&(1.0 - &self.places)?)? + old.broadcast_mul(&self.places)?
    }
}

/// From `start` through `times`, which end with 0. `look` gets the model, the number
/// of the step, the picture so far and its time, and says which way the noise is.
/// `on_step` hears how many steps are done, with what the model has in mind by then, and
/// returns false to stop, which gives `None`. With `adapt`, the GPU's memory is filled
/// after what each step needed. With `kept`, only a part of the picture is made new, or it starts from an older one.
fn walk<M: Stepper>(
    model: &mut M,
    start: Tensor,
    times: &[f64],
    kept: Option<&Kept>,
    adapt: bool,
    look: impl Fn(&M, usize, &Tensor, f64) -> Result<Tensor>,
    mut on_step: impl FnMut(usize, Option<&Tensor>) -> bool,
) -> Result<Option<Tensor>> {
    let device = start.device().clone();
    let steps = times.len() - 1;
    let start = start.to_dtype(DType::F32)?;
    let mut img = match kept.filter(|k| k.strength < 1.0) {
        Some(k) => ((&k.latent * (1.0 - times[0]))? + (&start * times[0])?)?,
        None => start.clone(),
    };
    let mut guess = None;
    // Waiting for every part makes that step slower, so only once after the start.
    static MEASURED: AtomicBool = AtomicBool::new(false);
    let measured = if MEASURED.load(Ordering::Relaxed) { None } else { Some(3.min(steps.saturating_sub(1))) };
    for (i, t) in times.windows(2).enumerate() {
        if !on_step(i, guess.as_ref()) {
            return Ok(None);
        }
        // The first steps also try things out and fill the GPU.
        if Some(i) == measured {
            laps::start(&device)?;
            MEASURED.store(true, Ordering::Relaxed);
        }
        let v = with_room(model, &device, |m| look(m, i, &img, t[0]))?;
        laps::lap("the rest")?;
        laps::stop();
        let v = v.to_dtype(DType::F32)?;
        // The models point straight from the picture to the noise.
        guess = Some((&img - (&v * t[0])?)?);
        img = (img + (v * (t[1] - t[0]))?)?;
        if let Some(kept) = kept {
            img = kept.around(&img, &start, t[1])?;
        }
        // The GPU runs behind: wait, so that the count is true and Stop works.
        device.synchronize()?;
        if adapt && i + 1 < steps {
            // It also needs less memory than the others, which says nothing about them.
            model.blocks().adapt(Some(i) == measured)?;
        }
    }
    on_step(steps, guess.as_ref());
    Ok(Some(img))
}

/// `noise` is (1, 16, height / 8, width / 8) and `context` is
/// (1, tokens, text layers, 2560) without padding. `early` is another context for that
/// many of the first steps. The rest is as in `walk`.
#[allow(clippy::too_many_arguments)]
pub fn sample(
    dit: &mut Dit,
    noise: &Tensor,
    context: &Tensor,
    early: Option<(&Tensor, usize)>,
    steps: usize,
    mu: f64,
    adapt: bool,
    on_step: impl FnMut(usize, Option<&Tensor>) -> bool,
) -> Result<Option<Tensor>> {
    sample_edit(dit, noise, context, early, &[], None, steps, mu, adapt, on_step)
}

/// `sample` with pictures to edit in `seen`, each a latent like the noise, how many
/// times the new picture looks at it, and the part that it sees, for LoRAs that teach Krea 2 to use them. `kept` is
/// what stays of the old picture.
#[allow(clippy::too_many_arguments)]
pub fn sample_edit(
    dit: &mut Dit,
    noise: &Tensor,
    context: &Tensor,
    early: Option<(&Tensor, usize)>,
    seen: &[(Tensor, usize, Option<Vec<bool>>)],
    kept: Option<&Kept>,
    steps: usize,
    mu: f64,
    adapt: bool,
    mut on_step: impl FnMut(usize, Option<&Tensor>) -> bool,
) -> Result<Option<Tensor>> {
    let (_, _, h, w) = noise.dims4()?;
    let p = dit.config().patch;
    let context = dit.prepare_text(context)?;
    let (early, early_steps) = match early {
        Some((c, n)) => (Some(dit.prepare_text(c)?), n),
        None => (None, 0),
    };
    let tokens = |(latent, pull, mask): &(Tensor, usize, Option<Vec<bool>>)| {
        let (_, _, h, w) = latent.dims4()?;
        Seen::new(patchify(latent, p)?, (h / p, w / p), mask.clone(), *pull)
    };
    let seen = seen.iter().map(tokens).collect::<Result<Vec<_>>>()?;
    let look = |dit: &Dit, i: usize, x: &Tensor, t| {
        let context = early.as_ref().filter(|_| i < early_steps).unwrap_or(&context);
        dit.velocity(x, context, t, (h / p, w / p), &seen)
    };
    let kept = match kept {
        // One number for each of the token's values.
        Some(k) => Some(Kept { latent: patchify(&k.latent, p)?, places: patchify(&k.places.broadcast_as(noise.shape())?.contiguous()?, p)?, strength: k.strength }),
        None => None,
    };
    let mut failed = None;
    let img = walk(dit, patchify(noise, p)?, &times_from(kept.as_ref(), steps, |n| timesteps(n, mu)), kept.as_ref(), adapt, look, |n, guess| {
        match guess.map(|g| unpatchify(g, p, h, w)).transpose() {
            Ok(guess) => on_step(n, guess.as_ref()),
            Err(e) => {
                failed = Some(e);
                false
            }
        }
    })?;
    if let Some(e) = failed {
        return Err(e);
    }
    img.map(|x| unpatchify(&x, p, h, w)).transpose()
}

pub const MOSS_STEPS: usize = 50;
pub const MOSS_GUIDANCE: f64 = 3.0;
/// VAE factor 16.
pub const MOSS_COMPRESSION: usize = 16;
const MOSS_SHIFT: f64 = 5.0;
/// The block the unwanted picture does without, so that it is worse and pushes harder.
const MOSS_SKIP: usize = 22;

/// The times of MOSS-Image, from 1 to 0: spread evenly, moved towards the noise, and put
/// on the thousandths it was trained on.
pub fn moss_timesteps(steps: usize) -> Vec<f64> {
    let last = MOSS_SHIFT / (1000.0 + MOSS_SHIFT - 1.0);
    let mut times: Vec<f64> = (0..steps)
        .map(|i| {
            let v = if steps == 1 { 1.0 } else { 1.0 + (last - 1.0) * i as f64 / (steps - 1) as f64 };
            let t = MOSS_SHIFT * v / (1.0 + (MOSS_SHIFT - 1.0) * v);
            // Half way between two goes down.
            ((t * 1000.0 - 0.5).ceil() / 1000.0).clamp(0.001, 1.0)
        })
        .collect();
    times.dedup();
    times.push(0.0);
    times
}

/// `noise` is (1, 128, height / 16, width / 16) and `text` (1, tokens, 4096). `unwanted`
/// is the text to steer away from, and how hard. The rest is as in `walk`.
#[allow(clippy::too_many_arguments)]
pub fn sample_moss(
    moss: &mut Moss,
    noise: &Tensor,
    text: &Tensor,
    stress: Option<Stress>,
    against: Option<(&Tensor, &[Stress])>,
    unwanted: Option<(&Tensor, f64)>,
    kept: Option<&Kept>,
    steps: usize,
    adapt: bool,
    on_step: impl FnMut(usize, Option<&Tensor>) -> bool,
) -> Result<Option<Tensor>> {
    let look = |m: &Moss, _: usize, x: &Tensor, t| {
        let v = m.velocity(x, text, stress.as_ref(), against, t, None)?.to_dtype(DType::F32)?;
        let Some((text, guidance)) = unwanted else { return Ok(v) };
        let not = m.velocity(x, text, None, None, t, Some(MOSS_SKIP))?.to_dtype(DType::F32)?;
        &not + ((v - &not)? * guidance)?
    };
    walk(moss, noise.clone(), &times_from(kept, steps, moss_timesteps), kept, adapt, look, on_step)
}

pub const QWEN21_STEPS: usize = 40;
/// VAE factor 16.
pub const QWEN21_COMPRESSION: usize = 16;

/// How a version of Qwen Image 2.1 goes from noise to picture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pace {
    Usual,
    /// Made by others for few steps.
    Quick,
    /// The official Turbo, which comes with its own times.
    Turbo,
}

/// The times of the official Turbo.
const QWEN21_TURBO: [f64; 9] = [1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0.0];
/// Where the last step of the usual version starts.
const QWEN21_LAST: f64 = 0.02;

/// `steps + 1` times, from 1 to 0, for a picture of this many tokens.
pub fn qwen21_timesteps(steps: usize, tokens: usize, pace: Pace) -> Vec<f64> {
    if pace == Pace::Turbo {
        // For other numbers of steps, the same curve.
        let most = QWEN21_TURBO.len() - 1;
        let at = |i: usize| {
            let place = (i * most) as f64 / steps as f64;
            let left = (place as usize).min(most - 1);
            QWEN21_TURBO[left] + (QWEN21_TURBO[left + 1] - QWEN21_TURBO[left]) * (place - left as f64)
        };
        return (0..=steps).map(at).collect();
    }
    // More noise for larger pictures.
    let mu = 0.5 + (tokens as f64 - 256.0) * (0.9 - 0.5) / (8192.0 - 256.0);
    let mut times = timesteps(steps, mu);
    if pace == Pace::Usual && steps > 1 {
        let stretch = (1.0 - QWEN21_LAST) / (1.0 - times[steps - 1]);
        times[..steps].iter_mut().for_each(|t| *t = 1.0 - (1.0 - *t) * stretch);
    }
    times
}

/// What a model that edits is asked for.
#[derive(Clone)]
pub struct Asked<'a, E> {
    /// (1, tokens, width) from the text encoder.
    pub text: &'a Tensor,
    /// The words that count more than once.
    pub stress: Vec<Stress>,
    /// The text to steer away from, and how hard.
    pub unwanted: Option<(&'a Tensor, f64)>,
    /// A text with words whose effect is turned around, and which of its tokens they are,
    /// each with its weight. Only for Qwen Image 2.1.
    pub against: Option<(&'a Tensor, &'a [Stress])>,
    pub edited: &'a [E],
}

impl<'a, E> Asked<'a, E> {
    pub fn new(text: &'a Tensor) -> Self {
        Self { text, stress: Vec::new(), unwanted: None, against: None, edited: &[] }
    }
}

/// Another prompt with only the first few pictures, for when the others are not to have
/// their full effect.
#[derive(Clone, Debug)]
pub struct Without {
    pub prompt: String,
    pub pictures: usize,
    pub share: Share,
}

/// How much the other pictures have to say.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Share {
    /// All of it, but only for this much of the steps, and at least for one. The last ones
    /// are left to the words.
    Until(f64),
    /// This much of it in every step, for what is decided in the first ones, such as light.
    /// Every step takes twice as long.
    Mixed(f64),
}

impl Without {
    pub fn is_needed(&self) -> bool {
        let (Share::Until(much) | Share::Mixed(much)) = self.share;
        much < 1.0
    }
}

/// The step `i` of `steps`, with all pictures, without some, or between the two.
fn shared<T>(first: &T, without: Option<&(T, Share)>, i: usize, steps: usize, step: impl Fn(&T) -> Result<Tensor>) -> Result<Tensor> {
    match without {
        Some((without, Share::Until(much))) if i >= ((much * steps as f64).round() as usize).max(1) => step(without),
        Some((without, Share::Mixed(much))) => {
            let not = step(without)?;
            &not + ((step(first)? - &not)? * *much)?
        }
        _ => step(first),
    }
}

/// `noise` is (1, 64, height / 16, width / 16). `without` is asked in the
/// steps that don't see all pictures. With
/// `kept`, only a part is made new. The rest is as in `walk`.
#[allow(clippy::too_many_arguments)]
pub fn sample_qwen21(
    model: &mut Qwen21,
    noise: &Tensor,
    asked: Asked<Edited>,
    without: Option<(Asked<Edited>, &Without)>,
    kept: Option<&Kept>,
    steps: usize,
    pace: Pace,
    adapt: bool,
    on_step: impl FnMut(usize, Option<&Tensor>) -> bool,
) -> Result<Option<Tensor>> {
    let (_, _, h, w) = noise.dims4()?;
    let times = times_from(kept, steps, |n| qwen21_timesteps(n, h * w, pace));
    let usual = model.blocks().resident();
    let mut read = |asked: Asked<Edited>| {
        // All pictures go through the model at once here, and only this once.
        let seen: usize = asked.edited.iter().map(|e| e.latent.elem_count() / e.latent.dims()[1] * QWEN21_COMPRESSION * QWEN21_COMPRESSION).sum();
        if seen > 0 {
            model.blocks().sleep();
            noise.device().synchronize()?;
            let size = model.blocks().block_size();
            model.blocks().set_resident(fitting(noise.device(), size, seen).min(usual));
        }
        let mut read = |text: &Tensor, edited: &[Edited]| with_room(model, noise.device(), |m| m.read(text, edited));
        let mut text = read(asked.text, asked.edited)?;
        // From the last to the first, since each moves what comes after it.
        let mut stress = asked.stress;
        stress.sort_by_key(|(part, _)| std::cmp::Reverse(part.start));
        for (part, weight) in stress {
            text.stress(qwen21::shifted(asked.edited, part), weight)?;
        }
        if let Some((other, parts)) = asked.against {
            let other = read(other, &[])?;
            text.avoid(&other, parts)?;
        }
        Ok::<_, candle_core::Error>((text, asked.unwanted.map(|(t, guidance)| Ok::<_, candle_core::Error>((read(t, asked.edited)?, guidance))).transpose()?))
    };
    let first = read(asked)?;
    let without = without.map(|(asked, w)| Ok::<_, candle_core::Error>((read(asked)?, w.share))).transpose()?;
    if model.blocks().resident() < usual {
        note(format!("{} blocks were on the GPU for reading, now {usual}", model.blocks().resident()));
        model.blocks().set_resident(usual);
    }
    // How full it was for that says nothing about the steps.
    model.blocks().adapt(true)?;
    let look = |m: &Qwen21, i: usize, x: &Tensor, t| {
        shared(&first, without.as_ref(), i, steps, |(text, unwanted)| {
            let v = m.velocity(x, text, t)?.to_dtype(DType::F32)?;
            let Some((text, guidance)) = unwanted else { return Ok(v) };
            let not = m.velocity(x, text, t)?.to_dtype(DType::F32)?;
            &not + ((v - &not)? * *guidance)?
        })
    };
    walk(model, noise.clone(), &times, kept, adapt, look, on_step)
}

/// Of FLUX.2 Klein itself. The usual one is made for KLEIN_TURBO_STEPS without guidance.
pub const KLEIN_STEPS: usize = 50;
pub const KLEIN_GUIDANCE: f64 = 4.0;
pub const KLEIN_TURBO_STEPS: usize = 4;

/// `tokens` is a 256th of the picture's pixels. Its makers measured a line for 10 steps
/// and one for 200, and take what lies between.
pub fn klein_timesteps(steps: usize, tokens: usize) -> Vec<f64> {
    let line = |a: f64, b: f64| a * tokens as f64 + b;
    let many = line(0.00016927, 0.45666666);
    let mu = if tokens > 4300 {
        many
    } else {
        let slope = (many - line(8.73809524e-05, 1.89833333)) / 190.0;
        slope * steps as f64 + many - 200.0 * slope
    };
    timesteps(steps, mu)
}

/// `noise` is (1, 128, height / 16, width / 16), and the pictures to edit are like it.
/// `without` is asked in the
/// steps that don't see all pictures. With `kept`, only a part is made new. The rest is
/// as in `walk`.
#[allow(clippy::too_many_arguments)]
pub fn sample_klein(
    model: &mut Klein,
    noise: &Tensor,
    asked: Asked<Tensor>,
    without: Option<(Asked<Tensor>, &Without)>,
    kept: Option<&Kept>,
    steps: usize,
    adapt: bool,
    on_step: impl FnMut(usize, Option<&Tensor>) -> bool,
) -> Result<Option<Tensor>> {
    let (_, _, h, w) = noise.dims4()?;
    let times = times_from(kept, steps, |n| klein_timesteps(n, h * w));
    let mut read = |asked: Asked<Tensor>| {
        let mut read = |text: &Tensor| with_room(model, noise.device(), |m| m.read(text, asked.edited));
        let mut text = read(asked.text)?;
        text.stress(asked.stress);
        Ok::<_, candle_core::Error>((text, asked.unwanted.map(|(t, guidance)| Ok::<_, candle_core::Error>((read(t)?, guidance))).transpose()?))
    };
    let first = read(asked)?;
    let without = without.map(|(asked, w)| Ok::<_, candle_core::Error>((read(asked)?, w.share))).transpose()?;
    let look = |m: &Klein, i: usize, x: &Tensor, t| {
        shared(&first, without.as_ref(), i, steps, |(text, unwanted)| {
            let v = m.velocity(x, text, t)?.to_dtype(DType::F32)?;
            let Some((text, guidance)) = unwanted else { return Ok(v) };
            let not = m.velocity(x, text, t)?.to_dtype(DType::F32)?;
            &not + ((v - &not)? * *guidance)?
        })
    };
    walk(model, noise.clone(), &times, kept, adapt, look, on_step)
}

/// Of Z-Image itself. Its Turbo needs TURBO_STEPS and no guidance.
pub const ZIMAGE_STEPS: usize = 30;
pub const ZIMAGE_GUIDANCE: f64 = 4.0;
const ZIMAGE_SHIFT: f64 = 3.0;

/// `noise` is (1, 16, height / 8, width / 8) and `text` (1, tokens, 2560). `unwanted` is
/// the text to steer away from, and how hard. `early` is another text for that many of the
/// first steps. The rest is as in `walk`.
#[allow(clippy::too_many_arguments)]
pub fn sample_zimage(
    model: &mut ZImage,
    noise: &Tensor,
    text: &Tensor,
    stress: Option<Stress>,
    against: Option<(&Tensor, &[Stress])>,
    early: Option<(&Tensor, usize)>,
    unwanted: Option<(&Tensor, f64)>,
    kept: Option<&Kept>,
    steps: usize,
    adapt: bool,
    on_step: impl FnMut(usize, Option<&Tensor>) -> bool,
) -> Result<Option<Tensor>> {
    let read = |model: &mut ZImage, text: &Tensor| with_room(model, noise.device(), |m| m.read(text));
    let mut text = read(model, text)?;
    text.stress(stress.clone());
    let unwanted = unwanted.map(|(t, guidance)| Ok::<_, candle_core::Error>((read(model, t)?, guidance))).transpose()?;
    let mut early = early.map(|(t, n)| Ok::<_, candle_core::Error>((read(model, t)?, n))).transpose()?;
    if let Some((text, _)) = &mut early {
        text.stress(stress);
    }
    if let Some((other, parts)) = against {
        let other = read(model, other)?;
        text.avoid(&other, parts);
        if let Some((text, _)) = &mut early {
            text.avoid(&other, parts);
        }
    }
    let look = |m: &ZImage, i: usize, x: &Tensor, t| {
        let text = early.as_ref().filter(|(_, n)| i < *n).map_or(&text, |(t, _)| t);
        let v = m.velocity(x, text, t)?.to_dtype(DType::F32)?;
        let Some((text, guidance)) = &unwanted else { return Ok(v) };
        let not = m.velocity(x, text, t)?.to_dtype(DType::F32)?;
        &not + ((v - &not)? * *guidance)?
    };
    walk(model, noise.clone(), &times_from(kept, steps, |n| timesteps(n, ZIMAGE_SHIFT.ln())), kept, adapt, look, on_step)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn starts_later_from_a_picture() -> Result<()> {
        let picture = ToEdit { width: 32, height: 16, rgba: vec![0; 32 * 16 * 4] };
        let latent = Tensor::zeros((1, 4, 2, 4), DType::F32, &Device::Cpu)?;
        let from = |strength| Redo { renew: Some(&[true, false]), over: Some((&picture, strength)) }.kept(Some(&latent), 2);
        let kept = from(0.5)?.unwrap();
        assert_eq!(kept.places.flatten_all()?.to_vec1::<f32>()?, [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0]);
        let whole = timesteps(8, 1.15);
        assert_eq!(times_from(Some(&kept), 4, |n| timesteps(n, 1.15)), whole[4..]);
        assert_eq!(times_from(from(1.0)?.as_ref(), 8, |n| timesteps(n, 1.15)), whole);
        assert_eq!(times_from(None, 8, |n| timesteps(n, 1.15)), whole);
        assert!(Redo { renew: None, over: Some((&picture, 0.5)) }.check(None, 32, 32).is_err());
        assert!(Redo { renew: Some(&[true, false]), over: None }.check(Some((32, 16)), 32, 16).is_ok());
        assert!(Redo::default().kept(Some(&latent), 1)?.is_none());
        Ok(())
    }

    /// Against diffusers' FlowMatchEulerDiscreteScheduler with the settings of the model.
    #[test]
    fn times_of_qwen21() {
        let near = |a: &[f64], b: &[f64]| assert!(a.iter().zip(b).all(|(a, b)| (a - b).abs() < 2e-5), "{a:?} {b:?}");
        near(&qwen21_timesteps(4, 4096, Pace::Usual), &[1.0, 0.76671, 0.45561, 0.02, 0.0]);
        near(&qwen21_timesteps(4, 4096, Pace::Quick), &[1.0, 0.85719, 0.66676, 0.4001, 0.0]);
        near(&qwen21_timesteps(40, 16384, Pace::Usual)[..6], &[1.0, 0.99265, 0.98501, 0.97708, 0.96884, 0.96027]);
        assert_eq!(qwen21_timesteps(8, 4096, Pace::Turbo), QWEN21_TURBO);
        for steps in [1, 3, 12] {
            let all = qwen21_timesteps(steps, 4096, Pace::Turbo);
            assert!(all.len() == steps + 1 && all[0] == 1.0 && all[steps] == 0.0 && all.windows(2).all(|t| t[0] > t[1]), "{all:?}");
        }
    }

    #[test]
    fn times_of_moss() {
        // 1, 5v / (1 + 4v) for v = 0.66833 and 0.33665, and the last one.
        assert_eq!(moss_timesteps(4), [1.0, 0.91, 0.717, 0.024, 0.0]);
        let all = moss_timesteps(MOSS_STEPS);
        assert_eq!(all.len(), 51);
        assert!(all.windows(2).all(|t| t[0] > t[1]));
        assert_eq!(moss_timesteps(1), [1.0, 0.0]);
    }
}
