//! The models run on their own thread, so the window never freezes.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use candle_core::quantized::GgmlDType;
use candle_core::Device;
use eframe::egui;
use image::{RgbImage, RgbaImage};
use krea2::gpu;
use krea2::moss_pipeline::MossImage;
use krea2::klein_pipeline::KleinPipeline;
use krea2::qwen21_pipeline::{rename, QwenImage21, ToEdit, EDIT_STEP};
use krea2::pipeline::{Beside, Files, Krea2, Memory, Picture, Preview, Progress, ReadPrompt};
use krea2::sampling::{Redo, Share, Without};
use krea2::write::{First, Reference, REFERENCE_STEP};
use krea2::zimage_pipeline::ZImagePipeline;
use seedvr2::upscale::{self, Upscaler};

use crate::gallery;
use crate::mask::{Painted, Patch};
use crate::models::{self, Family, Found, Known, Part};
use crate::refmods::{self, Album, Latent};
use crate::sizes::{self, Size};
use crate::store::{self, log};
use crate::words;

/// Pixels of a picture that Upscale still makes larger by itself: the largest that a
/// model makes, and a bit.
const LARGEST_TO_UPSCALE: u32 = sizes::MAX_PIXELS / 8 * 9;

pub enum Job {
    Picture(Box<Order>),
    /// Makes a full prompt out of a few words.
    Enhance {
        text_encoder: PathBuf,
        /// The user's own instructions, if there are any.
        task: Option<String>,
        words: (usize, usize),
        idea: String,
        /// A picture to write from as well.
        reference: Option<(PathBuf, First)>,
        seed: u64,
    },
    /// Makes a finished picture larger, as a new file.
    Upscale { picture: PathBuf, how: Upscale },
}

#[derive(Clone)]
pub struct Upscale {
    pub files: upscale::Files,
    pub times: u32,
}

#[derive(Clone)]
pub struct Order {
    pub family: Family,
    pub files: Files,
    /// With the strength of each.
    pub loras: Vec<(PathBuf, f64)>,
    pub prompt: String,
    /// The name of the look that is already in the prompt.
    pub style: Option<&'static str>,
    /// Its words there, and how many times they count.
    pub look: Option<(String, f64)>,
    /// The seed of the character that is already in the prompt.
    pub character: Option<u64>,
    pub size: Size,
    pub steps: usize,
    /// How hard MOSS-Image steers away from a picture of nothing.
    pub guidance: f64,
    /// What the picture should not have. Empty without guidance, which it needs.
    pub negative: String,
    pub seed: u64,
    /// How much harder than usual the model leans on the prompt, from 0 to 2.
    pub boost: f64,
    /// How much more than usual the seeds differ, from 0 to 3.
    pub variety: f64,
    /// Pictures to change or to take things from, instead of a new one.
    pub edit: Vec<PathBuf>,
    /// A picture that the new one starts from, and how much of it may change, up to 1.
    pub over: Option<(PathBuf, f64)>,
    /// The part of either's first one that is made new. The rest stays as it is.
    pub painted: Option<Painted>,
    /// More pictures to take things from, after those in `edit`.
    pub refmod: Option<refmods::Use>,
    pub upscale: Option<Upscale>,
}

pub enum News {
    /// The name of the graphics card and its memory in bytes, or why there is none to use.
    Card(Result<(String, usize), String>),
    /// This file has more in it now.
    RefMod,
    /// What was found so far, and among how many model files.
    Found { found: Option<Found>, files: usize, done: bool },
    /// What is being read from the disk, and how much of it is, from 0 to 1.
    Loading(&'static str, f32),
    Progress(Progress),
    Preview(Preview),
    /// The upscaler is at work: how much is done, from 0 to 1.
    Upscaling(f32),
    /// `remark` is for the user.
    /// `before` is what an upscaled picture was made from.
    Done { image: egui::ColorImage, before: Option<Arc<egui::ColorImage>>, size: Size, prompt: String, remark: Option<String>, file: Result<PathBuf, String> },
    /// The better prompt so far, and whether it is finished.
    Prompt(String, bool),
    Stopped,
    Failed(String),
}

pub struct Worker {
    ctx: egui::Context,
    orders: Sender<Job>,
    out: Sender<News>,
    pub news: Receiver<News>,
    stop: Arc<AtomicBool>,
    /// The number of the newest search. Older ones stop when they see it.
    search: Arc<AtomicUsize>,
    known: Arc<Mutex<Known>>,
}

impl Worker {
    pub fn start(ctx: egui::Context) -> Self {
        let (orders, inbox) = channel();
        let (out, news) = channel();
        let stop = Arc::new(AtomicBool::new(false));
        let (stopped, tell_out, tell_ctx) = (stop.clone(), out.clone(), ctx.clone());
        log(&format!("Artmancer, {}", store::version()));
        std::thread::spawn(move || {
            let tell = |n: News| {
                let _ = tell_out.send(n);
                tell_ctx.request_repaint();
            };
            let card = gpu::card();
            log(&match &card {
                Ok((name, memory)) => format!("{name}, {:.1} GB", *memory as f64 / 1e9),
                Err(e) => format!("no graphics card: {e}"),
            });
            tell(News::Card(card));
            let mut model: Option<Model> = None;
            let mut read: Option<ReadPrompt> = None;
            let mut upscaler = Upscaling::default();
            for job in inbox {
                let (made, what) = match job {
                    Job::Picture(order) => (make(&mut model, &mut upscaler, read.take(), *order, &stopped, &tell), "The image could not be made"),
                    Job::Enhance { text_encoder, task, words, idea, reference, seed } => {
                        let mut write = || enhance(&text_encoder, &mut read, task.as_deref(), words, &idea, reference.clone(), seed, &stopped, &tell);
                        let mut made = write();
                        if made.as_ref().is_err_and(krea2::pipeline::is_full) && model.is_some() {
                            log("the GPU is too full, again without the image model on it");
                            model = None;
                            made = write();
                        }
                        (made, "Your prompt could not be enhanced")
                    }
                    Job::Upscale { picture, how } => (enlarge(&mut upscaler, picture, &how, &stopped, &tell), "The image could not be made larger"),
                };
                tell(made.unwrap_or_else(|e| {
                    model = None; // may be half way through something
                    krea2::laps::take_notes().iter().for_each(|n| log(&format!("         {n}")));
                    log(&format!("failed: {e}"));
                    News::Failed(format!("{what}: {e}"))
                }));
            }
        });
        let known = Arc::new(Mutex::new(store::known_models()));
        Self { ctx, orders, out, news, stop, search: Arc::default(), known }
    }

    /// Looks for models on a thread of its own, instead of any earlier search.
    pub fn look(&self, folders: BTreeMap<Part, PathBuf>) {
        let me = self.search.fetch_add(1, Ordering::Relaxed) + 1;
        let (ctx, out, search, known) = (self.ctx.clone(), self.out.clone(), self.search.clone(), self.known.clone());
        std::thread::spawn(move || {
            // Waits here until the earlier search has stopped.
            let mut known = known.lock().unwrap_or_else(|e| e.into_inner());
            let (start, mut files) = (Instant::now(), 0);
            let found = models::look(&store::models(), &folders, &mut known, |found| {
                files += 1;
                let newest = search.load(Ordering::Relaxed) == me;
                if newest {
                    let _ = out.send(News::Found { found, files, done: false });
                    ctx.request_repaint();
                }
                newest
            });
            store::save_known_models(&known);
            let Some(found) = found else { return };
            log(&format!("looked at {files} model files in {:.1} s, in {folders:?}\n{}", start.elapsed().as_secs_f32(), found.summary()));
            let _ = out.send(News::Found { found: Some(found), files, done: true });
            ctx.request_repaint();
        });
    }

    pub fn start_job(&self, job: Job) {
        self.stop.store(false, Ordering::Relaxed);
        let _ = self.orders.send(job);
    }

    pub fn stop(&self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

fn gigabytes(device: &Device) -> String {
    gpu::memory(device).map_or(String::new(), |(free, all)| format!(", {:.1} of {:.1} GB free on the GPU", free as f64 / 1e9, all as f64 / 1e9))
}

/// Shrunk to a megapixel at most, with sides that the model can take.
fn reference(file: &Path, first: First) -> Result<Reference, String> {
    let img = gallery::open(file).map_err(|e| format!("the reference image could not be opened: {e}"))?.into_rgb8();
    let (w, h) = (img.width() as f32, img.height() as f32);
    let scale = (1024.0 * 1024.0 / (w * h)).sqrt().min(1.0);
    let side = |v: f32| ((v * scale / REFERENCE_STEP as f32).round().clamp(2.0, 64.0) as usize) * REFERENCE_STEP;
    let (width, height) = (side(w), side(h));
    let img = image::imageops::resize(&img, width as u32, height as u32, image::imageops::FilterType::CatmullRom);
    Ok(Reference { width, height, rgb: img.into_raw(), first })
}

/// The first picture to edit when only a part of it is made new.
struct Partly {
    picture: RgbImage,
    /// For the previews.
    small: RgbImage,
    patch: Patch,
}

impl Partly {
    /// `None` when nothing is painted.
    fn new(file: &Path, painted: &Painted, size: Size) -> Result<Option<Self>, String> {
        let mut picture = gallery::open(file).map_err(|e| format!("the image to edit could not be opened: {e}"))?.into_rgba8();
        // Clear parts are white, as in every picture that the model makes.
        for p in picture.pixels_mut().filter(|p| p.0[3] < 255) {
            let solid = p.0[3] as f32 / 255.0;
            p.0 = p.0.map(|v| (v as f32 * solid + 255.0 * (1.0 - solid)).round() as u8);
        }
        let picture = image::DynamicImage::ImageRgba8(picture).into_rgb8();
        let Some(patch) = Patch::new(painted, Size { w: picture.width(), h: picture.height() }, size.w * size.h) else { return Ok(None) };
        let small = image::DynamicImage::ImageRgb8(picture.clone()).thumbnail(1024, 1024).into_rgb8();
        Ok(Some(Partly { picture, small, patch }))
    }

    fn seen(&self) -> RgbaImage {
        image::DynamicImage::ImageRgb8(self.patch.seen(&self.picture)).into_rgba8()
    }

    fn preview(&self, new: Preview) -> Preview {
        let Some(new) = RgbImage::from_raw(new.width as u32, new.height as u32, new.rgb) else { unreachable!("the size is right") };
        let mut all = self.small.clone();
        self.patch.put(&new, &mut all);
        Preview { width: all.width() as usize, height: all.height() as usize, rgb: all.into_raw() }
    }

    fn whole(mut self, new: Picture) -> Picture {
        let part = RgbImage::from_raw(new.width as u32, new.height as u32, new.rgb).expect("the size is right");
        self.patch.put(&part, &mut self.picture);
        Picture { width: self.picture.width() as usize, height: self.picture.height() as usize, rgb: self.picture.into_raw(), ..new }
    }
}

fn as_it_is(img: RgbaImage) -> ToEdit {
    ToEdit { width: img.width() as usize, height: img.height() as usize, rgba: img.into_raw() }
}

fn to_open(file: &Path) -> Result<RgbaImage, String> {
    Ok(gallery::open(file).map_err(|e| format!("the image to edit could not be opened: {e}"))?.into_rgba8())
}

/// In exactly this size. What sticks out of its shape is cut off, on both sides.
fn covering(img: &RgbaImage, new: Size) -> RgbaImage {
    use image::imageops::{crop_imm, resize, FilterType::Lanczos3};
    let (w, h) = (img.width() as f64, img.height() as f64);
    let scale = (new.w as f64 / w).max(new.h as f64 / h);
    let (cw, ch) = (((new.w as f64 / scale).round() as u32).clamp(1, img.width()), ((new.h as f64 / scale).round() as u32).clamp(1, img.height()));
    let part = crop_imm(img, (img.width() - cw) / 2, (img.height() - ch) / 2, cw, ch).to_image();
    resize(&part, new.w, new.h, Lanczos3)
}

/// How much the shape of a picture may differ from the new one's and still be cut to it.
const NEARLY: f64 = 0.08;
/// The longest side of what Krea 2's text encoder sees of a picture.
const VIEW: f64 = 768.0;

/// For the editing LoRAs of Krea 2, as they learned it: cut to the shape of the new picture
/// if it is nearly the same, or else small enough to lie inside it. The text encoder sees
/// all of it, but smaller.
fn beside(img: &RgbaImage, new: Size, pull: usize) -> Beside {
    use image::imageops::{crop_imm, resize, FilterType::CatmullRom};
    let (w, h) = (img.width() as f64, img.height() as f64);
    let (across, down) = (new.w as f64 / w, new.h as f64 / h);
    let pixels = if (across / down - 1.0).abs() <= NEARLY {
        let scale = across.max(down);
        let (cw, ch) = (((new.w as f64 / scale).round() as u32).clamp(1, img.width()), ((new.h as f64 / scale).round() as u32).clamp(1, img.height()));
        let part = crop_imm(img, (img.width() - cw) / 2, (img.height() - ch) / 2, cw, ch).to_image();
        resize(&part, new.w, new.h, CatmullRom)
    } else {
        let side = |v: f64, most: u32| ((v * across.min(down) / 16.0).round() as u32 * 16).clamp(16, most);
        resize(img, side(w, new.w), side(h, new.h), CatmullRom)
    };
    let scale = (VIEW / w.max(h)).min(1.0);
    let step = EDIT_STEP as f64;
    let side = |v: f64| ((v * scale / step).round().max(1.0) * step) as u32;
    Beside { pixels: as_it_is(pixels), view: as_it_is(resize(img, side(w), side(h), CatmullRom)), pull }
}

/// In its own shape, with about as many pixels as the new picture. Those after the first
/// have at most a megapixel: each one takes about 2 GB of main memory for that.
fn to_edit(file: &Path, size: Size, number: usize) -> Result<ToEdit, String> {
    let pixels = size.w * size.h;
    let pixels = if number > 0 { pixels.min(1 << 20) } else { pixels };
    let img = to_open(file)?;
    let (w, h) = sizes::with_shape(img.width(), img.height(), pixels);
    Ok(as_it_is(image::imageops::resize(&img, w, h, image::imageops::FilterType::Lanczos3)))
}

#[allow(clippy::too_many_arguments)]
fn enhance(
    text_encoder: &Path,
    read: &mut Option<ReadPrompt>,
    task: Option<&str>,
    length: (usize, usize),
    idea: &str,
    picture: Option<(PathBuf, First)>,
    seed: u64,
    stop: &AtomicBool,
    tell: &dyn Fn(News),
) -> candle_core::Result<News> {
    let start = Instant::now();
    let device = gpu::open()?;
    device.synchronize()?; // what the last job left is free only after this
    log(&format!("\nenhancing a prompt with {}{}", text_encoder.display(), gigabytes(&device)));
    let picture = picture.map(|(file, first)| reference(&file, first)).transpose().map_err(candle_core::Error::msg)?;
    if let Some(r) = &picture {
        log(&format!("with a reference picture, seen at {} x {}, {:?} first", r.width, r.height, r.first));
    }
    let (mut words, mut first) = (0, 0.0);
    let made = krea2::write::enhance(&[text_encoder.to_path_buf()], task, length, idea, picture.as_ref(), seed, &device, |text| {
        words += 1;
        if words == 1 {
            first = start.elapsed().as_secs_f32();
        }
        tell(News::Prompt(text.into(), false));
        !stop.load(Ordering::Relaxed)
    });
    krea2::laps::take_notes().iter().for_each(|n| log(&format!("         {n}")));
    log(&format!("{:7.1}s {words} words or parts of words, the first after {first:.1}s", start.elapsed().as_secs_f32()));
    let Some(made) = made? else { return Ok(News::Stopped) };
    *read = made.read;
    Ok(News::Prompt(made.text, true))
}

/// The upscaler, which may still be on its way to main memory.
#[derive(Default)]
struct Upscaling {
    ready: Option<Upscaler>,
    coming: Option<Coming>,
}

struct Coming {
    files: upscale::Files,
    /// How much is read, in thousandths.
    part: Arc<AtomicUsize>,
    /// With what there is to say about it.
    thread: std::thread::JoinHandle<candle_core::Result<(Upscaler, Vec<String>)>>,
}

impl Upscaling {
    /// Starts to read the files, unless they are there or on their way.
    fn prepare(&mut self, files: &upscale::Files, device: &Device) {
        let has = |f: Option<&upscale::Files>| f == Some(files);
        if has(self.ready.as_ref().map(Upscaler::files)) || has(self.coming.as_ref().map(|c| &c.files)) {
            return;
        }
        self.ready = None; // give its memory back first
        let part = Arc::new(AtomicUsize::new(0));
        let (theirs, files_, device) = (part.clone(), files.clone(), device.clone());
        let thread = std::thread::spawn(move || {
            let read = Upscaler::load(files_, &device, |p| theirs.store((p * 1000.0) as usize, Ordering::Relaxed));
            Ok((read?, krea2::laps::take_notes()))
        });
        self.coming = Some(Coming { files: files.clone(), part, thread });
    }

    /// Waits for it. `None` when the user stopped the wait, but it still comes.
    fn get(&mut self, stop: &AtomicBool, tell: &dyn Fn(News)) -> candle_core::Result<Option<&Upscaler>> {
        while let Some(c) = self.coming.take() {
            if c.thread.is_finished() {
                let (read, notes) = c.thread.join().map_err(|_| candle_core::Error::msg("the upscaler could not be read"))??;
                notes.iter().for_each(|n| log(&format!("         {n}")));
                self.ready = Some(read);
                break;
            }
            tell(News::Loading("the upscaler", c.part.load(Ordering::Relaxed) as f32 / 1000.0));
            self.coming = Some(c);
            if stop.load(Ordering::Relaxed) {
                return Ok(None);
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        Ok(self.ready.as_ref())
    }
}

/// `None` when the user stopped it.
fn upscaled(upscaler: &mut Upscaling, rgb: &[u8], size: Size, how: &Upscale, seed: u64, stop: &AtomicBool, tell: &dyn Fn(News)) -> candle_core::Result<Option<upscale::Picture>> {
    let start = Instant::now();
    let time = |what: &str| log(&format!("{:7.1}s {what}", start.elapsed().as_secs_f32()));
    let notes = || krea2::laps::take_notes().iter().for_each(|n| log(&format!("         {n}")));
    let device = gpu::open()?;
    log(&format!("upscaling {} x {} by {} with {}{}", size.w, size.h, how.times, how.files.model.display(), gigabytes(&device)));
    upscaler.prepare(&how.files, &device);
    let Some(ready) = upscaler.get(stop, tell)? else { return Ok(None) };
    time("upscaler loaded");
    let mut last = -1;
    let made = ready.picture(rgb, size.w as usize, size.h as usize, how.times as usize, seed, |done| {
        let tenth = (done * 10.0) as i32;
        if tenth != last {
            time(&format!("{} %{}", tenth * 10, gigabytes(&device)));
            last = tenth;
        }
        tell(News::Upscaling(done));
        !stop.load(Ordering::Relaxed)
    });
    notes();
    device.synchronize()?; // what it used is free only after this
    time(&format!("{}{}", if matches!(made, Ok(Some(_))) { "upscaled" } else { "not upscaled" }, gigabytes(&device)));
    made
}

fn enlarge(upscaler: &mut Upscaling, picture: PathBuf, how: &Upscale, stop: &AtomicBool, tell: &dyn Fn(News)) -> candle_core::Result<News> {
    let img = image::open(&picture).map_err(candle_core::Error::wrap)?.into_rgb8();
    let size = Size { w: img.width(), h: img.height() };
    log("");
    let Some(p) = upscaled(upscaler, img.as_raw(), size, how, 0, stop, tell)? else { return Ok(News::Stopped) };
    let prompt = gallery::prompt_in(&picture).unwrap_or_default();
    let mut settings = gallery::text_in(&picture, "settings").unwrap_or_default();
    settings += &upscale_note(how);
    Ok(done_from(img.into_raw(), size, done(p.rgb, Size { w: p.width as u32, h: p.height as u32 }, prompt, &settings, None)))
}

/// `gallery::took_in` reads it.
fn took(start: Instant) -> String {
    format!(", took {:.0} s", start.elapsed().as_secs_f32())
}

fn upscale_note(how: &Upscale) -> String {
    format!(", upscaled {} times with {}", how.times, models::name(&how.files.model))
}

/// Saves the picture, and gets it ready for the screen.
fn done(rgb: Vec<u8>, size: Size, prompt: String, settings: &str, remark: Option<String>) -> News {
    let file = store::save_picture(&rgb, size.w, size.h, &prompt, settings);
    let image = gallery::for_screen(image::RgbImage::from_raw(size.w, size.h, rgb).expect("the size is right"));
    News::Done { image, before: None, size, prompt, remark, file }
}

fn done_from(before: Vec<u8>, size: Size, mut news: News) -> News {
    if let News::Done { before: b, .. } = &mut news {
        *b = image::RgbImage::from_raw(size.w, size.h, before).map(|i| Arc::new(gallery::for_screen(i)));
    }
    news
}

/// The image model in main memory, one at a time.
enum Model {
    Krea2(Box<Krea2>),
    Moss(Box<MossImage>),
    Qwen21(Box<QwenImage21>),
    ZImage(Box<ZImagePipeline>),
    Klein(Box<KleinPipeline>),
}

impl Model {
    fn load(family: Family, files: &Files, device: &Device, tell: impl FnMut(f32)) -> candle_core::Result<Self> {
        Ok(match family {
            Family::Krea2 => Model::Krea2(Box::new(Krea2::load(files.clone(), Memory { squeeze: Some(GgmlDType::Q8_0), resident: None }, device, tell)?)),
            Family::Moss => Model::Moss(Box::new(MossImage::load(files.clone(), device, tell)?)),
            Family::Qwen21 => Model::Qwen21(Box::new(QwenImage21::load(files.clone(), device, tell)?)),
            Family::ZImage => Model::ZImage(Box::new(ZImagePipeline::load(files.clone(), device, tell)?)),
            Family::Klein4 | Family::Klein9 => Model::Klein(Box::new(KleinPipeline::load(files.clone(), device, tell)?)),
        })
    }

    fn files(&self) -> &Files {
        match self {
            Model::Krea2(k) => k.files(),
            Model::Moss(m) => m.files(),
            Model::Qwen21(q) => q.files(),
            Model::ZImage(z) => z.files(),
            Model::Klein(k) => k.files(),
        }
    }

    fn resident(&mut self) -> usize {
        match self {
            Model::Krea2(k) => k.resident(),
            Model::Moss(m) => m.resident(),
            Model::Qwen21(q) => q.resident(),
            Model::ZImage(z) => z.resident(),
            Model::Klein(k) => k.resident(),
        }
    }
}

/// The first time, what the model made of the pictures goes into the file as well, for
/// ComfyUI. Returns whether it was changed.
fn keep_reading(q: &QwenImage21, mut album: Album, pictures: &[ToEdit], file: &Path) -> Result<bool, String> {
    if pictures.len() < album.pages.len() || album.pages.iter().all(|p| p.latent.is_some()) {
        return Ok(false);
    }
    // The user may have changed it since.
    let now = Album::open(file)?;
    if now.pages.len() != album.pages.len() || now.pages.iter().zip(&album.pages).any(|(a, b)| a.picture != b.picture) {
        return Ok(false);
    }
    (album.name, album.kind) = (now.name, now.kind);
    for (page, picture) in album.pages.iter_mut().zip(pictures) {
        let Some((shape, numbers)) = q.reading(picture).map_err(|e| e.to_string())? else { return Ok(false) };
        page.latent = Some(Latent { shape, bytes: numbers.iter().flat_map(|n| n.to_le_bytes()).collect() });
    }
    album.save(file)?;
    Ok(true)
}

fn make(model: &mut Option<Model>, upscaler: &mut Upscaling, read: Option<ReadPrompt>, order: Order, stop: &AtomicBool, tell: &dyn Fn(News)) -> candle_core::Result<News> {
    let Order { family, files, loras, prompt, style, look, character, size, steps, guidance, negative, seed, boost, variety, edit, over, painted, refmod, upscale } = order;
    let start = Instant::now();
    let time = |what: &str| log(&format!("{:7.1}s {what}", start.elapsed().as_secs_f32()));
    log(&format!("\n{} x {}, {steps} steps, seed {seed}", size.w, size.h));
    let device = gpu::open()?;
    device.synchronize()?; // what the last job left is free only after this
    if model.as_ref().is_none_or(|m| *m.files() != files) {
        *model = None; // give its memory back before the next one is read
        tell(News::Loading("the model", 0.0));
        for f in [&files.image_model, &files.text_encoder[0], &files.decoder] {
            log(&format!("{} ({:.1} GB)", f.display(), f.metadata().map_or(0.0, |m| m.len() as f64 / 1e9)));
        }
        *model = Some(Model::load(family, &files, &device, |part| tell(News::Loading("the model", part)))?);
        time(&format!("model loaded{}", gigabytes(&device)));
    }
    let model = model.as_mut().expect("just loaded");
    if let Some(how) = &upscale {
        // Meanwhile, so that nobody waits for it later.
        upscaler.prepare(&how.files, &device);
    }
    for (path, strength) in &loras {
        log(&format!("LoRA {} at {strength}", path.display()));
    }
    if boost > 0.0 {
        log(&format!("prompt boost {boost:.2}"));
    }
    let strong = look.as_ref().map_or(String::new(), |(_, times)| format!(" at {times:.1}"));
    if let Some(style) = style {
        log(&format!("style {style}{strong}"));
    }
    if let Some(seed) = character {
        log(&format!("character {seed}"));
    }
    if variety > 0.0 {
        log(&format!("variety {variety:.1}"));
    }
    if family != Family::Krea2 {
        log(&format!("guidance {guidance:.1}{}", if negative.is_empty() { "" } else { ", with a negative prompt" }));
    }
    let partly = match (&painted, over.as_ref().map(|o| &o.0).or(edit.first())) {
        (Some(painted), Some(file)) => Partly::new(file, painted, size).map_err(candle_core::Error::msg)?,
        _ => None,
    };
    let renew = partly.as_ref().map(|p| p.patch.renew());
    if let (Some(p), Some(renew)) = (&partly, &renew) {
        let [x, y, w, h] = p.patch.crop;
        let new = renew.iter().filter(|r| **r).count() * 100 / renew.len();
        log(&format!("only a part of {} x {}: {w} x {h} from {x}, {y} on, {new}% of that is made new", p.picture.width(), p.picture.height()));
    }
    // What is made at once.
    let made = partly.as_ref().map_or(size, |p| p.patch.size);
    let begin = match &over {
        Some((file, strength)) => {
            let picture = match &partly {
                Some(p) => p.seen(),
                None => covering(&to_open(file).map_err(candle_core::Error::msg)?, made),
            };
            log(&format!("starting from an image, {strength:.2} of it may change"));
            Some((as_it_is(picture), *strength))
        }
        None => None,
    };
    let redo = Redo { renew: renew.as_deref(), over: begin.as_ref().map(|(p, strength)| (p, *strength)) };
    let first = partly.as_ref().filter(|_| over.is_none()).map(|p| Ok(p.seen()));
    let others = edit.iter().skip(first.is_some().into());
    let (mut edited, mut besides) = (Vec::new(), Vec::new());
    if family == Family::Krea2 {
        let pictures: Vec<RgbaImage> = first.into_iter().chain(others.map(|f| to_open(f))).collect::<Result<_, _>>().map_err(candle_core::Error::msg)?;
        // The last one has the things to take over.
        let pull = loras.iter().filter_map(|l| models::edits_with(&l.0)).max().unwrap_or(1);
        besides = pictures.iter().enumerate().map(|(i, p)| beside(p, made, if i + 1 == pictures.len() { pull } else { 1 })).collect();
    } else {
        let count = edit.len() - others.len();
        let others = others.enumerate().map(|(i, f)| to_edit(f, size, count + i));
        edited = first.map(|f| f.map(as_it_is)).into_iter().chain(others).collect::<Result<_, _>>().map_err(candle_core::Error::msg)?;
    }
    let mut album = None;
    let loaded = edited.len();
    if let Some(r) = refmod.as_ref().filter(|_| !family.edits()) {
        log(&format!("without the RefMod {}, which this model can't use", r.name));
    }
    if let Some(r) = refmod.as_ref().filter(|_| family.edits()) {
        let all = Album::open(&r.file).map_err(candle_core::Error::msg)?;
        let room = family.most_pictures().saturating_sub(loaded);
        edited.extend(all.pages.iter().take(room).map(|p| as_it_is(image::DynamicImage::ImageRgb8(p.picture.clone()).into_rgba8())));
        log(&format!("RefMod {}, {} of {} pictures, strength {:.2}", r.name, edited.len() - loaded, all.pages.len(), r.strength));
        album = Some(all);
    }
    for (i, b) in besides.iter().enumerate() {
        let (p, v) = (&b.pixels, &b.view);
        log(&format!("editing, image {} at {} x {}, seen at {} x {}, looked at {} times", i + 1, p.width, p.height, v.width, v.height, b.pull));
    }
    for (i, e) in edited.iter().enumerate() {
        log(&format!("editing, image {} seen at {} x {}", i + 1, e.width, e.height));
    }
    let report = |p| {
        time(&format!("{p:?}{}", gigabytes(&device)));
        krea2::laps::take_notes().iter().for_each(|n| log(&format!("         {n}")));
        tell(News::Progress(p));
        !stop.load(Ordering::Relaxed)
    };
    let (w, h, show) = (made.w as usize, made.h as usize, |p| tell(News::Preview(match &partly {
        Some(all) => all.preview(p),
        None => p,
    })));
    // The user's own words are what is saved, but the models get them without what they don't know.
    let typed = prompt;
    let mut prompt = words::plain(&typed);
    let look = look.map(|(words, times)| (words::plain(&words), times));
    let mut without = None;
    if let Some(r) = refmod.as_ref().filter(|_| album.is_some()) {
        // The first steps decide on light, so less of it takes less of every step.
        let share = if r.kind == refmods::Kind::Light { Share::Mixed(r.strength) } else { Share::Until(r.strength) };
        without = Some(Without { prompt: prompt.clone(), pictures: loaded, share });
        prompt = refmods::told(&prompt, &r.name, r.kind, loaded + 1, edited.len() - loaded);
    }
    let picture = match model {
        Model::Krea2(k) => {
            k.set_loras(&loras)?;
            k.set_boost(boost);
            k.set_stress(look);
            k.set_variety(variety);
            if let Some(r) = read {
                k.remember(r);
            }
            // It knows no signs for them, only words.
            let prompt = if besides.is_empty() { prompt.clone() } else { rename(&prompt, |n| format!("image {n}")) };
            k.picture(&prompt, &besides, redo, w, h, steps, seed, report, show)?
        }
        Model::Moss(m) => {
            m.set_loras(&loras)?;
            m.set_unwanted(negative.clone());
            m.set_stress(look);
            m.picture(&prompt, redo, w, h, steps, guidance, seed, report, show)?
        }
        Model::ZImage(z) => {
            z.set_loras(&loras)?;
            z.set_unwanted(negative.clone());
            z.set_stress(look);
            z.set_variety(variety);
            z.picture(&prompt, redo, w, h, steps, guidance, seed, report, show)?
        }
        Model::Klein(k) => {
            k.set_loras(&loras)?;
            k.set_unwanted(negative.clone());
            k.set_stress(look);
            // It knows no signs for them, only words.
            let named = |prompt: &str| if edited.is_empty() { prompt.to_string() } else { rename(prompt, |n| format!("image {n}")) };
            let prompt = named(&prompt);
            k.set_without(without.map(|w| Without { prompt: named(&w.prompt), ..w }));
            k.picture(&prompt, &edited, redo, w, h, steps, guidance, seed, report, show)?
        }
        Model::Qwen21(q) => {
            q.set_loras(&loras)?;
            q.set_unwanted(negative.clone());
            q.set_stress(look);
            let pace = models::pace([files.image_model.as_path()].into_iter().chain(loras.iter().map(|l| l.0.as_path())));
            let named = |prompt: &str| if edited.is_empty() { prompt.to_string() } else { rename(prompt, |n| format!("<image{n}>")) };
            let prompt = named(&prompt);
            q.set_without(without.map(|w| Without { prompt: named(&w.prompt), ..w }));
            let made = q.picture(&prompt, &edited, redo, w, h, steps, pace, guidance, seed, report, show)?;
            if let (Some(r), Some(album), true) = (&refmod, album, made.is_some()) {
                match keep_reading(q, album, &edited[loaded..], &r.file) {
                    Ok(false) => {}
                    Ok(true) => tell(News::RefMod),
                    // The image matters more.
                    Err(e) => log(&format!("the RefMod could not be completed: {e}")),
                }
            }
            made
        }
    };
    let Some(p) = picture else {
        time("stopped");
        return Ok(News::Stopped);
    };
    krea2::laps::take_notes().iter().for_each(|n| log(&format!("         {n}")));
    time(&format!("done, {} blocks stayed on the GPU", model.resident()));
    // What numbers that are none turn into.
    if p.rgb.iter().all(|v| *v == 0) {
        log("the image is black in every place, so something went wrong on the way");
        candle_core::bail!("The image came out all black, so it wasn't kept. This is a problem of the app with this model or graphics card, not of your prompt. Please report it with user\\logs\\log.txt");
    }
    let mut settings = format!("seed {seed}, {} x {}, {steps} steps, model {}", size.w, size.h, models::name(&files.image_model));
    for (path, strength) in &loras {
        settings += &format!(", LoRA {} at {strength}", models::name(path));
    }
    if family != Family::Krea2 {
        settings += &format!(", guidance {guidance:.1}");
    }
    if !edit.is_empty() {
        let names: Vec<_> = edit.iter().map(|f| f.file_name().unwrap_or_default().to_string_lossy()).collect();
        settings += &format!(", edited from {}", names.join(" + "));
    }
    if let Some((file, strength)) = &over {
        settings += &format!(", remixed from {} at {strength:.2}", file.file_name().unwrap_or_default().to_string_lossy());
    }
    if let Some(r) = refmod.filter(|_| family.edits()) {
        settings += &format!(", RefMod {}", r.name);
        if r.strength < 1.0 {
            settings += &format!(" at {:.2}", r.strength);
        }
    }
    if partly.is_some() {
        settings += ", only the painted part";
    }
    if boost > 0.0 {
        settings += &format!(", prompt boost {boost:.2}");
    }
    if let Some(style) = style {
        settings += &format!(", style {style}{strong}");
    }
    if let Some(seed) = character {
        settings += &format!(", character {seed}");
    }
    if variety > 0.0 {
        settings += &format!(", variety {variety:.1}");
    }
    // Last, because it may hold commas.
    if !negative.is_empty() {
        settings += &format!(", negative prompt {negative}");
    }
    let prompt = typed;
    let p = match partly {
        Some(partly) => partly.whole(p),
        None => p,
    };
    let size = Size { w: p.width as u32, h: p.height as u32 }; // some VAEs double it
    let mut remark = p.prompt_was_cut.then(|| "The prompt was too long, so its last part was left out.".to_string());
    // A picture that was only changed in a part can be large already.
    let large = size.w * size.h > LARGEST_TO_UPSCALE;
    if upscale.is_some() && large {
        remark = Some("Not upscaled, because this image is large already.".into());
    }
    if let Some(how) = upscale.filter(|_| !large) {
        // Something to look at in the meantime.
        tell(News::Preview(Preview { width: p.width, height: p.height, rgb: p.rgb.clone() }));
        match upscaled(upscaler, &p.rgb, size, &how, seed, stop, tell) {
            Ok(Some(large)) => {
                settings += &upscale_note(&how);
                settings += &took(start);
                let news = done(large.rgb, Size { w: large.width as u32, h: large.height as u32 }, prompt, &settings, remark);
                return Ok(done_from(p.rgb, size, news));
            }
            Ok(None) => remark = Some("Not upscaled, this is the image in its normal size. You stopped it.".into()),
            Err(e) => {
                krea2::laps::take_notes().iter().for_each(|n| log(&format!("         {n}")));
                log(&format!("failed: {e}"));
                *upscaler = Upscaling::default();
                let why = if krea2::pipeline::is_full(&e) { "Your graphics card ran out of memory. Try fewer times.".to_string() } else { e.to_string() };
                remark = Some(format!("Not upscaled, this is the image in its normal size. {why}"));
            }
        }
    }
    settings += &took(start);
    Ok(done(p.rgb, size, prompt, &settings, remark))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_picture_to_start_from_is_cut_to_the_new_shape() {
        // Red in the middle third, across.
        let img = RgbaImage::from_fn(300, 100, |x, _| image::Rgba([if (100..200).contains(&x) { 255 } else { 0 }, 0, 0, 255]));
        let new = covering(&img, Size { w: 512, h: 512 });
        assert_eq!(new.dimensions(), (512, 512));
        assert!(new.pixels().all(|p| p.0[0] > 200), "only the middle is left");
    }

    #[test]
    fn pictures_beside_a_new_one() {
        let sizes = |w, h, new| {
            let b = beside(&RgbaImage::new(w, h), new, 1);
            ((b.pixels.width, b.pixels.height), (b.view.width, b.view.height))
        };
        let wide = Size { w: 1248, h: 832 };
        // The same shape, or nearly.
        assert_eq!(sizes(3000, 2000, wide), ((1248, 832), (768, 512)));
        assert_eq!(sizes(3100, 2000, wide), ((1248, 832), (768, 480)));
        // Another shape lies inside, and small ones are not made larger for the text encoder.
        assert_eq!(sizes(500, 1000, wide), ((416, 832), (384, 768)));
        assert_eq!(sizes(300, 300, wide), ((832, 832), (288, 288)));
    }
}
