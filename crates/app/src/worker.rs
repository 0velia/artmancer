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
use image::{GrayImage, ImageBuffer, RgbImage, RgbaImage};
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
use crate::store::{self, log, AttentionMode, BackendChoice};
use crate::words;

/// Pixels of a picture that Upscale still makes larger by itself: the largest that a
/// model makes, and a bit.
const LARGEST_TO_UPSCALE: u32 = sizes::MAX_PIXELS / 8 * 9;

pub enum Job {
    Picture(Box<Order>),
    /// Makes a video with MiniMax H3 from a prompt.
    Video(Box<VideoOrder>),
    /// Makes a full prompt out of a few words.
    Enhance {
        text_encoder: PathBuf,
        /// The user's own instructions, if there are any.
        task: Option<String>,
        words: (usize, usize),
        idea: String,
        /// What the picture should not have.
        avoid: String,
        /// What a RefMod shows, which this model doesn't see.
        more: String,
        /// A picture to write from as well.
        reference: Option<(PathBuf, First)>,
        seed: u64,
    },
    /// Makes a finished picture larger, as a new file.
    Upscale { picture: PathBuf, how: Upscale, backend: BackendChoice, attention_mode: AttentionMode },
    /// Probes available GPU backends for the selected preference.
    ProbeBackend(BackendChoice),
    /// Releases any cached model from GPU memory.
    Unload,
}

#[derive(Clone)]
pub struct Upscale {
    pub files: upscale::Files,
    /// How much Kandinsky may make up, from 0 to 8. `None` for SeedVR2.
    pub creativity: Option<usize>,
    /// How much of the upscaler's work gets into the picture. The rest is the picture as
    /// it was, only larger.
    pub strength: f32,
    pub times: u32,
}

#[derive(Clone)]
pub struct Order {
    pub backend: BackendChoice,
    pub attention_mode: AttentionMode,
    pub family: Family,
    pub files: Files,
    /// With the strength of each.
    pub loras: Vec<(PathBuf, f64)>,
    pub prompt: String,
    /// The parts that the prompt was put together from.
    pub recipe: String,
    /// The name of the look that is already in the prompt.
    pub style: Option<&'static str>,
    /// Its words there, and how many times they count.
    pub look: Vec<(String, f64)>,
    /// The seed of the character that is already in the prompt.
    pub character: Option<u64>,
    pub size: Size,
    pub steps: usize,
    /// How hard MOSS-Image steers away from a picture of nothing.
    pub guidance: f64,
    /// What the picture should not have. Empty when nothing steers away from it.
    pub negative: String,
    /// How hard Qwen Image 2.1 stays away from it without guidance, by turning the sign of what
    /// those words say (Value Sign Flip). 0 leaves it to guidance.
    pub vsf: f64,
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

/// Makes the finished clip larger, with NVIDIA RTX Video Super Resolution.
#[derive(Clone)]
pub struct VideoUpscale {
    pub times: u32,
    /// The folder with the downloaded NVIDIA VFX libraries.
    pub dir: PathBuf,
}

/// A video to make with MiniMax H3.
#[derive(Clone)]
pub struct VideoOrder {
    pub backend: BackendChoice,
    pub attention_mode: AttentionMode,
    /// The DiT as image model, the text encoder, and the video VAE.
    pub files: Files,
    pub prompt: String,
    pub width: usize,
    pub height: usize,
    /// Frames asked for; the clip has the nearest 17k + 5 at or above it.
    pub frames: usize,
    pub steps: usize,
    pub seed: u64,
    /// The sound VAE, when it was found; without it the clip is silent.
    pub audio_vae: Option<PathBuf>,
    /// The LoRAs to use on the DiT, each with its strength.
    pub loras: Vec<(PathBuf, f64)>,
    /// Pictures the clip starts from and ends on, for image-to-video.
    pub first: Option<PathBuf>,
    pub last: Option<PathBuf>,
    /// Makes the clip larger once it is made, on RTX cards.
    pub upscale: Option<VideoUpscale>,
}

/// A finished clip, with every RGB frame so that it can play in the window at once.
pub struct VideoMade {
    pub frames: Arc<Vec<Vec<u8>>>,
    pub width: usize,
    pub height: usize,
    pub count: usize,
    /// The first frame as a picture in the gallery, and the clip beside it.
    pub png: Option<PathBuf>,
    pub mp4: Option<PathBuf>,
    pub prompt: String,
    pub size: Size,
    pub seed: u64,
    /// How many seconds the clip took, from Generate until it was there.
    pub took: u32,
    /// Whether the clip has a sound track.
    pub sound: bool,
    /// Interleaved stereo 16-bit samples at 32 kHz, for playing in the app.
    pub audio: Option<Arc<Vec<i16>>>,
    pub error: Option<String>,
    /// Something to tell the user, such as why the clip was not upscaled.
    pub remark: Option<String>,
}

pub enum News {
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
    /// A video was made.
    Video(Box<VideoMade>),
    /// The better prompt so far, and whether it is finished.
    Prompt(String, bool),
    Stopped,
    Failed(String),
    Backend(BackendStatus),
    ModelLoaded(Option<String>),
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
            let mut model: Option<Model> = None;
            let mut read: Option<ReadPrompt> = None;
            let mut upscaler = Upscaling::default();
            for job in inbox {
                let (made, what) = match job {
                    Job::Picture(order) => (make(&mut model, &mut upscaler, read.take(), *order, &stopped, &tell), "The image could not be made"),
                    Job::Video(order) => (make_video(&mut model, *order, &stopped, &tell), "The video could not be made"),
                    Job::Enhance { text_encoder, task, words, idea, avoid, more, reference, seed } => {
                        let mut write = || enhance(&text_encoder, &mut read, task.as_deref(), words, &idea, &avoid, &more, reference.clone(), seed, &stopped, &tell);
                        let mut made = write();
                        if made.as_ref().is_err_and(BackendError::is_full) && model.is_some() {
                            log("the GPU is too full, again without the image model on it");
                            model = None;
                            tell(News::ModelLoaded(None));
                            made = write();
                        }
                        (made, "Your prompt could not be enhanced")
                    }
                    Job::Upscale { picture, how, backend, attention_mode } => {
                        #[cfg(feature = "vulkan")]
                        if let Some(Model::SdVulkan(ref mut sd)) = model {
                            let _ = sd.unload();
                            model = None;
                            tell(News::ModelLoaded(None));
                        }
                        (enlarge(&mut upscaler, picture, &how, backend, attention_mode, &stopped, &tell), "The image could not be made larger")
                    }
                    Job::ProbeBackend(choice) => {
                        tell(News::Backend(probe_backend_status(choice)));
                        continue;
                    }
                    Job::Unload => {
                        #[cfg(feature = "vulkan")]
                        if let Some(Model::SdVulkan(ref mut sd)) = model {
                            let _ = sd.unload();
                        }
                        model = None;
                        read = None;
                        upscaler.unload_vulkan();
                        upscaler = Upscaling::default();
                        log("model unloaded");
                        tell(News::ModelLoaded(None));
                        continue;
                    }
                };
                tell(made.unwrap_or_else(|e| {
                    model = None; // may be half way through something
                    tell(News::ModelLoaded(None));
                    krea2::laps::take_notes().iter().for_each(|n| log(&format!("         {n}")));
                    log(&format!("failed: {e}"));
                    if e.is_full() {
                        News::Failed(format!("{what}: your graphics card ran out of memory. Make the image smaller, such as 832 x 1248, and larger afterwards with Upscale. Reference images and RefMods need memory too."))
                    } else {
                        News::Failed(format!("{what}: {e}"))
                    }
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackendKind {
    Cuda,
    Vulkan,
    #[allow(dead_code)]
    None,
}

#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BackendCapabilities {
    pub kind: BackendKind,
    pub name: &'static str,
    pub available: bool,
    pub families: &'static [Family],
    pub loras: bool,
    pub edit: bool,
    pub enhance: bool,
    pub upscale: bool,
    pub variety: bool,
    pub progress: bool,
    pub cancel: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BackendStatus {
    pub choice: BackendChoice,
    pub active: Option<BackendKind>,
    pub device_label: Option<String>,
    pub error: Option<String>,
    pub cuda_available: bool,
    pub vulkan_available: bool,
}

const CUDA_FAMILIES: [Family; 7] = [Family::Krea2, Family::ZImage, Family::Qwen21, Family::Moss, Family::Klein4, Family::Klein9, Family::MiniMaxH3];
const VULKAN_FAMILIES: [Family; 7] = [
    Family::ZImage,
    Family::Klein4,
    Family::Klein9,
    Family::Krea2,
    Family::Qwen21,
    Family::QwenEdit2511,
    Family::Moss,
];

pub fn family_supports_edit(kind: BackendKind, family: Family) -> bool {
    match kind {
        BackendKind::Cuda => family.edits() || family == Family::Krea2,
        BackendKind::Vulkan => matches!(
            family,
            Family::Klein4 | Family::Klein9 | Family::Krea2 | Family::Qwen21 | Family::QwenEdit2511
        ),
        BackendKind::None => false,
    }
}

pub fn family_supports_lora(kind: BackendKind, family: Family) -> bool {
    match kind {
        BackendKind::Cuda => true,
        BackendKind::Vulkan => matches!(family, Family::Klein9 | Family::Krea2),
        BackendKind::None => false,
    }
}

pub fn backend_capabilities(kind: BackendKind) -> BackendCapabilities {
    match kind {
        BackendKind::Cuda => BackendCapabilities {
            kind,
            name: "cuda",
            available: true,
            families: &CUDA_FAMILIES,
            loras: true,
            edit: true,
            enhance: true,
            upscale: true,
            variety: true,
            progress: true,
            cancel: true,
        },
        BackendKind::Vulkan => BackendCapabilities {
            kind,
            name: "vulkan",
            available: true,
            families: &VULKAN_FAMILIES,
            loras: true,
            edit: true,
            enhance: false,
            upscale: true,
            variety: false,
            progress: true,
            cancel: true,
        },
        BackendKind::None => BackendCapabilities {
            kind,
            name: "none",
            available: false,
            families: &[],
            loras: false,
            edit: false,
            enhance: false,
            upscale: false,
            variety: false,
            progress: false,
            cancel: false,
        },
    }
}

pub fn attention_mode_supported(
    backend: BackendKind,
    family: Family,
    mode: AttentionMode,
    device_label: Option<&str>,
) -> Result<(), String> {
    match backend {
        BackendKind::Cuda => Ok(()),
        BackendKind::None => Err("no active GPU backend".to_string()),
        BackendKind::Vulkan => {
            if !backend_capabilities(BackendKind::Vulkan).families.contains(&family) {
                return Err("this model family is not supported on Vulkan backend".to_string());
            }
            if family == Family::QwenEdit2511 && mode != AttentionMode::Precise {
                return Err("Balanced/Fast attention modes are not validated for Qwen Image Edit 2511; use Precise".to_string());
            }
            if mode == AttentionMode::Balanced && family == Family::Krea2 {
                return Err("Balanced (FP16 attention scores) is not supported for Krea 2 FP8 due to FP16 score overflow".to_string());
            }
            #[cfg(feature = "vulkan")]
            {
                let dev_name = device_label
                    .and_then(|l| l.split(':').next())
                    .map(str::trim)
                    .filter(|s| !s.is_empty());
                let resolved;
                let dev = match dev_name {
                    Some(d) => d,
                    None => {
                        resolved = crate::sd_ffi::find_vulkan_device()
                            .map(|(n, _)| n)
                            .ok_or_else(|| "no Vulkan GPU device found".to_string())?;
                        &resolved
                    }
                };
                crate::sd_ffi::attn_type_supported(dev, mode.native_attn_type())
            }
            #[cfg(not(feature = "vulkan"))]
            {
                let _ = device_label;
                Err("this version of the app was built without Vulkan support".to_string())
            }
        }
    }
}

fn probe_cuda() -> Result<String, String> {
    if cfg!(feature = "cuda") {
        // Takes nothing of the card, unlike `gpu::open`.
        gpu::card().map(|(name, memory)| format!("{name}, {} GB", (memory as f64 / f64::from(1 << 30)).round()))
    } else {
        Err("this version of the app was built without CUDA support".to_string())
    }
}

fn probe_vulkan() -> Result<String, String> {
    #[cfg(feature = "vulkan")]
    {
        crate::sd_ffi::find_vulkan_device()
            .map(|(name, desc)| if desc.is_empty() { name } else { format!("{name}: {desc}") })
            .ok_or_else(|| "no Vulkan GPU device found".to_string())
    }
    #[cfg(not(feature = "vulkan"))]
    {
        Err("this version of the app was built without Vulkan support".to_string())
    }
}

fn resolve_backend_with(
    choice: BackendChoice,
    cuda: Result<String, String>,
    vulkan: Result<String, String>,
) -> BackendStatus {
    let cuda_available = cuda.is_ok();
    let vulkan_available = vulkan.is_ok();
    let (active, device_label, error) = match choice {
        BackendChoice::Auto => match (cuda, vulkan) {
            (Ok(dev), _) => (Some(BackendKind::Cuda), Some(dev), None),
            (Err(_), Ok(dev)) => (Some(BackendKind::Vulkan), Some(dev), None),
            (Err(ce), Err(ve)) => (
                None,
                None,
                Some(format!("No supported GPU backend is available (CUDA: {ce}; Vulkan: {ve})")),
            ),
        },
        BackendChoice::Cuda => match cuda {
            Ok(dev) => (Some(BackendKind::Cuda), Some(dev), None),
            Err(e) => (None, None, Some(format!("CUDA backend unavailable: {e}"))),
        },
        BackendChoice::Vulkan => match vulkan {
            Ok(dev) => (Some(BackendKind::Vulkan), Some(dev), None),
            Err(e) => (None, None, Some(format!("Vulkan backend unavailable: {e}"))),
        },
    };
    BackendStatus {
        choice,
        active,
        device_label,
        error,
        cuda_available,
        vulkan_available,
    }
}

pub fn probe_backend_status(choice: BackendChoice) -> BackendStatus {
    // A choice made in a build with both counts for nothing in one that has only one.
    let both = cfg!(all(feature = "cuda", feature = "vulkan"));
    let (cuda, vulkan) = (probe_cuda(), probe_vulkan());
    // Nor does anyone want to read about the other one then.
    let why = if cfg!(feature = "vulkan") { vulkan.clone().err() } else { cuda.clone().err() };
    let mut status = resolve_backend_with(if both { choice } else { BackendChoice::Auto }, cuda, vulkan);
    if !both && status.active.is_none() {
        status.error = why;
    }
    status
}

fn resolve_backend(choice: BackendChoice) -> Result<BackendKind, BackendError> {
    let status = probe_backend_status(choice);
    status.active.ok_or_else(|| {
        BackendError::BackendMsg(status.error.unwrap_or_else(|| "No supported GPU backend is available".to_string()))
    })
}

#[derive(Debug)]
enum BackendError {
    Unsupported(&'static str),
    Candle(candle_core::Error),
    BackendMsg(String),
    #[cfg(feature = "vulkan")]
    Backend(String),
}

impl BackendError {
    fn is_full(&self) -> bool {
        match self {
            Self::Candle(e) => krea2::pipeline::is_full(e),
            Self::BackendMsg(msg) => is_oom_message(msg),
            #[cfg(feature = "vulkan")]
            Self::Backend(msg) => is_oom_message(msg),
            Self::Unsupported(_) => false,
        }
    }

    fn msg(message: impl std::fmt::Display) -> Self {
        Self::Candle(candle_core::Error::msg(message))
    }
}

fn is_oom_message(msg: &str) -> bool {
    let lower = msg.to_ascii_lowercase();
    lower.contains("out of memory")
        || lower.contains("out of device memory")
        || lower.contains("out of host memory")
        || lower.contains("outofdevicememory")
        || lower.contains("outofhostmemory")
        || lower.contains("bad_alloc")
        || lower.contains("insufficient memory")
        || lower.contains("insufficient virtual memory")
        || lower.contains("failed to allocate")
        || lower.contains("not enough memory")
}

#[cfg(feature = "vulkan")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct HostMemoryStats {
    avail_phys_bytes: u64,
    total_phys_bytes: u64,
    avail_commit_bytes: u64,
    working_set_bytes: u64,
    commit_bytes: u64,
}

#[cfg(all(feature = "vulkan", windows))]
fn query_host_memory_stats() -> Option<HostMemoryStats> {
    #[repr(C)]
    struct MemoryStatusEx {
        dw_length: u32,
        dw_memory_load: u32,
        ull_total_phys: u64,
        ull_avail_phys: u64,
        ull_total_page_file: u64,
        ull_avail_page_file: u64,
        ull_total_virtual: u64,
        ull_avail_virtual: u64,
        ull_avail_extended_virtual: u64,
    }

    #[repr(C)]
    struct ProcessMemoryCounters {
        cb: u32,
        page_fault_count: u32,
        peak_working_set_size: usize,
        working_set_size: usize,
        quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize,
        quota_peak_non_paged_pool_usage: usize,
        quota_non_paged_pool_usage: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
        fn GetCurrentProcess() -> *mut std::ffi::c_void;
        fn K32GetProcessMemoryInfo(
            process: *mut std::ffi::c_void,
            ppsmem_counters: *mut ProcessMemoryCounters,
            cb: u32,
        ) -> i32;
    }

    let mut status = MemoryStatusEx {
        dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
        dw_memory_load: 0,
        ull_total_phys: 0,
        ull_avail_phys: 0,
        ull_total_page_file: 0,
        ull_avail_page_file: 0,
        ull_total_virtual: 0,
        ull_avail_virtual: 0,
        ull_avail_extended_virtual: 0,
    };
    if unsafe { GlobalMemoryStatusEx(&mut status) } == 0 {
        return None;
    }

    let mut counters = ProcessMemoryCounters {
        cb: std::mem::size_of::<ProcessMemoryCounters>() as u32,
        page_fault_count: 0,
        peak_working_set_size: 0,
        working_set_size: 0,
        quota_peak_paged_pool_usage: 0,
        quota_paged_pool_usage: 0,
        quota_peak_non_paged_pool_usage: 0,
        quota_non_paged_pool_usage: 0,
        pagefile_usage: 0,
        peak_pagefile_usage: 0,
    };
    let proc_ok = unsafe {
        K32GetProcessMemoryInfo(
            GetCurrentProcess(),
            &mut counters,
            std::mem::size_of::<ProcessMemoryCounters>() as u32,
        )
    };
    if proc_ok == 0 {
        return None;
    }

    Some(HostMemoryStats {
        avail_phys_bytes: status.ull_avail_phys,
        total_phys_bytes: status.ull_total_phys,
        avail_commit_bytes: status.ull_avail_page_file,
        working_set_bytes: counters.working_set_size as u64,
        commit_bytes: counters.pagefile_usage as u64,
    })
}

#[cfg(all(feature = "vulkan", not(windows)))]
fn query_host_memory_stats() -> Option<HostMemoryStats> {
    None
}

#[cfg(feature = "vulkan")]
#[derive(Debug, PartialEq, Eq)]
enum SeedVr2MemoryAssessment {
    Ok,
    Warn(String),
    Reject(String),
}

#[cfg(feature = "vulkan")]
fn assess_seedvr2_memory(
    out_w: u32,
    out_h: u32,
    model_bytes: u64,
    stats: HostMemoryStats,
) -> SeedVr2MemoryAssessment {
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    let base = model_bytes.max(8 * 1024 * 1024 * 1024);
    let out_mp = ((out_w as f64) * (out_h as f64)) / (1024.0 * 1024.0);
    let extra_mp = (out_mp - 1.0).max(0.0);
    let required_commit = base.saturating_add(((3.0 + extra_mp * 8.0) * GIB) as u64);
    let recommended_phys = base.saturating_add(((2.0 + extra_mp * 5.0) * GIB) as u64);

    let summary = format!(
        "Available RAM: {:.1}/{:.1} GiB, Working Set: {:.1} GiB, Process Commit: {:.1} GiB, Commit Headroom: {:.1} GiB",
        stats.avail_phys_bytes as f64 / GIB,
        stats.total_phys_bytes as f64 / GIB,
        stats.working_set_bytes as f64 / GIB,
        stats.commit_bytes as f64 / GIB,
        stats.avail_commit_bytes as f64 / GIB,
    );

    if stats.avail_commit_bytes < required_commit {
        return SeedVr2MemoryAssessment::Reject(format!(
            "Insufficient memory budget for SeedVR2 {out_w}x{out_h} upscale (estimated commit need: {:.1} GiB; {summary}). Try a smaller image or lower upscale factor.",
            required_commit as f64 / GIB,
        ));
    }
    if stats.avail_phys_bytes < recommended_phys {
        return SeedVr2MemoryAssessment::Warn(format!(
            "warning: SeedVR2 {out_w}x{out_h} upscale is memory-intensive ({summary}; recommended free RAM: {:.1} GiB) — heavy paging may occur",
            recommended_phys as f64 / GIB,
        ));
    }
    SeedVr2MemoryAssessment::Ok
}

#[cfg(feature = "vulkan")]
fn resolve_qwen35_tokenizer() -> Result<PathBuf, String> {
    let mut candidates = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join("qwen35-tokenizer.json"));
            candidates.push(dir.join("assets").join("qwen35-tokenizer.json"));
        }
    }
    candidates.push(PathBuf::from("crates/krea2/assets/qwen35-tokenizer.json"));
    if let Some(found) = candidates.into_iter().find(|p| p.is_file()) {
        return Ok(found);
    }
    let cached = std::env::temp_dir().join("artmancer-qwen35-tokenizer.json");
    let expected_len = krea2::text::QWEN35_TOKENIZER_JSON.len() as u64;
    if cached.metadata().map(|m| m.len()).ok() != Some(expected_len) {
        std::fs::write(&cached, krea2::text::QWEN35_TOKENIZER_JSON)
            .map_err(|e| format!("failed to write qwen35-tokenizer.json to {}: {e}", cached.display()))?;
    }
    Ok(cached)
}

impl std::fmt::Display for BackendError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unsupported(message) => f.write_str(message),
            Self::Candle(err) => err.fmt(f),
            Self::BackendMsg(message) => f.write_str(message),
            #[cfg(feature = "vulkan")]
            Self::Backend(message) => f.write_str(message),
        }
    }
}

impl From<candle_core::Error> for BackendError {
    fn from(err: candle_core::Error) -> Self {
        Self::Candle(err)
    }
}

enum BackendDevice {
    Cuda(Device),
    #[cfg(feature = "vulkan")]
    Vulkan { device_name: String },
}

impl BackendDevice {
    fn open(kind: BackendKind) -> Result<Self, BackendError> {
        let caps = backend_capabilities(kind);
        match kind {
            BackendKind::Cuda if caps.available => {
                let device = gpu::open()?;
                device.synchronize()?; // what the last job left is free only after this
                Ok(Self::Cuda(device))
            }
            #[cfg(feature = "vulkan")]
            BackendKind::Vulkan => {
                let (device_name, _desc) = crate::sd_ffi::find_vulkan_device()
                    .ok_or_else(|| BackendError::Unsupported("no Vulkan GPU device found"))?;
                Ok(Self::Vulkan { device_name })
            }
            #[cfg(not(feature = "vulkan"))]
            BackendKind::Vulkan => Err(BackendError::Unsupported("this version of the app was built without Vulkan support")),
            BackendKind::None | BackendKind::Cuda => Err(BackendError::Unsupported("this version of the app was built without GPU backend support")),
        }
    }

    fn kind(&self) -> BackendKind {
        match self {
            Self::Cuda(_) => BackendKind::Cuda,
            #[cfg(feature = "vulkan")]
            Self::Vulkan { .. } => BackendKind::Vulkan,
        }
    }

    fn try_as_cuda(&self) -> Option<&Device> {
        match self {
            Self::Cuda(d) => Some(d),
            #[cfg(feature = "vulkan")]
            Self::Vulkan { .. } => None,
        }
    }

    fn as_cuda(&self) -> Result<&Device, BackendError> {
        self.try_as_cuda().ok_or(BackendError::Unsupported("operation requires CUDA backend"))
    }

    fn memory_note(&self) -> String {
        match self {
            Self::Cuda(d) => gigabytes(d),
            #[cfg(feature = "vulkan")]
            Self::Vulkan { device_name } => crate::sd_ffi::device_memory(device_name)
                .map_or(String::new(), |(free, all)| format!(", {:.1} of {:.1} GB free on the GPU", free as f64 / 1e9, all as f64 / 1e9)),
        }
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
/// all of it, but smaller. With a mask, both only get the white part of it.
fn beside(img: &RgbaImage, mask: Option<&GrayImage>, new: Size, pull: usize) -> Beside {
    use image::imageops::{crop_imm, resize, FilterType::CatmullRom};
    let pixels = within(img, new);
    let mask = mask.map(|m| squares(&within(m, new))).filter(|m| m.contains(&true)).zip(mask);
    let (seen, most) = match mask.as_ref().and_then(|(_, m)| heart(m)) {
        Some([x, y, w, h]) => (std::borrow::Cow::Owned(crop_imm(img, x, y, w, h).to_image()), 2.0),
        None => (std::borrow::Cow::Borrowed(img), 1.0),
    };
    let (w, h) = (seen.width() as f64, seen.height() as f64);
    let scale = (VIEW / w.max(h)).min(most);
    let step = EDIT_STEP as f64;
    let side = |v: f64| ((v * scale / step).round().max(1.0) * step) as u32;
    let view = resize(seen.as_ref(), side(w), side(h), CatmullRom);
    Beside { pixels: as_it_is(pixels), view: as_it_is(view), pull, mask: mask.map(|m| m.0) }
}

/// Which squares of 16 pixels are more white than black, row by row.
fn squares(mask: &GrayImage) -> Vec<bool> {
    const SIDE: u32 = 16;
    let (across, down) = (mask.width() / SIDE, mask.height() / SIDE);
    let white = |x: u32, y: u32| (0..SIDE * SIDE).map(|i| mask.get_pixel(x * SIDE + i % SIDE, y * SIDE + i / SIDE).0[0] as u32).sum::<u32>() >= 128 * SIDE * SIDE;
    (0..down).flat_map(|y| (0..across).map(move |x| (x, y))).map(|(x, y)| white(x, y)).collect()
}

/// The largest rectangle of a mask with little black in it, as x, y, width and height.
/// The text encoder can't leave parts of a picture out, so it gets nothing but this one.
fn heart(mask: &GrayImage) -> Option<[u32; 4]> {
    const FINE: u32 = 64;
    /// How many times as much black counts as white. With 3, a tilted head lost one of its eyes,
    /// and the face came out as another one. A little of what is around it does no harm.
    const BLACK: i64 = 1;
    let (w, h) = mask.dimensions();
    let step = w.max(h).div_ceil(FINE).max(1);
    let (across, down) = ((w / step) as usize, (h / step) as usize);
    let worth = |x: usize, y: usize| {
        let part = image::imageops::crop_imm(mask, x as u32 * step, y as u32 * step, step, step).to_image();
        let white = part.iter().map(|v| *v as i64).sum::<i64>();
        white - BLACK * (255 * (step * step) as i64 - white)
    };
    let worth: Vec<Vec<i64>> = (0..down).map(|y| (0..across).map(|x| worth(x, y)).collect()).collect();
    let mut best = (0, [0; 4]);
    for top in 0..down {
        let mut columns = vec![0; across];
        for (bottom, row) in worth.iter().enumerate().skip(top) {
            let (mut sum, mut left) = (0, 0);
            for x in 0..across {
                columns[x] += row[x];
                if sum <= 0 {
                    (sum, left) = (0, x);
                }
                sum += columns[x];
                if sum > best.0 {
                    best = (sum, [left, top, x + 1 - left, bottom + 1 - top]);
                }
            }
        }
    }
    (best.0 > 0).then(|| best.1.map(|v| v as u32 * step))
}

/// Cut to what the mask keeps, with plain grey around it. For models that can't leave parts of a
/// picture out: with a cut alone, a bit of collar was enough to bring the whole sweater back.
/// Krea 2 must not get this, since it paints the grey.
pub fn only(img: &RgbaImage, mask: &GrayImage) -> Option<RgbaImage> {
    const GREY: u32 = 128;
    let mut sides: Option<[u32; 4]> = None;
    for (x, y, _) in mask.enumerate_pixels().filter(|p| p.2 .0[0] >= 128) {
        let [l, t, r, b] = sides.unwrap_or([x, y, x, y]);
        sides = Some([l.min(x), t.min(y), r.max(x), b.max(y)]);
    }
    let [l, t, r, b] = sides?;
    // The models want both sides in whole steps. A picture of a RefMod has them already, so there is
    // always room for a little more grey.
    let grown = |from: u32, to: u32, side: u32| {
        let step = EDIT_STEP as u32;
        let long = (to + 1 - from).next_multiple_of(step).min(side / step * step);
        let start = (from + to + 1).saturating_sub(long) / 2;
        (start.min(side - long), long)
    };
    let ((l, w), (t, h)) = (grown(l, r, img.width()), grown(t, b, img.height()));
    let mut part = image::imageops::crop_imm(img, l, t, w, h).to_image();
    for (x, y, p) in part.enumerate_pixels_mut() {
        let keep = mask.get_pixel(l + x, t + y).0[0] as u32;
        for c in &mut p.0[..3] {
            *c = ((*c as u32 * keep + GREY * (255 - keep)) / 255) as u8;
        }
    }
    Some(part)
}

/// Cut to the shape of the new picture if it is nearly the same, or else inside it.
fn within<P>(img: &ImageBuffer<P, Vec<u8>>, new: Size) -> ImageBuffer<P, Vec<u8>>
where
    P: image::Pixel<Subpixel = u8> + 'static,
{
    use image::imageops::{crop_imm, resize, FilterType::CatmullRom};
    let (w, h) = (img.width() as f64, img.height() as f64);
    let (across, down) = (new.w as f64 / w, new.h as f64 / h);
    if (across / down - 1.0).abs() <= NEARLY {
        let scale = across.max(down);
        let (cw, ch) = (((new.w as f64 / scale).round() as u32).clamp(1, img.width()), ((new.h as f64 / scale).round() as u32).clamp(1, img.height()));
        let part = crop_imm(img, (img.width() - cw) / 2, (img.height() - ch) / 2, cw, ch).to_image();
        resize(&part, new.w, new.h, CatmullRom)
    } else {
        let side = |v: f64, most: u32| ((v * across.min(down) / 16.0).round() as u32 * 16).clamp(16, most);
        resize(img, side(w, new.w), side(h, new.h), CatmullRom)
    }
}

/// How many pixels of a RefMod's picture Krea 2 sees at most. As large as the new picture, it
/// took three times as long at 4 megapixels, because nothing of the model fitted beside it.
const REFMOD_PIXELS: f64 = 1048576.0;

/// The same, but small, in the middle of the new picture. Spread over all of it, the face became
/// another one; in the middle it is as good as at full size.
fn beside_small(img: &RgbaImage, mask: Option<&GrayImage>, new: Size, pull: usize) -> Beside {
    let scale = (REFMOD_PIXELS / (new.w as f64 * new.h as f64)).sqrt();
    if scale >= 1.0 {
        return beside(img, mask, new, pull);
    }
    let side = |n: u32| ((n as f64 * scale / 16.0).round() as u32 * 16).max(16);
    let small = Size { w: side(new.w), h: side(new.h) };
    beside(img, mask, small, pull)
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
    avoid: &str,
    more: &str,
    picture: Option<(PathBuf, First)>,
    seed: u64,
    stop: &AtomicBool,
    tell: &dyn Fn(News),
) -> Result<News, BackendError> {
    let start = Instant::now();
    // Only this one can write.
    let backend = BackendDevice::open(BackendKind::Cuda)?;
    let device = backend.as_cuda()?;
    log(&format!("\nenhancing a prompt with {}{}", text_encoder.display(), backend.memory_note()));
    let picture = picture.map(|(file, first)| reference(&file, first)).transpose().map_err(BackendError::msg)?;
    if let Some(r) = &picture {
        log(&format!("with a reference picture, seen at {} x {}, {:?} first", r.width, r.height, r.first));
    }
    let (mut words, mut first) = (0, 0.0);
    let made = krea2::write::enhance(&[text_encoder.to_path_buf()], task, length, idea, avoid, more, picture.as_ref(), seed, device, |text| {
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

/// One of the two networks that make pictures larger. There is only ever one of these.
#[allow(clippy::large_enum_variant)]
enum Network {
    SeedVr2(Upscaler),
    Kandinsky(kandinsky::upscale::Upscaler),
}

impl Network {
    fn load(files: upscale::Files, kandinsky: bool, device: &Device, tell: impl FnMut(f32)) -> candle_core::Result<Self> {
        Ok(if kandinsky {
            let files = kandinsky::upscale::Files { model: files.model, vae: files.vae };
            Self::Kandinsky(kandinsky::upscale::Upscaler::load(files, device, tell)?)
        } else {
            Self::SeedVr2(Upscaler::load(files, device, tell)?)
        })
    }

    fn is_of(&self, files: &upscale::Files) -> bool {
        match self {
            Self::SeedVr2(u) => u.files() == files,
            Self::Kandinsky(u) => u.files().model == files.model && u.files().vae == files.vae,
        }
    }

    fn picture(&self, rgb: &[u8], size: Size, how: &Upscale, seed: u64, tell: impl FnMut(f32) -> bool) -> candle_core::Result<Option<upscale::Picture>> {
        let (w, h, times) = (size.w as usize, size.h as usize, how.times as usize);
        match self {
            Self::SeedVr2(u) => u.picture(rgb, w, h, times, seed, tell),
            Self::Kandinsky(u) => {
                let made = u.picture(rgb, w, h, times, how.creativity.unwrap_or(kandinsky::upscale::USUAL), tell)?;
                Ok(made.map(|p| upscale::Picture { width: p.width, height: p.height, rgb: p.rgb }))
            }
        }
    }
}

/// The upscaler, which may still be on its way to main memory.
#[derive(Default)]
struct Upscaling {
    ready: Option<Network>,
    coming: Option<Coming>,
    #[cfg(feature = "vulkan")]
    vulkan: Option<crate::sd_ffi::SdVulkanUpscaler>,
}

struct Coming {
    files: upscale::Files,
    /// How much is read, in thousandths.
    part: Arc<AtomicUsize>,
    /// With what there is to say about it.
    thread: std::thread::JoinHandle<candle_core::Result<(Network, Vec<String>)>>,
}

impl Upscaling {
    fn unload_vulkan(&mut self) {
        #[cfg(feature = "vulkan")]
        if let Some(ref mut v) = self.vulkan {
            let _ = v.unload();
        }
        #[cfg(feature = "vulkan")]
        {
            self.vulkan = None;
        }
    }
    /// Starts to read the files, unless they are there or on their way.
    fn prepare(&mut self, how: &Upscale, device: &Device) {
        let (files, kandinsky) = (&how.files, how.creativity.is_some());
        if self.ready.as_ref().is_some_and(|r| r.is_of(files)) || self.coming.as_ref().is_some_and(|c| c.files == *files) {
            return;
        }
        self.ready = None; // give its memory back first
        let part = Arc::new(AtomicUsize::new(0));
        let (theirs, files_, device) = (part.clone(), files.clone(), device.clone());
        let thread = std::thread::spawn(move || {
            let read = Network::load(files_, kandinsky, &device, |p| theirs.store((p * 1000.0) as usize, Ordering::Relaxed));
            Ok((read?, krea2::laps::take_notes()))
        });
        self.coming = Some(Coming { files: files.clone(), part, thread });
    }

    /// Waits for it. `None` when the user stopped the wait, but it still comes.
    fn get(&mut self, stop: &AtomicBool, tell: &dyn Fn(News)) -> candle_core::Result<Option<&Network>> {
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
#[allow(clippy::too_many_arguments)]
fn upscaled(
    upscaler: &mut Upscaling,
    backend: &BackendDevice,
    rgb: &[u8],
    size: Size,
    how: &Upscale,
    seed: u64,
    attention_mode: AttentionMode,
    stop: &AtomicBool,
    tell: &dyn Fn(News),
) -> Result<Option<upscale::Picture>, BackendError> {
    let made = upscaled_fully(upscaler, backend, rgb, size, how, seed, attention_mode, stop, tell)?;
    Ok(made.map(|mut p| {
        soften(&mut p.rgb, (p.width as u32, p.height as u32), rgb, size, how.strength);
        p
    }))
}

/// Mixes the picture as it was, only larger, into the upscaled one.
fn soften(sharp: &mut [u8], (w, h): (u32, u32), rgb: &[u8], size: Size, strength: f32) {
    if strength >= 1.0 {
        return;
    }
    let small = image::RgbImage::from_raw(size.w, size.h, rgb.to_vec()).expect("the size is right");
    let plain = image::imageops::resize(&small, w, h, image::imageops::FilterType::CatmullRom);
    for (sharp, plain) in sharp.iter_mut().zip(plain.into_raw()) {
        let plain = plain as f32;
        *sharp = (plain + strength.max(0.0) * (*sharp as f32 - plain)).round() as u8;
    }
}

/// `None` when the user stopped it.
#[allow(clippy::too_many_arguments)]
fn upscaled_fully(
    upscaler: &mut Upscaling,
    backend: &BackendDevice,
    rgb: &[u8],
    size: Size,
    how: &Upscale,
    seed: u64,
    attention_mode: AttentionMode,
    stop: &AtomicBool,
    tell: &dyn Fn(News),
) -> Result<Option<upscale::Picture>, BackendError> {
    let start = Instant::now();
    let time = |what: &str| log(&format!("{:7.1}s {what}", start.elapsed().as_secs_f32()));
    let notes = || krea2::laps::take_notes().iter().for_each(|n| log(&format!("         {n}")));
    #[cfg(feature = "vulkan")]
    if let BackendDevice::Vulkan { device_name } = backend {
        let out_w = size.w.saturating_mul(how.times);
        let out_h = size.h.saturating_mul(how.times);
        if let Some(stats) = query_host_memory_stats() {
            let model_bytes = std::fs::metadata(&how.files.model).map(|m| m.len()).unwrap_or(0)
                + std::fs::metadata(&how.files.vae).map(|m| m.len()).unwrap_or(0);
            match assess_seedvr2_memory(out_w, out_h, model_bytes, stats) {
                SeedVr2MemoryAssessment::Ok => {}
                SeedVr2MemoryAssessment::Warn(msg) => log(&msg),
                SeedVr2MemoryAssessment::Reject(msg) => return Err(BackendError::Backend(msg)),
            }
        }
        log(&format!(
            "upscaling {} x {} by {} with {} ({}){}",
            size.w,
            size.h,
            how.times,
            how.files.model.display(),
            attention_mode.label(),
            backend.memory_note()
        ));
        let needs_new = upscaler
            .vulkan
            .as_ref()
            .is_none_or(|v| *v.files() != how.files || v.mode() != attention_mode);
        if needs_new {
            upscaler.unload_vulkan();
            tell(News::Loading("the upscaler", 0.0));
            let created = crate::sd_ffi::SdVulkanUpscaler::new(how.files.clone(), device_name, attention_mode)
                .map_err(BackendError::Backend)?;
            upscaler.vulkan = Some(created);
        }
        let vu = upscaler.vulkan.as_mut().expect("just created");
        let mut last = -1;
        let made = vu.upscale(rgb, size.w as usize, size.h as usize, how.times as usize, seed, |done| {
            let tenth = (done * 10.0) as i32;
            if tenth != last {
                time(&format!("{} %{}", tenth * 10, backend.memory_note()));
                last = tenth;
            }
            tell(News::Upscaling(done));
            !stop.load(Ordering::Relaxed)
        });
        time(&format!(
            "{}{}",
            if matches!(made, Ok(Some(_))) { "upscaled" } else { "not upscaled" },
            backend.memory_note()
        ));
        return made.map_err(BackendError::Backend);
    }
    let _ = attention_mode;
    let device = backend.as_cuda()?;
    log(&format!("upscaling {} x {} by {} with {}{}", size.w, size.h, how.times, how.files.model.display(), backend.memory_note()));
    upscaler.prepare(how, device);
    let Some(ready) = upscaler.get(stop, tell)? else { return Ok(None) };
    time("upscaler loaded");
    let mut last = -1;
    let made = ready.picture(rgb, size, how, seed, |done| {
        let tenth = (done * 10.0) as i32;
        if tenth != last {
            time(&format!("{} %{}", tenth * 10, backend.memory_note()));
            last = tenth;
        }
        tell(News::Upscaling(done));
        !stop.load(Ordering::Relaxed)
    });
    notes();
    device.synchronize()?; // what it used is free only after this
    time(&format!("{}{}", if matches!(made, Ok(Some(_))) { "upscaled" } else { "not upscaled" }, backend.memory_note()));
    Ok(made?)
}

fn enlarge(upscaler: &mut Upscaling, picture: PathBuf, how: &Upscale, backend: BackendChoice, attention_mode: AttentionMode, stop: &AtomicBool, tell: &dyn Fn(News)) -> Result<News, BackendError> {
    let backend = BackendDevice::open(resolve_backend(backend)?)?;
    let img = image::open(&picture).map_err(candle_core::Error::wrap)?.into_rgb8();
    let size = Size { w: img.width(), h: img.height() };
    log("");
    let Some(p) = upscaled(upscaler, &backend, img.as_raw(), size, how, 0, attention_mode, stop, tell)? else { return Ok(News::Stopped) };
    let prompt = gallery::prompt_in(&picture).unwrap_or_default();
    let mut settings = gallery::text_in(&picture, "settings").unwrap_or_default();
    settings += &upscale_note(how);
    Ok(done_from(img.into_raw(), size, done(p.rgb, Size { w: p.width as u32, h: p.height as u32 }, prompt, (&settings, &gallery::text_in(&picture, "recipe").unwrap_or_default()), None)))
}

/// `gallery::took_in` reads it.
fn took(start: Instant) -> String {
    format!(", took {:.0} s", start.elapsed().as_secs_f32())
}

fn upscale_note(how: &Upscale) -> String {
    let creativity = how.creativity.map_or(String::new(), |c| format!(", creativity {c}"));
    let strength = if how.strength < 1.0 { format!(" at {:.2}", how.strength) } else { String::new() };
    format!(", upscaled {} times with {}{strength}{creativity}", how.times, models::name(&how.files.model))
}

/// Saves the picture, and gets it ready for the screen.
fn done(rgb: Vec<u8>, size: Size, prompt: String, (settings, recipe): (&str, &str), remark: Option<String>) -> News {
    let file = store::save_picture(&rgb, size.w, size.h, &prompt, settings, recipe);
    let image = gallery::for_screen(image::RgbImage::from_raw(size.w, size.h, rgb).expect("the size is right"));
    News::Done { image, before: None, size, prompt, remark, file }
}

fn done_from(before: Vec<u8>, size: Size, mut news: News) -> News {
    if let News::Done { before: b, .. } = &mut news {
        *b = image::RgbImage::from_raw(size.w, size.h, before).map(|i| Arc::new(gallery::for_screen(i)));
    }
    news
}

/// Krea 2 feels VSF much more than the others. With this, a place on the slider means
/// about the same for all: 3 is 0.5, where an apple was gone and the rest stayed.
const KREA_VSF: f64 = 1.0 / 6.0;

struct PictureRequest<'a> {
    #[cfg_attr(not(feature = "vulkan"), allow(dead_code))]
    family: Family,
    files: &'a Files,
    loras: &'a [(PathBuf, f64)],
    prompt: &'a str,
    /// Empty without guidance.
    negative: &'a str,
    vsf: f64,
    edited: &'a [ToEdit],
    besides: &'a [Beside],
    redo: Redo<'a>,
    /// How to go without the pictures of a RefMod, for a part of the way.
    without: Option<Without>,
    width: usize,
    height: usize,
    steps: usize,
    guidance: f64,
    seed: u64,
    boost: f64,
    variety: f64,
    look: Vec<(String, f64)>,
    read: Option<ReadPrompt>,
}

/// MiniMax H3 with its DiT kept in main memory between clips.
struct H3Video {
    engine: minimax_h3::pipeline::Engine,
    files: Files,
    audio_vae: Option<PathBuf>,
}

/// The image model in main memory, one at a time.
enum Model {
    Krea2(Box<Krea2>),
    Moss(Box<MossImage>),
    Qwen21(Box<QwenImage21>),
    ZImage(Box<ZImagePipeline>),
    Klein(Box<KleinPipeline>),
    H3(Box<H3Video>),
    #[cfg(feature = "vulkan")]
    SdVulkan(Box<crate::sd_ffi::SdVulkanModel>),
}

impl Model {
    fn load(
        family: Family,
        files: &Files,
        backend: &BackendDevice,
        attention_mode: AttentionMode,
        tell: impl FnMut(f32),
    ) -> Result<Self, BackendError> {
        #[cfg(feature = "vulkan")]
        if let BackendDevice::Vulkan { device_name } = backend {
            if !backend_capabilities(BackendKind::Vulkan).families.contains(&family) {
                return Err(BackendError::Unsupported("this model family is not supported on Vulkan backend"));
            }
            attention_mode_supported(BackendKind::Vulkan, family, attention_mode, Some(device_name))
                .map_err(BackendError::Backend)?;
            let tokenizer = if family == Family::Moss {
                Some(resolve_qwen35_tokenizer().map_err(BackendError::Backend)?)
            } else {
                None
            };
            let model = crate::sd_ffi::SdVulkanModel::load(
                files.clone(),
                device_name,
                attention_mode,
                tokenizer.as_deref(),
            )
            .map_err(BackendError::Backend)?;
            return Ok(Model::SdVulkan(Box::new(model)));
        }
        let _ = attention_mode;
        let device = backend.as_cuda()?;
        Ok(match family {
            Family::Krea2 => Model::Krea2(Box::new(Krea2::load(files.clone(), Memory { squeeze: Some(GgmlDType::Q8_0), resident: None }, device, tell)?)),
            Family::Moss => Model::Moss(Box::new(MossImage::load(files.clone(), device, tell)?)),
            Family::Qwen21 => Model::Qwen21(Box::new(QwenImage21::load(files.clone(), device, tell)?)),
            Family::ZImage => Model::ZImage(Box::new(ZImagePipeline::load(files.clone(), device, tell)?)),
            Family::Klein4 | Family::Klein9 => Model::Klein(Box::new(KleinPipeline::load(files.clone(), device, tell)?)),
            Family::QwenEdit2511 => return Err(BackendError::Unsupported("Qwen Image Edit 2511 is only supported on Vulkan backend")),
            Family::MiniMaxH3 => unreachable!("video jobs do not load through the image model"),
        })
    }

    fn files(&self) -> &Files {
        match self {
            Model::Krea2(k) => k.files(),
            Model::Moss(m) => m.files(),
            Model::Qwen21(q) => q.files(),
            Model::ZImage(z) => z.files(),
            Model::Klein(k) => k.files(),
            Model::H3(h) => &h.files,
            #[cfg(feature = "vulkan")]
            Model::SdVulkan(s) => s.files(),
        }
    }

    fn resident(&mut self) -> usize {
        match self {
            Model::Krea2(k) => k.resident(),
            Model::Moss(m) => m.resident(),
            Model::Qwen21(q) => q.resident(),
            Model::ZImage(z) => z.resident(),
            Model::Klein(k) => k.resident(),
            Model::H3(_) => 0,
            #[cfg(feature = "vulkan")]
            Model::SdVulkan(_) => 0,
        }
    }

    fn attention_mode(&self) -> Option<AttentionMode> {
        match self {
            #[cfg(feature = "vulkan")]
            Model::SdVulkan(s) => Some(s.mode()),
            _ => None,
        }
    }

    fn generate(
        &mut self,
        req: PictureRequest<'_>,
        report: impl FnMut(Progress) -> bool,
        show: impl FnMut(Preview),
    ) -> Result<Option<Picture>, BackendError> {
        let PictureRequest { prompt, redo, width: w, height: h, steps, guidance, seed, without, .. } = req;
        // The same words either way, never both.
        let negative = if req.vsf > 0.0 { String::new() } else { req.negative.to_string() };
        let against = |scale| if req.vsf > 0.0 { words::against(req.negative, req.vsf * scale) } else { Vec::new() };
        if matches!(self, Model::H3(_)) {
            return Err(BackendError::Unsupported("MiniMax H3 makes videos, not pictures"));
        }
        Ok(match self {
            Model::Krea2(k) => {
                k.set_loras(req.loras)?;
                k.set_boost(req.boost);
                k.set_against(against(KREA_VSF));
                k.set_stress(req.look.into_iter().next());
                k.set_variety(req.variety);
                if let Some(r) = req.read {
                    k.remember(r);
                }
                // It knows no signs for them, only words.
                let prompt = if req.besides.is_empty() { prompt.to_string() } else { rename(prompt, |n| format!("image {n}")) };
                k.picture(&prompt, req.besides, redo, w, h, steps, seed, report, show)?
            }
            Model::Moss(m) => {
                m.set_loras(req.loras)?;
                m.set_unwanted(negative);
                m.set_against(against(1.0));
                m.set_stress(req.look.into_iter().next());
                m.picture(prompt, redo, w, h, steps, guidance, seed, report, show)?
            }
            Model::ZImage(z) => {
                z.set_loras(req.loras)?;
                z.set_unwanted(negative);
                z.set_against(against(1.0));
                z.set_stress(req.look.into_iter().next());
                z.set_variety(req.variety);
                z.picture(prompt, redo, w, h, steps, guidance, seed, report, show)?
            }
            Model::H3(_) => unreachable!("returned above"),
            Model::Klein(k) => {
                k.set_loras(req.loras)?;
                k.set_unwanted(negative);
                k.set_stress(req.look);
                // It knows no signs for them, only words.
                let named = |prompt: &str| if req.edited.is_empty() { prompt.to_string() } else { rename(prompt, |n| format!("image {n}")) };
                k.set_without(without.map(|w| Without { prompt: named(&w.prompt), ..w }));
                k.picture(&named(prompt), req.edited, redo, w, h, steps, guidance, seed, report, show)?
            }
            Model::Qwen21(q) => {
                q.set_loras(req.loras)?;
                q.set_unwanted(negative);
                q.set_against(against(1.0));
                q.set_stress(req.look);
                let pace = models::pace([req.files.image_model.as_path()].into_iter().chain(req.loras.iter().map(|l| l.0.as_path())));
                let named = |prompt: &str| if req.edited.is_empty() { prompt.to_string() } else { rename(prompt, |n| format!("<image{n}>")) };
                q.set_without(without.map(|w| Without { prompt: named(&w.prompt), ..w }));
                q.picture(&named(prompt), req.edited, redo, w, h, steps, pace, guidance, seed, report, show)?
            }
            #[cfg(feature = "vulkan")]
            Model::SdVulkan(s) => {
                if !req.loras.is_empty() && !family_supports_lora(BackendKind::Vulkan, req.family) {
                    return Err(BackendError::Unsupported("LoRAs are not supported for this model on Vulkan backend"));
                }
                if (!req.edited.is_empty() || !req.besides.is_empty()) && !family_supports_edit(BackendKind::Vulkan, req.family) {
                    return Err(BackendError::Unsupported("image editing is not supported for this model on Vulkan backend"));
                }
                if redo.renew.is_some() || redo.over.is_some() || without.is_some() {
                    return Err(BackendError::Unsupported("Remix, RefMods and painting over a part are not supported on Vulkan backend"));
                }
                let _ = show;
                let rgba_to_rgb = |e: &ToEdit| -> (usize, usize, Vec<u8>) {
                    let mut rgb = Vec::with_capacity(e.width * e.height * 3);
                    for px in e.rgba.chunks_exact(4) {
                        rgb.extend_from_slice(&px[..3]);
                    }
                    (e.width, e.height, rgb)
                };
                let owned_refs: Vec<(usize, usize, Vec<u8>)> = if !req.edited.is_empty() {
                    req.edited.iter().map(rgba_to_rgb).collect()
                } else {
                    req.besides.iter().map(|b| rgba_to_rgb(&b.pixels)).collect()
                };
                let ref_images: Vec<(usize, usize, &[u8])> = owned_refs
                    .iter()
                    .map(|(w, h, rgb)| (*w, *h, rgb.as_slice()))
                    .collect();
                s.generate(
                    prompt,
                    req.negative,
                    req.loras,
                    &ref_images,
                    w,
                    h,
                    steps,
                    guidance,
                    seed,
                    report,
                )
                .map_err(BackendError::Backend)?
            }
        })
    }
}

/// The first time, what the model made of the pictures goes into the file as well, for
/// ComfyUI. Returns whether it was changed.
fn keep_reading(q: &QwenImage21, mut album: Album, pictures: &[ToEdit], file: &Path) -> Result<bool, String> {
    // Of a masked picture the model saw only a part, which doesn't belong into the file.
    if pictures.len() < album.pages.len() || album.pages.iter().all(|p| p.latent.is_some()) || album.pages.iter().any(|p| p.mask.is_some()) {
        return Ok(false);
    }
    // The user may have changed it since.
    let now = Album::open(file)?;
    if now.pages.len() != album.pages.len() || now.pages.iter().zip(&album.pages).any(|(a, b)| a.picture != b.picture) {
        return Ok(false);
    }
    (album.name, album.kind, album.whom) = (now.name, now.kind, now.whom);
    for (page, picture) in album.pages.iter_mut().zip(pictures) {
        let Some((shape, numbers)) = q.reading(picture).map_err(|e| e.to_string())? else { return Ok(false) };
        page.latent = Some(Latent { shape, bytes: numbers.iter().flat_map(|n| n.to_le_bytes()).collect() });
    }
    album.save(file)?;
    Ok(true)
}

/// A picture for a video to start or end on, cropped to the clip's shape and resized to its size.
fn video_keyframe(path: &Path, width: usize, height: usize) -> Result<Vec<u8>, BackendError> {
    let rgb = crate::gallery::open(path).map_err(BackendError::msg)?.to_rgb8();
    let (w, h) = rgb.dimensions();
    let target = width as f32 / height as f32;
    let (cw, ch) = if w as f32 / h as f32 > target {
        (((h as f32) * target) as u32, h)
    } else {
        (w, ((w as f32) / target) as u32)
    };
    let (cw, ch) = (cw.clamp(1, w), ch.clamp(1, h));
    let cropped = image::imageops::crop_imm(&rgb, (w - cw) / 2, (h - ch) / 2, cw, ch).to_image();
    let fitted = image::imageops::resize(&cropped, width as u32, height as u32, image::imageops::FilterType::CatmullRom);
    Ok(fitted.into_raw())
}

/// Upscales every frame of a clip with NVIDIA RTX Video Super Resolution. `Ok(None)` when
/// the user stopped it; the frames are then as they were.
fn upscale_frames(
    frames: &mut Vec<Vec<u8>>,
    width: usize,
    height: usize,
    up: &VideoUpscale,
    stop: &AtomicBool,
    tell: &dyn Fn(News),
) -> Result<Option<(usize, usize)>, String> {
    let (out_width, out_height) = (width * up.times as usize, height * up.times as usize);
    if stop.load(Ordering::Relaxed) {
        return Ok(None);
    }
    tell(News::Upscaling(0.0));
    let mut vsr = nvvfx::Vsr::new(&up.dir, width, height, out_width, out_height, nvvfx::Quality::Ultra)?;
    let mut larger = Vec::with_capacity(frames.len());
    for (i, frame) in frames.iter().enumerate() {
        if stop.load(Ordering::Relaxed) {
            return Ok(None);
        }
        larger.push(vsr.frame(frame)?.to_vec());
        tell(News::Upscaling((i + 1) as f32 / frames.len() as f32));
    }
    *frames = larger;
    Ok(Some((out_width, out_height)))
}

fn make_video(model: &mut Option<Model>, order: VideoOrder, stop: &AtomicBool, tell: &dyn Fn(News)) -> Result<News, BackendError> {
    let VideoOrder { backend: backend_choice, attention_mode, files, prompt, width, height, frames, steps, seed, audio_vae, loras, first, last, upscale } = order;
    let start = Instant::now();
    let time = |what: &str| log(&format!("{:7.1}s {what}", start.elapsed().as_secs_f32()));
    log(&format!(
        "\nvideo {width} x {height}, {frames} frames asked, {steps} steps, seed {seed}{}{}{}{}",
        if first.is_some() { ", from a first frame" } else { "" },
        if last.is_some() { ", to a last frame" } else { "" },
        if audio_vae.is_some() { ", with sound" } else { ", silent" },
        match &upscale {
            Some(up) => format!(", upscaled {} times afterwards with RTX Video Super Resolution", up.times),
            None => String::new(),
        },
    ));
    for (path, strength) in &loras {
        log(&format!("LoRA {} at {strength}", path.display()));
    }
    let backend = BackendDevice::open(resolve_backend(backend_choice)?)?;
    let device = match backend.kind() {
        BackendKind::Cuda => backend.as_cuda()?,
        _ => return Err(BackendError::Unsupported("MiniMax H3 needs an NVIDIA graphics card (CUDA)")),
    };
    let _ = attention_mode;
    let first_rgb = first.as_deref().map(|p| video_keyframe(p, width, height)).transpose()?;
    let last_rgb = last.as_deref().map(|p| video_keyframe(p, width, height)).transpose()?;
    let needs_reload = !matches!(model, Some(Model::H3(h)) if h.files == files && h.audio_vae == audio_vae);
    if needs_reload {
        *model = None; // give its memory back before the next one comes in
        tell(News::Loading("the model", 0.0));
        for f in [&files.image_model, &files.text_encoder[0], &files.decoder] {
            log(&format!("{} ({:.1} GB)", f.display(), f.metadata().map_or(0.0, |m| m.len() as f64 / 1e9)));
        }
        let engine = minimax_h3::pipeline::Engine::new(&files.text_encoder[0], &files.image_model, &files.decoder, audio_vae.as_deref(), device, 8);
        *model = Some(Model::H3(Box::new(H3Video { engine, files: files.clone(), audio_vae: audio_vae.clone() })));
        tell(News::ModelLoaded(Some(models::name(&files.image_model))));
        time("video model ready");
    }
    let Some(Model::H3(h3)) = model.as_mut() else { unreachable!("loaded above") };
    h3.engine.set_loras(&loras).map_err(BackendError::Candle)?;
    let request = minimax_h3::pipeline::Request {
        prompt: &prompt,
        width,
        height,
        frames,
        steps,
        seed,
        first: first_rgb.as_deref(),
        last: last_rgb.as_deref(),
    };
    let clip = h3
        .engine
        .generate(
            &request,
            |phase| match phase {
                minimax_h3::pipeline::Phase::Loading(what, part) => tell(News::Loading(what, part)),
                minimax_h3::pipeline::Phase::Step { done, .. } => tell(News::Progress(Progress::Step(done))),
            },
            || stop.load(Ordering::Relaxed),
        )
        .map_err(|e| {
            krea2::laps::take_notes().iter().for_each(|n| log(&format!("         {n}")));
            BackendError::Candle(e)
        })?;
    let Some(clip) = clip else {
        time("stopped");
        return Ok(News::Stopped);
    };
    time(&format!("video done, {} frames{}", clip.frames.len(), if clip.audio.is_some() { ", with sound" } else { "" }));
    let count = clip.frames.len();
    if count == 0 {
        return Err(BackendError::msg("The video came out with no pictures. Please try again"));
    }
    let (mut frames, mut out_width, mut out_height) = (clip.frames, clip.width, clip.height);
    let mut upscale_note = String::new();
    let mut remark = None;
    if let Some(up) = upscale {
        // The RTX upscaler needs the card, so H3 lets go of it first.
        *model = None;
        tell(News::ModelLoaded(None));
        time("video model unloaded, the RTX upscaler goes in");
        log(&format!("upscaling {width} x {height} by {} with RTX Video Super Resolution", up.times));
        match upscale_frames(&mut frames, width, height, &up, stop, tell) {
            Ok(Some((w, h))) => {
                out_width = w;
                out_height = h;
                upscale_note = format!(", upscaled {} times with RTX Video Super Resolution", up.times);
                time(&format!("upscaled to {w} x {h}"));
            }
            Ok(None) => {
                time("upscaling stopped");
                remark = Some("Not upscaled, this is the clip in its normal size. You stopped it.".into());
            }
            Err(e) => {
                time("upscaling failed");
                log(&format!("upscaling failed: {e}"));
                remark = Some(format!("Not upscaled, this is the clip in its normal size. {e}"));
            }
        }
    }
    let took = start.elapsed().as_secs_f32().round() as u32;
    let size = Size { w: out_width as u32, h: out_height as u32 };
    let lora_settings: String = loras.iter().map(|(path, strength)| format!(", LoRA {} at {strength}", models::name(path))).collect();
    let settings = format!(
        "seed {seed}, {out_width} x {out_height}, {count} frames, {steps} steps, model {}, took {took} s{upscale_note}{lora_settings}",
        models::name(&files.image_model)
    );
    // The sound is kept as H3 made it, with no loudness change.
    let audio = clip.audio.map(Arc::new);
    let sound = audio.as_deref().map(|samples| minimax_h3::mp4::Sound { samples: samples.as_slice(), sample_rate: 32_000, channels: 2 });
    let has_sound = sound.is_some();
    let (png, mp4, error) = match store::save_picture(&frames[0], size.w, size.h, &prompt, &settings, "") {
        Ok(png) => {
            let mp4 = png.with_extension("mp4");
            match minimax_h3::mp4::write_clip(&mp4, out_width, out_height, &frames, sound) {
                Ok(()) => (Some(png), Some(mp4), None),
                Err(e) => (Some(png), None, Some(format!("The video could not be saved: {e}"))),
            }
        }
        Err(e) => (None, None, Some(format!("The video could not be saved: {e}"))),
    };
    Ok(News::Video(Box::new(VideoMade {
        frames: Arc::new(frames),
        width: out_width,
        height: out_height,
        count,
        png,
        mp4,
        prompt,
        size,
        seed,
        took,
        sound: has_sound,
        audio,
        error,
        remark,
    })))
}

fn make(model: &mut Option<Model>, upscaler: &mut Upscaling, read: Option<ReadPrompt>, order: Order, stop: &AtomicBool, tell: &dyn Fn(News)) -> Result<News, BackendError> {
    let Order { backend: backend_choice, attention_mode, family, files, loras, prompt, recipe, style, look, character, size, steps, guidance, negative, vsf, seed, boost, variety, edit, over, painted, refmod, upscale } = order;
    let start = Instant::now();
    let time = |what: &str| log(&format!("{:7.1}s {what}", start.elapsed().as_secs_f32()));
    log(&format!("\n{} x {}, {steps} steps, seed {seed}", size.w, size.h));
    let backend = BackendDevice::open(resolve_backend(backend_choice)?)?;
    if backend.kind() == BackendKind::Vulkan {
        log(&format!("attention mode: {} ({})", attention_mode.label(), attention_mode.native_attn_type()));
        if attention_mode != AttentionMode::Precise {
            let is_zimage_bf16 = family == Family::ZImage
                && (models::name(&files.image_model).to_lowercase().contains("bf16")
                    || files.text_encoder.first().is_some_and(|p| p.extension().is_some_and(|e| e.eq_ignore_ascii_case("safetensors"))));
            if is_zimage_bf16 {
                return Err(BackendError::Unsupported("Z-Image Turbo BF16 requires Precise attention mode on Vulkan"));
            }
            if !loras.is_empty() || !edit.is_empty() {
                return Err(BackendError::Unsupported("Editing and LoRAs on Vulkan require Precise attention mode"));
            }
        }
    }
    let needs_reload = model.as_ref().is_none_or(|m| {
        *m.files() != files || (backend.kind() == BackendKind::Vulkan && m.attention_mode() != Some(attention_mode))
    });
    if needs_reload {
        *model = None; // give its memory back (and free sd_ctx) before reloading
        // It has no room beside another model on Vulkan. With CUDA it waits in main memory.
        upscaler.unload_vulkan();
        tell(News::Loading("the model", 0.0));
        for f in [&files.image_model, &files.text_encoder[0], &files.decoder] {
            log(&format!("{} ({:.1} GB)", f.display(), f.metadata().map_or(0.0, |m| m.len() as f64 / 1e9)));
        }
        *model = Some(Model::load(family, &files, &backend, attention_mode, |part| tell(News::Loading("the model", part)))?);
        tell(News::ModelLoaded(Some(models::name(&files.image_model))));
        time(&format!("model loaded{}", backend.memory_note()));
    }
    let active_model = model.as_mut().expect("just loaded");
    for (path, strength) in &loras {
        log(&format!("LoRA {} at {strength}", path.display()));
    }
    if boost > 0.0 {
        log(&format!("prompt boost {boost:.2}"));
    }
    let strong: String = look.iter().map(|(_, times)| format!(" at {times:.1}")).collect();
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
        log(&format!("guidance {guidance:.1}{}", if negative.is_empty() || vsf > 0.0 { "" } else { ", with a negative prompt" }));
        if vsf > 0.0 {
            log(&format!("VSF {vsf:.1}"));
        }
    }
    let partly = match (&painted, over.as_ref().map(|o| &o.0).or(edit.first())) {
        (Some(painted), Some(file)) => Partly::new(file, painted, size).map_err(BackendError::msg)?,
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
        let pictures: Vec<RgbaImage> = first.into_iter().chain(others.map(|f| to_open(f))).collect::<Result<_, _>>().map_err(BackendError::msg)?;
        // The last one has the things to take over.
        let pull = loras.iter().filter_map(|l| models::edits_with(&l.0)).max().unwrap_or(1);
        besides = pictures.iter().enumerate().map(|(i, p)| beside(p, None, made, if i + 1 == pictures.len() { pull } else { 1 })).collect();
    } else {
        let count = edit.len() - others.len();
        let others = others.enumerate().map(|(i, f)| to_edit(f, size, count + i));
        edited = first.map(|f| f.map(as_it_is)).into_iter().chain(others).collect::<Result<_, _>>().map_err(BackendError::msg)?;
    }
    let mut album = None;
    let loaded = edited.len() + besides.len();
    if let Some(r) = refmod.as_ref().filter(|_| !family.takes_refmods()) {
        log(&format!("without the RefMod {}, which this model can't use", r.name));
    }
    if let Some(r) = refmod.as_ref().filter(|_| family.takes_refmods()) {
        let all = Album::open(&r.file).map_err(candle_core::Error::msg)?;
        let room = family.most_pictures().saturating_sub(loaded).min(family.most_of_refmod());
        let pages = all.pages.iter().take(room).map(|p| (image::DynamicImage::ImageRgb8(p.picture.clone()).into_rgba8(), p.mask.as_ref()));
        if family == Family::Krea2 {
            // Without a LoRA for it, only the text encoder looks at them.
            let pull = loras.iter().filter(|l| l.1 > 0.0).filter_map(|l| models::edits_with(&l.0)).max();
            for (page, mask) in pages {
                let pull = pull.map_or(0, |p| r.likeness.unwrap_or(refmods::usual_likeness(p, mask.is_some())));
                besides.iter_mut().for_each(|b| b.pull = b.pull.min(1));
                besides.push(beside_small(&page, mask, made, pull));
            }
        } else {
            edited.extend(pages.map(|(page, mask)| as_it_is(mask.and_then(|m| only(&page, m)).unwrap_or(page))));
        }
        let strength = if family == Family::Krea2 { String::new() } else { format!(", strength {:.2}", r.strength) };
        log(&format!("RefMod {}, {} of {} pictures{strength}", r.name, edited.len() + besides.len() - loaded, all.pages.len()));
        album = Some(all);
    }
    for (i, b) in besides.iter().enumerate() {
        let (p, v) = (&b.pixels, &b.view);
        let part = b.mask.as_ref().map_or(String::new(), |m| format!(", only {} of its {} squares", m.iter().filter(|m| **m).count(), m.len()));
        log(&format!("editing, image {} at {} x {}, seen at {} x {}, looked at {} times{part}", i + 1, p.width, p.height, v.width, v.height, b.pull));
    }
    for (i, e) in edited.iter().enumerate() {
        log(&format!("editing, image {} seen at {} x {}", i + 1, e.width, e.height));
    }
    let next = std::cell::RefCell::new(&mut *upscaler);
    let report = |p| {
        if let (Progress::Step(_), Some(how), Some(device)) = (&p, &upscale, backend.try_as_cuda()) {
            // Meanwhile, so that nobody waits for it later. Not before the first step: two large
            // files at once take a hard disk several times as long.
            next.borrow_mut().prepare(how, device);
        }
        time(&format!("{p:?}{}", backend.memory_note()));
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
    let look = look.into_iter().map(|(words, times)| (words::plain(&words), times)).collect();
    let mut without = None;
    if let Some(r) = refmod.as_ref().filter(|_| album.is_some()) {
        // The first steps decide on light, so less of it takes less of every step.
        let share = if r.kind == refmods::Kind::Light { Share::Mixed(r.strength) } else { Share::Until(r.strength) };
        without = Some(Without { prompt: prompt.clone(), pictures: loaded, share });
        prompt = refmods::told(&prompt, &r.name, r.kind, loaded + 1, edited.len() + besides.len() - loaded);
    }
    let picture = active_model.generate(
        PictureRequest {
            family,
            files: &files,
            loras: &loras,
            prompt: &prompt,
            negative: &negative,
            vsf,
            edited: &edited,
            besides: &besides,
            redo,
            without,
            width: w,
            height: h,
            steps,
            guidance,
            seed,
            boost,
            variety,
            look,
            read,
        },
        report,
        show,
    )?;
    if let (Model::Qwen21(q), Some(r), Some(album), true) = (&*active_model, &refmod, album, picture.is_some()) {
        match keep_reading(q, album, &edited[loaded..], &r.file) {
            Ok(false) => {}
            Ok(true) => tell(News::RefMod),
            // The image matters more.
            Err(e) => log(&format!("the RefMod could not be completed: {e}")),
        }
    }
    let Some(p) = picture else {
        time("stopped");
        return Ok(News::Stopped);
    };
    krea2::laps::take_notes().iter().for_each(|n| log(&format!("         {n}")));
    time(&format!("done, {} blocks stayed on the GPU", active_model.resident()));
    // What numbers that are none turn into.
    if p.rgb.iter().all(|v| *v == 0) {
        log("the image is black in every place, so something went wrong on the way");
        return Err(BackendError::msg("The image came out all black, so it wasn't kept. This is a problem of the app with this model or graphics card, not of your prompt. Please report it with user\\logs\\log.txt"));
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
    if let Some(r) = refmod.filter(|_| family.takes_refmods()) {
        settings += &format!(", RefMod {}", r.name);
        // Krea 2 has no slider for it.
        if r.strength < 1.0 && family != Family::Krea2 {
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
        if vsf > 0.0 {
            settings += &format!(", VSF {vsf:.1}");
        }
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
        if backend.kind() == BackendKind::Vulkan {
            // Release generator VRAM/RAM before SeedVR2 allocates its 7B DiT + VAE.
            #[cfg(feature = "vulkan")]
            if let Some(Model::SdVulkan(ref mut sd)) = model {
                let _ = sd.unload();
            }
            *model = None;
            tell(News::ModelLoaded(None));
        }
        match upscaled(upscaler, &backend, &p.rgb, size, &how, seed, attention_mode, stop, tell) {
            Ok(Some(large)) => {
                settings += &upscale_note(&how);
                settings += &took(start);
                let news = done(large.rgb, Size { w: large.width as u32, h: large.height as u32 }, prompt, (&settings, &recipe), remark);
                return Ok(done_from(p.rgb, size, news));
            }
            Ok(None) => remark = Some("Not upscaled, this is the image in its normal size. You stopped it.".into()),
            Err(e) => {
                krea2::laps::take_notes().iter().for_each(|n| log(&format!("         {n}")));
                log(&format!("failed: {e}"));
                upscaler.unload_vulkan();
                *upscaler = Upscaling::default();
                let why = if e.is_full() {
                    "Not enough VRAM or host RAM for upscaling. Try fewer times or a smaller image.".to_string()
                } else {
                    e.to_string()
                };
                remark = Some(format!("Not upscaled, this is the image in its normal size. {why}"));
            }
        }
    }
    settings += &took(start);
    Ok(done(p.rgb, size, prompt, (&settings, &recipe), remark))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_refmod_stays_small() {
        let img = RgbaImage::new(1000, 1500);
        let b = beside_small(&img, None, Size { w: 1664, h: 2496 }, 1);
        assert_eq!((b.pixels.width, b.pixels.height), (832, 1248));
        let b = beside_small(&img, None, Size { w: 832, h: 1216 }, 1);
        assert_eq!((b.pixels.width, b.pixels.height), (832, 1216));
    }

    #[test]
    fn a_mask_leaves_the_rest_out() {
        // A head in the upper half, and one white dot far from it.
        let head = |x: u32, y: u32| (300..700).contains(&x) && (100..600).contains(&y) || (x < 20 && y > 1480);
        let mask = GrayImage::from_fn(1000, 1500, |x, y| image::Luma([if head(x, y) { 255 } else { 0 }]));
        let img = RgbaImage::from_fn(1000, 1500, |x, y| image::Rgba(if head(x, y) { [0, 0, 255, 255] } else { [255, 0, 0, 255] }));
        let b = beside_small(&img, Some(&mask), Size { w: 1664, h: 2496 }, 4);
        let squares = b.mask.expect("a mask");
        assert_eq!(squares.len(), (832 / 16) * (1248 / 16));
        let white = squares.iter().filter(|s| **s).count() as f64 / squares.len() as f64;
        assert!((white - 0.133).abs() < 0.02, "{white}");
        assert!(squares[10 * 52 + 26] && !squares[70 * 52 + 26]);
        // The text encoder sees nothing red.
        let red = b.view.rgba.chunks(4).filter(|p| p[0] > 200).count();
        assert!(red * 20 < b.view.rgba.len() / 4, "{red} of {}", b.view.rgba.len() / 4);
        assert_eq!(b.view.height.max(b.view.width), 768);
        // Black everywhere is no mask.
        assert!(beside(&img, Some(&GrayImage::new(1000, 1500)), Size { w: 832, h: 1248 }, 1).mask.is_none());
    }

    #[test]
    fn other_models_get_grey_around_the_mask() {
        let img = RgbaImage::from_pixel(832, 1248, image::Rgba([255, 0, 0, 255]));
        // Anywhere, also at the edges, and as large as the whole picture.
        for [l, t, r, b] in [[300, 100, 555, 421], [0, 0, 40, 33], [801, 1200, 832, 1248], [0, 0, 832, 1248], [5, 7, 830, 1247], [400, 400, 401, 401]] {
            let inside = |x: u32, y: u32| (l..r).contains(&x) && (t..b).contains(&y);
            let mask = GrayImage::from_fn(832, 1248, |x, y| image::Luma([if inside(x, y) { 255 } else { 0 }]));
            let part = only(&img, &mask).expect("a part");
            let step = EDIT_STEP as u32;
            assert!(part.width().is_multiple_of(step) && part.height().is_multiple_of(step), "{:?}", part.dimensions());
            assert!(part.width() < r - l + step && part.height() < b - t + step, "{:?}", part.dimensions());
            // All of it is there, and grey is the rest.
            let red = part.pixels().filter(|p| p.0 == [255, 0, 0, 255]).count() as u32;
            let grey = part.pixels().filter(|p| p.0 == [128, 128, 128, 255]).count() as u32;
            assert_eq!((red, red + grey), ((r - l) * (b - t), part.width() * part.height()));
        }
        assert!(only(&img, &GrayImage::new(832, 1248)).is_none());
    }

    #[test]
    fn strength_mixes_the_plain_picture_in() {
        let size = Size { w: 2, h: 2 };
        let grey = [100u8; 12];
        let white = |strength| {
            let mut sharp = vec![200u8; 48];
            soften(&mut sharp, (4, 4), &grey, size, strength);
            sharp
        };
        assert_eq!(white(1.0), [200; 48]);
        assert_eq!(white(0.25), [125; 48]);
        assert_eq!(white(0.0), [100; 48]);
        // Down as well as up.
        let mut dark = vec![0u8; 48];
        soften(&mut dark, (4, 4), &grey, size, 0.5);
        assert_eq!(dark, [50; 48]);
    }

    #[test]
    fn a_picture_to_start_from_is_cut_to_the_new_shape() {
        // Red in the middle third, across.
        let img = RgbaImage::from_fn(300, 100, |x, _| image::Rgba([if (100..200).contains(&x) { 255 } else { 0 }, 0, 0, 255]));
        let new = covering(&img, Size { w: 512, h: 512 });
        assert_eq!(new.dimensions(), (512, 512));
        assert!(new.pixels().all(|p| p.0[0] > 200), "only the middle is left");
    }

    #[test]
    fn capabilities_reflect_backend_contract() {
        let cuda = backend_capabilities(BackendKind::Cuda);
        assert!(cuda.available);
        assert_eq!(cuda.name, "cuda");
        assert_eq!(
            cuda.families,
            &[Family::Krea2, Family::ZImage, Family::Qwen21, Family::Moss, Family::Klein4, Family::Klein9, Family::MiniMaxH3]
        );
        assert!(family_supports_lora(BackendKind::Cuda, Family::MiniMaxH3));
        assert!(!family_supports_edit(BackendKind::Cuda, Family::MiniMaxH3));
        assert!(cuda.loras && cuda.edit && cuda.enhance && cuda.upscale && cuda.variety && cuda.progress && cuda.cancel);

        let vulkan = backend_capabilities(BackendKind::Vulkan);
        assert!(vulkan.available);
        assert_eq!(vulkan.name, "vulkan");
        assert_eq!(
            vulkan.families,
            &[
                Family::ZImage,
                Family::Klein4,
                Family::Klein9,
                Family::Krea2,
                Family::Qwen21,
                Family::QwenEdit2511,
                Family::Moss,
            ]
        );
        assert!(vulkan.loras && vulkan.edit && !vulkan.enhance && vulkan.upscale && !vulkan.variety);
        assert!(vulkan.progress && vulkan.cancel);

        assert!(family_supports_edit(BackendKind::Vulkan, Family::Klein4));
        assert!(family_supports_edit(BackendKind::Vulkan, Family::Klein9));
        assert!(family_supports_edit(BackendKind::Vulkan, Family::Krea2));
        assert!(family_supports_edit(BackendKind::Vulkan, Family::Qwen21));
        assert!(family_supports_edit(BackendKind::Vulkan, Family::QwenEdit2511));
        assert!(!family_supports_edit(BackendKind::Vulkan, Family::ZImage));
        assert!(!family_supports_edit(BackendKind::Vulkan, Family::Moss));

        assert!(family_supports_lora(BackendKind::Vulkan, Family::Klein9));
        assert!(family_supports_lora(BackendKind::Vulkan, Family::Krea2));
        assert!(!family_supports_lora(BackendKind::Vulkan, Family::Klein4));
        assert!(!family_supports_lora(BackendKind::Vulkan, Family::Qwen21));
        assert!(!family_supports_lora(BackendKind::Vulkan, Family::Moss));
        assert!(!family_supports_lora(BackendKind::Vulkan, Family::ZImage));
        assert!(!family_supports_lora(BackendKind::Vulkan, Family::QwenEdit2511));


        let none = backend_capabilities(BackendKind::None);
        assert!(!none.available);
        assert!(none.families.is_empty());
        assert!(!none.progress && !none.cancel);
    }

    #[test]
    fn auto_selection_is_deterministic_and_never_falls_back_to_cpu() {
        let both = resolve_backend_with(BackendChoice::Auto, Ok("RTX".into()), Ok("RX 6800".into()));
        assert_eq!(both.active, Some(BackendKind::Cuda));
        assert_eq!(both.device_label.as_deref(), Some("RTX"));

        let vulkan_only = resolve_backend_with(BackendChoice::Auto, Err("no cuda".into()), Ok("RX 6800".into()));
        assert_eq!(vulkan_only.active, Some(BackendKind::Vulkan));
        assert_eq!(vulkan_only.device_label.as_deref(), Some("RX 6800"));

        let none = resolve_backend_with(BackendChoice::Auto, Err("no cuda".into()), Err("no vulkan".into()));
        assert_eq!(none.active, None);
        assert!(none.error.as_deref().is_some_and(|e| e.contains("No supported GPU backend")));

        let forced_cuda = resolve_backend_with(BackendChoice::Cuda, Err("no cuda".into()), Ok("RX 6800".into()));
        assert_eq!(forced_cuda.active, None);
        assert!(forced_cuda.error.as_deref().is_some_and(|e| e.contains("CUDA backend unavailable")));
    }

    #[test]
    fn none_reports_unsupported_instead_of_faking_inference() {
        let none_err = match BackendDevice::open(BackendKind::None) {
            Ok(_) => panic!("none backend must not succeed"),
            Err(err) => err,
        };
        assert!(matches!(none_err, BackendError::Unsupported(_)));
    }

    #[cfg(not(feature = "vulkan"))]
    #[test]
    fn vulkan_without_feature_reports_unsupported() {
        let vulkan_err = match BackendDevice::open(BackendKind::Vulkan) {
            Ok(_) => panic!("vulkan without feature must not succeed"),
            Err(err) => err,
        };
        assert!(matches!(vulkan_err, BackendError::Unsupported(_)));
    }

    #[cfg(feature = "vulkan")]
    #[test]
    fn vulkan_device_opens_and_enforces_mode_gating() {
        let backend = BackendDevice::open(BackendKind::Vulkan).expect("Vulkan0 should open on RX 6800");
        assert!(!backend.memory_note().is_empty(), "expected Vulkan0 memory note");
        let files = Files {
            image_model: PathBuf::from("unused.safetensors"),
            text_encoder: vec![PathBuf::from("unused.gguf")],
            decoder: PathBuf::from("unused.safetensors"),
        };
        let krea_bal_err = match Model::load(Family::Krea2, &files, &backend, AttentionMode::Balanced, |_| {}) {
            Ok(_) => panic!("Krea2 Balanced must be rejected on Vulkan"),
            Err(e) => e,
        };
        assert!(matches!(krea_bal_err, BackendError::Backend(ref msg) if msg.contains("Krea 2")));
        let qwen_edit_bal_err = match Model::load(Family::QwenEdit2511, &files, &backend, AttentionMode::Balanced, |_| {}) {
            Ok(_) => panic!("QwenEdit2511 Balanced must be rejected on Vulkan"),
            Err(e) => e,
        };
        assert!(matches!(qwen_edit_bal_err, BackendError::Backend(ref msg) if msg.contains("Qwen Image Edit 2511")));
    }

    #[test]
    fn attention_mode_gating_rejects_krea2_balanced_and_none_backend() {
        let none_err = attention_mode_supported(BackendKind::None, Family::ZImage, AttentionMode::Precise, None)
            .expect_err("None backend must be rejected");
        assert!(none_err.contains("no active GPU backend"));

        let krea_err = attention_mode_supported(BackendKind::Vulkan, Family::Krea2, AttentionMode::Balanced, Some("Vulkan0"))
            .expect_err("Krea2 Balanced must be rejected");
        assert!(krea_err.contains("Krea 2"));

        let qwen_edit_err = attention_mode_supported(BackendKind::Vulkan, Family::QwenEdit2511, AttentionMode::Fast, Some("Vulkan0"))
            .expect_err("QwenEdit2511 Fast must be rejected");
        assert!(qwen_edit_err.contains("Qwen Image Edit 2511"));

        #[cfg(feature = "vulkan")]
        if let Some((dev, _)) = crate::sd_ffi::find_vulkan_device() {
            for family in [Family::Klein4, Family::Klein9, Family::Qwen21, Family::Moss] {
                for mode in AttentionMode::ALL {
                    attention_mode_supported(BackendKind::Vulkan, family, mode, Some(&dev))
                        .unwrap_or_else(|e| panic!("{family:?} {mode:?} should be supported: {e}"));
                }
            }
            attention_mode_supported(BackendKind::Vulkan, Family::Krea2, AttentionMode::Precise, Some(&dev))
                .expect("Krea2 Precise should be supported");
            attention_mode_supported(BackendKind::Vulkan, Family::Krea2, AttentionMode::Fast, Some(&dev))
                .expect("Krea2 Fast should be supported");
            assert!(
                attention_mode_supported(BackendKind::Vulkan, Family::QwenEdit2511, AttentionMode::Precise, Some(&dev)).is_ok(),
                "Qwen Edit 2511 Precise should be allowed"
            );
            assert!(
                attention_mode_supported(BackendKind::Vulkan, Family::QwenEdit2511, AttentionMode::Balanced, Some(&dev)).is_err(),
                "Qwen Edit 2511 Balanced must be rejected"
            );
            assert!(
                attention_mode_supported(BackendKind::Vulkan, Family::QwenEdit2511, AttentionMode::Fast, Some(&dev)).is_err(),
                "Qwen Edit 2511 Fast must be rejected"
            );
        }
    }

    #[cfg(feature = "vulkan")]
    #[test]
    #[ignore = "runs Z-Image Turbo inference on RX 6800 GPU"]
    fn vulkan_headless_e2e() {
        let model_dir = std::env::var("ARTMANCER_VULKAN_MODEL_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|_| PathBuf::from("models/z_image_turbo"));
        let out_v02 = std::env::var("ARTMANCER_VULKAN_OUT")
            .map(PathBuf::from)
            .unwrap_or_else(|_| std::env::temp_dir().join("artmancer-vulkan-e2e.png"));
        let out_repeat = std::env::var("ARTMANCER_VULKAN_OUT_REPEAT")
            .map(PathBuf::from)
            .unwrap_or_else(|_| std::env::temp_dir().join("artmancer-vulkan-repeat.png"));

        let backend = BackendDevice::open(BackendKind::Vulkan).expect("open Vulkan device");
        println!("device_open: {}", backend.memory_note());

        // 1. Invalid model path error handling
        let bad_files = Files {
            image_model: model_dir.join("NONEXISTENT.safetensors"),
            text_encoder: vec![model_dir.join("Qwen3-4B-Instruct-2507-Q4_K_M.gguf")],
            decoder: model_dir.join("ae.safetensors"),
        };
        let bad_err = match Model::load(Family::ZImage, &bad_files, &backend, AttentionMode::Precise, |_| {}) {
            Ok(_) => panic!("invalid path must fail"),
            Err(e) => e,
        };
        println!("invalid_path_error: {bad_err}");

        // 2. Load Z-Image Turbo
        let files = Files {
            image_model: model_dir.join("z_image_turbo_int8_convrot.safetensors"),
            text_encoder: vec![model_dir.join("Qwen3-4B-Instruct-2507-Q4_K_M.gguf")],
            decoder: model_dir.join("ae.safetensors"),
        };
        let t_load = Instant::now();
        let mut model = Model::load(Family::ZImage, &files, &backend, AttentionMode::Precise, |_| {}).expect("load Z-Image Turbo");
        println!("load_s={:.2}{}", t_load.elapsed().as_secs_f64(), backend.memory_note());

        // 3. Reproduce V02 parameters (1024x1024, 8 steps, cfg 1.0, seed 42)
        let prompt = "A red ceramic teapot on a wooden table in warm morning sunlight, sharp focus, natural photo";
        let mut steps_seen = Vec::new();
        let t_gen1 = Instant::now();
        let pic1 = model
            .generate(
                PictureRequest {
                    family: Family::ZImage,
                    files: &files,
                    loras: &[],
                    prompt,
                    negative: "",
                    vsf: 0.0,
                    edited: &[],
                    besides: &[],
                    redo: Redo::default(),
                    without: None,
                    width: 1024,
                    height: 1024,
                    steps: 8,
                    guidance: 1.0,
                    seed: 42,
                    boost: 0.0,
                    variety: 0.0,
                    look: Vec::new(),
                    read: None,
                },
                |p| {
                    if let Progress::Step(s) = p {
                        steps_seen.push(s);
                    }
                    true
                },
                |_| {},
            )
            .expect("generate 1024x1024")
            .expect("not cancelled");
        let gen1_s = t_gen1.elapsed().as_secs_f64();
        assert_eq!((pic1.width, pic1.height), (1024, 1024));
        assert_eq!(pic1.rgb.len(), 1024 * 1024 * 3);
        assert!(!steps_seen.is_empty(), "expected sampling progress callbacks");
        if let Some(parent) = out_v02.parent() {
            std::fs::create_dir_all(parent).expect("create output dir");
        }
        let img1 = RgbImage::from_raw(pic1.width as u32, pic1.height as u32, pic1.rgb).expect("valid RGB");
        img1.save(&out_v02).expect("save C04-rust-zimage.png");
        println!("gen1_s={gen1_s:.2} steps={steps_seen:?} out={}{}", out_v02.display(), backend.memory_note());

        // 4. Repeated generation on same loaded Model (in-process residency)
        let t_gen2 = Instant::now();
        let pic2 = model
            .generate(
                PictureRequest {
                    family: Family::ZImage,
                    files: &files,
                    loras: &[],
                    prompt: "A blue glass vase on a stone windowsill in morning light",
                    negative: "",
                    vsf: 0.0,
                    edited: &[],
                    besides: &[],
                    redo: Redo::default(),
                    without: None,
                    width: 512,
                    height: 512,
                    steps: 4,
                    guidance: 1.0,
                    seed: 43,
                    boost: 0.0,
                    variety: 0.0,
                    look: Vec::new(),
                    read: None,
                },
                |_| true,
                |_| {},
            )
            .expect("repeat generation 512x512")
            .expect("not cancelled");
        let gen2_s = t_gen2.elapsed().as_secs_f64();
        assert_eq!((pic2.width, pic2.height), (512, 512));
        assert_eq!(pic2.rgb.len(), 512 * 512 * 3);
        let img2 = RgbImage::from_raw(pic2.width as u32, pic2.height as u32, pic2.rgb).expect("valid RGB");
        img2.save(&out_repeat).expect("save C04-rust-repeat.png");
        println!("gen2_s={gen2_s:.2} out={}{}", out_repeat.display(), backend.memory_note());

        // 5. Model unload / release
        if let Model::SdVulkan(ref mut sd) = model {
            sd.unload().expect("unload DGL cached models");
        }
        drop(model);
        println!("after_drop{}", backend.memory_note());
    }

    #[cfg(feature = "vulkan")]
    #[test]
    #[ignore = "verifies Precise, Balanced, and Fast modes with Z-Image Turbo on RX 6800"]
    fn vulkan_attention_modes_smoke() {
        let model_dir = std::env::var("ARTMANCER_VULKAN_MODEL_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|_| PathBuf::from("models/z_image_turbo"));
        let files = Files {
            image_model: model_dir.join("z_image_turbo_int8_convrot.safetensors"),
            text_encoder: vec![model_dir.join("Qwen3-4B-Instruct-2507-Q4_K_M.gguf")],
            decoder: model_dir.join("ae.safetensors"),
        };
        let backend = BackendDevice::open(BackendKind::Vulkan).expect("open Vulkan device");
        let prompt = "A red ceramic teapot on a wooden table in warm morning sunlight, sharp focus, natural photo";
        let mut ref_rgb: Option<Vec<u8>> = None;

        for mode in AttentionMode::ALL {
            let t0 = Instant::now();
            let mut model = Model::load(Family::ZImage, &files, &backend, mode, |_| {})
                .unwrap_or_else(|e| panic!("load {mode:?}: {e}"));
            assert_eq!(model.attention_mode(), Some(mode));
            let pic = model
                .generate(
                    PictureRequest {
                        family: Family::ZImage,
                        files: &files,
                        loras: &[],
                        prompt,
                        negative: "",
                        vsf: 0.0,
                        edited: &[],
                        besides: &[],
                        redo: Redo::default(),
                    without: None,
                        width: 512,
                        height: 512,
                        steps: 8,
                        guidance: 1.0,
                        seed: 42,
                        boost: 0.0,
                        variety: 0.0,
                        look: Vec::new(),
                        read: None,
                    },
                    |_| true,
                    |_| {},
                )
                .unwrap_or_else(|e| panic!("generate {mode:?}: {e}"))
                .expect("not cancelled");
            let dt = t0.elapsed().as_secs_f64();
            assert_eq!((pic.width, pic.height), (512, 512));
            if let Some(base) = &ref_rgb {
                let (sum_abs, max_diff) = base.iter().zip(pic.rgb.iter()).fold((0u64, 0u8), |(s, m), (&a, &b)| {
                    let d = a.abs_diff(b);
                    (s + d as u64, m.max(d))
                });
                let mae = sum_abs as f64 / base.len() as f64;
                println!("mode={mode:?} total_s={dt:.2} mae_vs_precise={mae:.4} max_diff={max_diff}");
                assert!(max_diff > 0, "{mode:?} should differ numerically from Precise");
            } else {
                println!("mode={mode:?} total_s={dt:.2} (reference)");
                ref_rgb = Some(pic.rgb);
            }
            drop(model);
        }
    }

    #[test]
    #[ignore = "C06 controlled benchmark on RX 6800 Vulkan0"]
    fn vulkan_c06_benchmark() {
        let model_dir = std::env::var("ARTMANCER_VULKAN_MODEL_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|_| PathBuf::from("models/z_image_turbo"));
        let out_dir = std::env::var("ARTMANCER_BENCH_OUT_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|_| std::env::temp_dir().join("artmancer-vulkan-bench"));
        let width: usize = std::env::var("ARTMANCER_BENCH_WIDTH")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(512);
        let height: usize = std::env::var("ARTMANCER_BENCH_HEIGHT")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(512);
        let runs: usize = std::env::var("ARTMANCER_BENCH_RUNS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1);
        let tag = std::env::var("ARTMANCER_BENCH_TAG").unwrap_or_else(|_| "bench".to_string());

        std::fs::create_dir_all(&out_dir).expect("create bench out dir");
        let backend = BackendDevice::open(BackendKind::Vulkan).expect("open Vulkan device");

        let files = Files {
            image_model: model_dir.join("z_image_turbo_int8_convrot.safetensors"),
            text_encoder: vec![model_dir.join("Qwen3-4B-Instruct-2507-Q4_K_M.gguf")],
            decoder: model_dir.join("ae.safetensors"),
        };
        let t_load = Instant::now();
        let mut model = Model::load(Family::ZImage, &files, &backend, AttentionMode::Precise, |_| {}).expect("load Z-Image Turbo");
        let load_s = t_load.elapsed().as_secs_f64();

        let prompt = "A red ceramic teapot on a wooden table in warm morning sunlight, sharp focus, natural photo";
        for i in 0..runs {
            let t_gen = Instant::now();
            let pic = model
                .generate(
                    PictureRequest {
                        family: Family::ZImage,
                        files: &files,
                        loras: &[],
                        prompt,
                        negative: "",
                        vsf: 0.0,
                        edited: &[],
                        besides: &[],
                        redo: Redo::default(),
                    without: None,
                        width,
                        height,
                        steps: 8,
                        guidance: 1.0,
                        seed: 42,
                        boost: 0.0,
                        variety: 0.0,
                        look: Vec::new(),
                        read: None,
                    },
                    |_| true,
                    |_| {},
                )
                .expect("generate benchmark image")
                .expect("not cancelled");
            let gen_s = t_gen.elapsed().as_secs_f64();
            assert_eq!((pic.width, pic.height), (width, height));
            assert_eq!(pic.rgb.len(), width * height * 3);
            let out_path = out_dir.join(format!("{tag}_run{i}_{width}x{height}.png"));
            let img = RgbImage::from_raw(pic.width as u32, pic.height as u32, pic.rgb).expect("valid RGB");
            img.save(&out_path).expect("save benchmark image");
            println!("BENCH_RUN idx={i} load_s={load_s:.3} gen_s={gen_s:.3} out={}", out_path.display());
        }
    }

    #[test]
    fn pictures_beside_a_new_one() {
        let sizes = |w, h, new| {
            let b = beside(&RgbaImage::new(w, h), None, new, 1);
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

    #[cfg(feature = "vulkan")]
    #[test]
    fn seedvr2_memory_assessment_distinguishes_ram_ws_commit_and_rejects_shortage() {
        const GIB: u64 = 1024 * 1024 * 1024;
        let model_bytes = 9 * GIB;

        let healthy = HostMemoryStats {
            avail_phys_bytes: 24 * GIB,
            total_phys_bytes: 32 * GIB,
            avail_commit_bytes: 40 * GIB,
            working_set_bytes: GIB,
            commit_bytes: 2 * GIB,
        };
        assert_eq!(assess_seedvr2_memory(1024, 1024, model_bytes, healthy), SeedVr2MemoryAssessment::Ok);

        let low_phys_high_commit = HostMemoryStats {
            avail_phys_bytes: 18 * GIB,
            total_phys_bytes: 32 * GIB,
            avail_commit_bytes: 60 * GIB,
            working_set_bytes: 2 * GIB,
            commit_bytes: 12 * GIB,
        };
        match assess_seedvr2_memory(2048, 2048, model_bytes, low_phys_high_commit) {
            SeedVr2MemoryAssessment::Warn(msg) => {
                assert!(msg.contains("Available RAM"));
                assert!(msg.contains("Working Set"));
                assert!(msg.contains("Process Commit"));
            }
            other => panic!("expected Warn for low physical RAM with sufficient commit, got {other:?}"),
        }

        let simulated_shortage = HostMemoryStats {
            avail_phys_bytes: 4 * GIB,
            total_phys_bytes: 16 * GIB,
            avail_commit_bytes: 10 * GIB,
            working_set_bytes: 3 * GIB,
            commit_bytes: 8 * GIB,
        };
        match assess_seedvr2_memory(2048, 2048, model_bytes, simulated_shortage) {
            SeedVr2MemoryAssessment::Reject(msg) => {
                assert!(msg.contains("Insufficient memory budget"));
                assert!(BackendError::Backend(msg).is_full());
            }
            other => panic!("expected Reject for simulated commit shortage, got {other:?}"),
        }
    }

    #[test]
    #[ignore = "needs an RTX card and the downloaded runtime in models/nvidia_vfx"]
    fn upscales_the_frames_of_a_clip_with_rtx_video_super_resolution() {
        let models = std::env::var_os("ARTMANCER_MODELS")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(r"E:\artmancer\target\release\models"));
        let dir = nvvfx::runtime_dir(&models);
        let (w, h) = (832usize, 480usize);
        let frame: Vec<u8> = (0..w * h * 3).map(|i| (((i / 3) % w) * 255 / w) as u8).collect();
        let mut frames = vec![frame.clone(), frame.clone(), frame];
        let seen = std::cell::RefCell::new(Vec::new());
        let stop = AtomicBool::new(false);
        let tell = |n: News| {
            if let News::Upscaling(p) = n {
                seen.borrow_mut().push(p);
            }
        };
        let up = VideoUpscale { times: 2, dir };
        let made = upscale_frames(&mut frames, w, h, &up, &stop, &tell).unwrap();
        assert_eq!(made, Some((w * 2, h * 2)));
        assert_eq!(frames.len(), 3);
        assert!(frames.iter().all(|f| f.len() == w * 2 * h * 2 * 3));
        let progress = seen.into_inner();
        assert_eq!(progress.first(), Some(&0.0));
        assert!(progress.last().is_some_and(|p| (*p - 1.0).abs() < 1e-6));
        // Stopping keeps the frames as they were.
        let mut frames = vec![vec![7u8; w * h * 3]];
        let stop = AtomicBool::new(true);
        assert_eq!(upscale_frames(&mut frames, w, h, &up, &stop, &|_| {}).unwrap(), None);
        assert_eq!(frames[0][0], 7);
    }
}
