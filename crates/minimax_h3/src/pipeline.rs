//! The text-to-video, image-to-video and audio path from a prompt to frames and sound. The DiT
//! stays in main memory between clips, so the second clip only copies its blocks, not the whole
//! 21 GB again.

use std::path::{Path, PathBuf};

use candle_core::{Device, Tensor};

use crate::audio_vae::AudioVae;
use crate::dit::{Dit, ForwardInput, Keyframe};
use crate::sampling::{audio_sigma, euler_step, schedule};
use crate::text::{H3Picture, Text};
use crate::vae_video::{VideoVaeDecoder, VideoVaeEncoder};

pub const TEXT_ENCODER: &str = "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors";
pub const DIT: &str = "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors";
pub const VAE: &str = "vae/minimax_h3_video_vae_fp16.safetensors";
pub const AUDIO_VAE: &str = "vae/minimax_h3_audio_vae_fp32.safetensors";

/// The sampler's default for both streams.
pub const STEPS: usize = 20;

/// Frames per second of the written clip.
pub const FPS: f32 = 24.0;

/// How much of a keyframe latent is kept and how much is replaced by noise when it is shown
/// to the DiT as a condition.
pub const CONDITION_KEEP: f32 = 0.999;

pub struct Request<'a> {
    pub prompt: &'a str,
    pub width: usize,
    pub height: usize,
    /// Pixel frames asked for; the clip has the nearest 17k + 5 at or above it.
    pub frames: usize,
    pub steps: usize,
    pub seed: u64,
    /// RGB bytes of the first frame the clip starts from, `width * height * 3`, for image-to-video.
    pub first: Option<&'a [u8]>,
    /// RGB bytes of the frame the clip ends on, if one was given besides the first.
    pub last: Option<&'a [u8]>,
}

/// The frames of one clip, RGB, `width * height * 3` bytes each, and its sound.
pub struct Clip {
    pub width: usize,
    pub height: usize,
    pub frames: Vec<Vec<u8>>,
    /// Interleaved stereo 16-bit samples at 32 kHz, when the audio VAE was there.
    pub audio: Option<Vec<i16>>,
}

pub enum Phase {
    /// Reading something from the disk: its name, and how much of it is there.
    Loading(&'static str, f32),
    Step { done: usize, of: usize },
}

/// The frames a request really makes: 17k + 5, and at least 5.
pub fn clip_frames(asked: usize) -> usize {
    let mut frames = asked.max(5);
    while frames % 17 != 5 {
        frames += 1;
    }
    frames
}

/// The latent frames for `frames` pixel frames.
fn latent_frames(frames: usize) -> usize {
    if frames <= 5 { 2 } else { ((frames - 5) / 17) * 5 + 2 }
}

pub struct Engine {
    device: Device,
    text_encoder: PathBuf,
    dit: PathBuf,
    vae: PathBuf,
    audio_vae: Option<PathBuf>,
    dit_model: Option<Dit>,
    resident: usize,
    /// The LoRAs to use, each with its strength, and whether they are on the DiT now.
    loras: Vec<(PathBuf, f64)>,
    loras_applied: bool,
}

impl Engine {
    /// The weight files, wherever they are. `audio_vae` may be `None`, and then clips are silent.
    /// Nothing is read yet.
    pub fn new(text_encoder: &Path, dit: &Path, vae: &Path, audio_vae: Option<&Path>, device: &Device, resident: usize) -> Self {
        Self {
            device: device.clone(),
            text_encoder: text_encoder.to_path_buf(),
            dit: dit.to_path_buf(),
            vae: vae.to_path_buf(),
            audio_vae: audio_vae.map(Path::to_path_buf),
            dit_model: None,
            resident,
            loras: Vec::new(),
            loras_applied: true,
        }
    }

    /// The LoRAs to use from now on, each with its strength, as the picture models take them.
    /// A file that cannot be used is reported here, before a clip starts.
    pub fn set_loras(&mut self, loras: &[(PathBuf, f64)]) -> candle_core::Result<()> {
        if self.loras_applied && self.loras == loras {
            return Ok(());
        }
        self.loras = loras.to_vec();
        self.loras_applied = false;
        if self.dit_model.is_some() {
            self.apply_loras()?;
        }
        Ok(())
    }

    /// Puts the LoRAs on the DiT, in main memory, when they are not on it yet.
    fn apply_loras(&mut self) -> candle_core::Result<()> {
        let Some(dit) = self.dit_model.as_mut() else { return Ok(()) };
        dit.clear_loras();
        for (path, strength) in &self.loras {
            let name = path.file_name().unwrap_or_default().to_string_lossy();
            let added = krea2::lora::open(path).and_then(|layers| dit.add_lora(&layers, *strength));
            added.map_err(|e| candle_core::Error::msg(format!("{name}: {e}")))?;
        }
        self.loras_applied = true;
        Ok(())
    }

    /// The files under a folder laid out as they are downloaded (`text_encoders`, `diffusion_models`, `vae`).
    pub fn from_root(root: &Path, device: &Device, resident: usize) -> Self {
        let audio = root.join(AUDIO_VAE);
        Self::new(&root.join(TEXT_ENCODER), &root.join(DIT), &root.join(VAE), audio.exists().then_some(audio.as_path()), device, resident)
    }

    /// Makes one clip. `stopped` is asked between steps; when it says yes, the clip is dropped and
    /// `None` is returned. On the first call the text encoder, the DiT and the VAE are read from disk.
    pub fn generate(
        &mut self,
        req: &Request,
        mut tell: impl FnMut(Phase),
        mut stopped: impl FnMut() -> bool,
    ) -> candle_core::Result<Option<Clip>> {
        if req.width % 32 != 0 || req.height % 32 != 0 {
            candle_core::bail!("the sides must be multiples of 32, not {} x {}", req.width, req.height)
        }
        let frames = clip_frames(req.frames);
        let (latent_t, audio_t) = (latent_frames(frames), (frames as f64 / FPS as f64 * 40.0).round() as usize);
        let (lat_h, lat_w) = (req.height / 16, req.width / 16);

        // 1. the prompt (with the first and last frames as pictures for the text encoder),
        //    read from the disk and then dropped
        tell(Phase::Loading("the text encoder", 0.0));
        let text = Text::load(&self.text_encoder, crate::TOKENIZER_JSON, &self.device)?;
        let mut pictures: Vec<H3Picture> = Vec::new();
        // The first keyframe tensor is frame 0; the last keyframe tensor is frame_count - 1.
        let mut keyframe_roles: Vec<usize> = Vec::new();
        for (rgb, frame_index) in [(req.first, 0usize), (req.last, frames.saturating_sub(1))] {
            if let Some(rgb) = rgb {
                if rgb.len() != req.width * req.height * 3 {
                    candle_core::bail!("a keyframe picture has {} bytes, expected {}", rgb.len(), req.width * req.height * 3)
                }
                pictures.push(H3Picture { width: req.width, height: req.height, rgb });
                keyframe_roles.push(frame_index);
            }
        }
        let cond = text.encode(req.prompt, &pictures)?;
        drop(text);
        self.device.synchronize()?;

        // 2. keyframe pictures become latent conditions through the video VAE encoder
        let mut keyframes: Vec<Tensor> = Vec::new();
        if !keyframe_roles.is_empty() {
            tell(Phase::Loading("the keyframe encoder", 0.0));
            let encoder = VideoVaeEncoder::load(&self.vae, &self.device)?;
            for (rgb, _) in [(req.first, 0usize), (req.last, frames.saturating_sub(1))].into_iter().filter(|(rgb, _)| rgb.is_some()) {
                let rgb = rgb.expect("filtered above");
                // [1, 24, 1, H/16, W/16] -> [24, 1, H/16, W/16], as the DiT's keyframe rows take it.
                keyframes.push(encoder.encode_frame(rgb, req.width, req.height)?.squeeze(0)?);
            }
            drop(encoder);
            self.device.synchronize()?;
        }

        // 3. the DiT, loaded once and then kept in main memory
        if self.dit_model.is_none() {
            tell(Phase::Loading("the model", 0.0));
            self.dit_model = Some(Dit::load(&[&self.dit], self.resident, &self.device, |p| {
                tell(Phase::Loading("the model", p))
            })?);
            self.loras_applied = false;
        }
        if !self.loras_applied {
            if !self.loras.is_empty() {
                tell(Phase::Loading("the LoRA", 0.0));
            }
            self.apply_loras()?;
        }
        let dit = self.dit_model.as_mut().expect("loaded above");
        dit.wake()?;

        // 4. one PyTorch-compatible noise stream over video, then audio
        let v_shape = (1usize, 24usize, latent_t, lat_h, lat_w);
        let v_count = 24 * latent_t * lat_h * lat_w;
        let a_count = 32 * 2 * audio_t;
        let all = krea2::noise::torch_randn(req.seed, v_count + a_count);
        let mut x_v = Tensor::from_vec(all[..v_count].to_vec(), v_shape, &self.device)?;
        let mut x_a = Tensor::from_vec(all[v_count..].to_vec(), (1usize, 32usize, 2usize, audio_t), &self.device)?;

        // 5. sample on one base schedule: video shifted by 12, audio by 3
        let mut stopped_early = false;
        let sigmas = schedule(req.steps);
        for k in 0..req.steps {
            if stopped() {
                stopped_early = true;
                break;
            }
            let (sigma, sigma_next) = (sigmas[k], sigmas[k + 1]);
            let (sigma_a, sigma_a_next) = (audio_sigma(sigma), audio_sigma(sigma_next));
            let conditions: Vec<Keyframe> =
                keyframe_roles.iter().zip(&keyframes).map(|(&frame_index, latent)| Keyframe { frame_index, latent }).collect();
            let input = ForwardInput {
                video: &x_v,
                audio: &x_a,
                text: &cond.states,
                text_tags: Some(&cond.tags),
                sigma_video: sigma,
                sigma_audio: sigma_a,
                keyframes: &conditions,
                frame_count: Some(frames),
                seed: req.seed,
                visual_cond_noise_aug: CONDITION_KEEP,
            };
            let out = dit.forward(&input)?;
            x_v = euler_step(&x_v, &out.video, sigma, sigma_next)?;
            x_a = euler_step(&x_a, &out.audio, sigma_a, sigma_a_next)?;
            tell(Phase::Step { done: k + 1, of: req.steps });
        }
        dit.sleep()?;
        if stopped_early {
            return Ok(None);
        }

        // 6. the video VAE turns the latent into frames
        tell(Phase::Loading("the frames", 0.0));
        let vae = VideoVaeDecoder::load(&self.vae, &self.device)?;
        let decoded = vae.decode(&x_v)?;
        drop(vae);
        self.device.synchronize()?;

        // 7. the audio VAE turns the audio latent into stereo samples
        let audio = match &self.audio_vae {
            Some(file) => {
                tell(Phase::Loading("the sound", 0.0));
                let vae = AudioVae::load(file, &self.device)?;
                let samples = vae.decode(&x_a)?;
                drop(vae);
                self.device.synchronize()?;
                Some(samples)
            }
            None => None,
        };
        Ok(Some(Clip { width: decoded.width, height: decoded.height, frames: decoded.frames, audio }))
    }
}
