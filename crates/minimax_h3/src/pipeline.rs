//! The text-to-video path from a prompt to frames. The DiT stays in main memory between
//! clips, so the second clip only copies its blocks, not the whole 21 GB again.

use std::path::{Path, PathBuf};

use candle_core::{Device, Tensor};

use crate::dit::{Dit, ForwardInput};
use crate::sampling::{audio_sigma, euler_step, schedule};
use crate::text::Text;
use crate::vae_video::VideoVaeDecoder;

pub const TEXT_ENCODER: &str = "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors";
pub const DIT: &str = "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors";
pub const VAE: &str = "vae/minimax_h3_video_vae_fp16.safetensors";

/// The sampler's default for both streams.
pub const STEPS: usize = 20;

/// Frames per second of the written clip.
pub const FPS: f32 = 24.0;

pub struct Request<'a> {
    pub prompt: &'a str,
    pub width: usize,
    pub height: usize,
    /// Pixel frames asked for; the clip has the nearest 17k + 5 at or above it.
    pub frames: usize,
    pub steps: usize,
    pub seed: u64,
}

/// The frames of one clip, RGB, `width * height * 3` bytes each.
pub struct Clip {
    pub width: usize,
    pub height: usize,
    pub frames: Vec<Vec<u8>>,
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
    dit_model: Option<Dit>,
    resident: usize,
}

impl Engine {
    /// The three weight files, wherever they are. Nothing is read yet.
    pub fn new(text_encoder: &Path, dit: &Path, vae: &Path, device: &Device, resident: usize) -> Self {
        Self {
            device: device.clone(),
            text_encoder: text_encoder.to_path_buf(),
            dit: dit.to_path_buf(),
            vae: vae.to_path_buf(),
            dit_model: None,
            resident,
        }
    }

    /// The files under a folder laid out as they are downloaded (`text_encoders`, `diffusion_models`, `vae`).
    pub fn from_root(root: &Path, device: &Device, resident: usize) -> Self {
        Self::new(&root.join(TEXT_ENCODER), &root.join(DIT), &root.join(VAE), device, resident)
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

        // 1. the prompt, with the text encoder read from the disk and then dropped
        tell(Phase::Loading("the text encoder", 0.0));
        let text = Text::load(&self.text_encoder, crate::TOKENIZER_JSON, &self.device)?;
        let cond = text.encode(req.prompt, &[])?;
        drop(text);
        self.device.synchronize()?;

        // 2. the DiT, loaded once and then kept in main memory
        if self.dit_model.is_none() {
            tell(Phase::Loading("the model", 0.0));
            self.dit_model = Some(Dit::load(&[&self.dit], self.resident, &self.device, |p| {
                tell(Phase::Loading("the model", p))
            })?);
        }
        let dit = self.dit_model.as_mut().expect("loaded above");
        dit.wake()?;

        // 3. one PyTorch-compatible noise stream over video, then audio
        let v_shape = (1usize, 24usize, latent_t, lat_h, lat_w);
        let v_count = 24 * latent_t * lat_h * lat_w;
        let a_count = 32 * 2 * audio_t;
        let all = krea2::noise::torch_randn(req.seed, v_count + a_count);
        let mut x_v = Tensor::from_vec(all[..v_count].to_vec(), v_shape, &self.device)?;
        let mut x_a = Tensor::from_vec(all[v_count..].to_vec(), (1usize, 32usize, 2usize, audio_t), &self.device)?;

        // 4. sample on one base schedule: video shifted by 12, audio by 3
        let mut stopped_early = false;
        let sigmas = schedule(req.steps);
        for k in 0..req.steps {
            if stopped() {
                stopped_early = true;
                break;
            }
            let (sigma, sigma_next) = (sigmas[k], sigmas[k + 1]);
            let (sigma_a, sigma_a_next) = (audio_sigma(sigma), audio_sigma(sigma_next));
            let input = ForwardInput {
                video: &x_v,
                audio: &x_a,
                text: &cond.states,
                text_tags: Some(&cond.tags),
                sigma_video: sigma,
                sigma_audio: sigma_a,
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

        // 5. the video VAE turns the latent into frames
        tell(Phase::Loading("the frames", 0.0));
        let vae = VideoVaeDecoder::load(&self.vae, &self.device)?;
        let decoded = vae.decode(&x_v)?;
        drop(vae);
        self.device.synchronize()?;
        Ok(Some(Clip { width: decoded.width, height: decoded.height, frames: decoded.frames }))
    }
}
