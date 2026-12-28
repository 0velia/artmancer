//! The text-to-video path from a prompt to frames. The DiT stays in main memory between
//! clips, so the second clip only copies its blocks, not the whole 21 GB again.

use std::path::{Path, PathBuf};

use candle_core::{Device, Tensor};

use crate::dit::{Dit, ForwardInput, SIGMA_SHIFT_VIDEO};
use crate::sampling::{carried_audio_out, euler_step, own_audio, schedule};
use crate::text::Text;
use crate::vae_video::VideoVaeDecoder;

pub const TEXT_ENCODER: &str = "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors";
pub const DIT: &str = "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors";
pub const VAE: &str = "vae/minimax_h3_video_vae_fp16.safetensors";
pub const TOKENIZER: &str = "tokenizer/tokenizer.json";

/// The sampler's default for the video stream.
pub const STEPS: usize = 20;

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
    Text,
    Dit,
    Step { done: usize, of: usize },
    Decode,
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
    root: PathBuf,
    device: Device,
    dit: Option<Dit>,
    resident: usize,
}

impl Engine {
    /// The folder holds the `h3` files as they are downloaded. Nothing is read yet.
    pub fn new(root: &Path, device: &Device, resident: usize) -> Self {
        Self { root: root.to_path_buf(), device: device.clone(), dit: None, resident }
    }

    pub fn generate(&mut self, req: &Request, mut tell: impl FnMut(Phase)) -> candle_core::Result<Clip> {
        if req.width % 32 != 0 || req.height % 32 != 0 {
            candle_core::bail!("the sides must be multiples of 32, not {} x {}", req.width, req.height)
        }
        let frames = clip_frames(req.frames);
        let (latent_t, audio_t) = (latent_frames(frames), (frames as f64 / 24.0 * 40.0).round() as usize);
        let (lat_h, lat_w) = (req.height / 16, req.width / 16);

        // 1. the prompt, with the text encoder read from the disk and then dropped
        tell(Phase::Text);
        let tok = std::fs::read(self.root.join(TOKENIZER))?;
        let text = Text::load(&self.root.join(TEXT_ENCODER), &tok, &self.device)?;
        let cond = text.encode(req.prompt, &[])?;
        drop(text);
        self.device.synchronize()?;

        // 2. the DiT, loaded once and then kept in main memory
        if self.dit.is_none() {
            tell(Phase::Dit);
            self.dit = Some(Dit::load(&[self.root.join(DIT)], self.resident, &self.device, |_| {})?);
        }
        let dit = self.dit.as_mut().expect("loaded above");
        dit.wake()?;

        // 3. one PyTorch-compatible noise stream over video, then audio
        let v_shape = (1usize, 24usize, latent_t, lat_h, lat_w);
        let v_count = 24 * latent_t * lat_h * lat_w;
        let a_count = 32 * 2 * audio_t;
        let all = krea2::noise::torch_randn(req.seed, v_count + a_count);
        let mut x_v = Tensor::from_vec(all[..v_count].to_vec(), v_shape, &self.device)?;
        let mut x_a = Tensor::from_vec(all[v_count..].to_vec(), (1usize, 32usize, 2usize, audio_t), &self.device)?;

        // 4. sample on the video schedule, the audio carried along with it
        let sigmas = schedule(req.steps, SIGMA_SHIFT_VIDEO);
        for k in 0..req.steps {
            tell(Phase::Step { done: k, of: req.steps });
            let (sigma, sigma_next) = (sigmas[k], sigmas[k + 1]);
            let own = own_audio(&x_a, sigma)?;
            let input = ForwardInput {
                video: &x_v,
                audio: Some(&own),
                text: &cond.states,
                text_tags: Some(&cond.tags),
                sigma,
                keyframes: &[],
                frame_count: Some(frames),
                seed: req.seed,
                visual_cond_noise_aug: 0.999,
            };
            let out = dit.forward(&input)?;
            let out_a = carried_audio_out(out.audio.as_ref().expect("audio out"), &own, sigma)?;
            x_v = euler_step(&x_v, &out.video, sigma, sigma_next)?;
            x_a = euler_step(&x_a, &out_a, sigma, sigma_next)?;
        }
        tell(Phase::Step { done: req.steps, of: req.steps });
        dit.sleep()?;

        // 5. the video VAE turns the latent into frames
        tell(Phase::Decode);
        let vae = VideoVaeDecoder::load(&self.root.join(VAE), &self.device)?;
        let decoded = vae.decode(&x_v)?;
        drop(vae);
        self.device.synchronize()?;
        Ok(Clip { width: decoded.width, height: decoded.height, frames: decoded.frames })
    }
}
