//! Loads the MiniMax-H3 INT8 DiT and runs one forward step at a tiny size with random
//! text embeddings and latents, to check shapes, memory and speed before the text
//! encoder and VAEs are wired in.
//!
//!   cargo run --release --features cuda -p minimax_h3 --example dit_smoke -- <dit.safetensors>
//! Without an argument it reads the DiT from `H3_ROOT` (default `models/h3`).

use std::path::PathBuf;

use candle_core::{DType, Device, Tensor};
use minimax_h3::dit::{Dit, ForwardInput};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args().nth(1).map(PathBuf::from).unwrap_or_else(|| {
        let root = std::env::var("H3_ROOT").map(PathBuf::from).unwrap_or_else(|_| PathBuf::from("models").join("h3"));
        root.join("diffusion_models").join("minimax_h3_fl2va_pruned_int8_convrot.safetensors")
    });
    let resident: usize = std::env::var("H3_RESIDENT").ok().and_then(|s| s.parse().ok()).unwrap_or(8);
    let device = krea2::gpu::open()?;
    let t0 = std::time::Instant::now();
    let mut dit = Dit::load(&[&path], resident, &device, |p| {
        if (p * 10.0).floor() as i32 % 10 == 0 && p > 0.0 {
            eprintln!("loading {:.0}%", p * 100.0);
        }
    })?;
    eprintln!("loaded in {:.1} s", t0.elapsed().as_secs_f32());
    dit.wake()?;

    let text = Tensor::randn(0f32, 1f32, (1, 8, 5120), &device)?.to_dtype(DType::BF16)?;
    // 5 pixel frames -> latent_t 2, audio_t 8; 256x256 pixels -> 16x16 latent
    let video = Tensor::randn(0f32, 1f32, (1, 24, 2, 16, 16), &device)?;
    let audio = Tensor::randn(0f32, 1f32, (1, 32, 2, 8), &device)?;
    let input = ForwardInput {
        video: &video,
        audio: &audio,
        text: &text,
        text_tags: None,
        sigma_video: 1.0,
        sigma_audio: 1.0,
        keyframes: &[],
        frame_count: None,
        seed: 1,
        visual_cond_noise_aug: minimax_h3::pipeline::CONDITION_KEEP,
    };
    let t1 = std::time::Instant::now();
    let out = dit.forward(&input)?;
    let video = out.video.to_dtype(DType::F32)?.to_device(&Device::Cpu)?;
    let audio = out.audio.to_dtype(DType::F32)?.to_device(&Device::Cpu)?;
    let stats = |t: &Tensor| -> Result<(f32, f32), Box<dyn std::error::Error>> {
        let v = t.flatten_all()?.to_vec1::<f32>()?;
        let mean = v.iter().sum::<f32>() / v.len() as f32;
        let nan = v.iter().any(|x| !x.is_finite());
        Ok((mean, if nan { f32::NAN } else { 0.0 }))
    };
    let (vm, vn) = stats(&video)?;
    let (am, an) = stats(&audio)?;
    println!("forward in {:.1} s", t1.elapsed().as_secs_f32());
    println!("video {:?} mean {vm:.4} bad {vn}", out.video.dims());
    println!("audio {:?} mean {am:.4} bad {an}", audio.dims());
    Ok(())
}

