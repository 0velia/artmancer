//! First end-to-end MiniMax-H3 text-to-video prototype (silent, PNG frames).
//!
//!   cargo run --release --features cuda -p minimax_h3 --example t2v -- "<prompt>" <out-dir>
//!
//! Env: H3_W, H3_H (multiples of 32), H3_FRAMES (pixel frames, snapped to 17k+5),
//!      H3_STEPS (default 20), H3_SEED (default 1234), H3_RESIDENT (DiT blocks on GPU).

use std::path::{Path, PathBuf};

use candle_core::{DType, Device, Tensor};
use minimax_h3::dit::{time_shift_sigma, Dit, ForwardInput, SIGMA_SHIFT_AUDIO, SIGMA_SHIFT_VIDEO};
use minimax_h3::sampling::{carried_audio_out, euler_step, schedule, AUDIO_SCALE};
use minimax_h3::text::Text;
use minimax_h3::vae_video::VideoVaeDecoder;

fn temporal_shape(length: usize) -> (usize, usize, usize) {
    let mut frames = length;
    while frames % 17 != 5 {
        frames += 1;
    }
    let latent_t = if frames <= 5 { 2 } else { ((frames - 5) / 17) * 5 + 2 };
    let audio_t = ((frames as f64 / 24.0) * 40.0).round() as usize;
    (frames, latent_t, audio_t)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let root = PathBuf::from(r"E:\artmancer\target\release\models\h3");
    let prompt = std::env::args().nth(1).unwrap_or_else(|| "A red fox runs across fresh snow at dusk, cinematic, 35mm film".into());
    let out = PathBuf::from(std::env::args().nth(2).unwrap_or_else(|| r"C:\Users\localhost\AppData\Local\Temp\opencode\h3-t2v".into()));
    let env_num = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    let (width, height) = (env_num("H3_W", 384), env_num("H3_H", 256));
    let (frames, latent_t, audio_t) = temporal_shape(env_num("H3_FRAMES", 5));
    let steps = env_num("H3_STEPS", 20);
    let seed = env_num("H3_SEED", 1234) as u64;
    let resident = env_num("H3_RESIDENT", 8);
    let (lat_h, lat_w) = (height / 16, width / 16);
    std::fs::create_dir_all(&out)?;
    eprintln!("T2V {width}x{height}, {frames} frames (latent_t {latent_t}, audio_t {audio_t}), {steps} steps, seed {seed}");

    let device = krea2::gpu::open()?;

    // 1. text encoder (27 GB streamed from RAM), then drop it before the DiT loads
    let t0 = std::time::Instant::now();
    let tok = std::fs::read(root.join("tokenizer").join("tokenizer.json"))?;
    let text = Text::load(&root.join("text_encoders").join("qwen3vl_32b_minimax_h3_int8_convrot.safetensors"), &tok, &device)?;
    let cond = text.encode(&prompt, &[])?;
    eprintln!("text encoded in {:.1} s: states {:?}", t0.elapsed().as_secs_f32(), cond.states.dims());
    drop(text);
    device.synchronize()?;

    // 2. DiT
    let t1 = std::time::Instant::now();
    let dit_path = root.join("diffusion_models").join("minimax_h3_fl2va_pruned_int8_convrot.safetensors");
    let mut dit = Dit::load(&[dit_path], resident, &device, |_| {})?;
    dit.wake()?;
    eprintln!("DiT loaded in {:.1} s", t1.elapsed().as_secs_f32());

    // 3. noise: one PyTorch CPU generator stream over video then audio, as ComfyUI does
    let v_shape = (1usize, 24usize, latent_t, lat_h, lat_w);
    let a_shape = (1usize, 32usize, 2usize, audio_t);
    let v_count: usize = v_shape.0 * v_shape.1 * v_shape.2 * v_shape.3 * v_shape.4;
    let a_count: usize = a_shape.0 * a_shape.1 * a_shape.2 * a_shape.3;
    let all = krea2::noise::torch_randn(seed, v_count + a_count);
    let v0 = Tensor::from_vec(all[..v_count].to_vec(), v_shape.clone(), &device)?;
    let a0 = Tensor::from_vec(all[v_count..].to_vec(), a_shape.clone(), &device)?;
    let mut x_v = v0;
    let mut x_a = a0;

    // 4. sample
    let sigmas = schedule(steps, SIGMA_SHIFT_VIDEO);
    for k in 0..steps {
        let t = std::time::Instant::now();
        let (sigma, sigma_next) = (sigmas[k], sigmas[k + 1]);
        let sigma_a = time_shift_sigma(sigma, SIGMA_SHIFT_VIDEO, SIGMA_SHIFT_AUDIO);
        let carry = sigma_a / sigma.max(1e-6);
        let own = (&x_a * carry as f64)?;
        let input = ForwardInput {
            video: &x_v,
            audio: Some(&own),
            text: &cond.states,
            text_tags: Some(&cond.tags),
            sigma,
            keyframes: &[],
            frame_count: Some(frames),
            seed,
            visual_cond_noise_aug: 0.999,
        };
        let out = dit.forward(&input)?;
        let out_a = carried_audio_out(out.audio.as_ref().expect("audio out"), &own, sigma)?;
        x_v = euler_step(&x_v, &out.video, sigma, sigma_next)?;
        x_a = euler_step(&x_a, &out_a, sigma, sigma_next)?;
        eprintln!("step {}/{steps} sigma {sigma:.3} -> {sigma_next:.3} in {:.2} s", k + 1, t.elapsed().as_secs_f32());
    }
    let x_v = x_v.to_dtype(DType::F32)?.to_device(&Device::Cpu)?;
    let _spoken = (x_a / AUDIO_SCALE as f64)?;
    eprintln!("sampled; video latent {:?}", x_v.dims());
    drop(dit);
    device.synchronize()?;

    // 5. video VAE decode
    let t2 = std::time::Instant::now();
    let vae = VideoVaeDecoder::load(&root.join("vae").join("minimax_h3_video_vae_fp16.safetensors"), &device)?;
    eprintln!("VAE loaded in {:.1} s", t2.elapsed().as_secs_f32());
    let t3 = std::time::Instant::now();
    let decoded = vae.decode(&x_v.to_device(&device)?)?;
    eprintln!("decoded {} frames {}x{} in {:.1} s", decoded.frames.len(), decoded.width, decoded.height, t3.elapsed().as_secs_f32());
    for (i, rgb) in decoded.frames.iter().enumerate() {
        let path = out.join(format!("frame_{i:04}.png"));
        image::save_buffer(&path, rgb, decoded.width as u32, decoded.height as u32, image::ColorType::Rgb8)?;
    }
    println!("wrote {} frames to {}", decoded.frames.len(), out.display());
    Ok(())
}

