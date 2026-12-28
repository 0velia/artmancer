//! Text-to-video with MiniMax-H3: writes `clip.mp4` (silent until the audio VAE is
//! ported) and `first.png` into the output folder.
//!
//!   cargo run --release --features cuda -p minimax_h3 --example t2v -- "<prompt>" <out-dir>
//!
//! Env: H3_ROOT (the downloaded `h3` folder, default `models/h3`), H3_W, H3_H (multiples
//! of 32), H3_FRAMES, H3_STEPS (default 20), H3_SEED (default 1234), H3_RESIDENT (DiT
//! blocks on the GPU at once, default 8).

use std::path::PathBuf;

use minimax_h3::pipeline::{clip_frames, Engine, Phase, Request, STEPS};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let root = std::env::var("H3_ROOT").map(PathBuf::from).unwrap_or_else(|_| PathBuf::from("models").join("h3"));
    let prompt = std::env::args().nth(1).unwrap_or_else(|| "A red fox runs across fresh snow at dusk, cinematic, 35mm film".into());
    let out = std::env::args().nth(2).map(PathBuf::from).unwrap_or_else(|| std::env::temp_dir().join("h3-t2v"));
    let env_num = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    let request = Request {
        prompt: &prompt,
        width: env_num("H3_W", 384),
        height: env_num("H3_H", 256),
        frames: env_num("H3_FRAMES", 5),
        steps: env_num("H3_STEPS", STEPS),
        seed: env_num("H3_SEED", 1234) as u64,
    };
    std::fs::create_dir_all(&out)?;
    eprintln!("T2V {}x{}, {} frames, {} steps, seed {}", request.width, request.height, clip_frames(request.frames), request.steps, request.seed);

    let device = krea2::gpu::open()?;
    let mut engine = Engine::from_root(&root, &device, env_num("H3_RESIDENT", 8));
    let t = std::time::Instant::now();
    let clip = engine
        .generate(
            &request,
            |phase| match phase {
                Phase::Loading(what, part) => eprintln!("loading {what} at {:.0}% ({:.1} s)", part * 100.0, t.elapsed().as_secs_f32()),
                Phase::Step { done, of } => eprintln!("step {done}/{of} at {:.1} s", t.elapsed().as_secs_f32()),
            },
            || false,
        )?
        .expect("not stopped");
    eprintln!("{} frames in {:.1} s", clip.frames.len(), t.elapsed().as_secs_f32());
    minimax_h3::mp4::write(&out.join("clip.mp4"), clip.width, clip.height, &clip.frames)?;
    image::save_buffer(out.join("first.png"), &clip.frames[0], clip.width as u32, clip.height as u32, image::ColorType::Rgb8)?;
    println!("wrote {} to {}", clip.frames.len(), out.display());
    Ok(())
}
