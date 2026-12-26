//! Tries how strongly Qwen Image 2.1 can be kept away from some words, with one seed.
//!
//!     unwanted <image model> <text encoder> <decoder> <folder> <width> <height> <steps> <seed> <prompt> <words> <weight>...

use std::time::Instant;

use candle_core::{Device, Error, Result};
use krea2::gpu;
use krea2::pipeline::Files;
use krea2::qwen21_pipeline::QwenImage21;
use krea2::sampling::{Pace, Redo};


fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let [model, text, vae, folder, w, h, steps, seed, prompt, words, weights @ ..] = a.as_slice() else {
        candle_core::bail!("more arguments are needed, see the top of examples/unwanted.rs")
    };
    let number = |s: &str| s.parse::<usize>().map_err(Error::wrap);
    let device = if cfg!(feature = "cuda") { gpu::open()? } else { Device::Cpu };
    let files = Files { image_model: model.into(), text_encoder: vec![text.into()], decoder: vae.into() };
    let mut qwen = QwenImage21::load(files, &device, |_| ())?;
    let pace = if number(steps)? > 12 { Pace::Usual } else { Pace::Turbo };
    for weight in weights {
        let start = Instant::now();
        let strength: f64 = weight.parse().map_err(Error::wrap)?;
        qwen.set_against(if strength == 0.0 { Vec::new() } else { vec![(words.clone(), strength)] });
        let made = qwen.picture(prompt, &[], Redo::default(), number(w)?, number(h)?, number(steps)?, pace, 1.0, number(seed)? as u64, |_| true, |_| ())?;
        let p = made.expect("never stopped");
        let out = format!("{folder}/{weight}.png");
        image::save_buffer(&out, &p.rgb, p.width as u32, p.height as u32, image::ColorType::Rgb8).map_err(Error::wrap)?;
        println!("{out}: {:.1} s, {} blocks stayed on the GPU", start.elapsed().as_secs_f32(), qwen.resident());
    }
    Ok(())
}
