//! Tries how strongly Qwen Image 2.1, or Krea 2 Turbo with 8 steps, can be kept away from some words, with one seed.
//!
//!     unwanted <qwen|krea> <image model> <text encoder> <decoder> <folder> <width> <height> <steps> <seed> <prompt> <words> <weight>...

use std::time::Instant;

use candle_core::quantized::GgmlDType;
use candle_core::{Device, Error, Result};
use krea2::gpu;
use krea2::pipeline::{Files, Krea2, Memory};
use krea2::qwen21_pipeline::QwenImage21;
use krea2::sampling::{Pace, Redo};


fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let [kind, model, text, vae, folder, w, h, steps, seed, prompt, words, weights @ ..] = a.as_slice() else {
        candle_core::bail!("more arguments are needed, see the top of examples/unwanted.rs")
    };
    let number = |s: &str| s.parse::<usize>().map_err(Error::wrap);
    let device = if cfg!(feature = "cuda") { gpu::open()? } else { Device::Cpu };
    let files = Files { image_model: model.into(), text_encoder: vec![text.into()], decoder: vae.into() };
    let mut krea = None;
    let mut qwen = None;
    match kind.as_str() {
        "krea" => krea = Some(Krea2::load(files, Memory { squeeze: Some(GgmlDType::Q8_0), resident: None }, &device, |_| ())?),
        _ => qwen = Some(QwenImage21::load(files, &device, |_| ())?),
    }
    let pace = if number(steps)? > 12 { Pace::Usual } else { Pace::Turbo };
    for weight in weights {
        let start = Instant::now();
        let strength: f64 = weight.parse().map_err(Error::wrap)?;
        let against = if strength == 0.0 { Vec::new() } else { words.split(',').map(|w| (w.trim().to_string(), strength)).collect() };
        let (w, h, steps, seed) = (number(w)?, number(h)?, number(steps)?, number(seed)? as u64);
        let (made, stayed) = if let Some(k) = &mut krea {
            k.set_against(against);
            (k.picture(prompt, &[], Redo::default(), w, h, steps, seed, |_| true, |_| ())?, k.resident())
        } else if let Some(q) = &mut qwen {
            q.set_against(against);
            (q.picture(prompt, &[], Redo::default(), w, h, steps, pace, 1.0, seed, |_| true, |_| ())?, q.resident())
        } else {
            unreachable!()
        };
        let p = made.expect("never stopped");
        let out = format!("{folder}/{weight}.png");
        image::save_buffer(&out, &p.rgb, p.width as u32, p.height as u32, image::ColorType::Rgb8).map_err(Error::wrap)?;
        println!("{out}: {:.1} s, {} blocks stayed on the GPU", start.elapsed().as_secs_f32(), stayed);
    }
    Ok(())
}
