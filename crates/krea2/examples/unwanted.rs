//! Tries how strongly a model can be kept away from some words, with one seed. Krea 2 Turbo
//! takes 8 steps, MOSS-Image its usual guidance, the others go without guidance.
//!
//!     unwanted <qwen|krea|zimage|klein|moss> <image model> <text encoder> <decoder> <folder> <width> <height> <steps> <seed> <prompt> <words> <weight>...

use std::time::Instant;

use candle_core::quantized::GgmlDType;
use candle_core::{Device, Error, Result};
use krea2::gpu;
use krea2::klein_pipeline::KleinPipeline;
use krea2::moss_pipeline::MossImage;
use krea2::pipeline::{Files, Krea2, Memory, Picture};
use krea2::qwen21_pipeline::QwenImage21;
use krea2::sampling::{Pace, Redo};
use krea2::zimage_pipeline::ZImagePipeline;

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let [kind, model, text, vae, folder, w, h, steps, seed, prompt, words, weights @ ..] = a.as_slice() else {
        candle_core::bail!("more arguments are needed, see the top of examples/unwanted.rs")
    };
    let number = |s: &str| s.parse::<usize>().map_err(Error::wrap);
    let device = if cfg!(feature = "cuda") { gpu::open()? } else { Device::Cpu };
    let files = Files { image_model: model.into(), text_encoder: vec![text.into()], decoder: vae.into() };
    let (w, h, steps, seed) = (number(w)?, number(h)?, number(steps)?, number(seed)? as u64);
    let many = steps > 12;
    let redo = Redo::default;
    type Make<'a> = Box<dyn FnMut(Vec<(String, f64)>) -> Result<(Option<Picture>, usize)> + 'a>;
    let mut make: Make = match kind.as_str() {
        "krea" => {
            let mut m = Krea2::load(files, Memory { squeeze: Some(GgmlDType::Q8_0), resident: None }, &device, |_| ())?;
            Box::new(move |against| {
                m.set_against(against);
                Ok((m.picture(prompt, &[], redo(), w, h, steps, seed, |_| true, |_| ())?, m.resident()))
            })
        }
        "qwen" => {
            let mut m = QwenImage21::load(files, &device, |_| ())?;
            Box::new(move |against| {
                m.set_against(against);
                Ok((m.picture(prompt, &[], redo(), w, h, steps, if many { Pace::Usual } else { Pace::Turbo }, 1.0, seed, |_| true, |_| ())?, m.resident()))
            })
        }
        "zimage" => {
            let mut m = ZImagePipeline::load(files, &device, |_| ())?;
            Box::new(move |against| {
                m.set_against(against);
                Ok((m.picture(prompt, redo(), w, h, steps, 1.0, seed, |_| true, |_| ())?, m.resident()))
            })
        }
        "klein" => {
            let mut m = KleinPipeline::load(files, &device, |_| ())?;
            Box::new(move |against| {
                m.set_against(against);
                Ok((m.picture(prompt, &[], redo(), w, h, steps, 1.0, seed, |_| true, |_| ())?, m.resident()))
            })
        }
        "moss" => {
            let mut m = MossImage::load(files, &device, |_| ())?;
            Box::new(move |against| {
                m.set_against(against);
                Ok((m.picture(prompt, redo(), w, h, steps, if many { 3.0 } else { 1.0 }, seed, |_| true, |_| ())?, m.resident()))
            })
        }
        _ => candle_core::bail!("there is no model called {kind}"),
    };
    for weight in weights {
        let start = Instant::now();
        let strength: f64 = weight.parse().map_err(Error::wrap)?;
        let against = if strength == 0.0 { Vec::new() } else { words.split(',').map(|w| (w.trim().to_string(), strength)).collect() };
        let (made, stayed) = make(against)?;
        let p = made.expect("never stopped");
        let out = format!("{folder}/{weight}.png");
        image::save_buffer(&out, &p.rgb, p.width as u32, p.height as u32, image::ColorType::Rgb8).map_err(Error::wrap)?;
        println!("{out}: {:.1} s, {stayed} blocks stayed on the GPU", start.elapsed().as_secs_f32());
    }
    Ok(())
}
