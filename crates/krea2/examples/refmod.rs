//! Tries the ways to keep a character with Krea 2 Turbo, all with one seed: by words alone,
//! by what the text encoder sees of the pictures, and with a LoRA for editing that also lets
//! the image model look at them. Without pictures it only makes the first one.
//!
//!     refmod <image model> <text encoder> <decoder> <LoRA> <looks> <folder> <width> <height> <steps> <seed> <name> <prompt> [picture.png...]
//!
//! With REFMOD_PIXELS set, such as 1000000, it only compares sizes of the first picture: as
//! large as the new one, that many pixels stretched over it, and that many in its middle.
//!
//! `looks` is how many times the LoRA wants the last picture looked at: 2 for Identity Edit V2.

use std::path::PathBuf;
use std::time::Instant;

use candle_core::quantized::GgmlDType;
use candle_core::{Device, Error, Result};
use image::imageops::{resize, FilterType::CatmullRom};
use image::RgbaImage;
use krea2::gpu;
use krea2::pipeline::{Beside, Files, Krea2, Memory};
use krea2::qwen21_pipeline::ToEdit;
use krea2::sampling::Redo;

/// The whole picture, as large as fits, with sides that are a multiple of `step`.
fn fitting(img: &RgbaImage, w: usize, h: usize, step: usize) -> ToEdit {
    let scale = (w as f64 / img.width() as f64).min(h as f64 / img.height() as f64);
    let side = |v: u32, most: usize| ((v as f64 * scale / step as f64).round() as usize * step).clamp(step, most);
    let (width, height) = (side(img.width(), w), side(img.height(), h));
    ToEdit { width, height, rgba: resize(img, width as u32, height as u32, CatmullRom).into_raw() }
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let [model, text, vae, lora, looks, folder, w, h, steps, seed, name, prompt, files @ ..] = a.as_slice() else {
        candle_core::bail!("more arguments are needed, see the top of examples/refmod.rs")
    };
    let number = |s: &str| s.parse::<usize>().map_err(Error::wrap);
    let (looks, w, h, steps, seed) = (number(looks)?, number(w)?, number(h)?, number(steps)?, number(seed)? as u64);
    let device = if cfg!(feature = "cuda") { gpu::open()? } else { Device::Cpu };
    let lora = [(PathBuf::from(lora), 1.0)];
    let pictures = files.iter().map(|f| Ok(image::open(f).map_err(Error::wrap)?.into_rgba8())).collect::<Result<Vec<_>>>()?;
    // The same words as in the app.
    let told = |count: usize| {
        let all: Vec<String> = (1..=count).map(|n| format!("image {n}")).collect();
        match count {
            0 => prompt.clone(),
            1 => format!("The main character of the new image is {name}, exactly the one shown in image 1. Keep the same identity and face. {prompt}"),
            _ => format!("The main character of the new image is {name}. {} are different views of this one character, not different characters. Keep the same identity and face, and show {name} only once. {prompt}", all.join(" and ")),
        }
    };
    // How many pictures, how many of them the image model sees, and whether with the LoRA.
    let count = pictures.len();
    let small = std::env::var("REFMOD_PIXELS").ok().map(|v| number(&v)).transpose()?;
    let mut ways = vec![("words", 0, 0, false)];
    if count > 0 {
        ways.extend([("eyes", count, 0, false), ("lora-1", 1, 1, true)]);
    }
    if count > 1 {
        ways.extend([("lora-2", 2, 2, true), ("lora-1-eyes", count, 1, true)]);
    }
    if count > 2 {
        ways.push(("lora-all", count, count, true));
    }
    if small.is_some() {
        ways = vec![("full", 1, 1, true), ("stretched", 1, 1, true), ("middle", 1, 1, true)];
    }
    let files = Files { image_model: model.into(), text_encoder: vec![text.into()], decoder: vae.into() };
    let mut m = Krea2::load(files, Memory { squeeze: Some(GgmlDType::Q8_0), resident: None }, &device, |_| ())?;
    for (way, count, beside, taught) in ways {
        let start = Instant::now();
        let edit: Vec<Beside> = pictures[..count]
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let pull = if i >= beside { 0 } else if i + 1 == beside { looks } else { 1 };
                let full = fitting(p, w, h, 16);
                let less = small.filter(|_| way != "full").map_or(1.0, |s| (s as f64 / (full.width * full.height) as f64).sqrt().min(1.0));
                let side = |n: usize| ((n as f64 * less / 16.0).round() as usize * 16).max(16);
                let pixels = if less < 1.0 { fitting(p, side(full.width), side(full.height), 16) } else { full };
                let stretch = if way == "stretched" { (w as f64 / pixels.width as f64).min(h as f64 / pixels.height as f64) } else { 1.0 };
                Beside { pixels, view: fitting(p, 768, 768, 32), pull, stretch }
            })
            .collect();
        m.set_loras(if taught { &lora } else { &[] })?;
        let p = m.picture(&told(count), &edit, Redo::default(), w, h, steps, seed, |_| true, |_| ())?.expect("never stopped");
        let out = format!("{folder}/{way}.png");
        image::save_buffer(&out, &p.rgb, p.width as u32, p.height as u32, image::ColorType::Rgb8).map_err(Error::wrap)?;
        println!("{out}: {:.1} s, {} blocks stayed on the GPU", start.elapsed().as_secs_f32(), m.resident());
    }
    Ok(())
}
