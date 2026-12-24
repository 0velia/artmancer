//! One picture from the command line, with times.
//!
//!     generate <image model> <text encoder> <decoder> <out.png> <width> <height> <seed> <prompt>

use std::time::Instant;

use candle_core::quantized::GgmlDType;
use candle_core::{Device, Error, Result};
use krea2::{gpu, sampling};
use krea2::pipeline::{Files, Krea2, Memory};

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let [dit, text, vae, out, w, h, seed, prompt] = a.as_slice() else {
        candle_core::bail!("eight arguments are needed, see the top of examples/generate.rs")
    };
    let number = |s: &str| s.parse::<usize>().map_err(Error::wrap);
    let device = if cfg!(feature = "cuda") { gpu::open()? } else { Device::Cpu };
    let files = Files { image_model: dit.into(), text_encoder: vec![text.into()], decoder: vae.into() };
    let start = Instant::now();
    let mut krea = Krea2::load(files, Memory { squeeze: Some(GgmlDType::Q8_0), resident: None }, &device, |_| ())?;
    println!("{:6.1}s loaded", start.elapsed().as_secs_f32());
    let tell = |p| {
        println!("{:6.1}s {p:?}", start.elapsed().as_secs_f32());
        true
    };
    let picture = krea.picture(prompt, &[], sampling::Redo::default(), number(w)?, number(h)?, sampling::TURBO_STEPS, number(seed)? as u64, tell, |_| ())?;
    let p = picture.expect("never stopped");
    image::save_buffer(out, &p.rgb, p.width as u32, p.height as u32, image::ColorType::Rgb8).map_err(Error::wrap)?;
    println!("{:6.1}s saved {out}, {} blocks stayed on the GPU", start.elapsed().as_secs_f32(), krea.resident());
    Ok(())
}
