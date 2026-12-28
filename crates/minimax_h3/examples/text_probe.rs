//! Loads the streamed Qwen3-VL-32B H3 text encoder and encodes one prompt.
//!   cargo run --release --features cuda -p minimax_h3 --example text_probe -- "<prompt>"

use candle_core::{DType, Device, Tensor};
use minimax_h3::text::Text;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let root = r"E:\artmancer\target\release\models\h3";
    let te = format!(r"{root}\text_encoders\qwen3vl_32b_minimax_h3_int8_convrot.safetensors");
    let tok = std::fs::read(format!(r"{root}\tokenizer\tokenizer.json"))?;
    let prompt = std::env::args().nth(1).unwrap_or_else(|| "A red fox runs across fresh snow at dusk, cinematic, 35mm film".to_string());
    let device = krea2::gpu::open()?;
    let t0 = std::time::Instant::now();
    let text = Text::load(std::path::Path::new(&te), &tok, &device)?;
    eprintln!("text model loaded in {:.1} s", t0.elapsed().as_secs_f32());
    let t1 = std::time::Instant::now();
    let cond = text.encode(&prompt, &[])?;
    eprintln!("encoded in {:.1} s", t1.elapsed().as_secs_f32());
    let states = cond.states.to_dtype(DType::F32)?.to_device(&Device::Cpu)?;
    let (_, len, width) = states.dims3()?;
    let flat = states.flatten_all()?.to_vec1::<f32>()?;
    let mean = flat.iter().sum::<f32>() / flat.len() as f32;
    let rms = (flat.iter().map(|x| x * x).sum::<f32>() / flat.len() as f32).sqrt();
    let bad = flat.iter().filter(|x| !x.is_finite()).count();
    println!("states {:?} mean {mean:.4} rms {rms:.4} bad {bad} tokens {} tags {:?}", (1, len, width), cond.tags.len(), &cond.tags[..cond.tags.len().min(8)]);
    // also check the first token's mean and last token's mean are not the same constant
    let first: Vec<f32> = states.narrow(1, 0, 1)?.flatten_all()?.to_vec1()?;
    let last: Vec<f32> = states.narrow(1, len - 1, 1)?.flatten_all()?.to_vec1()?;
    let m = |v: &[f32]| v.iter().sum::<f32>() / v.len() as f32;
    println!("first-token mean {:.4}, last-token mean {:.4}", m(&first), m(&last));
    Ok(())
}

