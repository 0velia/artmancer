//! Compares with the diffusers library, run by tools/make_flux2_vae_reference.py.

use std::collections::HashMap;

use candle_core::{Device, Result, Tensor};
use krea2::flux2_vae::{comfy_name, Decoder, Encoder};

fn data(name: &str) -> HashMap<String, Tensor> {
    let path = format!("{}/tests/data/{name}.safetensors", env!("CARGO_MANIFEST_DIR"));
    candle_core::safetensors::load(path, &Device::Cpu).expect("test data")
}

#[test]
fn makes_the_same_picture() -> Result<()> {
    let e = data("tiny-flux2-vae-expected");
    let official = data("tiny-flux2-vae");
    let comfy: HashMap<_, _> = official.iter().map(|(n, t)| (comfy_name(n, 4), t.clone())).collect();
    assert!(comfy.contains_key("decoder.up.1.block.0.nin_shortcut.weight") && comfy.contains_key("decoder.mid.attn_1.proj_out.bias"));
    for (weights, strip) in [(official, usize::MAX), (comfy, 700)] {
        let picture = Decoder::load(&mut weights.into(), strip, &Device::Cpu)?.decode(&e["latent"])?;
        let d = (picture - e["picture"].clamp(-1f32, 1f32)?)?.abs()?.max_all()?.to_scalar::<f32>()?;
        println!("{d:e} off");
        assert!(d < 1e-5, "{d:e} off");
    }
    Ok(())
}

#[test]
fn reads_a_picture_the_same() -> Result<()> {
    let e = data("tiny-flux2-vae-expected");
    let official = data("tiny-flux2-vae");
    let comfy: HashMap<_, _> = official.iter().map(|(n, t)| (comfy_name(n, 4), t.clone())).collect();
    // The original file has this layer in its half.
    let original: HashMap<_, _> = comfy.iter().map(|(n, t)| (if n.starts_with("quant_conv") { format!("encoder.{n}") } else { n.clone() }, t.clone())).collect();
    for (weights, strip) in [(official, usize::MAX), (comfy, 700), (original, 5000)] {
        let latent = Encoder::load(&mut weights.into(), strip, &Device::Cpu)?.encode(&e["seen"])?;
        let d = (latent - &e["read"])?.abs()?.max_all()?.to_scalar::<f32>()?;
        println!("{d:e} off");
        assert!(d < 1e-5, "{d:e} off");
    }
    Ok(())
}
