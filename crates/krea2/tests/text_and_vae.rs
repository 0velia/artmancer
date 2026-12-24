//! Compares with transformers and diffusers, run by tools/make_text_and_vae_reference.py.

use std::collections::HashMap;

use candle_core::{DType, Device, Result, Tensor};
use krea2::text::{Config, Memory, TextEncoder};
use krea2::vae::{comfy_name, to_rgb, Decoder, Encoder};
use krea2::write::{Mind, Writer};

fn data(name: &str) -> HashMap<String, Tensor> {
    let path = format!("{}/tests/data/{name}.safetensors", env!("CARGO_MANIFEST_DIR"));
    candle_core::safetensors::load(path, &Device::Cpu).expect("test data")
}

fn largest_difference(a: &Tensor, b: &Tensor) -> Result<f32> {
    assert_eq!(a.dims(), b.dims());
    (a - b)?.abs()?.flatten_all()?.max(0)?.to_scalar()
}

#[test]
fn text_matches_with_and_without_padding() -> Result<()> {
    let e = data("tiny-text-vae-expected");
    let cfg = Config { layers: 5, hidden: 48, heads: 4, kv_heads: 2, head_dim: 16, theta: 5e6, eps: 1e-6, select: vec![1, 2, 4], skip: 2, places: 2, max_scores: 100 };
    let model = TextEncoder::load(cfg, &mut data("tiny-text").into(), DType::F32, &Device::Cpu)?;
    let ids: Vec<u32> = e["ids"].to_vec1::<i32>()?.into_iter().map(|i| i as u32).collect();
    let packed = largest_difference(&model.encode(&ids)?, &e["text_packed"])?;
    // Nine tokens, six of padding, three more.
    let positions: Vec<usize> = (0..9).chain(15..18).collect();
    let padded = largest_difference(&model.encode_at(&ids, &positions)?, &e["text_padded"])?;
    println!("text: {packed:e} packed, {padded:e} padded");
    assert!(packed < 1e-4 && padded < 1e-4);
    Ok(())
}

#[test]
fn decoder_matches_whole_and_in_strips() -> Result<()> {
    let e = data("tiny-text-vae-expected");
    for strip in [usize::MAX, 700] {
        let out = Decoder::load(&mut data("tiny-vae").into(), strip, &Device::Cpu)?.decode(&e["latent"], usize::MAX)?;
        let d = largest_difference(&out, &e["image"])?;
        println!("decoder: {d:e}");
        assert!(d < 1e-4);
        assert_eq!(to_rgb(&out)?.len(), 40 * 56 * 3);
    }
    Ok(())
}

#[test]
fn decoder_reads_comfyui_names() -> Result<()> {
    let pairs = include_str!("data/vae-names.txt");
    for line in pairs.lines() {
        let (official, comfy) = line.split_once(' ').expect("two names");
        assert_eq!(comfy_name(official), comfy);
    }
    let e = data("tiny-text-vae-expected");
    let renamed: HashMap<String, Tensor> =
        data("tiny-vae").into_iter().filter(|(n, _)| !n.contains("time_conv")).map(|(n, t)| (comfy_name(&n), t)).collect();
    let out = Decoder::load(&mut renamed.into(), usize::MAX, &Device::Cpu)?.decode(&e["latent"], usize::MAX)?;
    assert!(largest_difference(&out, &e["image"])? < 1e-4);
    Ok(())
}

#[test]
fn decoder_in_parts_changes_nothing() -> Result<()> {
    let decoder = Decoder::load(&mut data("tiny-vae").into(), usize::MAX, &Device::Cpu)?;
    let latent = Tensor::randn(0f32, 1f32, (1, 16, 45, 3), &Device::Cpu)?;
    let whole = decoder.decode(&latent, usize::MAX)?;
    assert_eq!(whole.dims(), [1, 3, 360, 24]);
    let d = largest_difference(&decoder.decode(&latent, 1)?, &whole)?;
    println!("decoder in parts: {d:e}");
    assert!(d < 1e-5);
    Ok(())
}

/// Like "Wan2.1 VAE upscale2x": twelve values for each pixel, four for a colour.
#[test]
fn a_decoder_can_double_the_size() -> Result<()> {
    let e = data("tiny-text-vae-expected");
    let mut w = data("tiny-vae");
    for name in ["decoder.conv_out.weight", "decoder.conv_out.bias"] {
        // Every colour four times in a row, so that each pixel becomes a square.
        let t = w[name].clone();
        let colours = (0..12).map(|i| t.narrow(0, i / 4, 1)).collect::<Result<Vec<_>>>()?;
        w.insert(name.to_string(), Tensor::cat(&colours, 0)?);
    }
    let out = Decoder::load(&mut w.into(), usize::MAX, &Device::Cpu)?.decode(&e["latent"], usize::MAX)?;
    assert_eq!(out.dims(), [1, 3, 80, 112]);
    assert!(largest_difference(&out, &e["image"].upsample_nearest2d(80, 112)?)? < 1e-4);
    Ok(())
}

/// All tokens at once, one by one, and in two parts.
#[test]
fn writes_what_transformers_writes() -> Result<()> {
    let e = data("tiny-text-vae-expected");
    let scores: Vec<Vec<f32>> = data("tiny-write-expected")["scores"].to_vec2()?;
    let cfg = Config { layers: 5, hidden: 48, heads: 4, kv_heads: 2, head_dim: 16, theta: 5e6, eps: 1e-6, select: vec![1, 2, 4], skip: 2, places: 2, max_scores: usize::MAX };
    let writer = Writer::load(cfg, &mut data("tiny-text").into(), DType::F32, &Device::Cpu)?;
    let ids: Vec<u32> = e["ids"].to_vec1::<i32>()?.into_iter().map(|i| i as u32).collect();
    for part in [ids.len(), 1, 7] {
        let mut memory = Memory::default();
        for (i, tokens) in ids.chunks(part).enumerate() {
            let ours = writer.next(tokens, i * part, &mut memory)?;
            let theirs = &scores[i * part + tokens.len() - 1];
            assert_eq!(ours.len(), theirs.len());
            let d = ours.iter().zip(theirs).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
            assert!(d < 1e-4, "{d:e} after {} tokens, {part} at a time", i * part + tokens.len());
        }
    }
    Ok(())
}

/// Whole, and in bands and strips from a file with ComfyUI's names.
#[test]
fn encoder_matches() -> Result<()> {
    let (h, w) = (256, 48);
    let picture: Vec<f32> = (0..3 * h * w).map(|i| (i as f64 * 0.013).sin() as f32).collect();
    let picture = Tensor::from_vec(picture, (1, 3, h, w), &Device::Cpu)?;
    let names: HashMap<&str, &str> = include_str!("data/vae-encoder-names.txt").lines().filter_map(|l| l.split_once(' ')).collect();
    let official = data("tiny-vae-encoder");
    let mut comfy = HashMap::new();
    for (name, t) in official.iter().filter(|(n, _)| !n.contains("time_conv")) {
        assert_eq!(comfy_name(name), names[name.as_str()]);
        comfy.insert(comfy_name(name), t.clone());
    }
    for (weights, strip, area) in [(official, usize::MAX, usize::MAX), (comfy, 7000, 1)] {
        let latent = Encoder::load(&mut weights.into(), strip, &Device::Cpu)?.encode(&picture, area)?;
        let d = largest_difference(&latent, &data("tiny-vae-encoder-expected")["latent"])?;
        println!("encoder: {d:e}");
        assert!(d < 1e-4);
    }
    assert!(Encoder::load(&mut data("tiny-vae").into(), usize::MAX, &Device::Cpu).is_err());
    Ok(())
}
