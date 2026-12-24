//! Compares with ByteDance's own code, run by tools/make_upscaler_reference.py.

use std::collections::HashMap;

use candle_core::{DType, Device, Result, Tensor};
use krea2::weights::Weights;
use seedvr2::dit::{Config, Dit};
use seedvr2::vae::Vae;

fn path(name: &str) -> String {
    format!("{}/tests/data/{name}.safetensors", env!("CARGO_MANIFEST_DIR"))
}

fn expected() -> HashMap<String, Tensor> {
    candle_core::safetensors::load(path("expected"), &Device::Cpu).expect("test data")
}

fn wave(shape: &[usize], speed: f64) -> Result<Tensor> {
    let n = shape.iter().product::<usize>();
    Tensor::from_vec((0..n).map(|i| (i as f64 * speed).sin() as f32).collect::<Vec<_>>(), shape, &Device::Cpu)
}

fn difference(a: &Tensor, b: &Tensor) -> Result<f32> {
    assert_eq!(a.dims(), b.dims());
    (a - b)?.abs()?.max_all()?.to_scalar()
}

fn tiny(squeeze: bool, piece: usize) -> Result<Dit> {
    let cfg = Config { dim: 96, heads: 2, head_dim: 128, layers: 2, squeeze, piece };
    Dit::load(cfg, &mut Weights::open(&[path("tiny-dit")])?, DType::F32, &Device::Cpu, |_| ())
}

#[test]
fn network() -> Result<()> {
    let (x, text) = (wave(&[80, 68, 9], 0.37)?, wave(&[7, 32], 0.73)?);
    let want = &expected()["pred"];
    // All at once, and in small pieces.
    for piece in [1 << 20, 300] {
        let got = tiny(false, piece)?.forward(&x, &text, 1000.0, |_| true)?.expect("not stopped");
        let d = difference(&got, want)?;
        assert!(d < 1e-4, "{d} off with pieces of {piece}");
    }
    let got = tiny(true, 1 << 20)?.forward(&x, &text, 1000.0, |_| true)?.expect("not stopped");
    let d = difference(&got, want)?;
    assert!(d < 0.05, "{d} off when compressed");
    assert!(tiny(false, 300)?.forward(&x, &text, 1000.0, |block| block < 1)?.is_none());
    Ok(())
}

/// ComfyUI's files bring the texts along.
#[test]
fn a_file_for_comfyui() -> Result<()> {
    let mut parts = candle_core::safetensors::load(path("tiny-dit"), &Device::Cpu)?;
    for name in ["positive_conditioning", "negative_conditioning", "something_new"] {
        parts.insert(name.into(), wave(&[7, 32], 0.5)?);
    }
    let file = std::env::temp_dir().join(format!("artmancer-comfyui-{}.safetensors", std::process::id()));
    candle_core::safetensors::save(&parts, &file)?;
    let cfg = Config { dim: 96, heads: 2, head_dim: 128, layers: 2, squeeze: true, piece: 300 };
    let loaded = Dit::load(cfg, &mut Weights::open(&[&file])?, DType::F32, &Device::Cpu, |_| ());
    std::fs::remove_file(&file)?;
    loaded.map(|_| ())
}

#[test]
fn autoencoder() -> Result<()> {
    let want = expected();
    for strip in [1 << 25, 2000] {
        let vae = Vae::load(&mut Weights::open(&[path("tiny-vae")])?, 8, strip, &Device::Cpu)?;
        let latent = vae.encode(&wave(&[1, 3, 48, 32], 0.11)?)?;
        let d = difference(&latent, &want["latent"])?;
        assert!(d < 1e-4, "encoder {d} off with strips of {strip}");
        let d = difference(&vae.decode(&want["latent"])?, &want["back"])?;
        assert!(d < 1e-4, "decoder {d} off with strips of {strip}");
    }
    Ok(())
}

/// The whole way with the small models: sizes, stopping and colours.
#[test]
fn a_whole_picture() -> Result<()> {
    let dit = tiny(true, 1000)?;
    let vae = || Vae::load(&mut Weights::open(&[path("tiny-vae")])?, 8, 1 << 25, &Device::Cpu);
    let text = wave(&[7, 32], 0.73)?;
    let (w, h) = (150, 101);
    let rgb: Vec<u8> = (0..h * w).flat_map(|i| [(60 + i % w) as u8, 128, (80 + i / w) as u8]).collect();
    let mut told = Vec::new();
    let p = seedvr2::upscale::upscale(&dit, vae()?, &text, (&rgb, w, h), 4, 1, |done| {
        told.push(done);
        true
    })?;
    let p = p.expect("not stopped");
    assert_eq!((p.width, p.height, p.rgb.len()), (600, 404, 3 * 600 * 404));
    assert!(told.windows(2).all(|t| t[0] <= t[1]) && told[0] == 0.0 && *told.last().unwrap() < 1.0, "{told:?}");
    let mean = |rgb: &[u8], c: usize| rgb.iter().skip(c).step_by(3).map(|x| *x as f64).sum::<f64>() / (rgb.len() / 3) as f64;
    for c in 0..3 {
        let (got, want) = (mean(&p.rgb, c), mean(&rgb, c));
        assert!((got - want).abs() < 3.0, "{got}, not {want}");
    }
    assert!(seedvr2::upscale::upscale(&dit, vae()?, &text, (&rgb, w, h), 2, 1, |done| done < 0.5)?.is_none());
    Ok(())
}
