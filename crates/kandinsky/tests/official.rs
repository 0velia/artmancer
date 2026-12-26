//! Compares with the official code, run by tools/make_kandinsky_reference.py.

use std::collections::HashMap;

use candle_core::{DType, Device, Result, Tensor};
use kandinsky::dit::{Config, Dit};
use kandinsky::upscale::in_tiles;
use krea2::weights::Weights;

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

fn tiny(squeeze: bool) -> Result<Dit> {
    let cfg = Config { dim: 256, head_dim: 128, layers: 2, pairs: 24, squeeze };
    Dit::load(cfg, &mut Weights::open(&[path("tiny-dit")])?, DType::F32, &Device::Cpu, |_| ())
}

#[test]
fn network() -> Result<()> {
    let x = wave(&[24, 16, 16], 0.37)?;
    let want = &expected()["way"];
    let d = difference(&tiny(false)?.forward(&x, 19, |_| true)?.expect("not stopped"), want)?;
    assert!(d < 1e-4, "{d} off");
    let there = tiny(true)?.on(&Device::Cpu)?;
    let d = difference(&there.forward(&x, 19, |_| true)?.expect("not stopped"), want)?;
    assert!(d < 0.05, "{d} off when compressed");
    assert!(there.forward(&x, 19, |block| block < 1)?.is_none());
    Ok(())
}

/// Cutting, bicubic and melting together, for pictures smaller and larger than a tile.
#[test]
fn tiles() -> Result<()> {
    let expected = expected();
    for (times, h, w) in [(1, 700, 1500), (2, 300, 900), (4, 300, 520)] {
        let rgb: Vec<u8> = (0..h * w * 3).map(|i| (((i as f64 * 0.011).sin() as f32 + 1.0) * 127.5) as u8).collect();
        let made = in_tiles(&rgb, (w, h), times, |x, i, _| (x * (1.0 - 0.1 * i as f64)).map(Some))?.expect("not stopped");
        assert_eq!(made.dims(), [3, h * times, w * times]);
        let some: Vec<f32> = made.flatten_all()?.to_vec1::<f32>()?.into_iter().step_by(331).collect();
        let d = difference(&Tensor::new(some, &Device::Cpu)?, &expected[&format!("tiles_{times}")])?;
        assert!(d < 1e-4, "{d} off at {times}x");
    }
    Ok(())
}
