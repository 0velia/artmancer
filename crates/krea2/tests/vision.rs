//! Compares with the transformers library, run by tools/make_vision_reference.py.

use std::collections::HashMap;

use candle_core::{DType, Device, Result, Tensor};
use krea2::text::{Config, Memory, TextEncoder};
use krea2::vision::{self, Eyes};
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
fn sees_and_writes_what_transformers_does() -> Result<()> {
    let e = data("tiny-vision-expected");
    let cfg = vision::Config { heads: 2, patch: 16, deep: vec![0, 2] };
    let eyes = Eyes::load(cfg, &mut data("tiny-vision").into(), &Device::Cpu)?;
    let picture: Vec<f32> = (0..3 * 96 * 128).map(|i| (i as f64 * 0.013).sin() as f32).collect();
    let sight = eyes.look(&Tensor::from_vec(picture, (3, 96, 128), &Device::Cpu)?)?;
    let d = largest_difference(sight.tokens(), &e["seen"])?;
    assert!(d < 1e-5, "{d:e} off");
    let d = largest_difference(&Tensor::stack(sight.deep(), 0)?, &e["deep"])?;
    assert!(d < 1e-5, "{d:e} off on the way");

    let cfg = Config { layers: 5, hidden: 48, heads: 4, kv_heads: 2, head_dim: 16, theta: 5e6, eps: 1e-6, select: vec![4], skip: 0, places: 2, max_scores: 500 };
    let writer = Writer::load(cfg, &mut data("tiny-vision").into(), DType::F32, &Device::Cpu)?;
    let ids: Vec<u32> = e["ids"].to_vec1::<i32>()?.into_iter().map(|i| i as u32).collect();
    let expected: Vec<Vec<f32>> = e["scores"].to_vec2()?;
    // The words after the picture at once, or some of them one by one.
    for first in [ids.len(), ids.len() - 3] {
        let mut memory = Memory::default();
        let (mut scores, after) = writer.next_after(&ids[..first], &sight, 3, &mut memory)?;
        for i in first..=ids.len() {
            let d = scores.iter().zip(&expected[i - 1]).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
            assert!(d < 1e-4, "{d:e} off after {i} tokens");
            if i < ids.len() {
                scores = writer.next(&ids[i..=i], after + i - first, &mut memory)?;
            }
        }
    }
    Ok(())
}

#[test]
fn sees_two_pictures_among_words() -> Result<()> {
    let e = data("tiny-vision-two-expected");
    let eyes = Eyes::load(vision::Config { heads: 2, patch: 16, deep: vec![0, 2] }, &mut data("tiny-vision").into(), &Device::Cpu)?;
    let look = |(h, w): (usize, usize), wave: f64| {
        let picture: Vec<f32> = (0..3 * h * w).map(|i| (i as f64 * wave).sin() as f32).collect();
        eyes.look(&Tensor::from_vec(picture, (3, h, w), &Device::Cpu)?)
    };
    let cfg = Config { layers: 5, hidden: 48, heads: 4, kv_heads: 2, head_dim: 16, theta: 5e6, eps: 1e-6, select: vec![5], skip: 0, places: 2, max_scores: 500 };
    let reader = TextEncoder::load(cfg, &mut data("tiny-vision").into(), DType::F32, &Device::Cpu)?;
    let ids: Vec<u32> = e["ids"].to_vec1::<i32>()?.into_iter().map(|i| i as u32).collect();
    let read = reader.encode_seeing(&ids, &[(look((96, 128), 0.013)?, 3), (look((64, 96), 0.017)?, 18)])?;
    let d = largest_difference(&read.squeeze(2)?.squeeze(0)?, &e["last"])?;
    println!("{d:e} off");
    assert!(d < 1e-4, "{d:e} off");
    Ok(())
}
