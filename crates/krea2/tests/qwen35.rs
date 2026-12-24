//! Compares with the transformers library, run by tools/make_qwen35_reference.py.

use std::collections::HashMap;

use candle_core::{Device, Result, Tensor};
use krea2::qwen35::{is_here, Config, Memory, Qwen35};
use krea2::vision::{self, Eyes};
use krea2::write::Mind;

fn data(name: &str) -> HashMap<String, Tensor> {
    let path = format!("{}/tests/data/{name}.safetensors", env!("CARGO_MANIFEST_DIR"));
    candle_core::safetensors::load(path, &Device::Cpu).expect("test data")
}

fn far(ours: &[f32], expected: &[f32]) -> f32 {
    ours.iter().zip(expected).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max)
}

#[test]
fn sees_and_writes_what_transformers_does() -> Result<()> {
    let e = data("tiny-qwen35-expected");
    let eyes = Eyes::load(vision::Config { heads: 2, ..vision::Config::qwen35() }, &mut data("tiny-qwen35").into(), &Device::Cpu)?;
    let picture: Vec<f32> = (0..3 * 96 * 128).map(|i| (i as f64 * 0.013).sin() as f32).collect();
    let sight = eyes.look(&Tensor::from_vec(picture, (3, 96, 128), &Device::Cpu)?)?;
    let d = (sight.tokens() - &e["seen"])?.abs()?.flatten_all()?.max(0)?.to_scalar::<f32>()?;
    assert!(d < 1e-5, "{d:e} off");

    let mut w = data("tiny-qwen35").into();
    assert!(is_here(&w) && !is_here(&data("tiny-vision").into()));
    let mind = Qwen35::load(Config { key: 12, max_scores: 5000, ..Config::usual() }, &mut w, &Device::Cpu)?;
    let ids: Vec<u32> = e["ids"].to_vec1::<i32>()?.into_iter().map(|i| i as u32).collect();
    let expected: Vec<Vec<f32>> = e["scores"].to_vec2()?;
    // All at once, or the last ones word by word, as when it writes.
    for first in [ids.len(), ids.len() - 70, 17] {
        let mut memory = Memory::default();
        let (mut scores, after) = mind.next_after(&ids[..first], &sight, 3, &mut memory)?;
        for i in first..=ids.len() {
            let d = far(&scores, &expected[i - 1]);
            assert!(d < 1e-4, "{d:e} off after {i} tokens");
            if i < ids.len() {
                scores = mind.next(&ids[i..=i], after + i - first, &mut memory)?;
            }
        }
    }
    // Without a picture, in pieces of any length.
    let (words, expected): (_, Vec<Vec<f32>>) = (&ids[ids.len() - 150..], e["words"].to_vec2()?);
    let (mut memory, mut done) = (Memory::default(), 0);
    for many in [1, 2, 64, 65, 18] {
        let d = far(&mind.next(&words[done..done + many], done, &mut memory)?, &expected[done + many - 1]);
        done += many;
        assert!(d < 1e-4, "{d:e} off after {done} words");
    }
    // As a text encoder.
    let reader = Qwen35::reader(Config { key: 12, ..Config::usual() }, &mut data("tiny-qwen35").into(), &Device::Cpu)?;
    let d = (reader.encode(words)? - &e["states"])?.abs()?.max_all()?.to_scalar::<f32>()?;
    assert!(d < 1e-4, "{d:e} off as a reader");
    Ok(())
}
