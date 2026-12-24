//! Compares with the diffusers library, run by tools/make_klein_reference.py.

use std::collections::HashMap;

use candle_core::{DType, Device, Result, Tensor};
use krea2::klein::Klein;
use krea2::linear::Change;
use krea2::lora::Layer;
use krea2::sampling::{klein_timesteps, sample_klein, Asked, Kept, Without};
use krea2::text::{Config, TextEncoder};

fn data(name: &str) -> HashMap<String, Tensor> {
    let path = format!("{}/tests/data/{name}.safetensors", env!("CARGO_MANIFEST_DIR"));
    candle_core::safetensors::load(path, &Device::Cpu).expect("test data")
}

fn largest_difference(a: &Tensor, b: &Tensor) -> Result<f32> {
    assert_eq!(a.dims(), b.dims());
    (a - b)?.abs()?.flatten_all()?.max(0)?.to_scalar()
}

fn load(w: HashMap<String, Tensor>, resident: usize) -> Result<Klein> {
    Klein::load(w.into(), resident, &Device::Cpu, |_| ())
}

fn seen(e: &HashMap<String, Tensor>) -> [Tensor; 2] {
    ["seen.0", "seen.1"].map(|n| e[n].clone())
}

#[test]
fn one_step_matches() -> Result<()> {
    let e = data("tiny-klein-expected");
    for resident in [5, 1] {
        let mut m = load(data("tiny-klein"), resident)?;
        m.wake()?;
        for (name, pictures) in [("alone", &[][..]), ("edited", &seen(&e)[..])] {
            let d = largest_difference(&m.velocity(&e["noise"], &m.read(&e["text"], pictures)?, 0.7)?, &e[&format!("{name}.step")])?;
            println!("{name}: {d:e}");
            assert!(d < 1e-5, "{name}: {d:e} off");
        }
    }
    Ok(())
}

#[test]
fn times_match() -> Result<()> {
    let e = data("tiny-klein-expected");
    for (steps, tokens) in [(4, 4096), (50, 4096), (4, 9000)] {
        let ours: Vec<f32> = klein_timesteps(steps, tokens).into_iter().map(|t| t as f32).collect();
        let d = largest_difference(&Tensor::new(ours, &Device::Cpu)?, &e[&format!("times.{steps}.{tokens}")])?;
        assert!(d < 1e-6, "{d:e} off");
    }
    Ok(())
}

#[test]
fn makes_only_a_part_new() -> Result<()> {
    let e = data("tiny-klein-expected");
    let mut m = load(data("tiny-klein"), 2)?;
    let (noise, text, pictures) = (&e["noise"], &e["text"], seen(&e));
    let (_, _, h, w) = noise.dims4()?;
    let mut run = |kept: Option<&Kept>| Ok::<_, candle_core::Error>(sample_klein(&mut m, noise, Asked { unwanted: Some((&(text * 0.5)?, 2.0)), edited: &pictures, ..Asked::new(text) }, None, kept, 3, true, |_, _| true)?.expect("not stopped"));
    let places: Vec<f32> = (0..h * w).map(|i| if i % w < 2 { 1.0 } else { 0.0 }).collect();
    let part = run(Some(&Kept { latent: pictures[0].clone(), places: Tensor::from_vec(places, (1, 1, h, w), &Device::Cpu)?, strength: 1.0 }))?;
    let all = run(None)?;
    assert_eq!(largest_difference(&part.narrow(3, 0, 2)?, &pictures[0].narrow(3, 0, 2)?)?, 0.0);
    assert!(largest_difference(&part.narrow(3, 2, 2)?, &pictures[0].narrow(3, 2, 2)?)? > 0.1);
    assert!(largest_difference(&all, &pictures[0])? > 0.1);
    Ok(())
}

#[test]
fn reads_a_filled_up_prompt_the_same() -> Result<()> {
    let e = data("tiny-qwen3-filled");
    let cfg = Config { layers: 4, hidden: 48, heads: 4, kv_heads: 2, head_dim: 16, select: vec![1, 2, 3], max_scores: 500, ..Config::qwen3_4b() };
    let reader = TextEncoder::load(cfg, &mut data("tiny-qwen3").into(), DType::F32, &Device::Cpu)?;
    let ids: Vec<u32> = e["ids"].to_vec1::<i32>()?.into_iter().map(|i| i as u32).collect();
    let d = largest_difference(&reader.encode_filled(&ids, 11, 13)?.flatten_from(2)?, &e["read"])?;
    println!("{d:e} off");
    assert!(d < 1e-5, "{d:e} off");
    Ok(())
}

#[test]
fn a_lora_changes_every_layer() -> Result<()> {
    let mut w = data("tiny-klein");
    let e = data("tiny-klein-expected");
    let mut with = load(w.clone(), 2)?;
    // The rows of queries, keys and values that belong to the layer.
    let parts = [
        ("img_in", "img_in", 0, 1),
        ("double_stream_modulation_txt.lin", "double_stream_modulation_txt.lin", 0, 1),
        ("double_blocks.0.img_attn.k", "double_blocks.0.img_attn.qkv", 1, 3),
        ("double_blocks.0.txt_attn.qkv", "double_blocks.0.txt_attn.qkv", 0, 1),
        ("double_blocks.1.txt_mlp.2", "double_blocks.1.txt_mlp.2", 0, 1),
        ("single_blocks.0.linear1", "single_blocks.0.linear1", 0, 1),
        ("single_blocks.1.linear2", "single_blocks.1.linear2", 0, 1),
    ];
    let mut layers = Vec::new();
    for (name, whole, part, of) in parts {
        let weight = &w[&format!("{whole}.weight")];
        let (rows, columns) = weight.dims2()?;
        let [down, up] = [(2, columns), (rows / of, 2)].map(|s| Tensor::randn(0f32, 0.3f32, s, &Device::Cpu));
        let (down, up) = (down?, up?);
        let change = (up.matmul(&down)? * 0.7)?.pad_with_zeros(0, part * (rows / of), (of - 1 - part) * (rows / of))?;
        let merged = (weight + change)?;
        layers.push(Layer { name, change: Change::Product { down, up } });
        w.insert(format!("{whole}.weight"), merged);
    }
    with.add_lora(&layers, 0.7)?;
    let run = |m: &mut Klein| {
        m.wake()?;
        m.velocity(&e["noise"], &m.read(&e["text"], &[])?, 0.7)
    };
    let (ours, baked) = (run(&mut with)?, run(&mut load(w, 2)?)?);
    let plain = run(&mut load(data("tiny-klein"), 2)?)?;
    let d = largest_difference(&ours, &baked)?;
    println!("{d:e} off");
    assert!(d < 1e-4 && largest_difference(&ours, &plain)? > 0.01, "{d:e} off");
    with.clear_loras();
    assert_eq!(largest_difference(&run(&mut with)?, &plain)?, 0.0);
    Ok(())
}

#[test]
fn words_that_count_more() -> Result<()> {
    let e = data("tiny-klein-expected");
    let m = load(data("tiny-klein"), 2)?;
    let pictures = seen(&e);
    let look = |stress| {
        let mut text = m.read(&e["text"], &pictures)?;
        text.stress(stress);
        m.velocity(&e["noise"], &text, 0.7)
    };
    assert!(largest_difference(&look(Some((1..3, 1.0)))?, &look(None)?)? < 1e-6);
    assert!(largest_difference(&look(Some((1..3, 3.0)))?, &look(None)?)? > 1e-4);
    Ok(())
}

/// The pictures are there for the first step only.
#[test]
fn goes_without_some_pictures() -> Result<()> {
    let e = data("tiny-klein-expected");
    let mut m = load(data("tiny-klein"), 2)?;
    let (noise, text, pictures) = (&e["noise"], &e["text"], seen(&e));
    let (_, _, h, w) = noise.dims4()?;
    let without = |below, until| Without { prompt: String::new(), pictures: 0, below, until };
    let asked = Asked { edited: &pictures, ..Asked::new(text) };
    let ours = sample_klein(&mut m, noise, asked, Some((Asked::new(text), &without(1.0, 0.5))), None, 2, false, |_, _| true)?.expect("not stopped");
    let t = klein_timesteps(2, h * w);
    m.wake()?;
    let half = (noise + (m.velocity(noise, &m.read(text, &pictures)?, t[0])? * (t[1] - t[0]))?)?;
    let end = (&half + (m.velocity(&half, &m.read(text, &[])?, t[1])? * (t[2] - t[1]))?)?;
    assert!(largest_difference(&ours, &end)? < 1e-5);
    let times = [1.0, 0.95, 0.9, 0.7, 0.0];
    assert_eq!([(1.0, 0.01), (1.0, 0.5), (0.9, 1.0), (0.9, 0.5), (0.1, 1.0)].map(|(below, until)| without(below, until).seen(&times)), [0..1, 0..2, 2..4, 2..3, 2..4]);
    assert!(!without(1.0, 1.0).is_needed());
    Ok(())
}
