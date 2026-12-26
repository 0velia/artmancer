//! Compares with the official code, run by tools/make_moss_reference.py.

use std::collections::HashMap;

use candle_core::{Device, Result, Tensor};
use krea2::moss::Moss;

fn data(name: &str) -> HashMap<String, Tensor> {
    let path = format!("{}/tests/data/{name}.safetensors", env!("CARGO_MANIFEST_DIR"));
    candle_core::safetensors::load(path, &Device::Cpu).expect("test data")
}

fn largest_difference(a: &Tensor, b: &Tensor) -> Result<f32> {
    assert_eq!(a.dims(), b.dims());
    (a - b)?.abs()?.flatten_all()?.max(0)?.to_scalar()
}

/// As in the files that have one matrix for queries, keys and values.
fn together(mut w: HashMap<String, Tensor>) -> Result<HashMap<String, Tensor>> {
    for i in 0..3 {
        let mut part = |p: &str| w.remove(&format!("layers.{i}.proj.{p}.weight")).expect("a layer");
        let all = Tensor::cat(&[part("q"), part("k"), part("v")], 0)?;
        w.insert(format!("layers.{i}.proj.qkv.weight"), all);
    }
    Ok(w)
}

/// A LoRA beside the weights gives what the changed weights give, however the model
/// file and the LoRA divide queries, keys and values.
#[test]
fn loras_change_the_weights() -> Result<()> {
    let (e, model) = (data("tiny-moss-expected"), data("tiny-moss"));
    let step = |m: &Moss| m.velocity(&e["noise"], &e["text"], None, None, 0.7, None);
    let random = |rows: usize, cols: usize| Tensor::randn(0f32, 1f32, (rows, cols), &Device::Cpu);
    let (mut apart, mut joined, mut merged) = (HashMap::new(), HashMap::new(), model.clone());
    let mut change = |names: &[&str]| -> Result<()> {
        let weights: Vec<Tensor> = names.iter().map(|n| model[&format!("{n}.weight")].clone()).collect();
        let down = random(2, weights[0].dim(1)?)?;
        let mut ups = Vec::new();
        for (name, w) in names.iter().zip(&weights) {
            let up = (random(w.dim(0)?, 2)? * 0.1)?;
            merged.insert(format!("{name}.weight"), (w + (up.matmul(&down)? * 0.7)?)?);
            apart.insert(format!("diffusion_model.{name}.lora_A.weight"), down.clone());
            apart.insert(format!("diffusion_model.{name}.lora_B.weight"), up.clone());
            ups.push(up);
        }
        let name = if names.len() == 3 { names[0].replace("proj.q", "proj.qkv") } else { names[0].to_string() };
        let flat = format!("lora_unet_{}", name.replace('.', "_"));
        joined.insert(format!("{flat}.lora_down.weight"), down);
        joined.insert(format!("{flat}.lora_up.weight"), Tensor::cat(&ups, 0)?);
        joined.insert(format!("{flat}.alpha"), Tensor::new(2f32, &Device::Cpu)?);
        Ok(())
    };
    change(&["layers.1.proj.q", "layers.1.proj.k", "layers.1.proj.v"])?;
    for name in ["layers.0.proj.o", "layers.2.proj.ffn_up_gate", "layers.2.proj.ffn_down", "text_embedder.blocks.1.qkv", "text_embedder.blocks.0.ffn_gate"] {
        change(&[name])?;
    }
    for name in ["video_embedder", "text_embedder.proj", "time_embedding.2", "shared_block_modulation", "video_head_modulation", "final_linear_video"] {
        change(&[name])?;
    }
    let load = |w: HashMap<String, Tensor>| Moss::load(w.into(), 2, &Device::Cpu, |_| ());
    let (plain, expected) = (step(&load(model.clone())?)?, step(&load(merged)?)?);
    assert!(largest_difference(&plain, &expected)? > 1e-2);
    for weights in [model.clone(), together(model.clone())?] {
        for file in [&apart, &joined] {
            let mut m = load(weights.clone())?;
            m.add_lora(&krea2::lora::read(file.clone().into())?, 0.7)?;
            m.wake()?;
            let d = largest_difference(&step(&m)?, &expected)?;
            println!("LoRA: {d:e}");
            assert!(d < 1e-4, "{d:e} off");
            m.clear_loras();
            assert!(largest_difference(&step(&m)?, &plain)? < 1e-5);
        }
    }
    Ok(())
}

/// The whole way from noise, written out by hand here.
#[test]
fn steers_away_from_the_unwanted() -> Result<()> {
    let e = data("tiny-moss-expected");
    let mut m = Moss::load(data("tiny-moss").into(), 3, &Device::Cpu, |_| ())?;
    let other = (&e["text"] * 0.5)?;
    let times = krea2::sampling::moss_timesteps(3);
    let mut x = e["noise"].clone();
    for t in times.windows(2) {
        let (yes, no) = (m.velocity(&x, &e["text"], None, None, t[0], None)?, m.velocity(&x, &other, None, None, t[0], Some(22))?);
        x = (&x + ((&no + ((yes - &no)? * 3.0)?)? * (t[1] - t[0]))?)?;
    }
    let mut seen = Vec::new();
    let ours = krea2::sampling::sample_moss(&mut m, &e["noise"], &e["text"], None, None, Some((&other, 3.0)), None, 3, true, |n, _| {
        seen.push(n);
        true
    })?;
    assert_eq!(seen, [0, 1, 2, 3]);
    assert!(largest_difference(&ours.expect("not stopped"), &x)? < 1e-4);
    Ok(())
}

#[test]
fn one_step_matches() -> Result<()> {
    let e = data("tiny-moss-expected");
    for (weights, resident) in [(data("tiny-moss"), 3), (together(data("tiny-moss"))?, 1)] {
        let mut m = Moss::load(weights.into(), resident, &Device::Cpu, |_| ())?;
        m.wake()?;
        for (skip, name) in [(None, "step"), (Some(1), "skipped")] {
            let d = largest_difference(&m.velocity(&e["noise"], &e["text"], None, None, 0.7, skip)?, &e[name])?;
            println!("{name}: {d:e}");
            assert!(d < 1e-5, "{name}: {d:e} off");
        }
    }
    Ok(())
}

#[test]
fn words_that_count_more() -> Result<()> {
    let e = data("tiny-moss-expected");
    let mut m = Moss::load(data("tiny-moss").into(), 1, &Device::Cpu, |_| ())?;
    m.wake()?;
    let look = |stress| m.velocity(&e["noise"], &e["text"], stress, None, 0.7, None);
    assert!(largest_difference(&look(Some(&(1..3, 1.0)))?, &look(None)?)? < 1e-6);
    assert!(largest_difference(&look(Some(&(1..3, 3.0)))?, &look(None)?)? > 1e-4);
    Ok(())
}

#[test]
fn words_to_stay_away_from() -> Result<()> {
    let e = data("tiny-moss-expected");
    let mut m = Moss::load(data("tiny-moss").into(), 1, &Device::Cpu, |_| ())?;
    m.wake()?;
    let look = |other: &Tensor, weight| m.velocity(&e["noise"], &e["text"], None, Some((other, &[(1..3, weight)])), 0.7, None);
    let other = (&e["text"] * 0.5)?;
    let some = look(&other, 1.0)?;
    assert_eq!(some.dims(), e["noise"].dims());
    assert!(largest_difference(&look(&other, 3.0)?, &some)? > 1e-4);
    assert!(largest_difference(&look(&e["text"], 1.0)?, &some)? > 1e-5);
    Ok(())
}
