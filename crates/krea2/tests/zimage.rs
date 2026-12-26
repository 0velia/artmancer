//! Compares with the diffusers library, run by tools/make_zimage_reference.py.

use std::collections::HashMap;

use candle_core::{DType, Device, Result, Tensor};
use krea2::flux2_vae::{comfy_name, Decoder, Encoder};
use krea2::text::{Config, TextEncoder};
use krea2::zimage::ZImage;

fn data(name: &str) -> HashMap<String, Tensor> {
    let path = format!("{}/tests/data/{name}.safetensors", env!("CARGO_MANIFEST_DIR"));
    candle_core::safetensors::load(path, &Device::Cpu).expect("test data")
}

fn largest_difference(a: &Tensor, b: &Tensor) -> Result<f32> {
    assert_eq!(a.dims(), b.dims());
    (a - b)?.abs()?.flatten_all()?.max(0)?.to_scalar()
}

/// With the names in ComfyUI's file, which has one matrix for queries, keys and values.
fn comfy(w: HashMap<String, Tensor>) -> Result<HashMap<String, Tensor>> {
    let mut new = HashMap::new();
    for (name, t) in &w {
        if let Some(at) = name.strip_suffix("to_q.weight") {
            let all = Tensor::cat(&[t, &w[&format!("{at}to_k.weight")], &w[&format!("{at}to_v.weight")]], 0)?;
            new.insert(format!("{at}qkv.weight"), all);
        } else if !name.contains(".to_k.") && !name.contains(".to_v.") {
            let changes = [("all_x_embedder.2-1", "x_embedder"), ("all_final_layer.2-1", "final_layer"), ("norm_q", "q_norm"), ("norm_k", "k_norm"), ("to_out.0", "out")];
            new.insert(changes.iter().fold(name.clone(), |n, (a, b)| n.replace(a, b)), t.clone());
        }
    }
    new.insert("norm_final.weight".into(), Tensor::zeros(64, DType::F32, &Device::Cpu)?);
    Ok(new)
}

fn load(w: HashMap<String, Tensor>, resident: usize) -> Result<ZImage> {
    ZImage::load(w.into(), resident, &Device::Cpu, |_| ())
}

fn step(m: &ZImage, e: &HashMap<String, Tensor>, name: &str) -> Result<Tensor> {
    m.velocity(&e[&format!("{name}.noise")], &m.read(&e[&format!("{name}.text")])?, 0.7)
}

#[test]
fn one_step_matches() -> Result<()> {
    let e = data("tiny-zimage-expected");
    for (weights, resident) in [(data("tiny-zimage"), 3), (comfy(data("tiny-zimage"))?, 1)] {
        let mut m = load(weights, resident)?;
        m.wake()?;
        for name in ["filled", "full"] {
            let d = largest_difference(&step(&m, &e, name)?, &e[&format!("{name}.step")])?;
            println!("{name}: {d:e}");
            assert!(d < 1e-5, "{name}: {d:e} off");
        }
    }
    Ok(())
}

#[test]
fn takes_the_same_times() -> Result<()> {
    let theirs = data("tiny-zimage-expected")["times"].to_vec1::<f32>()?;
    let ours = krea2::sampling::timesteps(8, 3f64.ln());
    assert_eq!(ours.len(), theirs.len());
    assert!(ours.iter().zip(&theirs).all(|(a, b)| (*a as f32 - b).abs() < 1e-6), "{ours:?} {theirs:?}");
    Ok(())
}

/// The whole way from noise, written out by hand here.
#[test]
fn steers_away_from_the_unwanted() -> Result<()> {
    let e = data("tiny-zimage-expected");
    let mut m = load(data("tiny-zimage"), 3)?;
    let (noise, text) = (&e["filled.noise"], &e["filled.text"]);
    let other = (text * 0.5)?;
    let (yes, no) = (m.read(text)?, m.read(&other)?);
    let mut x = noise.clone();
    for t in krea2::sampling::timesteps(3, 3f64.ln()).windows(2) {
        let (yes, no) = (m.velocity(&x, &yes, t[0])?, m.velocity(&x, &no, t[0])?);
        x = (&x + ((&no + ((yes - &no)? * 4.0)?)? * (t[1] - t[0]))?)?;
    }
    let ours = krea2::sampling::sample_zimage(&mut m, noise, text, None, None, None, Some((&other, 4.0)), None, 3, true, |_, _| true)?;
    assert!(largest_difference(&ours.expect("not stopped"), &x)? < 1e-4);
    // Another text for the first step.
    let times = krea2::sampling::timesteps(2, 3f64.ln());
    let half = (noise + (m.velocity(noise, &no, times[0])? * (times[1] - times[0]))?)?;
    let end = (&half + (m.velocity(&half, &yes, times[1])? * (times[2] - times[1]))?)?;
    // From an older picture, less changes the lower the strength is.
    let old = (&other.mean_all()?.broadcast_as(noise.shape())? + 0.5)?;
    let mut far = Vec::new();
    for strength in [0.1, 0.5, 1.0] {
        let kept = krea2::sampling::Kept { latent: old.clone(), places: Tensor::zeros(noise.shape(), noise.dtype(), &Device::Cpu)?, strength };
        let new = krea2::sampling::sample_zimage(&mut m, noise, text, None, None, None, None, Some(&kept), 3, true, |_, _| true)?.expect("not stopped");
        far.push((new - &old)?.sqr()?.mean_all()?.to_scalar::<f32>()?);
    }
    assert!(far[0] < far[1] * 0.5 && far[1] < far[2], "{far:?}");
    let ours = krea2::sampling::sample_zimage(&mut m, noise, text, None, None, Some((&other, 1)), None, None, 2, true, |_, _| true)?;
    assert!(largest_difference(&ours.expect("not stopped"), &end)? < 1e-4);
    Ok(())
}

/// A LoRA beside the weights gives what the changed weights give, however the model
/// file and the LoRA name the layers.
#[test]
fn loras_change_the_weights() -> Result<()> {
    let (e, model) = (data("tiny-zimage-expected"), data("tiny-zimage"));
    let random = |rows: usize, cols: usize| Tensor::randn(0f32, 1f32, (rows, cols), &Device::Cpu);
    let (mut official, mut flat, mut merged) = (HashMap::new(), HashMap::new(), model.clone());
    let mut change = |names: &[&str], short: &str| -> Result<()> {
        let weights: Vec<Tensor> = names.iter().map(|n| model[&format!("{n}.weight")].clone()).collect();
        let down = random(2, weights[0].dim(1)?)?;
        let mut ups = Vec::new();
        for (name, w) in names.iter().zip(&weights) {
            let up = (random(w.dim(0)?, 2)? * 0.1)?;
            merged.insert(format!("{name}.weight"), (w + (up.matmul(&down)? * 0.7)?)?);
            official.insert(format!("transformer.{name}.lora_A.weight"), down.clone());
            official.insert(format!("transformer.{name}.lora_B.weight"), up.clone());
            ups.push(up);
        }
        let short = format!("lora_unet_{}", short.replace('.', "_"));
        flat.insert(format!("{short}.lora_down.weight"), down);
        flat.insert(format!("{short}.lora_up.weight"), Tensor::cat(&ups, 0)?);
        flat.insert(format!("{short}.alpha"), Tensor::new(2f32, &Device::Cpu)?);
        Ok(())
    };
    change(&["layers.1.attention.to_q", "layers.1.attention.to_k", "layers.1.attention.to_v"], "layers.1.attention.qkv")?;
    change(&["layers.0.attention.to_out.0"], "layers.0.attention.out")?;
    for name in ["layers.0.attention.to_k", "layers.2.feed_forward.w1", "layers.2.feed_forward.w3", "noise_refiner.1.feed_forward.w2", "context_refiner.0.attention.to_v"] {
        change(&[name], name)?;
    }
    for name in ["layers.2.adaLN_modulation.0", "cap_embedder.1", "t_embedder.mlp.2"] {
        change(&[name], name)?;
    }
    change(&["all_x_embedder.2-1"], "x_embedder")?;
    change(&["all_final_layer.2-1.linear"], "final_layer.linear")?;
    change(&["all_final_layer.2-1.adaLN_modulation.1"], "final_layer.adaLN_modulation.1")?;
    let (plain, expected) = (step(&load(model.clone(), 2)?, &e, "filled")?, step(&load(merged, 2)?, &e, "filled")?);
    assert!(largest_difference(&plain, &expected)? > 1e-2);
    for weights in [model.clone(), comfy(model.clone())?] {
        for file in [&official, &flat] {
            let mut m = load(weights.clone(), 2)?;
            m.add_lora(&krea2::lora::read(file.clone().into())?, 0.7)?;
            m.wake()?;
            let d = largest_difference(&step(&m, &e, "filled")?, &expected)?;
            println!("LoRA: {d:e}");
            assert!(d < 1e-4, "{d:e} off");
            m.clear_loras();
            assert!(largest_difference(&step(&m, &e, "filled")?, &plain)? < 1e-5);
        }
    }
    Ok(())
}

#[test]
fn reads_the_same() -> Result<()> {
    let e = data("tiny-qwen3-expected");
    let cfg = Config { layers: 4, hidden: 48, heads: 4, kv_heads: 2, head_dim: 16, select: vec![3], max_scores: 500, ..Config::qwen3_4b() };
    let reader = TextEncoder::load(cfg, &mut data("tiny-qwen3").into(), DType::F32, &Device::Cpu)?;
    let ids: Vec<u32> = e["ids"].to_vec1::<i32>()?.into_iter().map(|i| i as u32).collect();
    let d = largest_difference(&reader.encode(&ids)?.squeeze(2)?, &e["read"])?;
    println!("{d:e} off");
    assert!(d < 1e-5, "{d:e} off");
    Ok(())
}

#[test]
fn reads_a_picture_the_same() -> Result<()> {
    let e = data("tiny-flux1-encoder-expected");
    let official = data("tiny-flux1-encoder");
    let comfy: HashMap<_, _> = official.iter().map(|(n, t)| (comfy_name(n, 4), t.clone())).collect();
    for (weights, strip) in [(official, usize::MAX), (comfy, 700)] {
        let latent = Encoder::load(&mut weights.into(), strip, &Device::Cpu)?.encode(&e["seen"])?;
        let d = largest_difference(&latent, &e["read"])?;
        println!("{d:e} off");
        assert!(d < 1e-5, "{d:e} off");
    }
    Ok(())
}

#[test]
fn makes_the_same_picture() -> Result<()> {
    let e = data("tiny-flux1-vae-expected");
    let official = data("tiny-flux1-vae");
    let comfy: HashMap<_, _> = official.iter().map(|(n, t)| (comfy_name(n, 4), t.clone())).collect();
    for (weights, strip) in [(official, usize::MAX), (comfy, 700)] {
        let picture = Decoder::load(&mut weights.into(), strip, &Device::Cpu)?.decode(&e["latent"])?;
        let d = largest_difference(&picture, &e["picture"].clamp(-1f32, 1f32)?)?;
        println!("{d:e} off");
        assert!(d < 1e-5, "{d:e} off");
    }
    Ok(())
}

#[test]
fn words_that_count_more() -> Result<()> {
    let e = data("tiny-zimage-expected");
    let mut m = load(data("tiny-zimage"), 1)?;
    m.wake()?;
    let look = |stress| {
        let mut text = m.read(&e["filled.text"])?;
        text.stress(stress);
        m.velocity(&e["filled.noise"], &text, 0.7)
    };
    assert!(largest_difference(&look(Some((1..3, 1.0)))?, &look(None)?)? < 1e-6);
    assert!(largest_difference(&look(Some((1..3, 3.0)))?, &look(None)?)? > 1e-4);
    Ok(())
}

#[test]
fn words_to_stay_away_from() -> Result<()> {
    let e = data("tiny-zimage-expected");
    let mut m = load(data("tiny-zimage"), 1)?;
    m.wake()?;
    let look = |other: &Tensor, weight| {
        let mut text = m.read(&e["filled.text"])?;
        text.avoid(&m.read(other)?, &[(1..3, weight)]);
        m.velocity(&e["filled.noise"], &text, 0.7)
    };
    let other = e["filled.text"].sqr()?;
    let some = look(&other, 1.0)?;
    assert_eq!(some.dims(), e["filled.noise"].dims());
    assert!(largest_difference(&look(&other, 3.0)?, &some)? > 1e-4);
    assert!(largest_difference(&look(&e["filled.text"], 1.0)?, &some)? > 1e-5);
    Ok(())
}
