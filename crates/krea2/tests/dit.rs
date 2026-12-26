//! Compares with Krea's own code, run by tools/make_dit_reference.py.

use std::collections::HashMap;

use candle_core::quantized::GgmlDType;
use candle_core::{DType, Device, Result, Tensor};
use krea2::dit::{weighted, Config, Dit, Seen};
use krea2::linear::Change;
use krea2::sampling::Kept;
use krea2::{noise, sampling};

fn data(name: &str) -> HashMap<String, Tensor> {
    let path = format!("{}/tests/data/{name}.safetensors", env!("CARGO_MANIFEST_DIR"));
    candle_core::safetensors::load(path, &Device::Cpu).expect("test data")
}

fn tiny_config(max_scores: usize) -> Config {
    Config {
        features: 128,
        tdim: 32,
        txtdim: 40,
        heads: 4,
        kvheads: 2,
        layers: 2,
        patch: 2,
        channels: 16,
        txtheads: 2,
        txtkvheads: 2,
        theta: 1e3,
        max_scores,
    }
}

fn tiny(max_scores: usize, resident: usize, squeeze: Option<GgmlDType>) -> Result<Dit> {
    let mut dit = Dit::load(tiny_config(max_scores), data("tiny-dit").into(), DType::F32, squeeze, resident, &Device::Cpu, |_| ())?;
    dit.wake()?;
    Ok(dit)
}

fn largest_difference(a: &Tensor, b: &Tensor) -> Result<f32> {
    assert_eq!(a.dims(), b.dims());
    (a - b)?.abs()?.flatten_all()?.max(0)?.to_scalar()
}

fn one_step(dit: &Dit) -> Result<Tensor> {
    let e = data("tiny-dit-expected");
    let img = sampling::patchify(&e["noise"], 2)?;
    dit.velocity(&img, &dit.prepare_text(&e["context"])?, 0.7, (6, 4), &[])
}

#[test]
fn one_step_matches() -> Result<()> {
    let e = data("tiny-dit-expected");
    for (max_scores, resident) in [(usize::MAX, 2), (1000, 0)] {
        let d = largest_difference(&one_step(&tiny(max_scores, resident, None)?)?, &e["step"])?;
        println!("one step: {d:e}");
        assert!(d < 1e-4);
    }
    Ok(())
}

/// Pixaroma's own code, run by tools/make_boost_reference.py.
#[test]
fn a_boosted_prompt_matches() -> Result<()> {
    let expected = data("tiny-boost-expected");
    let context = &data("tiny-dit-expected")["context"];
    let mut dit = tiny(usize::MAX, 2, None)?;
    for strength in ["0.0", "0.05", "0.5", "2.0"] {
        dit.boost = strength.parse().expect("a number");
        let d = largest_difference(&dit.prepare_text(context)?, &expected[&format!("strength {strength}")])?;
        println!("strength {strength}: {d:e}");
        assert!(d < 1e-4);
    }
    Ok(())
}

#[test]
fn eight_steps_match() -> Result<()> {
    let e = data("tiny-dit-expected");
    let (mut seen, mut last) = (Vec::new(), None);
    let out = sampling::sample(&mut tiny(usize::MAX, 2, None)?, &e["noise"], &e["context"], None, 8, sampling::TURBO_MU, true, |i, guess| {
        seen.push(i);
        last = guess.cloned();
        true
    })?.expect("not stopped");
    // What the model has in mind after the last step is the result.
    assert!(largest_difference(&last.expect("a guess"), &out)? < 1e-5);
    let d = largest_difference(&out, &e["latent"])?;
    println!("eight steps: {d:e}");
    assert!(d < 1e-3);
    assert_eq!(seen, (0..=8).collect::<Vec<_>>());
    Ok(())
}

#[test]
fn another_context_for_the_first_steps() -> Result<()> {
    let e = data("tiny-dit-expected");
    let other = (&e["context"] * 0.5)?;
    let run = |context: &Tensor, early| {
        let out = sampling::sample(&mut tiny(usize::MAX, 2, None)?, &e["noise"], context, early, 8, 1.15, false, |_, _| true)?;
        Ok::<_, candle_core::Error>(out.expect("not stopped"))
    };
    let (plain, only_other) = (run(&e["context"], None)?, run(&other, None)?);
    assert_eq!(largest_difference(&run(&e["context"], Some((&other, 0)))?, &plain)?, 0.0);
    assert_eq!(largest_difference(&run(&e["context"], Some((&other, 8)))?, &only_other)?, 0.0);
    let mixed = run(&e["context"], Some((&other, 2)))?;
    assert!(largest_difference(&mixed, &plain)? > 1e-4 && largest_difference(&mixed, &only_other)? > 1e-4);
    Ok(())
}

/// With pictures to edit in front, run by tools/make_dit_edit_reference.py.
#[test]
fn pictures_to_edit_match() -> Result<()> {
    let (e, new) = (data("tiny-dit-edit-expected"), data("tiny-dit-expected"));
    let seen = |i: usize, pull| {
        let latent = &e[&format!("seen.{i}")];
        let (_, _, h, w) = latent.dims4()?;
        Ok::<_, candle_core::Error>(Seen { tokens: sampling::patchify(latent, 2)?, grid: (h / 2, w / 2), pull, stretch: 1.0 })
    };
    for (max_scores, resident) in [(usize::MAX, 2), (1000, 0)] {
        let dit = tiny(max_scores, resident, None)?;
        let (img, text) = (sampling::patchify(&new["noise"], 2)?, dit.prepare_text(&new["context"])?);
        for (name, seen) in [("one", vec![seen(0, 1)?]), ("pulled", vec![seen(0, 1)?, seen(1, 4)?])] {
            let out = sampling::unpatchify(&dit.velocity(&img, &text, 0.7, (6, 4), &seen)?, 2, 12, 8)?;
            let d = largest_difference(&out, &e[name])?;
            println!("{name}: {d:e}");
            assert!(d < 1e-4);
        }
    }
    let seen = [(e["seen.0"].clone(), 2, 1.0), (e["seen.1"].clone(), 1, 1.0)];
    let run = |kept: Option<&Kept>| {
        let out = sampling::sample_edit(&mut tiny(usize::MAX, 2, None)?, &new["noise"], &new["context"], None, &seen, kept, 8, 1.15, false, |_, _| true)?;
        Ok::<_, candle_core::Error>(out.expect("not stopped"))
    };
    let whole = run(None)?;
    let d = largest_difference(&whole, &e["latent"])?;
    println!("eight steps: {d:e}");
    assert!(d < 1e-3);

    // The left half stays.
    let places: Vec<f32> = (0..12 * 8).map(|i| if i % 8 < 4 { 1.0 } else { 0.0 }).collect();
    let kept = Kept { latent: e["seen.0"].clone(), places: Tensor::from_vec(places, (1, 1, 12, 8), &Device::Cpu)?, strength: 1.0 };
    let part = run(Some(&kept))?;
    assert!(largest_difference(&part.narrow(3, 0, 4)?, &e["seen.0"].narrow(3, 0, 4)?)? < 1e-5);
    assert!(largest_difference(&part.narrow(3, 4, 4)?, &e["seen.0"].narrow(3, 4, 4)?)? > 1e-2);
    Ok(())
}

#[test]
fn stops_when_asked() -> Result<()> {
    let e = data("tiny-dit-expected");
    let out = sampling::sample(&mut tiny(usize::MAX, 2, None)?, &e["noise"], &e["context"], None, 8, 1.15, false, |i, _| i < 2)?;
    assert!(out.is_none());
    Ok(())
}

#[test]
fn times_match() -> Result<()> {
    let expected = data("tiny-dit-expected")["times"].to_vec1::<f32>()?;
    let ours = sampling::timesteps(8, sampling::TURBO_MU);
    assert_eq!(ours.len(), expected.len());
    assert!(ours.iter().zip(&expected).all(|(a, b)| (*a as f32 - b).abs() < 1e-6));
    Ok(())
}

#[test]
fn seeds_match_pytorch() -> Result<()> {
    let e = data("tiny-dit-expected");
    let noise42 = Tensor::from_vec(noise::torch_randn(42, 16 * 12 * 8), (1, 16, 12, 8), &Device::Cpu)?;
    assert!(largest_difference(&noise42, &e["noise"])? < 1e-5);
    let odd = Tensor::new(noise::torch_randn((1 << 40) + 9, 1003), &Device::Cpu)?;
    assert!(largest_difference(&odd, &e["randn_1003"])? < 1e-5);
    Ok(())
}

/// Compression changes the result a little; this only guards against a broken path.
#[test]
fn compressed_stays_close() -> Result<()> {
    let e = data("tiny-dit-expected");
    let out = one_step(&tiny(usize::MAX, 0, Some(GgmlDType::Q8_0))?)?;
    let error = (out - &e["step"])?.sqr()?.mean_all()?.sqrt()?.to_scalar::<f32>()?;
    let size = e["step"].sqr()?.mean_all()?.sqrt()?.to_scalar::<f32>()?;
    println!("Q8: {:.2}% off", 100.0 * error / size);
    assert!(error < 0.03 * size);
    Ok(())
}

#[test]
fn lora_beside_the_weight_equals_a_merged_one() -> Result<()> {
    let (rank, alpha, strength) = (4, 2.0, 0.8);
    let name = "blocks.1.attn.wk";
    let down = Tensor::from_vec(noise::torch_randn(1, rank * 128), (rank, 128), &Device::Cpu)?;
    let up = Tensor::from_vec(noise::torch_randn(2, 64 * rank), (64, rank), &Device::Cpu)?;

    let mut beside = tiny(usize::MAX, 2, None)?;
    let before = one_step(&beside)?;
    beside.layer_mut(name).expect("layer").add_lora(&Change::Product { down: down.clone(), up: up.clone() }, strength * alpha / rank as f64)?;
    let beside = one_step(&beside)?;

    let mut weights = data("tiny-dit");
    let key = format!("{name}.weight");
    let merged = (&weights[&key] + (up.matmul(&down)? * (strength * alpha / rank as f64))?)?;
    weights.insert(key, merged);
    let cfg = tiny(usize::MAX, 2, None)?.config().clone();
    let merged = one_step(&Dit::load(cfg, weights.into(), DType::F32, None, 2, &Device::Cpu, |_| ())?)?;

    assert!(largest_difference(&beside, &merged)? < 1e-4);
    assert!(largest_difference(&beside, &before)? > 1e-2);
    Ok(())
}

/// Rows that are used twice are looked at twice as much, wherever the second one is.
#[test]
fn text_can_count_more() -> Result<()> {
    assert_eq!(weighted(5, 1..3, 1.0), [0, 1, 2, 3, 4]);
    assert_eq!(weighted(5, 1..3, 2.0), [0, 1, 1, 2, 2, 3, 4]);
    assert_eq!(weighted(6, 1..5, 1.5), [0, 1, 2, 2, 3, 4, 4, 5]);
    let mut dit = tiny(usize::MAX, 2, None)?;
    let all = data("tiny-dit-expected")["context"].dim(1)?;
    let usual = one_step(&dit)?;
    let mut with = |rows: Vec<u32>| {
        dit.rows = Some(rows);
        one_step(&dit)
    };
    assert!(largest_difference(&with(weighted(all, 0..2, 1.0))?, &usual)? < 1e-5);
    let twice = with(weighted(all, 0..2, 2.0))?;
    assert!(largest_difference(&twice, &usual)? > 1e-3);
    let at_the_end = (0..all as u32).chain([1, 0]).collect();
    assert!(largest_difference(&twice, &with(at_the_end)?)? < 1e-5);
    // All of the text twice, so only the picture gets less.
    assert!(largest_difference(&twice, &with(weighted(all, 0..all, 2.0))?)? > 1e-4);
    Ok(())
}

#[test]
fn words_to_stay_away_from() -> Result<()> {
    let e = data("tiny-dit-expected");
    let mut dit = tiny(usize::MAX, 2, None)?;
    let usual = one_step(&dit)?;
    let mut with = |parts: &[(std::ops::Range<usize>, f64)]| {
        dit.set_against(Some((&e["context"], parts)))?;
        one_step(&dit)
    };
    // The words are there, but nothing looks at them.
    assert!(largest_difference(&with(&[])?, &usual)? < 1e-5);
    let (little, much) = (with(&[(0..2, 0.5)])?, with(&[(0..2, 2.0)])?);
    assert!(largest_difference(&little, &usual)? > 1e-4);
    assert!(largest_difference(&much, &little)? > 1e-4);
    // With the opposite of the opposite, the same words count twice for the picture. They
    // see just what the prompt's own do, if that is all there is.
    let again = with(&[(0..e["context"].dim(1)?, -1.0)])?;
    dit.set_against(None)?;
    assert!(largest_difference(&one_step(&dit)?, &usual)? == 0.0);
    let img = sampling::patchify(&e["noise"], 2)?;
    let grid = (6, 4);
    let double = largest_difference(&again, &usual)?;
    assert!(double > 1e-4);
    // Beside a picture to edit as well.
    let edit = data("tiny-dit-edit-expected");
    let latent = &edit["seen.0"];
    let (_, _, h, w) = latent.dims4()?;
    let seen = [Seen { tokens: sampling::patchify(latent, 2)?, grid: (h / 2, w / 2), pull: 2, stretch: 1.0 }];
    let text = dit.prepare_text(&e["context"])?;
    let plain = dit.velocity(&img, &text, 0.7, grid, &seen)?;
    dit.set_against(Some((&e["context"], &[])))?;
    assert!(largest_difference(&dit.velocity(&img, &text, 0.7, grid, &seen)?, &plain)? < 1e-5);
    Ok(())
}

/// A whole checkpoint as ComfyUI's int8 files are made, prefix and all.
#[test]
fn a_comfyui_int8_file_runs() -> Result<()> {
    let file = format!("{}/tests/data/tiny-dit-int8.safetensors", env!("CARGO_MANIFEST_DIR"));
    let e = data("tiny-dit-expected");
    for squeeze in [None, Some(GgmlDType::Q8_0)] {
        let weights = krea2::weights::Weights::open(&[&file])?;
        let mut dit = Dit::load(tiny_config(usize::MAX), weights, DType::F32, squeeze, 2, &Device::Cpu, |_| ())?;
        dit.wake()?;
        let off = (one_step(&dit)? - &e["step"])?.sqr()?.mean_all()?.sqrt()?.to_scalar::<f32>()?;
        let size = e["step"].sqr()?.mean_all()?.sqrt()?.to_scalar::<f32>()?;
        println!("int8 file, {squeeze:?}: {:.2}% off", 100.0 * off / size);
        assert!(off / size < 0.05);
    }
    Ok(())
}

/// The number type used on the GPU: finds places that mix types.
#[test]
fn half_size_numbers_stay_close() -> Result<()> {
    let e = data("tiny-dit-expected");
    for squeeze in [None, Some(GgmlDType::Q8_0)] {
        let mut dit = Dit::load(tiny_config(usize::MAX), data("tiny-dit").into(), DType::BF16, squeeze, 2, &Device::Cpu, |_| ())?;
        dit.wake()?;
        let off = (one_step(&dit)?.to_dtype(DType::F32)? - &e["step"])?.sqr()?.mean_all()?.sqrt()?.to_scalar::<f32>()?;
        let size = e["step"].sqr()?.mean_all()?.sqrt()?.to_scalar::<f32>()?;
        println!("bf16, {squeeze:?}: {:.2}% off", 100.0 * off / size);
        assert!(off / size < 0.05);
    }
    Ok(())
}

fn random(seed: u64, rows: usize, cols: usize) -> Result<Tensor> {
    let mut v = noise::torch_randn(seed, (rows * cols).max(16));
    v.truncate(rows * cols);
    Tensor::from_vec(v, (rows, cols), &Device::Cpu)
}

/// The same LoRA under the names that different trainers use.
#[test]
fn lora_files_apply_under_every_name() -> Result<()> {
    let model = data("tiny-dit");
    let layers = [
        ("blocks.1.attn.wo", "blocks_1_attn_wo", "transformer_blocks.1.attn.to_out.0"),
        ("blocks.0.mlp.down", "blocks_0_mlp_down", "transformer_blocks.0.ff.down"),
        ("txtfusion.refiner_blocks.1.attn.gate", "txtfusion_refiner_blocks_1_attn_gate", "text_fusion.refiner_blocks.1.attn.to_gate"),
        ("txtfusion.projector", "txtfusion_projector", "text_fusion.projector"),
        ("tproj.1", "tproj_1", "time_mod_proj"),
    ];
    let (mut kohya, mut comfy, mut diffusers, mut merged) = (HashMap::new(), HashMap::new(), HashMap::new(), model.clone());
    for (i, (official, flat, other)) in layers.into_iter().enumerate() {
        let key = format!("{official}.weight");
        let (rows, cols) = model[&key].dims2()?;
        let down = random(10 + i as u64, 2, cols)?;
        let up = (random(20 + i as u64, rows, 2)? * 0.1)?;
        merged.insert(key.clone(), (&model[&key] + (up.matmul(&down)? * (0.7 * 0.5))?)?);
        kohya.insert(format!("lora_unet_{flat}.lora_down.weight"), down.clone());
        kohya.insert(format!("lora_unet_{flat}.lora_up.weight"), up.clone());
        kohya.insert(format!("lora_unet_{flat}.alpha"), Tensor::new(1f32, &Device::Cpu)?);
        // Without an alpha the scale is 1, so halve one side instead.
        let half = (&up * 0.5)?;
        comfy.insert(format!("diffusion_model.{official}.lora_A.weight"), down.clone());
        comfy.insert(format!("diffusion_model.{official}.lora_B.weight"), half.clone());
        diffusers.insert(format!("transformer.{other}.lora_A.weight"), down);
        diffusers.insert(format!("transformer.{other}.lora_B.weight"), half);
    }
    let expected = one_step(&Dit::load(tiny_config(usize::MAX), merged.into(), DType::F32, None, 2, &Device::Cpu, |_| ())?)?;
    let plain = one_step(&tiny(usize::MAX, 2, None)?)?;
    assert!(largest_difference(&expected, &plain)? > 1e-2);
    for file in [kohya, comfy, diffusers] {
        let mut dit = tiny(usize::MAX, 2, None)?;
        dit.add_lora(&krea2::lora::read(file.into())?, 0.7)?;
        let d = largest_difference(&one_step(&dit)?, &expected)?;
        println!("LoRA: {d:e}");
        assert!(d < 1e-4);
        dit.clear_loras();
        assert_eq!(largest_difference(&one_step(&dit)?, &plain)?, 0.0);
    }
    let strange = HashMap::from([("lora_unet_double_blocks_0.lora_down.weight".to_string(), Tensor::new(1f32, &Device::Cpu)?)]);
    assert!(krea2::lora::read(strange.into()).is_err());
    Ok(())
}

/// LoKr as Fizgig writes it, and with its large half as a product.
#[test]
fn lokr_files_equal_a_merged_model() -> Result<()> {
    let name = "blocks.1.mlp.up";
    let key = format!("{name}.weight");
    let model = data("tiny-dit");
    let (rows, cols) = model[&key].dims2()?;
    let (a, b) = (4, 8);
    let (small, left, right) = (random(1, a, b)?, random(2, rows / a, 3)?, (random(3, 3, cols / b)? * 0.05)?);
    let large = left.matmul(&right)?;
    // The Kronecker product, written out.
    let kron = small.reshape((a, 1, b, 1))?.broadcast_mul(&large.reshape((1, rows / a, 1, cols / b))?)?.reshape((rows, cols))?;
    let flat = |part: &str| format!("lora_unet_blocks_1_mlp_up.{part}");
    let one = Tensor::new(1f32, &Device::Cpu)?;
    let whole = HashMap::from([(flat("lokr_w1"), small.clone()), (flat("lokr_w2"), large), (flat("alpha"), one.clone())]);
    let split = HashMap::from([(flat("lokr_w1"), small), (flat("lokr_w2_a"), left), (flat("lokr_w2_b"), right), (flat("alpha"), one)]);
    for (file, scale) in [(whole, 1.0), (split, 1.0 / 3.0)] {
        let mut merged = model.clone();
        merged.insert(key.clone(), (&model[&key] + (&kron * (0.6 * scale))?)?);
        let expected = one_step(&Dit::load(tiny_config(usize::MAX), merged.into(), DType::F32, None, 2, &Device::Cpu, |_| ())?)?;
        let mut dit = tiny(usize::MAX, 2, None)?;
        assert!(largest_difference(&one_step(&dit)?, &expected)? > 1e-2);
        dit.add_lora(&krea2::lora::read(file.into())?, 0.6)?;
        let d = largest_difference(&one_step(&dit)?, &expected)?;
        println!("LoKr: {d:e}");
        assert!(d < 1e-4);
    }
    Ok(())
}
