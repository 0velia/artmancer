//! Compares with the diffusers library, run by tools/make_qwen21_reference.py and
//! tools/make_qwen21_vae_reference.py.

use std::collections::HashMap;

use candle_core::{Device, Result, Tensor};
use krea2::lora::{self, Family};
use krea2::qwen21::{Edited, Qwen21};
use krea2::qwen21_vae::{comfy_name, Decoder, Encoder};
use krea2::sampling::{qwen21_timesteps, sample_qwen21, Asked, Kept, Pace, Share, Without};

fn data(name: &str) -> HashMap<String, Tensor> {
    let path = format!("{}/tests/data/{name}.safetensors", env!("CARGO_MANIFEST_DIR"));
    candle_core::safetensors::load(path, &Device::Cpu).expect("test data")
}

fn largest_difference(a: &Tensor, b: &Tensor) -> Result<f32> {
    assert_eq!(a.dims(), b.dims());
    (a - b)?.abs()?.flatten_all()?.max(0)?.to_scalar()
}

/// As ComfyUI saves it.
fn together(mut w: HashMap<String, Tensor>) -> Result<HashMap<String, Tensor>> {
    for i in 0..3 {
        let mut part = |p: &str| w.remove(&format!("transformer_blocks.{i}.img_mlp.{p}.weight")).expect("a layer");
        let both = Tensor::cat(&[part("gate_layer"), part("proj")], 0)?;
        w.insert(format!("transformer_blocks.{i}.img_mlp.gate_up.weight"), both);
    }
    Ok(w)
}

#[test]
fn steps_match() -> Result<()> {
    let e = data("tiny-qwen21-expected");
    for (weights, resident) in [(data("tiny-qwen21"), 3), (together(data("tiny-qwen21"))?, 1)] {
        let mut m = Qwen21::load(weights.into(), resident, &Device::Cpu, |_| ())?;
        m.wake()?;
        // Read once for both, as in a picture.
        let text = m.read(&e["text"], &[])?;
        for (t, name) in [(0.9, "early"), (0.25, "late")] {
            let d = largest_difference(&m.velocity(&e["noise"], &text, t)?, &e[name])?;
            println!("{name}: {d:e}");
            assert!(d < 1e-5, "{name}: {d:e} off");
        }
    }
    Ok(())
}

#[test]
fn makes_the_same_picture() -> Result<()> {
    let e = data("tiny-qwen21-vae-expected");
    let official = data("tiny-qwen21-vae");
    let comfy: HashMap<_, _> = official.iter().filter(|(n, _)| !n.contains("time_conv")).map(|(n, t)| (comfy_name(n), t.clone())).collect();
    for name in ["conv2.bias", "decoder.head.0.gamma", "decoder.middle.1.to_qkv.weight", "decoder.upsamples.2.upsamples.0.shortcut.weight"] {
        assert!(comfy.contains_key(name), "{name}");
    }
    for name in ["decoder.upsamples.4.upsamples.2.residual.6.bias", "decoder.upsamples.3.upsamples.3.resample.1.weight", "decoder.upsamples.0.upsamples.1.residual.3.gamma"] {
        assert!(comfy.contains_key(name), "{name}");
    }
    for (weights, strip) in [(official, usize::MAX), (comfy, 700)] {
        let picture = Decoder::load(&mut weights.into(), strip, &Device::Cpu)?.decode(&e["latent"], usize::MAX, 0)?;
        let d = largest_difference(&picture, &e["picture"])?;
        println!("{d:e} off");
        assert!(d < 1e-4, "{d:e} off");
    }
    Ok(())
}

#[test]
fn a_picture_in_bands_is_the_same() -> Result<()> {
    let decoder = Decoder::load(&mut data("tiny-qwen21-vae").into(), usize::MAX, &Device::Cpu)?;
    let latent = Tensor::randn(0f32, 1f32, (1, 64, 40, 3), &Device::Cpu)?;
    let whole = decoder.decode(&latent, usize::MAX, 0)?;
    assert_eq!(whole.dims(), [1, 4, 640, 48]);
    for first in 0..=4 {
        assert!(largest_difference(&decoder.decode(&latent, 1, first)?, &whole)? < 1e-5, "{first}");
    }
    Ok(())
}

/// All steps in one go, by hand and with guidance.
#[test]
fn walks_from_noise_to_picture() -> Result<()> {
    let e = data("tiny-qwen21-expected");
    let mut m = Qwen21::load(data("tiny-qwen21").into(), 1, &Device::Cpu, |_| ())?;
    m.wake()?;
    let (text, other) = (&e["text"], (&e["text"] * 0.5)?);
    let (read, not) = (m.read(text, &[])?, m.read(&other, &[])?);
    let times = krea2::sampling::qwen21_timesteps(3, e["noise"].elem_count() / 64, Pace::Turbo);
    for guidance in [None, Some(2.0)] {
        let mut x = e["noise"].clone();
        for t in times.windows(2) {
            let mut v = m.velocity(&x, &read, t[0])?;
            if let Some(g) = guidance {
                let u = m.velocity(&x, &not, t[0])?;
                v = (&u + ((v - &u)? * g)?)?;
            }
            x = (x + (v * (t[1] - t[0]))?)?;
        }
        let mut told = 0;
        let unwanted = guidance.map(|g| (&other, g));
        let y = sample_qwen21(&mut m, &e["noise"], Asked { unwanted, ..Asked::new(text) }, None, None, 3, Pace::Turbo, false, |_, _| {
            told += 1;
            true
        })?;
        assert!(told >= 3);
        assert!(largest_difference(&y.expect("not stopped"), &x)? < 1e-5);
    }
    Ok(())
}

#[test]
fn a_lora_changes_its_layer() -> Result<()> {
    let path = std::env::temp_dir().join(format!("artmancer-qwen21-lora-{}.safetensors", std::process::id()));
    let mut w = data("tiny-qwen21");
    let name = "transformer_blocks.1.attn.to_q";
    let (rows, columns) = w[&format!("{name}.weight")].dims2()?;
    let [down, up] = [(2, columns), (rows, 2)].map(|s| Tensor::randn(0f32, 0.3f32, s, &Device::Cpu));
    let (down, up) = (down?, up?);
    // Its own layer beside it, since the tiny one has another width than the real one.
    let gate = "transformer_blocks.1.img_mlp.out";
    let (r, c) = w[&format!("{gate}.weight")].dims2()?;
    let zero = |s: (usize, usize)| Tensor::zeros(s, candle_core::DType::F32, &Device::Cpu);
    let file: HashMap<String, Tensor> = HashMap::from([
        (format!("transformer.{name}.lora_A.weight"), down.clone()),
        (format!("transformer.{name}.lora_B.weight"), up.clone()),
        (format!("transformer.{gate}.lora_A.weight"), zero((2, c))?),
        (format!("transformer.{gate}.lora_B.weight"), zero((r, 2))?),
    ]);
    assert_eq!(lora::family_of(file.iter().map(|(n, t)| (n.clone(), t.dims().to_vec()))), Some(Family::Qwen21));
    candle_core::safetensors::save(&file, &path)?;
    let e = data("tiny-qwen21-expected");
    let mut with = Qwen21::load(w.clone().into(), 3, &Device::Cpu, |_| ())?;
    with.add_lora(&lora::open(&path)?, 0.7)?;
    std::fs::remove_file(&path)?;
    let merged = (&w[&format!("{name}.weight")] + (up.matmul(&down)? * 0.7)?)?;
    let changed = largest_difference(&merged, &w[&format!("{name}.weight")])?;
    w.insert(format!("{name}.weight"), merged);
    let mut baked = Qwen21::load(w.into(), 3, &Device::Cpu, |_| ())?;
    let run = |m: &mut Qwen21| {
        m.wake()?;
        let text = m.read(&e["text"], &[])?;
        m.velocity(&e["noise"], &text, 0.9)
    };
    assert!(changed > 0.01 && largest_difference(&run(&mut with)?, &run(&mut baked)?)? < 1e-4);
    Ok(())
}

#[test]
fn a_picture_to_edit_is_seen_the_same() -> Result<()> {
    let e = data("tiny-qwen21-edit-expected");
    let mut m = Qwen21::load(data("tiny-qwen21").into(), 1, &Device::Cpu, |_| ())?;
    m.wake()?;
    let text = m.read(&e["text"], &[Edited { latent: e["edited"].clone(), at: 3 }])?;
    let d = largest_difference(&m.velocity(&e["noise"], &text, 0.7)?, &e["step"])?;
    println!("{d:e} off");
    assert!(d < 1e-5, "{d:e} off");
    // And two of them, with a word between.
    let both = [Edited { latent: e["edited"].clone(), at: 3 }, Edited { latent: e["other"].clone(), at: 14 }];
    let d = largest_difference(&m.velocity(&e["noise"], &m.read(&e["text_two"], &both)?, 0.7)?, &e["step_two"])?;
    println!("{d:e} off");
    assert!(d < 1e-5, "{d:e} off");
    Ok(())
}

#[test]
fn makes_the_same_latent() -> Result<()> {
    let (h, w) = (416, 96);
    let picture: Vec<f32> = (0..4 * h * w).map(|i| (i as f64 * 0.013).sin() as f32).collect();
    let picture = Tensor::from_vec(picture, (1, 4, h, w), &Device::Cpu)?;
    let expected = &data("tiny-qwen21-encoder-expected")["latent"];
    let official = data("tiny-qwen21-encoder");
    let comfy: HashMap<_, _> = official.iter().filter(|(n, _)| !n.contains("time_conv")).map(|(n, t)| (comfy_name(n), t.clone())).collect();
    for name in ["conv1.bias", "encoder.conv1.weight", "encoder.head.2.bias", "encoder.middle.1.to_qkv.weight", "encoder.downsamples.1.downsamples.0.shortcut.weight"] {
        assert!(comfy.contains_key(name), "{name}");
    }
    for name in ["encoder.downsamples.4.downsamples.1.residual.6.bias", "encoder.downsamples.3.downsamples.2.resample.1.weight"] {
        assert!(comfy.contains_key(name), "{name}");
    }
    for (weights, strip, area) in [(official, usize::MAX, usize::MAX), (comfy, 7000, 1)] {
        let latent = Encoder::load(&mut weights.into(), strip, &Device::Cpu)?.encode(&picture, area)?;
        let d = largest_difference(&latent, expected)?;
        println!("{d:e} off");
        assert!(d < 1e-4, "{d:e} off");
    }
    Ok(())
}

#[test]
fn words_that_count_more() -> Result<()> {
    let e = data("tiny-qwen21-expected");
    let mut m = Qwen21::load(data("tiny-qwen21").into(), 1, &Device::Cpu, |_| ())?;
    m.wake()?;
    let look = |part: std::ops::Range<usize>, weight| -> Result<Tensor> {
        let mut text = m.read(&e["text"], &[])?;
        text.stress(part, weight)?;
        m.velocity(&e["noise"], &text, 0.7)
    };
    let plain = m.velocity(&e["noise"], &m.read(&e["text"], &[])?, 0.7)?;
    assert_eq!(largest_difference(&look(1..3, 1.0)?, &plain)?, 0.0);
    assert!(largest_difference(&look(1..3, 3.0)?, &plain)? > 1e-4);
    Ok(())
}

#[test]
fn words_to_stay_away_from() -> Result<()> {
    let e = data("tiny-qwen21-expected");
    let mut m = Qwen21::load(data("tiny-qwen21").into(), 1, &Device::Cpu, |_| ())?;
    m.wake()?;
    let look = |parts: &[(std::ops::Range<usize>, f64)]| -> Result<Tensor> {
        let mut text = m.read(&e["text"], &[])?;
        let other = m.read(&e["text"], &[])?;
        text.avoid(&other, parts)?;
        m.velocity(&e["noise"], &text, 0.7)
    };
    let plain = m.velocity(&e["noise"], &m.read(&e["text"], &[])?, 0.7)?;
    assert_eq!(largest_difference(&look(&[])?, &plain)?, 0.0);
    let (little, much) = (look(&[(1..3, 0.5)])?, look(&[(1..3, 2.0)])?);
    assert!(largest_difference(&little, &plain)? > 1e-4);
    assert!(largest_difference(&much, &little)? > 1e-4);
    // With the opposite of the opposite, the same words simply count twice.
    let mut twice = m.read(&e["text"], &[])?;
    twice.stress(1..3, 2.0)?;
    let d = largest_difference(&look(&[(1..3, -1.0)])?, &m.velocity(&e["noise"], &twice, 0.7)?)?;
    assert!(d < 1e-5, "{d:e} off");
    Ok(())
}

#[test]
fn makes_only_a_part_new() -> Result<()> {
    let e = data("tiny-qwen21-expected");
    let mut m = Qwen21::load(data("tiny-qwen21").into(), 1, &Device::Cpu, |_| ())?;
    m.wake()?;
    let (noise, text) = (&e["noise"], &e["text"]);
    let (_, _, h, w) = noise.dims4()?;
    let latent = (noise * 0.3)?.roll(1, 3)?;
    let mut run = |places: Vec<f32>| {
        let kept = Kept { latent: latent.clone(), places: Tensor::from_vec(places, (1, 1, h, w), &Device::Cpu)?, strength: 1.0 };
        Ok::<_, candle_core::Error>(sample_qwen21(&mut m, noise, Asked::new(text), None, Some(&kept), 3, Pace::Turbo, false, |_, _| true)?.expect("not stopped"))
    };
    // The left half stays.
    let half = w / 2;
    let new = run((0..h * w).map(|i| if i % w < half { 1.0 } else { 0.0 }).collect())?;
    assert_eq!(largest_difference(&new.narrow(3, 0, half)?, &latent.narrow(3, 0, half)?)?, 0.0);
    // The other one is as it is when each step is written out.
    let mut other = Qwen21::load(data("tiny-qwen21").into(), 1, &Device::Cpu, |_| ())?;
    other.wake()?;
    let read = other.read(text, &[])?;
    let mut x = noise.clone();
    for t in qwen21_timesteps(3, h * w, Pace::Turbo).windows(2) {
        let v = other.velocity(&x, &read, t[0])?;
        x = (x + (v * (t[1] - t[0]))?)?;
        let old = ((&latent * (1.0 - t[1]))? + (noise * t[1])?)?;
        x = Tensor::cat(&[old.narrow(3, 0, half)?, x.narrow(3, half, w - half)?], 3)?;
    }
    assert!(largest_difference(&new, &x)? < 1e-5);
    // With nothing to keep, it is a picture like any other.
    let (all, usual) = (run(vec![0.0; h * w])?, sample_qwen21(&mut other, noise, Asked::new(text), None, None, 3, Pace::Turbo, false, |_, _| true)?);
    assert_eq!(largest_difference(&all, &usual.expect("not stopped"))?, 0.0);
    Ok(())
}

/// `VAE=… REFMOD=…`: a RefMod that Nougan's nodes wrote for Qwen Image 2.1 has a picture and
/// what ComfyUI's VAE made of it. Ours should make the same. On the GPU when there is one.
#[test]
#[ignore = "needs real files"]
fn reads_pictures_as_comfyui_does() {
    use candle_core::{DType, Device, Tensor};
    use krea2::{gpu, qwen21_vae, weights::Weights};
    let device = gpu::open().unwrap_or(Device::Cpu);
    let theirs = candle_core::safetensors::load(std::env::var("REFMOD").unwrap(), &Device::Cpu).unwrap();
    let picture = theirs["img_0"].permute((0, 3, 1, 2)).unwrap().to_dtype(DType::F32).unwrap();
    let picture = ((picture * (2.0 / 255.0)).unwrap() - 1.0).unwrap();
    let (_, _, h, w) = picture.dims4().unwrap();
    let picture = Tensor::cat(&[&picture, &Tensor::ones((1, 1, h, w), DType::F32, &Device::Cpu).unwrap()], 1).unwrap();
    let mut vae = Weights::open(&[std::env::var("VAE").unwrap()]).unwrap();
    let ours = qwen21_vae::Encoder::load(&mut vae, 1 << 25, &device).unwrap().encode(&picture.contiguous().unwrap(), 1 << 13).unwrap();
    let ours = qwen21_vae::as_read(&ours).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap();
    let theirs = theirs["lat_0"].flatten_all().unwrap().to_vec1::<f32>().unwrap();
    assert_eq!(ours.len(), theirs.len());
    let off = ours.iter().zip(&theirs).map(|(a, b)| (a - b).powi(2) as f64).sum::<f64>();
    let all = theirs.iter().map(|b| b.powi(2) as f64).sum::<f64>();
    let off = (off / all).sqrt();
    println!("{:?}: {:.4} % apart", device.location(), off * 100.0);
    assert!(off < 0.03);
}

/// Another text from the second step on, written out by hand here.
#[test]
fn goes_without_some_pictures() -> Result<()> {
    let e = data("tiny-qwen21-expected");
    let mut m = Qwen21::load(data("tiny-qwen21").into(), 1, &Device::Cpu, |_| ())?;
    let (noise, text) = (&e["noise"], &e["text"]);
    let other = (text * 0.5)?;
    let (_, _, h, w) = noise.dims4()?;
    let ours = sample_qwen21(&mut m, noise, Asked::new(text), Some((Asked::new(&other), &Without { prompt: String::new(), pictures: 0, share: Share::Until(0.5) })), None, 2, Pace::Turbo, false, |_, _| true)?.expect("not stopped");
    let t = qwen21_timesteps(2, h * w, Pace::Turbo);
    m.wake()?;
    let half = (noise + (m.velocity(noise, &m.read(text, &[])?, t[0])? * (t[1] - t[0]))?)?;
    let end = (&half + (m.velocity(&half, &m.read(&other, &[])?, t[1])? * (t[2] - t[1]))?)?;
    assert!(largest_difference(&ours, &end)? < 1e-5);
    Ok(())
}
