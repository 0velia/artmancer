//! Compares with ComfyUI's own library, run by tools/make_comfy_files_reference.py.

use candle_core::{DType, Device, Result, Tensor};
use krea2::weights::Weights;

fn path(name: &str) -> String {
    format!("{}/tests/data/{name}.safetensors", env!("CARGO_MANIFEST_DIR"))
}

#[test]
fn compressed_weights_read_the_same() -> Result<()> {
    let expected = candle_core::safetensors::load(path("comfy-expected"), &Device::Cpu)?;
    let (mut new, mut old) = (Weights::open(&[path("comfy-new")])?, Weights::open(&[path("comfy-old")])?);
    for (name, e) in &expected {
        let w = if ["old", "every"].contains(&name.as_str()) { &mut old } else { &mut new };
        let ours = w.take(&format!("{name}.weight"), DType::F32)?;
        let ours: Vec<f32> = ours.flatten_all()?.to_vec1()?;
        let ours: Vec<f32> = ours.iter().map(|v| if v.is_nan() { 7.0 } else { *v }).collect();
        let d = (Tensor::from_vec(ours, e.shape(), &Device::Cpu)? - e)?.abs()?.flatten_all()?.max(0)?.to_scalar::<f32>()?;
        println!("{name}: {d:e}");
        assert!(d < 1e-6, "{name}");
    }
    let (mut long, mut short) = (Weights::open(&[path("comfy-new")])?, Weights::open(&[path("comfy-new")])?);
    for name in ["nvfp4.weight", "mxfp8.weight"] {
        assert_eq!(short.shape(name), Some(vec![160, 480]));
        let long = candle_core::quantized::QTensor::quantize(&long.take(name, DType::F32)?, candle_core::quantized::GgmlDType::Q8_0)?;
        assert_eq!(long.data()?, short.take_q8(name)?.data()?, "{name}");
    }
    assert_eq!((new.unused().count(), old.unused().count()), (0, 0));
    Ok(())
}

/// Straight to Q8 must give what the long way gives.
#[test]
fn straight_to_q8() -> Result<()> {
    use candle_core::quantized::{GgmlDType, QTensor};
    let (wide, rows) = (512, 5);
    let numbers = Tensor::randn(0f32, 0.02, (rows, wide), &Device::Cpu)?;
    let bytes: Vec<i8> = (0..rows * wide).map(|i| ((i * 37) % 255) as u8 as i8).collect();
    let note = |rot: bool| format!(r#"{{"format":"int8_tensorwise","convrot":{rot},"convrot_groupsize":256}}"#).into_bytes();
    let raw = |b: Vec<u8>, t, shape: Vec<usize>| (b, t, shape);
    let le = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let int8: Vec<u8> = bytes.iter().map(|b| *b as u8).collect();
    let mut all = Vec::new();
    for (name, dtype) in [("bf16", DType::BF16), ("f16", DType::F16), ("f32", DType::F32)] {
        let t = numbers.to_dtype(dtype)?;
        let b = match dtype {
            DType::BF16 => t.flatten_all()?.to_vec1::<half::bf16>()?.iter().flat_map(|x| x.to_le_bytes()).collect(),
            DType::F16 => t.flatten_all()?.to_vec1::<half::f16>()?.iter().flat_map(|x| x.to_le_bytes()).collect(),
            _ => le(&t.flatten_all()?.to_vec1()?),
        };
        let kind = match dtype {
            DType::BF16 => safetensors::Dtype::BF16,
            DType::F16 => safetensors::Dtype::F16,
            _ => safetensors::Dtype::F32,
        };
        all.push((format!("{name}.weight"), raw(b, kind, vec![rows, wide])));
    }
    for (name, scale, rot) in [("int8", vec![0.0031f32], false), ("rows", vec![0.001, 0.002, 1e-6, 0.004, 0.005], false), ("rot", vec![0.0031], true)] {
        all.push((format!("{name}.weight"), raw(int8.clone(), safetensors::Dtype::I8, vec![rows, wide])));
        all.push((format!("{name}.weight_scale"), raw(le(&scale), safetensors::Dtype::F32, vec![scale.len()])));
        let n = note(rot);
        all.push((format!("{name}.comfy_quant"), raw(n.clone(), safetensors::Dtype::U8, vec![n.len()])));
    }
    let views: Vec<_> = all.iter().map(|(n, (b, t, s))| (n.clone(), safetensors::tensor::TensorView::new(*t, s.clone(), b).unwrap())).collect();
    let file = std::env::temp_dir().join(format!("straight-to-q8-{}.safetensors", std::process::id()));
    std::fs::write(&file, safetensors::serialize(views, None).unwrap())?;
    let (mut a, mut b) = (Weights::open(&[&file])?, Weights::open(&[&file])?);
    for name in ["bf16", "f16", "f32", "int8", "rows", "rot"] {
        let name = format!("{name}.weight");
        let whole = a.take(&name, DType::F32)?;
        let (long, short) = (QTensor::quantize(&whole, GgmlDType::Q8_0)?, b.take_q8(&name)?);
        if ["int8.weight", "rows.weight"].contains(&name.as_str()) {
            // These keep their own bytes, so they are closer to the file.
            let off = |q: &QTensor| (q.dequantize(&Device::Cpu)? - &whole)?.abs()?.sum_all()?.to_scalar::<f32>();
            let (short, long) = (off(&short)?, off(&long)?);
            println!("{name}: {short} off, the long way {long}");
            assert!(short <= long * 1.01);
        } else {
            assert_eq!(long.data()?, short.data()?, "{name}");
        }
    }
    drop((a, b));
    std::fs::remove_file(&file)?;
    Ok(())
}

/// The list of compressed layers may leave out what all names start with, or be missing
/// from a file whose name tells.
#[test]
fn finds_out_how_a_file_is_compressed() -> Result<()> {
    let numbers: Vec<u8> = (0..512u32).map(|i| (i * 37 % 255) as u8).collect();
    let scale = 0.01f32.to_le_bytes();
    let how = r#"{"format":"int8_tensorwise","convrot":true}"#;
    let list = |name: &str| Some(std::collections::HashMap::from([("_quantization_metadata".to_string(), format!(r#"{{"layers":{{"{name}":{how}}}}}"#))]));
    let read = |file: &str, list| -> Result<Vec<f32>> {
        let view = |kind, shape, data| safetensors::tensor::TensorView::new(kind, shape, data).unwrap();
        let all = [
            ("model.diffusion_model.a.weight", view(safetensors::Dtype::I8, vec![2, 256], &numbers[..])),
            ("model.diffusion_model.a.weight_scale", view(safetensors::Dtype::F32, vec![], &scale[..])),
        ];
        let path = std::env::temp_dir().join(format!("{}-{file}.safetensors", std::process::id()));
        std::fs::write(&path, safetensors::serialize(all, list).unwrap())?;
        let numbers = Weights::open(&[&path]).and_then(|mut w| w.take("a.weight", DType::F32)?.flatten_all()?.to_vec1());
        std::fs::remove_file(&path)?;
        numbers
    };
    let usual = read("usual", list("model.diffusion_model.a"))?;
    assert_eq!(read("short", list("a"))?, usual);
    assert_eq!(read("moss_Int8_ConvRot", None)?, usual);
    assert!(read("unknown", None).is_err());
    Ok(())
}

/// Bytes times bytes, the way ComfyUI's library does it.
#[test]
fn int8_layers_give_the_same() -> Result<()> {
    use candle_core::Module;
    use krea2::linear::Linear;
    let expected = candle_core::safetensors::load(path("comfy-int8-layers"), &Device::Cpu)?;
    let mut file = Weights::open(&[path("comfy-new")])?;
    let x = expected["x"].unsqueeze(0)?;
    for name in ["one", "rows", "turned"] {
        let w = file.take_int8(&format!("{name}.weight"))?.expect("an int8 weight");
        assert_eq!(w.turned, name == "turned");
        let y = Linear::int8(w).forward(&x)?.squeeze(0)?.to_dtype(DType::F32)?;
        let size = |t: &Tensor| t.sqr()?.mean_all()?.sqrt()?.to_scalar::<f32>();
        let off = size(&(&y - &expected[name])?)? / size(&expected[name])?;
        println!("{name}: {:.3}% off", off * 100.0);
        assert!(off < 0.003, "{name}"); // what bf16 leaves of the result
    }
    assert!(file.take_int8("fp8.weight")?.is_none());
    assert!(file.take_int8("missing.weight")?.is_none() && file.has("fp8.weight"));
    Ok(())
}
