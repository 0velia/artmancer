use std::sync::OnceLock;

use candle_core::{DType, Device, Result, Tensor, D};

use crate::laps::note;

/// Attention without a mask.
///
/// q: (batch, heads, length, dim). k and v may have fewer heads, shared by
/// several query heads.
pub fn attention(q: &Tensor, k: &Tensor, v: &Tensor, max_scores: usize) -> Result<Tensor> {
    let fits = q.dtype() == DType::BF16 && q.dim(3)? == flash::HEAD;
    if fits && flash_works(q.device()) {
        return flashed(q, k, v);
    }
    in_slices(q, k, v, max_scores)
}

fn flashed(q: &Tensor, k: &Tensor, v: &Tensor) -> Result<Tensor> {
    // It wants the length before the heads.
    let y = flash::attention(&q.transpose(1, 2)?, &k.transpose(1, 2)?, &v.transpose(1, 2)?)?;
    y.flatten_from(2)
}

/// Whether flash attention gives the right numbers on this computer. Tried once,
/// because its kernel cannot say when something went wrong.
fn flash_works(device: &Device) -> bool {
    static WORKS: OnceLock<bool> = OnceLock::new();
    if !device.is_cuda() {
        return false;
    }
    *WORKS.get_or_init(|| {
        let difference = || -> Result<f32> {
            // Sizes that fill no block of the kernel evenly, with shared heads.
            let random = |heads, len| Tensor::randn(0f32, 1f32, (1, heads, len, flash::HEAD), device)?.to_dtype(DType::BF16);
            let (q, k, v) = (random(8, 333)?, random(2, 277)?, random(2, 277)?);
            let (a, b) = (flashed(&q, &k, &v)?.to_dtype(DType::F32)?, in_slices(&q, &k, &v, 1 << 28)?.to_dtype(DType::F32)?);
            let size = |t: &Tensor| t.sqr()?.mean_all()?.sqrt()?.to_scalar::<f32>();
            Ok(size(&(&a - &b)?)? / size(&b)?)
        };
        let result = difference();
        note(match &result {
            Ok(d) => format!("flash attention: {:.2}% off the plain one", d * 100.0),
            Err(e) => format!("flash attention does not work here: {e}"),
        });
        // Anything that is not a small number, NaN too, means no.
        result.is_ok_and(|d| d < 0.03)
    })
}

/// A slice of the queries at a time. A 2K picture has over 16,000 tokens: the full
/// score table would need about 50 GB.
fn in_slices(q: &Tensor, k: &Tensor, v: &Tensor, max_scores: usize) -> Result<Tensor> {
    let (b, heads, len, dim) = q.dims4()?;
    let (_, kv_heads, kv_len, _) = k.dims4()?;
    let share = heads / kv_heads;
    let repeat = |t: &Tensor| -> Result<Tensor> {
        if share == 1 {
            return t.contiguous();
        }
        t.unsqueeze(2)?.expand((b, kv_heads, share, kv_len, dim))?.reshape((b, heads, kv_len, dim))
    };
    // Scaled first, so that half precision keeps its range.
    let q = (q * (dim as f64).powf(-0.5))?;
    let kt = repeat(k)?.transpose(2, 3)?.contiguous()?;
    let v = repeat(v)?;
    let rows = (max_scores / (b * heads * kv_len)).clamp(1, len);
    let mut parts = Vec::with_capacity(len.div_ceil(rows));
    for start in (0..len).step_by(rows) {
        let scores = q.narrow(2, start, rows.min(len - start))?.contiguous()?.matmul(&kt)?;
        parts.push(softmax_rows(&scores, None)?.matmul(&v)?);
    }
    Tensor::cat(&parts, 2)?.transpose(1, 2)?.reshape((b, len, heads * dim))
}

/// Softmax in f32 over the last axis, given back in the type of `scores`.
pub fn softmax_rows(scores: &Tensor, mask: Option<&Tensor>) -> Result<Tensor> {
    let mut s = scores.to_dtype(DType::F32)?;
    if let Some(mask) = mask {
        s = s.broadcast_add(mask)?;
    }
    candle_nn::ops::softmax(&s, D::Minus1)?.to_dtype(scores.dtype())
}
