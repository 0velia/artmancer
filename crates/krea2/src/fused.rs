//! What the image models calculate between their matrices. Step by step it writes tables
//! in f32 to the card, many times the size of the result; an NVIDIA card does each in
//! one pass where that gives the right numbers.

use std::sync::OnceLock;
use std::time::Instant;

use candle_core::{DType, Device, Result, Tensor, D};

use crate::laps::note;

/// Whether the quick versions can take `x`.
fn quick(x: &Tensor) -> bool {
    x.dtype() == DType::BF16 && x.is_contiguous() && works(x.device())
}

/// Every row over its root mean square, times `gain`, and with `(scale, shift)` then
/// times one plus the scale, plus the shift.
pub fn norm(x: &Tensor, gain: &Tensor, eps: f64, adjust: Option<(&Tensor, &Tensor)>) -> Result<Tensor> {
    if quick(x) {
        return quick_norm(x, gain, eps, adjust);
    }
    plain_norm(x, gain, eps, adjust)
}

fn quick_norm(x: &Tensor, gain: &Tensor, eps: f64, adjust: Option<(&Tensor, &Tensor)>) -> Result<Tensor> {
    let gain = gain.flatten_all()?;
    let (gain, shift) = match adjust {
        None => (gain.clone(), gain.zeros_like()?),
        Some((scale, shift)) => {
            let [scale, shift] = [scale, shift].map(|t| t.flatten_all()?.to_dtype(DType::F32));
            ((gain * (scale? + 1.0)?)?, shift?)
        }
    };
    flash::fused::norm(x, &Tensor::stack(&[gain, shift], 0)?, false, eps as f32)
}

fn plain_norm(x: &Tensor, gain: &Tensor, eps: f64, adjust: Option<(&Tensor, &Tensor)>) -> Result<Tensor> {
    let t = x.to_dtype(DType::F32)?;
    let rms = (t.sqr()?.mean_keepdim(D::Minus1)? + eps)?.sqrt()?;
    let y = t.broadcast_div(&rms)?.broadcast_mul(gain)?.to_dtype(x.dtype())?;
    match adjust {
        None => Ok(y),
        Some((scale, shift)) => y.broadcast_mul(&(scale + 1.0)?)?.broadcast_add(shift),
    }
}

/// Every row to a mean of 0 and a size of 1, times one plus `scale`.
pub fn centred_norm(x: &Tensor, eps: f64, scale: &Tensor) -> Result<Tensor> {
    if quick(x) { quick_centred_norm(x, eps, scale, None) } else { plain_centred_norm(x, eps, scale) }
}

/// The same, plus `shift`.
pub fn moved_norm(x: &Tensor, eps: f64, scale: &Tensor, shift: &Tensor) -> Result<Tensor> {
    if quick(x) { quick_centred_norm(x, eps, scale, Some(shift)) } else { plain_centred_norm(x, eps, scale)?.broadcast_add(shift) }
}

fn quick_centred_norm(x: &Tensor, eps: f64, scale: &Tensor, shift: Option<&Tensor>) -> Result<Tensor> {
    let row = |t: &Tensor| t.flatten_all()?.to_dtype(DType::F32);
    let gain = (row(scale)? + 1.0)?;
    let shift = shift.map_or_else(|| gain.zeros_like(), row)?;
    flash::fused::norm(x, &Tensor::stack(&[&gain, &shift], 0)?, true, eps as f32)
}

fn plain_centred_norm(x: &Tensor, eps: f64, scale: &Tensor) -> Result<Tensor> {
    let t = x.to_dtype(DType::F32)?;
    let t = t.broadcast_sub(&t.mean_keepdim(D::Minus1)?)?;
    let size = (t.sqr()?.mean_keepdim(D::Minus1)? + eps)?.sqrt()?;
    t.broadcast_div(&size)?.to_dtype(x.dtype())?.broadcast_mul(&(scale + 1.0)?)
}

/// Cosines and sines for each token, (2, tokens, half of a head).
pub struct Rope {
    both: Tensor,
    /// Whether neighbours turn together, or numbers that stand half a head apart.
    pairs: bool,
}

impl Rope {
    pub fn new(cos: &Tensor, sin: &Tensor, pairs: bool) -> Result<Self> {
        Ok(Self { both: Tensor::stack(&[cos, sin], 0)?, pairs })
    }

    /// How many tokens it is for.
    #[allow(clippy::len_without_is_empty)]
    pub fn len(&self) -> Result<usize> {
        self.both.dim(1)
    }

    pub fn part(&self, start: usize, len: usize) -> Result<Self> {
        Ok(Self { both: self.both.narrow(1, start, len)?.contiguous()?, pairs: self.pairs })
    }

    /// Turns `x` (batch, heads, tokens, head).
    fn apply(&self, x: &Tensor) -> Result<Tensor> {
        let t = x.to_dtype(DType::F32)?;
        let (cos, sin) = (self.both.get(0)?, self.both.get(1)?);
        let (b, h, l, d) = t.dims4()?;
        // The axis with the two that turn together, and the one where they go.
        let (t, axis) = if self.pairs { (t.reshape((b, h, l, d / 2, 2))?, 4) } else { (t.reshape((b, h, l, 2, d / 2))?, 3) };
        let (re, im) = (t.narrow(axis, 0, 1)?.squeeze(axis)?, t.narrow(axis, 1, 1)?.squeeze(axis)?);
        let new_re = (re.broadcast_mul(&cos)? - im.broadcast_mul(&sin)?)?;
        let new_im = (re.broadcast_mul(&sin)? + im.broadcast_mul(&cos)?)?;
        Tensor::stack(&[new_re, new_im], axis)?.reshape((b, h, l, d))?.to_dtype(x.dtype())
    }
}

/// Splits `x` (batch, tokens, width) into heads as wide as `gain`, normalises each of
/// them, and turns them by their token's place: (batch, heads, tokens, head).
pub fn place(x: &Tensor, gain: &Tensor, eps: f64, rope: Option<&Rope>) -> Result<Tensor> {
    let (b, l, _) = x.dims3()?;
    let head = gain.dim(0)?;
    let x = x.reshape((b, l, (), head))?;
    match rope {
        Some(rope) if b == 1 && head == flash::HEAD && quick(&x) => quick_place(&x, gain, eps, rope),
        _ => plain_place(&x, gain, eps, rope),
    }
}

fn quick_place(x: &Tensor, gain: &Tensor, eps: f64, rope: &Rope) -> Result<Tensor> {
    flash::fused::place(x, gain, &rope.both, rope.pairs, eps as f32)?.transpose(1, 2)
}

fn plain_place(x: &Tensor, gain: &Tensor, eps: f64, rope: Option<&Rope>) -> Result<Tensor> {
    let x = plain_norm(&x.transpose(1, 2)?, gain, eps, None)?;
    rope.map_or_else(|| Ok(x.clone()), |r| r.apply(&x))
}

/// MOSS-Image's own smooth gate: neither side can grow without end. Each row holds the
/// numbers and then their gates.
pub fn gated(x: &Tensor) -> Result<Tensor> {
    if quick(x) { flash::fused::gated(x, false) } else { plain_gated(x) }
}

fn plain_gated(x: &Tensor) -> Result<Tensor> {
    let both = x.to_dtype(DType::F32)?.chunk(2, D::Minus1)?;
    let (h, g) = (&both[0], &both[1]);
    let open = ((g / 4.0)?.tanh()? * 4.0)? * candle_nn::ops::sigmoid(g)?;
    (open? * ((h / 25.0)?.tanh()? * 25.0)?)?.to_dtype(x.dtype())
}

/// The gate of Qwen Image 2.1. Each row holds the gates and then the numbers.
pub fn silu_gated(x: &Tensor) -> Result<Tensor> {
    if quick(x) { flash::fused::gated(x, true) } else { plain_silu_gated(x) }
}

fn plain_silu_gated(x: &Tensor) -> Result<Tensor> {
    let both = x.chunk(2, D::Minus1)?;
    both[0].silu()? * &both[1]
}

/// `x + y * size`, with one size for each column.
pub fn add(x: &Tensor, y: &Tensor, size: &Tensor) -> Result<Tensor> {
    if y.is_contiguous() && quick(x) { quick_add(x, y, size) } else { plain_add(x, y, size) }
}

fn quick_add(x: &Tensor, y: &Tensor, size: &Tensor) -> Result<Tensor> {
    flash::fused::add(x, y, &size.flatten_all()?.contiguous()?)
}

fn plain_add(x: &Tensor, y: &Tensor, size: &Tensor) -> Result<Tensor> {
    x + y.broadcast_mul(size)?
}

/// Whether the quick versions give the right numbers on this computer. Tried once, with
/// the time that both take.
fn works(device: &Device) -> bool {
    static WORKS: OnceLock<bool> = OnceLock::new();
    if !device.is_cuda() {
        return false;
    }
    *WORKS.get_or_init(|| {
        let result = compare(device);
        note(match &result {
            Ok((far, plain, quick)) => format!("the small calculations: {plain:.1} ms step by step, {quick:.1} ms in one pass, {:.2}% apart", far * 100.0),
            Err(e) => format!("the small calculations in one pass do not work here: {e}"),
        });
        // Anything that is not a small number, NaN too, means no.
        result.is_ok_and(|(far, ..)| far < 0.02)
    })
}

/// The largest difference, and the milliseconds step by step and in one pass.
fn compare(device: &Device) -> Result<(f32, f32, f32)> {
    // Rows that fill no block of threads evenly.
    let (tokens, width) = (1021, 40 * flash::HEAD);
    let random = |columns: usize, size: f64| Tensor::randn(0f32, 1f32, (1, tokens, columns), device)? * size;
    let bf16 = |t: Tensor| t.to_dtype(DType::BF16);
    let (x, y, wide) = (bf16(random(width, 3.0)?)?, bf16(random(width, 1.0)?)?, bf16(random(2 * width - 6, 6.0)?)?);
    let row = |n: usize| Tensor::randn(1f32, 0.3f32, n, device);
    let (gain, small) = (row(width)?, row(flash::HEAD)?);
    let (scale, shift) = (bf16(row(width)?.reshape((1, 1, width))?)?, bf16(row(width)?.reshape((1, 1, width))?)?);
    // Its middle is not 0.
    let off = (&x + 2.0)?;
    let angles = (random(flash::HEAD / 2, 9.0)?).squeeze(0)?;
    let ropes = [Rope::new(&angles.cos()?, &angles.sin()?, true)?, Rope::new(&angles.cos()?, &angles.sin()?, false)?];
    let heads = x.reshape((1, tokens, (), flash::HEAD))?;
    let run = |quick: bool| -> Result<Vec<Tensor>> {
        let adjust = Some((&scale, &shift));
        Ok(if quick {
            vec![
                quick_norm(&x, &gain, 1e-6, None)?,
                quick_norm(&x, &gain, 1e-6, adjust)?,
                quick_place(&heads, &small, 1e-6, &ropes[0])?,
                quick_place(&heads, &small, 1e-6, &ropes[1])?,
                flash::fused::gated(&wide, false)?,
                flash::fused::gated(&wide, true)?,
                quick_centred_norm(&off, 1e-6, &scale, None)?,
                quick_add(&x, &y, &scale)?,
            ]
        } else {
            vec![
                plain_norm(&x, &gain, 1e-6, None)?,
                plain_norm(&x, &gain, 1e-6, adjust)?,
                plain_place(&heads, &small, 1e-6, Some(&ropes[0]))?,
                plain_place(&heads, &small, 1e-6, Some(&ropes[1]))?,
                plain_gated(&wide)?,
                plain_silu_gated(&wide)?,
                plain_centred_norm(&off, 1e-6, &scale)?,
                plain_add(&x, &y, &scale)?,
            ]
        })
    };
    let timed = |quick: bool| -> Result<(Vec<Tensor>, f32)> {
        // The first time also loads the kernels.
        run(quick)?;
        device.synchronize()?;
        let start = Instant::now();
        let all = run(quick)?;
        device.synchronize()?;
        Ok((all, start.elapsed().as_secs_f32() * 1e3))
    };
    let ((a, plain), (b, quick)) = (timed(false)?, timed(true)?);
    let size = |t: &Tensor| t.to_dtype(DType::F32)?.sqr()?.mean_all()?.sqrt()?.to_scalar::<f32>();
    let mut most = 0f32;
    for (a, b) in a.iter().zip(&b) {
        let far = size(&(a.to_dtype(DType::F32)? - b.to_dtype(DType::F32)?)?)? / size(a)?;
        // `max` would lose a NaN.
        if far.is_nan() {
            return Ok((far, plain, quick));
        }
        most = most.max(far);
    }
    Ok((most, plain, quick))
}
