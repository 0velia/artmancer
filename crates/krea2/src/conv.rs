//! Convolutions of the autoencoders, always for one picture at a time.

use std::sync::OnceLock;
use std::time::Instant;

use candle_core::{DType, Device, Result, Tensor};
use flash::conv::{gather, scaled_silu, spread, sums, PARTS, TILE, WEIGHT};

use crate::laps::note;

/// One pixel or 3 x 3 pixels wide.
pub struct Conv {
    pub weight: Tensor,
    /// (1, channels, 1, 1)
    pub bias: Tensor,
}

impl Conv {
    /// Same size out as in. Works in strips of at most `strip` input values:
    /// candle's own convolution copies every 3x3 neighbourhood, nine times the
    /// input, which a 2K picture would not survive.
    pub fn forward(&self, x: &Tensor, strip: usize) -> Result<Tensor> {
        if self.weight.dim(3)? == 1 {
            return self.each_pixel(x);
        }
        if quick(x.device()) {
            return self.in_squares(x, strip);
        }
        self.plain(x, strip)
    }

    /// Half the size out, with a row and a column of zeros after the last ones.
    pub fn halve(&self, x: &Tensor, strip: usize) -> Result<Tensor> {
        let (_, c, h, w) = x.dims4()?;
        let (all, rows) = (h / 2, (strip / (2 * c * w)).max(1));
        let mut parts = Vec::with_capacity(all.div_ceil(rows));
        for top in (0..all).step_by(rows) {
            let bottom = (top + rows).min(all);
            let to = (2 * bottom + 1).min(h);
            let piece = x.narrow(2, 2 * top, to - 2 * top)?.contiguous()?;
            let piece = piece.pad_with_zeros(2, 0, 2 * bottom + 1 - to)?.pad_with_zeros(3, 0, 1)?;
            parts.push(piece.conv2d(&self.weight, 0, 2, 1, 1)?.broadcast_add(&self.bias)?);
        }
        Tensor::cat(&parts, 2)
    }

    /// `forward` for an input too large to be there at once: `rows(from, to)` makes these
    /// of its `(height, width)`, and `finish(y, top)` changes a piece of the output that
    /// starts at row `top`.
    pub fn in_pieces(
        &self,
        (h, w): (usize, usize),
        strip: usize,
        rows: impl Fn(usize, usize) -> Result<Tensor>,
        finish: impl Fn(Tensor, usize) -> Result<Tensor>,
    ) -> Result<Tensor> {
        let many = (strip / (self.weight.dim(1)? * w)).clamp(16, 1 << 20);
        let mut all: Option<Tensor> = None;
        for top in (0..h).step_by(many) {
            let bottom = (top + many).min(h);
            let (from, to) = (top.saturating_sub(1), (bottom + 1).min(h));
            let y = self.forward(&rows(from, to)?, strip)?.narrow(2, top - from, bottom - top)?;
            let y = finish(y, top)?;
            if bottom - top == h {
                return Ok(y);
            }
            let all = match &mut all {
                Some(a) => a,
                None => all.insert(Tensor::zeros((1, y.dim(1)?, h, w), y.dtype(), y.device())?),
            };
            all.slice_set(&y.contiguous()?, 2, top)?;
        }
        all.ok_or_else(|| candle_core::Error::msg("a picture without rows"))
    }

    /// Only the channels are mixed, which is one matrix product.
    fn each_pixel(&self, x: &Tensor) -> Result<Tensor> {
        let (_, c, h, w) = x.dims4()?;
        let new = self.weight.dim(0)?;
        let y = self.weight.reshape((new, c))?.matmul(&x.reshape((c, h * w))?)?;
        y.reshape((1, new, h, w))?.broadcast_add(&self.bias)
    }

    fn plain(&self, x: &Tensor, strip: usize) -> Result<Tensor> {
        let (_, c, h, w) = x.dims4()?;
        let rows = (strip / (c * w)).clamp(1, h);
        let mut parts = Vec::with_capacity(h.div_ceil(rows));
        for top in (0..h).step_by(rows) {
            let bottom = (top + rows).min(h);
            // The rows next to the strip, or zeros at the picture's edge.
            let (from, to) = (top.saturating_sub(1), (bottom + 1).min(h));
            let piece = x.narrow(2, from, to - from)?.contiguous()?;
            let piece = piece.pad_with_zeros(2, 1 + from - top, 1 + bottom - to)?.pad_with_zeros(3, 1, 1)?;
            parts.push(piece.conv2d(&self.weight, 0, 1, 1, 1)?.broadcast_add(&self.bias)?);
        }
        Tensor::cat(&parts, 2)
    }

    /// The same with a quarter of the multiplications and much less copying: see
    /// kernels/conv.h in `flash`.
    fn in_squares(&self, x: &Tensor, strip: usize) -> Result<Tensor> {
        let (_, c, h, w) = x.dims4()?;
        let new = self.weight.dim(0)?;
        let table: Vec<f32> = (0..9 * PARTS).map(|i| (i / PARTS, i % PARTS)).map(|(k, p)| WEIGHT[p / 6][k / 3] * WEIGHT[p % 6][k % 3]).collect();
        let table = Tensor::from_vec(table, (9, PARTS), x.device())?;
        let weight = self.weight.reshape((new * c, 9))?.matmul(&table)?.t()?.contiguous()?.reshape((PARTS, new, c))?;
        let (x, bias) = (x.contiguous()?, self.bias.flatten_all()?);
        // The squares of both sides take at most half of what a plain strip does.
        let (all, count) = (h.div_ceil(TILE), (2 * strip / ((c + new) * w.next_multiple_of(TILE) * TILE)).max(1));
        let mut parts = Vec::with_capacity(all.div_ceil(count));
        for first in (0..all).step_by(count) {
            let count = count.min(all - first);
            let y = weight.matmul(&spread(&x, first, count)?)?;
            parts.push(gather(&y, &bias, (h - TILE * first).min(TILE * count), w)?);
        }
        if parts.len() == 1 { Ok(parts.remove(0)) } else { Tensor::cat(&parts, 2) }
    }
}

/// Every channel of a group to a mean of 0 and a size of 1, then its own scale and
/// shift.
pub struct GroupNorm {
    /// Both (1, channels, 1, 1).
    pub scale: Tensor,
    pub shift: Tensor,
    pub groups: usize,
}

const SMALLEST: f64 = 1e-6;

impl GroupNorm {
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let shape = x.dims4()?;
        let g = x.reshape((shape.0, self.groups, ()))?;
        let g = g.broadcast_sub(&g.mean_keepdim(2)?)?;
        let size = (g.sqr()?.mean_keepdim(2)? + SMALLEST)?.sqrt()?;
        g.broadcast_div(&size)?.reshape(shape)?.broadcast_mul(&self.scale)?.broadcast_add(&self.shift)
    }

    /// Followed by SiLU, as nearly always.
    pub fn silu(&self, x: &Tensor) -> Result<Tensor> {
        if quick(x.device()) { self.at_once(x) } else { self.forward(x)?.silu() }
    }

    fn at_once(&self, x: &Tensor) -> Result<Tensor> {
        let x = x.contiguous()?;
        self.measure(&x, true)?.silu(&x)
    }

    /// Looks at the whole picture, so that `Measured::silu` can work on parts of it.
    pub fn measured(&self, x: &Tensor) -> Result<Measured> {
        self.measure(&x.contiguous()?, quick(x.device()))
    }

    fn measure(&self, x: &Tensor, quick: bool) -> Result<Measured> {
        let channels = x.dim(1)?;
        let (mean, squares) = if quick {
            let sums = (sums(x, self.groups)?.sum(1)? / (x.elem_count() / self.groups) as f64)?;
            let (mean, squares) = (sums.narrow(1, 0, 1)?, sums.narrow(1, 1, 1)?);
            let squares = (squares - mean.sqr()?)?;
            (mean, squares)
        } else {
            // One group at a time, to hold little.
            let g = x.reshape((self.groups, ()))?;
            let mean = g.mean_keepdim(1)?;
            let squares = (0..self.groups).map(|i| g.narrow(0, i, 1)?.broadcast_sub(&mean.narrow(0, i, 1)?)?.sqr()?.mean_keepdim(1));
            let squares = Tensor::cat(&squares.collect::<Result<Vec<_>>>()?, 0)?;
            (mean, squares)
        };
        let size = (squares + SMALLEST)?.sqrt()?;
        let each = |t: Tensor| t.to_dtype(DType::F32)?.broadcast_as((self.groups, channels / self.groups))?.flatten_all();
        let scale = (self.scale.flatten_all()? / each(size)?)?;
        let shift = (self.shift.flatten_all()? - (&scale * each(mean)?)?)?;
        Ok(Measured { scale, shift, quick })
    }
}

/// What a `GroupNorm` does to each channel of one picture.
pub struct Measured {
    scale: Tensor,
    shift: Tensor,
    quick: bool,
}

impl Measured {
    /// The norm and SiLU for some rows of the picture.
    pub fn silu(&self, rows: &Tensor) -> Result<Tensor> {
        if self.quick {
            return scaled_silu(&rows.contiguous()?, &self.scale, &self.shift);
        }
        rows.broadcast_mul(&self.scale.reshape((1, (), 1, 1))?)?.broadcast_add(&self.shift.reshape((1, (), 1, 1))?)?.silu()
    }
}

/// Whether the kernels for this give the right numbers on this computer, and sooner.
/// Tried once, which needs about 3 GB: call it early, while there is room.
pub fn quick(device: &Device) -> bool {
    static QUICK: OnceLock<bool> = OnceLock::new();
    if !device.is_cuda() {
        return false;
    }
    *QUICK.get_or_init(|| {
        let race = || -> Result<(f32, f32, f32)> {
            let random = |shape: &[usize]| Tensor::randn(0f32, 1f32, shape, device);
            let conv = Conv { weight: (random(&[256, 256, 3, 3])? * 0.02)?, bias: random(&[1, 256, 1, 1])? };
            let norm = GroupNorm { scale: random(&[1, 256, 1, 1])?, shift: random(&[1, 256, 1, 1])?, groups: 32 };
            // Sides that fill no square evenly, and strips.
            let (x, strip) = ((random(&[1, 256, 511, 481])? + 3.0)?, 1 << 25);
            let time = |work: &dyn Fn() -> Result<Tensor>| -> Result<(f32, Tensor)> {
                work()?; // the first time also prepares things
                device.synchronize()?;
                let start = Instant::now();
                let y = work()?;
                device.synchronize()?;
                Ok((start.elapsed().as_secs_f32() * 1000.0, y))
            };
            let (a, ya) = time(&|| conv.plain(&norm.forward(&x)?.silu()?, strip))?;
            let (b, yb) = time(&|| conv.in_squares(&norm.at_once(&x)?, strip))?;
            let size = |t: &Tensor| t.sqr()?.mean_all()?.sqrt()?.to_scalar::<f32>();
            Ok((a, b, size(&(&ya - &yb)?)? / size(&ya)?))
        };
        let result = race();
        let _ = device.synchronize();
        match result {
            Ok((a, b, d)) => {
                note(format!("a convolution: {a:.0} ms plain, {b:.0} ms in squares, {:.4}% apart", d * 100.0));
                // NaN too means no.
                d < 1e-3 && b < a
            }
            Err(e) => {
                note(format!("convolutions in squares do not work here: {e}"));
                false
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn squares_equal_the_plain_way() -> Result<()> {
        let random = |shape: &[usize]| Tensor::randn(0f32, 1f32, shape, &Device::Cpu);
        for (h, w) in [(1, 2), (4, 8), (13, 7), (18, 21)] {
            for strip in [1, 700, 1 << 25] {
                let conv = Conv { weight: random(&[5, 3, 3, 3])?, bias: random(&[1, 5, 1, 1])? };
                // Part of a larger one, so that it does not start at 0.
                let x = random(&[1, 6, h, w])?.narrow(1, 3, 3)?;
                let (a, b) = (conv.plain(&x, strip)?, conv.in_squares(&x, strip)?);
                assert_eq!(a.dims(), b.dims());
                let d = (a - b)?.abs()?.max_all()?.to_scalar::<f32>()?;
                assert!(d < 1e-4, "{w} x {h} in strips of {strip}: {d:e}");
            }
        }
        Ok(())
    }

    #[test]
    fn one_pixel_is_a_matrix() -> Result<()> {
        let random = |shape: &[usize]| Tensor::randn(0f32, 1f32, shape, &Device::Cpu);
        let conv = Conv { weight: random(&[5, 3, 1, 1])?, bias: random(&[1, 5, 1, 1])? };
        let x = random(&[1, 3, 6, 7])?;
        let plain = x.conv2d(&conv.weight, 0, 1, 1, 1)?.broadcast_add(&conv.bias)?;
        assert!((plain - conv.forward(&x, 1)?)?.abs()?.max_all()?.to_scalar::<f32>()? < 1e-5);
        Ok(())
    }
}
