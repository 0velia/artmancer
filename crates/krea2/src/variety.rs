//! More difference between seeds. Turbo models settle on nearly the same picture
//! for a prompt, so the first steps, which decide the composition, read a slightly
//! shaken prompt. After KreaSeedVarianceEnhancer by HARUKI and SeedVarianceEnhancer
//! by ChangeTheConstants (both MIT-0), with their usual settings.

use candle_core::{DType, Result, Tensor};

use crate::noise;

/// The share of the values that are shaken.
const SHARE: f32 = 0.5;
/// The share of the steps that read the shaken prompt.
const EARLY: f64 = 0.25;

/// How many of the first steps read the shaken prompt.
pub fn steps(all: usize) -> usize {
    ((all as f64 * EARLY).round() as usize).max(1)
}

/// Up to where the values for Z-Image move at strength 1. SeedVarianceEnhancer, which was
/// made for it, advises 15 to 30.
pub const ZIMAGE_REACH: f64 = 30.0;

/// Half of the values, picked by the seed, move by up to `strength` times the
/// standard deviation of all of them.
pub fn shaken(context: &Tensor, strength: f64, seed: u64) -> Result<Tensor> {
    let x = context.to_dtype(DType::F32)?;
    let mean = x.mean_all()?;
    let spread = x.broadcast_sub(&mean)?.sqr()?.mean_all()?.sqrt()?.to_scalar::<f32>()? as f64;
    shaken_by(context, spread * strength, seed)
}

/// The same, by up to `reach`.
pub fn shaken_by(context: &Tensor, reach: f64, seed: u64) -> Result<Tensor> {
    let x = context.to_dtype(DType::F32)?;
    // Another seed than the picture's own noise. One number does both: whether, and how far.
    let shake = noise::uniform(seed ^ 0x5eed, x.elem_count()).into_iter();
    let shake: Vec<f32> = shake.map(|u| if u < SHARE { 2.0 * u / SHARE - 1.0 } else { 0.0 }).collect();
    let shake = Tensor::from_vec(shake, x.shape(), x.device())?;
    (x + (shake * reach)?)?.to_dtype(context.dtype())
}

#[cfg(test)]
mod tests {
    use candle_core::Device;

    use super::*;

    #[test]
    fn shakes_half_by_the_seed() -> Result<()> {
        let x = (Tensor::randn(0f32, 4f32, (1, 50, 12, 40), &Device::Cpu)? + 3.0)?;
        let change = |strength, seed| (shaken(&x, strength, seed)? - &x)?.flatten_all()?.to_vec1::<f32>();
        let a = change(0.5, 7)?;
        assert_eq!(a, change(0.5, 7)?);
        assert_ne!(a, change(0.5, 8)?);
        let moved = a.iter().filter(|v| **v != 0.0).count() as f32 / a.len() as f32;
        assert!((moved - 0.5).abs() < 0.02, "{moved}");
        // Up to 0.5 x 4 either way, evenly.
        let most = a.iter().fold(0f32, |m, v| m.max(v.abs()));
        assert!((1.9..2.1).contains(&most), "{most}");
        assert!((a.iter().sum::<f32>() / a.len() as f32).abs() < 0.03);
        assert_eq!([1, 4, 8, 20].map(steps), [1, 1, 2, 5]);
        Ok(())
    }
}
