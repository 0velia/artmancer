//! The flow-matching sampler for MiniMax-H3's packed audio-video latents.
//!
//! ComfyUI's `ModelSamplingAV` runs both streams on the video flow schedule (shift 12)
//! and carries the audio latent scaled onto it; the DiT converts between the carried
//! audio and its own shifted schedule (shift 3) internally.

use candle_core::{Result, Tensor};

use crate::dit::{time_shift_sigma, SIGMA_SHIFT_AUDIO, SIGMA_SHIFT_VIDEO};

pub const AUDIO_SCALE: f32 = SIGMA_SHIFT_VIDEO / SIGMA_SHIFT_AUDIO;

/// ComfyUI's `simple` scheduler on a flow model with `shift`: linearly spaced base
/// timesteps from 1 down to 1/steps, mapped through the flow shift, then 0.
pub fn schedule(steps: usize, shift: f32) -> Vec<f32> {
    let steps = steps.max(1);
    let ss = 1000.0 / steps as f64;
    let mut out: Vec<f32> = (0..steps)
        .map(|k| {
            let t = 1.0 - (k as f64 * ss).floor() / 1000.0;
            let t = t as f32;
            if shift == 1.0 { t } else { shift * t / (1.0 + (shift - 1.0) * t) }
        })
        .collect();
    out.push(0.0);
    out
}

/// One Euler step: `x + (sigma_next - sigma) * model_output`, where the model output is
/// the flow velocity `dx/dsigma`.
pub fn euler_step(x: &Tensor, out: &Tensor, sigma: f32, sigma_next: f32) -> Result<Tensor> {
    x + (out * ((sigma_next - sigma) as f64))?
}

/// ComfyUI's outer `MiniMaxH3.forward` audio conversion: the DiT's output velocity is
/// for the audio stream's own schedule; turn it into the velocity of the carried
/// latent that shares the video schedule.
pub fn carried_audio_out(out_own: &Tensor, own: &Tensor, sigma_v: f32) -> Result<Tensor> {
    let sigma_a = time_shift_sigma(sigma_v, SIGMA_SHIFT_VIDEO, SIGMA_SHIFT_AUDIO);
    let scale = AUDIO_SCALE;
    let a = ((own * (1.0 - scale) as f64)? + (out_own * (1.0 + (scale - 1.0) * sigma_a) as f64)?)?;
    Ok(a)
}

/// The audio stream's own latent from the carried one and the video sigma.
pub fn own_audio(carried: &Tensor, sigma_v: f32) -> Result<Tensor> {
    let sigma_a = time_shift_sigma(sigma_v, SIGMA_SHIFT_VIDEO, SIGMA_SHIFT_AUDIO);
    let carry = sigma_a / sigma_v.max(1e-6);
    carried * carry as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schedule_matches_comfy_simple_20() {
        let s = schedule(20, SIGMA_SHIFT_VIDEO);
        assert_eq!(s.len(), 21);
        assert!((s[0] - 1.0).abs() < 1e-6);
        assert!((s[1] - 12.0 * 0.95 / (1.0 + 11.0 * 0.95)).abs() < 1e-5);
        assert!((s[19] - 12.0 * 0.05 / (1.0 + 11.0 * 0.05)).abs() < 1e-5);
        assert_eq!(s[20], 0.0);
    }
}
