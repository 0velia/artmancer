//! Flow-matching sampler for the MiniMax-H3 video and audio latents.
//!
//! Time is `t = 1 - sigma`: noise at sigma 1, data at sigma 0. The denoiser predicts the
//! velocity `dx/dt`, so an Euler step is `x += (t_next - t) * v`, i.e. `x += (sigma - sigma_next) * v`.
//! Video and audio share one base schedule and differ only by their flow shift, 12 and 3
//! (the official `scheduler/` and `audio_scheduler/` configs).

use candle_core::{Result, Tensor};

pub const VIDEO_SHIFT: f32 = 12.0;
pub const AUDIO_SHIFT: f32 = 3.0;

fn shift(base: f32, by: f32) -> f32 {
    by * base / (1.0 + (by - 1.0) * base)
}

fn unshift(sigma: f32, by: f32) -> f32 {
    sigma / (by + sigma * (1.0 - by))
}

/// The video sigmas for `steps` steps, from 1 down to 0.
pub fn schedule(steps: usize) -> Vec<f32> {
    let steps = steps.max(1);
    let mut out: Vec<f32> = (0..steps).map(|k| shift(1.0 - k as f32 / steps as f32, VIDEO_SHIFT)).collect();
    out.push(0.0);
    out
}

/// The audio sigma that sits on the same base step as a video sigma.
pub fn audio_sigma(video: f32) -> f32 {
    if video <= 0.0 {
        0.0
    } else {
        shift(unshift(video, VIDEO_SHIFT), AUDIO_SHIFT)
    }
}

/// One Euler step of the velocity `v` from `sigma` to `sigma_next`.
pub fn euler_step(x: &Tensor, v: &Tensor, sigma: f32, sigma_next: f32) -> Result<Tensor> {
    x + (v * ((sigma - sigma_next) as f64))?
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schedule_runs_from_one_to_zero() {
        let s = schedule(20);
        assert_eq!(s.len(), 21);
        assert!((s[0] - 1.0).abs() < 1e-6);
        assert!((s[1] - 12.0 * 0.95 / (1.0 + 11.0 * 0.95)).abs() < 1e-5);
        assert_eq!(s[20], 0.0);
    }

    #[test]
    fn audio_sigma_keeps_the_endpoints() {
        assert!((audio_sigma(1.0) - 1.0).abs() < 1e-6);
        assert_eq!(audio_sigma(0.0), 0.0);
        assert!(audio_sigma(0.5) < 0.5);
    }
}
