//! Where the time goes inside a step, and other notes for the log.

use std::cell::RefCell;
use std::time::Instant;

use candle_core::{Device, Result};

struct Laps {
    device: Device,
    last: Instant,
    /// Seconds by name, in the order they first came.
    sums: Vec<(&'static str, f32)>,
}

thread_local! {
    static LAPS: RefCell<Option<Laps>> = const { RefCell::new(None) };
    static NOTES: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
}

/// Measures from here on. Every `lap` then waits for the GPU, so do this for one
/// step and not for all.
pub fn start(device: &Device) -> Result<()> {
    device.synchronize()?;
    LAPS.set(Some(Laps { device: device.clone(), last: Instant::now(), sums: Vec::new() }));
    Ok(())
}

/// The work since the last one was `name`. Does nothing outside `start` and `stop`.
pub fn lap(name: &'static str) -> Result<()> {
    LAPS.with_borrow_mut(|laps| {
        let Some(l) = laps else { return Ok(()) };
        l.device.synchronize()?;
        let time = l.last.elapsed().as_secs_f32();
        l.last = Instant::now();
        match l.sums.iter_mut().find(|(n, _)| *n == name) {
            Some((_, sum)) => *sum += time,
            None => l.sums.push((name, time)),
        }
        Ok(())
    })
}

/// Ends the measuring and notes the result.
pub fn stop() {
    if let Some(l) = LAPS.take() {
        let parts: Vec<String> = l.sums.iter().map(|(n, s)| format!("{n} {s:.2} s")).collect();
        note(format!("inside this step: {}", parts.join(", ")));
    }
}

/// Where the app wants to hear at once what is being done.
pub static LIVE: std::sync::OnceLock<fn(&str)> = std::sync::OnceLock::new();

/// The same for work that can be counted.
pub static PROGRESS: std::sync::OnceLock<fn(&str, usize, usize)> = std::sync::OnceLock::new();

/// `done` of `total` parts of `what`. The first call has `done` 0.
pub fn progress(what: &str, done: usize, total: usize) {
    if let Some(tell) = PROGRESS.get() {
        tell(what, done, total);
    }
}

/// Said before slow work, unlike a note, which is read after it.
pub fn doing(what: &str) {
    if let Some(tell) = LIVE.get() {
        tell(what);
    }
}

pub fn note(line: String) {
    NOTES.with_borrow_mut(|n| n.push(line));
}

/// The notes of this thread since the last time.
pub fn take_notes() -> Vec<String> {
    NOTES.take()
}
