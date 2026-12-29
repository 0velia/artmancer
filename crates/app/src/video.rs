//! MiniMax H3 video choices, and the clip that plays on the main screen.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use eframe::egui::{self, ColorImage, TextureHandle, TextureOptions};

/// What Zen mode makes: a 0.4 MP clip of about 5 seconds in 20 steps.
pub const ZEN: (u32, u32, usize, usize) = (832, 480, 124, 20);

/// Sizes offered, each side a multiple of 32 as the model needs.
pub const SIZES: [(&str, u32, u32); 5] = [
    ("Landscape", 832, 480),
    ("Portrait", 480, 832),
    ("Square", 640, 640),
    ("Wide", 1024, 576),
    ("Tall", 576, 1024),
];

/// Lengths offered: the `17k + 5` frames the model makes, with how long they last.
pub const LENGTHS: [(&str, usize); 6] = [
    ("0.9 s · 22 frames", 22),
    ("1.6 s · 39 frames", 39),
    ("2.3 s · 56 frames", 56),
    ("3.0 s · 73 frames", 73),
    ("3.75 s · 90 frames", 90),
    ("5.2 s · 124 frames", 124),
];

pub const USUAL_FRAMES: usize = ZEN.2;
pub const USUAL_STEPS: usize = ZEN.3;

pub fn is_size(w: u32, h: u32) -> bool {
    SIZES.iter().any(|p| p.1 == w && p.2 == h)
}

pub fn length_name(frames: usize) -> &'static str {
    LENGTHS.iter().find(|(_, n)| *n == frames).map_or("a few seconds", |(name, _)| name)
}

pub fn seconds(frames: usize) -> f32 {
    frames as f32 / minimax_h3::pipeline::FPS
}

/// Every frame of one clip that was made, RGB8, kept for as long as the app runs.
pub struct ClipData {
    pub frames: Arc<Vec<u8>>,
    pub width: usize,
    pub height: usize,
    pub count: usize,
    /// Whether the clip has a sound track.
    pub sound: bool,
}

impl ClipData {
    pub fn frame(&self, i: usize) -> ColorImage {
        let per = self.width * self.height * 3;
        let at = i.min(self.count.saturating_sub(1)) * per;
        ColorImage::from_rgb([self.width, self.height], &self.frames[at..at + per])
    }
}

/// A clip that is shown, and plays in the place of the picture on the main screen.
pub struct Player {
    /// The first-frame picture in the gallery, when it could be saved.
    pub png: Option<PathBuf>,
    pub mp4: Option<PathBuf>,
    pub clip: Arc<ClipData>,
    pub frame: usize,
    pub playing: bool,
    texture: Option<TextureHandle>,
    last: Instant,
}

impl Player {
    pub fn new(png: Option<PathBuf>, mp4: Option<PathBuf>, clip: Arc<ClipData>) -> Self {
        Self { png, mp4, clip, frame: 0, playing: true, texture: None, last: Instant::now() }
    }

    pub fn toggle(&mut self) {
        self.playing = !self.playing;
        self.last = Instant::now();
    }

    /// The frame to show now, moving on while it plays.
    pub fn tick(&mut self, ctx: &egui::Context) -> &TextureHandle {
        let fps = minimax_h3::pipeline::FPS;
        if self.playing && self.clip.count > 0 {
            let step = (self.last.elapsed().as_secs_f32() * fps) as usize;
            if step > 0 {
                self.frame = (self.frame + step) % self.clip.count;
                self.last += Duration::from_secs_f32(step as f32 / fps);
                let image = self.clip.frame(self.frame);
                match &mut self.texture {
                    Some(t) => t.set(image, TextureOptions::LINEAR),
                    None => self.texture = Some(ctx.load_texture("video frame", image, TextureOptions::LINEAR)),
                }
            }
            ctx.request_repaint_after(Duration::from_millis((1000.0 / fps) as u64));
        }
        let image = self.clip.frame(self.frame);
        self.texture.get_or_insert_with(|| ctx.load_texture("video frame", image, TextureOptions::LINEAR))
    }
}
