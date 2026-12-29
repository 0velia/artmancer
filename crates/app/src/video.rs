//! MiniMax H3 video choices, and the clip that plays on the main screen.

use std::num::{NonZeroU16, NonZeroU32};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use eframe::egui::{self, ColorImage, TextureHandle, TextureOptions};
use rodio::buffer::SamplesBuffer;
use rodio::{DeviceSinkBuilder, Player as SoundPlayer, Source};

use crate::sizes::Size;

/// What Zen mode makes: a 0.4 MP clip of about 5 seconds in 20 steps.
pub const ZEN: (u32, u32, usize, usize) = (832, 480, 124, 20);

/// Shapes offered for MiniMax H3: a name, and the sides' ratio for the chip.
pub const SHAPES: [(&str, u32, u32); 5] = [
    ("Landscape", 26, 15),
    ("Portrait", 15, 26),
    ("Square", 1, 1),
    ("Wide", 16, 9),
    ("Tall", 9, 16),
];

/// Sizes offered for each shape, smallest first: the quick one, then about 1 MP and 2 MP.
/// Each side is a multiple of 32, as the model needs.
pub const SIZES: [[(u32, u32); 3]; 5] = [
    [(832, 480), (1344, 768), (1888, 1088)],
    [(480, 832), (768, 1312), (1056, 1856)],
    [(640, 640), (1024, 1024), (1408, 1408)],
    [(1024, 576), (1312, 736), (1888, 1056)],
    [(576, 1024), (736, 1312), (1056, 1888)],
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

/// The sizes of one shape, smallest first.
pub fn sizes_of(shape: usize) -> [Size; 3] {
    SIZES[shape].map(|(w, h)| Size { w, h })
}

/// The shape a size belongs to, if it is one of ours.
pub fn shape_of(size: Size) -> Option<usize> {
    SIZES.iter().position(|sizes| sizes.iter().any(|&(w, h)| w == size.w && h == size.h))
}

pub fn is_size(w: u32, h: u32) -> bool {
    shape_of(Size { w, h }).is_some()
}

pub fn length_name(frames: usize) -> &'static str {
    LENGTHS.iter().find(|(_, n)| *n == frames).map_or("a few seconds", |(name, _)| name)
}

pub fn seconds(frames: usize) -> f32 {
    frames as f32 / minimax_h3::pipeline::FPS
}

/// Whether the graphics card is an NVIDIA RTX, which is what RTX Video Super Resolution
/// needs. GTX cards have no Tensor Cores, and other makers none at all.
pub fn is_rtx(device_label: &str) -> bool {
    device_label.to_ascii_uppercase().contains("RTX")
}

/// Whether this picture has a video file beside it: the first frame of a clip the app saved.
/// Such a clip plays again from the gallery, also after a restart.
pub fn has_file(png: &Path) -> bool {
    png.with_extension("mp4").is_file()
}

/// Reads a clip back from the video file beside its first-frame picture.
pub fn from_file(png: &Path) -> Result<Arc<ClipData>, String> {
    let clip = minimax_h3::mp4::read_clip(&png.with_extension("mp4"))?;
    let audio = clip.audio.filter(|a| !a.is_empty()).map(Arc::new);
    let sound = audio.is_some();
    Ok(Arc::new(ClipData { frames: Arc::new(clip.frames), width: clip.width, height: clip.height, count: clip.count, sound, audio }))
}

/// Every frame of one clip that was made, RGB8, kept for as long as the app runs.
pub struct ClipData {
    pub frames: Arc<Vec<u8>>,
    pub width: usize,
    pub height: usize,
    pub count: usize,
    /// Whether the clip has a sound track.
    pub sound: bool,
    /// Interleaved stereo 16-bit samples at 32 kHz, when the clip has sound.
    pub audio: Option<Arc<Vec<i16>>>,
}

impl ClipData {
    pub fn frame(&self, i: usize) -> ColorImage {
        let per = self.width * self.height * 3;
        let at = i.min(self.count.saturating_sub(1)) * per;
        ColorImage::from_rgb([self.width, self.height], &self.frames[at..at + per])
    }
}

/// The sound of a clip being played through the default output device. Dropping it stops
/// the sound; `player` comes before `_device`, so it lets go of the stream first.
struct Sound {
    player: SoundPlayer,
    _device: rodio::MixerDeviceSink,
}

/// Starts the clip's sound looping on the default output device at `volume`. `None` when
/// the clip is silent or the computer has no sound device to play it on.
fn sound_of(audio: &[i16], volume: f32) -> Option<Sound> {
    if audio.is_empty() {
        return None;
    }
    let device = DeviceSinkBuilder::open_default_sink().ok()?;
    let player = SoundPlayer::connect_new(device.mixer());
    player.set_volume(volume);
    let samples: Vec<f32> = audio.iter().map(|&s| s as f32 / 32768.0).collect();
    let channels = NonZeroU16::new(2)?;
    let rate = NonZeroU32::new(32_000)?;
    player.append(SamplesBuffer::new(channels, rate, samples).repeat_infinite());
    Some(Sound { player, _device: device })
}

/// A clip that is shown, and plays in the place of the picture on the main screen.
pub struct Player {
    /// The first-frame picture in the gallery, when it could be saved.
    pub png: Option<PathBuf>,
    pub mp4: Option<PathBuf>,
    pub clip: Arc<ClipData>,
    pub frame: usize,
    pub playing: bool,
    /// How loud the sound is, from 0 to 1, and whether it is muted.
    pub volume: f32,
    pub muted: bool,
    texture: Option<TextureHandle>,
    last: Instant,
    /// Set when the frame was moved by hand, so the picture is shown again.
    moved: bool,
    sound: Option<Sound>,
}

impl Player {
    /// A player that starts playing at once, with the sound at `volume`, or muted.
    pub fn new(png: Option<PathBuf>, mp4: Option<PathBuf>, clip: Arc<ClipData>, volume: f32, muted: bool) -> Self {
        let volume = volume.clamp(0.0, 1.0);
        let sound = clip.audio.as_ref().and_then(|audio| sound_of(audio, if muted { 0.0 } else { volume }));
        Self {
            png,
            mp4,
            clip,
            frame: 0,
            playing: true,
            volume,
            muted,
            texture: None,
            last: Instant::now(),
            moved: false,
            sound,
        }
    }

    pub fn has_sound(&self) -> bool {
        self.sound.is_some()
    }

    pub fn toggle(&mut self) {
        self.playing = !self.playing;
        self.last = Instant::now();
        if let Some(sound) = &self.sound {
            if self.playing {
                sound.player.play();
            } else {
                sound.player.pause();
            }
        }
    }

    /// Stops the picture and the sound where they are, until Play is pressed or the clip is
    /// started again. For when the player is out of sight.
    pub fn pause(&mut self) {
        if self.playing {
            self.toggle();
        }
    }

    /// Moves the picture and the sound to `frame`, playing on from there.
    pub fn seek(&mut self, frame: usize) {
        self.frame = frame.min(self.clip.count.saturating_sub(1));
        self.last = Instant::now();
        self.moved = true;
        if let Some(sound) = &self.sound {
            let _ = sound.player.try_seek(Duration::from_secs_f32(self.frame as f32 / minimax_h3::pipeline::FPS));
        }
    }

    /// Sets the loudness, from 0 to 1. Turning it up from zero, or from muted, turns the sound on.
    pub fn set_volume(&mut self, share: f32) {
        self.volume = share.clamp(0.0, 1.0);
        self.muted = false;
        self.apply_volume();
    }

    pub fn toggle_mute(&mut self) {
        self.muted = !self.muted;
        self.apply_volume();
    }

    /// The loudness on the slider: none while muted.
    pub fn shown_volume(&self) -> f32 {
        if self.muted { 0.0 } else { self.volume }
    }

    fn apply_volume(&self) {
        if let Some(sound) = &self.sound {
            sound.player.set_volume(self.shown_volume());
        }
    }

    /// The frame to show now, moving on while it plays.
    pub fn tick(&mut self, ctx: &egui::Context) -> &TextureHandle {
        let fps = minimax_h3::pipeline::FPS;
        let mut moved = std::mem::take(&mut self.moved);
        if self.playing && self.clip.count > 0 {
            let step = (self.last.elapsed().as_secs_f32() * fps) as usize;
            if step > 0 {
                let next = self.frame + step;
                if next >= self.clip.count {
                    // Start the sound again with the picture, so the two stay together.
                    if let Some(sound) = &self.sound {
                        let _ = sound.player.try_seek(Duration::ZERO);
                    }
                }
                self.frame = next % self.clip.count;
                self.last += Duration::from_secs_f32(step as f32 / fps);
                moved = true;
            }
            ctx.request_repaint_after(Duration::from_millis((1000.0 / fps) as u64));
        }
        if moved {
            let image = self.clip.frame(self.frame);
            match &mut self.texture {
                Some(t) => t.set(image, TextureOptions::LINEAR),
                None => self.texture = Some(ctx.load_texture("video frame", image, TextureOptions::LINEAR)),
            }
        }
        let image = self.clip.frame(self.frame);
        self.texture.get_or_insert_with(|| ctx.load_texture("video frame", image, TextureOptions::LINEAR))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_rtx_cards_can_upscale() {
        assert!(is_rtx("NVIDIA GeForce RTX 5070 Ti, 17 GB"));
        assert!(is_rtx("NVIDIA GeForce RTX 3060, 12 GB"));
        assert!(is_rtx("NVIDIA RTX A4000, 16 GB"));
        assert!(!is_rtx("NVIDIA GeForce GTX 1080, 8 GB"));
        assert!(!is_rtx("AMD Radeon RX 7900 XTX"));
        assert!(!is_rtx("Intel(R) Arc(TM) A770 Graphics"));
    }

    #[test]
    fn a_saved_clip_reads_back_from_its_video_file() {
        let dir = std::env::temp_dir().join(format!("clip-read-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let png = dir.join("clip.png");
        let (w, h) = (64usize, 48usize);
        let frames = vec![vec![200u8; w * h * 3]; 2];
        minimax_h3::mp4::write_clip(&png.with_extension("mp4"), w, h, &frames, None).unwrap();
        assert!(has_file(&png));
        let clip = from_file(&png).unwrap();
        assert_eq!((clip.width, clip.height, clip.count), (w, h, 2));
        assert_eq!(clip.frames.len(), w * h * 3 * 2);
        assert!(!clip.sound && clip.audio.is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn pausing_stops_the_picture() {
        let clip = Arc::new(ClipData { frames: Arc::new(vec![0u8; 4 * 4 * 3]), width: 4, height: 4, count: 1, sound: false, audio: None });
        let mut player = Player::new(None, None, clip, 1.0, false);
        assert!(player.playing);
        player.pause();
        assert!(!player.playing);
        player.pause();
        assert!(!player.playing);
    }

    #[test]
    fn video_sizes_fit_the_model_and_cover_the_megapixels() {
        for (i, shape) in SHAPES.into_iter().enumerate() {
            let sizes = sizes_of(i);
            assert!(sizes.windows(2).all(|s| s[0].w < s[1].w));
            for s in sizes {
                assert!(s.w % 32 == 0 && s.h % 32 == 0, "{s:?} in {shape:?}");
                assert_eq!(shape_of(s), Some(i));
                assert!(is_size(s.w, s.h));
            }
            assert!(sizes[0].megapixels() < 0.7);
            assert!((0.9..=1.1).contains(&sizes[1].megapixels()));
            assert!((1.8..=2.2).contains(&sizes[2].megapixels()));
        }
        assert!(!is_size(832, 512));
    }
}
