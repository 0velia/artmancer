//! Every picture in the app's folder, newest first. Files are read only when
//! they are on the screen, on threads of their own.

use std::io::BufReader;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Arc;
use std::time::SystemTime;

use eframe::egui::{self, ColorImage, TextureHandle, TextureOptions};

use crate::costume::Recipe;
use crate::sizes::Size;

/// The side of the small square ones, in pixels.
const SMALL: u32 = 384;
/// Larger files are shrunk before they are shown: graphics cards have a limit.
pub const LARGEST: u32 = 4096;
/// So many of the pictures from before upscaling are kept, at some 20 MB each.
const KEPT: usize = 10;

#[derive(Default)]
pub struct Picture {
    /// Where the app saved it, unless that failed.
    pub file: Option<PathBuf>,
    /// These three are known once the file was read.
    pub prompt: String,
    pub size: Option<Size>,
    pub seed: Option<u64>,
    /// Seconds from the order to the file.
    pub took: Option<u32>,
    /// What it was put together from.
    pub recipe: Option<Recipe>,
    /// The middle of it, for the grid.
    pub small: Option<TextureHandle>,
    pub full: Option<TextureHandle>,
    /// What it was before it was upscaled. Only until the app is closed.
    pub before: Option<Arc<ColorImage>>,
    pub broken: bool,
    asked_small: bool,
    asked_full: bool,
}

/// An image file, turned the way its camera says.
pub fn open(file: &Path) -> image::ImageResult<image::DynamicImage> {
    use image::ImageDecoder;
    let mut decoder = image::ImageReader::open(file)?.with_guessed_format()?.into_decoder()?;
    let turned = decoder.orientation()?;
    let mut img = image::DynamicImage::from_decoder(decoder)?;
    img.apply_orientation(turned);
    Ok(img)
}

struct Read {
    file: PathBuf,
    full: bool,
    /// `None` when the file is not a picture.
    content: Option<Content>,
}

struct Content {
    prompt: String,
    size: Size,
    seed: Option<u64>,
    took: Option<u32>,
    recipe: Option<Recipe>,
    texture: TextureHandle,
    back: Option<TextureHandle>,
}

pub struct Gallery {
    /// The one on the main screen, dark and blurred.
    pub back: Option<TextureHandle>,
    pub pictures: Vec<Picture>,
    /// The large one on the main screen.
    pub shown: Option<usize>,
    pub open: bool,
    folder: PathBuf,
    small: Sender<PathBuf>,
    full: Sender<PathBuf>,
    done: Receiver<Read>,
}

impl Gallery {
    pub fn new(ctx: &egui::Context, folder: PathBuf) -> Self {
        let (out, done) = channel();
        // Two threads, so a large one never waits for a row of small ones.
        let small = reader(ctx.clone(), out.clone(), false);
        let full = reader(ctx.clone(), out, true);
        let mut g = Gallery { back: None, pictures: Vec::new(), shown: None, open: false, folder, small, full, done };
        g.refresh();
        g
    }

    /// Lists the folder again, since files can be added and deleted outside the app.
    pub fn refresh(&mut self) {
        let mut files: Vec<(SystemTime, PathBuf)> = std::fs::read_dir(&self.folder)
            .into_iter()
            .flatten()
            .flatten()
            .filter(|f| f.path().extension().is_some_and(|e| e.eq_ignore_ascii_case("png")))
            .map(|f| (f.metadata().and_then(|m| m.modified()).unwrap_or(SystemTime::UNIX_EPOCH), f.path()))
            .collect();
        files.sort_by(|a, b| b.cmp(a));

        let shown = self.shown.take().map(|i| self.pictures[i].file.clone());
        // Those that could not be saved exist only here.
        let (mut old, mut new): (Vec<_>, Vec<_>) = std::mem::take(&mut self.pictures).into_iter().partition(|p| p.file.is_some());
        for (_, file) in files {
            let known = old.iter().position(|p| p.file.as_ref() == Some(&file));
            new.push(known.map_or_else(|| Picture { file: Some(file), ..Default::default() }, |i| old.swap_remove(i)));
        }
        self.pictures = new;
        self.shown = shown.and_then(|f| self.pictures.iter().position(|p| p.file == f));
    }

    pub fn add(&mut self, file: Option<PathBuf>, prompt: String, size: Size, seed: Option<u64>, full: TextureHandle, before: Option<Arc<ColorImage>>) {
        let took = file.as_deref().and_then(|f| took_in(&text_in(f, "settings")?));
        let recipe = file.as_deref().and_then(recipe_in);
        self.pictures.insert(0, Picture { file, prompt, size: Some(size), seed, took, recipe, full: Some(full), before, ..Default::default() });
        self.pictures.iter_mut().filter(|p| p.before.is_some()).skip(KEPT).for_each(|p| p.before = None);
        self.show(0);
    }

    /// How long the picture just added took, when it is not written in its settings yet.
    pub fn set_took(&mut self, took: u32) {
        if let Some(p) = self.pictures.first_mut() {
            p.took = Some(took);
        }
    }

    pub fn show(&mut self, i: usize) {
        self.shown = Some(i);
        // One large picture on the graphics card is enough: the model needs the rest.
        for (n, p) in self.pictures.iter_mut().enumerate() {
            if n != i && p.file.is_some() {
                (p.full, p.asked_full) = (None, false);
            }
        }
    }

    /// To the recycle bin, from where it can come back. The main screen goes on to the
    /// next older one.
    pub fn throw_away(&mut self, i: usize) -> Result<(), String> {
        if let Some(f) = &self.pictures[i].file {
            trash::delete(f).map_err(|e| format!("This image could not be moved to the Recycle Bin: {e}"))?;
        }
        self.leave_out(i);
        Ok(())
    }

    fn leave_out(&mut self, i: usize) {
        self.pictures.remove(i);
        match self.shown {
            Some(s) if s == i => match self.pictures.len() {
                0 => (self.shown, self.back) = (None, None),
                n => self.show(i.min(n - 1)),
            },
            Some(s) if s > i => self.shown = Some(s - 1),
            _ => {}
        }
    }

    /// Takes in what was read since the last frame.
    pub fn listen(&mut self) {
        while let Ok(r) = self.done.try_recv() {
            let at = self.pictures.iter().position(|p| p.file.as_ref() == Some(&r.file));
            let Some(i) = at else { continue };
            let p = &mut self.pictures[i];
            match r.content {
                None => p.broken = true,
                Some(Content { prompt, size, seed, took, recipe, texture, back }) => {
                    (p.prompt, p.size, p.seed, p.took, p.recipe) = (prompt, Some(size), seed, took, recipe);
                    if !r.full {
                        p.small = Some(texture);
                    } else if self.shown == Some(i) {
                        p.full = Some(texture);
                        self.back = back;
                    }
                }
            }
        }
    }

    pub fn place_of(&self, file: &Path) -> Option<usize> {
        self.pictures.iter().position(|p| p.file.as_deref() == Some(file))
    }

    pub fn want_small(&mut self, i: usize) {
        let p = &mut self.pictures[i];
        if let (None, false, Some(f)) = (&p.small, p.asked_small, &p.file) {
            p.asked_small = true;
            let _ = self.small.send(f.clone());
        }
    }

    pub fn want_full(&mut self, i: usize) {
        let p = &mut self.pictures[i];
        if let (None, false, Some(f)) = (&p.full, p.asked_full, &p.file) {
            p.asked_full = true;
            let _ = self.full.send(f.clone());
        }
    }
}

fn reader(ctx: egui::Context, out: Sender<Read>, full: bool) -> Sender<PathBuf> {
    let (ask, asked) = channel::<PathBuf>();
    std::thread::spawn(move || {
        for file in asked {
            let settings = text_in(&file, "settings");
            let content = read(&file, full).map(|(size, image)| Content {
                prompt: prompt_in(&file).unwrap_or_default(),
                size,
                seed: settings.as_deref().and_then(seed_in),
                took: settings.as_deref().and_then(took_in),
                recipe: recipe_in(&file),
                back: full.then(|| backdrop(&ctx, &image)),
                texture: ctx.load_texture(file.to_string_lossy(), image, TextureOptions::LINEAR),
            });
            if out.send(Read { file, full, content }).is_err() {
                return;
            }
            ctx.request_repaint();
        }
    });
    ask
}

/// The middle of a picture, as in the grid.
pub fn small(ctx: &egui::Context, file: &Path) -> Option<TextureHandle> {
    Some(ctx.load_texture("small", read(file, false)?.1, TextureOptions::LINEAR))
}

fn read(file: &Path, full: bool) -> Option<(Size, ColorImage)> {
    let img = image::open(file).ok()?;
    let size = Size { w: img.width(), h: img.height() };
    if full {
        return Some((size, for_screen(img.into_rgb8())));
    }
    let img = {
        let side = size.w.min(size.h);
        img.crop_imm((size.w - side) / 2, (size.h - side) / 2, side, side).thumbnail_exact(SMALL, SMALL)
    }
    .to_rgb8();
    Some((size, ColorImage::from_rgb([img.width() as usize, img.height() as usize], img.as_raw())))
}

/// A picture as it is shown: very large ones are shrunk.
pub fn for_screen(img: image::RgbImage) -> ColorImage {
    at_most(img, LARGEST)
}

/// Shrunk when a side is longer than this.
pub fn at_most(mut img: image::RgbImage, most: u32) -> ColorImage {
    let (w, h) = img.dimensions();
    if w.max(h) > most {
        let scale = most as f32 / w.max(h) as f32;
        img = image::imageops::thumbnail(&img, (w as f32 * scale) as u32, (h as f32 * scale) as u32);
    }
    ColorImage::from_rgb([img.width() as usize, img.height() as usize], img.as_raw())
}

/// The picture as a background: small, grey, blurred and very dark.
pub fn backdrop(ctx: &egui::Context, img: &ColorImage) -> TextureHandle {
    const LONG: f32 = 72.0;
    const DARK: f32 = 0.22;
    let [w, h] = img.resolution();
    let scale = LONG / w.max(h) as f32;
    let (sw, sh) = (((w as f32 * scale) as usize).max(1), ((h as f32 * scale) as usize).max(1));
    let mut grey: Vec<f32> = (0..sw * sh)
        .map(|i| {
            let c = img.pixels()[((i / sw * 2 + 1) * h / (sh * 2)) * w + (i % sw * 2 + 1) * w / (sw * 2)];
            0.3 * c.r() as f32 + 0.59 * c.g() as f32 + 0.11 * c.b() as f32
        })
        .collect();
    // Three soft passes look like one with a round brush.
    for _ in 0..3 {
        const REACH: isize = 3;
        for (dx, dy) in [(1, 0), (0, 1)] {
            grey = (0..sw * sh)
                .map(|i| {
                    let (x, y) = ((i % sw) as isize, (i / sw) as isize);
                    let at = |n: isize| {
                        let (x, y) = ((x + n * dx).clamp(0, sw as isize - 1), (y + n * dy).clamp(0, sh as isize - 1));
                        grey[y as usize * sw + x as usize]
                    };
                    (-REACH..=REACH).map(at).sum::<f32>() / (2 * REACH + 1) as f32
                })
                .collect();
        }
    }
    // There are few dark greys, so soft changes would show as steps. A little noise hides them.
    const FINE: usize = 10;
    let mut noise = 1u32;
    let pixels: Vec<u8> = (0..sw * sh * FINE * FINE)
        .map(|i| {
            let place = |i: usize, most: usize| {
                let at = ((i as f32 + 0.5) / FINE as f32 - 0.5).clamp(0.0, (most - 1) as f32);
                (at as usize, (at as usize + 1).min(most - 1), at.fract())
            };
            let ((l, r, x), (t, b, y)) = (place(i % (sw * FINE), sw), place(i / (sw * FINE), sh));
            let row = |y: usize| egui::lerp(grey[y * sw + l]..=grey[y * sw + r], x);
            noise = noise.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (egui::lerp(row(t)..=row(b), y) * DARK + (noise >> 8) as f32 / (1 << 24) as f32) as u8
        })
        .collect();
    ctx.load_texture("background", ColorImage::from_gray([sw * FINE, sh * FINE], &pixels), TextureOptions::LINEAR)
}

/// How long it took, from the same line: "..., took 72 s".
fn took_in(settings: &str) -> Option<u32> {
    settings.rsplit_once(", took ")?.1.split(' ').next()?.parse().ok()
}

/// The seed in the settings that the worker writes: "seed 123, 864 x 1152, ...".
fn seed_in(settings: &str) -> Option<u64> {
    settings.strip_prefix("seed ")?.split(',').next()?.trim().parse().ok()
}

/// The prompt that `store::save_picture` wrote into the file.
pub fn prompt_in(file: &Path) -> Option<String> {
    text_in(file, "prompt")
}

/// Images from other apps, and from before 0.30.0, have none.
fn recipe_in(file: &Path) -> Option<Recipe> {
    serde_json::from_str(&text_in(file, "recipe")?).ok()
}

/// Also takes "settings", how the picture was made.
pub fn text_in(file: &Path, what: &str) -> Option<String> {
    let reader = png::Decoder::new(BufReader::new(std::fs::File::open(file).ok()?)).read_info().ok()?;
    reader.info().utf8_text.iter().find(|t| t.keyword == what)?.get_text().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lists_reads_and_follows_the_folder() {
        let dir = std::env::temp_dir().join(format!("gallery-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let ctx = egui::Context::default();
        let texture = || ctx.load_texture("t", ColorImage::example(), TextureOptions::LINEAR);
        let size = Size { w: 32, h: 16 };
        let save = |name: &str, prompt: &str| {
            let path = dir.join(name);
            crate::store::write_png(&path, &[90; 32 * 16 * 3], 32, 16, prompt, "", "").unwrap();
            path
        };
        let first = save("1.png", "Seekor kucing, “été” 猫");
        assert_eq!(prompt_in(&first).unwrap(), "Seekor kucing, “été” 猫");
        assert_eq!(read(&first, false).unwrap().1.resolution(), [SMALL as usize; 2]);
        assert_eq!(read(&first, true).unwrap().1.resolution(), [32, 16]);
        std::fs::write(dir.join("notes.txt"), "no picture").unwrap();

        let mut g = Gallery::new(&ctx, dir.clone());
        assert_eq!((g.pictures.len(), g.shown), (1, None));
        g.add(None, "not saved".into(), size, Some(7), texture(), None);
        g.show(1);
        assert_eq!(seed_in("seed 48210377, 864 x 1152, 8 steps, model a"), Some(48210377));
        assert_eq!(seed_in("upscaled"), None);
        assert_eq!(took_in("seed 1, model a, took 72 s"), Some(72));
        assert_eq!(took_in("seed 1, took 72 s, upscaled 2 times with b"), Some(72));
        assert_eq!(took_in("seed 1, model a"), None);
        std::thread::sleep(std::time::Duration::from_millis(20));
        save("2.png", "newer");
        g.refresh();
        // The unsaved one stays, the newer file comes first, and the same one is shown.
        assert_eq!(g.pictures[0].prompt, "not saved");
        assert_eq!(g.pictures[1].file, Some(dir.join("2.png")));
        assert_eq!(g.shown, Some(2));
        std::fs::remove_file(&first).unwrap();
        g.refresh();
        assert_eq!((g.pictures.len(), g.shown), (2, None));
        // Away with the unsaved one before the shown one, then with that one too.
        g.show(1);
        g.throw_away(0).unwrap();
        assert_eq!((g.pictures.len(), g.shown), (1, Some(0)));
        g.throw_away(0).unwrap();
        assert!(!dir.join("2.png").exists() && g.pictures.is_empty() && g.shown.is_none());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
