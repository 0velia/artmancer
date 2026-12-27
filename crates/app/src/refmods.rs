//! RefMods: a few reference pictures of someone or of a look, kept in one file, for the
//! models that can take pictures along. Nothing is trained. Each one is an ordinary file in
//! `user/refmods`.
//!
//! The files are those of Nougan_Nodes for ComfyUI (Winnougan, MIT), with one more note of
//! our own. Once Qwen Image 2.1 has read the pictures, its reading is kept in the file too,
//! and the nodes for that model can open it.

use std::collections::{BTreeMap, HashMap};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use eframe::egui::{ColorImage, Context, TextureHandle, TextureOptions};
use image::imageops::{resize, FilterType};
use image::{GrayImage, RgbImage};
use safetensors::tensor::{Dtype, SafeTensors, TensorView};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::costume::Whom;
use crate::{gallery, sizes};

/// As many as the models take at once.
pub const MOST: usize = 10;
/// Pixels of each picture, as in Nougan's files.
const PIXELS: u32 = 1 << 20;
/// With fewer pixels than this, a picture is worth a warning.
const SMALL: u32 = 600_000;
/// The same for a part of one: a face alone needs fewer.
const SMALL_PART: u32 = 150_000;
const OURS: &str = "artmancer_refmod";
const QWEN: &str = "nougan_qwen21";
/// Longest side of the picture on a card.
const CARD: u32 = 400;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    #[default]
    Character,
    Hairstyle,
    Clothing,
    Light,
    Style,
}

impl Kind {
    pub fn name(self) -> &'static str {
        match self {
            Self::Character => "Character",
            Self::Hairstyle => "Hairstyle",
            Self::Clothing => "Clothing",
            Self::Light => "Light",
            Self::Style => "Style",
        }
    }
}

/// Our own note in the file.
#[derive(Default, Serialize, Deserialize)]
#[serde(default)]
struct Note {
    version: u32,
    name: String,
    kind: Kind,
    #[serde(skip_serializing_if = "Option::is_none")]
    whom: Option<Whom>,
}

/// What a card shows.
#[derive(Clone, Debug, PartialEq)]
pub struct RefMod {
    pub file: PathBuf,
    pub name: String,
    pub kind: Kind,
    /// A character's, so that Gambit deals matching outfits.
    pub whom: Option<Whom>,
    pub pictures: usize,
    /// Whether only a part of its first picture counts.
    pub masked: bool,
}

impl RefMod {
    /// "Character, 6 pictures"
    pub fn about(&self) -> String {
        let s = if self.pictures == 1 { "" } else { "s" };
        format!("{}, {} picture{s}", self.kind.name(), self.pictures)
    }
}

/// What the VAE of Qwen Image 2.1 made of a picture: its shape, and 32-bit numbers.
#[derive(Clone, PartialEq)]
pub struct Latent {
    pub shape: Vec<usize>,
    pub bytes: Vec<u8>,
}

#[derive(Clone)]
pub struct Page {
    pub picture: RgbImage,
    pub latent: Option<Latent>,
    /// Where it came from, unless it was in a RefMod: a part of it is sharper from there.
    pub from: Option<PathBuf>,
    /// White where it counts, in the size of the picture.
    pub mask: Option<GrayImage>,
    /// The user made the mask just now, or it came along with the picture.
    pub by_hand: bool,
}

/// How masks are called that lie beside a picture, as OneTrainer does it: `photo.jpg` has
/// `photo-masklabel.png`.
const MASK: &str = "-masklabel";

pub fn is_mask_file(file: &Path) -> bool {
    file.file_stem().is_some_and(|s| s.to_string_lossy().to_lowercase().ends_with(MASK))
}

/// The one that lies beside this picture, in its size.
fn mask_beside(file: &Path, w: u32, h: u32) -> Option<GrayImage> {
    let mask = file.with_file_name(format!("{}{MASK}.png", file.file_stem()?.to_string_lossy()));
    let mask = resize(&gallery::open(&mask).ok()?.into_luma8(), w, h, FilterType::Triangle);
    worth_it(mask)
}

/// Nothing or everything is no mask.
pub fn worth_it(mask: GrayImage) -> Option<GrayImage> {
    (mask.iter().any(|v| *v >= 128) && mask.iter().any(|v| *v < 128)).then_some(mask)
}

impl Page {
    /// A picture of the user, in the size that the models are used to. Also returns
    /// whether it was small before.
    pub fn open(file: &Path) -> Result<(Self, bool), String> {
        let img = solid(file)?;
        let small = img.width() * img.height() < SMALL;
        let picture = fitted(img);
        let mask = mask_beside(file, picture.width(), picture.height());
        Ok((Self { picture, latent: None, from: Some(file.into()), by_hand: mask.is_some(), mask }, small))
    }

    /// A picture that the app itself made.
    pub fn of(img: RgbImage, mask: Option<GrayImage>) -> Self {
        let picture = fitted(img);
        let mask = mask.map(|m| resize(&m, picture.width(), picture.height(), FilterType::Triangle)).and_then(worth_it);
        Self { picture, latent: None, from: None, by_hand: false, mask }
    }

    /// Only a part of it, given in shares of its sides: left, top, right and bottom. Also
    /// returns whether that part was small.
    pub fn part(&self, [left, top, right, bottom]: [f32; 4]) -> (Self, bool) {
        let whole = self.from.as_ref().and_then(|f| solid(f).ok()).unwrap_or_else(|| self.picture.clone());
        let (w, h) = (whole.width() as f32, whole.height() as f32);
        let (x, y) = ((left * w) as u32, (top * h) as u32);
        let (pw, ph) = ((((right - left) * w) as u32).max(1), (((bottom - top) * h) as u32).max(1));
        let part = image::imageops::crop_imm(&whole, x, y, pw, ph).to_image();
        let small = part.width() * part.height() < SMALL_PART;
        let picture = fitted(part);
        let mask = self.mask.as_ref().and_then(|m| {
            let (w, h) = (m.width() as f32, m.height() as f32);
            let (pw, ph) = ((((right - left) * w) as u32).max(1), (((bottom - top) * h) as u32).max(1));
            let part = image::imageops::crop_imm(m, (left * w) as u32, (top * h) as u32, pw, ph).to_image();
            worth_it(resize(&part, picture.width(), picture.height(), FilterType::Triangle))
        });
        (Self { picture, latent: None, from: None, by_hand: self.by_hand && mask.is_some(), mask }, small)
    }

    /// For looking at: what doesn't count is dark.
    pub fn shown(&self) -> RgbImage {
        let mut img = self.picture.clone();
        if let Some(mask) = &self.mask {
            for (p, m) in img.pixels_mut().zip(mask.iter()) {
                p.0 = p.0.map(|v| (v as u32 * (64 + *m as u32 * 3 / 4) / 255) as u8);
            }
        }
        img
    }
}

/// A picture as it is, with white where it is clear.
fn solid(file: &Path) -> Result<RgbImage, String> {
    let img = gallery::open(file).map_err(|e| format!("{} can't be read: {e}", file_name(file)))?;
    let mut img = img.into_rgba8();
    // Clear parts are white, as everywhere in the app.
    for p in img.pixels_mut().filter(|p| p.0[3] < 255) {
        let solid = p.0[3] as f32 / 255.0;
        p.0 = p.0.map(|v| (v as f32 * solid + 255.0 * (1.0 - solid)).round() as u8);
    }
    Ok(image::DynamicImage::ImageRgba8(img).into_rgb8())
}

fn fitted(img: RgbImage) -> RgbImage {
    let (w, h) = sizes::with_shape(img.width(), img.height(), PIXELS);
    if (w, h) == img.dimensions() { img } else { resize(&img, w, h, FilterType::Lanczos3) }
}

pub fn file_name(file: &Path) -> String {
    file.file_name().unwrap_or_default().to_string_lossy().into_owned()
}

/// A whole one, to look into or to change.
#[derive(Clone)]
pub struct Album {
    pub name: String,
    pub kind: Kind,
    pub whom: Option<Whom>,
    pub pages: Vec<Page>,
}

impl Album {
    /// Also one of Nougan's files for another model, as long as its pictures are inside.
    pub fn open(file: &Path) -> Result<Self, String> {
        let bytes = std::fs::read(file).map_err(|e| format!("This RefMod can't be read: {e}"))?;
        let broken = |e| format!("{} is not a RefMod: {e}", file_name(file));
        let (_, header) = SafeTensors::read_metadata(&bytes).map_err(broken)?;
        let all = SafeTensors::deserialize(&bytes).map_err(broken)?;
        let notes = header.metadata().clone().unwrap_or_default();
        let (name, kind, whom) = named(&notes, file);
        // Its pictures are only small copies, for the text encoder.
        if notes.contains_key("nougan_krea2") {
            return Err(format!("{} was made for Krea 2 and only has tiny copies of its pictures. Make a new RefMod from the original ones.", file_name(file)));
        }
        let mut pages = Vec::new();
        while let Ok(t) = all.tensor(&format!("img_{}", pages.len())) {
            let [1, h, w, 3] = *t.shape() else { break };
            let Some(img) = RgbImage::from_raw(w as u32, h as u32, t.data().to_vec()).filter(|_| t.dtype() == Dtype::U8 && w * h > 0) else { break };
            let picture = fitted_unless_right(img);
            let latent = all.tensor(&format!("lat_{}", pages.len())).ok();
            // Only if it belongs to exactly this picture.
            let latent = latent.filter(|l| notes.contains_key(QWEN) && l.dtype() == Dtype::F32 && l.shape() == [1, 64, picture.height() as usize / 16, picture.width() as usize / 16]);
            let mask = all.tensor(&format!("mask_{}", pages.len())).ok().filter(|t| t.dtype() == Dtype::U8 && t.shape() == [1, picture.height() as usize, picture.width() as usize]);
            let mask = mask.and_then(|t| GrayImage::from_raw(picture.width(), picture.height(), t.data().to_vec()));
            pages.push(Page { mask, latent: latent.map(|l| Latent { shape: l.shape().to_vec(), bytes: l.data().to_vec() }), picture, from: None, by_hand: false });
            if pages.len() == MOST {
                break;
            }
        }
        if pages.is_empty() {
            let refmod = notes.keys().any(|k| k.starts_with("nougan_"));
            return Err(if refmod { format!("{} has no pictures inside, only what one other model made of them, so it can't be used here.", file_name(file)) } else { format!("{} is not a RefMod.", file_name(file)) });
        }
        Ok(Self { name, kind, whom, pages })
    }

    /// Whole or not at all: an older file stays until the new one is there.
    pub fn save(&self, file: &Path) -> Result<(), String> {
        let sizes: Vec<_> = self.pages.iter().map(|p| [p.picture.width(), p.picture.height()]).collect();
        let note = Note { version: 1, name: self.name.clone(), kind: self.kind, whom: self.whom };
        let mut notes = HashMap::from([(OURS.to_string(), serde_json::to_string(&note).expect("plain data"))]);
        let read = self.pages.iter().all(|p| p.latent.is_some());
        if read {
            let theirs = json!({
                "format": "nougan_qwen21_refmod", "version": 1, "name": self.name, "count": self.pages.len(), "sizes": sizes,
                "latent_channels": 64, "downscale": 16, "resolution": 1024,
            });
            notes.insert(QWEN.into(), theirs.to_string());
        }
        let mut tensors = BTreeMap::new();
        for (i, p) in self.pages.iter().enumerate() {
            let shape = vec![1, p.picture.height() as usize, p.picture.width() as usize, 3];
            tensors.insert(format!("img_{i}"), TensorView::new(Dtype::U8, shape, p.picture.as_raw()).expect("the size is right"));
            if let Some(m) = &p.mask {
                let shape = vec![1, m.height() as usize, m.width() as usize];
                tensors.insert(format!("mask_{i}"), TensorView::new(Dtype::U8, shape, m.as_raw()).expect("the size is right"));
            }
            if let Some(l) = &p.latent {
                tensors.insert(format!("lat_{i}"), TensorView::new(Dtype::F32, l.shape.clone(), &l.bytes).map_err(|e| e.to_string())?);
            }
        }
        let failed = |e: String| format!("The RefMod could not be saved: {e}");
        if let Some(folder) = file.parent() {
            std::fs::create_dir_all(folder).map_err(|e| failed(e.to_string()))?;
        }
        let new = file.with_extension("new");
        safetensors::serialize_to_file(tensors, Some(notes), &new).map_err(|e| failed(e.to_string()))?;
        std::fs::rename(&new, file).map_err(|e| {
            let _ = std::fs::remove_file(&new);
            failed(e.to_string())
        })
    }
}

/// Files from elsewhere can have any size.
fn fitted_unless_right(img: RgbImage) -> RgbImage {
    let step = krea2::qwen21_pipeline::EDIT_STEP as u32;
    let (w, h) = img.dimensions();
    let right = w % step == 0 && h % step == 0 && (PIXELS / 2..=PIXELS / 4 * 5).contains(&(w * h));
    if right { img } else { fitted(img) }
}

fn named(notes: &HashMap<String, String>, file: &Path) -> (String, Kind, Option<Whom>) {
    let usual = || file.file_stem().unwrap_or_default().to_string_lossy().into_owned();
    if let Some(note) = notes.get(OURS).and_then(|n| serde_json::from_str::<Note>(n).ok()) {
        return (if note.name.is_empty() { usual() } else { note.name }, note.kind, note.whom.filter(|_| note.kind == Kind::Character));
    }
    let theirs = notes.iter().find(|(k, _)| k.starts_with("nougan_")).and_then(|(_, n)| serde_json::from_str::<Value>(n).ok());
    let name = theirs.and_then(|t| Some(t.get("name")?.as_str()?.to_string())).filter(|n| !n.trim().is_empty());
    (name.unwrap_or_else(usual), Kind::Character, None)
}

/// Only the start of the file: what is in it, and where that is.
fn header(file: &Path) -> Option<(u64, Value)> {
    let mut f = std::fs::File::open(file).ok()?;
    let mut long = [0; 8];
    f.read_exact(&mut long).ok()?;
    let long = u64::from_le_bytes(long);
    if long > 10_000_000 {
        return None;
    }
    let mut text = vec![0; long as usize];
    f.read_exact(&mut text).ok()?;
    Some((8 + long, serde_json::from_slice(&text).ok()?))
}

/// The trigger words that a LoRA carries in its own notes, if whoever made it left some.
pub fn trigger_in(lora: &Path) -> Option<String> {
    let (_, header) = header(lora)?;
    let words = header.get("__metadata__")?.get("modelspec.trigger_phrase")?.as_str()?.trim().to_string();
    (!words.is_empty() && words.len() <= 500).then_some(words)
}

fn look_at(file: PathBuf) -> Option<RefMod> {
    let (_, header) = header(&file)?;
    let notes = header.get("__metadata__").and_then(|m| serde_json::from_value(m.clone()).ok()).unwrap_or_default();
    let (name, kind, whom) = named(&notes, &file);
    let pictures = (0..MOST).take_while(|i| header.get(format!("img_{i}")).is_some()).count();
    let masked = header.get("mask_0").is_some();
    (pictures > 0).then_some(RefMod { file, name, kind, whom, pictures, masked })
}

/// The first picture, small, without reading the others.
fn card(file: &Path) -> Option<ColorImage> {
    use std::io::{Seek, SeekFrom};
    let (start, header) = header(file)?;
    let first = header.get("img_0")?;
    let shape: Vec<usize> = serde_json::from_value(first.get("shape")?.clone()).ok()?;
    let [1, h, w, 3] = shape[..] else { return None };
    let from = first.get("data_offsets")?.get(0)?.as_u64()?;
    let mut f = std::fs::File::open(file).ok()?;
    if f.metadata().ok()?.len() < start + from + (w * h * 3) as u64 {
        return None;
    }
    f.seek(SeekFrom::Start(start + from)).ok()?;
    let mut pixels = vec![0; w * h * 3];
    f.read_exact(&mut pixels).ok()?;
    Some(gallery::at_most(RgbImage::from_raw(w as u32, h as u32, pixels)?, CARD))
}

/// The user's own collection: every RefMod in one folder.
pub struct Shelf {
    folder: PathBuf,
    /// By name.
    pub all: Vec<RefMod>,
    pub search: String,
    /// Only these, or both.
    pub only: Option<Kind>,
    cards: HashMap<PathBuf, TextureHandle>,
    spent: Duration,
}

impl Shelf {
    pub fn new(folder: PathBuf) -> Self {
        let mut shelf = Self { folder, all: Vec::new(), search: String::new(), only: None, cards: HashMap::new(), spent: Duration::ZERO };
        shelf.look();
        shelf
    }

    /// Whatever is there now: files may come and go outside of the app.
    pub fn look(&mut self) {
        let files = std::fs::read_dir(&self.folder).into_iter().flatten().flatten().map(|f| f.path());
        self.all = files.filter(|f| is_refmod_file(f)).filter_map(look_at).collect();
        self.all.sort_by_cached_key(|r| (r.name.to_lowercase(), r.file.clone()));
        self.cards.clear();
    }

    pub fn called(&self, file: &str) -> Option<&RefMod> {
        self.all.iter().find(|r| file_name(&r.file) == file)
    }

    pub fn matching(&self) -> Vec<RefMod> {
        let words: Vec<_> = self.search.split_whitespace().map(str::to_lowercase).collect();
        let fits = |r: &&RefMod| self.only.is_none_or(|k| k == r.kind) && words.iter().all(|w| r.name.to_lowercase().contains(w));
        self.all.iter().filter(fits).cloned().collect()
    }

    /// Saves it as the file `old`, or as a new one. Returns the name of its file.
    pub fn save(&mut self, album: &Album, old: Option<&Path>) -> Result<String, String> {
        let file = old.map_or_else(|| self.free(&album.name), Path::to_path_buf);
        album.save(&file)?;
        self.look();
        Ok(file_name(&file))
    }

    /// A copy of a file from elsewhere, which itself is only read.
    pub fn add(&mut self, file: &Path) -> Result<String, String> {
        if file.parent().is_some_and(|f| f == self.folder) {
            self.look();
            return Ok(file_name(file));
        }
        self.save(&Album::open(file)?, None)
    }

    pub fn delete(&mut self, file: &Path) -> Result<(), String> {
        trash::delete(file).map_err(|e| format!("This RefMod could not be deleted: {e}"))?;
        self.look();
        Ok(())
    }

    /// A file name that is not taken, close to the name of the RefMod.
    fn free(&self, name: &str) -> PathBuf {
        let safe: String = name.chars().map(|c| if c.is_alphanumeric() || " -_".contains(c) { c } else { '_' }).take(60).collect();
        let safe = if safe.trim().is_empty() { "RefMod" } else { safe.trim() };
        let numbered = (2..).map(|n| format!("{safe} {n}"));
        std::iter::once(safe.to_string()).chain(numbered).map(|n| self.folder.join(n + ".safetensors")).find(|f| !f.exists()).expect("there is no end of numbers")
    }

    /// `None` until a later frame when many are new.
    pub fn card(&mut self, ctx: &Context, file: &Path) -> Option<&TextureHandle> {
        if !self.cards.contains_key(file) {
            if self.spent >= Duration::from_millis(10) {
                ctx.request_repaint();
                return None;
            }
            let start = Instant::now();
            let picture = card(file).unwrap_or_else(|| ColorImage::filled([1, 1], crate::theme::RAISED));
            self.cards.insert(file.to_path_buf(), ctx.load_texture("refmod", picture, TextureOptions::LINEAR));
            self.spent += start.elapsed();
        }
        self.cards.get(file)
    }

    /// For each frame. Forgets the cards that are far away: the models need the graphics card.
    pub fn tidy(&mut self, seen: &[RefMod], used: Option<&Path>) {
        self.spent = Duration::ZERO;
        if self.cards.len() > 60 {
            self.cards.retain(|f, _| used == Some(f) || seen.iter().any(|r| r.file == *f));
        }
    }
}

pub fn is_refmod_file(file: &Path) -> bool {
    file.extension().is_some_and(|e| e.eq_ignore_ascii_case("safetensors"))
}

/// The one to use for an image.
#[derive(Clone)]
pub struct Use {
    pub file: PathBuf,
    pub name: String,
    pub kind: Kind,
    /// How much of the way to the image it is seen, from 0 to 1. For light, how much of it.
    pub strength: f64,
    /// How many times Krea 2 looks at it, if the user chose that.
    pub likeness: Option<usize>,
}

/// How many times Krea 2 can look at a picture.
pub const LIKENESS: std::ops::RangeInclusive<usize> = 1..=6;

/// The usual number, where `lora` is the LoRA's own. With a mask nothing else comes along,
/// so a closer look only brings the face closer.
pub fn usual_likeness(lora: usize, masked: bool) -> usize {
    if masked { lora.max(4) } else { lora }
}

/// The prompt with a line in front that says what the pictures of a RefMod are for. They
/// have the numbers from `first` on. Whoever names one of them knows better.
pub fn told(prompt: &str, name: &str, kind: Kind, first: usize, count: usize) -> String {
    let mut named = false;
    krea2::qwen21_pipeline::rename(prompt, |n| {
        named |= (first..first + count).contains(&n);
        String::new()
    });
    if named || count == 0 {
        return prompt.to_string();
    }
    let all: Vec<String> = (first..first + count).map(|n| format!("<image_{n}>")).collect();
    let all = match &all[..] {
        [one] => one.clone(),
        [before @ .., last] => format!("{} and {last}", before.join(", ")),
        [] => unreachable!("checked above"),
    };
    let line = match kind {
        // Without this, several pictures can become several copies of the same person.
        Kind::Character if count > 1 => format!("The main character of the new image is {name}. {all} are different views of this one character, not different characters. Keep the same identity and face, and show {name} only once.", name = name.trim()),
        Kind::Character => format!("The main character of the new image is {}, exactly the one shown in {all}. Keep the same identity and face.", name.trim()),
        Kind::Hairstyle => format!("Give the main character of the new image the hairstyle shown in {all}: the same cut, length, colour and texture. Take only the hair from there, not the face, clothes, light or place."),
        Kind::Clothing => format!("Dress the main character of the new image in the clothing style shown in {all}: the same kind of cut, materials, colours and details. Take only the clothes from there, not the person, light or place."),
        Kind::Light => format!("Light the new image exactly like {all}: the same exposure, brightness, contrast, hardness and direction of light, and colour of light. Take only the light from there, not the people, clothes, things or places."),
        Kind::Style => format!("Make the new image in the visual style of {all}: the same technique, colours and light. Take only the style from there, not the people, things or places."),
    };
    format!("{line} {}", prompt.trim())
}

/// Whether the prompt says the name, in whole words. Capitals don't matter.
pub fn says(prompt: &str, name: &str) -> bool {
    let words = |s: &str| s.to_lowercase().split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).map(String::from).collect::<Vec<_>>();
    let (prompt, name) = (words(prompt), words(name));
    name.is_empty() || prompt.windows(name.len()).any(|w| w == name)
}

/// Whether the prompt is empty or only the name.
pub fn is_only(prompt: &str, name: &str) -> bool {
    let count = |s: &str| s.split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).count();
    count(prompt) == 0 || count(prompt) == count(name) && says(prompt, name)
}

/// With the name at the start, unless the prompt says it already.
pub fn with_name(prompt: &str, name: &str) -> String {
    match prompt.trim() {
        "" => name.into(),
        _ if says(prompt, name) => prompt.into(),
        words => format!("{name}, {words}"),
    }
}

/// The description of a person with their name in it. Where the user chose no framing, it only says
/// "portrait", and that alone made every image a close-up.
pub fn introduced(words: &str, name: &str) -> String {
    const OF: &str = "portrait of ";
    if let Some((before, who)) = words.split_once(&format!(", {OF}")) {
        return format!("{before} of {name}, {who}");
    }
    match words.split_once(OF) {
        Some((before, who)) => format!("{before}{OF}{name}, {who}"),
        None => format!("{name}, {words}"),
    }
}

/// What the model that writes prompts must know of a RefMod. It can't see the pictures, and
/// would make up another face for them.
pub fn for_writer(name: &str, kind: Kind) -> String {
    let name = name.trim();
    match kind {
        Kind::Character => format!("{name} is a character that the image model knows from pictures you cannot see. Whoever the idea is mainly about is {name}, so write the name {name} in your first sentence. Write only what {name} does and feels, where that is, and what the light is like. Never describe the face, eyes, skin, age or body of {name}, not even with one word such as pale or slim: they are known already, and other words would turn {name} into somebody else. Leave out the hair too, unless the idea names it: then keep it, in the same words. Write of clothes only when the idea does. Keep the framing of the idea: a portrait stays a portrait, with the face large in the picture."),
        Kind::Hairstyle => "The image model knows the hairstyle of the main character from pictures you cannot see. Leave the hair out of your paragraph.".into(),
        Kind::Clothing => "The image model knows the clothes of the main character from pictures you cannot see. Leave the clothes out of your paragraph.".into(),
        Kind::Light => "The image model knows the light from pictures you cannot see. Leave light, shadow and brightness out of your paragraph, and describe only what is there.".into(),
        Kind::Style => "The image model knows the medium, colours and light from pictures you cannot see. Leave all three out of your paragraph, also in its first words, unless the idea names them, and describe only who and what is there.".into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_the_name_in_the_prompt() {
        assert!(says("At night, old knight's horse", "Old Knight"));
        assert!(says("Bram eats noodles", " Bram "));
        assert!(!says("a brambleberry pie", "Bram"));
        assert!(!says("", "Bram"));
        assert!(is_only("", "Bram") && is_only(" old knight. ", "Old Knight") && !is_only("Bram runs", "Bram") && !is_only("a duck", "Old Knight"));
        assert_eq!(introduced("A photograph, portrait of a man, he laughs.", "Bram"), "A photograph of Bram, a man, he laughs.");
        assert_eq!(introduced("A photograph, full-body portrait of a man, he laughs.", "Bram"), "A photograph, full-body portrait of Bram, a man, he laughs.");
        assert_eq!(introduced("a man dressed as a pirate", "Bram"), "Bram, a man dressed as a pirate");
    }

    fn folder(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("refmods-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn page(w: u32, h: u32, latent: bool) -> Page {
        let shape = vec![1, 64, h as usize / 16, w as usize / 16];
        let bytes = 0.5f32.to_le_bytes().repeat(shape.iter().product());
        Page { picture: RgbImage::from_pixel(w, h, image::Rgb([200, 100, 50])), latent: latent.then_some(Latent { shape, bytes }), from: None, mask: None, by_hand: false }
    }

    #[test]
    fn takes_a_part_of_a_picture() {
        let mut whole = page(1024, 1024, true);
        for (x, y, p) in whole.picture.enumerate_pixels_mut() {
            *p = if (256..768).contains(&x) && y < 512 { image::Rgb([250, 0, 0]) } else { image::Rgb([0, 0, 250]) };
        }
        let (part, small) = whole.part([0.25, 0.0, 0.75, 0.5]);
        assert_eq!(part.picture.dimensions(), (1024, 1024));
        assert!(part.latent.is_none() && !small);
        assert!(part.picture.pixels().all(|p| p.0[0] > 200 && p.0[2] < 50));
        assert!(whole.part([0.4, 0.4, 0.5, 0.5]).1);
    }

    #[test]
    fn takes_the_mask_beside_a_picture() {
        let dir = folder("mask");
        let photo = dir.join("Old Knight.jpg");
        page(1024, 1536, false).picture.save(&photo).unwrap();
        assert!(Page::open(&photo).unwrap().0.mask.is_none());
        let mask = dir.join("Old Knight-masklabel.png");
        assert!(is_mask_file(&mask) && !is_mask_file(&photo));
        // Half as large, as some tools write them.
        let white = |x: u32, y: u32| (128..384).contains(&x) && y < 256;
        GrayImage::from_fn(512, 768, |x, y| image::Luma([if white(x, y) { 255 } else { 0 }])).save(&mask).unwrap();
        let first = Page::open(&photo).unwrap().0;
        assert_eq!(first.mask.as_ref().unwrap().dimensions(), first.picture.dimensions());
        let (dark, bright) = (first.shown(), &first.picture);
        assert!(dark.get_pixel(5, 1000).0[0] < 60 && dark.get_pixel(400, 100) == bright.get_pixel(400, 100));

        // It survives being saved, and being cut.
        let file = dir.join("knight.safetensors");
        let album = Album { name: "Old Knight".into(), kind: Kind::Character, whom: None, pages: vec![first, page(832, 1248, false)] };
        album.save(&file).unwrap();
        let back = Album::open(&file).unwrap();
        assert!(back.pages[0].mask == album.pages[0].mask && back.pages[1].mask.is_none());
        assert!(look_at(file).unwrap().masked);
        let (part, _) = back.pages[0].part([0.0, 0.0, 1.0, 0.5]);
        assert_eq!(part.mask.unwrap().dimensions(), part.picture.dimensions());
        assert!(back.pages[0].part([0.3, 0.05, 0.6, 0.3]).0.mask.is_none());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn finds_the_trigger_in_a_lora() {
        let dir = folder("trigger");
        let file = dir.join("a.safetensors");
        let save = |notes: Option<HashMap<String, String>>| {
            let t = TensorView::new(Dtype::U8, vec![1], &[0]).unwrap();
            safetensors::serialize_to_file([("x", t)], notes, &file).unwrap();
            trigger_in(&file)
        };
        assert_eq!(save(Some(HashMap::from([("modelspec.trigger_phrase".into(), " sks person ".into())]))).as_deref(), Some("sks person"));
        assert!(save(None).is_none() && save(Some(HashMap::from([("modelspec.trigger_phrase".into(), "".into())]))).is_none());
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// As Nougan's nodes write it.
    fn theirs(file: &Path, key: &str, pictures: bool) {
        let p = page(832, 1248, true);
        let l = p.latent.unwrap();
        let mut tensors = vec![("lat_0", TensorView::new(Dtype::F32, l.shape, &l.bytes).unwrap())];
        if pictures {
            tensors.push(("img_0", TensorView::new(Dtype::U8, vec![1, 1248, 832, 3], p.picture.as_raw()).unwrap()));
        }
        let note = json!({"format": format!("{key}_refmod"), "version": 1, "name": "Old Knight", "count": 1, "sizes": [[832, 1248]], "latent_channels": 64, "downscale": 16, "resolution": 1024});
        safetensors::serialize_to_file(tensors, Some(HashMap::from([(key.to_string(), note.to_string())])), file).unwrap();
    }

    #[test]
    fn takes_nougans_files_and_leaves_them_alone() {
        let (dir, home) = (folder("theirs"), folder("home"));
        let file = dir.join("KNIGHT.safetensors");
        theirs(&file, QWEN, true);
        let before = std::fs::read(&file).unwrap();
        let mut shelf = Shelf::new(home.clone());
        assert_eq!(shelf.add(&file).unwrap(), "Old Knight.safetensors");
        assert_eq!(shelf.add(&file).unwrap(), "Old Knight 2.safetensors");
        assert_eq!(std::fs::read(&file).unwrap(), before);
        let r = shelf.called("Old Knight.safetensors").unwrap();
        assert_eq!((r.name.as_str(), r.about().as_str()), ("Old Knight", "Character, 1 picture"));
        let copy = Album::open(&r.file).unwrap();
        assert!(copy.pages[0].latent.is_some());
        assert!(card(&r.file).unwrap().resolution()[1] <= CARD as usize);

        // One for another model still has pictures, but what that model made of them goes.
        theirs(&file, "nougan_fibo2", true);
        assert!(Album::open(&file).unwrap().pages[0].latent.is_none());
        theirs(&file, "nougan_krea2", true);
        assert!(Album::open(&file).err().unwrap().contains("tiny copies"));
        theirs(&file, "nougan_flux3", false);
        assert!(Album::open(&file).err().unwrap().contains("no pictures inside"));
        std::fs::write(&file, "something else").unwrap();
        assert!(shelf.add(&file).is_err());
        assert_eq!(shelf.all.len(), 2);
        std::fs::remove_dir_all(dir).unwrap();
        std::fs::remove_dir_all(home).unwrap();
    }

    #[test]
    fn keeps_what_was_saved() {
        let home = folder("own");
        let mut shelf = Shelf::new(home.clone());
        let mut album = Album { name: "Neon: Rain/Night".into(), kind: Kind::Style, whom: None, pages: vec![page(1024, 1024, false), page(832, 1248, true)] };
        let name = shelf.save(&album, None).unwrap();
        assert_eq!(name, "Neon_ Rain_Night.safetensors");
        let file = shelf.called(&name).unwrap().file.clone();
        let notes = |f: &Path| header(f).unwrap().1["__metadata__"].clone();
        // Not for ComfyUI before every picture was read.
        assert!(notes(&file).get(QWEN).is_none());
        album.pages[0].latent = page(1024, 1024, true).latent;
        shelf.save(&album, Some(&file)).unwrap();
        let theirs: Value = serde_json::from_str(notes(&file)[QWEN].as_str().unwrap()).unwrap();
        assert_eq!(theirs["sizes"], json!([[1024, 1024], [832, 1248]]));
        assert_eq!((shelf.all.len(), shelf.all[0].kind, shelf.all[0].pictures), (1, Kind::Style, 2));
        // Whom the cards dress is only kept for a character.
        for (kind, whom) in [(Kind::Character, Some(Whom::Man)), (Kind::Style, None)] {
            shelf.save(&Album { kind, whom: Some(Whom::Man), ..album.clone() }, Some(&file)).unwrap();
            assert_eq!((shelf.all[0].whom, Album::open(&file).unwrap().whom), (whom, whom));
        }
        shelf.save(&album, Some(&file)).unwrap();
        assert_eq!(shelf.all[0].name, "Neon: Rain/Night");
        let again = Album::open(&file).unwrap();
        assert!(again.pages.iter().zip(&album.pages).all(|(a, b)| a.picture == b.picture && a.latent == b.latent));
        shelf.only = Some(Kind::Character);
        assert!(shelf.matching().is_empty());
        (shelf.only, shelf.search) = (None, "rain NEON".into());
        assert_eq!(shelf.matching().len(), 1);
        std::fs::remove_dir_all(home).unwrap();
    }

    #[test]
    fn the_name_is_written_once() {
        assert_eq!(with_name("", "Br4m"), "Br4m");
        assert_eq!(with_name(" cooks noodles", "Br4m"), "Br4m, cooks noodles");
        assert_eq!(with_name("noodles by br4m", "Br4m"), "noodles by br4m");
    }

    #[test]
    fn says_what_the_pictures_are_for() {
        let who = told("he eats noodles", "Old Knight", Kind::Character, 2, 3);
        assert_eq!(who, "The main character of the new image is Old Knight. <image_2>, <image_3> and <image_4> are different views of this one character, not different characters. Keep the same identity and face, and show Old Knight only once. he eats noodles");
        assert!(told("a woman", "Braids", Kind::Hairstyle, 1, 2).contains("hairstyle shown in <image_1> and <image_2>: "));
        assert!(told("a woman", "Raincoats", Kind::Clothing, 1, 1).contains("clothing style shown in <image_1>: "));
        assert!(told("a cat", "Flash", Kind::Light, 1, 1).contains("exactly like <image_1>: "));
        assert!(told("a cat", "Rain", Kind::Style, 1, 1).contains("style of <image_1>: "));
        let own = "the knight from <image_3> eats noodles";
        assert_eq!(told(own, "Old Knight", Kind::Character, 2, 3), own);
        assert_ne!(told(own, "Old Knight", Kind::Character, 4, 1), own);
    }
}
