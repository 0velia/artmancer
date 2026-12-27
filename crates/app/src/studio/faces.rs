//! The Splicer makes a new person: parts of several faces are put together, a model paints a clean
//! portrait of whoever that is, then the other angles, and all of it becomes a RefMod.

use std::collections::BTreeMap;
use std::io::{Cursor, Read, Seek, Write};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{channel, Receiver};
use std::sync::Arc;

use cutout::Wanted;
use eframe::egui::{self, Align, Align2, Color32, Context, FontId, Key, Layout, Pos2, Rect, RichText, Sense, Stroke, StrokeKind, TextureHandle, TextureOptions, UiBuilder, Vec2};
use image::{ImageFormat, RgbImage};
use serde::{Deserialize, Serialize};

use super::mix::{self, Part, Source};
use super::{Fill, Making};
use crate::app::{action, choices, dropdown, fit, icon_button};
use crate::costume::Whom;
use crate::finder::{Faces, Masks};
use crate::models::Family;
use crate::refmods::{Album, Kind, Page};
use crate::sizes::Size;
use crate::{gallery, icons, store, theme};

/// As many faces as fit beside each other, and as anybody can still tell apart.
const MOST: usize = 4;
/// Without it, Qwen Image makes faces that look airbrushed.
const SKIN: &str = "A sharp, unretouched photo with real skin: visible pores, fine lines, tiny hairs, small spots and uneven colour, no smoothing and no blur.";
const SIZE: Size = Size { w: 832, h: 1216 };
/// Of a face that is made again from the front.
const HEADSHOT: Size = Size { w: 1024, h: 1280 };
const STRAIGHT: &str = "A close-up headshot photo of the person in <image_1>, seen exactly from the front: the head upright, the face turned straight to the camera, both eyes open and looking into the lens, both halves of the face equally visible. It is the same person and must be recognised at once: the same shape of the face, the same eyes, eyebrows, nose, lips and jaw, the same skin, age, hair colour and hairstyle. No hair over the face, no glasses. Neutral expression, mouth closed, natural skin with its fine detail, soft, even light, plain light grey background.";
/// Larger ones don't make a better face.
const SHARP: u32 = 2048;
/// A face that looks further to the side than this has parts that can't be seen well.
const ASIDE: f32 = 0.3;
/// From here on, a picture from the front is worth it.
const TURNED: f32 = 0.12;
const LEFT: f32 = 480.0;
const RIGHT: f32 = 300.0;
const NAMES: f32 = 56.0;
const GAP: f32 = 6.0;

/// What is made from the new face, in the order of the RefMod's pictures. A mannequin only takes
/// the first three.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Dish {
    Portrait,
    Front,
    Turned,
    Half,
    Profile,
}

impl Dish {
    const ALL: [Dish; 5] = [Dish::Portrait, Dish::Front, Dish::Turned, Dish::Half, Dish::Profile];

    fn name(self) -> &'static str {
        match self {
            Dish::Portrait => "Portrait",
            Dish::Front => "Front",
            Dish::Turned => "Turned",
            Dish::Profile => "Side",
            Dish::Half => "Half body",
        }
    }

    fn file(self) -> &'static str {
        match self {
            Dish::Portrait => "portrait.png",
            Dish::Front => "front.png",
            Dish::Turned => "turned.png",
            Dish::Profile => "side.png",
            Dish::Half => "half.png",
        }
    }

    /// What the model is asked for. The portrait is made of the parts, all others of the portrait.
    fn words(self, whom: Option<Whom>) -> String {
        let (who, their) = match whom {
            Some(Whom::Woman) => ("woman", "her"),
            Some(Whom::Man) => ("man", "his"),
            None => ("person", "their"),
        };
        let how = match self {
            Dish::Portrait => return format!("A photo portrait of the {who} in <image_1>, frontal close-up, soft daylight. The face may be put together from parts: make one real face of it, with a natural hairline and eyebrows that grow out of the skin. {SKIN}"),
            Dish::Front => "head and shoulders, seen exactly from the front, looking into the camera".to_string(),
            Dish::Turned => format!("head and shoulders, {their} head turned to a three-quarter view toward the left side of the picture, clearly turned away from the camera by 45 degrees, so that the far ear is hidden and the far cheek is narrow"),
            Dish::Profile => format!("head and shoulders, a strict side profile: the camera stands exactly beside {their} shoulder and sees one half of the face, one eye, one eyebrow and one ear, the forehead, the nose, the lips and the chin as one outline against the background, {their} nose pointing to the right side of the picture"),
            Dish::Half => format!("half-body from the hips up, standing with {their} arms at the sides, facing the camera"),
        };
        format!("A photo of the {who} in <image_1>, {how}, wearing a plain grey t-shirt, the same hair, no jewellery that isn't in <image_1>, neutral expression, soft light, an empty light grey background without letters or objects. {SKIN}")
    }
}

/// One of the faces that parts are taken from, with a small picture of each part.
struct Somebody {
    /// The same for as long as it is on the table.
    id: u64,
    name: String,
    source: Arc<Source>,
    /// The user's own picture, while one from the front is in its place.
    original: Option<Arc<Source>>,
    whole: TextureHandle,
    parts: Vec<TextureHandle>,
}

struct Cooked {
    picture: Arc<RgbImage>,
    texture: TextureHandle,
}

type Loaded = Result<(String, RgbImage), String>;
type Saved = Result<PathBuf, String>;

#[derive(Default)]
pub struct Table {
    pub open: bool,
    name: String,
    whom: Option<Whom>,
    all: Vec<Somebody>,
    /// Whose skin, hair and everything else it is.
    base: usize,
    /// Whose each part is, in the order of `Part::ALL`.
    from: [usize; 5],
    reading: Vec<Receiver<Loaded>>,
    next_id: u64,
    /// The faces that wait for a picture from the front, the one that is being made, and the
    /// one that is being looked at.
    turned: Vec<u64>,
    facing: Option<u64>,
    faced: Option<(u64, Faces)>,
    finder: Option<(Faces, Vec<String>)>,
    /// Goes up with every change of the face.
    change: u64,
    mixing: Option<(u64, Receiver<RgbImage>)>,
    mixed: Option<(u64, Cooked)>,
    dishes: BTreeMap<Dish, Cooked>,
    /// The portrait was made of an earlier choice of parts.
    portrait_of: u64,
    queue: Vec<Dish>,
    cooking: Option<Dish>,
    /// Which one is shown large. `None` is the face as it was put together.
    big: Option<Dish>,
    family: Option<Family>,
    /// The portrait on plain grey, for the other angles, and the search for whoever is in it. Its
    /// key is the portrait. Whatever was behind them came along into every angle.
    plain: Option<(Arc<RgbImage>, RgbImage)>,
    clearing: Option<(Arc<RgbImage>, Masks)>,
    /// Finds the face and hair in the first picture, before the RefMod is saved.
    mask: Option<Masks>,
    /// Ready for the shelf.
    pub album: Option<Album>,
    /// Its file on the shelf, once it has one.
    pub refmod: Option<String>,
    /// Its own recipe.
    pub file: Option<PathBuf>,
    saving: Option<Receiver<Saved>>,
    opening: Option<Receiver<Result<Opened, String>>>,
    pub problem: Option<String>,
    pub said: Option<String>,
    /// Somebody wants the model to stop.
    pub stop: bool,
}

/// The text in a recipe's file.
#[derive(Debug, PartialEq, Serialize, Deserialize)]
struct Note {
    made_by: String,
    version: u32,
    name: String,
    #[serde(default)]
    who: Option<Whom>,
    faces: Vec<String>,
    base: usize,
    #[serde(default)]
    brows: usize,
    #[serde(default)]
    eyes: usize,
    #[serde(default)]
    nose: usize,
    #[serde(default)]
    lips: usize,
    #[serde(default)]
    jaw: usize,
    #[serde(default)]
    cooked: Vec<Dish>,
    #[serde(default)]
    refmod: Option<String>,
}

struct Opened {
    file: PathBuf,
    note: Note,
    faces: Vec<RgbImage>,
    dishes: Vec<(Dish, RgbImage)>,
}

fn color(img: &RgbImage) -> egui::ColorImage {
    egui::ColorImage::from_rgb([img.width() as usize, img.height() as usize], img.as_raw())
}

/// How large a part is on its button.
fn cell(part: Option<Part>) -> Vec2 {
    let high = match part {
        None => 92.0,
        Some(Part::Brows) => 34.0,
        Some(Part::Eyes) => 38.0,
        Some(Part::Nose) => 78.0,
        Some(Part::Lips) => 48.0,
        Some(Part::Jaw) => 66.0,
    };
    Vec2::new((LEFT - NAMES) / MOST as f32 - GAP, high)
}

impl Somebody {
    fn new(ctx: &Context, id: u64, name: String, source: Source) -> Self {
        Self::with(ctx, id, name, Arc::new(source))
    }

    fn with(ctx: &Context, id: u64, name: String, source: Arc<Source>) -> Self {
        let small = |part: Option<Part>| {
            let size = cell(part) * 2.0;
            ctx.load_texture("face part", color(&mix::piece(&source, part, [size.x as u32, size.y as u32])), TextureOptions::LINEAR)
        };
        let (whole, parts) = (small(None), Part::ALL.map(|p| small(Some(p))).to_vec());
        Self { id, name, source, original: None, whole, parts }
    }
}

impl Cooked {
    fn new(ctx: &Context, picture: RgbImage) -> Self {
        Self { texture: ctx.load_texture("new face", color(&picture), TextureOptions::LINEAR), picture: Arc::new(picture) }
    }
}

impl Table {
    pub fn is_empty(&self) -> bool {
        self.all.is_empty() && self.reading.is_empty() && self.finder.is_none() && self.opening.is_none()
    }

    /// What the first card of the recipes shows while there is somebody on the table.
    pub fn card(&self) -> (&str, Option<&TextureHandle>) {
        let look = self.first().and_then(|d| self.dishes.get(&d)).or(self.mixed.as_ref().map(|m| &m.1));
        (if self.name.trim().is_empty() { "New face" } else { self.name.trim() }, look.map(|c| &c.texture))
    }

    /// Somebody new. What was on the table is gone, unless it was saved.
    pub fn clear(&mut self) {
        *self = Self { open: true, family: self.family, ..Self::default() };
    }

    pub fn add_files(&mut self, ctx: &Context, files: Vec<PathBuf>) {
        (self.problem, self.said) = (None, None);
        for f in files {
            let (out, inbox) = channel();
            let ctx = ctx.clone();
            std::thread::spawn(move || {
                let name = f.file_stem().unwrap_or_default().to_string_lossy().into_owned();
                let read = gallery::open(&f).map_err(|e| format!("{name} can't be read: {e}"));
                let _ = out.send(read.map(|i| {
                    let large = i.width().max(i.height()) > SHARP;
                    (name, if large { i.resize(SHARP, SHARP, image::imageops::FilterType::Triangle) } else { i }.into_rgb8())
                }));
                ctx.request_repaint();
            });
            self.reading.push(inbox);
        }
    }

    fn changed(&mut self) {
        self.change += 1;
        (self.big, self.said) = (None, None);
    }

    fn remove(&mut self, i: usize) {
        self.all.remove(i);
        for n in self.from.iter_mut().chain([&mut self.base]) {
            *n = if *n == i { 0 } else { *n - (*n > i) as usize };
        }
        self.changed();
    }

    /// Other parts, but always from at least two of them.
    fn shuffle(&mut self) {
        let old = (self.base, self.from);
        let mut seed = crate::app::new_seed() | 1;
        for _ in 0..40 {
            let mut one = || {
                // Marsaglia's xorshift.
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                (seed >> 8) as usize % self.all.len()
            };
            (self.base, self.from) = (one(), std::array::from_fn(|_| one()));
            if (self.base, self.from) != old && self.from.iter().any(|f| *f != self.base) {
                break;
            }
        }
        self.changed();
    }

    /// What isn't the base's own.
    fn parts(&self) -> Vec<(Part, usize)> {
        Part::ALL.into_iter().zip(self.from).filter(|(_, f)| *f != self.base).collect()
    }

    /// What goes on beside the window, once in every frame.
    pub fn tend(&mut self, ctx: &Context) {
        self.tend_faces(ctx);
        self.tend_faced(ctx);
        self.tend_mix(ctx);
        self.tend_mask(ctx);
        self.tend_plain(ctx);
        if let Some(done) = self.saving.as_ref().and_then(|s| s.try_recv().ok()) {
            self.saving = None;
            match done {
                Ok(file) => (self.file, self.said) = (Some(file), Some("Saved in your recipes".into())),
                Err(e) => self.problem = Some(format!("The recipe could not be saved: {e}")),
            }
        }
        if let Some(opened) = self.opening.as_ref().and_then(|o| o.try_recv().ok()) {
            self.opening = None;
            match opened {
                Ok(o) => self.lay_out(ctx, o),
                Err(e) => self.problem = Some(format!("This recipe can't be opened: {e}")),
            }
        }
    }

    fn tend_faces(&mut self, ctx: &Context) {
        if self.finder.is_none() {
            let mut read = Vec::new();
            self.reading.retain(|r| match r.try_recv() {
                Ok(p) => {
                    read.push(p);
                    false
                }
                Err(e) => e == std::sync::mpsc::TryRecvError::Empty,
            });
            let (mut names, mut pictures) = (Vec::new(), Vec::new());
            for r in read {
                match r {
                    Ok((name, picture)) => {
                        names.push(name);
                        pictures.push(picture);
                    }
                    Err(e) => self.problem = Some(e),
                }
            }
            if !pictures.is_empty() {
                self.finder = Some((Faces::faces(ctx, pictures), names));
            }
        }
        let Some((finder, names)) = &mut self.finder else { return };
        let (found, done) = finder.tend(ctx).unwrap_or_else(|e| {
            self.problem = Some(e);
            (Vec::new(), true)
        });
        for (picture, face) in found {
            let name = if names.is_empty() { String::new() } else { names.remove(0) };
            match face {
                _ if self.all.len() >= MOST => self.problem = Some(format!("There is room for {MOST} faces. Take one off first.")),
                Ok(Some(face)) => {
                    if face.aside().abs() > ASIDE {
                        self.problem = Some(format!("{name} looks to the side. From the front, below it, makes a new close-up that fits better."));
                    }
                    self.next_id += 1;
                    self.all.push(Somebody::new(ctx, self.next_id, name, Source { picture, face }));
                    self.change += 1;
                }
                Ok(None) => self.problem = Some(format!("No face was found in {name}. Use a close-up from the front.")),
                Err(e) => self.problem = Some(e),
            }
        }
        if done {
            self.finder = None;
        }
    }

    /// The new close-up takes the place of the picture it was made from.
    fn tend_faced(&mut self, ctx: &Context) {
        let Some((id, finder)) = &mut self.faced else { return };
        let id = *id;
        let (found, done) = finder.tend(ctx).unwrap_or_else(|e| {
            self.problem = Some(e);
            (Vec::new(), true)
        });
        for (picture, face) in found {
            match face {
                Ok(Some(face)) => self.swap(ctx, id, Some(Arc::new(Source { picture, face }))),
                Ok(None) => self.problem = Some("No face was found in the new picture. Try it once more.".into()),
                Err(e) => self.problem = Some(e),
            }
        }
        if done {
            self.faced = None;
        }
    }

    /// Another picture for a face, or its original again.
    fn swap(&mut self, ctx: &Context, id: u64, new: Option<Arc<Source>>) {
        let Some(s) = self.all.iter_mut().find(|s| s.id == id) else { return };
        let original = s.original.take().unwrap_or_else(|| s.source.clone());
        let is_new = new.is_some();
        *s = Somebody::with(ctx, id, std::mem::take(&mut s.name), new.unwrap_or_else(|| original.clone()));
        s.original = is_new.then_some(original);
        self.changed();
    }

    /// Something for the model is on its way, or waits.
    fn is_busy(&self) -> bool {
        self.cooking.is_some() || self.facing.is_some() || !self.queue.is_empty() || !self.turned.is_empty()
    }

    /// Puts the face together on a thread. A newer choice waits until the older one is done.
    fn tend_mix(&mut self, ctx: &Context) {
        if let Some((n, inbox)) = &self.mixing {
            match inbox.try_recv() {
                Ok(img) => {
                    self.mixed = Some((*n, Cooked::new(ctx, img)));
                    self.mixing = None;
                }
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    // It must not begin again and again.
                    self.mixed = None;
                    self.mixing = None;
                    self.problem = Some("This face could not be put together.".into());
                    self.all.clear();
                }
                Err(_) => {}
            }
        }
        if self.all.is_empty() {
            self.mixed = None;
        } else if self.mixing.is_none() && self.mixed.as_ref().is_none_or(|m| m.0 != self.change) {
            let sources: Vec<_> = self.all.iter().map(|s| s.source.clone()).collect();
            let (base, parts, ctx) = (self.base, self.parts(), ctx.clone());
            let (out, inbox) = channel();
            std::thread::spawn(move || {
                let all: Vec<&Source> = sources.iter().map(|s| &**s).collect();
                let _ = out.send(mix::mixed(&all, base, &parts, [SIZE.w, SIZE.h]));
                ctx.request_repaint();
            });
            self.mixing = Some((self.change, inbox));
        }
    }

    fn is_mixed(&self) -> bool {
        self.mixed.as_ref().is_some_and(|m| m.0 == self.change)
    }

    fn tend_plain(&mut self, ctx: &Context) {
        if self.clearing.is_none() && self.queue.first().is_some_and(|d| *d != Dish::Portrait) {
            let portrait = self.dishes.get(&Dish::Portrait).map(|c| c.picture.clone());
            if let Some(p) = portrait.filter(|p| self.plain.as_ref().is_none_or(|(of, _)| !Arc::ptr_eq(of, p))) {
                self.clearing = Some((p.clone(), Masks::start(ctx, vec![(*p).clone()], Wanted::People, true)));
            }
        }
        let Some((of, finder)) = &mut self.clearing else { return };
        let mask = match finder.tend(ctx) {
            Ok((found, false)) if found.is_empty() => return,
            Ok((found, _)) => found.into_iter().next().and_then(|f| f.1.ok()).flatten(),
            Err(e) => {
                store::log(&format!("the new face keeps its background: {e}"));
                None
            }
        };
        // Better with the old background than not at all.
        let new = mask.map_or_else(|| (**of).clone(), |m| on_plain(of, &m));
        self.plain = Some((of.clone(), new));
        self.clearing = None;
    }

    /// The first picture shows who it is. Its clothes and background shall not.
    fn tend_mask(&mut self, ctx: &Context) {
        let Some(finder) = &mut self.mask else { return };
        let (found, done) = match finder.tend(ctx) {
            Ok(f) => f,
            Err(e) => {
                self.mask = None;
                self.problem = Some(e);
                return;
            }
        };
        for (picture, mask) in found {
            let mask = mask.unwrap_or_else(|e| {
                store::log(&format!("the new face was saved without a mask: {e}"));
                None
            });
            let first = self.first();
            let rest = self.dishes.iter().filter(|(d, _)| **d != Dish::Portrait && Some(**d) != first);
            let pages = std::iter::once(Page::of(picture, mask)).chain(rest.map(|(_, c)| Page::of((*c.picture).clone(), None))).collect();
            self.album = Some(Album { name: self.title(), kind: Kind::Character, whom: self.whom, pages });
        }
        if done {
            self.mask = None;
        }
    }

    /// The one that says who it is.
    fn first(&self) -> Option<Dish> {
        [Dish::Front, Dish::Portrait].into_iter().find(|d| self.dishes.contains_key(d))
    }

    fn title(&self) -> String {
        if self.name.trim().is_empty() { "New face".into() } else { self.name.trim().into() }
    }

    /// The next thing for the model, if something waits.
    pub fn next(&mut self) -> Option<Fill> {
        while !self.turned.is_empty() {
            let id = self.turned.remove(0);
            let Some(s) = self.all.iter().find(|s| s.id == id) else { continue };
            // Never from an invented one.
            let from = s.original.as_ref().unwrap_or(&s.source);
            let file = hand_over(&mix::headshot(from, [HEADSHOT.w, HEADSHOT.h]));
            match file {
                Ok(file) => {
                    (self.facing, self.big) = (Some(id), None);
                    return Some(Fill { words: STRAIGHT.into(), picture: Some(file), painted: None, size: Some(HEADSHOT), family: self.family, new_seed: true });
                }
                Err(e) => self.problem = Some(e),
            }
        }
        let dish = *self.queue.first()?;
        let picture = if dish == Dish::Portrait {
            // Its picture may still be on its way.
            if !self.is_mixed() {
                return None;
            }
            self.portrait_of = self.change;
            self.mixed.as_ref().map(|m| m.1.picture.clone())
        } else {
            match (self.dishes.get(&Dish::Portrait), &self.plain) {
                (Some(d), Some((of, plain))) if Arc::ptr_eq(of, &d.picture) => Some(Arc::new(plain.clone())),
                (Some(_), _) => return None,
                (None, _) => None,
            }
        };
        self.queue.remove(0);
        let file = match picture.ok_or("There is no face yet.".to_string()).and_then(|p| hand_over(&p)) {
            Ok(file) => file,
            Err(e) => {
                self.problem = Some(e);
                self.queue.clear();
                return None;
            }
        };
        (self.cooking, self.big) = (Some(dish), Some(dish));
        Some(Fill { words: dish.words(self.whom), picture: Some(file), painted: None, size: Some(SIZE), family: self.family, new_seed: true })
    }


    /// Whether the last image was for this. Then it is on the table now.
    pub fn made(&mut self, ctx: &Context, file: Option<&Path>) -> bool {
        if let Some(id) = self.facing.take() {
            match file.ok_or("it was not saved".to_string()).and_then(|f| gallery::open(f).map_err(|e| e.to_string())) {
                Ok(img) => self.faced = Some((id, Faces::faces(ctx, vec![img.into_rgb8()]))),
                Err(e) => self.problem = Some(format!("The new image can't be read: {e}")),
            }
            return true;
        }
        let Some(dish) = self.cooking.take() else { return false };
        let img = file.ok_or("it was not saved".to_string()).and_then(|f| gallery::open(f).map_err(|e| e.to_string()));
        match img {
            Ok(img) => {
                if dish == Dish::Portrait {
                    // The others are of somebody else now.
                    self.dishes.clear();
                }
                self.dishes.insert(dish, Cooked::new(ctx, img.into_rgb8()));
                self.said = None;
            }
            Err(e) => self.problem = Some(format!("The new image can't be read: {e}")),
        }
        self.big = self.big.filter(|d| self.dishes.contains_key(d));
        true
    }

    pub fn failed(&mut self) {
        if self.cooking.take().is_some() {
            self.big = self.big.filter(|d| self.dishes.contains_key(d));
        }
        self.queue.clear();
        self.turned.clear();
        self.facing = None;
    }

    /// The window over everything. `ready`: the models that can do it, `making` paints how far a
    /// new image is.
    pub fn show(&mut self, ctx: &Context, ready: &[Family], missing: &str, making: Making) {
        if !self.open {
            return;
        }
        // Qwen keeps a face better than Klein.
        if self.family.is_none_or(|f| !ready.contains(&f)) {
            self.family = [Family::Qwen21, Family::Klein9].into_iter().find(|f| ready.contains(f)).or(ready.first().copied());
        }
        let look = egui::Frame::new().fill(theme::CANVAS).stroke(Stroke::new(1.0, theme::LINE)).inner_margin(20.0);
        let id = egui::Id::unique("new face");
        let area = egui::Modal::default_area(id).anchor(Align2::CENTER_CENTER, Vec2::new(0.0, 14.0));
        egui::Modal::new(id).area(area).frame(look).show(ctx, |ui| {
            let size = ctx.content_rect().size() - Vec2::new(96.0, 124.0);
            let (room, _) = ui.allocate_exact_size(size, Sense::hover());
            let part = |name: &'static str, rect: Rect| UiBuilder::new().id_salt(name).max_rect(rect);
            let wide = if self.all.len() < 3 && room.width() < 1300.0 { 350.0 } else { LEFT };
            let left = Rect::from_min_max(room.min, Pos2::new(room.left() + wide, room.bottom()));
            let right = Rect::from_min_max(Pos2::new(room.right() - RIGHT, room.top()), room.max);
            ui.scope_builder(part("faces", left), |ui| self.faces(ui, making.is_some()));
            ui.scope_builder(part("cooking", right), |ui| self.kitchen(ui, ready, missing, making.is_some()));
            let middle = Rect::from_min_max(Pos2::new(left.right() + 24.0, room.top()), Pos2::new(right.left() - 24.0, room.bottom()));
            ui.scope_builder(part("large", middle), |ui| self.large(ui, middle, making));
        });
        if ctx.input(|i| i.key_pressed(Key::Escape)) && !egui::Popup::is_any_open(ctx) {
            self.open = false;
        }
    }

    /// Whose skin, eyes, nose: a row for each part, a column for each face.
    fn faces(&mut self, ui: &mut egui::Ui, busy: bool) {
        let at = head(ui, "SPLICER");
        let beta = ui.painter().layout_no_wrap("BETA".into(), theme::black(11.0), theme::INK);
        let tag = Rect::from_center_size(at.right_center() + Vec2::new(beta.size().x / 2.0 + 16.0, 0.0), beta.size() + Vec2::new(12.0, 4.0));
        ui.painter().rect_filled(tag, 0.0, theme::YELLOW);
        ui.painter().galley(tag.center() - beta.size() / 2.0, beta, theme::INK);
        ui.interact(tag, ui.scope_id().with("beta"), Sense::hover()).on_hover_text("Still being worked on. Skin can look too smooth, and an angle can go wrong: make it again, or leave it out.");
        // Always at the same place, however small the window is.
        match (&self.problem, &self.mask, &self.said) {
            (Some(text), _, _) => ui.label(RichText::new(text).color(theme::WARN)),
            (_, Some(m), _) => ui.label(theme::muted(m.words())),
            (_, _, Some(text)) => ui.label(RichText::new(text).color(theme::YELLOW)),
            _ => ui.label(theme::muted("Click whose eyes, whose nose and whose jaw you want.")),
        };
        ui.add_space(8.0);
        // Two faces have room to be larger than four.
        let across = (ui.available_width() - NAMES) / self.all.len().max(1) as f32 / (cell(None).x + GAP);
        let down = (ui.available_height() - 222.0) / 356.0;
        let large = across.min(down).clamp(1.0, 1.5);
        let mut gone = None;
        egui::ScrollArea::vertical().auto_shrink([false, true]).show(ui, |ui| {
            ui.spacing_mut().item_spacing = Vec2::splat(GAP);
            if !self.all.is_empty() {
                ui.horizontal(|ui| {
                    ui.allocate_exact_size(Vec2::new(NAMES - GAP, 26.0), Sense::hover());
                    for (i, s) in self.all.iter().enumerate() {
                        let (rect, r) = ui.allocate_exact_size(Vec2::new((cell(None).x * large).floor(), 26.0), Sense::hover());
                        let text = ui.painter().layout_no_wrap(s.name.clone(), FontId::proportional(13.5), theme::MUTED);
                        ui.painter().with_clip_rect(rect.with_max_x(rect.right() - 28.0).intersect(ui.clip_rect())).galley(Pos2::new(rect.left(), rect.center().y - text.size().y / 2.0), text, theme::MUTED);
                        r.on_hover_text(&s.name);
                        let corner = Rect::from_min_size(Pos2::new(rect.right() - 26.0, rect.top()), Vec2::splat(26.0));
                        if ui.scope_builder(UiBuilder::new().id_salt(("take off", i)).max_rect(corner), |ui| icon_button(ui, "Take this face off", &icons::CLOSE).clicked()).inner {
                            gone = Some(i);
                        }
                    }
                });
            }
            let rows = std::iter::once((None, "Skin,\nhair")).chain(Part::ALL.map(|p| (Some(p), p.name())));
            let (mut new, mut view) = (None, None);
            for (row, (part, name)) in rows.enumerate().filter(|_| !self.all.is_empty()) {
                ui.horizontal(|ui| {
                    let size = (cell(part) * large).floor();
                    let (rect, _) = ui.allocate_exact_size(Vec2::new(NAMES - GAP, size.y), Sense::hover());
                    let text = ui.painter().layout_no_wrap(name.into(), FontId::proportional(14.5), theme::TEXT);
                    ui.painter().galley(rect.left_center() - Vec2::new(0.0, text.size().y / 2.0), text, theme::TEXT);
                    let now = if row == 0 { self.base } else { self.from[row - 1] };
                    for (i, s) in self.all.iter().enumerate() {
                        let (rect, r) = ui.allocate_exact_size(size, Sense::click());
                        let on = now == i;
                        r.widget_info(|| egui::WidgetInfo::selected(egui::Role::RadioButton, true, on, format!("{} of {}", name.replace('\n', " "), s.name)));
                        let look = if row == 0 { &s.whole } else { &s.parts[row - 1] };
                        let tint = if on || r.hovered() || r.has_focus() { Color32::WHITE } else { Color32::from_gray(135) };
                        ui.painter().image(look.id(), rect, Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), tint);
                        if on || r.has_focus() {
                            ui.painter().rect_stroke(rect, 0.0, Stroke::new(if on { 3.0 } else { 1.0 }, theme::YELLOW), StrokeKind::Inside);
                        }
                        if r.clicked() && !on {
                            new = Some((row, i));
                        }
                    }
                });
                if row == 0 {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().button_padding.x = 4.0;
                        ui.allocate_exact_size(Vec2::new(NAMES - GAP, 26.0), Sense::hover());
                        for s in &self.all {
                            let waits = self.facing == Some(s.id) || self.turned.contains(&s.id) || self.faced.as_ref().is_some_and(|f| f.0 == s.id);
                            let back = s.original.is_some();
                            let free = !waits && if back { !self.is_busy() } else { self.family.is_some() && (!busy || self.is_busy()) };
                            let (text, hint) = match (waits, back) {
                                (true, _) => ("Making…", "One after the other"),
                                (_, true) => ("Original", "Back to your own picture. What this one shows of the far side of the face is invented."),
                                _ => ("From the front", "The model makes a frontal close-up of this face, and its parts come from there. For pictures that look to the side. What your picture doesn't show, it invents."),
                            };
                            // Worth it for those who look away.
                            let ink = if !free { theme::MUTED } else if !back && s.source.face.aside().abs() > TURNED { theme::YELLOW } else { theme::TEXT };
                            let button = egui::Button::new(RichText::new(text).size(12.5).color(ink)).min_size(Vec2::new((cell(None).x * large).floor(), 26.0)).fill(theme::RAISED);
                            if ui.add_enabled(free, button).on_hover_text(hint).clicked() {
                                view = Some((s.id, back));
                            }
                        }
                    });
                }
            }
            if let Some((id, back)) = view {
                if back {
                    self.swap(&ui.ctx().clone(), id, None);
                } else {
                    (self.problem, self.said) = (None, None);
                    self.turned.push(id);
                }
            }
            if let Some((row, i)) = new {
                *(if row == 0 { &mut self.base } else { &mut self.from[row - 1] }) = i;
                self.changed();
            }
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 16.0;
                let busy = !self.reading.is_empty() || self.finder.is_some();
                if action(ui, &icons::PLUS, "Add faces…", self.all.len() < MOST && !busy).on_hover_text("Close-ups that are seen from the front, without glasses, beard or hair over the face").clicked() {
                    if let Some(files) = rfd::FileDialog::new().set_title("Faces to take parts from").add_filter("Images", &["png", "jpg", "jpeg", "webp"]).pick_files() {
                        self.add_files(&ui.ctx().clone(), files);
                    }
                }
                if action(ui, &icons::DICE, "Surprise me", self.all.len() > 1).on_hover_text("Deals the parts anew").clicked() {
                    self.shuffle();
                }
                if let Some((f, _)) = &self.finder {
                    ui.label(theme::muted(f.words()));
                }
            });
            if self.all.len() < 2 {
                ui.add_space(6.0);
                ui.label(theme::muted("Add two to four close-ups, or drop them here. They work best when they are seen from the front, with nothing over the face. If one looks to the side, From the front makes a new close-up of it. The parts are fitted in their real shape, so a narrow jaw stays narrow."));
            }
            ui.add_space(4.0);
            ui.label(theme::muted("If it's a real person, ask them first."));
        });
        if let Some(i) = gone {
            self.remove(i);
        }
    }

    /// The face as it is now, or something that was cooked.
    fn large(&mut self, ui: &mut egui::Ui, room: Rect, making: Making) {
        let below = 44.0;
        let place = fit(Vec2::new(SIZE.w as f32, SIZE.h as f32), room.with_max_y(room.bottom() - below));
        ui.painter().rect_filled(place, 0.0, theme::PANEL);
        let working = if self.facing.is_some() { self.big.is_none() } else { self.big.is_some() && self.big == self.cooking };
        let shown = match self.big {
            Some(d) => self.dishes.get(&d).map(|c| &c.texture),
            None => self.mixed.as_ref().map(|m| &m.1.texture),
        };
        if let Some(t) = shown {
            ui.painter().image(t.id(), place, Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);
        }
        match making {
            Some(paint) if working => paint(ui.painter(), place),
            _ if shown.is_none() => theme::brackets(ui.painter(), place.shrink(24.0), theme::RAIL),
            _ => {}
        }
        let foot = Rect::from_min_max(Pos2::new(place.left(), place.bottom() + 8.0), Pos2::new(place.right(), room.bottom()));
        ui.scope_builder(UiBuilder::new().id_salt("below the face").max_rect(foot), |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 14.0;
                match self.big {
                    None if self.all.is_empty() => {}
                    None => {
                        let text = if self.facing.is_some() { "Making a close-up from the front" } else if self.is_mixed() { "Put together. Splice makes a real portrait of it." } else { "Putting it together…" };
                        ui.label(theme::muted(text));
                    }
                    Some(d) => {
                        let free = making.is_none();
                        if action(ui, &icons::RELOAD, "Make again", free).on_hover_text("Another image of the same, with a new seed").clicked() {
                            self.cook(vec![d]);
                        }
                        if d != Dish::Portrait && self.dishes.contains_key(&d) && action(ui, &icons::TRASH, "Leave out", free).on_hover_text("It doesn't go into the RefMod").clicked() {
                            self.dishes.remove(&d);
                            self.big = Some(Dish::Portrait);
                        }
                    }
                }
            });
        });
    }

    fn cook(&mut self, dishes: Vec<Dish>) {
        (self.problem, self.said) = (None, None);
        self.queue = dishes;
    }

    fn kitchen(&mut self, ui: &mut egui::Ui, ready: &[Family], missing: &str, busy: bool) {
        ui.with_layout(Layout::right_to_left(Align::Min), |ui| {
            if icon_button(ui, "Close. It stays here for later. (Esc)", &icons::CLOSE).clicked() {
                self.open = false;
            }
            let free = !busy && !self.is_busy();
            if ui.add_enabled_ui(free && !self.all.is_empty(), |ui| icon_button(ui, "Start with somebody else. What is here goes, unless you saved it.", &icons::FILE).clicked()).inner {
                self.clear();
            }
        });
        ui.add_space(4.0);
        ui.spacing_mut().item_spacing.y = 8.0;
        let name = egui::TextEdit::singleline(&mut self.name).hint_text("Name this person").font(FontId::proportional(15.0)).margin(egui::Margin::symmetric(10, 7)).desired_width(f32::INFINITY);
        ui.add(name);
        let whom = [(Some(Whom::Woman), "Woman", "Said to the model"), (Some(Whom::Man), "Man", "Said to the model"), (None, "Person", "Said to the model")];
        self.whom = choices(ui, self.whom, &whom).unwrap_or(self.whom);
        ui.add_space(6.0);
        match self.family {
            Some(now) => {
                let button = dropdown(ui, now.name(), theme::TEXT).on_hover_text("What makes it. Qwen Image 2.1 keeps a face best.");
                egui::Popup::menu(&button).gap(6.0).show(|ui| {
                    ui.set_width(260.0);
                    for f in ready {
                        if crate::app::choice_row(ui, f.name(), "", *f == now).clicked() {
                            self.family = Some(*f);
                        }
                    }
                });
            }
            None => drop(ui.label(RichText::new(missing).color(theme::WARN))),
        }
        let can = self.family.is_some() && !busy && !self.is_busy();
        let portrait = self.dishes.contains_key(&Dish::Portrait);
        let old = portrait && self.portrait_of != self.change;
        if self.is_busy() {
            if wide(ui, "Stop", true, true).clicked() {
                self.stop = true;
                self.queue.clear();
                self.turned.clear();
            }
        } else if wide(ui, "Splice", can && !self.all.is_empty(), !portrait || old).on_hover_text("Paints one clean portrait of the new person").clicked() {
            self.cook(vec![Dish::Portrait]);
        }
        if old && self.cooking.is_none() {
            ui.label(theme::muted("The parts changed since this portrait. Splice makes a new one."));
        }
        let angles: Vec<Dish> = Dish::ALL.into_iter().filter(|d| *d != Dish::Portrait && !self.dishes.contains_key(d)).collect();
        if wide(ui, "Make the other angles", can && portrait && !angles.is_empty(), portrait && !old && angles.len() == 4).on_hover_text("From the front, turned, half of the body, and from the side, one after the other").clicked() {
            self.cook(angles);
        }
        ui.add_space(4.0);
        ui.spacing_mut().item_spacing = Vec2::splat(8.0);
        // Smaller in a low window, so that the buttons below stay in it.
        let tall = SIZE.h as f32 / SIZE.w as f32;
        let across = ((ui.available_width() - 16.0) / 3.0).min(((ui.available_height() - 104.0) / 2.0 - 30.0).max(40.0) / tall);
        let tile = Vec2::new(across, across * tall + 22.0);
        let all: Vec<Option<Dish>> = std::iter::once(None).chain(Dish::ALL.map(Some)).collect();
        for row in all.chunks(3) {
            ui.horizontal(|ui| {
                for d in row {
                    let look = match d {
                        None => self.mixed.as_ref().map(|m| &m.1.texture),
                        Some(d) => self.dishes.get(d).map(|c| &c.texture),
                    };
                    let name = d.map_or("Parts", Dish::name);
                    let (rect, r) = ui.allocate_exact_size(tile, if look.is_some() { Sense::click() } else { Sense::hover() });
                    r.widget_info(|| egui::WidgetInfo::selected(egui::Role::Button, look.is_some(), self.big == *d, name));
                    let place = rect.with_max_y(rect.bottom() - 22.0);
                    ui.painter().rect_filled(place, 0.0, theme::PANEL);
                    if let Some(t) = look {
                        ui.painter().image(t.id(), place, Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);
                    }
                    let waits = d.is_some_and(|d| self.queue.contains(&d) || self.cooking == Some(d));
                    if waits {
                        ui.painter().text(place.center(), Align2::CENTER_CENTER, if self.cooking == *d { "Making" } else { "Waits" }, FontId::proportional(13.5), theme::YELLOW);
                    }
                    let on = self.big == *d && look.is_some();
                    if on || r.hovered() && look.is_some() {
                        ui.painter().rect_stroke(place, 0.0, Stroke::new(if on { 2.0 } else { 1.0 }, theme::YELLOW), StrokeKind::Inside);
                    }
                    ui.painter().text(Pos2::new(rect.center().x, rect.bottom() - 10.0), Align2::CENTER_CENTER, name, FontId::proportional(12.5), if on { theme::YELLOW } else { theme::MUTED });
                    if r.clicked() {
                        self.big = *d;
                    }
                }
            });
        }
        ui.add_space(6.0);
        let whole = portrait && self.dishes.len() > 1;
        if wide(ui, if self.refmod.is_some() { "Save the RefMod again" } else { "Save as RefMod" }, portrait && !busy && self.mask.is_none(), whole).on_hover_text("A character for your mannequins in Studio, and for Canvas").clicked() {
            if let Some(d) = self.first() {
                (self.problem, self.said) = (None, None);
                self.mask = Some(Masks::start(ui.ctx(), vec![(*self.dishes[&d].picture).clone()], Wanted::Head, false));
            }
        }
        if wide(ui, "Save recipe", !self.all.is_empty() && self.is_mixed() && self.saving.is_none(), false).on_hover_text("Keeps the faces, your choice of parts and the images made of them, as a card in your recipes").clicked() {
            self.save(ui.ctx());
        }
    }

    fn note(&self) -> Note {
        let [brows, eyes, nose, lips, jaw] = self.from;
        Note {
            made_by: format!("{} {}", crate::NAME, store::VERSION),
            version: 1,
            name: self.title(),
            who: self.whom,
            faces: self.all.iter().map(|s| s.name.clone()).collect(),
            base: self.base,
            brows,
            eyes,
            nose,
            lips,
            jaw,
            cooked: self.dishes.keys().copied().collect(),
            refmod: self.refmod.clone(),
        }
    }

    fn save(&mut self, ctx: &Context) {
        let note = self.note();
        // Under another name it is another recipe.
        let own = self.file.clone().filter(|f| f.file_stem().is_some_and(|s| s.to_string_lossy() == super::file_name(&note.name)));
        let file = own.unwrap_or_else(|| super::kitchen::free(&note.name, ENDING));
        let faces: Vec<_> = self.all.iter().map(|s| s.source.clone()).collect();
        let dishes: Vec<_> = self.dishes.iter().map(|(d, c)| (*d, c.picture.clone())).collect();
        let front = self.first().map(|d| self.dishes[&d].picture.clone()).or(self.mixed.as_ref().map(|m| m.1.picture.clone()));
        let (out, inbox) = channel();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let done = super::scene::whole(&file, |to| write(to, &note, &faces, &dishes, front.as_deref()));
            let _ = out.send(done.map(|()| file));
            ctx.request_repaint();
        });
        (self.problem, self.said, self.saving) = (None, None, Some(inbox));
    }

    pub fn open_file(&mut self, ctx: &Context, file: PathBuf) {
        self.clear();
        let (out, inbox) = channel();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let _ = out.send(std::fs::File::open(&file).map_err(|e| e.to_string()).and_then(|f| read(std::io::BufReader::new(f), file)));
            ctx.request_repaint();
        });
        self.opening = Some(inbox);
    }

    fn lay_out(&mut self, ctx: &Context, o: Opened) {
        let n = &o.note;
        (self.name, self.whom, self.file, self.refmod) = (n.name.clone(), n.who, Some(o.file), n.refmod.clone());
        (self.base, self.from) = (n.base, [n.brows, n.eyes, n.nose, n.lips, n.jaw]);
        self.finder = Some((Faces::faces(ctx, o.faces), o.note.faces));
        self.dishes = o.dishes.into_iter().map(|(d, img)| (d, Cooked::new(ctx, img))).collect();
        self.big = self.first();
        // Each face that is found counts as a change.
        self.portrait_of = self.change + self.finder.as_ref().map_or(0, |f| f.1.len() as u64);
    }

    #[cfg(debug_assertions)]
    pub fn demo(&mut self, ctx: &Context, files: &[PathBuf], cooked: bool) {
        (self.open, self.name, self.whom) = (true, "Petra".into(), Some(Whom::Woman));
        self.from = [0, 1, 1, 0, 0];
        self.add_files(ctx, files.to_vec());
        if cooked {
            for (d, f) in Dish::ALL.into_iter().zip(files.iter().cycle()).take(3) {
                self.dishes.insert(d, Cooked::new(ctx, image::open(f).expect("a picture").resize_to_fill(SIZE.w, SIZE.h, image::imageops::FilterType::Triangle).into_rgb8()));
            }
            (self.big, self.portrait_of) = (Some(Dish::Portrait), files.len() as u64);
        }
    }
}

pub const ENDING: &str = "face";

fn write(to: impl Write + Seek, note: &Note, faces: &[Arc<Source>], dishes: &[(Dish, Arc<RgbImage>)], front: Option<&RgbImage>) -> Result<(), String> {
    let how = zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored).large_file(true);
    let mut out = zip::ZipWriter::new(to);
    let mut put = |name: &str, bytes: &[u8]| -> Result<(), String> {
        out.start_file(name, how).map_err(|e| e.to_string())?;
        out.write_all(bytes).map_err(|e| e.to_string())
    };
    let png = |img: &RgbImage| -> Result<Vec<u8>, String> {
        let mut bytes = Cursor::new(Vec::new());
        img.write_to(&mut bytes, ImageFormat::Png).map_err(|e| e.to_string())?;
        Ok(bytes.into_inner())
    };
    put("face.json", &serde_json::to_vec_pretty(note).map_err(|e| e.to_string())?)?;
    if let Some(f) = front {
        put("small.png", &png(&image::imageops::thumbnail(f, 416, 608))?)?;
    }
    for (i, f) in faces.iter().enumerate() {
        put(&format!("face-{i}.png"), &png(&f.picture)?)?;
    }
    for (d, img) in dishes {
        put(d.file(), &png(img)?)?;
    }
    out.finish().map(|_| ()).map_err(|e| e.to_string())
}

fn read(from: impl Read + Seek, file: PathBuf) -> Result<Opened, String> {
    /// No picture in it needs more.
    const LARGE: u64 = 100 << 20;
    let strange = "This is not a face recipe of Artmancer.";
    let mut all = zip::ZipArchive::new(from).map_err(|_| strange)?;
    let mut get = |name: &str| -> Result<Vec<u8>, String> {
        let mut bytes = Vec::new();
        all.by_name(name).map_err(|e| format!("{name} is missing in it: {e}"))?.take(LARGE).read_to_end(&mut bytes).map_err(|e| e.to_string())?;
        Ok(bytes)
    };
    let note: Note = serde_json::from_slice(&get("face.json").map_err(|_| strange)?).map_err(|_| strange)?;
    if note.version > 1 {
        return Err("It was made with a newer Artmancer.".into());
    }
    let count = note.faces.len();
    if !(1..=MOST).contains(&count) || [note.base, note.brows, note.eyes, note.nose, note.lips, note.jaw].iter().any(|n| *n >= count) {
        return Err("It is damaged.".into());
    }
    let open = |bytes: Vec<u8>| image::load_from_memory_with_format(&bytes, ImageFormat::Png).map(|i| i.into_rgb8()).map_err(|e| e.to_string());
    let faces = (0..count).map(|i| open(get(&format!("face-{i}.png"))?)).collect::<Result<_, String>>()?;
    let dishes = note.cooked.iter().map(|d| Ok((*d, open(get(d.file())?)?))).collect::<Result<_, String>>()?;
    Ok(Opened { file, note, faces, dishes })
}

/// Writes a picture where the model finds it.
/// Somebody without what is behind them.
fn on_plain(picture: &RgbImage, mask: &image::GrayImage) -> RgbImage {
    const GREY: f32 = 205.0;
    RgbImage::from_fn(picture.width(), picture.height(), |x, y| {
        let much = mask.get_pixel(x, y).0[0] as f32 / 255.0;
        image::Rgb(picture.get_pixel(x, y).0.map(|v| (GREY + (v as f32 - GREY) * much).round() as u8))
    })
}

fn hand_over(p: &RgbImage) -> Result<PathBuf, String> {
    let file = store::home().join("user/new-face.png");
    let done = std::fs::create_dir_all(store::home().join("user")).map_err(|e| e.to_string()).and_then(|()| store::write_png(&file, p, p.width(), p.height(), "", "", "").map_err(|e| e.to_string()));
    done.map(|()| file).map_err(|e| format!("The image could not be written: {e}"))
}

/// The name of a face recipe, and "Eyes, nose, jaw": what it takes from others.
pub fn about(file: &Path) -> Option<(String, String)> {
    let mut all = zip::ZipArchive::new(std::io::BufReader::new(std::fs::File::open(file).ok()?)).ok()?;
    let note: Note = serde_json::from_reader(all.by_name("face.json").ok()?.take(1 << 20)).ok()?;
    let parts = [note.brows, note.eyes, note.nose, note.lips, note.jaw].into_iter().zip(Part::ALL).filter(|(f, _)| *f != note.base).map(|(_, p)| p.name().to_lowercase());
    let text = parts.collect::<Vec<_>>().join(", ");
    let text = text.chars().take(1).flat_map(char::to_uppercase).chain(text.chars().skip(1)).collect::<String>();
    Some((note.name, if text.is_empty() { "One face".into() } else { text }))
}

fn head(ui: &mut egui::Ui, text: &str) -> Rect {
    let text = theme::heavy(ui.painter(), text, 17.0, theme::YELLOW);
    let (rect, _) = ui.allocate_exact_size(Vec2::new(text.size().x, 26.0), Sense::hover());
    ui.painter().galley(rect.left_center() - Vec2::new(0.0, text.size().y / 2.0), text, theme::YELLOW);
    rect
}

/// A button from side to side. The one to press next is yellow.
fn wide(ui: &mut egui::Ui, name: &str, ready: bool, next: bool) -> egui::Response {
    let next = next && ready;
    let text = RichText::new(name).size(15.0).color(if next { theme::INK } else if ready { theme::TEXT } else { theme::MUTED });
    let button = egui::Button::new(text).min_size(Vec2::new(ui.available_width(), 38.0)).fill(if next { theme::YELLOW } else { theme::RAISED });
    ui.add_enabled(ready, button)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn note() -> Note {
        Note { made_by: "test".into(), version: 1, name: "Petra".into(), who: Some(Whom::Woman), faces: vec!["a".into(), "b".into()], base: 0, brows: 0, eyes: 1, nose: 0, lips: 0, jaw: 1, cooked: vec![Dish::Portrait, Dish::Profile], refmod: None }
    }

    #[test]
    fn a_recipe_comes_back() {
        let face = cutout::Face { points: vec![[0.0; 2]; 478], deep: vec![0.0; 478] };
        let faces: Vec<_> = [10, 200].map(|v| Arc::new(Source { picture: RgbImage::from_pixel(20, 30, image::Rgb([v; 3])), face: face.clone() })).to_vec();
        let dishes: Vec<_> = [Dish::Portrait, Dish::Profile].map(|d| (d, Arc::new(RgbImage::from_pixel(8, 12, image::Rgb([d as u8; 3]))))).to_vec();
        let mut bytes = Cursor::new(Vec::new());
        write(&mut bytes, &note(), &faces, &dishes, None).unwrap();
        let back = read(bytes, "x.face".into()).unwrap();
        assert_eq!(back.note, note());
        assert_eq!((back.faces[1].get_pixel(3, 3).0[0], back.dishes[1].0, back.dishes[1].1.get_pixel(0, 0).0[0]), (200, Dish::Profile, Dish::Profile as u8));
        // A part of a face that isn't there.
        let mut bad = Cursor::new(Vec::new());
        write(&mut bad, &Note { nose: 2, ..note() }, &faces, &dishes, None).unwrap();
        assert!(read(bad, "x.face".into()).is_err());
    }

    #[test]
    fn a_face_that_is_taken_off_leaves_its_parts_to_the_first() {
        let ctx = Context::default();
        let face = cutout::Face { points: (0..478).map(|i| [(i % 20) as f32, (i / 20) as f32]).collect(), deep: vec![0.0; 478] };
        let new = |n: &str| Somebody::new(&ctx, n.len() as u64, n.into(), Source { picture: RgbImage::new(24, 24), face: face.clone() });
        let mut t = Table { all: vec![new("a"), new("b"), new("c")], base: 2, from: [0, 1, 2, 1, 0], ..Table::default() };
        assert_eq!(t.parts().len(), 4);
        t.remove(1);
        assert_eq!((t.base, t.from), (1, [0, 0, 1, 0, 0]));
        // Something is always from somebody else.
        for _ in 0..20 {
            t.shuffle();
            assert!(t.from.iter().any(|f| *f != t.base) && t.from.iter().all(|f| *f < 2));
        }
    }

    #[test]
    fn a_face_from_the_front_can_go_back() {
        let ctx = Context::default();
        let face = cutout::Face { points: (0..478).map(|i| [(i % 20) as f32, (i / 20) as f32]).collect(), deep: vec![0.0; 478] };
        let source = |v: u8| Source { picture: RgbImage::from_pixel(24, 24, image::Rgb([v; 3])), face: face.clone() };
        let mut t = Table { all: vec![Somebody::new(&ctx, 7, "a".into(), source(1)), Somebody::new(&ctx, 8, "b".into(), source(2))], ..Table::default() };
        let look = |t: &Table| t.all.iter().map(|s| s.source.picture.get_pixel(0, 0).0[0]).collect::<Vec<_>>();
        t.swap(&ctx, 8, Some(Arc::new(source(3))));
        // Made once more, the way back is still to the user's own.
        t.swap(&ctx, 8, Some(Arc::new(source(4))));
        assert_eq!((look(&t), t.change, t.all[1].name.as_str()), (vec![1, 4], 2, "b"));
        t.swap(&ctx, 8, None);
        assert!(look(&t) == [1, 2] && t.all[1].original.is_none());
        // Whoever was taken off meanwhile is left alone, and a stop ends all of them.
        t.swap(&ctx, 9, None);
        (t.facing, t.turned) = (Some(7), vec![8]);
        assert!(t.is_busy());
        t.failed();
        assert!(!t.is_busy() && t.change == 3);
        let head = mix::headshot(&source(5), [64, 80]);
        assert_eq!((head.dimensions(), head.get_pixel(32, 40).0), ((64, 80), [5; 3]));
    }

    #[test]
    fn a_new_portrait_makes_the_other_angles_old() {
        let ctx = Context::default();
        let folder = std::env::temp_dir().join(format!("artmancer-cooked-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let file = folder.join("a.png");
        RgbImage::new(8, 12).save(&file).unwrap();
        let mut t = Table::default();
        for d in [Dish::Portrait, Dish::Front, Dish::Half] {
            t.cooking = Some(d);
            assert!(t.made(&ctx, Some(&file)));
        }
        assert_eq!((t.dishes.len(), t.first()), (3, Some(Dish::Front)));
        // An image of the scene is none of its business.
        assert!(!t.made(&ctx, Some(&file)));
        t.cooking = Some(Dish::Portrait);
        t.made(&ctx, Some(&file));
        assert_eq!((t.dishes.len(), t.first()), (1, Some(Dish::Portrait)));
        // A stop ends the ones that wait, too.
        (t.cooking, t.big, t.queue) = (Some(Dish::Front), Some(Dish::Front), vec![Dish::Half]);
        t.failed();
        assert!(t.next().is_none() && t.big.is_none() && t.dishes.len() == 1);
        std::fs::remove_dir_all(&folder).unwrap();
    }

    #[test]
    fn nothing_from_behind_comes_along() {
        let picture = RgbImage::from_pixel(4, 2, image::Rgb([10, 20, 30]));
        let mask = image::GrayImage::from_fn(4, 2, |x, _| image::Luma([if x < 2 { 255 } else { 0 }]));
        let new = on_plain(&picture, &mask);
        assert_eq!((new.get_pixel(0, 0).0, new.get_pixel(3, 1).0), ([10, 20, 30], [205; 3]));
        // The other angles wait until that is done.
        let ctx = Context::default();
        let mut t = Table { queue: vec![Dish::Front], ..Table::default() };
        t.dishes.insert(Dish::Portrait, Cooked::new(&ctx, picture.clone()));
        assert!(t.next().is_none() && t.queue.len() == 1);
        t.plain = Some((t.dishes[&Dish::Portrait].picture.clone(), new));
        assert!(t.next().is_some_and(|f| f.words.contains("exactly from the front")) && t.queue.is_empty());
    }

    #[test]
    fn the_model_hears_who_it_is() {
        let words = Dish::Turned.words(Some(Whom::Man));
        assert!(words.starts_with("A photo of the man in <image_1>, head and shoulders, his head turned"), "{words}");
        assert!(Dish::Portrait.words(None).contains("the person in <image_1>"));
        assert!([Dish::Portrait, Dish::Front, Dish::Turned, Dish::Profile, Dish::Half].iter().all(|d| d.words(None).ends_with(SKIN)));
    }
}
