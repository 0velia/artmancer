//! A scene of Studio: pictures on top of each other. No window in here, so all of it can be tested.

use std::io::{Cursor, Read, Seek, Write};
use std::path::Path;
use std::sync::Arc;

use figure::set::{self, Block, Eye, Form, Ground, Paint, Placed, Shade, Side, Skin, Solid, Stand};
use figure::Figure;
use image::{GrayImage, ImageFormat, Luma, Rgba, RgbaImage};
use serde::{Deserialize, Serialize};

use super::kitchen::Flavour;
use crate::mask::Mask;
use crate::sizes::Size;

/// Pictures are kept with no side longer than this. No scene is larger.
pub const LONGEST: u32 = 3072;
/// What shows where no layer is.
pub const BACK: u8 = 128;
/// A layer can't get lost by making it too small.
const SMALLEST: f32 = 16.0;

#[derive(Clone)]
pub struct Layer {
    /// The same for as long as the layer exists, in every copy of the scene.
    pub id: u64,
    pub name: String,
    pub picture: Arc<RgbaImage>,
    /// White is what was cut out of the picture. The rest is only hidden.
    pub cut: Option<Arc<GrayImage>>,
    /// The part of the picture that the layer is about, as left, top, right and bottom. What
    /// is outside of it was cut away, too.
    pub frame: [u32; 4],
    pub place: Place,
    /// A mannequin, of which the picture is only a drawing, and who it stands for.
    pub figure: Option<Figure>,
    /// What stands in the 3D set of the scene, and what is part of it: a wall, a box, or the
    /// ground. Their pictures and places follow from it, see `arrange`.
    pub stand: Option<Stand>,
    pub solid: Option<Solid>,
    pub ground: Option<Ground>,
    /// The image that lies on a wall, on an area or on the ground.
    pub paint: Option<Arc<Paint>>,
    /// The finished picture of an object, from the side it was made for.
    pub skin: Option<Arc<Skin>>,
    made: Option<Drawn>,
    /// How much of its turn comes from a camera that looks down on it.
    leans: f32,
    /// A background that a model makes from its words, and whether it has done so.
    pub backdrop: Option<bool>,
    /// Who it stands for, or what a shape is.
    pub who: String,
    /// What the face of a mannequin does: "smiling broadly, eyes closed".
    pub mien: String,
    /// The files of the RefMods that show who it becomes, and what it wears.
    pub cast: Option<String>,
    pub wears: Option<String>,
    /// The file of a LoRA that knows this character, and how strong it is.
    pub lora: Option<(String, f32)>,
    /// Where the face, the hair and the skin of somebody in a picture are, once it was looked for.
    pub bare: Option<Arc<GrayImage>>,
    /// Who stands there while a model makes somebody new, as large as the picture (see
    /// `Painted::stand`), and what the old face does.
    pub absent: Option<(Arc<RgbaImage>, String)>,
    pub shown: bool,
    /// Nothing on the canvas moves, turns, poses or deletes it, and clicks go through it.
    pub locked: bool,
    pub opacity: f32,
    /// How far its edge fades, in hundredths of the shorter side.
    pub soft: f32,
}

/// Where a layer is, how large, and which way round.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Place {
    /// Its middle, in pixels of the scene.
    pub at: [f32; 2],
    /// Pixels of the scene for one of the picture.
    pub scale: f32,
    /// Clockwise.
    pub turn: f32,
    pub flip: bool,
}

/// What a picture of the 3D set was drawn from, with and without everything around it.
#[derive(Clone, PartialEq)]
struct Drawn {
    own: String,
    all: String,
    fine: bool,
}

/// The same place in two pictures, in pixels of each.
pub type Pair = ([f32; 2], [f32; 2]);

impl Place {
    /// From the layer, where the middle of its frame is 0, to the scene.
    pub fn out(&self, [x, y]: [f32; 2]) -> [f32; 2] {
        let x = if self.flip { -x } else { x } * self.scale;
        let y = y * self.scale;
        let (sin, cos) = self.turn.sin_cos();
        [self.at[0] + x * cos - y * sin, self.at[1] + x * sin + y * cos]
    }

    /// The way back.
    pub fn back(&self, [x, y]: [f32; 2]) -> [f32; 2] {
        let (x, y) = (x - self.at[0], y - self.at[1]);
        let (sin, cos) = self.turn.sin_cos();
        let (x, y) = ((x * cos + y * sin) / self.scale, (y * cos - x * sin) / self.scale);
        [if self.flip { -x } else { x }, y]
    }
}

impl Layer {
    /// How wide and how high an image for all of it is in metres, if it is flat. A long wall is
    /// too much for one image: then it goes on in a mirror.
    pub fn plane(&self) -> Option<[f32; 2]> {
        const LONG: f32 = 2.5;
        let [w, h] = match (self.solid, self.ground) {
            (_, Some(_)) => [6.0, 6.0],
            (Some(s), _) if matches!(s.form, Form::Wall | Form::Panel) => [s.size[0], s.size[1]],
            (Some(s), _) if s.form == Form::Area => [s.size[0], s.size[2]],
            _ => return None,
        };
        Some([w.min(h * LONG), h.min(w * LONG)])
    }

    /// Lays an image on it, or takes it off again.
    pub fn cover(&mut self, image: Option<image::RgbImage>, metres: [f32; 2]) {
        self.paint = image.map(|i| Arc::new(Paint::new(i, metres)));
        if self.paint.is_some() && self.ground.is_some() {
            self.ground = Some(Ground::Solid);
        }
        self.made = None;
    }

    /// How large its image is, and whether it starts again at its edges.
    pub fn tile(&mut self, metres: [f32; 2], tiled: bool) {
        if let Some(p) = self.paint.as_deref().filter(|p| (p.metres, p.tiled) != (metres, tiled)) {
            (self.paint, self.made) = (Some(Arc::new(p.laid(metres, tiled))), None);
        }
    }

    /// The picture of an object, or none.
    pub fn dress(&mut self, skin: Option<Skin>) {
        (self.skin, self.made) = (skin.map(Arc::new), None);
    }

    /// An object of the set, which isn't flat.
    pub fn is_object(&self) -> bool {
        self.solid.is_some() && self.plane().is_none()
    }

    /// Whether its image can be seen.
    pub fn is_painted(&self) -> bool {
        self.paint.is_some() && self.ground.is_none_or(|g| g == Ground::Solid)
    }

    /// Whether somebody in a picture becomes somebody else.
    pub fn is_recast(&self) -> bool {
        self.is_picture() && !self.is_blank() && (self.cast.is_some() || self.wears.is_some() || self.lora.is_some())
    }

    /// Whether it's a picture of the user's, and not something drawn from numbers.
    pub fn is_picture(&self) -> bool {
        self.figure.is_none() && self.solid.is_none() && self.ground.is_none()
    }

    /// A background that nobody has made yet.
    pub fn is_blank(&self) -> bool {
        self.backdrop == Some(false)
    }

    pub fn sides(&self) -> [f32; 2] {
        let [l, t, r, b] = self.frame;
        [(r - l) as f32, (b - t) as f32]
    }

    /// Left above, right above, right below, left below, as the picture has them.
    pub fn corners(&self) -> [[f32; 2]; 4] {
        let [w, h] = self.sides().map(|s| s / 2.0);
        [[-w, -h], [w, -h], [w, h], [-w, h]].map(|c| self.place.out(c))
    }

    /// Whether something of it can be seen here.
    pub fn is_at(&self, point: [f32; 2]) -> bool {
        self.pixel_at(point).is_some()
    }

    /// Whether the face, the hair or the skin of the one in this picture is here.
    fn is_bare_at(&self, point: [f32; 2]) -> bool {
        self.pixel_at(point).zip(self.bare.as_ref()).is_some_and(|((x, y), b)| b.get_pixel(x, y).0[0] > 100)
    }

    fn pixel_at(&self, point: [f32; 2]) -> Option<(u32, u32)> {
        self.pixel_in(point).filter(|&(x, y)| self.picture.get_pixel(x, y).0[3] > 40 && self.cut.as_ref().is_none_or(|c| c.get_pixel(x, y).0[0] > 40))
    }

    /// The pixel of the picture that lies here, whether it can be seen or not.
    pub fn pixel_in(&self, point: [f32; 2]) -> Option<(u32, u32)> {
        let ([x, y], [w, h]) = (self.place.back(point), self.sides());
        let (x, y) = (x + w / 2.0, y + h / 2.0);
        if x < 0.0 || y < 0.0 || x >= w || y >= h {
            return None;
        }
        Some((x as u32 + self.frame[0], y as u32 + self.frame[1]))
    }

    pub fn resize(&mut self, scale: f32) {
        let [w, h] = self.sides();
        self.place.scale = scale.clamp(SMALLEST / w.min(h), 20.0);
    }

    /// The part that can be seen, as left, top, right and bottom of the picture.
    fn seen(&self) -> Option<[u32; 4]> {
        let mut all: Option<[u32; 4]> = None;
        for (x, y, p) in self.picture.enumerate_pixels() {
            if p.0[3] > 8 && self.cut.as_ref().is_none_or(|c| c.get_pixel(x, y).0[0] > 8) {
                let [l, t, r, b] = all.unwrap_or([x, y, x + 1, y + 1]);
                all = Some([l.min(x), t.min(y), r.max(x + 1), b.max(y + 1)]);
            }
        }
        all
    }

    /// Puts the frame around what can be seen, which stays where it is. Nothing is lost.
    pub fn trim(&mut self) {
        let (w, h) = self.picture.dimensions();
        let Some([l, t, r, b]) = self.seen() else { return };
        // A little room, or the edge would lie under the frame.
        let room = ((r - l).max(b - t) / 50).max(2);
        let new = [l.saturating_sub(room), t.saturating_sub(room), (r + room).min(w), (b + room).min(h)];
        let middle = |f: [u32; 4]| [(f[0] + f[2]) as f32 / 2.0, (f[1] + f[3]) as f32 / 2.0];
        let (old, now) = (middle(self.frame), middle(new));
        self.place.at = self.place.out([now[0] - old[0], now[1] - old[1]]);
        self.frame = new;
    }

    /// Draws the mannequin in another way. It keeps its place on the stage.
    pub fn set_figure(&mut self, new: Figure, fine: bool) {
        self.figure = Some(new);
        self.made = None;
        self.picture = Arc::new(new.draw(fine));
        self.trim();
    }

    /// From a pixel of the whole picture to the scene.
    pub fn of_picture(&self, [x, y]: [f32; 2]) -> [f32; 2] {
        let [l, t, r, b] = self.frame.map(|v| v as f32);
        self.place.out([x - (l + r) / 2.0, y - (t + b) / 2.0])
    }

    /// The way back.
    pub fn to_picture(&self, point: [f32; 2]) -> [f32; 2] {
        let ([x, y], [l, t, r, b]) = (self.place.back(point), self.frame.map(|v| v as f32));
        [x + (l + r) / 2.0, y + (t + b) / 2.0]
    }

    /// Shows only this part of the picture, or all of it.
    pub fn set_cut(&mut self, cut: Option<GrayImage>) {
        self.cut = cut.map(Arc::new);
        self.trim();
    }

    /// The part in the frame alone, with no side longer than this.
    pub fn small(&self, most: u32) -> Self {
        let [l, t, r, b] = self.frame;
        let picture = at_most(image::imageops::crop_imm(&*self.picture, l, t, r - l, b - t).to_image(), most);
        let (w, h) = picture.dimensions();
        let cut = self.cut.as_ref().map(|c| {
            let c = image::imageops::crop_imm(&**c, l, t, r - l, b - t).to_image();
            Arc::new(if c.dimensions() == (w, h) { c } else { image::imageops::resize(&c, w, h, image::imageops::FilterType::Triangle) })
        });
        Self { picture: Arc::new(picture), cut, frame: [0, 0, w, h], ..self.clone() }
    }

    /// Other colours for the same picture. What is clear in it stays clear.
    pub fn repaint(&mut self, new: &image::RgbImage) {
        let mut picture = (*self.picture).clone();
        let (w, h) = picture.dimensions();
        let other = (new.dimensions() != (w, h)).then(|| image::imageops::resize(new, w, h, image::imageops::FilterType::Lanczos3));
        for (p, n) in picture.pixels_mut().zip(other.as_ref().unwrap_or(new).pixels()) {
            p.0[..3].copy_from_slice(&n.0);
        }
        self.picture = Arc::new(picture);
        (self.bare, self.absent) = (None, None);
    }

    /// For a model to look at: only what can be seen. Behind it is this small picture, so large
    /// that nothing in it can be made out, or grey.
    pub fn shot(&self, most: u32, behind: Option<&image::RgbImage>) -> image::RgbImage {
        let look = self.small(most).look();
        let (w, h) = look.dimensions();
        let back = behind.map(|b| image::imageops::resize(&image::imageops::blur(b, 5.0), w, h, image::imageops::FilterType::Triangle));
        image::RgbImage::from_fn(w, h, |x, y| {
            let [r, g, b, a] = look.get_pixel(x, y).0;
            let back = back.as_ref().map_or([BACK; 3], |b| b.get_pixel(x, y).0);
            image::Rgb([0, 1, 2].map(|c| ([r, g, b][c] as u32 + back[c] as u32 * (255 - a as u32) / 255).min(255) as u8))
        })
    }

    /// Whether both look and lie the same. Pictures are compared by where they are kept.
    pub fn same(&self, other: &Self) -> bool {
        let cut = match (&self.cut, &other.cut) {
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            (a, b) => a.is_none() && b.is_none(),
        };
        // Where something of the 3D set is in the picture, and how it is seen, follows from the
        // rest.
        let set = |l: &Self| l.stand.is_some() || l.ground.is_some();
        let figure = |l: &Self| l.figure.map(|f| if set(l) { Figure { around: 0.0, above: 0.0, far: 0.0, ..f } } else { f });
        // Going around and back loses the last digits.
        let around = |l: &Self| l.figure.map_or(0.0, |f| f.around);
        let turned = (around(self) - around(other) + 540.0).rem_euclid(360.0) - 180.0;
        let place = |l: &Self| if set(l) { (None, l.place.flip) } else { (Some((l.frame, l.place)), l.place.flip) };
        let rest = |l: &Self| (l.id, place(l), figure(l), l.shown, l.locked, l.backdrop, l.opacity, l.soft);
        let paint = match (&self.paint, &other.paint) {
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            (a, b) => a.is_none() && b.is_none(),
        };
        let skin = match (&self.skin, &other.skin) {
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            (a, b) => a.is_none() && b.is_none(),
        };
        turned.abs() < 0.05 && cut && paint && skin && (self.stand, self.solid, self.ground) == (other.stand, other.solid, other.ground) && (set(self) || Arc::ptr_eq(&self.picture, &other.picture)) && rest(self) == rest(other) && self.name == other.name && (&self.who, &self.mien, &self.cast, &self.wears, &self.lora) == (&other.who, &other.mien, &other.cast, &other.wears, &other.lora)
    }

    /// As it is drawn: cut out, with its soft edge, and each colour times how solid it is.
    pub fn look(&self) -> RgbaImage {
        self.small(u32::MAX).cleaned().drawn()
    }

    /// Takes the old background out along the cut: out of the colours there, and what is nothing
    /// but background goes. Hair that stood before a white wall had a pale line around it in the
    /// dark otherwise, and models kept it.
    pub fn cleaned(mut self) -> Self {
        /// So many pixels of the picture are one here, on both sides.
        const LESS: usize = 4;
        let Some(cut) = &self.cut else { return self };
        let (w, h) = (cut.width() as usize, cut.height() as usize);
        if cut.dimensions() != self.picture.dimensions() || w < LESS || h < LESS {
            return self;
        }
        let near = ((w.max(h) as f32 * 0.002).round() as usize).max(3);
        let there: Vec<f32> = self.picture.pixels().zip(cut.iter()).map(|(p, c)| p.0[3] as f32 * *c as f32 / 65025.0).collect();
        // Surely the one, and surely the other: nothing else is close by.
        let around = mean(&there, w, h, near);
        let inside: Vec<f32> = around.iter().map(|m| ((m - 0.85) / 0.15).clamp(0.0, 1.0)).collect();
        let outside: Vec<f32> = around.iter().zip(self.picture.pixels()).map(|(m, p)| if p.0[3] == 255 { ((0.05 - m) / 0.05).clamp(0.0, 1.0) } else { 0.0 }).collect();
        let (sw, sh) = (w.div_ceil(LESS), h.div_ceil(LESS));
        // The colour that surely belongs to one of them, around each place. What is near counts
        // most, and what is far only where nothing is near.
        let color = |weight: &[f32]| -> Vec<[f32; 4]> {
            let mut all = [0; 4].map(|_| vec![0.0f32; sw * sh]);
            for (i, (p, m)) in self.picture.pixels().zip(weight).enumerate().filter(|(_, (_, m))| **m > 0.0) {
                let to = i / w / LESS * sw + i % w / LESS;
                (0..3).for_each(|c| all[c][to] += p.0[c] as f32 * m);
                all[3][to] += m;
            }
            let mut out = vec![[0.0; 4]; sw * sh];
            for (far, much) in [(1, 1.0), (4, 0.01), (16, 0.0001), (64, 0.000001)] {
                for (c, v) in all.iter().enumerate() {
                    let far = (near * 3 / LESS).max(1) * far;
                    let v = mean(&mean(v, sw, sh, far), sw, sh, far);
                    out.iter_mut().zip(v).for_each(|(o, v)| o[c] += v * much);
                }
            }
            out
        };
        let [own, old] = [color(&inside), color(&outside)];
        let at = |v: &[[f32; 4]], x: usize, y: usize| -> Option<[f32; 3]> {
            let place = |v: usize, most: usize| {
                let v = ((v as f32 + 0.5) / LESS as f32 - 0.5).clamp(0.0, most as f32 - 1.0);
                (v as usize, (v as usize + 1).min(most - 1), v.fract())
            };
            let ((x0, x1, u), (y0, y1, t)) = (place(x, sw), place(y, sh));
            let sum: [f32; 4] = std::array::from_fn(|c| {
                let row = |y: usize| v[y * sw + x0][c] * (1.0 - u) + v[y * sw + x1][c] * u;
                row(y0) * (1.0 - t) + row(y1) * t
            });
            (sum[3] > 1e-9).then(|| [0, 1, 2].map(|c| sum[c] / sum[3]))
        };
        let (mut picture, mut cut) = ((*self.picture).clone(), (**cut).clone());
        for (i, (p, k)) in picture.pixels_mut().zip(cut.iter_mut()).enumerate() {
            if inside[i] >= 1.0 || there[i] <= 0.0 {
                continue;
            }
            let Some((own, old)) = at(&own, i % w, i / w).zip(at(&old, i % w, i / w)) else { continue };
            let way = [0, 1, 2].map(|c| old[c] - own[c]);
            let long: f32 = way.iter().map(|v| v * v).sum();
            // Too much alike to tell them apart, and then hardly a line shows either.
            let sure = ((long.sqrt() - 70.0) / 60.0).clamp(0.0, 1.0) * (1.0 - inside[i]);
            let much = (0..3).map(|c| (p.0[c] as f32 - own[c]) * way[c]).sum::<f32>() / long.max(1.0);
            let much = ((much - 0.08) / 0.8).clamp(0.0, 1.0) * sure;
            for (v, way) in p.0.iter_mut().zip(way) {
                *v = (*v as f32 - much * way).round().clamp(0.0, 255.0) as u8;
            }
            *k = (*k).min(((1.0 - much) * 255.0).round() as u8);
        }
        (self.picture, self.cut) = (Arc::new(picture), Some(Arc::new(cut)));
        self
    }

    /// For a layer without a frame of its own, see `small`.
    pub fn drawn(&self) -> RgbaImage {
        let (w, h) = self.picture.dimensions();
        let mut solid: Vec<f32> = self.picture.pixels().map(|p| p.0[3] as f32 / 255.0).collect();
        if let Some(cut) = &self.cut {
            solid.iter_mut().zip(cut.iter()).for_each(|(s, c)| *s *= *c as f32 / 255.0);
        }
        let far = (self.soft / 100.0 * w.min(h) as f32 / 2.0).round() as usize;
        if far > 0 {
            // Three times the mean is close to a round brush. Only inwards, or it would show
            // what was cut away.
            let mut soft = solid.clone();
            (0..3).for_each(|_| soft = mean(&soft, w as usize, h as usize, far.div_ceil(2)));
            solid.iter_mut().zip(soft).for_each(|(s, m)| *s = s.min(((m - 0.5) * 2.0).clamp(0.0, 1.0)));
        }
        let mut out = (*self.picture).clone();
        for (p, s) in out.pixels_mut().zip(solid) {
            let [r, g, b] = [0, 1, 2].map(|c| (p.0[c] as f32 * s).round() as u8);
            p.0 = [r, g, b, (s * 255.0).round() as u8];
        }
        out
    }
}

/// The mean of all that is at most `far` away. Outside of the picture there is nothing.
fn mean(v: &[f32], w: usize, h: usize, far: usize) -> Vec<f32> {
    let whole = (2 * far + 1) as f64;
    let line = |get: &dyn Fn(usize) -> f32, n: usize, put: &mut dyn FnMut(usize, f32)| {
        let mut sums = vec![0f64; n + 1];
        (0..n).for_each(|i| sums[i + 1] = sums[i] + get(i) as f64);
        (0..n).for_each(|i| put(i, ((sums[(i + far + 1).min(n)] - sums[i.saturating_sub(far)]) / whole) as f32));
    };
    let (mut across, mut out) = (vec![0.0; v.len()], vec![0.0; v.len()]);
    (0..h).for_each(|y| line(&|x| v[y * w + x], w, &mut |x, m| across[y * w + x] = m));
    (0..w).for_each(|x| line(&|y| across[y * w + x], h, &mut |y, m| out[y * w + x] = m));
    out
}

/// The lowest layer is the first one.
#[derive(Clone)]
pub struct Scene {
    pub name: String,
    pub size: Size,
    pub layers: Vec<Layer>,
    /// From where the ground and all that stands on it are seen.
    pub eye: Eye,
    /// The one that makes the image, while somebody looks around with another.
    pub shot: Option<Eye>,
    /// What the user says about all of it. Kept with a scene, but not with a step of undo.
    pub words: String,
    /// Only in a recipe: how its image was made, and that image, for its card.
    pub flavour: Option<Flavour>,
    pub cover: Option<Arc<image::RgbImage>>,
    next: u64,
}

fn usual_eye(size: Size) -> Eye {
    let (w, h) = (size.w as f32, size.h as f32);
    Eye { middle: w / 2.0, horizon: h * 0.42, lens: h * 1.2, high: 1.5, at: [0.0; 2], turn: 0.0, tilt: 0.0 }
}

impl Default for Scene {
    fn default() -> Self {
        let size = Size { w: 1664, h: 1248 };
        Self { name: String::new(), size, layers: Vec::new(), eye: usual_eye(size), shot: None, words: String::new(), flavour: None, cover: None, next: 1 }
    }
}

/// What is white in a mask reaches so many pixels further, as with a round brush.
pub fn grown(mask: &GrayImage, far: i64) -> GrayImage {
    let (w, h) = (mask.width() as i64, mask.height() as i64);
    let mut out = GrayImage::new(mask.width(), mask.height());
    // How far a line reaches at each height of the brush.
    let brush: Vec<(i64, i64)> = (-far..=far).map(|y| (y, ((far * far - y * y) as f32).sqrt() as i64)).collect();
    for from in 0..h {
        let white: Vec<i64> = (0..w).filter(|x| mask.get_pixel(*x as u32, from as u32).0[0] > 0).collect();
        for (dy, reach) in brush.iter().filter(|b| !white.is_empty() && (0..h).contains(&(from + b.0))) {
            // Up to where this line is white already.
            let mut done = 0;
            for x in &white {
                for x in (x - reach).max(done)..=(x + reach).min(w - 1) {
                    out.put_pixel(x as u32, (from + dy) as u32, Luma([255]));
                    done = x + 1;
                }
            }
        }
    }
    out
}

impl Scene {
    pub fn layer(&self, id: u64) -> Option<&Layer> {
        self.layers.iter().find(|l| l.id == id)
    }

    pub fn layer_mut(&mut self, id: u64) -> Option<&mut Layer> {
        self.layers.iter_mut().find(|l| l.id == id)
    }

    fn new_id(&mut self) -> u64 {
        self.next += 1;
        self.next - 1
    }

    /// The first one fills the scene. Later ones fit inside, a bit smaller. Returns its id.
    pub fn add(&mut self, name: String, picture: RgbaImage) -> u64 {
        let picture = at_most(picture, LONGEST);
        let (w, h) = (self.size.w as f32, self.size.h as f32);
        let id = self.new_id();
        let frame = [0, 0, picture.width(), picture.height()];
        let mut layer = Layer {
            id,
            name,
            picture: Arc::new(picture),
            cut: None,
            frame,
            place: Place { at: [w / 2.0, h / 2.0], scale: 1.0, turn: 0.0, flip: false },
            figure: None,
            stand: None,
            solid: None,
            ground: None,
            paint: None,
            skin: None,
            made: None,
            leans: 0.0,
            backdrop: None,
            who: String::new(),
            mien: String::new(),
            cast: None,
            wears: None,
            lora: None,
            bare: None,
            absent: None,
            shown: true,
            locked: false,
            opacity: 1.0,
            soft: 0.0,
        };
        if layer.picture.pixels().any(|p| p.0[3] <= 8) {
            layer.trim();
            layer.place.at = [w / 2.0, h / 2.0];
        }
        let [across, down] = [w / layer.sides()[0], h / layer.sides()[1]];
        // The first one is the background, also when mannequins came before it.
        let first = !self.layers.iter().any(Layer::is_picture);
        layer.place.scale = if first { across.max(down) } else { across.min(down) * 0.8 };
        self.layers.insert(if first { 0 } else { self.layers.len() }, layer);
        id
    }

    /// Whether there is a ground, or something that stands on it.
    pub fn has_set(&self) -> bool {
        self.layers.iter().any(|l| l.ground.is_some() || l.stand.is_some())
    }

    /// Something drawn from numbers. Its picture follows.
    fn add_drawn(&mut self, name: &str, at: usize) -> &mut Layer {
        let id = self.add(name.into(), RgbaImage::from_pixel(1, 1, Rgba([128, 128, 128, 255])));
        let i = self.layers.iter().position(|l| l.id == id).expect("just added");
        let mut l = self.layers.remove(i);
        l.place.scale = 1.0;
        let at = at.min(self.layers.len());
        self.layers.insert(at, l);
        &mut self.layers[at]
    }

    /// The ground, right above the background. There is only one.
    pub fn add_ground(&mut self) -> u64 {
        if let Some(l) = self.layers.iter().find(|l| l.ground.is_some()) {
            return l.id;
        }
        if !self.has_set() {
            // The one mannequin that is there keeps its size: the horizon goes where a person's
            // eyes would be.
            let man = self.layers.iter().find_map(|l| Some((l.of_picture(set::feet(&l.figure?))[1], l.place.scale * figure::per_metre())));
            if let Some((feet, metre)) = man {
                let h = self.size.h as f32;
                self.eye.horizon = (feet - metre * self.eye.high).clamp(-h, h * 0.95);
            }
        }
        let at = self.layers.first().is_some_and(|l| l.is_picture() && l.cut.is_none()) as usize;
        let l = self.add_drawn("Ground", at);
        l.ground = Some(Ground::default());
        l.id
    }

    /// A shape on the ground, below the mannequins.
    pub fn add_solid(&mut self, solid: Solid, at: Option<[f32; 2]>) -> u64 {
        self.add_ground();
        let (w, h) = (self.size.w as f32, self.size.h as f32);
        let high = if solid.form == Form::Wall { 0.3 } else { 0.6 };
        let far = self.eye.skyline().max(-h * 0.5);
        let pixel = [w / 2.0, far + (h - far).max(h * 0.2) * high];
        // It faces whoever looks.
        let solid = if at.is_none() { Solid { turn: (solid.turn + self.eye.turn + 180.0).rem_euclid(360.0) - 180.0, ..solid } } else { solid };
        let at = at.unwrap_or_else(|| self.eye.floor(pixel, 0.0));
        let count = self.layers.iter().filter(|l| l.solid.is_some_and(|s| s.form.name() == solid.form.name())).count();
        let name = if count == 0 { solid.form.name().to_string() } else { format!("{} {}", solid.form.name(), count + 1) };
        let below = self.layers.iter().position(|l| l.figure.is_some()).unwrap_or(self.layers.len());
        let l = self.add_drawn(&name, below);
        (l.solid, l.stand) = (Some(solid), Some(Stand::new(at)));
        l.id
    }

    /// The shapes that can be seen, without this one. What stands on another is higher.
    pub fn blocks(&self, without: Option<u64>) -> Vec<(u64, Block)> {
        let mut all: Vec<(u64, Block)> = Vec::new();
        for l in self.layers.iter().filter(|l| l.shown && Some(l.id) != without) {
            let (Some(solid), Some(stand)) = (l.solid, l.stand) else { continue };
            let lies = matches!(solid.form, Form::Area | Form::Panel | Form::Wall);
            let below = if lies { 0.0 } else { set::top(&all.iter().map(|b| b.1).collect::<Vec<_>>(), stand.at) };
            all.push((l.id, Block { solid, at: stand.at, up: below + stand.up }));
        }
        all
    }

    /// A shape as it stands in the set.
    pub fn block(&self, id: u64) -> Option<Block> {
        self.blocks(None).into_iter().find(|b| b.0 == id).map(|b| b.1)
    }

    /// Whether an image of its own is seen on a layer, from here.
    pub fn is_finished(&self, l: &Layer) -> bool {
        l.is_painted() || l.skin.as_ref().is_some_and(|s| self.block(l.id).is_some_and(|b| s.fits(&b, &self.eye)))
    }

    /// Lets a mannequin stand on the ground, where its feet are now.
    pub fn put_on_ground(&mut self, id: u64) {
        self.add_ground();
        let Some(l) = self.layer(id) else { return };
        let Some(f) = l.figure else { return };
        let mut feet = l.of_picture(set::feet(&f));
        // Not at the end of the world.
        if self.eye.is_level() {
            feet[1] = feet[1].max(self.eye.horizon + self.eye.lens * self.eye.high / 25.0);
        }
        let blocks: Vec<Block> = self.blocks(None).into_iter().map(|b| b.1).collect();
        let at = set::floor(&self.eye, &blocks, feet);
        if let Some(l) = self.layer_mut(id) {
            l.stand = Some(Stand::new(at));
            (l.place.turn, l.leans) = (0.0, 0.0);
        }
    }

    /// A new one stands beside those that are there already.
    pub fn put_new_on_ground(&mut self, id: u64, count: usize) {
        let (w, h) = (self.size.w as f32, self.size.h as f32);
        let aside = [0.5, 0.3, 0.7, 0.4, 0.6][count % 5];
        let far = self.eye.skyline().max(-h);
        let low = (far + (h - far) * 0.75).max(far + 20.0);
        let blocks: Vec<Block> = self.blocks(None).into_iter().map(|b| b.1).collect();
        let at = set::floor(&self.eye, &blocks, [w * aside, low]);
        if let Some(l) = self.layer_mut(id) {
            l.stand = Some(Stand::new(at));
        }
    }

    /// The corners of a drawn shape.
    pub fn vertices(&self, l: &Layer) -> Vec<[f32; 2]> {
        let (Some(solid), Some(stand)) = (l.solid, l.stand) else { return Vec::new() };
        Block { solid, at: stand.at, up: stand.up }.corners(&self.eye)
    }

    /// Puts one of them somewhere else. `old`: the layer as it was before.
    pub fn move_vertex(&mut self, old: &Layer, n: usize, to: [f32; 2]) {
        let mut all = self.vertices(old);
        let (Some(solid), Some(stand)) = (old.solid, old.stand) else { return };
        let Some(v) = all.get_mut(n) else { return };
        *v = to;
        let Some(mut new) = Block::drawn(solid.form, &all, &self.eye) else { return };
        if solid.form == Form::Area {
            new.solid.size[1] = solid.size[1];
        }
        if let Some(l) = self.layer_mut(old.id) {
            (l.solid, l.stand) = (Some(new.solid), Some(Stand { at: new.at, ..stand }));
        }
    }

    /// Moves a layer as far as the pointer went. What stands on the ground stays there.
    /// `old`: how it was before.
    pub fn move_by(&mut self, old: &Layer, [x, y]: [f32; 2]) {
        let stand = old.stand.map(|stand| {
            let lies = old.solid.is_some_and(|s| matches!(s.form, Form::Area | Form::Panel | Form::Wall));
            let blocks: Vec<Block> = if lies { Vec::new() } else { self.blocks(Some(old.id)).into_iter().map(|b| b.1).collect() };
            let [u, v] = self.eye.see([stand.at[0], set::top(&blocks, stand.at), -stand.at[1]]);
            Stand { at: set::floor(&self.eye, &blocks, [u + x, v + y]), ..stand }
        });
        let Some(l) = self.layer_mut(old.id) else { return };
        if stand.is_some() {
            l.stand = stand;
        } else if l.ground.is_none() {
            l.place.at = [old.place.at[0] + x, old.place.at[1] + y];
        }
    }

    /// Draws again what has changed in the 3D set. While something moves, only that, and quickly.
    pub fn arrange(&mut self, fine: bool) {
        self.draw_set(fine, false);
    }

    /// `even`: without any shadow, unless the user wants those of a sun.
    fn draw_set(&mut self, fine: bool, even: bool) {
        if !self.has_set() {
            return;
        }
        let (named, eye, size) = (self.blocks(None), self.eye, [self.size.w, self.size.h]);
        let blocks: Vec<Block> = named.iter().map(|b| b.1).collect();
        let men: Vec<(Figure, Stand)> = self.layers.iter().filter(|l| l.shown).filter_map(|l| Some((Figure { above: 0.0, far: 0.0, ..l.figure? }, l.stand?))).collect();
        let kept: Vec<Option<Arc<Skin>>> = named.iter().map(|(id, b)| self.layer(*id).and_then(|l| l.skin.clone()).filter(|s| s.fits(b, &eye))).collect();
        let skins: Vec<Option<&Skin>> = kept.iter().map(Option::as_deref).collect();
        let world = format!("{eye:?}{size:?}{blocks:?}{:?}", kept.iter().map(|s| s.as_ref().map(Arc::as_ptr)).collect::<Vec<_>>());
        let even = even && !self.layers.iter().any(|l| l.shown && l.ground == Some(Ground::Shadows));
        let lit = format!("{world}{men:?}{even}");
        let mut shades: Option<Vec<Shade>> = None;
        for l in &mut self.layers {
            // While it lives, no other image can be where this one is.
            let (paint, skin) = (l.paint.as_ref().map(|p| (Arc::as_ptr(p), p.metres, p.tiled)), l.skin.as_ref().map(Arc::as_ptr));
            let (own, all) = match (l.figure, l.solid, l.stand, l.ground) {
                (Some(f), _, Some(stand), _) => (format!("{eye:?}{:?}{stand:?}{:?}", Figure { above: 0.0, far: 0.0, ..f }, l.place.flip), world.clone()),
                (_, Some(solid), Some(stand), _) => (format!("{eye:?}{size:?}{solid:?}{stand:?}{paint:?}{skin:?}"), lit.clone()),
                (_, _, _, Some(how)) => (format!("{eye:?}{size:?}{how:?}{paint:?}"), lit.clone()),
                _ => continue,
            };
            if !l.shown || l.made.as_ref().is_some_and(|m| m.own == own && (!fine || m.fine && m.all == all)) {
                continue;
            }
            if let (Some(f), Some(stand)) = (l.figure, l.stand) {
                let placed = Placed::new(f, &stand, &eye, &blocks);
                l.figure = Some(placed.figure);
                l.picture = Arc::new(placed.draw(fine, &eye, &blocks, &skins));
                let (from, to, scale) = placed.touch(&eye);
                l.place.scale = scale;
                let leans = placed.leans(&eye).to_radians();
                l.place.turn += leans - std::mem::replace(&mut l.leans, leans);
                l.trim();
                let now = l.of_picture(from);
                l.place.at = [l.place.at[0] + to[0] - now[0], l.place.at[1] + to[1] - now[1]];
            } else {
                let shades = shades.get_or_insert_with(|| if fine { men.iter().map(|(f, s)| Shade::new(Placed::new(*f, s, &eye, &blocks))).collect() } else { Vec::new() });
                let shades = (!even).then_some(shades.as_slice());
                let (picture, [x, y]) = match (l.ground, named.iter().position(|b| b.0 == l.id)) {
                    (Some(how), _) => (set::draw_ground(how, &blocks, shades, l.paint.as_deref(), &eye, size, fine), [0, 0]),
                    (_, Some(i)) if skins[i].is_some() => set::draw_skin(i, &blocks, &skins, shades, &eye, size, fine),
                    (_, Some(i)) => set::draw_block(i, &blocks, &skins, shades, l.paint.as_deref(), &eye, size, fine),
                    _ => continue,
                };
                let (w, h) = picture.dimensions();
                l.picture = Arc::new(picture);
                l.frame = [0, 0, w, h];
                l.place = Place { at: [x as f32 + w as f32 / 2.0, y as f32 + h as f32 / 2.0], scale: 1.0, turn: 0.0, flip: false };
            }
            l.made = Some(Drawn { own, all, fine });
        }
    }

    /// As a model gets it: without the lines on the ground, and in even light.
    pub fn for_model(&self) -> Self {
        let mut new = self.clone();
        for l in new.layers.iter_mut().filter(|l| l.ground == Some(Ground::Lines)) {
            l.ground = Some(Ground::Clear);
        }
        new.draw_set(true, true);
        new
    }

    /// How bright the user's background is against plain, even light, for each colour. No model
    /// made a wall that was photographed by day dark enough for a night.
    pub fn tone(&self) -> [f32; 3] {
        /// How bright an image in even light is in the middle.
        const EVEN: f32 = 0.42;
        /// How much of the background's colour goes along.
        const TINT: f32 = 0.3;
        let Some(back) = self.layers.iter().find(|l| l.shown && l.opacity > 0.0 && l.is_picture() && !l.is_blank() && l.cut.is_none()) else { return [1.0; 3] };
        let small = back.shot(96, None);
        let light = |p: [f32; 3]| 0.3 * p[0] + 0.59 * p[1] + 0.11 * p[2];
        let all: Vec<[f32; 3]> = small.pixels().map(|p| p.0.map(|c| c as f32 / 255.0)).collect();
        let mut lights: Vec<f32> = all.iter().map(|p| light(*p)).collect();
        lights.sort_by(f32::total_cmp);
        // Not the mean: a few bright signs don't make a day.
        let bright = (lights[lights.len() / 2] / EVEN).clamp(0.25, 1.0);
        let mean = [0, 1, 2].map(|c| all.iter().map(|p| p[c]).sum::<f32>() / all.len() as f32);
        let whole = light(mean).max(0.02);
        mean.map(|c| bright * (1.0 + TINT * (c / whole - 1.0)))
    }

    /// People and things from photos go part of the way: the model still has to see them well.
    pub fn tone_cuts(&mut self) {
        const MUCH: f32 = 0.5;
        let tone = self.tone().map(|t| 1.0 + MUCH * (t - 1.0));
        for l in self.layers.iter_mut().filter(|l| l.is_picture() && l.cut.is_some()) {
            for p in Arc::make_mut(&mut l.picture).pixels_mut() {
                (0..3).for_each(|c| p.0[c] = (p.0[c] as f32 * tone[c]).round().min(255.0) as u8);
            }
        }
    }

    /// Gives the walls, the ground and the objects that are finished the brightness of the
    /// background.
    pub fn tone_finished(&mut self) {
        let tone = self.tone();
        let done: Vec<u64> = self.layers.iter().filter(|l| self.is_finished(l)).map(|l| l.id).collect();
        for l in self.layers.iter_mut().filter(|l| done.contains(&l.id)) {
            for p in Arc::make_mut(&mut l.picture).pixels_mut() {
                (0..3).for_each(|c| p.0[c] = (p.0[c] as f32 * tone[c]).round().min(255.0) as u8);
            }
        }
    }

    /// A mannequin as a layer, as large as fits.
    pub fn add_figure(&mut self, name: String, figure: Figure) -> u64 {
        let id = self.add(name, figure.draw(true));
        let high = self.size.h as f32;
        let l = self.layer_mut(id).expect("just added");
        l.figure = Some(figure);
        // Even the first one is no background.
        l.place.scale = high * 0.8 / l.sides()[1];
        id
    }

    /// A mannequin that covers a person in the picture of a layer, right above it. `points`: the
    /// same places of the body on the figure and in the picture, in pixels of each.
    pub fn cover(&mut self, id: u64, name: String, figure: Figure, points: &[Pair]) -> Option<u64> {
        let old = self.layer(id)?.clone();
        let new = self.add_figure(name, figure);
        // What size and place bring the points of the figure nearest to those of the person.
        let n = points.len().max(1) as f32;
        let mean = |f: &dyn Fn(&Pair) -> [f32; 2]| points.iter().map(f).fold([0.0; 2], |a, p| [a[0] + p[0] / n, a[1] + p[1] / n]);
        let (from, to) = (mean(&|p| p.0), mean(&|p| p.1));
        let (mut both, mut own) = (0.0, 0.0);
        for (a, b) in points {
            for i in 0..2 {
                both += (a[i] - from[i]) * (b[i] - to[i]);
                own += (a[i] - from[i]).powi(2);
            }
        }
        let k = if own > 1.0 && both > 0.0 { both / own } else { 1.0 };
        let l = self.layer_mut(new)?;
        let [x0, y0, x1, y1] = l.frame.map(|v| v as f32);
        let middle = [to[0] + k * ((x0 + x1) / 2.0 - from[0]), to[1] + k * ((y0 + y1) / 2.0 - from[1])];
        l.place = Place { at: old.of_picture(middle), scale: old.place.scale * k, ..old.place };
        // From the top of the pile to right above the picture, or above those that came before.
        let made = self.layers.pop()?;
        let i = self.layers.iter().position(|l| l.id == id)? + 1;
        self.layers.insert(i, made);
        Some(new)
    }

    /// Right above the old one, and a little beside it.
    pub fn copy(&mut self, id: u64) -> Option<u64> {
        let i = self.layers.iter().position(|l| l.id == id)?;
        let mut copy = self.layers[i].clone();
        copy.id = self.new_id();
        copy.locked = false;
        let aside = self.size.w as f32 / 40.0;
        copy.place.at = copy.place.at.map(|v| v + aside);
        let id = copy.id;
        self.layers.insert(i + 1, copy);
        Some(id)
    }

    /// An empty background behind everything, to be made from words. A picture that was there
    /// is only hidden.
    pub fn add_backdrop(&mut self) -> u64 {
        if let Some(l) = self.layers.first_mut().filter(|l| l.backdrop.is_some()) {
            l.shown = true;
            return l.id;
        }
        if let Some(old) = self.layers.first_mut().filter(|l| l.is_picture() && l.stand.is_none() && l.cut.is_none()) {
            old.shown = false;
        }
        let grey = RgbaImage::from_pixel(self.size.w, self.size.h, image::Rgba([96, 96, 96, 255]));
        let id = self.add("Background".into(), grey);
        let middle = [self.size.w as f32 / 2.0, self.size.h as f32 / 2.0];
        let l = self.layer_mut(id).expect("just added");
        (l.backdrop, l.place) = (Some(false), Place { at: middle, scale: 1.0, turn: 0.0, flip: false });
        self.put(id, 0);
        id
    }

    /// The image for such a background. It fills the scene, unless one of the same size was
    /// moved already.
    pub fn set_backdrop(&mut self, id: u64, image: image::RgbImage) {
        let size = self.size;
        let Some(l) = self.layer_mut(id) else { return };
        let picture = image::DynamicImage::ImageRgb8(image).into_rgba8();
        let (w, h) = picture.dimensions();
        if l.is_blank() || l.picture.dimensions() != (w, h) {
            let scale = (size.w as f32 / w as f32).max(size.h as f32 / h as f32);
            l.place = Place { at: [size.w as f32 / 2.0, size.h as f32 / 2.0], scale, turn: 0.0, flip: false };
            (l.cut, l.frame) = (None, [0, 0, w, h]);
        }
        (l.picture, l.backdrop) = (Arc::new(picture), Some(true));
    }

    /// Takes over which ids were used in another copy of it.
    pub fn follow(&mut self, other: &Self) {
        self.next = self.next.max(other.next);
    }

    pub fn same(&self, other: &Self) -> bool {
        (&self.name, self.size, self.eye, self.layers.len()) == (&other.name, other.size, other.eye, other.layers.len()) && self.layers.iter().zip(&other.layers).all(|(a, b)| a.same(b))
    }

    /// Sees the set with another eye. Nothing in it moves: a mannequin that turns its back to
    /// the new one still faces the same wall.
    fn turn_to(&mut self, new: Eye) {
        for l in &mut self.layers {
            if let (Some(f), Some(stand)) = (&mut l.figure, l.stand) {
                let by = self.eye.bearing(stand.at) - new.bearing(stand.at);
                f.around = (f.around + if l.place.flip { -by } else { by } + 540.0).rem_euclid(360.0) - 180.0;
            }
        }
        self.eye = new;
    }

    /// Looks around. The camera that makes the image stays where it is.
    pub fn look(&mut self, new: Eye) {
        self.shot.get_or_insert(self.eye);
        self.turn_to(new);
    }

    /// Back to the camera that makes the image. The camera that looked around, if there was one.
    pub fn back_to_shot(&mut self) -> Option<Eye> {
        let shot = self.shot.take()?;
        let now = self.eye;
        self.turn_to(shot);
        Some(now)
    }

    /// As the image will be made, whoever looks at it from elsewhere now.
    pub fn as_shot(&self) -> Self {
        let mut new = self.clone();
        new.back_to_shot();
        new
    }

    /// What to go around: the middle of all that stands here, and how far it reaches.
    pub fn center(&self) -> ([f32; 3], f32) {
        let all: Vec<([f32; 2], f32)> = self.layers.iter().filter(|l| l.shown).filter_map(|l| Some((l.stand?.at, l.solid.map_or(1.0, |s| s.size[0].hypot(s.size[2]) / 2.0)))).collect();
        if all.is_empty() {
            let [x, y] = self.eye.floor([self.size.w as f32 / 2.0, self.size.h as f32 * 0.8], 0.0);
            return ([x, 0.9, -y], 2.0);
        }
        let ends = |i: usize| all.iter().fold((f32::MAX, f32::MIN), |(a, b), (at, wide)| (a.min(at[i] - wide), b.max(at[i] + wide)));
        let (x, y) = (ends(0), ends(1));
        ([(x.0 + x.1) / 2.0, 0.9, -(y.0 + y.1) / 2.0], ((x.1 - x.0).hypot(y.1 - y.0) / 2.0).max(1.2))
    }

    /// Puts a layer at another place in the order.
    pub fn put(&mut self, id: u64, to: usize) {
        if let Some(i) = self.layers.iter().position(|l| l.id == id) {
            let l = self.layers.remove(i);
            self.layers.insert(to.min(self.layers.len()), l);
        }
    }

    /// The uppermost layer that can be seen here.
    pub fn at(&self, point: [f32; 2]) -> Option<u64> {
        self.layers.iter().rev().find(|l| l.shown && !l.locked && l.opacity > 0.0 && l.is_at(point)).map(|l| l.id)
    }

    /// Everything keeps its place, as seen from the middle, and grows with the scene.
    pub fn set_size(&mut self, new: Size) {
        let old = self.size;
        let grow = (new.w as f32 / old.w as f32).max(new.h as f32 / old.h as f32);
        for l in &mut self.layers {
            l.place.scale *= grow;
            l.place.at = [
                new.w as f32 / 2.0 + (l.place.at[0] - old.w as f32 / 2.0) * grow,
                new.h as f32 / 2.0 + (l.place.at[1] - old.h as f32 / 2.0) * grow,
            ];
        }
        for e in std::iter::once(&mut self.eye).chain(&mut self.shot) {
            e.middle = new.w as f32 / 2.0 + (e.middle - old.w as f32 / 2.0) * grow;
            e.horizon = new.h as f32 / 2.0 + (e.horizon - old.h as f32 / 2.0) * grow;
            e.lens *= grow;
        }
        self.size = new;
    }

    /// White where this layer is, and a little around it: room for hair and a coat.
    /// What lies in front of it stays as it is.
    pub fn around(&self, l: &Layer) -> GrayImage {
        // What somebody in a picture wears stays, if nothing else was chosen.
        let bare = l.is_picture() && l.bare.is_some() && l.wears.is_none();
        let mut mask = Mask::new(self.size).0;
        let w = mask.width();
        let step = self.size.w as f32 / w as f32;
        for (x, y, p) in mask.enumerate_pixels_mut() {
            let at = [(x as f32 + 0.5) * step, (y as f32 + 0.5) * step];
            if if bare { l.is_bare_at(at) } else { l.is_at(at) } {
                p.0 = [255];
            }
        }
        let [across, down] = l.sides();
        let long = across.max(down) * l.place.scale / step;
        // Between the legs and below the arms, too, or a long coat would have a bite in its hem.
        let gap = (long * 0.06).round() as i64;
        let mut out = if bare {
            grown(&mask, (long * 0.02).round() as i64)
        } else {
            let mut out = grown(&mask, (long * 0.055).round() as i64 + gap);
            image::imageops::invert(&mut out);
            out = grown(&out, gap);
            image::imageops::invert(&mut out);
            out
        };
        // New hair is often higher or fuller than the old, and would fade away at the edge.
        if let Some(head) = self.head(l).filter(|_| bare) {
            out.iter_mut().zip(head.iter()).for_each(|(o, h)| *o = (*o).max(*h));
        }
        self.uncover(&mut out, l);
        out
    }

    /// The head of a mannequin or of somebody who left a picture, with room for hair.
    pub fn head(&self, l: &Layer) -> Option<GrayImage> {
        let bust = l.figure.map(|f| f.bust());
        let mut mask = Mask::new(self.size).0;
        let step = self.size.w as f32 / mask.width() as f32;
        let (mut top, mut bottom) = (u32::MAX, 0);
        for (x, y, p) in mask.enumerate_pixels_mut() {
            let Some((px, py)) = l.pixel_in([(x as f32 + 0.5) * step, (y as f32 + 0.5) * step]) else { continue };
            let is = match (&bust, &l.absent) {
                (Some(b), _) => b.get_pixel(px, py).0[3] > 127,
                (None, Some((stand, _))) => stand.get_pixel(px, py).0[3] > 127,
                _ => false,
            };
            if is {
                p.0 = [255];
                (top, bottom) = (top.min(y), bottom.max(y));
            }
        }
        if top >= bottom {
            return None;
        }
        let mut out = grown(&mask, ((bottom - top) as f32 * 0.3).round() as i64);
        self.uncover(&mut out, l);
        Some(out)
    }

    /// Takes what lies in front of this layer out of a mask.
    fn uncover(&self, out: &mut GrayImage, l: &Layer) {
        let (w, h) = out.dimensions();
        let step = self.size.w as f32 / w as f32;
        let above: Vec<&Layer> = self.layers.iter().skip_while(|o| o.id != l.id).skip(1).filter(|o| o.shown && o.opacity > 0.5).collect();
        if !above.is_empty() {
            let front = GrayImage::from_fn(w, h, |x, y| {
                let at = [(x as f32 + 0.5) * step, (y as f32 + 0.5) * step];
                Luma([if above.iter().any(|o| o.is_at(at)) { 255 } else { 0 }])
            });
            // The edge of the new part is soft, and would reach into it.
            let room = (w.max(h) as f32 * 0.004).ceil() as i64;
            out.iter_mut().zip(grown(&front, room).iter()).for_each(|(o, f)| *o = (*o).min(255 - f));
        }
    }

    /// Who stands at the place of somebody in a picture while the model looks. What lies in
    /// front of them stays.
    pub fn absent(&self, l: &Layer) -> Option<RgbaImage> {
        let (stand, _) = l.absent.as_ref()?;
        let above: Vec<&Layer> = self.layers.iter().skip_while(|o| o.id != l.id).skip(1).filter(|o| o.shown && o.opacity > 0.5).collect();
        let (w, h) = Mask::new(self.size).0.dimensions();
        let step = self.size.w as f32 / w as f32;
        Some(RgbaImage::from_fn(w, h, |x, y| {
            let at = [(x as f32 + 0.5) * step, (y as f32 + 0.5) * step];
            match l.pixel_in(at) {
                Some((x, y)) if !above.iter().any(|o| o.is_at(at)) => *stand.get_pixel(x, y),
                _ => Rgba([0; 4]),
            }
        }))
    }

    /// Whether something lies in front of this layer.
    pub fn is_covered(&self, l: &Layer) -> bool {
        let above: Vec<&Layer> = self.layers.iter().skip_while(|o| o.id != l.id).skip(1).filter(|o| o.shown && o.opacity > 0.5).collect();
        let places = (0..self.size.h).step_by(12).flat_map(|y| (0..self.size.w).step_by(12).map(move |x| [x as f32, y as f32]));
        !above.is_empty() && places.into_iter().any(|p| l.is_at(p) && above.iter().any(|o| o.is_at(p)))
    }

    /// Something taken out of a picture as a layer of its own, right above it. `mask` has the
    /// size of the picture.
    pub fn lift(&mut self, id: u64, mask: &GrayImage) -> Option<u64> {
        let i = self.layers.iter().position(|l| l.id == id)?;
        let mut new = self.layers[i].clone();
        let mut cut = mask.clone();
        if let Some(old) = &new.cut {
            cut.iter_mut().zip(old.iter()).for_each(|(c, o)| *c = (*c).min(*o));
        }
        new.id = self.new_id();
        new.name = format!("Out of {}", new.name);
        new.locked = false;
        new.set_cut(Some(cut));
        let id = new.id;
        self.layers.insert(i + 1, new);
        Some(id)
    }

    /// All layers as one picture.
    pub fn flat(&self) -> image::RgbImage {
        let (w, h) = (self.size.w as usize, self.size.h as usize);
        let mut out = vec![BACK as f32; w * h * 3];
        for l in self.layers.iter().filter(|l| l.shown && l.opacity > 0.0) {
            // Made smaller first where many of its pixels meet in one, or it would flicker.
            let (look, scale) = fewer(l.look(), l.place.scale);
            let place = Place { scale, ..l.place };
            let (pw, ph) = (look.width() as f32, look.height() as f32);
            let corners = l.corners();
            let end = |i: usize, most: usize| {
                let v = corners.map(|c| c[i]);
                let (a, b) = (v.iter().copied().fold(f32::MAX, f32::min), v.iter().copied().fold(f32::MIN, f32::max));
                ((a - 1.0).max(0.0) as usize, ((b + 2.0).max(0.0) as usize).min(most))
            };
            let ((x0, x1), (y0, y1)) = (end(0, w), end(1, h));
            if x0 >= x1 || y0 >= y1 {
                continue;
            }
            let rows = (y1 - y0).div_ceil(std::thread::available_parallelism().map_or(4, |n| n.get()));
            std::thread::scope(|s| {
                for (n, part) in out[y0 * w * 3..y1 * w * 3].chunks_mut(rows * w * 3).enumerate() {
                    let look = &look;
                    s.spawn(move || {
                        for (y, row) in part.chunks_mut(w * 3).enumerate() {
                            let y = (y0 + n * rows + y) as f32 + 0.5;
                            for x in x0..x1 {
                                let [u, v] = place.back([x as f32 + 0.5, y]);
                                // Smooth along its edges, but whole where it ends with the scene.
                                let edge = |at: f32, side: f32| ((side / 2.0 - at.abs()) * scale + 0.5).clamp(0.0, 1.0);
                                let there = edge(u, pw) * edge(v, ph);
                                if there > 0.0 {
                                    let c = sample(look, u + pw / 2.0 - 0.5, v + ph / 2.0 - 0.5).map(|c| c * there);
                                    let behind = 1.0 - c[3] / 255.0 * l.opacity;
                                    for i in 0..3 {
                                        row[x * 3 + i] = row[x * 3 + i] * behind + c[i] * l.opacity;
                                    }
                                }
                            }
                        }
                    });
                }
            });
        }
        let bytes = out.into_iter().map(|v| v.round().clamp(0.0, 255.0) as u8).collect();
        image::RgbImage::from_raw(w as u32, h as u32, bytes).expect("the size fits")
    }

    /// One file with everything in it: `scene.json`, a small picture of it, and one of each layer.
    pub fn save(&self, file: &Path) -> Result<(), String> {
        whole(file, |f| self.write(f))
    }

    fn note(&self) -> Note {
        Note {
            made_by: format!("{} {}", crate::NAME, crate::store::VERSION),
            version: 1,
            name: self.name.clone(),
            words: self.words.clone(),
            size: [self.size.w, self.size.h],
            eye: Some(self.eye),
            recipe: self.flavour.clone(),
            layers: self.layers.iter().map(|l| LayerNote { name: l.name.clone(), frame: l.frame, place: l.place, figure: l.figure, stand: l.stand, solid: l.solid, ground: l.ground, painted: l.paint.as_ref().map(|p| p.metres), tiled: l.paint.as_ref().is_some_and(|p| p.tiled), finished: l.skin.as_ref().map(|s| s.side), leans: l.leans, backdrop: l.backdrop, who: l.who.clone(), mien: l.mien.clone(), cast: l.cast.clone(), wears: l.wears.clone(), lora: l.lora.clone(), shown: l.shown, locked: l.locked, opacity: l.opacity, soft: l.soft, cut: l.cut.is_some() }).collect(),
        }
    }

    /// A text file that people and programs can read, with the user's images in a folder beside
    /// it. Everything else is drawn again from its numbers.
    pub fn save_json(&self, file: &Path) -> Result<(), String> {
        let beside = images_of(file);
        for (i, l) in self.layers.iter().enumerate().filter(|(_, l)| l.is_picture()) {
            std::fs::create_dir_all(&beside).map_err(|e| e.to_string())?;
            l.picture.save(beside.join(format!("layer-{i}.png"))).map_err(|e| e.to_string())?;
            if let Some(c) = &l.cut {
                c.save(beside.join(format!("cut-{i}.png"))).map_err(|e| e.to_string())?;
            }
        }
        for (i, p) in self.layers.iter().enumerate().filter_map(|(i, l)| Some((i, l.paint.as_ref()?))) {
            std::fs::create_dir_all(&beside).map_err(|e| e.to_string())?;
            p.image().save(beside.join(format!("paint-{i}.png"))).map_err(|e| e.to_string())?;
        }
        for (i, s) in self.layers.iter().enumerate().filter_map(|(i, l)| Some((i, l.skin.as_ref()?))) {
            std::fs::create_dir_all(&beside).map_err(|e| e.to_string())?;
            s.image().save(beside.join(format!("object-{i}.png"))).map_err(|e| e.to_string())?;
        }
        std::fs::write(file, serde_json::to_vec_pretty(&self.note()).map_err(|e| e.to_string())?).map_err(|e| e.to_string())
    }

    fn write(&self, to: impl Write + Seek) -> Result<(), String> {
        let say = |e: &dyn std::fmt::Display| e.to_string();
        let note = self.note();
        // The pictures are small already.
        let how = zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored).large_file(true);
        let mut out = zip::ZipWriter::new(to);
        let mut put = |name: String, bytes: &[u8]| -> Result<(), String> {
            out.start_file(name, how).map_err(|e| say(&e))?;
            out.write_all(bytes).map_err(|e| say(&e))
        };
        put("scene.json".into(), &serde_json::to_vec_pretty(&note).map_err(|e| say(&e))?)?;
        let png = |img: image::DynamicImage| -> Result<Vec<u8>, String> {
            let mut bytes = Cursor::new(Vec::new());
            img.write_to(&mut bytes, ImageFormat::Png).map_err(|e| e.to_string())?;
            Ok(bytes.into_inner())
        };
        let small = self.cover.as_ref().map_or_else(|| self.flat(), |c| (**c).clone());
        put("small.png".into(), &png(image::DynamicImage::ImageRgb8(small).thumbnail(512, 512))?)?;
        for (i, l) in self.layers.iter().enumerate() {
            put(format!("layer-{i}.png"), &png((*l.picture).clone().into())?)?;
            if let Some(c) = &l.cut {
                put(format!("cut-{i}.png"), &png((**c).clone().into())?)?;
            }
            if let Some(p) = &l.paint {
                put(format!("paint-{i}.png"), &png(p.image().clone().into())?)?;
            }
            if let Some(s) = &l.skin {
                put(format!("object-{i}.png"), &png(s.image().clone().into())?)?;
            }
        }
        out.finish().map_err(|e| say(&e))?;
        Ok(())
    }

    pub fn open(file: &Path) -> Result<Self, String> {
        if is_json(file) {
            let beside = images_of(file);
            return Self::from(|name| std::fs::read(if name == "scene.json" { file.to_path_buf() } else { beside.join(name) }).map_err(|e| e.to_string()));
        }
        let f = std::fs::File::open(file).map_err(|e| e.to_string())?;
        Self::read(std::io::BufReader::new(f))
    }

    fn read(from: impl Read + Seek) -> Result<Self, String> {
        /// No picture in a scene needs more.
        const MOST: u64 = 200 << 20;
        let strange = |_| "This is not a scene of Artmancer.".to_string();
        let mut all = zip::ZipArchive::new(from).map_err(|_| strange(()))?;
        let get = |name: &str| -> Result<Vec<u8>, String> {
            let mut bytes = Vec::new();
            all.by_name(name).map_err(|e| format!("{name} is missing in it: {e}"))?.take(MOST).read_to_end(&mut bytes).map_err(|e| e.to_string())?;
            Ok(bytes)
        };
        Self::from(get)
    }

    /// `get` brings the parts of a scene by their names.
    fn from(mut get: impl FnMut(&str) -> Result<Vec<u8>, String>) -> Result<Self, String> {
        let strange = |_| "This is not a scene of Artmancer.".to_string();
        let note: Note = serde_json::from_slice(&get("scene.json").map_err(|_| strange(()))?).map_err(|_| strange(()))?;
        if note.version > 1 {
            return Err("This scene was made with a newer Artmancer.".into());
        }
        let [w, h] = note.size;
        let size = crate::sizes::custom(w, h);
        let fine = |e: &Eye| [e.middle, e.horizon].iter().all(|v| v.abs() < 1e5) && (1.0..1e6).contains(&e.lens) && (0.01..200.0).contains(&e.high) && [e.at[0], e.at[1], e.turn, e.tilt].iter().all(|v| v.abs() < 1e4);
        let mut scene = Scene { flavour: note.recipe, name: note.name, words: note.words, size, eye: note.eye.filter(fine).unwrap_or(usual_eye(size)), ..Default::default() };
        for (i, l) in note.layers.into_iter().enumerate() {
            let open = |bytes: Vec<u8>| image::load_from_memory_with_format(&bytes, ImageFormat::Png).map_err(|e| format!("Layer {} can't be read: {e}", i + 1));
            let mut frame = l.frame;
            let drawn = l.figure.is_some() || l.solid.is_some() || l.ground.is_some();
            let picture = match (get(&format!("layer-{i}.png")), l.figure) {
                (Ok(bytes), _) => open(bytes)?.into_rgba8(),
                (_, Some(f)) => f.draw(true),
                _ if drawn => RgbaImage::new(1, 1),
                // An image that is gone leaves a grey one, as large.
                _ => RgbaImage::from_pixel(frame[2].clamp(1, LONGEST), frame[3].clamp(1, LONGEST), Rgba([BACK, BACK, BACK, 255])),
            };
            if drawn && (frame[2] > picture.width() || frame[3] > picture.height() || frame[0] >= frame[2] || frame[1] >= frame[3]) {
                frame = [0, 0, picture.width(), picture.height()];
            }
            let cut = if l.cut { get(&format!("cut-{i}.png")).ok().map(open).transpose()?.map(|c| c.into_luma8()) } else { None };
            // Without its image it is grey again.
            let paint = match l.painted.filter(|m| m.iter().all(|v| (0.01..1000.0).contains(v))) {
                Some(metres) => get(&format!("paint-{i}.png")).ok().map(open).transpose()?.map(|p| Arc::new(Paint::new(p.into_rgb8(), metres).laid(metres, l.tiled))),
                None => None,
            };
            let skin = match l.finished.filter(Side::is_fine) {
                Some(side) => get(&format!("object-{i}.png")).ok().map(open).transpose()?.map(|p| Arc::new(Skin::new(p.into_rgba8(), side))),
                None => None,
            };
            let numbers = [l.place.at[0], l.place.at[1], l.place.scale, l.place.turn, l.opacity, l.soft, l.leans];
            if picture.width() * picture.height() == 0 || cut.as_ref().is_some_and(|c| c.dimensions() != picture.dimensions()) || numbers.iter().any(|n| !n.is_finite()) || l.solid.is_some_and(|s| !s.is_fine()) || l.stand.is_some_and(|s| ![s.at[0], s.at[1], s.up, s.tall].iter().all(|v| v.abs() < 1e4) || s.tall < 0.01) || l.place.scale <= 0.0 || frame[0] >= frame[2] || frame[1] >= frame[3] || frame[2] > picture.width() || frame[3] > picture.height() {
                return Err(format!("Layer {} is damaged.", i + 1));
            }
            let id = scene.new_id();
            let (opacity, soft) = (l.opacity.clamp(0.0, 1.0), l.soft.clamp(0.0, 100.0));
            scene.layers.push(Layer { id, name: l.name, picture: Arc::new(picture), cut: cut.map(Arc::new), frame, place: l.place, figure: l.figure, stand: l.stand, solid: l.solid, ground: l.ground, paint, skin, made: None, leans: l.leans, backdrop: l.backdrop, who: l.who, mien: l.mien, cast: l.cast, wears: l.wears, lora: l.lora.filter(|l| l.1.is_finite()), bare: None, absent: None, shown: l.shown, locked: l.locked, opacity, soft });
        }
        scene.arrange(true);
        Ok(scene)
    }
}

pub fn is_json(file: &Path) -> bool {
    file.extension().is_some_and(|e| e.eq_ignore_ascii_case("json"))
}

/// Where the images of a scene in a text file are.
fn images_of(file: &Path) -> std::path::PathBuf {
    file.with_file_name(format!("{} images", file.file_stem().unwrap_or_default().to_string_lossy()))
}

/// Writes a file whole or not at all: a failure leaves the old one.
pub fn whole(file: &Path, write: impl FnOnce(std::fs::File) -> Result<(), String>) -> Result<(), String> {
    let folder = file.parent().unwrap_or(Path::new("."));
    std::fs::create_dir_all(folder).map_err(|e| e.to_string())?;
    let new = file.with_extension("new");
    let done = std::fs::File::create(&new).map_err(|e| e.to_string()).and_then(write).and_then(|()| std::fs::rename(&new, file).map_err(|e| e.to_string()));
    if done.is_err() {
        let _ = std::fs::remove_file(&new);
    }
    done
}

/// The name of a scene, and "2 people, 1 style": what is in it.
pub fn about(file: &Path) -> Option<(String, String)> {
    let mut all = zip::ZipArchive::new(std::io::BufReader::new(std::fs::File::open(file).ok()?)).ok()?;
    let note: Note = serde_json::from_reader(all.by_name("scene.json").ok()?.take(20 << 20)).ok()?;
    Some((note.name.clone(), told(&note)))
}

fn told(note: &Note) -> String {
    let people = note.layers.iter().filter(|l| l.figure.is_some()).count();
    let set = note.layers.iter().filter(|l| l.solid.is_some()).count();
    let images = note.layers.iter().filter(|l| l.figure.is_none() && l.solid.is_none() && l.ground.is_none()).count();
    let styles = note.recipe.as_ref().map_or(0, |r| r.styles.len());
    let one = |n: usize, one: &str, more: &str| (n > 0).then(|| format!("{n} {}", if n == 1 { one } else { more }));
    let all = [one(people, "person", "people"), one(styles, "style", "styles"), one(set, "object", "objects"), one(images, "image", "images")];
    all.into_iter().flatten().take(2).collect::<Vec<_>>().join(", ")
}

/// The small picture in a scene's file, for a list of them.
pub fn small_picture(file: &Path) -> Option<image::RgbImage> {
    let mut all = zip::ZipArchive::new(std::io::BufReader::new(std::fs::File::open(file).ok()?)).ok()?;
    let mut bytes = Vec::new();
    all.by_name("small.png").ok()?.take(20 << 20).read_to_end(&mut bytes).ok()?;
    Some(image::load_from_memory_with_format(&bytes, ImageFormat::Png).ok()?.into_rgb8())
}

#[derive(Serialize, Deserialize)]
struct Note {
    made_by: String,
    version: u32,
    name: String,
    #[serde(default)]
    words: String,
    size: [u32; 2],
    #[serde(default)]
    eye: Option<Eye>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    recipe: Option<Flavour>,
    layers: Vec<LayerNote>,
}

#[derive(Serialize, Deserialize)]
struct LayerNote {
    name: String,
    frame: [u32; 4],
    place: Place,
    #[serde(default)]
    figure: Option<Figure>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    stand: Option<Stand>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    solid: Option<Solid>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    ground: Option<Ground>,
    /// How wide and how high its image is, in metres.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    painted: Option<[f32; 2]>,
    /// It starts again at its edges, instead of going on as in a mirror.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    tiled: bool,
    /// From which side its finished picture is.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    finished: Option<Side>,
    #[serde(default)]
    leans: f32,
    /// A background made from its words, and whether its image is there.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    backdrop: Option<bool>,
    #[serde(default)]
    who: String,
    #[serde(default, rename = "face", skip_serializing_if = "String::is_empty")]
    mien: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    cast: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    wears: Option<String>,
    #[serde(default)]
    lora: Option<(String, f32)>,
    shown: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    locked: bool,
    opacity: f32,
    soft: f32,
    cut: bool,
}

pub fn at_most(img: RgbaImage, most: u32) -> RgbaImage {
    let (w, h) = img.dimensions();
    if w.max(h) <= most {
        return img;
    }
    let side = |v: u32| (v as u64 * most as u64 / w.max(h) as u64).max(1) as u32;
    image::imageops::resize(&img, side(w), side(h), image::imageops::FilterType::Triangle)
}

/// Half as large for as long as it is drawn at less than about half its size.
fn fewer(mut look: RgbaImage, mut scale: f32) -> (RgbaImage, f32) {
    while scale < 0.6 && look.width().min(look.height()) > 8 {
        let (w, h) = (look.width() / 2, look.height() / 2);
        look = RgbaImage::from_fn(w, h, |x, y| {
            let four = [(0, 0), (1, 0), (0, 1), (1, 1)].map(|(a, b)| look.get_pixel(2 * x + a, 2 * y + b).0);
            Rgba([0, 1, 2, 3].map(|c| (four.iter().map(|p| p[c] as u32).sum::<u32>() / 4) as u8))
        });
        scale *= 2.0;
    }
    (look, scale)
}

/// Between four pixels. Beyond its edge a picture goes on as it is there.
fn sample(img: &RgbaImage, x: f32, y: f32) -> [f32; 4] {
    let (x, y) = (x.clamp(0.0, img.width() as f32 - 1.0), y.clamp(0.0, img.height() as f32 - 1.0));
    let (fx, fy) = (x.fract(), y.fract());
    let (x0, y0) = (x as u32, y as u32);
    let (x1, y1) = ((x0 + 1).min(img.width() - 1), (y0 + 1).min(img.height() - 1));
    let row = |y: u32| {
        let (a, b) = (img.get_pixel(x0, y).0, img.get_pixel(x1, y).0);
        [0, 1, 2, 3].map(|c| a[c] as f32 * (1.0 - fx) + b[c] as f32 * fx)
    };
    let (up, down) = (row(y0), row(y1));
    [0, 1, 2, 3].map(|c| up[c] * (1.0 - fy) + down[c] * fy)
}

#[cfg(test)]
mod tests {
    use super::*;

    const RED: [u8; 4] = [255, 0, 0, 255];
    const BLUE: [u8; 4] = [0, 0, 255, 255];

    fn scene() -> Scene {
        let mut s = Scene { size: Size { w: 640, h: 512 }, ..Default::default() };
        s.add("Sky".into(), RgbaImage::from_pixel(320, 256, Rgba(BLUE)));
        s.add("Square".into(), RgbaImage::from_pixel(100, 100, Rgba(RED)));
        s
    }

    fn near(a: [f32; 2], b: [f32; 2]) -> bool {
        (a[0] - b[0]).abs() < 0.01 && (a[1] - b[1]).abs() < 0.01
    }

    #[test]
    fn the_old_background_leaves_no_line() {
        // Dark hair before a white wall, cut out three pixels too wide.
        let picture = RgbaImage::from_fn(300, 300, |x, _| if x < 150 { Rgba([30, 25, 20, 255]) } else { Rgba([240, 240, 240, 255]) });
        let mut s = Scene::default();
        let id = s.add("Hair".into(), picture);
        s.layer_mut(id).unwrap().set_cut(Some(GrayImage::from_fn(300, 300, |x, _| Luma([if x < 153 { 255 } else { 0 }]))));
        let look = s.layer(id).unwrap().look();
        for x in 100..153 {
            // Only the hair is left, and all of it.
            let [r, _, _, a] = look.get_pixel(x, 150).0;
            assert!(r < 40 && if x < 150 { a == 255 } else { a < 30 }, "{x} {r} {a}");
        }
        // The picture itself is still there.
        assert_eq!(s.layer(id).unwrap().picture.get_pixel(151, 150).0[0], 240);
    }

    #[test]
    fn there_and_back() {
        let p = Place { at: [300.0, 200.0], scale: 1.7, turn: 0.6, flip: true };
        assert!(near(p.back(p.out([40.0, -25.0])), [40.0, -25.0]));
        let quarter = Place { at: [0.0, 0.0], scale: 2.0, turn: std::f32::consts::FRAC_PI_2, flip: false };
        assert!(near(quarter.out([10.0, 0.0]), [0.0, 20.0]));
    }

    #[test]
    fn the_first_fills_the_scene_and_the_next_fits_inside() {
        let mut s = scene();
        assert_eq!(s.layers[0].place.scale, 2.0);
        assert!((s.layers[1].place.scale - 5.12 * 0.8).abs() < 0.001);
        let square = s.layers[1].id;
        s.layer_mut(square).unwrap().resize(1.0);
        assert_eq!((s.at([320.0, 256.0]), s.at([10.0, 10.0]), s.at([-5.0, 0.0])), (Some(square), Some(s.layers[0].id), None));
        let flat = s.flat();
        let at = |x, y| flat.get_pixel(x, y).0;
        assert_eq!((at(320, 256), at(271, 256), at(268, 256), at(0, 0), at(639, 511)), ([255, 0, 0], [255, 0, 0], [0, 0, 255], [0, 0, 255], [0, 0, 255]));
        // Half through, and then not at all.
        s.layer_mut(square).unwrap().opacity = 0.5;
        assert_eq!(s.flat().get_pixel(320, 256).0, [128, 0, 128]);
        s.layers[1].shown = false;
        assert_eq!(s.flat().get_pixel(320, 256).0, [0, 0, 255]);
        assert_eq!(s.at([320.0, 256.0]), Some(s.layers[0].id));
        s.layers.clear();
        assert_eq!(s.flat().get_pixel(320, 256).0, [BACK; 3]);
    }

    #[test]
    fn order_and_copies() {
        let mut s = scene();
        let (sky, square) = (s.layers[0].id, s.layers[1].id);
        let copy = s.copy(square).unwrap();
        assert_eq!(s.layers.iter().map(|l| l.id).collect::<Vec<_>>(), [sky, square, copy]);
        s.put(copy, 0);
        assert_eq!(s.layers.iter().map(|l| l.id).collect::<Vec<_>>(), [copy, sky, square]);
        s.put(copy, 99);
        assert_eq!(s.layers.last().unwrap().id, copy);
        // An id is never used again.
        s.layers.retain(|l| l.id != copy);
        assert!(s.copy(sky).unwrap() > copy);
    }

    #[test]
    fn a_cut_hides_the_rest_and_trimming_moves_nothing() {
        let mut s = scene();
        let l = &mut s.layers[1];
        l.resize(2.0);
        l.place.turn = 0.4;
        l.place.flip = true;
        l.cut = Some(Arc::new(GrayImage::from_fn(100, 100, |x, y| image::Luma([if (60..80).contains(&x) && (10..40).contains(&y) { 255 } else { 0 }]))));
        let (before, place) = (s.flat(), s.layers[1].place);
        s.layers[1].trim();
        assert_eq!(s.layers[1].sides(), [24.0, 34.0]);
        let off = before.pixels().zip(s.flat().pixels()).filter(|(a, b)| a.0.iter().zip(b.0).any(|(a, b)| a.abs_diff(b) > 3)).count();
        assert_eq!(off, 0);
        assert!(before.pixels().any(|p| p.0 == [255, 0, 0]));
        // And all of it can come back.
        s.layers[1].set_cut(None);
        assert_eq!(s.layers[1].sides(), [100.0, 100.0]);
        assert!(near(s.layers[1].place.at, place.at));
    }

    #[test]
    fn a_soft_edge_fades_inwards() {
        let mut s = scene();
        s.layers[1].soft = 20.0;
        let look = s.layers[1].look();
        let at = |x| look.get_pixel(x, 50).0[3];
        assert!(at(0) < 30 && at(5) > at(1) && at(50) == 255, "{} {} {}", at(0), at(5), at(50));
        // Each colour is times how solid it is.
        assert!(look.pixels().all(|p| p.0[0] == p.0[3]));
    }

    #[test]
    fn a_new_size_keeps_the_picture_together() {
        let mut s = scene();
        s.set_size(Size { w: 1280, h: 1024 });
        assert_eq!((s.layers[0].place.scale, s.layers[0].place.at), (4.0, [640.0, 512.0]));
        assert_eq!(s.flat().get_pixel(1279, 1023).0, [0, 0, 255]);
    }

    #[test]
    fn a_file_brings_everything_back() {
        let mut s = scene();
        s.name = "Night chase".into();
        let id = s.layers[1].id;
        let l = s.layer_mut(id).unwrap();
        (l.opacity, l.soft, l.place.turn) = (0.7, 12.0, 0.3);
        l.cut = Some(Arc::new(GrayImage::from_fn(100, 100, |x, _| image::Luma([if x > 50 { 255 } else { 0 }]))));
        let file = std::env::temp_dir().join(format!("scene-{}/a.scene", std::process::id()));
        s.save(&file).unwrap();
        s.save(&file).unwrap();
        let again = Scene::open(&file).unwrap();
        assert_eq!((again.name.as_str(), again.size, again.layers.len()), ("Night chase", s.size, 2));
        assert_eq!((again.layers[1].place, again.layers[1].opacity, again.layers[1].soft), (s.layers[1].place, 0.7, 12.0));
        assert!(again.flat() == s.flat() && s.same(&s.clone()) && !again.same(&s));
        std::fs::write(&file, b"something else").unwrap();
        assert!(Scene::open(&file).err().unwrap().contains("not a scene"));
        let _ = std::fs::remove_dir_all(file.parent().unwrap());
    }

    #[test]
    fn a_mannequin_stays_in_its_place_while_it_moves() {
        let mut s = scene();
        let id = s.add_figure("Mannequin".into(), Figure::new(figure::pose(0).0));
        let l = s.layer_mut(id).unwrap();
        (l.place.turn, l.place.flip) = (0.3, true);
        let old = l.figure.unwrap();
        let hips = l.of_picture(old.joint(figure::Joint::Hips));
        let back = l.to_picture(hips);
        assert!((back[0] - old.joint(figure::Joint::Hips)[0]).abs() < 0.1);
        let mut new = old;
        new.pull(figure::Joint::Hand(0), [800.0, 200.0]);
        let frame = l.frame;
        l.set_figure(new, false);
        assert_ne!(l.frame, frame);
        let now = l.of_picture(new.joint(figure::Joint::Hips));
        assert!((now[0] - hips[0]).abs() < 0.1 && (now[1] - hips[1]).abs() < 0.1, "{hips:?} {now:?}");
    }

    #[test]
    fn a_text_file_brings_the_set_back() {
        let mut s = Scene { words: "a chase at night".into(), ..Scene::default() };
        s.add("sky".into(), RgbaImage::from_pixel(64, 48, Rgba(BLUE)));
        let man = s.add_figure("Runner".into(), Figure::new(figure::pose(3).0));
        s.put_on_ground(man);
        let wall = s.add_solid(Solid::new(Form::Wall), None);
        s.layer_mut(wall).unwrap().who = "a mossy stone wall".into();
        s.arrange(true);
        assert_eq!(s.layers.iter().map(|l| l.name.as_str()).collect::<Vec<_>>(), ["sky", "Ground", "Wall", "Runner"]);
        let folder = std::env::temp_dir().join(format!("artmancer-json-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let file = folder.join("A chase.json");
        s.save_json(&file).unwrap();
        assert_eq!(std::fs::read_dir(folder.join("A chase images")).unwrap().count(), 1);
        let again = Scene::open(&file).unwrap();
        let (a, b) = (again.flat(), s.flat());
        // Numbers written out as text lose their last digit.
        let off = a.pixels().zip(b.pixels()).flat_map(|(a, b)| (0..3).map(move |c| a.0[c].abs_diff(b.0[c]))).max();
        assert!(a.dimensions() == b.dimensions() && off.is_some_and(|d| d <= 2), "{off:?}");
        assert!(again.words == s.words && again.layers[2].who == "a mossy stone wall");
        // Without its image it still opens.
        std::fs::remove_dir_all(folder.join("A chase images")).unwrap();
        assert_eq!(Scene::open(&file).unwrap().layers[0].picture.get_pixel(3, 3).0, [BACK, BACK, BACK, 255]);
        std::fs::remove_dir_all(&folder).unwrap();
    }

    #[test]
    fn the_camera_moves_nothing_else() {
        let mut s = Scene::default();
        let man = s.add_figure("M".into(), Figure::new(figure::pose(3).0));
        s.put_on_ground(man);
        s.add_solid(Solid::new(Form::Box), None);
        s.arrange(true);
        let (before, flat) = (s.clone(), s.flat());
        let (middle, _) = s.center();
        for i in 0..8 {
            s.look(s.eye.orbit(middle, 33.0, if i < 4 { 12.0 } else { -4.0 }));
            s.arrange(false);
        }
        let now = s.layer(man).unwrap();
        assert!(now.stand == before.layer(man).unwrap().stand && now.place.turn != 0.0);
        assert!(s.flat() != flat && s.as_shot().same(&before) && !s.same(&before));
        assert!(s.back_to_shot().is_some());
        s.arrange(true);
        let off = s.flat().pixels().zip(flat.pixels()).filter(|(a, b)| a.0[0].abs_diff(b.0[0]) > 8).count();
        assert!(s.same(&before) && off < 300, "{off}");
    }

    #[test]
    fn who_stands_on_the_ground_keeps_to_it() {
        let mut s = Scene::default();
        let man = s.add_figure("M".into(), Figure::new(figure::pose(0).0));
        let before = s.layer(man).unwrap().clone();
        s.put_on_ground(man);
        s.arrange(true);
        let l = s.layer(man).unwrap().clone();
        // The horizon was put where it keeps its size and its place.
        assert!((l.place.scale / before.place.scale - 1.0).abs() < 0.1, "{} {}", l.place.scale, before.place.scale);
        let feet = |s: &Scene| s.layer(man).unwrap().corners()[2][1];
        assert!((feet(&s) - before.corners()[2][1]).abs() < 25.0, "{} {:?}", feet(&s), before.corners());
        // Up in the picture is further away, and smaller.
        s.move_by(&l, [40.0, -60.0]);
        s.arrange(false);
        let far = s.layer(man).unwrap();
        assert!(far.place.scale < l.place.scale * 0.95 && (feet(&s) - l.corners()[2][1] + 60.0).abs() < 12.0);
        // Nothing of the ground is left in the image, and the shadow only with a sun.
        let (a, b) = (s.flat(), s.for_model().flat());
        assert!(a.pixels().zip(b.pixels()).any(|(a, b)| a.0[0] as i32 > b.0[0] as i32 + 20));
        let shadow = |s: &Scene| {
            let mut s = s.for_model();
            s.layer_mut(man).unwrap().shown = false;
            s.flat().pixels().any(|p| p.0[0] < BACK - 20)
        };
        assert!(!shadow(&s));
        s.layers.iter_mut().find(|l| l.ground.is_some()).unwrap().ground = Some(Ground::Shadows);
        assert!(shadow(&s));
    }

    /// `SCENE=a.scene`: every mannequin and box alone, and what hides them, for a trial.
    #[test]
    #[ignore = "needs a scene"]
    fn parts_of_a_scene() {
        let file = std::path::PathBuf::from(std::env::var("SCENE").expect("the file in SCENE"));
        let scene = Scene::open(&file).unwrap().for_model();
        let named = scene.blocks(None);
        let blocks: Vec<Block> = named.iter().map(|b| b.1).collect();
        for l in &scene.layers {
            let part = |s: &str| file.with_file_name(format!("{}-{}{s}.png", file.file_stem().unwrap().to_string_lossy(), l.name.replace(' ', "-")));
            if let (Some(f), Some(stand)) = (l.figure, l.stand) {
                let placed = Placed::new(f, &stand, &scene.eye, &blocks);
                let (img, hidden) = (placed.whole(), placed.hidden(&scene.eye, &blocks));
                let mut whole = l.clone();
                (whole.picture, whole.cut) = (Arc::new(img.clone()), None);
                let [x0, y0, x1, y1] = whole.seen().unwrap();
                let room = (y1 - y0) / 6;
                let crop = [x0.saturating_sub(room), y0.saturating_sub(room), (x1 + room).min(1024), (y1 + room).min(1024)];
                let (w, h) = (crop[2] - crop[0], crop[3] - crop[1]);
                let back = image::RgbImage::from_fn(w, h, |x, y| {
                    let p = img.get_pixel(crop[0] + x, crop[1] + y).0;
                    image::Rgb([0, 1, 2].map(|c| (p[c] as u32 * p[3] as u32 / 255 + 225 * (255 - p[3] as u32) / 255) as u8))
                });
                back.save(part("")).unwrap();
                image::imageops::crop_imm(&hidden, crop[0], crop[1], w, h).to_image().save(part("-hidden")).unwrap();
                let [a, b] = [[crop[0] as f32, crop[1] as f32], [crop[2] as f32, crop[3] as f32]].map(|p| l.of_picture(p));
                println!("{} {w}x{h} goes to left {:.1} top {:.1} right {:.1} bottom {:.1}, turn {}", l.name, a[0], a[1], b[0], b[1], l.place.turn);
            } else if let Some(i) = named.iter().position(|b| b.0 == l.id) {
                if blocks[i].solid.form == Form::Wall {
                    let solid = blocks[i].solid;
                    let (s, c) = solid.turn.to_radians().sin_cos();
                    let on = |x: f32, y: f32| {
                        let (x, z) = (x * solid.size[0], solid.size[2] / 2.0);
                        scene.eye.see([blocks[i].at[0] + x * c + z * s, y * solid.size[1], -blocks[i].at[1] + z * c - x * s])
                    };
                    println!("{} {:?} m, corners left above, right above, right below, left below {:?}", l.name, solid.size, [on(-0.5, 1.0), on(0.5, 1.0), on(0.5, 0.0), on(-0.5, 0.0)]);
                    continue;
                }
                let r = blocks[i].around(&scene.eye, [scene.size.w, scene.size.h]).map(|v| v as i32);
                let (w, h) = (r[2] - r[0], r[3] - r[1]);
                let r = [r[0] - w / 6, r[1] - h, r[2] + w / 6, r[3] + h / 5];
                let (img, [x, y]) = set::draw_block(0, &[blocks[i]], &[], Some(&[]), None, &scene.eye, [scene.size.w, scene.size.h], true);
                let mut back = image::RgbaImage::from_pixel((r[2] - r[0]) as u32, (r[3] - r[1]) as u32, Rgba([225, 225, 225, 255]));
                image::imageops::overlay(&mut back, &img, x as i64 - r[0] as i64, y as i64 - r[1] as i64);
                image::DynamicImage::ImageRgba8(back).into_rgb8().save(part("")).unwrap();
                set::hides(i, &blocks, &scene.eye, r).save(part("-hidden")).unwrap();
                println!("{} goes to {r:?}", l.name);
            }
        }
    }

    /// `SCENE=a.scene cargo test -p app flat_of -- --ignored`: writes a.png beside it.
    #[test]
    #[ignore = "needs a scene"]
    fn flat_of_a_scene() {
        let file = std::path::PathBuf::from(std::env::var("SCENE").expect("the file in SCENE"));
        let mut scene = Scene::open(&file).unwrap();
        // The mannequins as they are drawn now.
        for l in &mut scene.layers {
            if let Some(f) = l.figure {
                l.set_figure(f, true);
            }
        }
        scene.save(&file).unwrap();
        scene.for_model().flat().save(file.with_extension("png")).unwrap();
    }

    #[test]
    fn a_coat_has_room_between_the_legs() {
        let mut s = Scene { size: Size { w: 1000, h: 1000 }, ..Default::default() };
        // Two legs, 60 apart, below a body.
        let legs = RgbaImage::from_fn(200, 800, |x, y| Rgba([90, 90, 90, if y < 400 || !(70..130).contains(&x) { 255 } else { 0 }]));
        let id = s.add("M".into(), legs);
        s.layer_mut(id).unwrap().place = Place { at: [500.0, 500.0], scale: 1.0, turn: 0.0, flip: false };
        let mask = s.around(s.layer(id).unwrap());
        let at = |x: u32, y: u32| mask.get_pixel(x, y).0[0];
        assert_eq!((at(500, 700), at(500, 300), at(370, 500), at(630, 500)), (255, 255, 255, 255));
        assert_eq!((at(340, 500), at(660, 500), at(500, 40), at(500, 960)), (0, 0, 0, 0));
    }

    #[test]
    fn what_is_in_front_stays() {
        let mut s = Scene { size: Size { w: 1000, h: 1000 }, ..Default::default() };
        let square = |side: u32| RgbaImage::from_pixel(side, side, Rgba([90, 90, 90, 255]));
        let at = |x: f32| Place { at: [x, 500.0], scale: 1.0, turn: 0.0, flip: false };
        let (behind, body, sword) = (s.add("B".into(), square(900)), s.add("M".into(), square(300)), s.add("S".into(), square(100)));
        s.layer_mut(behind).unwrap().place = at(500.0);
        s.layer_mut(body).unwrap().place = at(500.0);
        s.layer_mut(sword).unwrap().place = at(600.0);
        let mask = s.around(s.layer(body).unwrap());
        assert_eq!((mask.get_pixel(450, 500).0[0], mask.get_pixel(600, 500).0[0], mask.get_pixel(600, 400).0[0]), (255, 0, 255));
        assert!(s.is_covered(s.layer(body).unwrap()) && !s.is_covered(s.layer(sword).unwrap()));
        s.layer_mut(sword).unwrap().shown = false;
        assert_eq!(s.around(s.layer(body).unwrap()).get_pixel(600, 500).0[0], 255);
    }

    #[test]
    fn a_thing_becomes_a_layer_of_its_own() {
        let mut s = Scene { size: Size { w: 400, h: 400 }, ..Default::default() };
        let id = s.add("Street".into(), RgbaImage::from_pixel(400, 400, Rgba([10, 20, 30, 255])));
        s.add("Top".into(), RgbaImage::from_pixel(40, 40, Rgba([1, 1, 1, 255])));
        let new = s.lift(id, &GrayImage::from_fn(400, 400, |x, y| Luma([if x > 300 && y > 300 { 255 } else { 0 }]))).unwrap();
        s.layer_mut(id).unwrap().repaint(&image::RgbImage::from_pixel(200, 200, image::Rgb([200, 0, 0])));
        assert_eq!(s.layers.iter().map(|l| l.id).collect::<Vec<_>>()[..2], [id, new]);
        // It stays where it was, and the picture behind it is another one now.
        assert!(s.layer(new).unwrap().is_at([350.0, 350.0]) && !s.layer(new).unwrap().is_at([200.0, 200.0]));
        assert_eq!((s.layer(id).unwrap().picture.get_pixel(350, 350).0, s.layer(new).unwrap().picture.get_pixel(350, 350).0), ([200, 0, 0, 255], [10, 20, 30, 255]));
    }

    #[test]
    fn a_mannequin_covers_the_person() {
        let mut s = Scene::default();
        let photo = s.add("photo".into(), RgbaImage::from_pixel(400, 300, image::Rgba([90, 90, 90, 255])));
        s.add("on top".into(), RgbaImage::from_pixel(20, 20, image::Rgba([9, 9, 9, 255])));
        for flip in [false, true] {
            let l = s.layer_mut(photo).unwrap();
            (l.place.turn, l.place.flip) = (0.3, flip);
            let (pose, _) = figure::pose(1);
            let f = Figure::new(pose);
            let joints = [figure::Joint::Hips, figure::Joint::Hand(0), figure::Joint::Foot(1), figure::Joint::Shoulder(0)];
            // The person is a quarter as large as the figure, and somewhere else.
            let points = joints.map(|j| (f.joint(j), f.joint(j).map(|v| v / 4.0 + 30.0)));
            let new = s.cover(photo, "M".into(), f, &points).unwrap();
            for (on, seen) in points {
                let (a, b) = (s.layer(new).unwrap().of_picture(on), s.layer(photo).unwrap().of_picture(seen));
                assert!((a[0] - b[0]).hypot(a[1] - b[1]) < 0.1, "{a:?} {b:?}");
            }
            assert_eq!(s.layers.iter().position(|l| l.id == new), Some(1));
        }
    }
}
