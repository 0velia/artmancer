//! A scene of Studio: pictures on top of each other. No window in here, so all of it can be tested.

use std::io::{Cursor, Read, Seek, Write};
use std::path::Path;
use std::sync::Arc;

use figure::Figure;
use image::{GrayImage, ImageFormat, Luma, Rgba, RgbaImage};
use serde::{Deserialize, Serialize};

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
    pub who: String,
    /// The files of the RefMods that show who it becomes, and what it wears.
    pub cast: Option<String>,
    pub wears: Option<String>,
    /// The file of a LoRA that knows this character, and how strong it is.
    pub lora: Option<(String, f32)>,
    pub shown: bool,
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
        let ([x, y], [w, h]) = (self.place.back(point), self.sides());
        let (x, y) = (x + w / 2.0, y + h / 2.0);
        if x < 0.0 || y < 0.0 || x >= w || y >= h {
            return false;
        }
        let (x, y) = (x as u32 + self.frame[0], y as u32 + self.frame[1]);
        self.picture.get_pixel(x, y).0[3] > 40 && self.cut.as_ref().is_none_or(|c| c.get_pixel(x, y).0[0] > 40)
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
        let rest = |l: &Self| (l.id, l.frame, l.place, l.figure, l.shown, l.opacity, l.soft);
        cut && Arc::ptr_eq(&self.picture, &other.picture) && rest(self) == rest(other) && self.name == other.name && (&self.who, &self.cast, &self.wears, &self.lora) == (&other.who, &other.cast, &other.wears, &other.lora)
    }

    /// As it is drawn: cut out, with its soft edge, and each colour times how solid it is.
    pub fn look(&self) -> RgbaImage {
        let [l, t, r, b] = self.frame;
        let (w, h) = (r - l, b - t);
        if (w, h) != self.picture.dimensions() {
            return self.small(u32::MAX).look();
        }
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
    next: u64,
}

impl Default for Scene {
    fn default() -> Self {
        Self { name: String::new(), size: Size { w: 1664, h: 1248 }, layers: Vec::new(), next: 1 }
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
            who: String::new(),
            cast: None,
            wears: None,
            lora: None,
            shown: true,
            opacity: 1.0,
            soft: 0.0,
        };
        if layer.picture.pixels().any(|p| p.0[3] <= 8) {
            layer.trim();
            layer.place.at = [w / 2.0, h / 2.0];
        }
        let [across, down] = [w / layer.sides()[0], h / layer.sides()[1]];
        layer.place.scale = if self.layers.is_empty() { across.max(down) } else { across.min(down) * 0.8 };
        self.layers.push(layer);
        id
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
        let aside = self.size.w as f32 / 40.0;
        copy.place.at = copy.place.at.map(|v| v + aside);
        let id = copy.id;
        self.layers.insert(i + 1, copy);
        Some(id)
    }

    /// Takes over which ids were used in another copy of it.
    pub fn follow(&mut self, other: &Self) {
        self.next = self.next.max(other.next);
    }

    pub fn same(&self, other: &Self) -> bool {
        (&self.name, self.size, self.layers.len()) == (&other.name, other.size, other.layers.len()) && self.layers.iter().zip(&other.layers).all(|(a, b)| a.same(b))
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
        self.layers.iter().rev().find(|l| l.shown && l.opacity > 0.0 && l.is_at(point)).map(|l| l.id)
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
        self.size = new;
    }

    /// White where this layer is, and a little around it: room for hair and a coat.
    /// What lies in front of it stays as it is.
    pub fn around(&self, l: &Layer) -> GrayImage {
        let mut mask = Mask::new(self.size).0;
        let w = mask.width();
        let step = self.size.w as f32 / w as f32;
        for (x, y, p) in mask.enumerate_pixels_mut() {
            if l.is_at([(x as f32 + 0.5) * step, (y as f32 + 0.5) * step]) {
                p.0 = [255];
            }
        }
        let [across, down] = l.sides();
        let long = across.max(down) * l.place.scale / step;
        // Between the legs and below the arms, too, or a long coat would have a bite in its hem.
        let gap = (long * 0.06).round() as i64;
        let mut out = grown(&mask, (long * 0.055).round() as i64 + gap);
        image::imageops::invert(&mut out);
        out = grown(&out, gap);
        image::imageops::invert(&mut out);
        let above: Vec<&Layer> = self.layers.iter().skip_while(|o| o.id != l.id).skip(1).filter(|o| o.shown && o.opacity > 0.5).collect();
        if !above.is_empty() {
            let front = GrayImage::from_fn(w, mask.height(), |x, y| {
                let at = [(x as f32 + 0.5) * step, (y as f32 + 0.5) * step];
                Luma([if above.iter().any(|o| o.is_at(at)) { 255 } else { 0 }])
            });
            // The edge of the new part is soft, and would reach into it.
            let room = (w.max(mask.height()) as f32 * 0.004).ceil() as i64;
            out.iter_mut().zip(grown(&front, room).iter()).for_each(|(o, f)| *o = (*o).min(255 - f));
        }
        out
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
        let folder = file.parent().unwrap_or(Path::new("."));
        std::fs::create_dir_all(folder).map_err(|e| e.to_string())?;
        // First beside it, so that a failure leaves the old one.
        let new = file.with_extension("new");
        let done = std::fs::File::create(&new).map_err(|e| e.to_string()).and_then(|f| self.write(f)).and_then(|()| std::fs::rename(&new, file).map_err(|e| e.to_string()));
        if done.is_err() {
            let _ = std::fs::remove_file(&new);
        }
        done
    }

    fn write(&self, to: impl Write + Seek) -> Result<(), String> {
        let say = |e: &dyn std::fmt::Display| e.to_string();
        let note = Note {
            made_by: format!("{} {}", crate::NAME, crate::store::VERSION),
            version: 1,
            name: self.name.clone(),
            size: [self.size.w, self.size.h],
            layers: self.layers.iter().map(|l| LayerNote { name: l.name.clone(), frame: l.frame, place: l.place, figure: l.figure, who: l.who.clone(), cast: l.cast.clone(), wears: l.wears.clone(), lora: l.lora.clone(), shown: l.shown, opacity: l.opacity, soft: l.soft, cut: l.cut.is_some() }).collect(),
        };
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
        put("small.png".into(), &png(image::DynamicImage::ImageRgb8(self.flat()).thumbnail(512, 512))?)?;
        for (i, l) in self.layers.iter().enumerate() {
            put(format!("layer-{i}.png"), &png((*l.picture).clone().into())?)?;
            if let Some(c) = &l.cut {
                put(format!("cut-{i}.png"), &png((**c).clone().into())?)?;
            }
        }
        out.finish().map_err(|e| say(&e))?;
        Ok(())
    }

    pub fn open(file: &Path) -> Result<Self, String> {
        let f = std::fs::File::open(file).map_err(|e| e.to_string())?;
        Self::read(std::io::BufReader::new(f))
    }

    fn read(from: impl Read + Seek) -> Result<Self, String> {
        /// No picture in a scene needs more.
        const MOST: u64 = 200 << 20;
        let strange = |_| "This is not a scene of Artmancer.".to_string();
        let mut all = zip::ZipArchive::new(from).map_err(|_| strange(()))?;
        let mut get = |name: &str| -> Result<Vec<u8>, String> {
            let mut bytes = Vec::new();
            all.by_name(name).map_err(|e| format!("{name} is missing in it: {e}"))?.take(MOST).read_to_end(&mut bytes).map_err(|e| e.to_string())?;
            Ok(bytes)
        };
        let note: Note = serde_json::from_slice(&get("scene.json").map_err(|_| strange(()))?).map_err(|_| strange(()))?;
        if note.version > 1 {
            return Err("This scene was made with a newer Artmancer.".into());
        }
        let [w, h] = note.size;
        let mut scene = Scene { name: note.name, size: crate::sizes::custom(w, h), ..Default::default() };
        for (i, l) in note.layers.into_iter().enumerate() {
            let open = |bytes: Vec<u8>| image::load_from_memory_with_format(&bytes, ImageFormat::Png).map_err(|e| format!("Layer {} can't be read: {e}", i + 1));
            let picture = open(get(&format!("layer-{i}.png"))?)?.into_rgba8();
            let cut = if l.cut { Some(open(get(&format!("cut-{i}.png"))?)?.into_luma8()) } else { None };
            let numbers = [l.place.at[0], l.place.at[1], l.place.scale, l.place.turn, l.opacity, l.soft];
            if picture.width() * picture.height() == 0 || cut.as_ref().is_some_and(|c| c.dimensions() != picture.dimensions()) || numbers.iter().any(|n| !n.is_finite()) || l.place.scale <= 0.0 || l.frame[0] >= l.frame[2] || l.frame[1] >= l.frame[3] || l.frame[2] > picture.width() || l.frame[3] > picture.height() {
                return Err(format!("Layer {} is damaged.", i + 1));
            }
            let id = scene.new_id();
            let (opacity, soft) = (l.opacity.clamp(0.0, 1.0), l.soft.clamp(0.0, 100.0));
            scene.layers.push(Layer { id, name: l.name, picture: Arc::new(picture), cut: cut.map(Arc::new), frame: l.frame, place: l.place, figure: l.figure, who: l.who, cast: l.cast, wears: l.wears, lora: l.lora.filter(|l| l.1.is_finite()), shown: l.shown, opacity, soft });
        }
        Ok(scene)
    }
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
    size: [u32; 2],
    layers: Vec<LayerNote>,
}

#[derive(Serialize, Deserialize)]
struct LayerNote {
    name: String,
    frame: [u32; 4],
    place: Place,
    #[serde(default)]
    figure: Option<Figure>,
    #[serde(default)]
    who: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    cast: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    wears: Option<String>,
    #[serde(default)]
    lora: Option<(String, f32)>,
    shown: bool,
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
        scene.flat().save(file.with_extension("png")).unwrap();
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
