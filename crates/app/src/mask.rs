//! The part of a picture that is made new: painting it, and putting the new part in.

use std::sync::Arc;

use eframe::egui::{Pos2, Rect};
use image::{GrayImage, Luma, Rgb, RgbImage, RgbaImage};

use crate::sizes::{self, Size};

/// The longest side of a mask: fine enough for the largest pictures.
const FINEST: u32 = 2048;
/// Around the painted part, as a share of its longer side: what the model sees of the rest.
/// A long and thin part, such as a line of text, counts as twice as long as it is high,
/// so that its letters are not lost in all that is above and below, but gets `BESIDE`.
const AROUND: f32 = 0.5;
const BESIDE: f32 = 0.1;
/// The same for a part that is made alone.
const ALONE: f32 = 0.04;
/// It sees at least this share of the picture's shorter side, and this many pixels.
const LEAST: (f32, u32) = (0.35, 512);
/// Pixels that a small part is made with, for each one it has.
const ENLARGED: u32 = 4;
/// Both sides of a square that the model makes at once.
const SQUARE: u32 = krea2::sampling::QWEN21_COMPRESSION as u32;

/// What is painted, and how it is used.
#[derive(Clone, PartialEq)]
pub struct Painted {
    pub mask: Mask,
    /// How far the edge fades out, in thousandths of the picture's longer side.
    pub soft: f32,
    /// Only the painted part and what is around it is shown to the model, which gives
    /// small things more detail.
    pub close: bool,
    /// The model sees just this part, and makes all it sees new. The mask only says what is
    /// taken from that. For replacing somebody: what is kept around them holds on to them.
    pub alone: bool,
    /// Who stands there instead while the model looks: it copies a face that it can see.
    pub stand: Option<Arc<RgbaImage>>,
}

/// Takes the head and the skin of somebody out of a picture. `stand` is laid over all of it, and
/// holds four things: where the head was, where other skin was, and how bright a grey head is
/// that looks the same way, and where that is.
fn anonymous(picture: &RgbImage, stand: &RgbaImage) -> RgbImage {
    use image::imageops::{resize, FilterType::Triangle};
    let (w, h) = picture.dimensions();
    let stand = resize(stand, w, h, Triangle);
    let bright = |p: &Rgb<u8>| 0.3 * p.0[0] as f32 + 0.59 * p.0[1] as f32 + 0.11 * p.0[2] as f32;
    // As bright as whoever was there, or a night would have a lamp in it.
    let (sum, count) = picture.pixels().zip(stand.pixels()).filter(|(_, s)| s.0[0].max(s.0[1]) > 200).fold((0.0, 0.0), |a, (p, _)| (a.0 + bright(p), a.1 + 1.0));
    let tone: f32 = if count > 0.0 { (sum / count / 140.0f32).clamp(0.3, 1.15) } else { 1.0 };
    let mut out = picture.clone();
    // The skin first, or its colour would run on over the head.
    for (p, s) in out.pixels_mut().zip(stand.pixels()) {
        let own = bright(p);
        p.0 = p.0.map(|v| (v as f32 + (own - v as f32) * s.0[1] as f32 / 255.0).round() as u8);
    }
    let behind = resize(&closed(&out, &stand), w, h, Triangle);
    for ((p, s), b) in out.pixels_mut().zip(stand.pixels()).zip(behind.pixels()) {
        let [head, _, grey, there] = s.0.map(|v| v as f32 / 255.0);
        for (v, b) in p.0.iter_mut().zip(b.0) {
            let new = *v as f32 + (b as f32 - *v as f32) * head;
            *v = (new + (grey * 255.0 * tone - new) * there).round() as u8;
        }
    }
    out
}

/// A small copy in which the colours around the head run on over it.
fn closed(picture: &RgbImage, stand: &RgbaImage) -> RgbImage {
    let k = (384.0 / picture.width().max(picture.height()) as f32).min(1.0);
    let (w, h) = (((picture.width() as f32 * k) as u32).max(1), ((picture.height() as f32 * k) as u32).max(1));
    let small = image::imageops::thumbnail(picture, w, h);
    let hole = image::imageops::thumbnail(stand, w, h);
    // Colours times how much they count, and that. Each is half as large as the one before.
    type Level = (usize, usize, Vec<[f32; 4]>);
    let first = small.pixels().zip(hole.pixels()).map(|(p, s)| {
        let much = if s.0[0] > 2 { 0.0 } else { 1.0 };
        [p.0[0] as f32 * much, p.0[1] as f32 * much, p.0[2] as f32 * much, much]
    });
    let mut all: Vec<Level> = vec![(w as usize, h as usize, first.collect())];
    while let Some((w, h, old)) = all.last().filter(|(w, h, _)| *w > 1 || *h > 1) {
        let (nw, nh) = (w.div_ceil(2), h.div_ceil(2));
        let mut new = vec![[0.0; 4]; nw * nh];
        for (i, p) in old.iter().enumerate() {
            let to = &mut new[i / w / 2 * nw + i % w / 2];
            to.iter_mut().zip(p).for_each(|(a, b)| *a += b);
        }
        all.push((nw, nh, new));
    }
    let mut below: Level = all.pop().expect("there is one");
    while let Some((w, h, own)) = all.pop() {
        let (bw, bh, coarse) = &below;
        let at = |x: usize, y: usize| {
            let p = coarse[y.min(bh - 1) * bw + x.min(bw - 1)];
            p.map(|v| v / p[3].max(1e-6))
        };
        let new = own.iter().enumerate().map(|(i, p)| {
            if p[3] > 0.0 {
                return *p;
            }
            let place = |v: usize| {
                let v = ((v as f32 + 0.5) / 2.0 - 0.5).max(0.0);
                (v as usize, v.fract())
            };
            let ((x, fx), (y, fy)) = (place(i % w), place(i / w));
            let (a, b, c, d) = (at(x, y), at(x + 1, y), at(x, y + 1), at(x + 1, y + 1));
            std::array::from_fn(|n| (a[n] * (1.0 - fx) + b[n] * fx) * (1.0 - fy) + (c[n] * (1.0 - fx) + d[n] * fx) * fy)
        });
        below = (w, h, new.collect());
    }
    RgbImage::from_fn(w, h, |x, y| {
        let p = below.2[(y * w + x) as usize];
        Rgb([0, 1, 2].map(|i| (p[i] / p[3].max(1e-6)) as u8))
    })
}

/// Bright where the picture is painted over, on a grid of its own.
#[derive(Clone, PartialEq)]
pub struct Mask(pub GrayImage);

impl Mask {
    pub fn new(picture: Size) -> Self {
        let scale = (FINEST as f32 / picture.w.max(picture.h) as f32).min(1.0);
        let side = |v: u32| ((v as f32 * scale).round() as u32).max(1);
        Mask(GrayImage::new(side(picture.w), side(picture.h)))
    }

    pub fn is_empty(&self) -> bool {
        self.0.iter().all(|v| *v == 0)
    }

    pub fn clear(&mut self) {
        self.0.fill(0);
    }

    pub fn invert(&mut self) {
        self.0.iter_mut().for_each(|v| *v = 255 - *v);
    }

    /// The pixels in this area, as the first one and the one after the last.
    fn pixels(&self, area: Rect) -> [u32; 4] {
        let (w, h) = self.0.dimensions();
        let to = |v: f32, most: u32| v.clamp(0.0, most as f32) as u32;
        [to(area.left().floor(), w), to(area.top().floor(), h), to(area.right().ceil(), w), to(area.bottom().ceil(), h)]
    }

    /// A line with round ends. Returns the pixels that may have changed.
    pub fn line(&mut self, from: Pos2, to: Pos2, radius: f32, erase: bool) -> [u32; 4] {
        let area = self.pixels(Rect::from_two_pos(from, to).expand(radius + 1.0));
        let (way, [left, top, right, bottom]) = (to - from, area);
        for y in top..bottom {
            for x in left..right {
                let p = Pos2::new(x as f32 + 0.5, y as f32 + 0.5);
                let along = if way.length_sq() > 0.0 { ((p - from).dot(way) / way.length_sq()).clamp(0.0, 1.0) } else { 0.0 };
                let inside = (radius + 0.5 - p.distance(from + way * along)).clamp(0.0, 1.0);
                let (new, Luma([v])) = ((inside * 255.0).round() as u8, self.0.get_pixel_mut(x, y));
                *v = if erase { (*v).min(255 - new) } else { (*v).max(new) };
            }
        }
        area
    }

    /// What a line around it encloses.
    pub fn fill(&mut self, around: &[Pos2], erase: bool) -> [u32; 4] {
        let area = self.pixels(Rect::from_points(around));
        let [left, top, right, bottom] = area;
        for y in top..bottom {
            let at = y as f32 + 0.5;
            let mut crossed: Vec<f32> = Vec::new();
            for (i, a) in around.iter().enumerate() {
                let b = around[(i + 1) % around.len()];
                if (a.y <= at) != (b.y <= at) {
                    crossed.push(a.x + (at - a.y) / (b.y - a.y) * (b.x - a.x));
                }
            }
            crossed.sort_by(f32::total_cmp);
            for inside in crossed.chunks_exact(2) {
                for x in (inside[0].round() as u32).max(left)..(inside[1].round() as u32).min(right) {
                    self.0.put_pixel(x, y, Luma([if erase { 0 } else { 255 }]));
                }
            }
        }
        area
    }

    /// Fades out from the edge on, and stays full inside.
    fn softened(&self, soft: f32) -> GrayImage {
        let (w, h) = self.0.dimensions();
        let far = soft / 1000.0 * w.max(h) as f32;
        if far < 0.5 {
            return self.0.clone();
        }
        let mut new = image::imageops::fast_blur(&self.0, far);
        for (v, old) in new.iter_mut().zip(self.0.iter()) {
            // It is at half on the edge itself.
            let out = v.saturating_mul(2);
            *v = (*old).max(if out < 6 { 0 } else { out });
        }
        new
    }
}

/// A part of a picture to make new, and how it gets there.
pub struct Patch {
    /// How much of the new picture shows, on the grid of the mask.
    shown: GrayImage,
    picture: Size,
    /// Left, top, width and height of what the model sees, in pixels of the picture.
    pub crop: [u32; 4],
    /// The size it is made in.
    pub size: Size,
    alone: bool,
    stand: Option<Arc<RgbaImage>>,
}

impl Patch {
    /// `None` when nothing is painted. It is made with about this many `pixels`.
    pub fn new(painted: &Painted, picture: Size, pixels: u32) -> Option<Self> {
        let shown = painted.mask.softened(painted.soft);
        let (w, h) = shown.dimensions();
        let (mut left, mut top, mut right, mut bottom) = (w, h, 0, 0);
        for (x, y, _) in shown.enumerate_pixels().filter(|(_, _, v)| v.0[0] > 0) {
            (left, top, right, bottom) = (left.min(x), top.min(y), right.max(x + 1), bottom.max(y + 1));
        }
        if right <= left {
            return None;
        }
        let (across, down) = (picture.w as f32 / w as f32, picture.h as f32 / h as f32);
        let part = Rect::from_min_max(Pos2::new(left as f32 * across, top as f32 * down), Pos2::new(right as f32 * across, bottom as f32 * down));
        let (long, short) = (part.size().max_elem(), part.size().min_elem());
        let margin = if painted.alone { long * ALONE } else { (long.min(2.0 * short) * AROUND).max(long * BESIDE) };
        let least = (picture.w.min(picture.h) as f32 * LEAST.0).max(LEAST.1 as f32);
        // From where to where, inside the picture.
        let span = |from: f32, to: f32, all: u32| {
            let long = ((to - from + 2.0 * margin).max(least).ceil() as u32).min(all);
            let start = ((from + to - long as f32) / 2.0).round().max(0.0) as u32;
            (start.min(all - long), long)
        };
        let ((x, cw), (y, ch)) = (span(part.left(), part.right(), picture.w), span(part.top(), part.bottom(), picture.h));
        // Nearly all of it: then the rest may as well be seen, too.
        let whole = !painted.alone && (!painted.close || cw as f32 * ch as f32 > 0.75 * picture.w as f32 * picture.h as f32);
        let crop = if whole { [0, 0, picture.w, picture.h] } else { [x, y, cw, ch] };
        let own = crop[2] * crop[3];
        // A megapixel is enough for one person, and quick.
        let most = if painted.alone { own.max(1 << 20) } else { own.saturating_mul(ENLARGED).max(LEAST.1 * LEAST.1) };
        let (w, h) = sizes::with_shape(crop[2], crop[3], pixels.min(most));
        Some(Patch { shown, picture, crop, size: Size { w, h }, alone: painted.alone, stand: painted.stand.clone() })
    }

    /// Whether each square of the new picture is made new, row by row.
    pub fn renew(&self) -> Vec<bool> {
        let (columns, rows) = (self.size.w / SQUARE, self.size.h / SQUARE);
        let mut new = vec![self.alone; (columns * rows) as usize];
        let (w, h) = self.shown.dimensions();
        let [left, top, cw, ch] = self.crop.map(|v| v as f32);
        // Where a line of the mask is, as a square of the new picture.
        let square = |v: f32, all: u32, whole: u32, start: f32, long: f32, count: u32| {
            ((v * whole as f32 / all as f32 - start) / long * count as f32).clamp(0.0, count as f32 - 1.0) as u32
        };
        for (x, y, _) in self.shown.enumerate_pixels().filter(|(_, _, v)| v.0[0] > 0) {
            // One more on each side, as it is read between its pixels.
            let (x, y) = (x as f32, y as f32);
            let across = |v| square(v, w, self.picture.w, left, cw, columns);
            let down = |v| square(v, h, self.picture.h, top, ch, rows);
            for row in down(y - 1.0)..=down(y + 2.0) {
                for column in across(x - 1.0)..=across(x + 2.0) {
                    new[(row * columns + column) as usize] = true;
                }
            }
        }
        new
    }

    /// What the model gets to see.
    pub fn seen(&self, picture: &RgbImage) -> RgbImage {
        let [x, y, w, h] = self.crop;
        let new = self.stand.as_ref().map(|s| anonymous(picture, s));
        let picture = new.as_ref().unwrap_or(picture);
        let part = image::imageops::crop_imm(picture, x, y, w, h).to_image();
        image::imageops::resize(&part, self.size.w, self.size.h, image::imageops::FilterType::Lanczos3)
    }

    /// How much of the new picture shows here, from 0 to 1. Both go from 0 to 1, too.
    fn share(&self, x: f32, y: f32) -> f32 {
        let (w, h) = self.shown.dimensions();
        let (x, y) = ((x * w as f32 - 0.5).clamp(0.0, w as f32 - 1.0), (y * h as f32 - 0.5).clamp(0.0, h as f32 - 1.0));
        let (left, top) = (x as u32, y as u32);
        let (right, bottom) = ((left + 1).min(w - 1), (top + 1).min(h - 1));
        let at = |x, y| self.shown.get_pixel(x, y).0[0] as f32;
        let row = |y| at(left, y) + (at(right, y) - at(left, y)) * (x - left as f32);
        (row(top) + (row(bottom) - row(top)) * (y - top as f32)) / 255.0
    }

    /// Puts the new part into the picture, or into a smaller copy of it. The pixels
    /// outside stay exactly as they are.
    pub fn put(&self, new: &RgbImage, into: &mut RgbImage) {
        let (w, h) = into.dimensions();
        let (across, down) = (w as f32 / self.picture.w as f32, h as f32 / self.picture.h as f32);
        let [x, y, cw, ch] = self.crop.map(|v| v as f32);
        let (left, top) = ((x * across).round() as u32, (y * down).round() as u32);
        let (right, bottom) = ((((x + cw) * across).round() as u32).min(w), (((y + ch) * down).round() as u32).min(h));
        if right <= left || bottom <= top {
            return;
        }
        let mut new = image::imageops::resize(new, right - left, bottom - top, image::imageops::FilterType::Lanczos3);
        let part = |x: f32, y: f32| self.share((x + left as f32) / w as f32, (y + top as f32) / h as f32);
        if self.alone {
            let old = image::imageops::crop_imm(into, left, top, right - left, bottom - top).to_image();
            match_light(&old, &mut new, part);
        }
        for (i, j, Rgb(new)) in new.enumerate_pixels() {
            let (x, y) = (left + i, top + j);
            let share = part(i as f32 + 0.5, j as f32 + 0.5);
            if share > 0.0 {
                let Rgb(old) = into.get_pixel_mut(x, y);
                for (old, new) in old.iter_mut().zip(new) {
                    *old = (*old as f32 + (*new as f32 - *old as f32) * share).round() as u8;
                }
            }
        }
    }
}

/// How much brighter something gets, by how bright it is, all as logarithms.
struct Curve {
    middle: f32,
    at: f32,
    slope: f32,
    /// Darker or brighter than anything seen gets the same as the last that was.
    seen: [f32; 2],
}

impl Curve {
    /// `(is, was, how sure)`. What doesn't fit the others counts for little.
    fn through(all: &[(f32, f32, f32)]) -> Self {
        let sorted = |mut v: Vec<f32>| {
            v.sort_by(f32::total_cmp);
            v
        };
        let is = sorted(all.iter().map(|p| p.0).collect());
        let by = sorted(all.iter().map(|p| p.1 - p.0).collect());
        let mut curve = Self { middle: is[is.len() / 2], at: by[by.len() / 2], slope: 0.0, seen: [is[is.len() / 50], is[is.len() - 1 - is.len() / 50]] };
        for turn in 0..30 {
            // Generous at first, as the slope isn't known yet.
            let width = (0.5 * 0.85f32.powi(turn)).max(0.08);
            let weights: Vec<f32> = all.iter().map(|&(is, was, sure)| sure / (1.0 + ((was - is - curve.adds(is)) / width).powi(2))).collect();
            let sum: f32 = weights.iter().sum::<f32>().max(1e-6);
            let mean = |f: &dyn Fn(f32, f32) -> f32| all.iter().zip(&weights).map(|(p, w)| f(p.0, p.1 - p.0) * w).sum::<f32>() / sum;
            let (x, y) = (mean(&|is, _| is), mean(&|_, by| by));
            // The small number: no slope if everything is equally bright.
            let slope = mean(&|is, by| (is - x) * (by - y)) / (mean(&|is, _| (is - x).powi(2)) + 0.003);
            (curve.middle, curve.at, curve.slope) = (x, y, slope.clamp(-0.6, 0.6));
        }
        curve
    }

    fn adds(&self, is: f32) -> f32 {
        self.at + (is.clamp(self.seen[0], self.seen[1]) - self.middle) * self.slope
    }
}

/// A part that was made new as a whole is often a little darker or of another tint, which shows as
/// an outline around it. What is around the mask is the same in both, so it says how much. `share`
/// is how much of the new one shows at a pixel.
fn match_light(old: &RgbImage, new: &mut RgbImage, share: impl Fn(f32, f32) -> f32) {
    /// Of the longer side: large enough that what moved a little doesn't matter.
    const CELLS: f32 = 48.0;
    /// As logarithms. More than `APART` from the rest is something else, not the same in another light.
    const APART: f32 = 0.3;
    const MOST: f32 = 0.9;
    let (w, h) = old.dimensions();
    let cell = (w.max(h) as f32 / CELLS).max(1.0);
    let (columns, rows) = ((w as f32 / cell).ceil().max(1.0) as u32, (h as f32 / cell).ceil().max(1.0) as u32);
    let small = |i: &RgbImage| image::imageops::resize(i, columns, rows, image::imageops::FilterType::Triangle);
    let (a, b) = (small(old), small(new));
    let at = |x: u32, y: u32| [(x as f32 + 0.5) * w as f32 / columns as f32, (y as f32 + 0.5) * h as f32 / rows as f32];
    let log = |c: u8| (c as f32 + 6.0).ln();
    // How bright each cell was and is, and how far it can be trusted.
    struct Cell {
        place: [f32; 2],
        was: [f32; 3],
        is: [f32; 3],
        sure: f32,
    }
    let mut cells = Vec::new();
    for (x, y, Rgb(a)) in a.enumerate_pixels() {
        let place = at(x, y);
        let sure = 1.0 - share(place[0], place[1]);
        if sure > 0.5 {
            cells.push(Cell { place, was: a.map(log), is: b.get_pixel(x, y).0.map(log), sure });
        }
    }
    if cells.len() < 12 {
        return;
    }
    // Dark places can lose more than bright ones, so there is a curve for all of it first.
    let curves = [0, 1, 2].map(|c| Curve::through(&cells.iter().map(|cell| (cell.is[c], cell.was[c], cell.sure)).collect::<Vec<_>>()));
    if curves.iter().any(|c| c.at.abs() > MOST) {
        return; // Nothing is the same there.
    }
    // What is left to add in each cell after that.
    let mut cells: Vec<([f32; 2], [f32; 3], f32)> = cells.into_iter().map(|Cell { place, was, is, sure }| (place, [0, 1, 2].map(|c| was[c] - is[c] - curves[c].adds(is[c])), sure)).collect();
    let all = cells.len();
    cells.retain(|c| c.1.iter().all(|by| by.abs() < APART));
    if cells.len() * 3 < all {
        return; // Hardly anything is the same there.
    }
    // Near the edge, what is right beside it counts, and far inside, all of it.
    let near = (w.max(h) as f32 * 0.05).powi(2);
    let field: Vec<[f32; 3]> = (0..rows).flat_map(|y| (0..columns).map(move |x| (x, y))).map(|(x, y)| {
        let place = at(x, y);
        let (mut sum, mut all) = ([0.0; 3], 0.02);
        for (p, by, sure) in &cells {
            let far = (p[0] - place[0]).powi(2) + (p[1] - place[1]).powi(2);
            let counts = sure / (1.0 + far / near).powi(2);
            all += counts;
            (0..3).for_each(|i| sum[i] += by[i] * counts);
        }
        sum.map(|s| s / all)
    }).collect();
    let of = |x: u32, y: u32| field[(y.min(rows - 1) * columns + x.min(columns - 1)) as usize];
    for (x, y, Rgb(pixel)) in new.enumerate_pixels_mut() {
        let u = ((x as f32 + 0.5) * columns as f32 / w as f32 - 0.5).max(0.0);
        let v = ((y as f32 + 0.5) * rows as f32 / h as f32 - 0.5).max(0.0);
        let (i, j) = (u as u32, v as u32);
        let (all, u, v) = ([of(i, j), of(i + 1, j), of(i, j + 1), of(i + 1, j + 1)], u.fract(), v.fract());
        for (c, value) in pixel.iter_mut().enumerate() {
            let by = (all[0][c] * (1.0 - u) + all[1][c] * u) * (1.0 - v) + (all[2][c] * (1.0 - u) + all[3][c] * u) * v;
            let by = (by + curves[c].adds(log(*value))).clamp(-MOST, MOST);
            *value = ((*value as f32 + 6.0) * by.exp() - 6.0).round().clamp(0.0, 255.0) as u8;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PICTURE: Size = Size { w: 1200, h: 800 };

    fn dot(size: Size, at: Pos2, radius: f32) -> Mask {
        let mut mask = Mask::new(size);
        mask.line(at, at, radius, false);
        mask
    }

    #[test]
    fn a_face_that_goes_is_not_shown() {
        // A red head on green, with a blue hand below.
        let picture = RgbImage::from_fn(400, 600, |x, y| Rgb(if (120..280).contains(&x) && (100..260).contains(&y) { [220, 40, 40] } else if (120..280).contains(&x) && y > 500 { [40, 40, 220] } else { [40, 160, 40] }));
        let stand = RgbaImage::from_fn(200, 300, |x, y| {
            let (head, hand) = ((55..145).contains(&x) && (45..135).contains(&y), (60..140).contains(&x) && y > 250);
            let there = (80..120).contains(&x) && (70..110).contains(&y);
            image::Rgba([255 * head as u8, 255 * (head || hand) as u8, 150 * there as u8, 255 * there as u8])
        });
        let new = anonymous(&picture, &stand);
        let at = |x, y| new.get_pixel(x, y).0;
        let grey = |[r, g, b]: [u8; 3]| r.abs_diff(g) < 3 && g.abs_diff(b) < 3;
        assert!(grey(at(200, 180)) && grey(at(200, 560)), "{:?} {:?}", at(200, 180), at(200, 560));
        // The background runs on where only hair was, and the rest stays.
        assert!(at(130, 110).iter().zip([40u8, 160, 40]).all(|(a, b)| a.abs_diff(b) < 25), "{:?}", at(130, 110));
        assert_eq!(at(30, 400), [40, 160, 40]);
    }

    #[test]
    fn paints_and_erases() {
        let mut m = Mask::new(PICTURE);
        assert!(m.is_empty());
        m.line(Pos2::new(100.0, 100.0), Pos2::new(300.0, 100.0), 20.0, false);
        let at = |m: &Mask, x, y| m.0.get_pixel(x, y).0[0];
        assert_eq!([at(&m, 85, 100), at(&m, 200, 118), at(&m, 200, 125), at(&m, 330, 100)], [255, 255, 0, 0]);
        m.line(Pos2::new(200.0, 100.0), Pos2::new(200.0, 100.0), 10.0, true);
        assert_eq!([at(&m, 200, 100), at(&m, 240, 100)], [0, 255]);
        m.clear();
        // Around a corner, and partly outside.
        m.fill(&[Pos2::new(-50.0, 10.0), Pos2::new(60.0, 10.0), Pos2::new(60.0, 90.0), Pos2::new(30.0, 90.0), Pos2::new(30.0, 40.0), Pos2::new(-50.0, 40.0)], false);
        assert_eq!([at(&m, 0, 20), at(&m, 50, 80), at(&m, 10, 60), at(&m, 70, 20)], [255, 255, 0, 0]);
        m.invert();
        assert_eq!([at(&m, 0, 20), at(&m, 10, 60)], [0, 255]);
        // Large pictures have a smaller one of the same shape.
        assert_eq!(Mask::new(Size { w: 6656, h: 9984 }).0.dimensions(), (1365, 2048));
    }

    #[test]
    fn looks_at_what_is_around() {
        let painted = |at, radius, close| Painted { mask: dot(PICTURE, at, radius), soft: 0.0, close, alone: false, stand: None };
        assert!(Patch::new(&Painted { mask: Mask::new(PICTURE), soft: 5.0, close: true, alone: false, stand: None }, PICTURE, 1 << 20).is_none());
        let p = Patch::new(&painted(Pos2::new(1150.0, 400.0), 30.0, true), PICTURE, 1 << 20).expect("painted");
        // Not past the edge, and square, so with a megapixel.
        assert_eq!((p.crop, p.size), ([688, 144, 512, 512], Size { w: 1024, h: 1024 }));
        let p = Patch::new(&painted(Pos2::new(600.0, 400.0), 30.0, false), PICTURE, 1 << 20).expect("painted");
        assert_eq!(p.crop, [0, 0, 1200, 800]);
        let p = Patch::new(&painted(Pos2::new(600.0, 400.0), 350.0, true), PICTURE, 1 << 20).expect("painted");
        assert_eq!(p.crop, [0, 0, 1200, 800]);
    }

    #[test]
    fn a_person_is_made_alone() {
        // As tall as most of the picture. With what is around it, all of it was shown.
        let picture = Size { w: 1664, h: 1248 };
        let mut mask = Mask::new(picture);
        mask.line(Pos2::new(1130.0, 500.0), Pos2::new(1130.0, 850.0), 290.0, false);
        let near = Patch::new(&Painted { mask: mask.clone(), soft: 6.0, close: true, alone: false, stand: None }, picture, 1664 * 1248).expect("painted");
        assert_eq!(near.crop, [0, 0, 1664, 1248]);
        let p = Patch::new(&Painted { mask, soft: 6.0, close: true, alone: true, stand: None }, picture, 1664 * 1248).expect("painted");
        let [x, y, w, h] = p.crop;
        assert!((640..730).contains(&w) && (980..1070).contains(&h), "{w} x {h}");
        assert!((x + w / 2).abs_diff(1130) < 3 && (y + h / 2).abs_diff(675) < 3);
        assert!((p.size.w * p.size.h).abs_diff(1 << 20) < 60_000 && p.renew().iter().all(|r| *r));
        // Still only the mask is put back.
        let mut all = RgbImage::new(1664, 1248);
        p.put(&RgbImage::from_pixel(p.size.w, p.size.h, Rgb([255; 3])), &mut all);
        assert_eq!((all.get_pixel(1130, 700).0[0], all.get_pixel(x + 4, y + 4).0[0]), (255, 0));
    }

    #[test]
    fn a_darker_part_leaves_no_outline() {
        let picture = Size { w: 1184, h: 1776 };
        // Snow above and a meadow below, with some detail.
        let scene = |x: u32, y: u32| {
            let some = ((x * 7 + y * 13) % 31) as f32 - 15.0;
            if y < 700 { [205.0 + some, 203.0 + some, 200.0 + some] } else { [96.0 + some, 128.0 + some, 34.0 + some * 0.5] }
        };
        let person = |x: u32, y: u32| (x as f32 - 650.0).abs() < 170.0 && y > 700;
        let old = RgbImage::from_fn(1184, 1776, |x, y| Rgb(if person(x, y) { [128; 3] } else { scene(x, y).map(|v| v as u8) }));
        let mut mask = Mask::new(picture);
        mask.line(Pos2::new(650.0, 800.0), Pos2::new(650.0, 1700.0), 290.0, false);
        let p = Patch::new(&Painted { mask, soft: 6.0, close: true, alone: true, stand: None }, picture, 1184 * 1776).expect("painted");
        let [left, top, w, h] = p.crop;
        // The model made all of it darker and warmer, and the person larger.
        type Light = fn([f32; 3]) -> [f32; 3];
        // Evenly darker, and with more contrast, where the meadow loses much more than the snow.
        let lights: [Light; 3] = [
            |[r, g, b]| [r * 0.86, g * 0.82, b * 0.76],
            |c| c.map(|v| 255.0 * (v / 255.0).powf(1.5)),
            |c| c.map(|v| (v - 20.0).max(0.0)),
        ];
        for light in lights {
            let whole = RgbImage::from_fn(1184, 1776, |x, y| Rgb(if (x as f32 - 650.0).abs() < 200.0 && y > 680 { [30, 26, 24] } else { light(scene(x, y)).map(|v| v as u8) }));
            let new = image::imageops::resize(&image::imageops::crop_imm(&whole, left, top, w, h).to_image(), p.size.w, p.size.h, image::imageops::FilterType::Triangle);
            let mut all = old.clone();
            p.put(&new, &mut all);
            let mean = |i: &RgbImage, x: u32, y: u32| {
                let mut sum = [0.0; 3];
                (0..900).for_each(|n| (0..3).for_each(|c| sum[c] += i.get_pixel(x + n % 30, y + n / 30).0[c] as f32 / 900.0));
                sum
            };
            // Beside the person, but inside what was made new.
            for (x, y) in [(400, 900), (400, 1300), (870, 900), (870, 1500), (640, 560)] {
                let (is, was) = (mean(&all, x, y), mean(&old, x, y));
                assert!((0..3).all(|c| (is[c] - was[c]).abs() < 5.0), "{x} {y}: {is:?}, not {was:?}");
            }
            // The person is still the new one.
            assert!(mean(&all, 640, 1200)[0] < 60.0);
        }
    }

    #[test]
    fn looks_closely_at_a_line_of_text() {
        let picture = Size { w: 4800, h: 3600 };
        let mut mask = Mask::new(picture);
        let grid = FINEST as f32 / 4800.0;
        mask.line(Pos2::new(1500.0, 1300.0) * grid, Pos2::new(3250.0, 1300.0) * grid, 200.0 * grid, false);
        let p = Patch::new(&Painted { mask, soft: 0.0, close: true, alone: false, stand: None }, picture, 1184 * 896).expect("painted");
        let [_, _, w, h] = p.crop;
        // 2150 x 400 painted, and it was shown in 4300 x 2550 before.
        assert!(w.abs_diff(2950) < 30 && h.abs_diff(1260) < 30, "{w} x {h}");
        assert!(p.size.w * p.size.h > 900_000 && p.size.w as f32 / w as f32 > 0.5, "{} x {}", p.size.w, p.size.h);
    }

    #[test]
    fn leaves_the_rest_alone() {
        let old = RgbImage::from_fn(1200, 800, |x, y| Rgb([(x % 251) as u8, (y % 241) as u8, 7]));
        for (soft, close) in [(0.0, true), (8.0, true), (8.0, false)] {
            let painted = Painted { mask: dot(PICTURE, Pos2::new(500.0, 300.0), 60.0), soft, close, alone: false, stand: None };
            let p = Patch::new(&painted, PICTURE, 1 << 20).expect("painted");
            let white = RgbImage::from_pixel(p.size.w, p.size.h, Rgb([255; 3]));
            let mut new = old.clone();
            p.put(&white, &mut new);
            assert_eq!(new.get_pixel(500, 300).0, [255; 3]);
            let (renew, columns) = (p.renew(), p.size.w / SQUARE);
            let mut changed = 0;
            for (x, y, v) in new.enumerate_pixels().filter(|(x, y, v)| old.get_pixel(*x, *y) != *v) {
                changed += 1;
                // Only where something new was made, and not far from what was painted.
                let [left, top, w, h] = p.crop;
                let square = (y - top) * (p.size.h / SQUARE) / h * columns + (x - left) * columns / w;
                assert!(renew[square as usize], "{x} {y} {v:?}");
                assert!(Pos2::new(x as f32, y as f32).distance(Pos2::new(500.0, 300.0)) < 62.0 + 3.0 * soft / 1000.0 * 1200.0);
            }
            assert!(changed > 11000);
            // Not all of it is made new.
            assert!(renew.iter().any(|r| !r));
            // The same in a small copy, for the previews.
            let mut small = image::imageops::thumbnail(&old, 300, 200);
            let before = small.clone();
            p.put(&white, &mut small);
            assert_eq!((small.get_pixel(125, 75).0, small.get_pixel(20, 20)), ([255; 3], before.get_pixel(20, 20)));
        }
    }
}
