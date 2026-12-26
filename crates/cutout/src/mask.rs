//! From what the model sees to a mask for a whole picture.

use candle_core::Result;
use image::imageops::{crop_imm, resize, FilterType};
use image::{GrayImage, Luma, RgbImage};

use crate::{Cutout, Part, SIDE};

/// What is wanted from a picture of a person.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Wanted {
    Head,
    Hair,
    Clothes,
}

impl Wanted {
    fn parts(self) -> &'static [Part] {
        match self {
            Wanted::Head => &[Part::Hair, Part::Face],
            Wanted::Hair => &[Part::Hair],
            Wanted::Clothes => &[Part::Clothes],
        }
    }

    /// Holes up to this share of the whole are filled: glasses in a face, a brooch on a dress.
    /// The face inside of the hair is no such hole.
    fn holes(self) -> f32 {
        match self {
            Wanted::Head => 1.0,
            Wanted::Hair => 0.01,
            Wanted::Clothes => 0.03,
        }
    }

    /// Smaller patches than this share of the largest one belong to someone else, or are mistakes.
    fn least(self) -> f32 {
        match self {
            Wanted::Head | Wanted::Hair => 0.25,
            Wanted::Clothes => 0.05,
        }
    }
}

/// The model only sees small pictures, and what it finds from far away is rough. So it looks
/// again from closer up, so many times at most.
const LOOKS: usize = 4;
/// Fewer places than this out of all 65,536 are a mistake.
const FEW: usize = 40;

/// A part of the picture: left, top, width and height.
type Area = [u32; 4];

impl Cutout {
    /// White where it is, or nothing if it isn't in the picture.
    pub fn mask(&self, picture: &RgbImage, wanted: Wanted) -> Result<Option<GrayImage>> {
        let (w, h) = picture.dimensions();
        let mut area = [0, 0, w, h];
        let mut best = None;
        for _ in 0..LOOKS {
            let sure = self.look(picture, area, wanted.parts())?;
            let on = tidy(sure.iter().map(|s| *s >= 0.5).collect(), wanted);
            // From far away it can miss the head, but still sees that someone is there.
            let near = match bounds(&on) {
                Some(b) => b,
                None if best.is_none() => match bounds(&tidy(self.look(picture, area, &PERSON)?.iter().map(|s| *s >= 0.5).collect(), Wanted::Head)) {
                    Some(b) => b,
                    None => return Ok(None),
                },
                None => break,
            };
            if on.contains(&true) {
                best = Some((area, sure, on));
            }
            let next = closer(area, near, [w, h]);
            // Once it would see nearly the same again, it is done.
            let room = area[2].max(area[3]) / 8;
            if next.iter().zip(&area).all(|(a, b)| a.abs_diff(*b) <= room) {
                break;
            }
            area = next;
        }
        Ok(best.map(|(area, sure, on)| paste([w, h], area, &sure, &on)))
    }

    fn look(&self, picture: &RgbImage, [x, y, w, h]: Area, parts: &[Part]) -> Result<Vec<f32>> {
        let small = resize(&*crop_imm(picture, x, y, w, h), SIDE as u32, SIDE as u32, FilterType::Triangle);
        Ok(self.find(small.iter().map(|v| *v as f32 / 255.0).collect())?.sure_of(parts))
    }
}

const PERSON: [Part; 5] = [Part::Hair, Part::Body, Part::Face, Part::Clothes, Part::Other];

/// The first and last column and row that are on, in shares of the sides.
fn bounds(on: &[bool]) -> Option<[f32; 4]> {
    let (mut x0, mut y0, mut x1, mut y1) = (SIDE, SIDE, 0, 0);
    for i in (0..on.len()).filter(|i| on[*i]) {
        (x0, x1) = (x0.min(i % SIDE), x1.max(i % SIDE + 1));
        (y0, y1) = (y0.min(i / SIDE), y1.max(i / SIDE + 1));
    }
    (x1 > 0).then(|| [x0, y0, x1, y1].map(|v| v as f32 / SIDE as f32))
}

/// A square around it with room on every side, inside the picture.
fn closer([x, y, w, h]: Area, [x0, y0, x1, y1]: [f32; 4], picture: [u32; 2]) -> Area {
    let side = 2.0 * ((x1 - x0) * w as f32).max((y1 - y0) * h as f32);
    let along = |start: u32, size: u32, middle: f32, whole: u32| {
        let side = (side as u32).clamp(1, whole);
        let at = start as f32 + middle * size as f32 - side as f32 / 2.0;
        ((at.max(0.0) as u32).min(whole - side), side)
    };
    let (left, width) = along(x, w, (x0 + x1) / 2.0, picture[0]);
    let (top, height) = along(y, h, (y0 + y1) / 2.0, picture[1]);
    [left, top, width, height]
}

/// Takes small patches out, and fills small holes.
fn tidy(mut on: Vec<bool>, wanted: Wanted) -> Vec<bool> {
    let all = patches(&on, true);
    let most = all.iter().map(Vec::len).max().unwrap_or(0);
    for p in all.iter().filter(|p| p.len() < FEW || (p.len() as f32) < wanted.least() * most as f32) {
        p.iter().for_each(|i| on[*i] = false);
    }
    let inside = |i: usize| (1..SIDE - 1).contains(&(i % SIDE)) && (1..SIDE - 1).contains(&(i / SIDE));
    for p in patches(&on, false) {
        if p.len() as f32 <= wanted.holes() * most as f32 && p.iter().all(|i| inside(*i)) {
            p.iter().for_each(|i| on[*i] = true);
        }
    }
    on
}

/// Places that touch each other and are all `like` this.
fn patches(on: &[bool], like: bool) -> Vec<Vec<usize>> {
    let mut seen = vec![false; on.len()];
    let mut all = Vec::new();
    for start in 0..on.len() {
        if seen[start] || on[start] != like {
            continue;
        }
        seen[start] = true;
        let mut patch = vec![start];
        let mut next = 0;
        while let Some(&i) = patch.get(next) {
            next += 1;
            let (x, y) = (i % SIDE, i / SIDE);
            let around = [(x > 0, i.wrapping_sub(1)), (x + 1 < SIDE, i + 1), (y > 0, i.wrapping_sub(SIDE)), (y + 1 < SIDE, i + SIDE)];
            for (_, j) in around.into_iter().filter(|(inside, _)| *inside) {
                if !seen[j] && on[j] == like {
                    seen[j] = true;
                    patch.push(j);
                }
            }
        }
        all.push(patch);
    }
    all
}

/// In the size of the picture, with a smooth outline.
fn paste([w, h]: [u32; 2], [x, y, width, height]: Area, sure: &[f32], on: &[bool]) -> GrayImage {
    // How sure it was gives a finer line than on and off, but not where something was tidied.
    let small = GrayImage::from_fn(SIDE as u32, SIDE as u32, |x, y| {
        let i = y as usize * SIDE + x as usize;
        let v = (sure[i] * 255.0) as u8;
        Luma([if on[i] { v.max(128) } else { v.min(127) * (sure[i] < 0.5) as u8 }])
    });
    let part = resize(&small, width, height, FilterType::Triangle);
    let mut mask = GrayImage::new(w, h);
    for (px, py, v) in part.enumerate_pixels() {
        mask.put_pixel(x + px, y + py, Luma([if v[0] >= 128 { 255 } else { 0 }]));
    }
    mask
}

#[cfg(test)]
mod tests {
    use super::*;

    fn square(on: &mut [bool], x: usize, y: usize, side: usize, to: bool) {
        (y..y + side).for_each(|y| on[y * SIDE + x..][..side].fill(to));
    }

    #[test]
    fn glasses_are_filled_and_strangers_go() {
        let mut on = vec![false; SIDE * SIDE];
        square(&mut on, 50, 50, 100, true);
        square(&mut on, 80, 80, 20, false);
        square(&mut on, 200, 200, 20, true);
        let count = |v: &[bool]| v.iter().filter(|v| **v).count();
        assert_eq!(count(&tidy(on.clone(), Wanted::Head)), 10_000);
        // A face inside of long hair stays out.
        assert_eq!(count(&tidy(on, Wanted::Hair)), 9_600);
    }

    #[test]
    fn looks_closer_but_stays_inside() {
        assert_eq!(closer([0, 0, 1000, 2000], [0.4, 0.1, 0.6, 0.2], [1000, 2000]), [300, 100, 400, 400]);
        assert_eq!(closer([0, 0, 1000, 2000], [0.0, 0.0, 0.2, 0.1], [1000, 2000]), [0, 0, 400, 400]);
        assert_eq!(closer([0, 0, 1000, 2000], [0.0, 0.0, 1.0, 1.0], [1000, 2000]), [0, 0, 1000, 2000]);
    }
}
