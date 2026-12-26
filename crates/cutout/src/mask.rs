//! From what the model sees to a mask for a whole picture.

use candle_core::Result;
use image::imageops::{crop_imm, resize, FilterType};
use image::{GrayImage, Luma, RgbImage};

use crate::{Cutout, Found, Part, SIDE};

/// What is wanted from a picture of a person.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Wanted {
    /// Face and hair.
    Head,
    /// With the beard, but without the hair.
    Face,
    Hair,
    Clothes,
}

impl Wanted {
    fn parts(self) -> &'static [Part] {
        match self {
            Wanted::Head => &[Part::Hair, Part::Face],
            Wanted::Face => &[Part::Face],
            Wanted::Hair => &[Part::Hair],
            Wanted::Clothes => &[Part::Clothes],
        }
    }

    /// Holes up to this share of the whole are filled: glasses in a face, a brooch on a dress.
    /// The face inside of the hair is no such hole.
    fn holes(self) -> f32 {
        match self {
            Wanted::Head | Wanted::Face => 1.0,
            Wanted::Hair => 0.01,
            Wanted::Clothes => 0.03,
        }
    }

    /// Smaller patches than this share of the largest one belong to someone else, or are mistakes.
    fn least(self) -> f32 {
        match self {
            Wanted::Head | Wanted::Face | Wanted::Hair => 0.25,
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
            let found = self.look(picture, area)?;
            let mut sure = found.sure_of(wanted.parts());
            if matches!(wanted, Wanted::Head | Wanted::Face) {
                with_glasses(&mut sure, &found.sure_of(&[Part::Other]));
            }
            if wanted == Wanted::Face {
                with_beard(&mut sure, &found.sure_of(&[Part::Hair]));
            }
            let on = tidy(sure.iter().map(|s| *s >= 0.5).collect(), wanted);
            // From far away it can miss the head, but still sees that someone is there.
            let near = match bounds(&on) {
                Some(b) => b,
                None if best.is_none() => match bounds(&tidy(found.sure_of(&PERSON).iter().map(|s| *s >= 0.5).collect(), Wanted::Head)) {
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

    fn look(&self, picture: &RgbImage, [x, y, w, h]: Area) -> Result<Found> {
        let small = resize(&*crop_imm(picture, x, y, w, h), SIDE as u32, SIDE as u32, FilterType::Triangle);
        self.find(small.iter().map(|v| *v as f32 / 255.0).collect())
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

/// Glasses are not a part of the face for the model, and neither are the eyes behind them. What
/// has mostly face and hair around it belongs to the head, unlike a hat or a cup.
fn with_glasses(sure: &mut [f32], other: &[f32]) {
    let both: Vec<f32> = sure.iter().zip(other).map(|(a, b)| (a + b).min(1.0)).collect();
    let on: Vec<bool> = sure.iter().zip(&both).map(|(s, b)| *s < 0.5 && *b >= 0.5).collect();
    let head: Vec<bool> = sure.iter().map(|s| *s >= 0.5).collect();
    for p in patches(&on, true) {
        let edge: Vec<usize> = p.iter().flat_map(|i| around(*i)).filter(|j| !on[*j]).collect();
        if 2 * edge.iter().filter(|j| head[**j]).count() > edge.len() {
            p.iter().for_each(|i| sure[*i] = both[*i]);
        }
    }
}

/// A beard is hair for the model: what is in the lower half of the face, and a little below.
fn with_beard(sure: &mut [f32], hair: &[f32]) {
    let face = tidy(sure.iter().map(|s| *s >= 0.5).collect(), Wanted::Face);
    let Some([x0, y0, x1, y1]) = bounds(&face) else { return };
    let (middle, end) = ((y0 + y1) / 2.0, y1 + (y1 - y0) / 3.0);
    for (i, (s, h)) in sure.iter_mut().zip(hair).enumerate() {
        let (x, y) = ((i % SIDE) as f32 / SIDE as f32, (i / SIDE) as f32 / SIDE as f32);
        if (x0..x1).contains(&x) && (middle..end).contains(&y) {
            *s = (*s + h).min(1.0);
        }
    }
}

/// The places beside this one.
fn around(i: usize) -> impl Iterator<Item = usize> {
    let (x, y) = (i % SIDE, i / SIDE);
    let all = [(x > 0, i.wrapping_sub(1)), (x + 1 < SIDE, i + 1), (y > 0, i.wrapping_sub(SIDE)), (y + 1 < SIDE, i + SIDE)];
    all.into_iter().filter(|(inside, _)| *inside).map(|(_, j)| j)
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
            for j in around(i) {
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
    fn glasses_from_side_to_side_belong_to_the_head() {
        let (mut head, mut other) = (vec![false; SIDE * SIDE], vec![false; SIDE * SIDE]);
        square(&mut head, 50, 50, 100, true);
        for y in 80..95 {
            head[y * SIDE + 50..][..100].fill(false);
            other[y * SIDE + 50..][..100].fill(true);
        }
        // A cup at the chin, and a hat.
        square(&mut other, 90, 150, 30, true);
        square(&mut other, 60, 10, 40, true);
        let share = |v: Vec<bool>| v.into_iter().map(|v| if v { 0.9 } else { 0.0 }).collect::<Vec<f32>>();
        let mut sure = share(head);
        with_glasses(&mut sure, &share(other));
        assert_eq!(sure.iter().filter(|s| **s >= 0.5).count(), 10_000);
    }

    #[test]
    fn a_beard_belongs_to_the_face_but_the_hair_does_not() {
        let (mut face, mut hair) = (vec![0.0; SIDE * SIDE], vec![0.0; SIDE * SIDE]);
        for y in 40..180 {
            let row = y * SIDE;
            match y {
                40..60 => hair[row + 60..][..80].fill(0.9),
                60..120 => face[row + 60..][..80].fill(0.9),
                120..135 => hair[row + 60..][..80].fill(0.9),
                _ => {}
            }
            // Long hair at the side.
            hair[row + 30..][..30].fill(0.9);
        }
        with_beard(&mut face, &hair);
        assert_eq!(face.iter().filter(|s| **s >= 0.5).count(), 75 * 80);
    }

    #[test]
    fn looks_closer_but_stays_inside() {
        assert_eq!(closer([0, 0, 1000, 2000], [0.4, 0.1, 0.6, 0.2], [1000, 2000]), [300, 100, 400, 400]);
        assert_eq!(closer([0, 0, 1000, 2000], [0.0, 0.0, 0.2, 0.1], [1000, 2000]), [0, 0, 400, 400]);
        assert_eq!(closer([0, 0, 1000, 2000], [0.0, 0.0, 1.0, 1.0], [1000, 2000]), [0, 0, 1000, 2000]);
    }
}
