//! Finds how a hand is held, with Google's MediaPipe model "Hand Landmarker" (BlazePalm and Hand
//! Landmark, Apache 2.0, 8 MB). One network finds palms, and another one looks at each of them
//! and says where 21 points of the hand are.
//!
//! In a picture of a whole person the hands are small. So it only looks around the wrists, which
//! `People` has found already.

use std::io::{Cursor, Read};
use std::path::Path;

use candle_core::{bail, Error, Result};
use image::RgbImage;

use crate::layers::Array;
use crate::net::Net;
use crate::people::{shared, sure, Square};

/// The sides of what the two networks see.
const ALL: usize = 192;
const ONE: usize = 224;
const POINTS: usize = 21;

pub struct Hands {
    find: Net,
    look: Net,
}

/// The points are in Google's order: 0 the wrist, then four for each finger from its base to its
/// tip, from the thumb to the little finger.
#[derive(Clone, Debug, PartialEq)]
pub struct Hand {
    /// In pixels of the picture.
    pub points: [[f32; 2]; POINTS],
    /// In metres from the middle of the hand: to the right, down, and away from the viewer.
    pub world: [[f32; 3]; POINTS],
    /// Whether it is somebody's left hand, from 0 to 1.
    pub left: f32,
}

impl Hand {
    /// `side`: that of a square around the body.
    pub(crate) fn is_same(&self, other: &Self, side: f32) -> bool {
        self.points.iter().zip(&other.points).map(|(a, b)| far(*a, *b)).sum::<f32>() / (POINTS as f32) < 0.03 * side
    }

    /// As it is seen in the picture, with only the depth from the model's idea of it.
    pub fn shape(&self) -> [[f32; 3]; POINTS] {
        let middle = |f: &dyn Fn(usize) -> f32| (0..POINTS).map(f).sum::<f32>() / POINTS as f32;
        let (mut both, mut own) = (0.0, 0.0);
        for k in 0..2 {
            let (p, w) = (middle(&|i| self.points[i][k]), middle(&|i| self.world[i][k]));
            for i in 0..POINTS {
                both += (self.points[i][k] - p) * (self.world[i][k] - w);
                own += (self.points[i][k] - p).powi(2);
            }
        }
        if both <= 0.0 || own <= 1.0 {
            return self.world;
        }
        std::array::from_fn(|i| [self.points[i][0] * both / own, self.points[i][1] * both / own, self.world[i][2]])
    }

    /// Around the hand, with the fingers up.
    fn square(&self) -> Square {
        let p = &self.points;
        let knuckles = [0, 1].map(|k| ((p[6][k] + p[14][k]) / 2.0 + p[10][k]) / 2.0);
        let turn = upright(p[0], knuckles);
        let (sin, cos) = turn.sin_cos();
        let (mut x, mut y) = ((f32::MAX, f32::MIN), (f32::MAX, f32::MIN));
        // Without the tips, which move too much.
        for [px, py] in [0, 1, 2, 3, 5, 6, 9, 10, 13, 14, 17, 18].map(|i| p[i]) {
            let (u, v) = (px * cos + py * sin, py * cos - px * sin);
            (x, y) = ((x.0.min(u), x.1.max(u)), (y.0.min(v), y.1.max(v)));
        }
        let (u, v) = ((x.0 + x.1) / 2.0, (y.0 + y.1) / 2.0 - 0.1 * (y.1 - y.0));
        Square { middle: [u * cos - v * sin, u * sin + v * cos], side: 2.0 * (x.1 - x.0).max(y.1 - y.0), turn }
    }
}

/// How far a square has to be turned so that `to` is above `from`.
fn upright(from: [f32; 2], to: [f32; 2]) -> f32 {
    (to[0] - from[0]).atan2(from[1] - to[1])
}

fn far(a: [f32; 2], b: [f32; 2]) -> f32 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

impl Hands {
    /// The file as it comes from Google: a zip with the two networks.
    pub fn open(path: &Path) -> Result<Self> {
        Self::read(&std::fs::read(path)?)
    }

    pub fn read(all: &[u8]) -> Result<Self> {
        let mut zip = zip::ZipArchive::new(Cursor::new(all)).map_err(Error::wrap)?;
        let mut net = |name: &str| {
            let mut data = Vec::new();
            zip.by_name(name).map_err(Error::wrap)?.take(1 << 27).read_to_end(&mut data)?;
            Net::read(&data)
        };
        Ok(Self { find: net("hand_detector.tflite")?, look: net("hand_landmarks_detector.tflite")? })
    }

    /// The left or the right hand at this wrist. `knuckles`: about where those are. `arm`: how
    /// long the forearm would be if it was seen from the side. All in pixels.
    pub fn find(&self, picture: &RgbImage, wrist: [f32; 2], knuckles: [f32; 2], arm: f32, left: bool) -> Result<Option<Hand>> {
        if !arm.is_finite() || arm < 12.0 {
            return Ok(None);
        }
        let around = Square { middle: knuckles, side: 2.2 * arm, turn: 0.0 };
        let mut tries = self.palms(picture, around)?;
        // The palm that begins nearest to the wrist, and then what the wrist alone says.
        tries.retain(|(at, _)| far(*at, wrist) < 0.45 * arm);
        tries.sort_by(|a, b| far(a.0, wrist).total_cmp(&far(b.0, wrist)));
        let mut squares: Vec<Square> = tries.into_iter().take(2).map(|t| t.1).collect();
        let long = far(wrist, knuckles);
        if long > 0.1 * arm {
            squares.push(Square { middle: knuckles, side: 1.6 * arm.min(4.0 * long), turn: upright(wrist, knuckles) });
        }
        for square in squares {
            let Some(first) = self.look(picture, square)? else { continue };
            // Once more, now that it's known where exactly the hand is.
            let hand = self.look(picture, first.square())?.unwrap_or(first);
            let own = if left { hand.left } else { 1.0 - hand.left };
            if own > 0.4 && far(hand.points[0], wrist) < 0.5 * arm {
                return Ok(Some(hand));
            }
        }
        Ok(None)
    }

    /// All hands in this square, each once, with the surest first about which hand it is.
    pub(crate) fn all(&self, picture: &RgbImage, middle: [f32; 2], side: f32) -> Result<Vec<Hand>> {
        let mut all: Vec<Hand> = Vec::new();
        // Small ones are missed in one look at everything, so it's nine that overlap.
        for i in 0..9 {
            let [dx, dy] = [i % 3, i / 3].map(|v| (v as f32 - 1.0) * side / 4.0);
            for (_, square) in self.palms(picture, Square { middle: [middle[0] + dx, middle[1] + dy], side: side / 2.0, turn: 0.0 })? {
                let Some(first) = self.look(picture, square)? else { continue };
                let hand = self.look(picture, first.square())?.unwrap_or(first);
                if !all.iter().any(|h| h.is_same(&hand, side)) {
                    all.push(hand);
                }
            }
        }
        let sure = |h: &Hand| (h.left - 0.5).abs();
        all.sort_by(|a, b| sure(b).total_cmp(&sure(a)));
        Ok(all)
    }

    /// Where each palm begins, and the square around the whole hand.
    fn palms(&self, picture: &RgbImage, whole: Square) -> Result<Vec<([f32; 2], Square)>> {
        let looks = (whole.side as usize).div_ceil(ALL).clamp(1, 12);
        let found = self.find.run(Array::new(vec![1, ALL, ALL, 3], whole.cut(picture, ALL, looks, false))?)?;
        let [boxes, scores] = &found[..] else { bail!("the model gives other things") };
        let places = places();
        if boxes.data.len() != places.len() * 18 || scores.data.len() != places.len() {
            bail!("the model gives other things: {:?}", boxes.shape)
        }
        let row = |i: usize| -> [f32; 18] { std::array::from_fn(|k| boxes.data[i * 18 + k] / ALL as f32 + if k == 2 || k == 3 { 0.0 } else { places[i][k % 2] }) };
        let mut good: Vec<(f32, [f32; 18])> = scores.data.iter().map(|s| sure(*s)).enumerate().filter(|(_, s)| *s >= 0.4).map(|(i, s)| (s, row(i))).collect();
        good.sort_by(|a, b| b.0.total_cmp(&a.0));
        let frame = |r: &[f32; 18]| [r[0], r[1], r[2], r[3]];
        let mut all = Vec::new();
        while let Some(best) = good.first().map(|g| frame(&g.1)) {
            // Together with the others that mean the same palm.
            let (same, rest): (Vec<_>, Vec<_>) = good.into_iter().enumerate().partition(|(n, g)| *n == 0 || shared(&best, &frame(&g.1)) > 0.3);
            good = rest.into_iter().map(|(_, g)| g).collect();
            let weight: f32 = same.iter().map(|(_, g)| g.0).sum();
            let r: [f32; 18] = std::array::from_fn(|k| same.iter().map(|(_, g)| g.0 * g.1[k]).sum::<f32>() / weight);
            let (wrist, middle) = (whole.out([r[4], r[5]]), whole.out([r[8], r[9]]));
            let turn = upright(wrist, middle);
            let (sin, cos) = turn.sin_cos();
            // The fingers are above the palm.
            let [x, y] = whole.out([r[0], r[1]]);
            let up = 0.5 * r[3] * whole.side;
            all.push((wrist, Square { middle: [x + up * sin, y - up * cos], side: 2.6 * r[2].max(r[3]) * whole.side, turn }));
        }
        Ok(all)
    }

    fn look(&self, picture: &RgbImage, square: Square) -> Result<Option<Hand>> {
        if !square.side.is_finite() || square.side < 10.0 {
            return Ok(None);
        }
        let looks = (square.side as usize).div_ceil(ONE).clamp(1, 8);
        let found = self.look.run(Array::new(vec![1, ONE, ONE, 3], square.cut(picture, ONE, looks, false))?)?;
        let [flat, there, side, world] = &found[..] else { bail!("the model gives other things") };
        if flat.data.len() != POINTS * 3 || world.data.len() != POINTS * 3 || there.data.len() != 1 || side.data.len() != 1 {
            bail!("the model gives other things: {:?}", flat.shape)
        }
        if there.data[0] < 0.5 {
            return Ok(None);
        }
        let (sin, cos) = square.turn.sin_cos();
        Ok(Some(Hand {
            points: std::array::from_fn(|i| square.out([flat.data[i * 3], flat.data[i * 3 + 1]].map(|v| v / ONE as f32))),
            world: std::array::from_fn(|i| {
                let [x, y, z] = [0, 1, 2].map(|k| world.data[i * 3 + k]);
                [x * cos - y * sin, x * sin + y * cos, z]
            }),
            // The model says how sure it is of a right hand.
            left: 1.0 - side.data[0],
        }))
    }
}

/// The middles of the places that the first network looks at, from 0 to 1.
fn places() -> Vec<[f32; 2]> {
    let mut all = Vec::new();
    for (cells, each) in [(24, 2), (12, 6)] {
        for i in 0..cells * cells {
            let middle = [(i % cells) as f32 + 0.5, (i / cells) as f32 + 0.5].map(|v| v / cells as f32);
            all.extend(std::iter::repeat_n(middle, each));
        }
    }
    all
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_place_has_a_middle() {
        let all = places();
        assert_eq!((all.len(), all[0], all[2015]), (2016, [0.5 / 24.0; 2], [11.5 / 12.0; 2]));
    }

    #[test]
    fn the_square_around_a_hand_stands_with_it() {
        // Fingers to the right in the picture.
        let mut points = [[0.0; 2]; POINTS];
        for (i, p) in points.iter_mut().enumerate().skip(1) {
            *p = [((i - 1) % 4 + 1) as f32 * 20.0, ((i - 1) / 4) as f32 * 10.0 - 20.0];
        }
        let s = Hand { points, world: [[0.0; 3]; POINTS], left: 1.0 }.square();
        assert!((s.turn - std::f32::consts::FRAC_PI_2).abs() < 0.1, "{}", s.turn);
        let top = s.out([0.5, 0.0]);
        assert!(top[0] > 60.0 && top[1].abs() < 20.0, "{top:?}");
    }
}
