//! Finds how people stand, with Google's MediaPipe model "Pose Landmarker" (BlazePose GHUM 3D,
//! Apache 2.0, 31 MB). One network finds the people in the picture, and another one looks at
//! each of them and says where 33 points of the body are.

use std::io::{Cursor, Read};
use std::path::Path;

use candle_core::{bail, Error, Result};
use image::RgbImage;

use crate::face::{Faces, Mien};
use crate::hand::{Hand, Hands};
use crate::layers::Array;
use crate::net::Net;

/// The sides of what the two networks see.
const ALL: usize = 224;
const ONE: usize = 256;
/// The second network gives 6 points more than those of the body.
const POINTS: usize = 39;
const MOST: usize = 6;
/// The sides of the map that says how likely each point is at each place.
const HEAT: usize = 64;

pub struct People {
    find: Net,
    look: Net,
    hands: Option<Hands>,
    faces: Option<Faces>,
}

/// The points are in Google's order: 0 nose, 2 and 5 eyes, 7 and 8 ears, 9 and 10 mouth, 11
/// and 12 shoulders, then elbows, wrists, three fingers each, 23 and 24 hips, knees, ankles,
/// heels, toes. Of two, the person's own left is first.
#[derive(Clone, Debug)]
pub struct Person {
    /// In pixels of the picture.
    pub points: [[f32; 2]; 33],
    /// In metres from the middle of the hips: to the right, down, and away from the viewer.
    pub world: [[f32; 3]; 33],
    /// How sure it is that each can be seen, from 0 to 1.
    pub seen: [f32; 33],
    /// The left and the right hand, if they were looked for and found.
    pub hands: [Option<Hand>; 2],
    /// What the face does, if it was looked for and could be seen.
    pub mien: Option<Mien>,
}

impl Person {
    /// The body in metres, as it stands in the picture: how far right and down each point is
    /// comes from the picture, where the model sees it best, and only the depth from the
    /// model's idea of the whole body. That idea leans the head a little to one side.
    pub fn body(&self) -> [[f32; 3]; 33] {
        // From the shoulders and hips: how many metres a pixel is.
        const TRUNK: [usize; 4] = [11, 12, 23, 24];
        let middle = |f: &dyn Fn(usize) -> f32| TRUNK.iter().map(|i| f(*i)).sum::<f32>() / 4.0;
        let (mut both, mut own) = (0.0, 0.0);
        for k in 0..2 {
            let (p, w) = (middle(&|i| self.points[i][k]), middle(&|i| self.world[i][k]));
            for i in TRUNK {
                both += (self.points[i][k] - p) * (self.world[i][k] - w);
                own += (self.points[i][k] - p).powi(2);
            }
        }
        if both <= 0.0 || own <= 1.0 {
            return self.world;
        }
        std::array::from_fn(|i| [self.points[i][0] * both / own, self.points[i][1] * both / own, self.world[i][2]])
    }
}

impl Person {
    /// How many pixels a metre is, from the trunk or from the longest of the limbs.
    fn metre(&self) -> f32 {
        let p = &self.points;
        let far = |a: usize, b: usize| (p[a][0] - p[b][0]).hypot(p[a][1] - p[b][1]);
        let body = self.body();
        let long = |a: usize, b: usize| (0..3).map(|k| (body[a][k] - body[b][k]).powi(2)).sum::<f32>().sqrt();
        [(11, 12), (23, 24), (11, 23), (12, 24), (11, 13), (12, 14)].iter().map(|(a, b)| far(*a, *b) / long(*a, *b).max(0.05)).fold(0.0, f32::max)
    }

    fn with_face(&self, picture: &RgbImage, faces: &Faces) -> Result<Option<Mien>> {
        let middle = |of: &[usize]| [0, 1].map(|k| of.iter().map(|i| self.points[*i][k]).sum::<f32>() / of.len() as f32);
        let (eyes, mouth) = (middle(&[2, 5]), middle(&[9, 10]));
        let high = (eyes[0] - mouth[0]).hypot(eyes[1] - mouth[1]);
        let side = (0.2 * self.metre()).max(2.2 * high);
        // In fewer pixels than that, an expression is only a guess.
        if side < 40.0 {
            return Ok(None);
        }
        let at = [0, 1].map(|k| (eyes[k] + mouth[k]) / 2.0);
        let turn = (eyes[0] - mouth[0]).atan2(mouth[1] - eyes[1]);
        let Some(face) = faces.near(picture, at, side, turn)? else { return Ok(None) };
        // Seen from the side, half of it is a guess.
        if face.aside().abs() > 0.75 {
            return Ok(None);
        }
        faces.mien(&face).map(Some)
    }

    /// A hand that isn't where the body's model guessed it, like one that comes out behind the
    /// back and holds the other arm. Then the arm goes there.
    fn search_hands(&mut self, picture: &RgbImage, hands: &Hands) -> Result<()> {
        if self.hands.iter().all(Option::is_some) {
            return Ok(());
        }
        let metre = self.metre();
        let far = |a: [f32; 2], b: [f32; 2]| (a[0] - b[0]).hypot(a[1] - b[1]);
        let middle = [0, 1].map(|k| (self.points[23][k] + self.points[24][k]) / 2.0);
        let side = 1.4 * metre;
        if !side.is_finite() || side < 100.0 {
            return Ok(());
        }
        for hand in hands.all(picture, middle, side)? {
            let i = (hand.left < 0.5) as usize;
            let own = |h: &Hand| if i == 0 { h.left } else { 1.0 - h.left };
            // Upper arm and forearm together.
            let reach = 0.62 * metre;
            if self.hands[i].is_some() || own(&hand) < 0.9 || far(self.points[11 + i], hand.points[0]) > reach {
                continue;
            }
            let other = 1 - i;
            if self.hands[other].as_ref().is_some_and(|h| h.is_same(&hand, side)) {
                self.hands[other] = None;
            }
            // The body's model took it for the other hand, whose arm just goes on then.
            if self.hands[other].is_none() && far(self.points[15 + other], hand.points[0]) < 0.12 * metre {
                for k in 0..2 {
                    let on = 0.85 * (self.points[13 + other][k] - self.points[11 + other][k]);
                    let by = self.points[13 + other][k] + on - self.points[15 + other][k];
                    [15, 17, 19, 21].iter().for_each(|j| self.points[j + other][k] += by);
                }
                self.world[15 + other][2] = self.world[13 + other][2];
                [15, 17, 19, 21].iter().for_each(|j| self.seen[j + other] = 0.0);
            }
            for (j, at) in [(15, 0), (17, 17), (19, 5), (21, 4)] {
                self.points[j + i] = hand.points[at];
            }
            self.hands[i] = Some(hand);
        }
        Ok(())
    }

    /// A forearm that nobody can see although it should be before the trunk is behind it. The
    /// model often thinks that it's in front.
    fn tuck(&mut self) {
        let p = &self.points;
        let ends = |of: [usize; 4], k: usize| of.iter().map(|i| p[*i][k]).fold((f32::MAX, f32::MIN), |(a, b), v| (a.min(v), b.max(v)));
        let ((l, r), (t, b)) = (ends([11, 12, 23, 24], 0), ends([11, 12, 23, 24], 1));
        let back = (self.world[23][2] + self.world[24][2]) / 2.0 + 0.16;
        for i in 0..2 {
            let [elbow, wrist] = [p[13 + i], p[15 + i]];
            let half = [0, 1].map(|k| (elbow[k] + wrist[k]) / 2.0);
            let before = |q: [f32; 2]| (l..=r).contains(&q[0]) && (t..=b + 0.3 * (b - t)).contains(&q[1]);
            // If the hand was found, the arm must have gone behind the body on its way.
            let hidden = if self.hands[i].is_some() { self.seen[15 + i] < 0.3 && before(half) } else { self.seen[15 + i] < 0.4 && before(wrist) };
            if hidden {
                self.world[15 + i][2] = self.world[15 + i][2].max(back);
                self.world[13 + i][2] = self.world[13 + i][2].max(back - 0.1);
            }
        }
    }

    fn with_hands(&self, picture: &RgbImage, hands: &Hands) -> Result<[Option<Hand>; 2]> {
        let (p, metre) = (&self.points, self.metre());
        let mut found = [None, None];
        for (i, hand) in found.iter_mut().enumerate() {
            let knuckles = [0, 1].map(|k| (2.0 * p[19 + i][k] + p[17 + i][k]) / 3.0);
            *hand = hands.find(picture, p[15 + i], knuckles, 0.25 * metre, i == 0)?;
        }
        // One hand in front of the other can be taken for both.
        if let [Some(l), Some(r)] = &found {
            let apart = l.points.iter().zip(&r.points).map(|(a, b)| (a[0] - b[0]).hypot(a[1] - b[1])).sum::<f32>() / 21.0;
            if apart < 0.03 * metre {
                let off = |i: usize, h: &Hand| (h.points[0][0] - p[15 + i][0]).hypot(h.points[0][1] - p[15 + i][1]);
                let wrong = if off(0, l) < off(1, r) { 1 } else { 0 };
                found[wrong] = None;
            }
        }
        Ok(found)
    }
}

/// A square in the picture, turned clockwise.
#[derive(Clone, Copy)]
pub(crate) struct Square {
    pub middle: [f32; 2],
    pub side: f32,
    pub turn: f32,
}

impl Square {
    /// From 0 to 1 in the square, to the picture.
    pub fn out(&self, [x, y]: [f32; 2]) -> [f32; 2] {
        let (x, y) = ((x - 0.5) * self.side, (y - 0.5) * self.side);
        let (sin, cos) = self.turn.sin_cos();
        [self.middle[0] + x * cos - y * sin, self.middle[1] + x * sin + y * cos]
    }

    /// What the picture shows there, from 0 to 1. Like Google's runner, it counts pixels from
    /// their corners. `looks`: how many places are taken along each pixel. `on`: whether the
    /// picture's edge goes on outside of it; black otherwise.
    pub fn cut(&self, picture: &RgbImage, side: usize, looks: usize, on: bool) -> Vec<f32> {
        let n = (side * looks) as f32;
        let last = [picture.width() as i64 - 1, picture.height() as i64 - 1];
        let get = |x: i64, y: i64, c: usize| {
            let (nx, ny) = (x.clamp(0, last[0]), y.clamp(0, last[1]));
            if on || (nx, ny) == (x, y) { picture.get_pixel(nx as u32, ny as u32).0[c] as f32 } else { 0.0 }
        };
        let mut data = Vec::with_capacity(side * side * 3);
        for y in 0..side {
            for x in 0..side {
                let mut sum = [0.0; 3];
                for i in 0..looks * looks {
                    let [px, py] = self.out([(x * looks + i % looks) as f32 / n, (y * looks + i / looks) as f32 / n]);
                    let (l, t) = (px.floor(), py.floor());
                    let (fx, fy) = (px - l, py - t);
                    let (l, t) = (l as i64, t as i64);
                    for (c, sum) in sum.iter_mut().enumerate() {
                        *sum += (get(l, t, c) * (1.0 - fx) + get(l + 1, t, c) * fx) * (1.0 - fy) + (get(l, t + 1, c) * (1.0 - fx) + get(l + 1, t + 1, c) * fx) * fy;
                    }
                }
                data.extend(sum.map(|v| v / (looks * looks) as f32 / 255.0));
            }
        }
        data
    }
}

pub(crate) fn sure(v: f32) -> f32 {
    1.0 / (1.0 + (-v.clamp(-100.0, 100.0)).exp())
}

/// The middles of the places that the first network looks at, from 0 to 1.
fn places() -> Vec<[f32; 2]> {
    let mut all = Vec::new();
    for (cells, each) in [(28, 2), (14, 2), (7, 6)] {
        for i in 0..cells * cells {
            let middle = [(i % cells) as f32 + 0.5, (i / cells) as f32 + 0.5].map(|v| v / cells as f32);
            all.extend(std::iter::repeat_n(middle, each));
        }
    }
    all
}

/// How much two boxes share, of what they cover together.
pub(crate) fn shared(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let area = |b: &[f32; 4]| b[2] * b[3];
    let along = |i: usize| ((a[i] + a[i + 2] / 2.0).min(b[i] + b[i + 2] / 2.0) - (a[i] - a[i + 2] / 2.0).max(b[i] - b[i + 2] / 2.0)).max(0.0);
    let both = along(0) * along(1);
    both / (area(a) + area(b) - both).max(1e-9)
}

/// The middle of the likely places around a point, if the map is sure enough.
fn nearer(point: [f32; 2], i: usize, heat: &[f32]) -> [f32; 2] {
    let cell = point.map(|v| (v * HEAT as f32) as i64);
    if cell.iter().any(|c| !(0..HEAT as i64).contains(c)) {
        return point;
    }
    let along = |c: i64| (c - 3).max(0) as usize..(c + 4).min(HEAT as i64) as usize;
    let (mut most, mut all, mut sum) = (0f32, 0.0, [0.0; 2]);
    for y in along(cell[1]) {
        for x in along(cell[0]) {
            let v = sure(heat[(y * HEAT + x) * POINTS + i]);
            most = most.max(v);
            all += v;
            sum = [sum[0] + v * x as f32, sum[1] + v * y as f32];
        }
    }
    if most < 0.5 { point } else { sum.map(|v| v / all / HEAT as f32) }
}

impl People {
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
        Ok(Self { find: net("pose_detector.tflite")?, look: net("pose_landmarks_detector.tflite")?, hands: None, faces: None })
    }

    /// Looks at everyone's hands and faces, too.
    pub fn with(self, hands: Hands, faces: Faces) -> Self {
        Self { hands: Some(hands), faces: Some(faces), ..self }
    }

    /// Everyone in the picture, the largest first.
    pub fn find(&self, picture: &RgbImage) -> Result<Vec<Person>> {
        let mut squares = self.squares(picture, 1, 0.5)?;
        if squares.is_empty() {
            // A second look, smoother and less strict. The other network says whether it's right.
            let looks = (picture.width().max(picture.height()) as usize).div_ceil(ALL).min(16);
            squares = self.squares(picture, looks, 0.2)?;
        }
        let mut all: Vec<Person> = Vec::new();
        for square in squares {
            let Some((first, around)) = self.look(picture, square)? else { continue };
            // Once more, now that it's known where exactly the body is. Google's runner does so
            // from one image of a video to the next.
            let sum = |p: &Person| p.seen[11..29].iter().sum::<f32>();
            let new = match self.look(picture, around)? {
                Some((second, _)) if sum(&second) > sum(&first) => second,
                _ => first,
            };
            // Two squares can show the same person.
            let size = |p: &Person| (0..2).map(|i| p.points.iter().map(|q| q[i]).fold(f32::MIN, f32::max) - p.points.iter().map(|q| q[i]).fold(f32::MAX, f32::min)).fold(0.0, f32::max);
            let same = |old: &Person| {
                let apart: f32 = old.points.iter().zip(&new.points).map(|(a, b)| (a[0] - b[0]).hypot(a[1] - b[1])).sum();
                apart / 33.0 < 0.1 * size(old)
            };
            if !all.iter().any(same) {
                all.push(new);
            }
        }
        if let Some(hands) = &self.hands {
            for p in &mut all {
                p.hands = p.with_hands(picture, hands)?;
                p.search_hands(picture, hands)?;
            }
        }
        all.iter_mut().for_each(Person::tuck);
        if let Some(faces) = &self.faces {
            for p in &mut all {
                p.mien = p.with_face(picture, faces)?;
            }
        }
        Ok(all)
    }

    /// Around each person, turned so that they stand upright in it.
    fn squares(&self, picture: &RgbImage, looks: usize, least: f32) -> Result<Vec<Square>> {
        let (w, h) = (picture.width() as f32, picture.height() as f32);
        let whole = Square { middle: [w / 2.0, h / 2.0], side: w.max(h), turn: 0.0 };
        let see = whole.cut(picture, ALL, looks, false).into_iter().map(|v| v * 2.0 - 1.0).collect();
        let found = self.find.run(Array::new(vec![1, ALL, ALL, 3], see)?)?;
        let places = places();
        let [boxes, scores] = &found[..] else { bail!("the model gives other things") };
        if boxes.data.len() != places.len() * 12 || scores.data.len() != places.len() {
            bail!("the model gives other things: {:?}", boxes.shape)
        }
        let mut good: Vec<(f32, usize)> = scores.data.iter().map(|s| sure(*s)).enumerate().filter(|(_, s)| *s >= least).map(|(i, s)| (s, i)).collect();
        good.sort_by(|a, b| b.0.total_cmp(&a.0));
        // Each with the others that mean the same person: together they know it better.
        let row = |i: usize| -> [f32; 12] { std::array::from_fn(|k| boxes.data[i * 12 + k] / ALL as f32 + if k == 2 || k == 3 { 0.0 } else { places[i][k % 2] }) };
        let frame = |r: &[f32; 12]| [r[0], r[1], r[2], r[3]];
        let mut squares = Vec::new();
        while let Some((_, best)) = good.first().copied() {
            let best = frame(&row(best));
            let (same, rest): (Vec<_>, Vec<_>) = good.into_iter().enumerate().partition(|(n, (_, i))| *n == 0 || shared(&best, &frame(&row(*i))) > 0.5);
            good = rest.into_iter().map(|(_, g)| g).collect();
            let weight: f32 = same.iter().map(|(_, (s, _))| s).sum();
            let mean = same.iter().fold([0.0; 12], |mut m, (_, (s, i))| {
                m.iter_mut().zip(row(*i)).for_each(|(m, v)| *m += v * s / weight);
                m
            });
            // The middle of the hips, and a point on the circle around the whole body, above.
            let (hips, top) = (whole.out([mean[4], mean[5]]), whole.out([mean[6], mean[7]]));
            let (x, y) = (top[0] - hips[0], top[1] - hips[1]);
            squares.push(Square { middle: hips, side: 2.5 * x.hypot(y), turn: x.atan2(-y) });
            if squares.len() == MOST {
                break;
            }
        }
        squares.sort_by(|a, b| b.side.total_cmp(&a.side));
        Ok(squares)
    }

    /// Also the square that this person would have.
    fn look(&self, picture: &RgbImage, square: Square) -> Result<Option<(Person, Square)>> {
        if !square.side.is_finite() || square.side < 8.0 {
            return Ok(None);
        }
        let see = square.cut(picture, ONE, 1, true);
        let found = self.look.run(Array::new(vec![1, ONE, ONE, 3], see)?)?;
        let [flat, there, _, heat, world] = &found[..] else { bail!("the model gives other things") };
        if flat.data.len() != POINTS * 5 || world.data.len() != POINTS * 3 || there.data.len() != 1 || heat.shape != [1, HEAT, HEAT, POINTS] {
            bail!("the model gives other things: {:?}", flat.shape)
        }
        if there.data[0] < 0.5 {
            return Ok(None);
        }
        let (sin, cos) = square.turn.sin_cos();
        // Behind the 33 points are the middle of the hips and the circle around the body.
        let [hips, top] = [33, 34].map(|i| square.out([flat.data[i * 5], flat.data[i * 5 + 1]].map(|v| v / ONE as f32)));
        let (x, y) = (top[0] - hips[0], top[1] - hips[1]);
        let around = Square { middle: hips, side: 2.5 * x.hypot(y), turn: x.atan2(-y) };
        let person = Person {
            points: std::array::from_fn(|i| square.out(nearer([flat.data[i * 5], flat.data[i * 5 + 1]].map(|v| v / ONE as f32), i, &heat.data))),
            world: std::array::from_fn(|i| {
                let [x, y, z] = [0, 1, 2].map(|k| world.data[i * 3 + k]);
                [x * cos - y * sin, x * sin + y * cos, z]
            }),
            seen: std::array::from_fn(|i| sure(flat.data[i * 5 + 3])),
            hands: [None, None],
            mien: None,
        };
        Ok(Some((person, around)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_place_has_a_middle() {
        let all = places();
        assert_eq!(all.len(), 2254);
        assert_eq!((all[0], all[2253]), ([0.5 / 28.0; 2], [6.5 / 7.0; 2]));
    }

    #[test]
    fn a_turned_square_is_cut_upright() {
        // A bright spot to the right of the middle is above it for somebody who leans to the right.
        let mut picture = RgbImage::new(100, 100);
        (0..10).for_each(|y| (0..10).for_each(|x| picture.put_pixel(75 + x, 45 + y, image::Rgb([255; 3]))));
        let square = Square { middle: [50.0, 50.0], side: 100.0, turn: std::f32::consts::FRAC_PI_2 };
        let cut = square.cut(&picture, 20, 2, false);
        assert!(cut[(4 * 20 + 10) * 3] > 0.9 && cut[(10 * 20 + 16) * 3] < 0.1);
    }

    #[test]
    fn the_body_stands_as_in_the_picture() {
        let world: [[f32; 3]; 33] = std::array::from_fn(|i| [(i % 5) as f32 * 0.1, i as f32 * 0.05, 0.02 * i as f32]);
        let mut points = world.map(|[x, y, _]| [x * 200.0 + 70.0, y * 200.0 + 30.0]);
        points[0] = [70.0, 50.0];
        let body = Person { points, world, seen: [1.0; 33], hands: [None, None], mien: None }.body();
        let from = |a: usize, b: usize, k: usize| body[a][k] - body[b][k];
        assert!((from(30, 11, 1) - 0.95).abs() < 1e-3 && (from(0, 5, 1) + 0.15).abs() < 1e-3 && body[9][2] == world[9][2]);
    }
}
