//! Finds the shape of a face, with Google's MediaPipe model "Face Landmarker" (BlazeFace and Face
//! Mesh V2, Apache 2.0, 4 MB). One network finds the faces, and another one looks at each of them
//! and says where 478 points of it are.

use std::io::{Cursor, Read};
use std::path::Path;

use candle_core::{bail, Error, Result};
use image::RgbImage;

use crate::layers::Array;
use crate::net::Net;
use crate::people::{shared, sure, Square};

/// The sides of what the two networks see.
const ALL: usize = 128;
const ONE: usize = 256;
pub const POINTS: usize = 478;

pub struct Faces {
    find: Net,
    look: Net,
}

/// The points are in Google's order, in pixels of the picture.
#[derive(Clone, Debug, PartialEq)]
pub struct Face {
    pub points: Vec<[f32; 2]>,
    /// How far each is away from the viewer, against the middle of the head, in pixels.
    pub deep: Vec<f32>,
}

/// The outline of the face, from the top around.
pub const OVAL: [usize; 36] = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109];
/// The outer corners of the eyes, the one at the left in the picture first.
const EYES: [usize; 2] = [33, 263];

impl Face {
    /// How far the face looks to the side, from -1 to 1. 0 is straight on.
    pub fn aside(&self) -> f32 {
        let p = &self.points;
        let far = |a: usize, b: usize| (p[a][0] - p[b][0]).hypot(p[a][1] - p[b][1]);
        // The tip of the nose between the two sides of the face.
        let (l, r) = (far(1, 234), far(1, 454));
        (l - r) / (l + r).max(1.0)
    }

    fn square(&self) -> Square {
        let [a, b] = EYES.map(|i| self.points[i]);
        let turn = (b[1] - a[1]).atan2(b[0] - a[0]);
        let (sin, cos) = turn.sin_cos();
        let (mut x, mut y) = ((f32::MAX, f32::MIN), (f32::MAX, f32::MIN));
        for [px, py] in &self.points {
            let (u, v) = (px * cos + py * sin, py * cos - px * sin);
            (x, y) = ((x.0.min(u), x.1.max(u)), (y.0.min(v), y.1.max(v)));
        }
        let (u, v) = ((x.0 + x.1) / 2.0, (y.0 + y.1) / 2.0);
        Square { middle: [u * cos - v * sin, u * sin + v * cos], side: 1.5 * (x.1 - x.0).max(y.1 - y.0), turn }
    }
}

impl Faces {
    /// The file as it comes from Google: a zip with the networks.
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
        Ok(Self { find: net("face_detector.tflite")?, look: net("face_landmarks_detector.tflite")? })
    }

    /// The largest face in the picture, if there is one.
    pub fn find(&self, picture: &RgbImage) -> Result<Option<Face>> {
        let Some(square) = self.square(picture)? else { return Ok(None) };
        let Some(first) = self.look(picture, square)? else { return Ok(None) };
        // Once more, now that it's known where exactly the face is.
        Ok(Some(self.look(picture, first.square())?.unwrap_or(first)))
    }

    fn square(&self, picture: &RgbImage) -> Result<Option<Square>> {
        let (w, h) = (picture.width() as f32, picture.height() as f32);
        // A close-up can fill the whole picture, and the network wants to see some room around it.
        for room in [1.0, 1.6] {
            let whole = Square { middle: [w / 2.0, h / 2.0], side: w.max(h) * room, turn: 0.0 };
            let looks = (whole.side as usize).div_ceil(ALL).min(12);
            let see = whole.cut(picture, ALL, looks, false).into_iter().map(|v| v * 2.0 - 1.0).collect();
            let found = self.find.run(Array::new(vec![1, ALL, ALL, 3], see)?)?;
            let [boxes, scores] = &found[..] else { bail!("the model gives other things") };
            let places = places();
            if boxes.data.len() != places.len() * 16 || scores.data.len() != places.len() {
                bail!("the model gives other things: {:?}", boxes.shape)
            }
            let row = |i: usize| -> [f32; 8] { std::array::from_fn(|k| boxes.data[i * 16 + k] / ALL as f32 + if k == 2 || k == 3 { 0.0 } else { places[i][k % 2] }) };
            let good: Vec<(f32, [f32; 8])> = scores.data.iter().map(|s| sure(*s)).enumerate().filter(|(_, s)| *s >= 0.5).map(|(i, s)| (s, row(i))).collect();
            let frame = |r: &[f32; 8]| [r[0], r[1], r[2], r[3]];
            let Some(best) = good.iter().max_by(|a, b| (a.0 * a.1[2] * a.1[3]).total_cmp(&(b.0 * b.1[2] * b.1[3]))) else { continue };
            // Together with the others that mean the same face.
            let same: Vec<_> = good.iter().filter(|g| shared(&frame(&best.1), &frame(&g.1)) > 0.3).collect();
            let weight: f32 = same.iter().map(|g| g.0).sum();
            let r: [f32; 8] = std::array::from_fn(|k| same.iter().map(|g| g.0 * g.1[k]).sum::<f32>() / weight);
            let (a, b) = (whole.out([r[4], r[5]]), whole.out([r[6], r[7]]));
            return Ok(Some(Square { middle: whole.out([r[0], r[1]]), side: 1.5 * r[2].max(r[3]) * whole.side, turn: (b[1] - a[1]).atan2(b[0] - a[0]) }));
        }
        Ok(None)
    }

    fn look(&self, picture: &RgbImage, square: Square) -> Result<Option<Face>> {
        if !square.side.is_finite() || square.side < 16.0 {
            return Ok(None);
        }
        let looks = (square.side as usize).div_ceil(ONE).min(8);
        let found = self.look.run(Array::new(vec![1, ONE, ONE, 3], square.cut(picture, ONE, looks, true))?)?;
        let [points, there, ..] = &found[..] else { bail!("the model gives other things") };
        if points.data.len() != POINTS * 3 || there.data.len() != 1 {
            bail!("the model gives other things: {:?}", points.shape)
        }
        if there.data[0] < 0.5 {
            return Ok(None);
        }
        let each = points.data.chunks_exact(3);
        Ok(Some(Face { points: each.clone().map(|p| square.out([p[0] / ONE as f32, p[1] / ONE as f32])).collect(), deep: each.map(|p| p[2] / ONE as f32 * square.side).collect() }))
    }
}

/// The middles of the places that the first network looks at, from 0 to 1.
fn places() -> Vec<[f32; 2]> {
    let mut all = Vec::new();
    for (cells, each) in [(16, 2), (8, 6)] {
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
        assert_eq!((all.len(), all[0], all[895]), (896, [1.0 / 32.0; 2], [15.0 / 16.0; 2]));
    }

    /// `FACE=face_landmarker.task PICTURE=a.jpg cargo test -p cutout draws_a_face -- --ignored`
    #[test]
    #[ignore = "needs a model"]
    fn draws_a_face() {
        let faces = Faces::open(Path::new(&std::env::var("FACE").unwrap())).unwrap();
        for file in std::env::var("PICTURE").unwrap().split(',') {
            let mut img = image::open(file).unwrap().into_rgb8();
            let start = std::time::Instant::now();
            let Some(face) = faces.find(&img).unwrap() else { println!("{file}: no face"); continue };
            println!("{file}: aside {:.2}, {:?}, eyes {:?} {:?}", face.aside(), start.elapsed(), face.points[33], face.points[263]);
            let size = (img.width() / 500).max(1) as i32;
            for (i, p) in face.points.iter().enumerate() {
                for (dx, dy) in (-size..=size).flat_map(|x| (-size..=size).map(move |y| (x, y))) {
                    let (x, y) = (p[0] as i32 + dx, p[1] as i32 + dy);
                    if x >= 0 && y >= 0 && x < img.width() as i32 && y < img.height() as i32 {
                        img.put_pixel(x as u32, y as u32, image::Rgb(if OVAL.contains(&i) { [255, 60, 60] } else { [80, 255, 80] }));
                    }
                }
            }
            img.save(format!("{file}.face.png")).unwrap();
        }
    }
}
