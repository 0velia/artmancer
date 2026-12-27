//! A new face from the parts of several others. The parts are not only pasted: the whole face is
//! bent, so that a jaw is as wide and a nose as long as where they come from.

use cutout::{Face, OVAL};
use image::{Rgb, RgbImage};

/// What can come from another face. The rest, like the skin and the hair, is the base's.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Part {
    Brows,
    Eyes,
    Nose,
    Lips,
    Jaw,
}

impl Part {
    pub const ALL: [Part; 5] = [Part::Brows, Part::Eyes, Part::Nose, Part::Lips, Part::Jaw];

    pub fn name(self) -> &'static str {
        match self {
            Part::Brows => "Brows",
            Part::Eyes => "Eyes",
            Part::Nose => "Nose",
            Part::Lips => "Lips",
            Part::Jaw => "Jaw",
        }
    }

    /// Its outlines, as points of the face, and how far it reaches beyond them, against the width
    /// of the face.
    fn shapes(self) -> (&'static [&'static [usize]], f32) {
        match self {
            Part::Brows => (&[&[70, 63, 105, 66, 107, 55, 65, 52, 53, 46], &[300, 293, 334, 296, 336, 285, 295, 282, 283, 276]], 0.022),
            Part::Eyes => (&[&[226, 247, 30, 29, 27, 28, 56, 190, 243, 112, 26, 22, 23, 24, 110, 25], &[446, 467, 260, 259, 257, 258, 286, 414, 463, 341, 256, 252, 253, 254, 339, 255]], 0.02),
            Part::Nose => (&[&[168, 417, 465, 412, 399, 420, 429, 358, 327, 326, 2, 97, 98, 129, 209, 198, 174, 188, 245, 193]], 0.02),
            Part::Lips => (&[&[61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]], 0.035),
            Part::Jaw => (&[&[454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 205, 57, 43, 106, 182, 83, 18, 313, 406, 335, 273, 287, 425]], 0.03),
        }
    }

    /// What is laid down first.
    const ORDER: [Part; 5] = [Part::Jaw, Part::Nose, Part::Lips, Part::Eyes, Part::Brows];
}

/// A picture of somebody, and where their face is in it.
pub struct Source {
    pub picture: RgbImage,
    pub face: Face,
}

/// Turns, scales and moves: [a, b, x, y] with x' = a x - b y + x, y' = b x + a y + y.
#[derive(Clone, Copy)]
struct Turn([f32; 4]);

impl Turn {
    fn on(&self, [x, y]: [f32; 2]) -> [f32; 2] {
        let [a, b, dx, dy] = self.0;
        [a * x - b * y + dx, b * x + a * y + dy]
    }

    fn back(&self, [x, y]: [f32; 2]) -> [f32; 2] {
        let [a, b, dx, dy] = self.0;
        let (x, y, all) = (x - dx, y - dy, a * a + b * b);
        [(a * x + b * y) / all, (a * y - b * x) / all]
    }

    /// The one that brings these points as near to those as it can.
    fn between(from: &[[f32; 2]], to: &[[f32; 2]]) -> Self {
        let mean = |p: &[[f32; 2]]| [0, 1].map(|i| p.iter().map(|v| v[i]).sum::<f32>() / p.len() as f32);
        let (f, t) = (mean(from), mean(to));
        let (mut a, mut b, mut all) = (0.0, 0.0, 0.0);
        for (p, q) in from.iter().zip(to) {
            let (p, q) = ([p[0] - f[0], p[1] - f[1]], [q[0] - t[0], q[1] - t[1]]);
            a += p[0] * q[0] + p[1] * q[1];
            b += p[0] * q[1] - p[1] * q[0];
            all += p[0] * p[0] + p[1] * p[1];
        }
        let (a, b) = (a / all.max(1e-6), b / all.max(1e-6));
        Turn([a, b, t[0] - a * f[0] + b * f[1], t[1] - b * f[0] - a * f[1]])
    }
}

/// Where a bent picture shows each place, known at every few pixels.
struct Field {
    wide: usize,
    by: Vec<[f32; 2]>,
}

const CELL: usize = 8;

impl Field {
    /// `points`: places, and how far away the picture is to be read there.
    fn new([w, h]: [usize; 2], points: &[([f32; 2], [f32; 2])], reach: f32) -> Self {
        let (wide, high) = (w / CELL + 2, h / CELL + 2);
        let mut by = vec![[0.0; 2]; wide * high];
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
        std::thread::scope(|s| {
            for (n, part) in by.chunks_mut(wide * high.div_ceil(threads)).enumerate() {
                let first = n * high.div_ceil(threads);
                s.spawn(move || {
                    for (i, out) in part.iter_mut().enumerate() {
                        let at = [(i % wide * CELL) as f32, ((first + i / wide) * CELL) as f32];
                        let (mut sum, mut all) = ([0.0; 2], 1e-9);
                        for (p, d) in points {
                            let far = ((p[0] - at[0]).powi(2) + (p[1] - at[1]).powi(2)) / (reach * reach);
                            let k = (-far).exp() + 1e-4 / (1.0 + far * far);
                            (sum[0], sum[1], all) = (sum[0] + d[0] * k, sum[1] + d[1] * k, all + k);
                        }
                        *out = [sum[0] / all, sum[1] / all];
                    }
                });
            }
        });
        Self { wide, by }
    }

    fn at(&self, x: usize, y: usize) -> [f32; 2] {
        let (i, j) = (x / CELL, y / CELL);
        let (u, v) = ((x % CELL) as f32 / CELL as f32, (y % CELL) as f32 / CELL as f32);
        let of = |i: usize, j: usize| self.by[j * self.wide + i];
        [0, 1].map(|c| (of(i, j)[c] * (1.0 - u) + of(i + 1, j)[c] * u) * (1.0 - v) + (of(i, j + 1)[c] * (1.0 - u) + of(i + 1, j + 1)[c] * u) * v)
    }
}

/// The mean of all that is near, three times over: close to a round brush.
fn blurred(v: &[f32], w: usize, h: usize, far: f32) -> Vec<f32> {
    let far = (far.round() as usize).max(1);
    (0..3).fold(v.to_vec(), |v, _| {
        let line = |get: &dyn Fn(usize) -> f32, n: usize, put: &mut dyn FnMut(usize, f32)| {
            let mut sums = vec![0f64; n + 1];
            (0..n).for_each(|i| sums[i + 1] = sums[i] + get(i) as f64);
            (0..n).for_each(|i| {
                let (a, b) = (i.saturating_sub(far), (i + far + 1).min(n));
                put(i, ((sums[b] - sums[a]) / (b - a) as f64) as f32)
            });
        };
        let (mut across, mut out) = (vec![0.0; v.len()], vec![0.0; v.len()]);
        (0..h).for_each(|y| line(&|x| v[y * w + x], w, &mut |x, m| across[y * w + x] = m));
        (0..w).for_each(|x| line(&|y| across[y * w + x], h, &mut |y, m| out[y * w + x] = m));
        out
    })
}

/// How much each place belongs to a part of a face with these points, from 0 to 1.
fn mask(part: Part, points: &[[f32; 2]], size: [usize; 2], wide: f32) -> Vec<f32> {
    let (shapes, room) = part.shapes();
    filled(shapes, points, size, room * wide, wide * if part == Part::Jaw { 0.03 } else { 0.014 })
}

/// Soft shapes, made wider by `room`, or smaller if it is below zero.
fn filled(shapes: &[&[usize]], points: &[[f32; 2]], [w, h]: [usize; 2], room: f32, soft: f32) -> Vec<f32> {
    let mut on = vec![0.0; w * h];
    for shape in shapes {
        let all: Vec<[f32; 2]> = shape.iter().map(|i| points[*i]).collect();
        let edges = || all.iter().zip(all.iter().cycle().skip(1));
        let ends = |c: usize| all.iter().fold((f32::MAX, f32::MIN), |(a, b), p| (a.min(p[c]), b.max(p[c])));
        let ((x0, x1), (y0, y1)) = (ends(0), ends(1));
        let far = room.abs();
        let within = |v: f32, most: usize| v.clamp(0.0, most as f32) as usize;
        for y in within(y0 - far, h)..within(y1 + far + 1.0, h) {
            for x in within(x0 - far, w)..within(x1 + far + 1.0, w) {
                let p = [x as f32 + 0.5, y as f32 + 0.5];
                let inside = edges().filter(|(a, b)| (a[1] > p[1]) != (b[1] > p[1]) && p[0] < (b[0] - a[0]) * (p[1] - a[1]) / (b[1] - a[1]) + a[0]).count() % 2 == 1;
                let near = || {
                    edges().any(|(a, b)| {
                        let (d, q) = ([b[0] - a[0], b[1] - a[1]], [p[0] - a[0], p[1] - a[1]]);
                        let t = ((q[0] * d[0] + q[1] * d[1]) / (d[0] * d[0] + d[1] * d[1]).max(1e-6)).clamp(0.0, 1.0);
                        (q[0] - t * d[0]).hypot(q[1] - t * d[1]) < far
                    })
                };
                if if room < 0.0 { inside && !near() } else { inside || near() } {
                    on[y * w + x] = 1.0;
                }
            }
        }
    }
    blurred(&on, w, h, soft)
}

/// The place in a picture that lies between pixels. Outside of it, its edge soon turns into plain
/// grey.
fn seen(img: &RgbImage, [x, y]: [f32; 2]) -> [f32; 3] {
    let (w, h) = (img.width() as i64 - 1, img.height() as i64 - 1);
    let (x, y) = (x - 0.5, y - 0.5);
    let (i, j) = (x.floor(), y.floor());
    let (u, v) = (x - i, y - j);
    let of = |i: i64, j: i64| img.get_pixel(i.clamp(0, w) as u32, j.clamp(0, h) as u32).0;
    let (i, j) = (i as i64, j as i64);
    let (a, b, c, d) = (of(i, j), of(i + 1, j), of(i, j + 1), of(i + 1, j + 1));
    let far = (-x).max(x - w as f32).max((-y).max(y - h as f32)).max(0.0) / (w as f32 * 0.05).max(1.0);
    let grey = soft(far);
    [0, 1, 2].map(|k| ((a[k] as f32 * (1.0 - u) + b[k] as f32 * u) * (1.0 - v) + (c[k] as f32 * (1.0 - u) + d[k] as f32 * u) * v) * (1.0 - grey) + PLAIN * grey)
}

const PLAIN: f32 = 200.0;

/// From 0 to 1, without a corner at either end.
fn soft(v: f32) -> f32 {
    let v = v.clamp(0.0, 1.0);
    v * v * (3.0 - 2.0 * v)
}

/// The base's face upright in the middle of an image of this size, with hair and shoulders.
fn upright(face: &Face, [w, h]: [usize; 2]) -> Turn {
    let p = &face.points;
    let (top, chin) = (p[10], p[152]);
    let eyes = [p[263][0] - p[33][0], p[263][1] - p[33][1]];
    let long = eyes[0].hypot(eyes[1]).max(1e-3);
    let high = (chin[0] - top[0]).hypot(chin[1] - top[1]).max(1.0);
    let k = 0.47 * h as f32 / high;
    let (a, b) = (k * eyes[0] / long, -k * eyes[1] / long);
    let middle = [(top[0] + chin[0]) / 2.0, (top[1] + chin[1]) / 2.0];
    Turn([a, b, w as f32 / 2.0 - a * middle[0] + b * middle[1], h as f32 * 0.5 - b * middle[0] - a * middle[1]])
}

/// The new face. `parts`: which one of the sources each comes from. The first one is the base,
/// unless `base` says otherwise.
pub fn mixed(all: &[&Source], base: usize, parts: &[(Part, usize)], size: [u32; 2]) -> RgbImage {
    let [w, h] = size.map(|v| v as usize);
    let first = upright(&all[base].face, [w, h]);
    let own: Vec<[f32; 2]> = all[base].face.points.iter().map(|p| first.on(*p)).collect();
    let wide = (own[454][0] - own[234][0]).abs().max(8.0);
    // Everybody as large as the base, at the same place.
    let turns: Vec<Turn> = all.iter().enumerate().map(|(i, s)| if i == base { first } else { Turn::between(&s.face.points, &own) }).collect();
    let faces: Vec<Vec<[f32; 2]>> = all.iter().zip(&turns).map(|(s, t)| s.face.points.iter().map(|p| t.on(*p)).collect()).collect();
    let from = |part: Part| parts.iter().find(|p| p.0 == part).map_or(base, |p| p.1).min(all.len() - 1);
    let taken: Vec<(Part, usize)> = Part::ORDER.into_iter().map(|p| (p, from(p))).filter(|p| p.1 != base).collect();

    // Where the points of the new face are.
    let mut new = own.clone();
    for (part, i) in &taken {
        let mask = mask(*part, &own, [w, h], wide);
        for (n, p) in new.iter_mut().enumerate() {
            let at = own[n].map(|v| v.max(0.0) as usize);
            // The outline of the jaw is at the edge of its mask, and still all of it.
            let k = (mask.get(at[1].min(h - 1) * w + at[0].min(w - 1)).copied().unwrap_or(0.0) * 1.6).min(1.0);
            *p = [0, 1].map(|c| p[c] + k * (faces[*i][n][c] - p[c]));
        }
    }
    // Far around the head nothing moves.
    let middle = [(own[10][0] + own[152][0]) / 2.0, (own[10][1] + own[152][1]) / 2.0];
    let still: Vec<[f32; 2]> = OVAL.iter().flat_map(|i| [1.75, 2.3].map(|k| [0, 1].map(|c| middle[c] + k * (own[*i][c] - middle[c])))).collect();
    let read = |i: usize| -> Vec<[f32; 3]> {
        // Made smaller first where the picture is much larger than the new one.
        let k = turns[i].0[0].hypot(turns[i].0[1]);
        let source = &all[i].picture;
        let (small, scale) = if k < 0.7 {
            let side = |v: u32| ((v as f32 * k).round() as u32).max(1);
            (Some(image::imageops::resize(source, side(source.width()), side(source.height()), image::imageops::FilterType::Triangle)), k)
        } else {
            (None, 1.0)
        };
        let picture = small.as_ref().unwrap_or(source);
        let points: Vec<_> = new.iter().zip(&faces[i]).map(|(n, f)| (*n, [f[0] - n[0], f[1] - n[1]])).chain(still.iter().map(|p| (*p, [0.0; 2]))).collect();
        let field = Field::new([w, h], &points, wide * 0.045);
        (0..w * h)
            .map(|n| {
                let (x, y) = (n % w, n / w);
                let d = field.at(x, y);
                let p = turns[i].back([x as f32 + 0.5 + d[0], y as f32 + 0.5 + d[1]]);
                seen(picture, p.map(|v| v * scale))
            })
            .collect()
    };
    let mut out = read(base);
    let skin = filled(&[&OVAL], &new, [w, h], wide * -0.025, wide * 0.012);
    let mut done: Vec<(usize, Vec<[f32; 3]>)> = Vec::new();
    for (part, i) in &taken {
        if !done.iter().any(|d| d.0 == *i) {
            done.push((*i, read(*i)));
        }
        let picture = &done.iter().find(|d| d.0 == *i).expect("just read").1;
        // Beyond the outline is what the base has there. It was bent to fit.
        let mask: Vec<f32> = mask(*part, &new, [w, h], wide).iter().zip(&skin).map(|(m, s)| m * s).collect();
        // The skin around it says how much lighter or redder the base's light is. That goes on
        // into the part, so that no edge shows.
        // Lips and a shadow of a beard around them say nothing about the light.
        let mouth = if *part == Part::Jaw { filled(Part::Lips.shapes().0, &new, [w, h], wide * 0.1, wide * 0.02) } else { vec![0.0; w * h] };
        let ring: Vec<f32> = mask.iter().zip(&skin).zip(&mouth).map(|((m, s), l)| if (0.02..0.6).contains(m) && *s > 0.9 { m * (1.0 - m) * (1.0 - l) } else { 0.0 }).collect();
        let far = wide * 0.09;
        let sum = blurred(&ring, w, h, far);
        let light: Vec<Vec<f32>> = (0..3)
            .map(|c| {
                let of = |v: &[[f32; 3]]| blurred(&ring.iter().zip(v).map(|(r, v)| r * (v[c] + 4.0)).collect::<Vec<_>>(), w, h, far);
                let whole = |v: &[[f32; 3]]| ring.iter().zip(v).map(|(r, v)| (r * (v[c] + 4.0)) as f64).sum::<f64>();
                // Too far from the skin around it, the mean of all of it counts.
                let mean = ((whole(&out) / whole(picture).max(1e-3)) as f32).clamp(0.5, 2.0);
                of(&out).iter().zip(of(picture)).zip(&sum).map(|((a, b), s)| {
                    // One side of a face can be a little darker, but not much.
                    let near = (a / b.max(1e-6)).clamp(mean * 0.85, mean * 1.18);
                    mean + (near - mean) * soft(s / 0.03)
                }).collect()
            })
            .collect();
        for (n, o) in out.iter_mut().enumerate().filter(|(n, _)| mask[*n] > 0.0) {
            *o = [0, 1, 2].map(|c| o[c] + mask[n] * (picture[n][c] * light[c][n] - o[c]));
        }
    }
    RgbImage::from_fn(w as u32, h as u32, |x, y| Rgb(out[y as usize * w + x as usize].map(|v| v.round().clamp(0.0, 255.0) as u8)))
}

/// A part of a face cut out as a small picture, for a button.
pub fn piece(source: &Source, part: Option<Part>, size: [u32; 2]) -> RgbImage {
    match part {
        Some(part) => cut(source, &part.shapes().0.concat(), 1.25, size),
        None => cut(source, &OVAL, 1.7, size),
    }
}

/// The head upright, with all of its hair.
pub fn headshot(source: &Source, size: [u32; 2]) -> RgbImage {
    cut(source, &OVAL, 2.3, size)
}

fn cut(source: &Source, within: &[usize], room: f32, size: [u32; 2]) -> RgbImage {
    let turn = upright(&source.face, [1000, 1000]);
    let p: Vec<[f32; 2]> = source.face.points.iter().map(|p| turn.on(*p)).collect();
    let ends = |c: usize| within.iter().fold((f32::MAX, f32::MIN), |(a, b), i| (a.min(p[*i][c]), b.max(p[*i][c])));
    let ((x0, x1), (y0, y1)) = (ends(0), ends(1));
    // As much as the button shows, whatever its shape is.
    let k = ((x1 - x0) * room / size[0] as f32).max((y1 - y0) * room / size[1] as f32);
    let small = 1.0 / turn.0[0].hypot(turn.0[1]) * k;
    let looks = (small.ceil() as u32).clamp(1, 6);
    RgbImage::from_fn(size[0], size[1], |x, y| {
        let mut sum = [0.0; 3];
        for i in 0..looks * looks {
            let at = |v: u32, n: u32, all: u32, middle: f32| middle + ((v as f32 + (n as f32 + 0.5) / looks as f32) - all as f32 / 2.0) * k;
            let q = turn.back([at(x, i % looks, size[0], (x0 + x1) / 2.0), at(y, i / looks, size[1], (y0 + y1) / 2.0)]);
            let v = seen(&source.picture, q);
            (0..3).for_each(|c| sum[c] += v[c]);
        }
        Rgb(sum.map(|v| (v / (looks * looks) as f32).round().clamp(0.0, 255.0) as u8))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_turn_goes_there_and_back() {
        let from = [[1.0, 2.0], [5.0, 2.0], [3.0, 7.0]];
        let t = Turn([0.6, 0.8, 10.0, -4.0]);
        let to = from.map(|p| t.on(p));
        let found = Turn::between(&from, &to);
        assert!(found.0.iter().zip(&t.0).all(|(a, b)| (a - b).abs() < 1e-4));
        assert!(from.iter().zip(&to).all(|(p, q)| found.back(*q).iter().zip(p).all(|(a, b)| (a - b).abs() < 1e-4)));
    }

    /// `FACE=face_landmarker.task PICTURE=a.jpg,b.jpg cargo test -p app mixes_two -- --ignored`
    #[test]
    #[ignore = "needs a model"]
    fn mixes_two() {
        let faces = cutout::Faces::open(std::path::Path::new(&std::env::var("FACE").unwrap())).unwrap();
        let all: Vec<Source> = std::env::var("PICTURE").unwrap().split(',').map(|f| {
            let picture = image::open(f).unwrap().into_rgb8();
            let face = faces.find(&picture).unwrap().expect("a face");
            Source { picture, face }
        }).collect();
        let all: Vec<&Source> = all.iter().collect();
        let size = [624, 912];
        let mut sets = vec![(0, vec![]), (1, vec![])];
        sets.extend(Part::ALL.map(|p| (0, vec![(p, 1)])));
        sets.push((0, Part::ALL.map(|p| (p, 1)).to_vec()));
        sets.push((0, vec![(Part::Nose, 1), (Part::Lips, 1)]));
        sets.push((0, vec![(Part::Eyes, 1), (Part::Jaw, 1)]));
        let mut sheet = RgbImage::new(size[0] * 5, size[1] * 2);
        for (i, (base, parts)) in sets.iter().enumerate() {
            let start = std::time::Instant::now();
            let img = mixed(&all, *base, parts, size);
            println!("{parts:?} {:?}", start.elapsed());
            image::imageops::overlay(&mut sheet, &img, (i as i64 % 5) * size[0] as i64, (i as i64 / 5) * size[1] as i64);
        }
        sheet.save("/tmp/mix.png").unwrap();
    }
}
