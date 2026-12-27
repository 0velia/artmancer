//! Draws the body on the processor: triangles, a lamp with its shadow, and darker folds.

use super::{Camera, Figure, SIDE, V, WIDE, add, beside, body, cross, dot, mix, mul, sub, unit};
use image::RgbaImage;

/// Which triangle is nearest at every pixel, and how far away.
struct Seen {
    side: usize,
    far: Vec<f32>,
    face: Vec<u32>,
}

const NONE: u32 = u32::MAX;

/// `at`: corners in pixels, and how far each is.
fn nearest(at: &[[f32; 3]], side: usize) -> Seen {
    let faces = body::faces();
    // In bands, one for each thread.
    let bands = std::thread::available_parallelism().map_or(4, |n| n.get()).min(16);
    let high = side.div_ceil(bands);
    let mut seen = Seen { side, far: vec![f32::MAX; side * side], face: vec![NONE; side * side] };
    std::thread::scope(|s| {
        for (n, (far, face)) in seen.far.chunks_mut(high * side).zip(seen.face.chunks_mut(high * side)).enumerate() {
            s.spawn(move || {
                let (top, end) = (n * high, n * high + far.len() / side);
                for (i, f) in faces.iter().enumerate() {
                    let c = f.map(|v| at[v as usize]);
                    let least = |k: usize| c[0][k].min(c[1][k]).min(c[2][k]);
                    let most = |k: usize| c[0][k].max(c[1][k]).max(c[2][k]);
                    let (x0, x1) = ((least(0) - 0.5).ceil().max(0.0) as usize, (most(0) + 0.5).floor().clamp(0.0, side as f32) as usize);
                    let (y0, y1) = ((least(1) - 0.5).ceil().max(top as f32) as usize, (most(1) + 0.5).floor().clamp(0.0, end as f32) as usize);
                    let Some(share) = Share::new(c) else { continue };
                    for y in y0..y1 {
                        for x in x0..x1 {
                            let w = share.at(x as f32 + 0.5, y as f32 + 0.5);
                            if w.iter().all(|v| *v >= 0.0) {
                                let z = w[0] * c[0][2] + w[1] * c[1][2] + w[2] * c[2][2];
                                let here = (y - top) * side + x;
                                if z < far[here] {
                                    (far[here], face[here]) = (z, i as u32);
                                }
                            }
                        }
                    }
                }
            });
        }
    });
    seen
}

/// How much each corner of a triangle counts at a place in it.
struct Share {
    a: [f32; 3],
    b: [f32; 3],
    c: [f32; 3],
    size: f32,
}

impl Share {
    fn new([a, b, c]: [[f32; 3]; 3]) -> Option<Self> {
        let size = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
        (size.abs() > 1e-9).then_some(Self { a, b, c, size })
    }
    fn at(&self, x: f32, y: f32) -> [f32; 3] {
        let part = |p: [f32; 3], q: [f32; 3]| ((q[0] - p[0]) * (y - p[1]) - (q[1] - p[1]) * (x - p[0])) / self.size;
        let (u, v) = (part(self.b, self.c), part(self.c, self.a));
        [u, v, 1.0 - u - v]
    }
}

/// The lamp's own picture: what it sees first is in the light.
pub struct Lamp {
    seen: Seen,
    right: V,
    up: V,
    to: V,
    middle: V,
}

impl Lamp {
    const SIDE: usize = 1024;
    const WIDE: f32 = 2.8;

    pub fn new(b: &body::Body, sun: V) -> Self {
        let to = mul(sun, -1.0);
        let right = unit(beside([1.0, 0.0, 0.1], to));
        let up = cross(right, to);
        let middle = mul(b.at.iter().fold([0.0; 3], |a, p| add(a, *p)), 1.0 / b.at.len() as f32);
        let mut lamp = Self { seen: Seen { side: 0, far: vec![], face: vec![] }, right, up, to, middle };
        let at: Vec<_> = b.at.iter().map(|p| lamp.see(*p)).collect();
        lamp.seen = nearest(&at, Self::SIDE);
        lamp
    }

    fn see(&self, p: V) -> [f32; 3] {
        let q = sub(p, self.middle);
        let (scale, half) = (Self::SIDE as f32 / Self::WIDE, Self::SIDE as f32 / 2.0);
        [half + dot(q, self.right) * scale, half - dot(q, self.up) * scale, dot(q, self.to)]
    }

    /// From 0 to 1, soft at the edges.
    pub fn reaches(&self, p: V) -> f32 {
        let [x, y, z] = self.see(p);
        let mut lit = 0;
        for dy in -2..=2 {
            for dx in -2..=2 {
                let (x, y) = (x + dx as f32 * 1.6, y + dy as f32 * 1.6);
                let inside = x >= 0.0 && y >= 0.0 && (x as usize) < Self::SIDE && (y as usize) < Self::SIDE;
                lit += (!inside || self.seen.far[y as usize * Self::SIDE + x as usize] > z - 0.012) as u32;
            }
        }
        lit as f32 / 25.0
    }

    /// From 0 to 1: how near something is in the lamp's way, within so many metres and around.
    pub fn near(&self, p: V, most: f32) -> f32 {
        let [x, y, z] = self.see(p);
        let mut sum = 0.0;
        for dy in -3..=3 {
            for dx in -3..=3 {
                let (x, y) = (x + dx as f32 * 9.0, y + dy as f32 * 9.0);
                if x >= 0.0 && y >= 0.0 && (x as usize) < Self::SIDE && (y as usize) < Self::SIDE {
                    let far = self.seen.far[y as usize * Self::SIDE + x as usize];
                    if far < f32::MAX {
                        sum += (1.0 - (far - z).max(0.0) / most).max(0.0);
                    }
                }
            }
        }
        sum / 49.0
    }
}

/// How open the surface is to the light from everywhere, by what stands before it nearby.
fn open(seen: &Seen, camera: &Camera, scale: f32, p: V, to: V, (x, y): (usize, usize)) -> f32 {
    let far = seen.far[y * seen.side + x];
    let mut hidden = 0.0;
    // Another start at every pixel, in a pattern, instead of rings that can be seen.
    let start = ((x % 4) * 4 + (y % 4) * 7 % 16) as f32 / 16.0;
    const ROUND: usize = 8;
    for i in 0..ROUND {
        let (s, c) = ((i as f32 + start) / ROUND as f32 * std::f32::consts::TAU).sin_cos();
        let mut most: f32 = 0.0;
        for reach in [0.012, 0.03, 0.065, 0.12] {
            let r = reach * scale / far;
            let (u, v) = (x as f32 + c * r, y as f32 + s * r);
            if u < 0.0 || v < 0.0 || u as usize >= seen.side || v as usize >= seen.side {
                continue;
            }
            let z = seen.far[v as usize * seen.side + u as usize];
            if z == f32::MAX {
                continue;
            }
            let k = SIDE as f32 / seen.side as f32;
            let q = sub(add(camera.eye, sub(camera.at([(u.floor() + 0.5) * k, (v.floor() + 0.5) * k], z), camera.eye)), p);
            let d = dot(q, q).sqrt();
            most = most.max(((dot(q, to) / d.max(1e-5) - 0.12) / 0.88).max(0.0) * (1.0 - d / 0.22).max(0.0));
        }
        hidden += most;
    }
    (1.0 - 1.5 * hidden / ROUND as f32).clamp(0.2, 1.0)
}

/// How far away the body is at every pixel of its picture. Beside it, as far as at the nearest
/// pixel of it: there will be hair and a coat.
pub(crate) fn depths(figure: &Figure) -> Vec<f32> {
    let (camera, b) = (figure.camera(), body::body(figure));
    let at: Vec<[f32; 3]> = b.at.iter().map(|p| camera.see(*p)).map(|([x, y], far)| [x, y, far]).collect();
    let side = SIDE as usize;
    let mut far = nearest(&at, side).far;
    let mut next: std::collections::VecDeque<usize> = (0..far.len()).filter(|i| far[*i] < f32::MAX).collect();
    while let Some(i) = next.pop_front() {
        let (x, y) = (i % side, i / side);
        for (there, j) in [(x > 0, i.wrapping_sub(1)), (x + 1 < side, i + 1), (y > 0, i.wrapping_sub(side)), (y + 1 < side, i + side)] {
            if there && far[j] == f32::MAX {
                far[j] = far[i];
                next.push_back(j);
            }
        }
    }
    far
}

impl Figure {
    /// Grey, on nothing. `fine` takes four looks at each pixel instead of one, and has shadows.
    pub fn draw(&self, fine: bool) -> RgbaImage {
        self.draw_behind(fine, None, &|_| false)
    }

    /// `sun` is the way to the lamp, if it isn't the usual one.
    /// Without the places of which `hidden` says that something is in front of them.
    pub(crate) fn draw_behind(&self, fine: bool, sun: Option<V>, hidden: &(dyn Fn(V) -> bool + Sync)) -> RgbaImage {
        let (camera, b) = (self.camera(), body::body(self));
        let times = if fine { 2 } else { 1 };
        let side = SIDE as usize * times;
        let scale = side as f32 * self.far / WIDE;
        let at: Vec<[f32; 3]> = b
            .at
            .iter()
            .map(|p| {
                let ([x, y], far) = camera.see(*p);
                [x * times as f32, y * times as f32, far]
            })
            .collect();
        let seen = nearest(&at, side);
        // Like a lamp above the viewer's left.
        let own = sun.is_none();
        let sun = sun.unwrap_or_else(|| unit(add(add(mul(camera.right, -0.5), mul(camera.up, 0.9)), mul(camera.to, -0.8))));
        // The light from everywhere comes from above.
        let up = if own { camera.up } else { [0.0, 1.0, 0.0] };
        let lamp = fine.then(|| Lamp::new(&b, sun));
        let light = |x: usize, y: usize| -> Option<f32> {
            let face = seen.face[y * side + x];
            if face == NONE {
                return None;
            }
            let corners = body::faces()[face as usize].map(|v| v as usize);
            let w = Share::new(corners.map(|v| at[v])).map_or([1.0, 0.0, 0.0], |s| s.at(x as f32 + 0.5, y as f32 + 0.5));
            let sum = |of: &dyn Fn(usize) -> V| (0..3).fold([0.0; 3], |a, i| add(a, mul(of(corners[i]), w[i])));
            let (p, to) = (sum(&|v| b.at[v]), unit(sum(&|v| b.to[v])));
            let suit: f32 = (0..3).map(|i| b.suit[corners[i]] * w[i]).sum();
            if hidden(p) {
                return None;
            }
            let tone = if suit < -0.01 { 0.62 } else { mix(1.0, 0.66, ((suit - 0.47) / 0.06).clamp(0.0, 1.0)) };
            let way = unit(sub(p, camera.eye));
            let mut lit = dot(to, sun).max(0.0);
            if let Some(lamp) = lamp.as_ref().filter(|_| lit > 0.0) {
                lit *= mix(0.3, 1.0, lamp.reaches(add(p, mul(to, 0.004))));
            }
            let open = open(&seen, &camera, scale, p, to, (x, y));
            let shine = dot(to, unit(sub(sun, way))).max(0.0).powi(30) * 0.08;
            let v = (0.6 * lit * mix(0.7, 1.0, open) + 0.36 * (0.5 + 0.5 * dot(to, up)) * open + 0.07 * open) * 0.92 + shine;
            Some((v * tone).clamp(0.0, 1.0).powf(0.87))
        };
        let mut img = RgbaImage::new(SIDE, SIDE);
        let rows = 32;
        let next = std::sync::Mutex::new(img.chunks_mut(rows * SIDE as usize * 4).enumerate());
        std::thread::scope(|s| {
            for _ in 0..std::thread::available_parallelism().map_or(4, |n| n.get()) {
                s.spawn(|| {
                    loop {
                        let Some((n, part)) = next.lock().expect("no thread fails").next() else { return };
                        for (i, pixel) in part.chunks_exact_mut(4).enumerate() {
                            let (x, y) = (i % SIDE as usize, n * rows + i / SIDE as usize);
                            let (mut sum, mut solid) = (0.0, 0);
                            for k in 0..times * times {
                                if let Some(v) = light(x * times + k % times, y * times + k / times) {
                                    sum += v;
                                    solid += 1;
                                }
                            }
                            if solid > 0 {
                                let v = (sum / solid as f32 * 255.0) as u8;
                                pixel.copy_from_slice(&[v, v, v, (solid * 255 / (times * times)) as u8]);
                            }
                        }
                    }
                });
            }
        });
        img
    }
}
