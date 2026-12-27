//! A mannequin with joints. A pose is made of directions, so that no bone changes its length.
//! It's drawn from rounded shapes that melt into each other (signed distances).

use image::{Rgba, RgbaImage};
use serde::{Deserialize, Serialize};

type V = [f32; 3];

/// The sides of the picture, in pixels.
pub const SIDE: u32 = 1024;
/// How far away the viewer is, and how much of the world fits in the picture there, in metres.
const FAR: f32 = 5.0;
const WIDE: f32 = 2.8;
/// The middle of the picture.
const MIDDLE: V = [0.0, 0.95, 0.0];

fn add(a: V, b: V) -> V {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn sub(a: V, b: V) -> V {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn mul(a: V, k: f32) -> V {
    a.map(|v| v * k)
}
fn dot(a: V, b: V) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn len(a: V) -> f32 {
    dot(a, a).sqrt()
}
fn unit(a: V) -> V {
    let l = len(a);
    if l > 1e-6 { mul(a, 1.0 / l) } else { [0.0, 1.0, 0.0] }
}
fn cross(a: V, b: V) -> V {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
/// What is left of it at a right angle to `n`.
fn beside(a: V, n: V) -> V {
    sub(a, mul(n, dot(a, n)))
}
fn mix(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

/// Turns `v` the way that brings `from` to `to`.
fn carry(v: V, from: V, to: V) -> V {
    let (axis, cos) = (cross(from, to), dot(from, to));
    if cos < -0.9999 {
        return mul(v, -1.0);
    }
    add(add(mul(v, cos), cross(axis, v)), mul(axis, dot(axis, v) / (1.0 + cos)))
}

/// All directions, with the viewer at +z. Of two, the left one is first: the figure's own left.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Pose {
    /// Where the middle of the hips is.
    pub hips: V,
    /// Where the hips and the chest face.
    pub hips_to: V,
    pub chest_to: V,
    /// From the hips up to the neck.
    pub back: V,
    pub head: V,
    /// Where the face looks.
    pub face: V,
    /// Upper and lower part.
    pub arms: [[V; 2]; 2],
    pub legs: [[V; 2]; 2],
    pub feet: [V; 2],
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Figure {
    pub pose: Pose,
    /// Who it stands for, from 0 to 1: a man or a woman, slim or heavy, a child or grown up.
    pub shape: f32,
    pub build: f32,
    pub age: f32,
    /// Turned around, and seen from above, in degrees.
    pub around: f32,
    pub above: f32,
}

/// What can be pulled. The number is the side.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Joint {
    Hips,
    Neck,
    Head,
    Face,
    Shoulder(usize),
    Elbow(usize),
    Hand(usize),
    Knee(usize),
    Foot(usize),
    Toes(usize),
}

impl Joint {
    pub const ALL: [Joint; 16] = [
        Joint::Face,
        Joint::Hand(0),
        Joint::Hand(1),
        Joint::Foot(0),
        Joint::Foot(1),
        Joint::Toes(0),
        Joint::Toes(1),
        Joint::Elbow(0),
        Joint::Elbow(1),
        Joint::Knee(0),
        Joint::Knee(1),
        Joint::Head,
        Joint::Shoulder(0),
        Joint::Shoulder(1),
        Joint::Neck,
        Joint::Hips,
    ];

    pub fn hint(self) -> &'static str {
        match self {
            Joint::Hips => "Hips: the feet stay where they are",
            Joint::Neck => "Bend the back",
            Joint::Head => "Tilt the head",
            Joint::Face => "Where the face looks",
            Joint::Shoulder(_) => "Turn the chest",
            Joint::Elbow(_) => "Elbow",
            Joint::Hand(_) => "Hand: the arm follows",
            Joint::Knee(_) => "Knee",
            Joint::Foot(_) => "Foot: the leg follows",
            Joint::Toes(_) => "Where the foot points",
        }
    }
}

/// The lengths of a body.
struct Bones {
    back: f32,
    neck: f32,
    head: f32,
    shoulders: f32,
    hips: f32,
    arm: [f32; 2],
    leg: [f32; 2],
    foot: f32,
    /// How thick everything is, against the usual.
    thick: f32,
}

/// Where the joints are in the world.
struct Points {
    hips: V,
    neck: V,
    head: V,
    face: V,
    shoulders: [V; 2],
    elbows: [V; 2],
    hands: [V; 2],
    hip: [V; 2],
    knees: [V; 2],
    feet: [V; 2],
    toes: [V; 2],
}

struct Camera {
    eye: V,
    to: V,
    right: V,
    up: V,
}

impl Camera {
    /// In pixels of the picture, and how far it is.
    fn see(&self, p: V) -> ([f32; 2], f32) {
        let q = sub(p, self.eye);
        let far = dot(q, self.to).max(0.1);
        let scale = SIDE as f32 * FAR / WIDE / far;
        let half = SIDE as f32 / 2.0;
        ([half + dot(q, self.right) * scale, half - dot(q, self.up) * scale], far)
    }

    /// The place in the world under a pixel, at this distance.
    fn at(&self, [x, y]: [f32; 2], far: f32) -> V {
        let half = SIDE as f32 / 2.0;
        let scale = WIDE / FAR / SIDE as f32 * far;
        add(self.eye, add(mul(self.to, far), add(mul(self.right, (x - half) * scale), mul(self.up, (half - y) * scale))))
    }
}

/// A capsule with two ends of different size. `melt`: how softly it joins the others.
struct Piece {
    a: V,
    b: V,
    ra: f32,
    rb: f32,
    melt: f32,
    /// Joints and the eyes are a little darker.
    tone: f32,
}

impl Piece {
    fn far(&self, p: V) -> f32 {
        let (along, to) = (sub(self.b, self.a), sub(p, self.a));
        let h = (dot(to, along) / dot(along, along).max(1e-6)).clamp(0.0, 1.0);
        len(sub(to, mul(along, h))) - (self.ra + (self.rb - self.ra) * h)
    }
}

fn far(pieces: &[&Piece], p: V) -> f32 {
    pieces.iter().fold(9.0, |r, c| {
        let d = c.far(p);
        let h = (0.5 + 0.5 * (d - r) / c.melt).clamp(0.0, 1.0);
        d + (r - d) * h - c.melt * h * (1.0 - h)
    })
}

impl Figure {
    pub fn new(pose: Pose) -> Self {
        Self { pose, shape: 0.4, build: 0.4, age: 1.0, around: 20.0, above: 0.0 }
    }

    fn bones(&self) -> Bones {
        let (body, limb) = (mix(0.58, 1.0, self.age), mix(0.48, 1.0, self.age));
        let wide = mix(0.94, 1.12, self.build);
        Bones {
            back: 0.5 * body,
            neck: 0.13 * mix(0.8, 1.0, self.age),
            // A child's head is nearly as large.
            head: mix(0.92, 1.0, self.age),
            shoulders: mix(0.195, 0.165, self.shape) * body * wide,
            hips: mix(0.088, 0.102, self.shape) * body * wide,
            arm: [0.28 * limb, 0.25 * limb],
            leg: [0.43 * limb, 0.42 * limb],
            foot: 0.17 * limb,
            thick: mix(0.8, 1.3, self.build) * mix(0.72, 1.0, self.age),
        }
    }

    fn points(&self) -> Points {
        let (p, b) = (&self.pose, self.bones());
        let up = p.back;
        let left = unit(cross(up, p.chest_to));
        let neck = add(p.hips, mul(up, b.back));
        let head = add(neck, mul(p.head, b.neck));
        let sides = [1.0, -1.0];
        let high = add(p.hips, mul(up, b.back * 0.86));
        let shoulders = sides.map(|s| add(high, mul(left, s * b.shoulders)));
        let low = unit(cross(up, p.hips_to));
        let hip = sides.map(|s| add(add(p.hips, mul(up, -0.04)), mul(low, s * b.hips)));
        let on = |from: [V; 2], all: &[[V; 2]; 2], part: usize, long: f32| [0, 1].map(|i| add(from[i], mul(all[i][part], long)));
        let elbows = on(shoulders, &p.arms, 0, b.arm[0]);
        let hands = on(elbows, &p.arms, 1, b.arm[1]);
        let knees = on(hip, &p.legs, 0, b.leg[0]);
        let feet = on(knees, &p.legs, 1, b.leg[1]);
        let toes = [0, 1].map(|i| add(add(feet[i], mul(p.legs[i][1], 0.05)), mul(p.feet[i], b.foot)));
        let face = add(add(head, mul(p.head, 0.01)), mul(self.gaze(), 0.12 * b.head));
        Points { hips: p.hips, neck, head, face, shoulders, elbows, hands, hip, knees, feet, toes }
    }

    /// Where the face looks, at a right angle to the head.
    fn gaze(&self) -> V {
        let across = beside(self.pose.face, self.pose.head);
        if len(across) > 0.05 { unit(across) } else { unit(beside(self.pose.chest_to, self.pose.head)) }
    }

    fn camera(&self) -> Camera {
        // Turning the figure to its left takes the viewer to its right.
        let (a, h) = (-self.around.to_radians(), self.above.to_radians());
        let from = [a.sin() * h.cos(), h.sin(), a.cos() * h.cos()];
        let to = mul(from, -1.0);
        let right = [a.cos(), 0.0, -a.sin()];
        Camera { eye: add(MIDDLE, mul(from, FAR)), to, right, up: cross(right, to) }
    }

    fn place(&self, j: Joint) -> V {
        let p = self.points();
        match j {
            Joint::Hips => p.hips,
            Joint::Neck => p.neck,
            Joint::Head => add(p.head, mul(self.pose.head, 0.1 * self.bones().head)),
            Joint::Face => p.face,
            Joint::Shoulder(i) => p.shoulders[i],
            Joint::Elbow(i) => p.elbows[i],
            Joint::Hand(i) => p.hands[i],
            Joint::Knee(i) => p.knees[i],
            Joint::Foot(i) => p.feet[i],
            Joint::Toes(i) => p.toes[i],
        }
    }

    /// Where a joint is, in pixels of the picture.
    pub fn joint(&self, j: Joint) -> [f32; 2] {
        self.camera().see(self.place(j)).0
    }

    /// Brings a joint to this pixel, as far as the body allows.
    pub fn pull(&mut self, j: Joint, to: [f32; 2]) {
        let camera = self.camera();
        let b = self.bones();
        let p = self.points();
        let far = camera.see(self.place(j)).1;
        let target = camera.at(to, far);
        // The way from `from` to the pixel for something of this length. What is too short to
        // reach it points towards the viewer or away, as it did before.
        let aim = |from: V, long: f32, old: V| {
            let mut far = far;
            let mut way = old;
            for _ in 0..4 {
                let flat = beside(sub(camera.at(to, far), from), camera.to);
                let r = len(flat);
                let deep = (long * long - r * r).max(0.0).sqrt() * if dot(old, camera.to) > 0.02 { 1.0 } else { -1.0 };
                way = unit(add(flat, mul(camera.to, deep)));
                far = camera.see(add(from, mul(way, long))).1;
            }
            way
        };
        let gaze = self.gaze();
        let pose = &mut self.pose;
        match j {
            Joint::Hips => {
                let limit = |v: f32, m: f32| v.clamp(m - 0.6, m + 0.6);
                pose.hips = [limit(target[0], 0.0), limit(target[1], 0.75), limit(target[2], 0.0)];
                let now = self.points();
                for i in 0..2 {
                    self.pose.legs[i] = bend(now.hip[i], p.feet[i], b.leg, self.pose.legs[i][0], self.pose.hips_to);
                }
            }
            Joint::Neck => {
                let new = aim(p.hips, b.back, pose.back);
                let old = std::mem::replace(&mut pose.back, new);
                for v in [&mut pose.chest_to, &mut pose.head, &mut pose.face].into_iter().chain(pose.arms.iter_mut().flatten()) {
                    *v = unit(carry(*v, old, new));
                }
            }
            Joint::Head => {
                let new = aim(p.neck, b.neck + 0.1 * b.head, pose.head);
                let old = std::mem::replace(&mut pose.head, new);
                pose.face = unit(carry(pose.face, old, new));
            }
            Joint::Face => {
                // It nods, too.
                pose.face = aim(add(p.head, mul(pose.head, 0.01)), 0.12 * b.head, gaze);
                let nod = beside(pose.head, pose.face);
                if len(nod) > 0.05 {
                    pose.head = unit(nod);
                }
            }
            Joint::Shoulder(i) => {
                let side = if i == 0 { 1.0 } else { -1.0 };
                let middle = mul(add(p.shoulders[0], p.shoulders[1]), 0.5);
                let old = unit(sub(p.shoulders[i], middle));
                let new = unit(beside(aim(middle, b.shoulders, old), pose.back));
                let to = unit(cross(mul(new, side), pose.back));
                let before = std::mem::replace(&mut pose.chest_to, to);
                for v in [&mut pose.head, &mut pose.face].into_iter().chain(pose.arms.iter_mut().flatten()) {
                    *v = unit(carry(*v, unit(beside(before, pose.back)), to));
                }
            }
            Joint::Elbow(i) => pose.arms[i][0] = aim(p.shoulders[i], b.arm[0], pose.arms[i][0]),
            Joint::Hand(i) => pose.arms[i] = bend(p.shoulders[i], target, b.arm, pose.arms[i][0], mul(pose.chest_to, -1.0)),
            Joint::Knee(i) => pose.legs[i][0] = aim(p.hip[i], b.leg[0], pose.legs[i][0]),
            Joint::Foot(i) => {
                let old = pose.legs[i][1];
                pose.legs[i] = bend(p.hip[i], target, b.leg, pose.legs[i][0], pose.hips_to);
                pose.feet[i] = unit(carry(pose.feet[i], old, pose.legs[i][1]));
            }
            Joint::Toes(i) => pose.feet[i] = aim(add(p.feet[i], mul(pose.legs[i][1], 0.05)), b.foot, pose.feet[i]),
        }
    }

    /// Lets what ends here point away from the viewer instead of towards them, or back.
    pub fn through(&mut self, j: Joint) {
        let to = self.camera().to;
        let pose = &mut self.pose;
        let v = match j {
            Joint::Elbow(i) => &mut pose.arms[i][0],
            Joint::Hand(i) => &mut pose.arms[i][1],
            Joint::Knee(i) => &mut pose.legs[i][0],
            Joint::Foot(i) => &mut pose.legs[i][1],
            Joint::Toes(i) => &mut pose.feet[i],
            _ => return,
        };
        *v = unit(sub(*v, mul(to, 2.0 * dot(*v, to))));
    }

    fn pieces(&self) -> Vec<Piece> {
        let (b, p, pose) = (self.bones(), self.points(), &self.pose);
        let k = b.thick;
        let mut all = Vec::new();
        let mut put = |a: V, b: V, ra: f32, rb: f32, melt: f32, tone: f32| all.push(Piece { a, b, ra, rb, melt, tone });
        let up = pose.back;
        let (chest, hips) = (unit(beside(pose.chest_to, up)), unit(beside(pose.hips_to, up)));
        let left = cross(up, chest);
        let on = |h: f32| add(p.hips, mul(up, b.back * h));
        let deep = b.back / 0.5;
        let waist = mix(0.108, 0.088, self.shape) * k;
        let half = |i: usize| mul(sub(p.hip[i], add(p.hips, mul(up, -0.04))), 0.75);
        put(add(p.hips, half(0)), add(p.hips, half(1)), mix(0.092, 0.1, self.shape) * k, mix(0.092, 0.1, self.shape) * k, 0.01, 0.72);
        put(on(0.14), on(0.42), waist, waist * 1.02, 0.09, 1.0);
        // Broad above, and a little deeper in front.
        let ribs = b.shoulders * 0.46;
        put(add(on(0.7), mul(left, ribs)), add(on(0.7), mul(left, -ribs)), 0.1 * k * deep, 0.1 * k * deep, 0.09, 1.0);
        put(add(on(0.64), mul(chest, 0.025)), on(0.88), 0.09 * k * deep, 0.07 * k * deep, 0.08, 1.0);
        if self.shape > 0.5 {
            let size = (self.shape - 0.5) * 2.0 * self.age.powi(4);
            for s in [1.0, -1.0] {
                let at = add(add(on(0.66), mul(left, s * 0.07 * deep)), mul(chest, 0.075 * k));
                put(at, at, 0.055 * size * k + 0.005, 0.055 * size * k + 0.005, 0.03, 1.0);
            }
        }
        put(on(0.86), p.neck, 0.07 * k, 0.05 * k, 0.07, 1.0);
        let h = b.head;
        put(p.neck, p.head, 0.046 * k.min(1.1), 0.05 * h, 0.02, 0.72);
        let gaze = self.gaze();
        let top = add(p.head, mul(pose.head, 0.045 * h));
        let chin = add(add(p.head, mul(pose.head, -0.04 * h)), mul(gaze, 0.024 * h));
        put(top, chin, 0.095 * h, 0.066 * h, 0.012, 1.0);
        // The nose shows where it looks. So does a band across the eyes, see `shade`.
        let nose = add(add(p.head, mul(pose.head, -0.008 * h)), mul(gaze, 0.094 * h));
        put(nose, add(nose, mul(pose.head, -0.014 * h)), 0.009 * h, 0.014 * h, 0.02, 1.0);
        for i in 0..2 {
            let (s, e, w) = (p.shoulders[i], p.elbows[i], p.hands[i]);
            let limb = b.arm[0] / 0.28;
            put(s, s, 0.057 * k, 0.057 * k, 0.04, 1.0);
            put(s, e, 0.052 * k, 0.04 * k, 0.008, 1.0);
            put(e, e, 0.043 * k, 0.043 * k, 0.004, 0.72);
            put(e, w, 0.041 * k, 0.027 * k, 0.004, 1.0);
            let to = pose.arms[i][1];
            let palm = add(w, mul(to, 0.07 * limb));
            put(w, palm, 0.025 * k, 0.037 * limb, 0.012, 1.0);
            put(palm, add(palm, mul(to, 0.08 * limb)), 0.032 * limb, 0.017 * limb, 0.012, 1.0);
            // The thumb is in front.
            let thumb = unit(add(to, mul(beside(chest, to), 0.9)));
            put(add(w, mul(to, 0.03 * limb)), add(w, mul(thumb, 0.095 * limb)), 0.016 * limb, 0.012 * limb, 0.01, 1.0);
            let (hip, knee, foot) = (p.hip[i], p.knees[i], p.feet[i]);
            put(hip, knee, 0.085 * k, 0.056 * k, 0.012, 1.0);
            put(knee, knee, 0.058 * k, 0.058 * k, 0.004, 0.72);
            // The calf.
            let down = pose.legs[i][1];
            let calf = add(add(knee, mul(down, b.leg[1] * 0.3)), mul(unit(beside(hips, down)), -0.012));
            put(knee, foot, 0.052 * k, 0.034 * k, 0.004, 1.0);
            put(calf, add(calf, mul(down, b.leg[1] * 0.12)), 0.054 * k, 0.047 * k, 0.03, 1.0);
            put(foot, foot, 0.039 * k, 0.039 * k, 0.004, 0.72);
            let sole = add(foot, mul(down, 0.045));
            let back = add(sole, mul(pose.feet[i], -0.03));
            put(back, add(sole, mul(pose.feet[i], b.foot * 0.8)), 0.036 * limb.max(0.7), 0.03 * limb, 0.015, 1.0);
        }
        all
    }

    /// Grey, on nothing. `fine` takes four looks at each pixel instead of one.
    pub fn draw(&self, fine: bool) -> RgbaImage {
        /// Only the pieces near a square of this many pixels are looked at there.
        const TILE: u32 = 32;
        let (camera, pieces) = (self.camera(), self.pieces());
        // Around each piece, with room for what melts, in pixels; and how near it comes.
        let around: Vec<([f32; 4], f32)> = pieces
            .iter()
            .map(|c| {
                let ends = [(c.a, c.ra), (c.b, c.rb)].map(|(p, r)| {
                    let ([x, y], far) = camera.see(p);
                    let r = (r + 0.1) * SIDE as f32 * FAR / WIDE / (far - r);
                    ([x - r, y - r, x + r, y + r], far)
                });
                let [(a, fa), (b, fb)] = ends;
                ([a[0].min(b[0]), a[1].min(b[1]), a[2].max(b[2]), a[3].max(b[3])], fa.min(fb) - c.ra.max(c.rb) - 0.1)
            })
            .collect();
        // Like a lamp above the viewer's left.
        let sun = unit(add(add(mul(camera.right, -0.5), mul(camera.up, 0.9)), mul(camera.to, -0.8)));
        let eyes = Eyes { at: add(self.points().head, mul(self.pose.head, 0.028 * self.bones().head)), up: self.pose.head, to: self.gaze(), size: self.bones().head };
        let looks: &[[f32; 2]] = if fine { &[[0.25, 0.25], [0.75, 0.25], [0.25, 0.75], [0.75, 0.75]] } else { &[[0.5, 0.5]] };
        let all: Vec<&Piece> = pieces.iter().collect();
        let tiles = SIDE / TILE;
        let mut rows: Vec<Vec<u8>> = vec![Vec::new(); tiles as usize];
        let next = std::sync::atomic::AtomicUsize::new(0);
        let done = std::sync::Mutex::new(&mut rows);
        let work = || loop {
            let ty = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed) as u32;
            if ty >= tiles {
                return;
            }
            let mut part = vec![0u8; (SIDE * TILE * 4) as usize];
            for tx in 0..tiles {
                let [l, t] = [(tx * TILE) as f32, (ty * TILE) as f32];
                let side = TILE as f32;
                let near: Vec<usize> = (0..pieces.len()).filter(|i| around[*i].0[0] < l + side && around[*i].0[2] > l && around[*i].0[1] < t + side && around[*i].0[3] > t).collect();
                if near.is_empty() {
                    continue;
                }
                let begin = near.iter().map(|i| around[*i].1).fold(f32::MAX, f32::min).max(0.5);
                let here: Vec<&Piece> = near.iter().map(|i| &pieces[*i]).collect();
                for y in 0..TILE {
                    for x in 0..TILE {
                        let (mut light, mut solid) = (0.0, 0.0);
                        for o in looks {
                            let way = unit(sub(camera.at([l + x as f32 + o[0], t + y as f32 + o[1]], 1.0), camera.eye));
                            if let Some(v) = shade(&here, &all, &camera, &eyes, way, begin, sun, fine) {
                                light += v;
                                solid += 1.0;
                            }
                        }
                        if solid > 0.0 {
                            let at = (((y * SIDE) + tx * TILE + x) * 4) as usize;
                            let v = ((light / solid).clamp(0.0, 1.0) * 255.0) as u8;
                            part[at..at + 4].copy_from_slice(&[v, v, v, (solid / looks.len() as f32 * 255.0) as u8]);
                        }
                    }
                }
            }
            done.lock().expect("no thread fails")[ty as usize] = part;
        };
        std::thread::scope(|s| {
            for _ in 0..std::thread::available_parallelism().map_or(4, |n| n.get()) {
                s.spawn(work);
            }
        });
        let img = RgbaImage::from_raw(SIDE, SIDE, rows.concat()).expect("the size fits");
        debug_assert!(img.pixels().any(|p| *p != Rgba([0; 4])));
        img
    }
}

/// Where the band across the eyes is.
struct Eyes {
    at: V,
    up: V,
    to: V,
    size: f32,
}

/// How bright the figure is in this direction, if it is there.
#[allow(clippy::too_many_arguments)]
fn shade(here: &[&Piece], all: &[&Piece], camera: &Camera, eyes: &Eyes, way: V, begin: f32, sun: V, fine: bool) -> Option<f32> {
    let mut t = begin;
    let mut p = add(camera.eye, mul(way, t));
    for _ in 0..90 {
        let d = far(here, p);
        if d < 0.0008 {
            break;
        }
        t += d * 0.95;
        if t > FAR + 2.0 {
            return None;
        }
        p = add(camera.eye, mul(way, t));
    }
    if far(here, p) > 0.004 {
        return None;
    }
    // Four looks around are enough for which way the surface faces.
    const E: f32 = 0.0015;
    let around = [[1.0, -1.0, -1.0], [-1.0, -1.0, 1.0], [-1.0, 1.0, -1.0], [1.0, 1.0, 1.0]];
    let face = unit(around.iter().fold([0.0; 3], |n, a| add(n, mul(*a, far(here, add(p, mul(*a, E)))))));
    let near = |a: f32, up: f32| (a - far(here, add(p, mul(face, a)))).max(0.0) * up;
    let hidden = (1.0 - 3.0 * (near(0.03, 0.6) + near(0.06, 0.4) + near(0.1, 0.25))).clamp(0.3, 1.0);
    let mut lit = dot(face, sun).max(0.0);
    if fine && lit > 0.0 {
        let (mut open, mut z) = (1f32, 0.02);
        for _ in 0..24 {
            let d = far(all, add(add(p, mul(face, 0.004)), mul(sun, z)));
            open = open.min(9.0 * d / z);
            if open < 0.02 || z > 1.5 {
                break;
            }
            z += d.clamp(0.015, 0.2);
        }
        lit *= mix(0.35, 1.0, open.clamp(0.0, 1.0));
    }
    let tone = here.iter().min_by(|a, b| a.far(p).total_cmp(&b.far(p))).map_or(1.0, |c| c.tone);
    let from = mul(sub(p, eyes.at), 1.0 / eyes.size);
    let tone = if dot(from, eyes.up).abs() < 0.02 && dot(from, eyes.to) > 0.045 && len(from) < 0.13 { 0.78 } else { tone };
    let shine = dot(face, unit(sub(sun, way))).max(0.0).powi(40) * 0.12;
    let v = (0.58 * lit + 0.34 * (0.5 + 0.5 * dot(face, camera.up)) * hidden + 0.08) * 0.9 + shine;
    Some((v * tone).clamp(0.0, 1.0).powf(0.87))
}

/// An arm or a leg from `from` that ends at `to`, or as near as it comes. It bends the way it
/// did before (`old` is its upper part), or towards `usual` if it was straight.
fn bend(from: V, to: V, long: [f32; 2], old: V, usual: V) -> [V; 2] {
    let way = sub(to, from);
    let most = (long[0] + long[1]) * 0.9995;
    let d = len(way).clamp((long[0] - long[1]).abs() + 0.06, most);
    let way = unit(way);
    let aside = beside(old, way);
    let aside = if len(aside) > 0.03 { unit(aside) } else { unit(beside(add(usual, [0.01, -0.02, 0.0]), way)) };
    let along = (long[0] * long[0] - long[1] * long[1] + d * d) / (2.0 * d);
    let out = (long[0] * long[0] - along * along).max(0.0).sqrt();
    let upper = add(mul(way, along), mul(aside, out));
    [unit(upper), unit(sub(mul(way, d), upper))]
}

struct Made {
    back: V,
    chest: V,
    hips: V,
    head: V,
    face: V,
    arms: [[V; 2]; 2],
    legs: [[V; 2]; 2],
    feet: [V; 2],
    high: f32,
}

const UP: V = [0.0, 1.0, 0.0];
const FRONT: V = [0.0, 0.0, 1.0];

/// Its name, how far it is turned at first, and the pose.
type Ready = (&'static str, f32, Made);

fn ready() -> Vec<Ready> {
    let stand = || Made {
        back: UP,
        chest: FRONT,
        hips: FRONT,
        head: UP,
        face: FRONT,
        arms: [[[0.16, -1.0, 0.0], [0.06, -1.0, 0.16]], [[-0.16, -1.0, 0.0], [-0.06, -1.0, 0.16]]],
        legs: [[[0.05, -1.0, 0.03], [0.03, -1.0, -0.04]], [[-0.05, -1.0, 0.03], [-0.03, -1.0, -0.04]]],
        feet: [[0.25, -0.1, 1.0], [-0.25, -0.1, 1.0]],
        high: 0.94,
    };
    vec![
        ("Standing", 20.0, stand()),
        (
            "Relaxed",
            25.0,
            Made {
                back: [-0.05, 1.0, 0.0],
                chest: [0.15, 0.0, 1.0],
                hips: [-0.1, 0.0, 1.0],
                head: [0.08, 1.0, 0.05],
                face: [0.3, 0.0, 1.0],
                arms: [[[0.75, -0.8, -0.2], [-0.6, -0.75, 0.2]], [[-0.12, -1.0, 0.05], [-0.02, -1.0, 0.25]]],
                legs: [[[0.2, -1.0, 0.25], [0.05, -1.0, -0.2]], [[-0.02, -1.0, 0.0], [-0.02, -1.0, -0.03]]],
                feet: [[0.5, -0.1, 1.0], [-0.15, -0.1, 1.0]],
                high: 0.93,
            },
        ),
        (
            "Walking",
            40.0,
            Made {
                back: [0.0, 1.0, 0.06],
                chest: [0.18, 0.0, 1.0],
                hips: [-0.15, 0.0, 1.0],
                arms: [[[0.12, -1.0, -0.42], [0.04, -1.0, -0.05]], [[-0.1, -1.0, 0.4], [0.05, -0.8, 0.7]]],
                legs: [[[0.02, -1.0, 0.45], [0.0, -1.0, 0.1]], [[-0.02, -1.0, -0.25], [0.0, -0.85, -0.6]]],
                feet: [[0.05, 0.2, 1.0], [0.0, -0.75, 0.7]],
                high: 0.92,
                ..stand()
            },
        ),
        (
            "Running",
            55.0,
            Made {
                back: [0.0, 1.0, 0.32],
                chest: [0.35, 0.0, 1.0],
                hips: [-0.2, 0.0, 1.0],
                head: [0.0, 1.0, 0.2],
                face: [0.0, 0.05, 1.0],
                arms: [[[0.25, -0.65, -0.85], [0.0, -0.85, 0.6]], [[-0.2, -0.65, 0.7], [0.15, 0.8, 0.7]]],
                legs: [[[0.05, -0.45, 1.0], [0.0, -1.0, -0.15]], [[-0.05, -0.9, -0.5], [0.0, -0.2, -1.0]]],
                feet: [[0.0, 0.1, 1.0], [0.0, -1.0, -0.1]],
                high: 0.95,
            },
        ),
        (
            "Sitting",
            40.0,
            Made {
                back: [0.0, 1.0, -0.08],
                arms: [[[0.18, -0.95, 0.3], [-0.1, -0.35, 1.0]], [[-0.18, -0.95, 0.3], [0.1, -0.35, 1.0]]],
                legs: [[[0.18, -0.08, 1.0], [0.02, -1.0, 0.0]], [[-0.18, -0.08, 1.0], [-0.02, -1.0, 0.0]]],
                feet: [[0.1, -0.05, 1.0], [-0.1, -0.05, 1.0]],
                high: 0.7,
                ..stand()
            },
        ),
        (
            "Kneeling",
            35.0,
            Made {
                arms: [[[0.2, -0.9, 0.5], [-0.15, -0.4, 0.9]], [[-0.18, -1.0, 0.0], [0.0, -1.0, 0.2]]],
                legs: [[[0.12, -0.1, 1.0], [0.0, -1.0, 0.0]], [[-0.06, -1.0, 0.02], [0.0, -0.12, -1.0]]],
                feet: [[0.05, -0.05, 1.0], [0.0, -0.9, -0.35]],
                high: 0.62,
                ..stand()
            },
        ),
        (
            "Jumping",
            30.0,
            Made {
                back: [0.0, 1.0, 0.1],
                head: [0.0, 1.0, -0.05],
                face: [0.0, 0.25, 1.0],
                arms: [[[0.75, 0.75, 0.1], [0.4, 1.0, 0.15]], [[-0.75, 0.7, 0.1], [-0.45, 1.0, 0.1]]],
                legs: [[[0.35, -0.55, 0.75], [0.0, -0.75, -0.7]], [[-0.3, -0.9, -0.2], [-0.05, -0.35, -0.95]]],
                feet: [[0.1, -0.7, 0.7], [0.0, -1.0, -0.2]],
                high: 1.0,
                ..stand()
            },
        ),
        (
            "Pointing",
            -25.0,
            Made {
                chest: [-0.25, 0.0, 1.0],
                face: [0.5, 0.05, 1.0],
                arms: [[[0.8, 0.05, 0.6], [0.75, 0.08, 0.65]], [[-0.75, -0.8, -0.2], [0.6, -0.75, 0.2]]],
                legs: [[[0.16, -1.0, 0.1], [0.04, -1.0, -0.06]], [[-0.12, -1.0, -0.02], [-0.03, -1.0, -0.05]]],
                high: 0.92,
                ..stand()
            },
        ),
        (
            "Waving",
            15.0,
            Made {
                head: [0.08, 1.0, 0.0],
                arms: [[[0.16, -1.0, 0.0], [0.05, -1.0, 0.2]], [[-0.95, 0.1, 0.2], [-0.15, 1.0, 0.15]]],
                ..stand()
            },
        ),
        (
            "Fighting",
            45.0,
            Made {
                back: [0.0, 1.0, 0.15],
                chest: [-0.55, 0.0, 1.0],
                hips: [-0.6, 0.0, 1.0],
                face: [0.0, -0.05, 1.0],
                arms: [[[0.25, -0.6, 0.75], [-0.1, 0.75, 0.65]], [[-0.25, -0.9, 0.35], [0.35, 0.8, 0.5]]],
                legs: [[[0.15, -0.85, 0.5], [0.05, -1.0, -0.15]], [[-0.3, -0.9, -0.2], [-0.05, -0.9, -0.45]]],
                feet: [[0.05, -0.1, 1.0], [-0.6, -0.15, 0.8]],
                high: 0.86,
                ..stand()
            },
        ),
        (
            "Lying",
            75.0,
            Made {
                back: [0.0, 0.03, -1.0],
                chest: [0.0, 1.0, 0.03],
                hips: [0.0, 1.0, 0.03],
                head: [0.0, 0.18, -1.0],
                face: [0.0, 1.0, 0.18],
                arms: [[[0.5, -0.05, 0.85], [0.1, 0.0, 1.0]], [[-0.6, 0.0, -0.75], [0.55, 0.15, -0.8]]],
                legs: [[[0.08, 0.0, 1.0], [0.02, 0.0, 1.0]], [[-0.1, 0.62, 0.8], [0.0, -0.75, 0.65]]],
                feet: [[0.3, 0.9, 0.3], [0.0, -0.05, 1.0]],
                high: 0.3,
            },
        ),
    ]
}

/// The names of the poses to begin with.
pub fn poses() -> Vec<&'static str> {
    ready().into_iter().map(|r| r.0).collect()
}

/// A pose from the list, and how far it is turned.
pub fn pose(n: usize) -> (Pose, f32) {
    let (_, around, m) = ready().swap_remove(n);
    let two = |v: [[V; 2]; 2]| v.map(|a| a.map(unit));
    let (hips_to, chest_to) = (unit(m.hips), unit(m.chest));
    (Pose { hips: [0.0, m.high, 0.0], hips_to, chest_to, back: unit(m.back), head: unit(m.head), face: unit(m.face), arms: two(m.arms), legs: two(m.legs), feet: m.feet.map(unit) }, around)
}

/// The pose of a person of whom these points are known, seen from the front: 33 in the order
/// of Google's Pose Landmarker, in metres to the right, down, and away from the viewer. `seen`
/// says from 0 to 1 how well each was visible.
pub fn copied(points: &[V; 33], seen: &[f32; 33]) -> Pose {
    let at = |i: usize| {
        let [x, y, z] = points[i];
        [x, -y, -z]
    };
    let middle = |a: usize, b: usize| mul(add(at(a), at(b)), 0.5);
    let way = |a: usize, b: usize| unit(sub(at(b), at(a)));
    let (hips, neck) = (middle(23, 24), middle(11, 12));
    let back = unit(sub(neck, hips));
    // The left side and up say where the front is.
    let across = |left: usize, right: usize, up: V| unit(cross(sub(at(left), at(right)), up));
    // Two hints for how the head is tilted: the way from the mouth to the eyes, and that from the
    // ears to the nose. Of a head held upright, the model says that the first leans 28 degrees
    // forward, and that the second points 11 degrees upwards. The middle of the two counts.
    // To which side it leans and turns, the ears know better.
    let ears = way(8, 7);
    let (eyes, nose) = (unit(beside(sub(middle(2, 5), middle(9, 10)), ears)), unit(beside(sub(at(0), middle(7, 8)), ears)));
    let front = unit(beside(nose, eyes));
    let lean = 28f32.to_radians();
    let nod = dot(nose, eyes).atan2(dot(nose, front)) - lean - 11f32.to_radians();
    let (sin, cos) = (lean + nod / 2.0).sin_cos();
    let (head, face) = (unit(sub(mul(eyes, cos), mul(front, sin))), unit(add(mul(front, cos), mul(eyes, sin))));
    let arms = [0, 1].map(|i| [way(11 + i, 13 + i), way(13 + i, 15 + i)]);
    let mut legs = [0, 1].map(|i| [way(23 + i, 25 + i), way(25 + i, 27 + i)]);
    let mut feet = [0, 1].map(|i| way(29 + i, 31 + i));
    // Legs that the picture doesn't show are only guessed. Those just stand.
    let hips_to = across(23, 24, back);
    if (25..29).all(|i| seen[i] < 0.15) {
        let left = unit(cross(UP, hips_to));
        for i in 0..2 {
            let side = mul(left, if i == 0 { 1.0 } else { -1.0 });
            legs[i] = [unit(add([0.0, -1.0, 0.0], mul(side, 0.05))), [0.0, -1.0, 0.0]];
            feet[i] = unit(add(hips_to, mul(side, 0.25)));
        }
    }
    let mut pose = Pose { hips: [0.0; 3], hips_to, chest_to: across(11, 12, back), back, head, face, arms, legs, feet };
    // Its middle comes to the middle of the picture.
    let p = Figure::new(pose).points();
    let all: Vec<V> = [p.head, p.hips].into_iter().chain([p.hands, p.elbows, p.knees, p.feet, p.toes].into_iter().flatten()).collect();
    for (i, v) in pose.hips.iter_mut().enumerate() {
        let ends = all.iter().fold((f32::MAX, f32::MIN), |(a, b), q| (a.min(q[i]), b.max(q[i])));
        *v = MIDDLE[i] - (ends.0 + ends.1) / 2.0;
    }
    pose
}

#[cfg(test)]
mod tests {
    use super::*;

    fn figure(n: usize) -> Figure {
        let (pose, around) = pose(n);
        Figure { around, ..Figure::new(pose) }
    }

    #[test]
    fn every_pose_fits_the_picture() {
        for (n, name) in poses().into_iter().enumerate() {
            let f = figure(n);
            for j in Joint::ALL {
                let [x, y] = f.joint(j);
                assert!((40.0..984.0).contains(&x) && (40.0..984.0).contains(&y), "{name}, {j:?}: {x} {y}");
            }
        }
    }

    #[test]
    fn joints_go_where_they_are_pulled() {
        for (n, around, above) in [(0, 20.0, 0.0), (3, -140.0, 25.0), (4, 90.0, -20.0)] {
            for j in Joint::ALL {
                let mut f = Figure { around, above, ..figure(n) };
                let from = f.joint(j);
                // A little to the side, which every joint can do, towards the middle.
                let to = [from[0] + if from[0] > 512.0 { -9.0 } else { 9.0 }, from[1] + 6.0];
                let gap = |a: [f32; 2], b: [f32; 2]| (a[0] - b[0]).hypot(a[1] - b[1]);
                (0..4).for_each(|_| f.pull(j, to));
                assert!(gap(f.joint(j), to) < gap(from, to) + 0.01, "pose {n}, {j:?}: {:?} is not nearer to {to:?} than {from:?}", f.joint(j));
                let all = [f.pose.back, f.pose.head, f.pose.face].into_iter().chain(f.pose.arms.into_iter().chain(f.pose.legs).flatten());
                assert!(all.into_iter().all(|v| (len(v) - 1.0).abs() < 1e-3));
            }
        }
    }

    #[test]
    fn a_hand_takes_the_arm_along_and_the_feet_stay() {
        let mut f = figure(0);
        let [x, y] = f.joint(Joint::Shoulder(0));
        f.pull(Joint::Hand(0), [x + 90.0, y - 60.0]);
        let [a, b] = f.joint(Joint::Hand(0));
        assert!((a - x - 90.0).abs() < 2.0 && (b - y + 60.0).abs() < 2.0, "{a} {b}");
        // Down with the hips: the knees bend.
        let feet = [0, 1].map(|i| f.joint(Joint::Foot(i)));
        let [x, y] = f.joint(Joint::Hips);
        f.pull(Joint::Hips, [x, y + 80.0]);
        for (i, old) in feet.into_iter().enumerate() {
            let new = f.joint(Joint::Foot(i));
            assert!((new[0] - old[0]).abs() < 2.0 && (new[1] - old[1]).abs() < 2.0, "{old:?} {new:?}");
        }
    }

    #[test]
    fn an_arm_goes_through_and_stays_where_it_is_seen() {
        let mut f = figure(3);
        let (old, before) = (f.pose, f.joint(Joint::Elbow(1)));
        f.through(Joint::Elbow(1));
        assert_ne!(f.pose, old);
        let after = f.joint(Joint::Elbow(1));
        assert!((before[0] - after[0]).abs() < 12.0 && (before[1] - after[1]).abs() < 12.0, "{before:?} {after:?}");
        f.through(Joint::Elbow(1));
        assert!((f.pose.arms[1][0][2] - old.arms[1][0][2]).abs() < 1e-4);
    }

    /// The points that Google's model would give for a figure seen from the front.
    fn seen_from_the_front(f: &Figure) -> [V; 33] {
        let p = f.points();
        let mut all = [[0.0; 3]; 33];
        let (up, face) = (f.pose.head, f.gaze());
        let left = cross(up, face);
        for i in 0..2 {
            let side = mul(left, if i == 0 { 1.0 } else { -1.0 });
            let ear = add(p.head, mul(side, 0.08));
            let near = |high: f32| add(add(p.head, mul(up, high)), add(mul(face, 0.09 + high * 0.53), mul(side, 0.03)));
            (all[2 + 3 * i], all[9 + i], all[7 + i]) = (near(0.03), near(-0.06), ear);
            all[0] = add(p.head, add(mul(face, 0.11), mul(up, 0.021)));
            (all[11 + i], all[13 + i], all[15 + i]) = (p.shoulders[i], p.elbows[i], p.hands[i]);
            (all[23 + i], all[25 + i], all[27 + i]) = (p.hip[i], p.knees[i], p.feet[i]);
            (all[29 + i], all[31 + i]) = (p.feet[i], add(p.feet[i], mul(f.pose.feet[i], 0.17)));
        }
        all.map(|[x, y, z]| [x, -y, -z])
    }

    #[test]
    fn a_pose_can_be_copied() {
        for n in 0..poses().len() {
            let old = figure(n);
            let new = copied(&seen_from_the_front(&old), &[1.0; 33]);
            let list = |p: &Pose| -> Vec<V> { [p.back, p.head, p.chest_to, p.hips_to].into_iter().chain(p.arms.into_iter().chain(p.legs).flatten()).chain(p.feet).collect() };
            for (i, (a, b)) in list(&old.pose).into_iter().zip(list(&new)).enumerate() {
                // Chest and hips count only across the back.
                let a = if i == 2 || i == 3 { unit(beside(a, old.pose.back)) } else { a };
                assert!(dot(a, b) > 0.96, "{}, direction {i}: {a:?} became {b:?}", poses()[n]);
            }
        }
        let unseen = copied(&seen_from_the_front(&figure(3)), &[0.0; 33]);
        assert!(unseen.legs.iter().flatten().all(|v| v[1] < -0.95));
    }

    #[test]
    fn it_can_be_drawn_in_every_shape() {
        for (shape, build, age) in [(0.0, 1.0, 1.0), (1.0, 0.0, 1.0), (0.5, 0.4, 0.0)] {
            let f = Figure { shape, build, age, ..figure(1) };
            let img = f.draw(false);
            let [x, y] = f.joint(Joint::Hips);
            assert_eq!(img.get_pixel(x as u32, y as u32).0[3], 255);
            assert_eq!(img.get_pixel(3, 3).0[3], 0);
        }
    }

    /// `FIGURES=a.png cargo test -p figure all_poses -- --ignored`
    #[test]
    #[ignore = "writes a picture to look at"]
    fn all_poses() {
        let count = poses().len();
        let mut out = image::RgbImage::from_pixel(5 * 400, 3 * 400, image::Rgb([60, 60, 66]));
        for n in 0..15 {
            let f = match n {
                n if n < count => figure(n),
                11 => Figure { shape: 1.0, build: 0.25, ..figure(1) },
                12 => Figure { shape: 0.0, build: 1.0, ..figure(1) },
                13 => Figure { age: 0.0, ..figure(8) },
                _ => Figure { above: 45.0, around: 160.0, ..figure(2) },
            };
            let img = image::imageops::thumbnail(&f.draw(true), 400, 400);
            for (x, y, p) in img.enumerate_pixels() {
                let at = out.get_pixel_mut(n as u32 % 5 * 400 + x, n as u32 / 5 * 400 + y);
                (0..3).for_each(|c| at.0[c] = ((p.0[c] as u32 * p.0[3] as u32 + at.0[c] as u32 * (255 - p.0[3] as u32)) / 255) as u8);
            }
        }
        out.save(std::env::var("FIGURES").expect("the file in FIGURES")).unwrap();
        let now = std::time::Instant::now();
        (0..5).for_each(|_| drop(figure(3).draw(false)));
        println!("{:?} for a quick one", now.elapsed() / 5);
    }
}
