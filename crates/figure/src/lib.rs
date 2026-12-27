//! A mannequin with joints. A pose is made of directions, so that no bone changes its length.
//! The body around them is a net of corners (`body`), drawn on the processor (`draw`).

mod body;
mod draw;
pub mod set;

pub use body::{Fingers, Grip};
use body::Rest;
use serde::{Deserialize, Serialize};

type V = [f32; 3];

/// The sides of the picture, in pixels.
pub const SIDE: u32 = 1024;
/// How far away the viewer usually is, and how much of the world fits in the picture there, in
/// metres.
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
    #[serde(default)]
    pub hands: [Grip; 2],
    /// How far each hand is turned about its arm, in degrees. At 0 the thumb is in front or on top.
    #[serde(default)]
    pub palms: [f32; 2],
    /// How far each wrist is bent, in degrees: towards the palm, and to the thumb's side.
    #[serde(default)]
    pub wrists: [[f32; 2]; 2],
    /// Fingers from a photo. They count instead of `hands`.
    #[serde(default, skip_serializing_if = "nothing")]
    pub fingers: [Option<Fingers>; 2],
}

fn nothing(fingers: &[Option<Fingers>; 2]) -> bool {
    fingers.iter().all(Option::is_none)
}

impl Pose {
    /// Whether this hand points with its index finger.
    pub fn is_pointing(&self, i: usize) -> bool {
        match &self.fingers[i] {
            Some(f) => {
                let much = |n: usize| f.bent[n][0].max(0.0) + f.bent[n][1];
                much(1) < 50.0 && (2..5).all(|n| much(n) > 100.0)
            }
            None => self.hands[i] == Grip::Pointing,
        }
    }
}

/// So many pixels of the picture has one metre at the figure.
pub fn per_metre() -> f32 {
    SIDE as f32 / WIDE
}

fn usual() -> f32 {
    FAR
}

fn half() -> f32 {
    0.5
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Figure {
    pub pose: Pose,
    /// Who it stands for, from 0 to 1: a man or a woman, slim or heavy, a child or grown up.
    pub shape: f32,
    pub build: f32,
    pub age: f32,
    #[serde(default = "half")]
    pub muscles: f32,
    /// Turned around, and seen from above, in degrees.
    pub around: f32,
    pub above: f32,
    /// How far away the viewer is. The figure stays as large, but what is near grows.
    #[serde(default = "usual")]
    pub far: f32,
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
    /// The knuckles: they bend the wrist.
    Palm(usize),
    Knee(usize),
    Foot(usize),
    Toes(usize),
}

impl Joint {
    pub const ALL: [Joint; 18] = [
        Joint::Face,
        Joint::Palm(0),
        Joint::Palm(1),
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
            Joint::Palm(_) => "Knuckles: they bend the wrist",
            Joint::Knee(_) => "Knee",
            Joint::Foot(_) => "Foot: the leg follows",
            Joint::Toes(_) => "Where the foot points",
        }
    }
}

/// The lengths of a body.
struct Bones {
    back: f32,
    /// How far the middle of the head is above the neck, and in front of it.
    neck: f32,
    front: f32,
    head: f32,
    shoulders: f32,
    arm: [f32; 2],
    leg: [f32; 2],
    /// From the ankle down to the toes, and on to them.
    sole: f32,
    foot: f32,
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
    far: f32,
}

impl Camera {
    /// In pixels of the picture, and how far it is.
    fn see(&self, p: V) -> ([f32; 2], f32) {
        let q = sub(p, self.eye);
        let far = dot(q, self.to).max(0.1);
        let scale = SIDE as f32 * self.far / WIDE / far;
        let half = SIDE as f32 / 2.0;
        ([half + dot(q, self.right) * scale, half - dot(q, self.up) * scale], far)
    }

    /// The place in the world under a pixel, at this distance.
    fn at(&self, [x, y]: [f32; 2], far: f32) -> V {
        let half = SIDE as f32 / 2.0;
        let scale = WIDE / self.far / SIDE as f32 * far;
        add(self.eye, add(mul(self.to, far), add(mul(self.right, (x - half) * scale), mul(self.up, (half - y) * scale))))
    }
}

impl Figure {
    pub fn new(pose: Pose) -> Self {
        Self { pose, shape: 0.4, build: 0.4, age: 1.0, muscles: 0.5, around: 20.0, above: 0.0, far: FAR }
    }

    fn bones(&self) -> Bones {
        let r = Rest::of(self);
        let far = |a: V, b: V| len(sub(a, b));
        Bones {
            back: r.neck()[1] - r.hips[1],
            neck: r.head[1] - r.neck()[1],
            front: r.head[2] - r.neck()[2],
            head: r.size,
            shoulders: r.shoulder(0)[0],
            arm: [far(r.shoulder(0), r.elbow(0)), far(r.elbow(0), r.wrist(0))],
            leg: [far(r.hip(0), r.knee(0)), far(r.knee(0), r.ankle(0))],
            sole: r.ankle(0)[1] - r.toes(0)[1],
            foot: r.toes(0)[2] - r.ankle(0)[2],
        }
    }

    fn points(&self) -> Points {
        let (p, b, r) = (&self.pose, self.bones(), Rest::of(self));
        let (low, high) = self.trunk();
        let neck = add(p.hips, mul(p.back, b.back));
        let head = add(add(neck, mul(p.head, b.neck)), mul(self.gaze(), b.front));
        let shoulders = [0, 1].map(|i| add(neck, Self::turned(high, sub(r.shoulder(i), r.neck()))));
        let hip = [0, 1].map(|i| add(p.hips, Self::turned(low, sub(r.hip(i), r.hips))));
        let on = |from: [V; 2], all: &[[V; 2]; 2], part: usize, long: f32| [0, 1].map(|i| add(from[i], mul(all[i][part], long)));
        let elbows = on(shoulders, &p.arms, 0, b.arm[0]);
        let hands = on(elbows, &p.arms, 1, b.arm[1]);
        let knees = on(hip, &p.legs, 0, b.leg[0]);
        let feet = on(knees, &p.legs, 1, b.leg[1]);
        let toes = [0, 1].map(|i| add(add(feet[i], mul(p.legs[i][1], b.sole)), mul(p.feet[i], b.foot)));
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
        Camera { eye: add(MIDDLE, mul(from, self.far)), to, right, up: cross(right, to), far: self.far }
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
            Joint::Palm(i) => {
                let (to, long) = self.hand(i);
                add(p.hands[i], mul(to, long))
            }
            Joint::Knee(i) => p.knees[i],
            Joint::Foot(i) => p.feet[i],
            Joint::Toes(i) => p.toes[i],
        }
    }

    /// Whether the body itself hides this hand from the viewer, and whether it's behind the back.
    pub fn hides(&self, i: usize) -> Option<bool> {
        /// More than half of a wrist and of a hand.
        const THICK: f32 = 0.08;
        let (camera, seen) = (self.camera(), draw::depths(self));
        let covered = [Joint::Hand(i), Joint::Palm(i)].iter().all(|j| {
            let ([x, y], far) = camera.see(self.place(*j));
            let inside = |v: f32| (0.0..SIDE as f32).contains(&v);
            inside(x) && inside(y) && seen[y as usize * SIDE as usize + x as usize] < far - THICK
        });
        let p = self.points();
        covered.then(|| dot(sub(p.hands[i], p.hips), self.pose.hips_to) < 0.0)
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
                let new = aim(add(p.neck, mul(gaze, b.front)), b.neck + 0.1 * b.head, pose.head);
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
            Joint::Palm(i) => {
                let (old, long) = self.hand(i);
                let to = aim(p.hands[i], long, old);
                self.point(i, to);
            }
            Joint::Knee(i) => pose.legs[i][0] = aim(p.hip[i], b.leg[0], pose.legs[i][0]),
            Joint::Foot(i) => {
                let old = pose.legs[i][1];
                pose.legs[i] = bend(p.hip[i], target, b.leg, pose.legs[i][0], pose.hips_to);
                pose.feet[i] = unit(carry(pose.feet[i], old, pose.legs[i][1]));
            }
            Joint::Toes(i) => pose.feet[i] = aim(add(p.feet[i], mul(pose.legs[i][1], b.sole)), b.foot, pose.feet[i]),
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
    hands: [Grip; 2],
    palms: [f32; 2],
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
        hands: [Grip::Relaxed; 2],
        palms: [0.0; 2],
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
                hands: [Grip::Relaxed; 2],
                palms: [0.0; 2],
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
                hands: [Grip::Fist; 2],
                palms: [0.0; 2],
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
                palms: [80.0, 80.0],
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
                palms: [80.0, 0.0],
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
                hands: [Grip::Pointing, Grip::Relaxed],
                palms: [60.0, 0.0],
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
                hands: [Grip::Relaxed, Grip::Open],
                palms: [0.0, -80.0],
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
                hands: [Grip::Fist; 2],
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
                hands: [Grip::Relaxed; 2],
                palms: [0.0; 2],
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
    (Pose { hips: [0.0, m.high, 0.0], hips_to, chest_to, back: unit(m.back), head: unit(m.head), face: unit(m.face), arms: two(m.arms), legs: two(m.legs), feet: m.feet.map(unit), hands: m.hands, palms: m.palms, wrists: [[0.0; 2]; 2], fingers: [None; 2] }, around)
}

/// The pose of a person of whom these points are known, seen from the front: 33 in the order
/// of Google's Pose Landmarker, in metres to the right, down, and away from the viewer. `seen`
/// says from 0 to 1 how well each was visible.
///
/// `hands` are the left and the right one, if they were found: 21 points each in the order of
/// Google's Hand Landmarker, in the same directions.
pub fn copied(points: &[V; 33], seen: &[f32; 33], hands: [Option<[V; 21]>; 2]) -> Pose {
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
    let mut pose = Pose { hips: [0.0; 3], hips_to, chest_to: across(11, 12, back), back, head, face, arms, legs, feet, hands: [Grip::default(); 2], palms: [0.0; 2], wrists: [[0.0; 2]; 2], fingers: [None; 2] };
    let mut f = Figure::new(pose);
    for (i, hand) in hands.iter().enumerate() {
        if let Some(hand) = hand {
            let (fingers, to, thumb) = body::held(&f, i, &hand.map(|[x, y, z]| [x, -y, -z]));
            f.pose.fingers[i] = Some(fingers);
            f.hold(i, to, thumb);
        } else if seen[15 + i] > 0.5 {
            // About how it is turned, from the knuckles that belong to the body.
            let (index, little) = (at(19 + i), at(17 + i));
            let to = sub(mul(add(index, little), 0.5), at(15 + i));
            let thumb = beside(sub(index, little), unit(to));
            if len(to) > 0.02 && len(thumb) > 0.01 {
                f.hold(i, unit(to), thumb);
            }
        }
    }
    pose = f.pose;
    // Its middle comes to the middle of the picture.
    let p = f.points();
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
            let new = copied(&seen_from_the_front(&old), &[1.0; 33], [None; 2]);
            let list = |p: &Pose| -> Vec<V> { [p.back, p.head, p.chest_to, p.hips_to].into_iter().chain(p.arms.into_iter().chain(p.legs).flatten()).chain(p.feet).collect() };
            for (i, (a, b)) in list(&old.pose).into_iter().zip(list(&new)).enumerate() {
                // Chest and hips count only across the back.
                let a = if i == 2 || i == 3 { unit(beside(a, old.pose.back)) } else { a };
                assert!(dot(a, b) > 0.96, "{}, direction {i}: {a:?} became {b:?}", poses()[n]);
            }
        }
        let unseen = copied(&seen_from_the_front(&figure(3)), &[0.0; 33], [None; 2]);
        assert!(unseen.legs.iter().flatten().all(|v| v[1] < -0.95));
    }

    #[test]
    fn hands_are_copied_too() {
        // The hands of a figure, as Google's model would see them.
        let mut old = figure(0);
        old.pose.arms = [[[0.5, -0.8, 0.1], [0.3, 0.4, 0.8]], [[-0.4, -0.9, 0.1], [0.7, -0.2, 0.6]]].map(|a| a.map(unit));
        old.pose.palms = [40.0, -70.0];
        old.pose.wrists = [[45.0, -15.0], [-50.0, 10.0]];
        let mut fist = Fingers { bent: [[70.0, 80.0, 40.0]; 5], aside: [0.0; 5], thumb: 12.0 };
        fist.bent[0] = [30.0, 20.0, 25.0];
        fist.bent[1] = [5.0, 10.0, 5.0];
        let open = Fingers { bent: [[-5.0, 5.0, 10.0]; 5], aside: [-10.0, 8.0, 2.0, -4.0, -9.0], thumb: -10.0 };
        old.pose.fingers = [Some(fist), Some(open)];
        let hands = [0, 1].map(|i| Some(body::seen_hand(&old, i).map(|[x, y, z]| [x, -y, -z])));
        let new = copied(&seen_from_the_front(&old), &[1.0; 33], hands);
        assert!(new.is_pointing(0) && !new.is_pointing(1));
        for i in 0..2 {
            let ((a, _), (b, _)) = (old.hand(i), Figure::new(new).hand(i));
            assert!(dot(a, b) > 0.99, "{a:?} {b:?}");
            let (f, g) = (old.pose.fingers[i].unwrap(), new.fingers[i].unwrap());
            for n in 0..5 {
                assert!((0..3).all(|k| (f.bent[n][k] - g.bent[n][k]).abs() < 6.0), "hand {i}, finger {n}: {:?} {:?}", f.bent[n], g.bent[n]);
                assert!(f.bent[n][0] > 50.0 || (f.aside[n] - g.aside[n]).abs() < 4.0, "hand {i}, finger {n}: {} {}", f.aside[n], g.aside[n]);
            }
            let of = |p: &Pose| [p.palms[i], p.wrists[i][0], p.wrists[i][1]];
            assert!(of(&old.pose).iter().zip(of(&new)).all(|(a, b)| (a - b).abs() < 6.0), "{:?} {:?}", of(&old.pose), of(&new));
        }
        // Poses from before that still open, and say nothing new about fingers.
        let mut text = serde_json::to_value(pose(0).0).unwrap();
        assert!(text.get("fingers").is_none());
        text.as_object_mut().unwrap().remove("wrists");
        assert_eq!(serde_json::from_value::<Pose>(text).unwrap(), pose(0).0);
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

    /// `BODIES=a.png cargo test -p figure bodies -- --ignored`
    #[test]
    #[ignore = "writes a picture to look at"]
    fn bodies() {
        let f = |shape: f32, build: f32, muscles: f32, age: f32, around: f32| Figure { shape, build, muscles, age, around, ..figure(0) };
        let mut all = vec![f(0.0, 0.4, 0.5, 1.0, 20.0), f(0.0, 0.4, 1.0, 1.0, 20.0), f(0.0, 0.4, 1.0, 1.0, 200.0), f(1.0, 0.4, 0.5, 1.0, 20.0), f(1.0, 0.9, 0.5, 1.0, 35.0), f(0.5, 0.4, 0.5, 0.0, 20.0)].into_iter().map(|f| (f, Joint::Hips, 700)).collect::<Vec<_>>();
        for grip in Grip::ALL {
            let mut f = figure(8);
            f.pose.hands = [grip; 2];
            all.push((Figure { above: 10.0, ..f }, Joint::Hand(1), 170));
        }
        all.push((figure(4), Joint::Hand(0), 260));
        let mut out = image::RgbImage::from_pixel(6 * 330, 2 * 660, image::Rgb([60, 60, 66]));
        for (n, (f, j, wide)) in all.into_iter().enumerate() {
            let img = f.draw(true);
            let [x, y] = f.joint(j);
            let (w, h) = (wide / 2, wide.min(1000));
            let part = image::imageops::crop_imm(&img, (x as u32).saturating_sub(w / 2), (y as u32).saturating_sub(h / 2).min(1024 - h), w, h).to_image();
            let part = image::imageops::resize(&part, 330, 660, image::imageops::FilterType::CatmullRom);
            for (x, y, p) in part.enumerate_pixels() {
                let at = out.get_pixel_mut(n as u32 % 6 * 330 + x, n as u32 / 6 * 660 + y);
                (0..3).for_each(|c| at.0[c] = ((p.0[c] as u32 * p.0[3] as u32 + at.0[c] as u32 * (255 - p.0[3] as u32)) / 255) as u8);
            }
        }
        out.save(std::env::var("BODIES").expect("the file in BODIES")).unwrap();
    }

    /// `ARMS=a.png cargo test -p figure arms_everywhere -- --ignored`
    #[test]
    #[ignore = "writes a picture to look at"]
    fn arms_everywhere() {
        let ways: [[V; 2]; 6] = [
            [[0.45, -1.0, -0.35], [-0.75, -0.6, -0.35]],
            [[0.15, -1.0, -0.5], [-0.35, -0.8, -0.4]],
            [[0.6, -0.9, -0.3], [-0.8, -0.1, -0.5]],
            [[0.8, 0.9, 0.0], [-0.5, 0.8, 0.0]],
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            [[0.3, -0.5, 0.8], [-0.8, 0.0, 0.5]],
        ];
        let mut out = image::RgbImage::from_pixel(6 * 330, 2 * 330, image::Rgb([60, 60, 66]));
        for (n, way) in ways.into_iter().enumerate() {
            let mut f = figure(0);
            f.pose.arms = [0, 1].map(|i| way.map(|[x, y, z]| unit([if i == 0 { x } else { -x }, y, z])));
            for (row, around) in [0.0, 150.0].into_iter().enumerate() {
                let img = Figure { around, ..f }.draw(true);
                let part = image::imageops::thumbnail(&image::imageops::crop_imm(&img, 260, 60, 500, 500).to_image(), 330, 330);
                for (x, y, p) in part.enumerate_pixels().filter(|p| p.2.0[3] > 127) {
                    out.put_pixel(n as u32 * 330 + x, row as u32 * 330 + y, image::Rgb([p.0[0], p.0[1], p.0[2]]));
                }
            }
        }
        out.save(std::env::var("ARMS").expect("the file in ARMS")).unwrap();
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
