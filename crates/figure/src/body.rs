//! The body: a net of corners that follows the bones. Its shapes, its skeleton and which bone
//! moves which corner are MakeHuman's, given to everybody (CC0), and packed by make/body.py.

use super::{Figure, Sizes, V, add, beside, cross, dot, len, mul, sub, unit};
use std::sync::OnceLock;

const FILE: &[u8] = include_bytes!("body.bin");
/// Steps of a metre in the file.
const STEPS: f32 = 20_000.0;
const SHAPES: usize = 16;

// The bones, as make/body.py numbers them: those of the trunk, then those of the left, then
// those of the right side, counted from `side`.
const HIPS: usize = 0;
const HEAD: usize = 9;
const BONES: usize = 60;
fn side(i: usize) -> usize {
    10 + 25 * i
}
const SHOULDER: usize = 0;
const ARM: usize = 1;
const FORE: usize = 3;
const HAND: usize = 5;
const LEG: usize = 6;
const SHIN: usize = 8;
const FOOT: usize = 9;
const FINGERS: usize = 10;

struct File {
    faces: Vec<[u16; 3]>,
    bones: Vec<[u8; 4]>,
    much: Vec<[u8; 4]>,
    /// Where a suit would be, and which corners are eyes.
    suit: Vec<u8>,
    eyes: Vec<u8>,
    /// Corners, then marks.
    shapes: Vec<Vec<[i16; 3]>>,
    marks: usize,
}

fn file() -> &'static File {
    static READ: OnceLock<File> = OnceLock::new();
    READ.get_or_init(|| {
        let mut rest = FILE;
        let mut take = |n: usize| {
            let (now, then) = rest.split_at(n);
            rest = then;
            now
        };
        let head: Vec<usize> = take(16).chunks_exact(4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize).collect();
        let [corners, faces, marks, shapes] = head[..] else { unreachable!("sixteen bytes are four numbers") };
        assert_eq!(shapes, SHAPES);
        let two = |b: &[u8]| [0, 2, 4].map(|i| [b[i], b[i + 1]]);
        let four = |b: &[u8]| b.chunks_exact(4).map(|b| [b[0], b[1], b[2], b[3]]).collect();
        File {
            faces: take(faces * 6).chunks_exact(6).map(|b| two(b).map(u16::from_le_bytes)).collect(),
            bones: four(take(corners * 4)),
            much: four(take(corners * 4)),
            suit: take(corners).to_vec(),
            eyes: take(corners).to_vec(),
            shapes: (0..shapes).map(|_| take((corners + marks) * 6).chunks_exact(6).map(|b| two(b).map(i16::from_le_bytes)).collect()).collect(),
            marks,
        }
    })
}

/// How much each shape counts for this figure.
fn shares(f: &Figure) -> [f32; SHAPES] {
    let mut all = [0.0; SHAPES];
    let grown = (f.age * 2.0 - 1.0).clamp(0.0, 1.0);
    let small = (1.0 - f.age * 2.0).clamp(0.0, 1.0);
    let who = [grown * (1.0 - f.shape), grown * f.shape, 1.0 - grown - small, small];
    // The usual build is at 0.4.
    let (slim, heavy) = (((0.4 - f.build) / 0.4).clamp(0.0, 1.0), ((f.build - 0.4) / 0.6).clamp(0.0, 1.0));
    for (i, w) in who.into_iter().enumerate() {
        (all[i * 3], all[i * 3 + 1], all[i * 3 + 2]) = (w, w * slim, w * heavy);
    }
    let (few, many) = ((1.0 - f.muscles * 2.0).clamp(0.0, 1.0), (f.muscles * 2.0 - 1.0).clamp(0.0, 1.0) * 1.5);
    for i in 0..2 {
        (all[12 + i * 2], all[13 + i * 2]) = (who[i] * few, who[i] * many);
    }
    all
}

fn blended(f: &Figure, range: std::ops::Range<usize>) -> Vec<V> {
    let mut out = vec![[0.0; 3]; range.len()];
    for (shape, w) in file().shapes.iter().zip(shares(f)).filter(|(_, w)| *w > 0.0) {
        let w = w / STEPS;
        for (o, p) in out.iter_mut().zip(&shape[range.clone()]) {
            (0..3).for_each(|c| o[c] += p[c] as f32 * w);
        }
    }
    out
}

/// Makes parts of the resting body longer or wider, as the figure's sizes say.
struct Sized<'a> {
    rest: Rest,
    of: &'a Sizes,
}

/// How much a place belongs to each arm, to each leg and to the head. The rest is the trunk.
#[derive(Default)]
struct Parts {
    arms: [f32; 2],
    legs: [f32; 2],
    head: f32,
}

impl Parts {
    fn of(bones: &[u8; 4], much: &[u8; 4]) -> Self {
        let mut all = Self::default();
        for (b, w) in bones.iter().zip(much).filter(|(_, w)| **w > 0) {
            let w = *w as f32 / 255.0;
            match *b as usize {
                HEAD => all.head += w,
                // The neck grows from its lower end on.
                b if b < HEAD => all.head += w * b.saturating_sub(5) as f32 / 4.0,
                b => match ((b - side(0)) / 25, (b - side(0)) % 25) {
                    (_, SHOULDER) => {}
                    (i, LEG..=FOOT) => all.legs[i] += w,
                    (i, _) => all.arms[i] += w,
                },
            }
        }
        all
    }

    fn of_mark(n: usize) -> Self {
        let mut all = Self::default();
        match n {
            0..=5 => {}
            6..=8 => all.head = (n - 5) as f32 / 4.0,
            9..=52 => match ((n - 9) / 22, (n - 9) % 22) {
                (_, 0 | 3) => {}
                (i, 4..=6) => all.legs[i] = 1.0,
                (i, _) => all.arms[i] = 1.0,
            },
            _ => all.head = 1.0,
        }
        all
    }
}

impl Sized<'_> {
    fn place(&self, p: V, parts: &Parts) -> V {
        let (r, s) = (&self.rest, self.of);
        // How far along a bone, and that much further.
        let along = |from: V, to: V, k: f32| {
            let way = sub(to, from);
            mul(way, (dot(sub(p, from), way) / dot(way, way)).clamp(0.0, 1.0) * (k - 1.0))
        };
        let (shoulder, hip) = (r.shoulder(0), r.hip(0));
        let wide = [(s.hips - 1.0) * hip[0], (s.shoulders - 1.0) * shoulder[0]];
        let high = ((p[1] - hip[1]) / (shoulder[1] - hip[1])).clamp(0.0, 1.0);
        let half = hip[0] + (shoulder[0] - hip[0]) * high;
        let trunk = [(p[0] / half).clamp(-1.0, 1.0) * (wide[0] + (wide[1] - wide[0]) * high), 0.0, 0.0];
        let rest = 1.0 - parts.arms[0] - parts.arms[1] - parts.legs[0] - parts.legs[1] - parts.head;
        let mut by = add(mul(trunk, rest), mul(sub(p, r.neck()), parts.head * (s.head - 1.0)));
        for (i, side) in [1.0, -1.0].into_iter().enumerate() {
            for (part, wide, [a, b, c], k) in [(parts.arms[i], wide[1], [r.shoulder(i), r.elbow(i), r.wrist(i)], s.arms[i]), (parts.legs[i], wide[0], [r.hip(i), r.knee(i), r.ankle(i)], s.legs[i])] {
                if part > 0.0 {
                    by = add(by, mul(add([side * wide, 0.0, 0.0], add(along(a, b, k[0]), along(b, c, k[1]))), part));
                }
            }
        }
        add(p, by)
    }
}

/// Where the joints are while the body stands with its arms aside.
pub struct Rest {
    marks: Vec<V>,
    pub hips: V,
    /// The middle of the head, between the ears, and how large it is against a grown-up's.
    pub head: V,
    pub size: f32,
}

impl Rest {
    pub fn of(f: &Figure) -> Self {
        let n = file().bones.len();
        let marks = blended(f, n..n + file().marks);
        if f.sizes.are_usual() {
            return Self::with(marks);
        }
        let usual = Sized { rest: Self::with(marks.clone()), of: &f.sizes };
        Self::with(marks.into_iter().enumerate().map(|(n, p)| usual.place(p, &Parts::of_mark(n))).collect())
    }

    fn with(marks: Vec<V>) -> Self {
        let eyes = mul(add(marks[53], marks[54]), 0.5);
        let size = len(sub(marks[53], marks[54])) / 0.057;
        let hips = add(mul(add(marks[9 + 3], marks[31 + 3]), 0.5), [0.0, 0.04, 0.0]);
        Self { hips, head: sub(eyes, [0.0, 0.0, 0.085 * size]), size, marks }
    }
    pub fn neck(&self) -> V {
        self.marks[5]
    }
    fn on(&self, i: usize, mark: usize) -> V {
        self.marks[9 + 22 * i + mark]
    }
    pub fn shoulder(&self, i: usize) -> V {
        self.on(i, 0)
    }
    pub fn elbow(&self, i: usize) -> V {
        self.on(i, 1)
    }
    pub fn wrist(&self, i: usize) -> V {
        self.on(i, 2)
    }
    pub fn hip(&self, i: usize) -> V {
        self.on(i, 3)
    }
    pub fn knee(&self, i: usize) -> V {
        self.on(i, 4)
    }
    pub fn ankle(&self, i: usize) -> V {
        self.on(i, 5)
    }
    pub fn toes(&self, i: usize) -> V {
        self.on(i, 6)
    }
    fn finger(&self, i: usize, finger: usize, part: usize) -> V {
        self.on(i, 7 + finger * 3 + part)
    }
}

/// A turn, as a quaternion with the real part last.
type Q = [f32; 4];

fn times(a: Q, b: Q) -> Q {
    let (u, v) = ([a[0], a[1], a[2]], [b[0], b[1], b[2]]);
    let w = add(add(mul(v, a[3]), mul(u, b[3])), cross(u, v));
    [w[0], w[1], w[2], a[3] * b[3] - dot(u, v)]
}
fn turned(q: Q, v: V) -> V {
    let u = [q[0], q[1], q[2]];
    let t = mul(cross(u, v), 2.0);
    add(add(v, mul(t, q[3])), cross(u, t))
}
fn same_length(q: Q) -> Q {
    let l = q.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-9);
    q.map(|v| v / l)
}
/// Part of the way from one turn to another.
fn between(a: Q, b: Q, t: f32) -> Q {
    let k = if (0..4).map(|i| a[i] * b[i]).sum::<f32>() < 0.0 { -t } else { t };
    same_length([0, 1, 2, 3].map(|i| a[i] * (1.0 - t) + b[i] * k))
}
fn about(axis: V, degrees: f32) -> Q {
    let (s, c) = (degrees.to_radians() / 2.0).sin_cos();
    [axis[0] * s, axis[1] * s, axis[2] * s, c]
}
/// The shortest turn from one direction to another.
fn swing(from: V, to: V) -> Q {
    let c = dot(from, to);
    if c < -0.9999 {
        return about(unit(beside([0.3, 0.2, 0.9], from)), 180.0);
    }
    let v = cross(from, to);
    same_length([v[0], v[1], v[2], 1.0 + c])
}
/// The turn that brings one direction to another, and what is beside it as near as it goes.
fn turn((from, aside): (V, V), (to, new): (V, V)) -> Q {
    let first = swing(from, to);
    let (old, new) = (unit(beside(turned(first, aside), to)), unit(beside(new, to)));
    let angle = dot(cross(old, new), to).atan2(dot(old, new));
    times(about(to, angle.to_degrees()), first)
}

/// A turn, and where a place goes with it.
#[derive(Clone, Copy)]
struct Move {
    q: Q,
    /// Half of what is added, times the turn: together they blend without the body losing
    /// volume where it bends.
    d: Q,
}

impl Move {
    fn new(q: Q, from: V, to: V) -> Self {
        let t = sub(to, turned(q, from));
        Self { q, d: times([t[0], t[1], t[2], 0.0], q).map(|v| v / 2.0) }
    }
    fn place(&self, p: V) -> V {
        let [x, y, z, w] = self.d;
        let back = [-self.q[0], -self.q[1], -self.q[2], self.q[3]];
        let t = times([x, y, z, w], back);
        add(turned(self.q, p), mul([t[0], t[1], t[2]], 2.0))
    }
}

/// How far each joint of the fingers is bent, from the thumb to the little finger, in degrees.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Grip {
    #[default]
    Relaxed,
    Open,
    Fist,
    Pointing,
    Holding,
}

impl Grip {
    pub const ALL: [Grip; 5] = [Grip::Relaxed, Grip::Open, Grip::Fist, Grip::Pointing, Grip::Holding];

    pub fn name(self) -> &'static str {
        match self {
            Grip::Relaxed => "Relaxed",
            Grip::Open => "Open",
            Grip::Fist => "Fist",
            Grip::Pointing => "Pointing",
            Grip::Holding => "Holding something",
        }
    }

    fn closed(self) -> bool {
        matches!(self, Grip::Fist | Grip::Pointing)
    }

    fn bends(self) -> [[f32; 3]; 5] {
        const IN: [f32; 3] = [78.0, 95.0, 60.0];
        const THUMB: [f32; 3] = [0.0, 8.0, 30.0];
        match self {
            Grip::Relaxed => [[6.0, 8.0, 12.0], [14.0, 20.0, 12.0], [20.0, 25.0, 14.0], [25.0, 28.0, 16.0], [28.0, 30.0, 18.0]],
            Grip::Open => [[0.0; 3]; 5],
            Grip::Fist => [THUMB, IN, IN, IN, IN],
            Grip::Pointing => [THUMB, [2.0, 4.0, 2.0], IN, IN, IN],
            Grip::Holding => [[15.0, 15.0, 20.0], [38.0, 42.0, 28.0], [42.0, 44.0, 28.0], [46.0, 46.0, 28.0], [50.0, 48.0, 28.0]],
        }
    }
}

/// Fingers as they were in a photo, in whole degrees, from the thumb to the little finger. All
/// are measured from the open hand of the figure.
#[derive(Clone, Copy, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Fingers {
    /// How far each is bent towards the palm, at its three joints.
    pub bent: [[f32; 3]; 5],
    /// How far each goes to the side of the thumb.
    pub aside: [f32; 5],
    /// The same for the thumb's second bone, which moves more freely than those of the fingers.
    #[serde(default)]
    pub thumb: f32,
}

/// The hand's own directions: along it, to the side of the thumb, and out of the palm.
#[derive(Clone, Copy)]
struct Palm {
    along: V,
    thumb: V,
    out: V,
}

impl Palm {
    /// From the wrist and the first joints of the fingers.
    fn of(i: usize, wrist: V, index: V, middle: V, little: V) -> Self {
        let along = unit(sub(middle, wrist));
        let thumb = unit(beside(sub(index, little), along));
        Self { along, thumb, out: mul(cross(along, thumb), if i == 0 { 1.0 } else { -1.0 }) }
    }
    /// The two angles of a direction, in degrees: towards the palm, and to the thumb's side.
    fn angles(&self, v: V) -> [f32; 2] {
        [dot(v, self.out).atan2(dot(v, self.along)), dot(v, self.thumb).clamp(-1.0, 1.0).asin()].map(f32::to_degrees)
    }
    fn way(&self, [bent, aside]: [f32; 2]) -> V {
        let ((s, c), (up, flat)) = (bent.to_radians().sin_cos(), aside.to_radians().sin_cos());
        add(mul(add(mul(self.along, c), mul(self.out, s)), flat), mul(self.thumb, up))
    }
    /// What a finger that points there bends about.
    fn hinge(&self, finger: usize, way: V) -> V {
        // The thumb closes over the others.
        let inwards = if finger == 0 { sub(mul(self.out, 0.6), self.thumb) } else { self.out };
        unit(cross(way, inwards))
    }
}

/// How a hand is held, from 21 points in the order of Google's Hand Landmarker: its fingers, and
/// where it points and where its thumb's side is.
pub(crate) fn held(f: &Figure, i: usize, at: &[V; 21]) -> (Fingers, V, V) {
    let rest = Rest::of(f);
    let own = Palm::of(i, rest.wrist(i), rest.finger(i, 1, 0), rest.finger(i, 2, 0), rest.finger(i, 4, 0));
    let new = Palm::of(i, at[0], at[5], at[9], at[17]);
    let mut all = Fingers::default();
    for finger in 0..5 {
        let p = |n: usize| at[1 + finger * 4 + n];
        let part = [0, 1, 2].map(|n| unit(sub(p(n + 1), p(n))));
        let first = unit(sub(rest.finger(i, finger, 1), rest.finger(i, finger, 0)));
        let second = unit(sub(rest.finger(i, finger, 2), rest.finger(i, finger, 1)));
        // The hinge goes along when the finger bends at its base, just as in the figure.
        let hinge = own.hinge(finger, first);
        let over = |v: V| add(add(mul(new.along, dot(v, own.along)), mul(new.thumb, dot(v, own.thumb))), mul(new.out, dot(v, own.out)));
        let now = turned(swing(over(first), part[0]), over(hinge));
        let bend = |h: V, a: V, b: V| dot(cross(a, b), h).atan2(dot(a, b)).to_degrees();
        if finger == 0 {
            // Its base is another place in Google's model than in the figure. So the figure's thumb
            // reaches for the same knuckle, and goes on from there as in the photo.
            let base = rest.wrist(i);
            let back = |v: V| add(add(mul(own.along, dot(v, new.along)), mul(own.thumb, dot(v, new.thumb))), mul(own.out, dot(v, new.out)));
            let large = len(sub(rest.finger(i, 2, 0), base)) / len(sub(at[9], at[0])).max(1e-6);
            let knuckle = add(base, mul(back(sub(at[2], at[0])), large));
            let off = |to: V, from: V| {
                let (a, b) = (own.angles(to), own.angles(from));
                [(a[0] - b[0]).clamp(-90.0, 90.0).round(), (a[1] - b[1]).clamp(-70.0, 70.0).round()]
            };
            let (one, two) = (off(unit(sub(knuckle, rest.finger(i, 0, 0))), first), off(back(part[1]), second));
            let h = new.hinge(0, part[1]);
            all.bent[0] = [one[0], two[0], dot(cross(part[1], part[2]), h).atan2(dot(part[1], part[2])).to_degrees().clamp(-15.0, 80.0).round()];
            (all.aside[0], all.thumb) = (one[1], two[1]);
            continue;
        }
        let (a, b) = (new.angles(part[0]), own.angles(first));
        // As far as a hand can.
        all.bent[finger] = [
            (a[0] - b[0]).clamp(-30.0, 95.0).round(),
            (bend(now, part[0], part[1]) - bend(hinge, first, second)).clamp(-8.0, 110.0).round(),
            bend(now, part[1], part[2]).clamp(-8.0, 80.0).round(),
        ];
        // A finger that is folded in can't go aside.
        let free = (1.0 - all.bent[finger][0].max(0.0) / 90.0).max(0.0);
        all.aside[finger] = ((a[1] - b[1]) * free).clamp(-25.0, 25.0).round();
    }
    (all, new.along, new.thumb)
}

/// How far the wrist gives way: towards the palm and back, and to the thumb's side and away.
pub(crate) const WRIST: [f32; 2] = [80.0, 35.0];

/// Which way the hinge of a limb points: across the bend, or where it would be if it was straight.
fn hinge(upper: V, lower: V, straight: V) -> V {
    let across = cross(upper, lower);
    let bent = ((len(across) - 0.08) / 0.3).clamp(0.0, 1.0);
    let both = add(mul(unit(across), bent), mul(straight, 1.0 - bent));
    if len(both) > 0.05 { unit(both) } else { straight }
}

/// The hand that goes on along the arm, with the thumb in front or on top.
fn straight(f: &Figure, i: usize, own: &Palm) -> Q {
    let front = add(turned(f.trunk().1, [0.0, 0.0, 1.0]), mul(f.pose.back, 0.45));
    turn((own.along, own.thumb), (f.pose.arms[i][1], front))
}

/// First towards the palm, then to the thumb's side.
fn bent(own: &Palm, [palm, side]: [f32; 2]) -> Q {
    times(about(unit(cross(own.along, own.thumb)), side), about(unit(cross(own.along, own.out)), palm))
}

impl Figure {
    fn palm(&self, i: usize) -> Palm {
        let r = Rest::of(self);
        Palm::of(i, r.wrist(i), r.finger(i, 1, 0), r.finger(i, 2, 0), r.finger(i, 4, 0))
    }

    /// Where the hand points, and how long it is up to the knuckles.
    pub(crate) fn hand(&self, i: usize) -> (V, f32) {
        let (own, r) = (self.palm(i), Rest::of(self));
        let twist = times(about(self.pose.arms[i][1], self.pose.palms[i] * if i == 0 { 1.0 } else { -1.0 }), straight(self, i, &own));
        (turned(times(twist, bent(&own, self.pose.wrists[i])), own.along), len(sub(r.finger(i, 2, 0), r.wrist(i))))
    }

    /// Bends the wrist until the hand points there, as far as it can. The arm stays.
    pub(crate) fn point(&mut self, i: usize, to: V) {
        let own = self.palm(i);
        let twist = times(about(self.pose.arms[i][1], self.pose.palms[i] * if i == 0 { 1.0 } else { -1.0 }), straight(self, i, &own));
        let [x, y, z, w] = twist;
        let v = turned([-x, -y, -z, w], to);
        let palm = dot(v, own.out).clamp(-1.0, 1.0).asin();
        let side = dot(v, own.thumb).atan2(dot(v, own.along));
        self.pose.wrists[i] = limited([palm, side].map(f32::to_degrees));
    }

    /// Turns the forearm and bends the wrist until the hand points along `to`, with its thumb's
    /// side at `thumb`.
    pub(crate) fn hold(&mut self, i: usize, to: V, thumb: V) {
        let own = self.palm(i);
        let (l, base) = (self.pose.arms[i][1], straight(self, i, &own));
        let thumb = unit(beside(thumb, to));
        // Both, as the hand sees them before the forearm turns.
        let [x, y, z, w] = base;
        let own_way = |v: V| {
            let v = turned([-x, -y, -z, w], v);
            [dot(v, own.along), dot(v, own.thumb), dot(v, own.out)]
        };
        let (a, t) = (own_way(to), own_way(thumb));
        // The bends leave the thumb's side at (-sin, cos, 0), so its part along the arm says how
        // far the hand goes aside, and the rest how far the forearm is turned.
        let side = (-t[0]).clamp(-1.0, 1.0).asin();
        let turn = t[2].atan2(t[1]);
        let (sin, cos) = turn.sin_cos();
        // Where the hand points once the forearm is turned back.
        let out = a[2] * cos - a[1] * sin;
        let flat = (a[0] * side.cos() + (a[1] * cos + a[2] * sin) * side.sin()).clamp(-1.0, 1.0);
        let palm = out.atan2(flat);
        debug_assert!((len(l) - 1.0).abs() < 1e-2);
        self.pose.palms[i] = turn.to_degrees().round();
        self.pose.wrists[i] = limited([palm, side].map(f32::to_degrees));
    }
}

fn limited(wrist: [f32; 2]) -> [f32; 2] {
    std::array::from_fn(|k| wrist[k].clamp(-WRIST[k], WRIST[k]).round())
}

fn moves(f: &Figure) -> Vec<Move> {
    let (rest, p, pose) = (Rest::of(f), f.points(), &f.pose);
    const UP: V = [0.0, 1.0, 0.0];
    const FRONT: V = [0.0, 0.0, 1.0];
    let still = Move::new([0.0, 0.0, 0.0, 1.0], [0.0; 3], [0.0; 3]);
    let mut all = vec![still; BONES];
    let (hips, chest) = f.trunk();
    let head = turn((UP, FRONT), (pose.head, f.gaze()));
    all[HIPS] = Move::new(hips, rest.hips, p.hips);
    // One after the other from the hips to the neck, and on to the head. What is missing at the
    // end is shared between them.
    let mut chain = |first: usize, marks: &[V], start: V, end: V, turns: &[Q]| {
        let mut at = vec![start];
        for (i, q) in turns.iter().enumerate() {
            at.push(add(at[i], turned(*q, sub(marks[i + 1], marks[i]))));
        }
        let missing = sub(end, at[turns.len()]);
        for (i, q) in turns.iter().enumerate() {
            let share = (i + 1) as f32 / turns.len() as f32;
            all[first + i] = Move::new(*q, marks[i + 1], add(at[i + 1], mul(missing, share)));
        }
    };
    let low = Move::new(hips, rest.hips, p.hips).place(rest.marks[0]);
    chain(1, &rest.marks[..6], low, p.neck, &[0.12, 0.35, 0.65, 0.9, 1.0].map(|t| between(hips, chest, t)));
    let skull = Move::new(head, rest.head, p.head);
    chain(6, &rest.marks[5..9], p.neck, skull.place(rest.marks[8]), &[0.25, 0.55, 0.85].map(|t| between(chest, head, t)));
    all[HEAD] = skull;
    for i in 0..2 {
        let own = side(i);
        // The arm.
        let (s0, e0, w0) = (rest.shoulder(i), rest.elbow(i), rest.wrist(i));
        let (u0, l0) = (unit(sub(e0, s0)), unit(sub(w0, e0)));
        let h0 = unit(cross(u0, l0));
        let [u, l] = pose.arms[i];
        let free = times(swing(turned(chest, u0), u), chest);
        let h = hinge(u, l, turned(free, h0));
        let (upper, lower) = (turn((u0, h0), (u, h)), turn((l0, h0), (l, h)));
        // The hand goes on along the arm, with the thumb in front or on top.
        let own_palm = Palm::of(i, w0, rest.finger(i, 1, 0), rest.finger(i, 2, 0), rest.finger(i, 4, 0));
        let Palm { along, thumb, out: palm } = own_palm;
        // Turned with the forearm, and then bent at the wrist.
        let twist = times(about(l, pose.palms[i] * if i == 0 { 1.0 } else { -1.0 }), straight(f, i, &own_palm));
        let hand = times(twist, bent(&own_palm, pose.wrists[i]));
        all[own + SHOULDER] = Move::new(between(chest, free, 0.35), s0, p.shoulders[i]);
        all[own + ARM] = Move::new(between(free, upper, 0.5), s0, p.shoulders[i]);
        all[own + ARM + 1] = Move::new(upper, s0, p.shoulders[i]);
        all[own + FORE] = Move::new(between(lower, twist, 0.3), e0, p.elbows[i]);
        all[own + FORE + 1] = Move::new(between(lower, twist, 0.7), e0, p.elbows[i]);
        // As the forearm's bones only turn about it, it still ends at the wrist.
        all[own + HAND] = Move::new(hand, w0, p.hands[i]);
        if let Some(fingers) = &pose.fingers[i] {
            for finger in 0..5 {
                let bone = |part: usize| unit(sub(rest.finger(i, finger, part + 1), rest.finger(i, finger, part)));
                // A bone that is turned by itself, and not only at a hinge.
                let free = |part: usize, aside: f32| {
                    let [a, b] = own_palm.angles(bone(part));
                    times(hand, swing(bone(part), own_palm.way([a + fingers.bent[finger][part], b + aside])))
                };
                let at = rest.finger(i, finger, 0);
                let mut before = Move::new(free(0, fingers.aside[finger]), at, all[own + HAND].place(at));
                all[own + FINGERS + finger * 3] = before;
                let mut next = 1;
                if finger == 0 {
                    let at = rest.finger(i, 0, 1);
                    before = Move::new(free(1, fingers.thumb), at, before.place(at));
                    all[own + FINGERS + 1] = before;
                    next = 2;
                }
                let axis = own_palm.hinge(finger, bone(next - 1));
                for part in next..3 {
                    let at = rest.finger(i, finger, part);
                    before = Move::new(times(before.q, about(axis, fingers.bent[finger][part])), at, before.place(at));
                    all[own + FINGERS + finger * 3 + part] = before;
                }
            }
        }
        for (finger, bends) in pose.hands[i].bends().into_iter().enumerate().rev().filter(|_| pose.fingers[i].is_none()) {
            let to = unit(sub(rest.finger(i, finger, 2), rest.finger(i, finger, 0)));
            // The thumb closes over the others.
            let inwards = if finger == 0 { unit(sub(mul(palm, 0.6), thumb)) } else { palm };
            let axis = unit(cross(to, inwards));
            let mut before = all[own + HAND];
            if finger == 0 && pose.hands[i].closed() {
                // Across the bent middle finger.
                let base = rest.finger(i, 0, 0);
                let second = all[own + FINGERS + 2 * 3 + 1];
                let over = [1, 2].map(|part| second.place(rest.finger(i, 2, part)));
                let goal = add(mul(add(over[0], over[1]), 0.5), mul(turned(hand, add(palm, mul(along, 0.4))), 0.016 * rest.size));
                let from = before.place(base);
                before = Move::new(times(swing(turned(hand, to), unit(sub(goal, from))), hand), base, from);
            }
            for (part, degrees) in bends.into_iter().enumerate() {
                let at = rest.finger(i, finger, part);
                before = Move::new(times(before.q, about(axis, degrees)), at, before.place(at));
                all[own + FINGERS + finger * 3 + part] = before;
            }
        }
        // The leg.
        let (s0, k0, a0) = (rest.hip(i), rest.knee(i), rest.ankle(i));
        let (u0, l0) = (unit(sub(k0, s0)), unit(sub(a0, k0)));
        const ACROSS: V = [1.0, 0.0, 0.0];
        let [u, l] = pose.legs[i];
        let free = times(swing(turned(hips, u0), u), hips);
        let h = hinge(u, l, turned(free, ACROSS));
        let (upper, lower) = (turn((u0, ACROSS), (u, h)), turn((l0, ACROSS), (l, h)));
        all[own + LEG] = Move::new(between(free, upper, 0.5), s0, p.hip[i]);
        all[own + LEG + 1] = Move::new(upper, s0, p.hip[i]);
        all[own + SHIN] = Move::new(lower, k0, p.knees[i]);
        let foot = turn((unit([0.0, -0.1, 1.0]), ACROSS), (pose.feet[i], turned(lower, ACROSS)));
        all[own + FOOT] = Move::new(foot, a0, p.feet[i]);
    }
    all
}

/// The body in its pose, ready to be drawn.
pub struct Body {
    pub at: Vec<V>,
    /// Which way the surface faces at each corner.
    pub to: Vec<V>,
    /// From 0.5 on there is the suit, and below 0 an eye.
    pub suit: Vec<f32>,
}

pub fn faces() -> &'static [[u16; 3]] {
    &file().faces
}

pub fn body(f: &Figure) -> Body {
    let file = file();
    let moves = moves(f);
    let mut still = blended(f, 0..file.bones.len());
    if !f.sizes.are_usual() {
        let usual = Sized { rest: Rest::of(&Figure { sizes: Sizes::default(), ..*f }), of: &f.sizes };
        still.iter_mut().zip(file.bones.iter().zip(&file.much)).for_each(|(p, (b, w))| *p = usual.place(*p, &Parts::of(b, w)));
    }
    // Where each upper arm begins and goes, how long it is, and how far it has left its place in
    // the resting body: 1 from a right angle on.
    let (rest, points, chest) = (Rest::of(f), f.points(), f.trunk().1);
    let arms = [0, 1].map(|i| {
        let bone = sub(rest.elbow(i), rest.shoulder(i));
        let way = f.pose.arms[i][0];
        (points.shoulders[i], way, len(bone), (1.0 - dot(turned(chest, unit(bone)), way)).clamp(0.0, 1.0).sqrt())
    });
    let at: Vec<V> = still
        .into_iter()
        .zip(file.bones.iter().zip(&file.much))
        .map(|(p, (bones, much))| {
            let first = moves[bones[0] as usize].q;
            let mut sum = Move { q: [0.0; 4], d: [0.0; 4] };
            for (b, w) in bones.iter().zip(much).filter(|(_, w)| **w > 0) {
                let m = &moves[*b as usize];
                let w = if (0..4).map(|i| m.q[i] * first[i]).sum::<f32>() < 0.0 { -(*w as f32) } else { *w as f32 };
                (0..4).for_each(|i| {
                    sum.q[i] += m.q[i] * w;
                    sum.d[i] += m.d[i] * w;
                });
            }
            let l = sum.q.iter().map(|v| v * v).sum::<f32>().sqrt();
            let round = Move { q: sum.q.map(|v| v / l), d: sum.d.map(|v| v / l) }.place(p);
            // That way keeps the volume so well that a shoulder swells when its arm goes down or
            // back. The plain mean of the places is flatter there, and still a little too thick.
            let all = bones.iter().zip(much).filter(|(_, w)| **w > 0);
            let part = |i: usize| all.clone().filter(|(b, _)| (side(i) + SHOULDER..=side(i) + ARM + 1).contains(&(**b as usize))).map(|(_, w)| *w as f32 / 255.0).sum::<f32>().min(1.0);
            let Some((i, share)) = [0, 1].map(|i| (i, part(i))).into_iter().find(|p| p.1 > 0.0) else { return round };
            let whole = all.clone().map(|(_, w)| *w as f32).sum::<f32>();
            let flat = all.clone().fold([0.0; 3], |sum, (b, w)| add(sum, mul(moves[*b as usize].place(p), *w as f32 / whole)));
            let at = add(mul(round, 1.0 - share), mul(flat, share));
            let (from, way, long, moved) = arms[i];
            let along = dot(sub(at, from), way) / long;
            let near = (1.0 - along.abs() / 0.6).max(0.0);
            let axis = add(from, mul(way, along.max(0.0) * long));
            add(at, mul(sub(axis, at), share * moved * near * 0.3))
        })
        .collect();
    let mut to = vec![[0.0; 3]; at.len()];
    for face in &file.faces {
        let [a, b, c] = face.map(|i| at[i as usize]);
        let n = cross(sub(b, a), sub(c, a));
        face.iter().for_each(|i| to[*i as usize] = add(to[*i as usize], n));
    }
    let suit = file.suit.iter().zip(&file.eyes).map(|(s, e)| if *e > 0 { -1.0 } else { *s as f32 / 255.0 }).collect();
    Body { at, to: to.into_iter().map(unit).collect(), suit }
}

impl Figure {
    /// How the hips and the chest are turned.
    pub(crate) fn trunk(&self) -> (Q, Q) {
        let of = |front: V| turn(([0.0, 1.0, 0.0], [0.0, 0.0, 1.0]), (self.pose.back, front));
        (of(self.pose.hips_to), of(self.pose.chest_to))
    }

    pub(crate) fn turned(q: Q, v: V) -> V {
        turned(q, v)
    }
}

/// The 21 points that Google's Hand Landmarker would give for this hand. The tips go straight on.
#[cfg(test)]
pub(crate) fn seen_hand(f: &Figure, i: usize) -> [V; 21] {
    let (all, rest) = (moves(f), Rest::of(f));
    let own = side(i);
    let mut at = [all[own + HAND].place(rest.wrist(i)); 21];
    for finger in 0..5 {
        for part in 0..3 {
            at[1 + finger * 4 + part] = all[own + FINGERS + finger * 3 + part].place(rest.finger(i, finger, part));
        }
        let [a, b] = [1, 2].map(|part| rest.finger(i, finger, part));
        at[4 + finger * 4] = all[own + FINGERS + finger * 3 + 2].place(add(b, sub(b, a)));
    }
    at
}
