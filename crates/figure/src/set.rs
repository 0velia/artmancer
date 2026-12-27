//! What mannequins stand on and in front of: a ground, walls and simple shapes, all seen by one
//! eye. In the world, x goes to the right, y up, and the eye looks along -z. The ground is at 0.

use std::sync::Arc;

use super::{Figure, V, add, body, cross, dot, draw::Lamp, len, mix, mul, sub, unit};
use image::{GrayImage, RgbImage, RgbaImage};
use serde::{Deserialize, Serialize};

/// From where a scene is seen. Usually straight ahead, so that whatever is upright stays upright.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Eye {
    /// In pixels of the picture: what is straight ahead, and as high as the eye.
    pub middle: f32,
    pub horizon: f32,
    /// So many pixels has one metre, one metre away.
    pub lens: f32,
    /// How high the eye is above the ground, in metres.
    pub high: f32,
    /// Where it stands: to the right, and further into the scene, in metres.
    #[serde(default)]
    pub at: [f32; 2],
    /// Turned to the left, and looking down, in degrees.
    #[serde(default)]
    pub turn: f32,
    #[serde(default)]
    pub tilt: f32,
}

/// Nobody stands nearer or further away than this.
const NEAR: f32 = 0.8;
const LAST: f32 = 60.0;

impl Eye {
    /// Where a place in the world is seen.
    pub fn see(&self, p: V) -> [f32; 2] {
        let q = self.inside(sub(p, self.at()));
        let k = self.lens / (-q[2]).max(0.05);
        [self.middle + q[0] * k, self.horizon - q[1] * k]
    }

    pub fn at(&self) -> V {
        [self.at[0], self.high, -self.at[1]]
    }

    /// A direction as the eye has it, and back into the world.
    fn inside(&self, v: V) -> V {
        let v = round(v, -self.turn);
        let (s, c) = self.tilt.to_radians().sin_cos();
        [v[0], v[1] * c - v[2] * s, v[2] * c + v[1] * s]
    }
    fn outside(&self, v: V) -> V {
        let (s, c) = self.tilt.to_radians().sin_cos();
        round([v[0], v[1] * c + v[2] * s, v[2] * c - v[1] * s], self.turn)
    }

    /// Where a direction in the world points for this eye: to the right, up, and to the viewer.
    pub fn points(&self, way: V) -> V {
        self.inside(way)
    }

    /// The corners of a picture this large, held up so far in front of the eye.
    pub fn frame(&self, [w, h]: [f32; 2], far: f32) -> [V; 4] {
        [[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]].map(|p| add(self.at(), mul(self.way(p), far)))
    }

    /// How far in front of the eye a place is.
    pub fn far(&self, p: V) -> f32 {
        -self.inside(sub(p, self.at()))[2]
    }

    /// Whether it looks straight ahead, as for a photo with a ground.
    pub fn is_level(&self) -> bool {
        self.tilt.abs() < 0.01
    }

    /// Where the ground ends in the picture.
    pub fn skyline(&self) -> f32 {
        self.horizon - self.lens * self.tilt.clamp(-89.0, 89.0).to_radians().tan()
    }

    /// Goes around a place, which stays where it is in the picture.
    pub fn orbit(&self, around: V, turn: f32, tilt: f32) -> Self {
        let from = self.inside(sub(around, self.at()));
        let new = Self { turn: (self.turn + turn + 540.0).rem_euclid(360.0) - 180.0, tilt: (self.tilt + tilt).clamp(-30.0, 89.9), ..*self };
        let new = new.placed(sub(around, new.outside(from)));
        // Not from below the ground.
        if new.high < 0.1 && new.high < self.high { Self { turn: new.turn, ..*self }.placed(sub(around, Self { turn: new.turn, ..*self }.outside(from))) } else { new }
    }

    /// Goes nearer to a place, or away from it.
    pub fn nearer(&self, to: V, times: f32) -> Self {
        let from = sub(to, self.at());
        let far = len(from).max(0.01);
        let new = self.placed(sub(to, mul(from, (far / times).clamp(0.7, 80.0) / far)));
        if new.high < 0.1 { *self } else { new }
    }

    /// Goes aside, by so many pixels at the distance of a place. Then how far that was.
    pub fn aside(&self, [x, y]: [f32; 2], place: V) -> (Self, V) {
        let k = self.far(place).max(0.5) / self.lens;
        let mut by = self.outside([-x * k, y * k, 0.0]);
        by[1] = by[1].max(0.1 - self.high);
        (self.placed(add(self.at(), by)), by)
    }

    fn placed(&self, at: V) -> Self {
        Self { at: [at[0], -at[2]], high: at[1], ..*self }
    }

    /// Looks at this place from so far away, with the place in the middle of a picture this large.
    pub fn looking(&self, to: V, far: f32, turn: f32, tilt: f32, [w, h]: [f32; 2]) -> Self {
        let new = Self { turn, tilt, ..*self };
        let from = [(w / 2.0 - self.middle) / self.lens * far, (self.horizon - h / 2.0) / self.lens * far, -far];
        let at = sub(to, new.outside(from));
        new.placed([at[0], at[1].max(0.1), at[2]])
    }

    /// The way from the eye to a place on the ground plan, as an angle.
    pub fn bearing(&self, at: [f32; 2]) -> f32 {
        let (x, far) = (at[0] - self.at[0], at[1] - self.at[1]);
        if x.hypot(far) < 1e-3 { self.turn } else { (-x).atan2(far).to_degrees() }
    }

    /// The way from the eye through a pixel. One step of it is one metre further away.
    fn way(&self, [x, y]: [f32; 2]) -> V {
        self.outside([(x - self.middle) / self.lens, (self.horizon - y) / self.lens, -1.0])
    }

    /// The place at this height that is seen here, to the right and further away, in metres.
    pub fn floor(&self, pixel: [f32; 2], up: f32) -> [f32; 2] {
        let way = self.way(pixel);
        let down = -way[1] / (self.high - up);
        let far = if down > 0.0 { (1.0 / down).clamp(NEAR, LAST) } else { LAST };
        // Where it sees no ground at all, not the way up into the sky.
        let far = far.min(LAST / way[0].hypot(way[2]).max(1e-3));
        self.plan(add(self.at(), mul(way, far)))
    }

    fn plan(&self, p: V) -> [f32; 2] {
        [p[0], -p[2]]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Form {
    Wall,
    Box,
    Cylinder,
    Ramp,
    Stairs,
    /// Drawn with corners: a piece of ground, which can have a height, and a piece of wall.
    Area,
    Panel,
}

/// The most corners that one shape can have.
pub const CORNERS: usize = 16;

/// The corners of a drawn shape, seen from its middle: to the right, and to the viewer or up.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Outline {
    points: [[f32; 2]; CORNERS],
    count: usize,
}

impl Outline {
    pub fn new(points: &[[f32; 2]]) -> Self {
        let mut all = [[0.0; 2]; CORNERS];
        let count = points.len().min(CORNERS);
        all[..count].copy_from_slice(&points[..count]);
        Self { points: all, count }
    }

    pub fn corners(&self) -> &[[f32; 2]] {
        &self.points[..self.count.min(CORNERS)]
    }

    fn edges(&self) -> impl Iterator<Item = ([f32; 2], [f32; 2])> + '_ {
        let all = self.corners();
        all.iter().enumerate().map(|(i, a)| (*a, all[(i + 1) % all.len()]))
    }

    fn has(&self, [x, y]: [f32; 2]) -> bool {
        self.edges().filter(|(a, b)| (a[1] > y) != (b[1] > y) && x < (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]) + a[0]).count() % 2 == 1
    }

    /// Where a line meets the shape first. It lies flat between `low` and `high` of the third
    /// direction.
    fn hit(&self, from: V, way: V, low: f32, high: f32) -> Option<(f32, V)> {
        let mut best: Option<(f32, V)> = None;
        let mut take = |t: f32, n: V| {
            if t > 1e-4 && best.is_none_or(|b| t < b.0) {
                best = Some((t, n));
            }
        };
        for (at, n) in [(low, -1.0), (high, 1.0)] {
            if way[2] * n < -1e-7 {
                let t = (at - from[2]) / way[2];
                if self.has([from[0] + way[0] * t, from[1] + way[1] * t]) {
                    take(t, [0.0, 0.0, n]);
                }
            }
        }
        for (a, b) in self.edges() {
            let (ex, ey) = (b[0] - a[0], b[1] - a[1]);
            let d = way[0] * ey - way[1] * ex;
            if d.abs() < 1e-9 {
                continue;
            }
            let (ox, oy) = (a[0] - from[0], a[1] - from[1]);
            let (t, u) = ((ox * ey - oy * ex) / d, (ox * way[1] - oy * way[0]) / d);
            if (0.0..=1.0).contains(&u) && (low..=high).contains(&(from[2] + way[2] * t)) {
                let n = unit([ey, -ex, 0.0]);
                take(t, if dot(n, way) > 0.0 { mul(n, -1.0) } else { n });
            }
        }
        best
    }
}

impl Form {
    /// Those that are ready. The others are drawn.
    pub const ALL: [Form; 5] = [Form::Wall, Form::Box, Form::Cylinder, Form::Ramp, Form::Stairs];

    pub fn name(self) -> &'static str {
        match self {
            Form::Wall => "Wall",
            Form::Box => "Box",
            Form::Cylinder => "Cylinder",
            Form::Ramp => "Ramp",
            Form::Stairs => "Stairs",
            Form::Area => "Area",
            Form::Panel => "Wall",
        }
    }
}

/// Where something stands: to the right, and how far away. In metres.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Stand {
    pub at: [f32; 2],
    /// How high it hangs above what is below it.
    pub up: f32,
    /// How large a mannequin is, against its usual size.
    pub tall: f32,
}

impl Stand {
    pub fn new(at: [f32; 2]) -> Self {
        Self { at, up: 0.0, tall: 1.0 }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Solid {
    pub form: Form,
    /// Width, height and depth in metres.
    pub size: V,
    /// In degrees, as seen from above.
    pub turn: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub outline: Option<Outline>,
}

const STEPS: usize = 4;

impl Solid {
    pub fn new(form: Form) -> Self {
        let (size, turn) = match form {
            Form::Wall => ([5.0, 2.7, 0.12], 0.0),
            Form::Box => ([0.55, 0.45, 0.55], 25.0),
            Form::Cylinder => ([0.6, 0.75, 0.6], 0.0),
            Form::Ramp => ([1.2, 0.6, 1.8], 35.0),
            Form::Stairs => ([1.4, 0.72, 1.2], 25.0),
            Form::Area | Form::Panel => ([1.0, 0.02, 0.02], 0.0),
        };
        Self { form, size, turn, outline: None }
    }

    /// Its corners go along.
    pub fn resize(&mut self, new: V) {
        let new = new.map(|v| v.clamp(0.01, 60.0));
        if let Some(o) = &mut self.outline {
            let k = if self.form == Form::Area { [new[0] / self.size[0], new[2] / self.size[2]] } else { [new[0] / self.size[0], new[1] / self.size[1]] };
            o.points.iter_mut().for_each(|p| *p = [p[0] * k[0], p[1] * k[1]]);
        }
        self.size = new;
    }

    /// Numbers from a file can be anything.
    pub fn is_fine(&self) -> bool {
        let drawn = matches!(self.form, Form::Area | Form::Panel);
        self.size.iter().all(|v| (0.005..200.0).contains(v)) && self.turn.is_finite() && drawn == self.outline.is_some() && self.outline.is_none_or(|o| (3..=CORNERS).contains(&o.count) && o.points.iter().flatten().all(|v| v.is_finite()))
    }

    /// How high it is at this place, seen from its middle, if it is there at all.
    fn top(&self, [x, z]: [f32; 2]) -> Option<f32> {
        let [w, h, d] = self.size;
        if x.abs() > w / 2.0 || z.abs() > d / 2.0 {
            return None;
        }
        // From 0 in front to 1 behind.
        let back = 0.5 - z / d;
        match self.form {
            Form::Area => self.outline?.has([x, z]).then_some(h),
            // Nobody stands on it.
            Form::Panel => None,
            Form::Wall | Form::Box => Some(h),
            Form::Cylinder => ((x / w).hypot(z / d) <= 0.5).then_some(h),
            Form::Ramp => Some(h * back),
            Form::Stairs => Some(h * ((back * STEPS as f32).floor() + 1.0).min(STEPS as f32) / STEPS as f32),
        }
    }

    /// Where a line meets it first, in steps of `way`, and which way the surface faces there.
    fn hit(&self, from: V, way: V) -> Option<(f32, V)> {
        let [w, h, d] = self.size;
        let block = |low: V, high: V, slope: Option<(V, f32)>| {
            let mut planes = Vec::with_capacity(7);
            for i in 0..3 {
                let mut n = [0.0; 3];
                n[i] = 1.0;
                planes.push((n, high[i]));
                n[i] = -1.0;
                planes.push((n, -low[i]));
            }
            planes.extend(slope);
            let (mut near, mut end, mut face) = (f32::MIN, f32::MAX, [0.0; 3]);
            for (n, far) in planes {
                let (along, left) = (dot(n, way), far - dot(n, from));
                if along.abs() < 1e-7 {
                    if left < 0.0 {
                        return None;
                    }
                } else if along < 0.0 {
                    if left / along > near {
                        (near, face) = (left / along, n);
                    }
                } else {
                    end = end.min(left / along);
                }
            }
            (near < end && near > 1e-4).then_some((near, face))
        };
        let (low, high) = ([-w / 2.0, 0.0, -d / 2.0], [w / 2.0, h, d / 2.0]);
        match self.form {
            Form::Area => {
                // Its flat side looks up: what is up here is the third direction there.
                let flat = |v: V| [v[0], v[2], v[1]];
                self.outline?.hit(flat(from), flat(way), 0.0, h).map(|(t, n)| (t, flat(n)))
            }
            Form::Panel => self.outline?.hit(from, way, -d / 2.0, d / 2.0),
            Form::Wall | Form::Box => block(low, high, None),
            Form::Ramp => {
                // From the ground in front up to the top behind.
                let n = unit([0.0, d, h]);
                block(low, high, Some((n, dot(n, [0.0, 0.0, d / 2.0]))))
            }
            Form::Stairs => (0..STEPS)
                .filter_map(|i| {
                    let part = |n: usize| n as f32 / STEPS as f32;
                    block(low, [w / 2.0, h * part(i + 1), d / 2.0 - d * part(i)], None)
                })
                .min_by(|a, b| a.0.total_cmp(&b.0)),
            Form::Cylinder => {
                let (rx, rz) = (w / 2.0, d / 2.0);
                let (o, v) = ([from[0] / rx, from[2] / rz], [way[0] / rx, way[2] / rz]);
                let (a, b, c) = (v[0] * v[0] + v[1] * v[1], o[0] * v[0] + o[1] * v[1], o[0] * o[0] + o[1] * o[1] - 1.0);
                let root = b * b - a * c;
                let side = (a > 1e-9 && root > 0.0).then(|| (-b - root.sqrt()) / a).filter(|t| *t > 1e-4 && (0.0..=h).contains(&(from[1] + way[1] * t)));
                let cap = [(h, 1.0), (0.0, -1.0)].into_iter().filter(|(_, n)| way[1] * n < -1e-7).map(|(y, n)| ((y - from[1]) / way[1], n)).find(|(t, _)| *t > 1e-4 && ((from[0] + way[0] * t) / rx).hypot((from[2] + way[2] * t) / rz) <= 1.0);
                match (side, cap) {
                    (Some(t), c) if c.is_none_or(|c| t < c.0) => Some((t, unit([(from[0] + way[0] * t) / rx / rx, 0.0, (from[2] + way[2] * t) / rz / rz]))),
                    (_, Some((t, n))) => Some((t, [0.0, n, 0.0])),
                    _ => None,
                }
            }
        }
    }
}

fn round(v: V, turn: f32) -> V {
    let (s, c) = turn.to_radians().sin_cos();
    [v[0] * c + v[2] * s, v[1], v[2] * c - v[0] * s]
}

/// A shape at its place.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Block {
    pub solid: Solid,
    pub at: [f32; 2],
    /// How high its lower side is.
    pub up: f32,
}

impl Block {
    fn middle(&self) -> V {
        [self.at[0], self.up, -self.at[1]]
    }

    /// How high it is at a place on the ground.
    fn top(&self, at: [f32; 2]) -> Option<f32> {
        let q = round(sub([at[0], 0.0, -at[1]], self.middle()), -self.solid.turn);
        Some(self.up + self.solid.top([q[0], q[2]])?)
    }

    fn hit(&self, from: V, way: V) -> Option<(f32, V)> {
        let (t, n) = self.solid.hit(round(sub(from, self.middle()), -self.solid.turn), round(way, -self.solid.turn))?;
        Some((t, round(n, self.solid.turn)))
    }

    /// The part of the picture it can be in, as left, top, right and bottom.
    pub fn around(&self, eye: &Eye, [w, h]: [u32; 2]) -> [u32; 4] {
        let [x, y, z] = self.solid.size;
        let corners = (0..8).map(|i| add(round([if i & 1 > 0 { x } else { -x } / 2.0, if i & 2 > 0 { y } else { 0.0 }, if i & 4 > 0 { z } else { -z } / 2.0], self.solid.turn), self.middle()));
        let mut all = [f32::MAX, f32::MAX, f32::MIN, f32::MIN];
        for c in corners {
            if eye.far(c) < 0.1 {
                return [0, 0, w, h];
            }
            let [x, y] = eye.see(c);
            all = [all[0].min(x), all[1].min(y), all[2].max(x), all[3].max(y)];
        }
        let into = |v: f32, most: u32| v.clamp(0.0, most as f32) as u32;
        [into(all[0] - 2.0, w), into(all[1] - 2.0, h), into(all[2] + 3.0, w), into(all[3] + 3.0, h)]
    }
}

impl Block {
    /// A shape with these corners in the picture. An area lies on the ground. A wall stands on it
    /// with its two lowest corners.
    pub fn drawn(form: Form, pixels: &[[f32; 2]], eye: &Eye) -> Option<Self> {
        if pixels.len() < 3 {
            return None;
        }
        let ends = |v: &[[f32; 2]], i: usize| v.iter().fold((f32::MAX, f32::MIN), |(a, b), p| (a.min(p[i]), b.max(p[i])));
        let mut solid = Solid::new(form);
        if form == Form::Area {
            let all: Vec<[f32; 2]> = pixels.iter().map(|p| eye.floor(*p, 0.0)).collect();
            let (x, z) = (ends(&all, 0), ends(&all, 1));
            let at = [(x.0 + x.1) / 2.0, (z.0 + z.1) / 2.0];
            solid.outline = Some(Outline::new(&all.iter().map(|p| [p[0] - at[0], at[1] - p[1]]).collect::<Vec<_>>()));
            (solid.size[0], solid.size[2]) = ((x.1 - x.0).max(0.05), (z.1 - z.0).max(0.05));
            return Some(Self { solid, at, up: 0.0 });
        }
        let mut low: Vec<[f32; 2]> = pixels.to_vec();
        low.sort_by(|a, b| b[1].total_cmp(&a[1]));
        let [mut a, mut b] = [0, 1].map(|i| eye.floor(low[i], 0.0));
        if low[0][0] > low[1][0] {
            (a, b) = (b, a);
        }
        // The upright plane through these two.
        let along = unit([b[0] - a[0], 0.0, a[1] - b[1]]);
        let n = [-along[2], 0.0, along[0]];
        let start = [a[0], 0.0, -a[1]];
        let mut all = Vec::with_capacity(pixels.len());
        for p in pixels {
            let way = eye.way(*p);
            let t = dot(n, sub(start, eye.at())) / dot(n, way);
            if !(0.05..200.0).contains(&t) {
                return None;
            }
            let q = add(eye.at(), mul(way, t));
            all.push([dot(sub(q, start), along), q[1].max(0.0)]);
        }
        let (x, y) = (ends(&all, 0), ends(&all, 1));
        let middle = (x.0 + x.1) / 2.0;
        solid.outline = Some(Outline::new(&all.iter().map(|p| [p[0] - middle, p[1]]).collect::<Vec<_>>()));
        solid.size = [(x.1 - x.0).max(0.05), y.1.max(0.05), 0.04];
        solid.turn = (-along[2]).atan2(along[0]).to_degrees();
        let at = add(start, mul(along, middle));
        Some(Self { solid, at: [at[0], -at[2]], up: 0.0 })
    }

    /// The corners of a drawn shape in the picture. Those of an area lie on the ground.
    pub fn corners(&self, eye: &Eye) -> Vec<[f32; 2]> {
        let lies = self.solid.form == Form::Area;
        self.solid.outline.iter().flat_map(|o| o.corners().to_vec()).map(|[x, y]| eye.see(add(round(if lies { [x, 0.0, y] } else { [x, y, 0.0] }, self.solid.turn), self.middle()))).collect()
    }
}

impl Eye {
    /// The eye that sees a flat rectangle on the ground with these four corners. It stays as
    /// high. `None` if no level eye sees one like that.
    pub fn of_rectangle(&self, p: &[[f32; 2]]) -> Option<Self> {
        let [a, b, c, d] = *p else { return None };
        // Where the longer lines of two sides meet. Sides that run straight to the right meet
        // nowhere.
        let meet = |a: [f32; 2], b: [f32; 2], c: [f32; 2], d: [f32; 2]| {
            let (u, v) = ([b[0] - a[0], b[1] - a[1]], [d[0] - c[0], d[1] - c[1]]);
            let k = u[0] * v[1] - u[1] * v[0];
            let sin = k / (u[0].hypot(u[1]) * v[0].hypot(v[1])).max(1e-6);
            (sin.abs() > 0.012).then(|| {
                let t = ((c[0] - a[0]) * v[1] - (c[1] - a[1]) * v[0]) / k;
                [a[0] + u[0] * t, a[1] + u[1] * t]
            })
        };
        let top = p.iter().map(|p| p[1]).fold(f32::MAX, f32::min);
        let (one, two) = (meet(a, b, d, c), meet(b, c, a, d));
        let mut eye = *self;
        match (one, two) {
            (Some(p), Some(q)) => {
                // Both on the horizon. What is nearer to the picture says it better.
                let far = |v: [f32; 2]| 1.0 / (v[0] - self.middle).hypot(v[1] - a[1]).max(1.0);
                eye.horizon = (p[1] * far(p) + q[1] * far(q)) / (far(p) + far(q));
                let square = -(p[0] - self.middle) * (q[0] - self.middle);
                if square > 0.0 {
                    eye.lens = square.sqrt().clamp(self.lens * 0.35, self.lens * 4.0);
                }
            }
            (Some(p), None) | (None, Some(p)) => eye.horizon = p[1],
            (None, None) => return None,
        }
        (eye.horizon < top - 2.0 && eye.horizon.is_finite()).then_some(eye)
    }
}

/// How high the highest thing here is.
pub fn top(blocks: &[Block], at: [f32; 2]) -> f32 {
    blocks.iter().filter_map(|b| b.top(at)).fold(0.0, f32::max)
}

/// Where the ground, or the top of something, is seen in this pixel.
pub fn floor(eye: &Eye, blocks: &[Block], pixel: [f32; 2]) -> [f32; 2] {
    let way = eye.way(pixel);
    let first = blocks.iter().filter_map(|b| b.hit(eye.at(), way)).min_by(|a, b| a.0.total_cmp(&b.0));
    match first {
        Some((t, n)) if n[1] > 0.5 && (NEAR..LAST).contains(&t) => eye.plan(add(eye.at(), mul(way, t))),
        _ => eye.floor(pixel, 0.0),
    }
}

/// Where a mannequin touches the ground, in pixels of its own picture.
pub fn feet(figure: &Figure) -> [f32; 2] {
    figure.camera().see(lowest(figure)).0
}

/// The middle of what is lowest.
fn lowest(figure: &Figure) -> V {
    let corners = body::body(figure).at;
    let low = corners.iter().map(|p| p[1]).fold(f32::MAX, f32::min);
    let (mut sum, mut count) = ([0.0; 3], 0.0);
    for p in corners.iter().filter(|p| p[1] < low + 0.012) {
        (sum, count) = (add(sum, *p), count + 1.0);
    }
    let middle = mul(sum, 1.0 / count);
    [middle[0], low, middle[2]]
}

/// A mannequin at its place in the world.
pub struct Placed {
    pub figure: Figure,
    /// Where it touches what it stands on: in its own world, and in the common one.
    touches: V,
    at: V,
    tall: f32,
    round: f32,
}

impl Placed {
    /// Puts it on the ground or on what is there. Its distance and how far it is seen from
    /// above follow from that.
    pub fn new(mut figure: Figure, stand: &Stand, eye: &Eye, blocks: &[Block]) -> Self {
        let touches = lowest(&figure);
        let low = touches[1];
        let [x, far] = stand.at;
        let up = top(blocks, stand.at) + stand.up;
        let middle = up + (super::MIDDLE[1] - low) * stand.tall;
        let flat = (x - eye.at[0]).hypot(far - eye.at[1]);
        figure.above = (eye.high - middle).atan2(flat).to_degrees().clamp(-89.0, 89.9);
        figure.far = (flat.hypot(eye.high - middle) / stand.tall).clamp(1.2, 100.0);
        // The side that the eye sees stays the same wherever it stands.
        Self { figure, touches, at: [x, up, -far], tall: stand.tall, round: eye.bearing(stand.at) + figure.around }
    }

    fn out(&self, p: V) -> V {
        add(self.at, mul(round(sub(p, self.touches), self.round), self.tall))
    }
    fn back(&self, p: V) -> V {
        add(self.touches, round(mul(sub(p, self.at), 1.0 / self.tall), -self.round))
    }

    /// The place where it touches the ground: in pixels of its own picture, and of the scene.
    /// Then how many pixels of the scene one of the picture has.
    pub fn touch(&self, eye: &Eye) -> ([f32; 2], [f32; 2], f32) {
        let far = eye.far(if eye.is_level() { self.at } else { self.middle() }).max(0.3);
        (self.figure.camera().see(self.touches).0, eye.see(self.at), self.tall * eye.lens / far * super::WIDE / super::SIDE as f32)
    }

    /// How far it leans in the picture, in degrees: an eye that looks down sees what is upright
    /// lean to the sides.
    pub fn leans(&self, eye: &Eye) -> f32 {
        if eye.is_level() {
            return 0.0;
        }
        let m = self.middle();
        // What is up in the figure's own picture.
        let camera = self.figure.camera();
        let up = if self.figure.above.abs() < 80.0 { [0.0, 1.0, 0.0] } else { round(camera.up, self.round) };
        let (a, b) = (eye.see(m), eye.see(add(m, mul(up, 0.05))));
        (b[0] - a[0]).atan2(a[1] - b[1]).to_degrees()
    }

    fn middle(&self) -> V {
        self.out(super::MIDDLE)
    }

    /// Without what stands in front of it.
    pub fn draw(&self, fine: bool, eye: &Eye, blocks: &[Block], skins: &[Option<&Skin>]) -> RgbaImage {
        self.figure.draw_behind(fine, &|p| {
            let p = self.out(p);
            blocks.iter().enumerate().any(|(i, b)| b.hit(eye.at(), sub(p, eye.at())).is_some_and(|(t, _)| t < 0.995) && covers(i, blocks, skins, eye, eye.see(p)))
        })
    }
}

impl Placed {
    /// All of it, whatever stands in front.
    pub fn whole(&self) -> RgbaImage {
        self.figure.draw_behind(true, &|_| false)
    }

    /// White where something stands in front of it, in pixels of its own picture. That goes for
    /// the room around it, too.
    pub fn hidden(&self, eye: &Eye, blocks: &[Block]) -> GrayImage {
        let (camera, far) = (self.figure.camera(), super::draw::depths(&self.figure));
        let mut out = GrayImage::new(super::SIDE, super::SIDE);
        lines(&mut out, super::SIDE as usize, |y, line| {
            for (x, v) in line.iter_mut().enumerate() {
                let p = self.out(camera.at([x as f32 + 0.5, y as f32 + 0.5], far[y * super::SIDE as usize + x]));
                *v = if blocks.iter().any(|b| b.hit(eye.at(), sub(p, eye.at())).is_some_and(|(t, _)| t < 0.985)) { 255 } else { 0 };
            }
        });
        out
    }
}

/// White where something stands in front of a shape, in this part of the scene.
pub fn hides(one: usize, blocks: &[Block], eye: &Eye, [l, t, r, b]: [i32; 4]) -> GrayImage {
    let mut out = GrayImage::new((r - l).max(1) as u32, (b - t).max(1) as u32);
    let middle = eye.far(add(blocks[one].middle(), [0.0, blocks[one].solid.size[1] / 2.0, 0.0]));
    let long = out.width() as usize;
    lines(&mut out, long, |y, line| {
        for (x, v) in line.iter_mut().enumerate() {
            let way = eye.way([(l + x as i32) as f32 + 0.5, (t + y as i32) as f32 + 0.5]);
            let far = blocks[one].hit(eye.at(), way).map_or(middle, |h| h.0);
            *v = if blocks.iter().enumerate().any(|(i, b)| i != one && b.hit(eye.at(), way).is_some_and(|h| h.0 < far * 0.995)) { 255 } else { 0 };
        }
    });
    out
}

/// The lamp above the viewer's left, as for the mannequins.
fn sun() -> V {
    unit([-0.5, 0.9, 0.8])
}

/// The shadow of a mannequin, and how near to the ground it is.
pub struct Shade {
    placed: Placed,
    lamp: Lamp,
    below: Lamp,
}

impl Shade {
    pub fn new(placed: Placed) -> Self {
        let b = body::body(&placed.figure);
        let lamp = Lamp::new(&b, round(sun(), -placed.round));
        Self { lamp, below: Lamp::new(&b, [0.0, -1.0, 0.0]), placed }
    }
}

/// How much of the lamp's light reaches a place, and how much light from everywhere. Without
/// `shades` the light is even, and nothing throws a shadow.
fn light(p: V, n: V, shades: Option<&[Shade]>, blocks: &[Block]) -> (f32, f32) {
    let Some(shades) = shades else { return (1.0, 1.0) };
    let from = add(p, mul(n, 0.004));
    let (mut lit, mut open) = (1f32, 1f32);
    for s in shades {
        let q = s.placed.back(from);
        lit = lit.min(s.lamp.reaches(q));
        if n[1] > 0.5 {
            open = open.min(1.0 - 0.75 * s.below.near(q, 0.3));
        }
    }
    // A lamp with a size has soft shadows.
    if lit > 0.0 && !blocks.is_empty() {
        let sun = sun();
        let (a, b) = (unit(cross(sun, [0.0, 1.0, 0.0])), unit(cross(sun, cross(sun, [0.0, 1.0, 0.0]))));
        const LOOKS: usize = 12;
        let free = (0..LOOKS).filter(|i| {
            // Along a spiral.
            let (v, u) = (*i as f32 * 2.4).sin_cos();
            let far = 0.05 * ((*i as f32 + 0.5) / LOOKS as f32).sqrt();
            let way = add(sun, add(mul(a, u * far), mul(b, v * far)));
            !blocks.iter().any(|b| b.hit(from, way).is_some())
        });
        lit = lit.min(free.count() as f32 / LOOKS as f32);
    }
    if n[1] > 0.5 {
        for b in blocks {
            let [w, h, d] = b.solid.size;
            let q = round(sub(p, b.middle()), -b.solid.turn);
            let away = (q[0].abs() - w / 2.0).max(0.0).hypot((q[2].abs() - d / 2.0).max(0.0));
            if q[1].abs() < 0.02 {
                open = open.min(1.0 - 0.45 * (1.0 - away / (h * 0.5).min(0.25)).max(0.0));
            }
        }
    }
    (lit, open)
}

fn grey(lit: f32, open: f32, n: V) -> f32 {
    ((0.6 * lit * dot(n, sun()).max(0.0) + 0.36 * (0.5 + 0.5 * n[1]) * open + 0.07 * open) * 0.92 * 0.86).clamp(0.0, 1.0).powf(0.87)
}

/// Every line of a picture, by many threads.
fn lines<T: Send>(all: &mut [T], long: usize, line: impl Fn(usize, &mut [T]) + Sync) {
    let next = std::sync::Mutex::new(all.chunks_mut(long.max(1)).enumerate());
    std::thread::scope(|s| {
        for _ in 0..std::thread::available_parallelism().map_or(4, |n| n.get()) {
            s.spawn(|| {
                loop {
                    let Some((n, part)) = next.lock().expect("no thread fails").next() else { return };
                    line(n, part);
                }
            });
        }
    });
}

/// The colour and how solid the mean of these looks at a pixel is.
fn mean(pixel: &mut [u8], looks: usize, all: impl Iterator<Item = (V, f32)>) {
    let (sum, solid) = all.fold(([0.0; 3], 0.0), |(s, t), (v, a)| (add(s, mul(v, a)), t + a));
    if solid > 0.0 {
        let [r, g, b] = sum.map(|v| (v / solid * 255.0).round() as u8);
        pixel.copy_from_slice(&[r, g, b, (solid / looks as f32 * 255.0).round() as u8]);
    }
}

/// An image that lies on a wall, on an area or on the ground, as large as in real life. Beyond
/// its edges it goes on as in a mirror, so that no seam shows, or starts again.
#[derive(Clone)]
pub struct Paint {
    /// Each half as large as the one before, for what is far away.
    levels: Arc<Vec<RgbImage>>,
    /// How wide and how high it is, in metres.
    pub metres: [f32; 2],
    /// It starts again at its edges, as a texture made for that.
    pub tiled: bool,
}

impl Paint {
    pub fn new(image: RgbImage, metres: [f32; 2]) -> Self {
        let mut levels = vec![image];
        while let Some(last) = levels.last().filter(|l| l.width().max(l.height()) > 1) {
            let new = image::imageops::thumbnail(last, (last.width() / 2).max(1), (last.height() / 2).max(1));
            levels.push(new);
        }
        Self { levels: Arc::new(levels), metres: metres.map(|m| m.max(0.01)), tiled: false }
    }

    /// The same image in another size.
    pub fn laid(&self, metres: [f32; 2], tiled: bool) -> Self {
        Self { levels: self.levels.clone(), metres: metres.map(|m| m.max(0.01)), tiled }
    }

    /// Whether the left edge goes on at the right one, and the upper one at the lower.
    pub fn is_seamless(image: &RgbImage) -> bool {
        let (w, h) = image.dimensions();
        if w < 16 || h < 16 {
            return false;
        }
        let gap = |a: (u32, u32), b: (u32, u32)| {
            let (a, b) = (image.get_pixel(a.0, a.1).0, image.get_pixel(b.0, b.1).0);
            (0..3).map(|i| a[i].abs_diff(b[i]) as f32).sum::<f32>() / 3.0
        };
        let column = |a: u32, b: u32| (0..h).map(|y| gap((a, y), (b, y))).sum::<f32>() / h as f32;
        let row = |a: u32, b: u32| (0..w).map(|x| gap((x, a), (x, b))).sum::<f32>() / w as f32;
        // As different as two that are beside each other anywhere else.
        let usual = |of: &dyn Fn(u32, u32) -> f32, long: u32| (1..8).map(|i| of(long * i / 8, long * i / 8 + 1)).sum::<f32>() / 7.0;
        column(w - 1, 0) < usual(&column, w) * 1.8 + 1.5 && row(h - 1, 0) < usual(&row, h) * 1.8 + 1.5
    }

    pub fn image(&self) -> &RgbImage {
        &self.levels[0]
    }

    /// The colour at a place in metres, from its left lower corner. `wide`: how much of it one
    /// look sees.
    fn at(&self, [x, y]: [f32; 2], wide: f32) -> V {
        let pixels = wide / self.metres[0] * self.image().width() as f32;
        let level = pixels.max(1.0).log2().min((self.levels.len() - 1) as f32);
        let mirrored = |v: f32| {
            let v = v.rem_euclid(2.0);
            if v > 1.0 { 2.0 - v } else { v }
        };
        let (u, v) = (x / self.metres[0], y / self.metres[1]);
        let (u, v) = if self.tiled { (u.rem_euclid(1.0), 1.0 - v.rem_euclid(1.0)) } else { (mirrored(u), 1.0 - mirrored(v)) };
        let on = |level: usize| {
            let img = &self.levels[level];
            let (w, h) = img.dimensions();
            let (x, y) = (u * w as f32 - 0.5, v * h as f32 - 0.5);
            // Half a pixel before its edge a tile already sees the other one.
            let (x, y) = if self.tiled { (x.rem_euclid(w as f32), y.rem_euclid(h as f32)) } else { (x.clamp(0.0, (w - 1) as f32), y.clamp(0.0, (h - 1) as f32)) };
            let (i, j) = (x as u32, y as u32);
            let beyond = |i: u32, long: u32| if self.tiled { i % long } else { i.min(long - 1) };
            let of = |i: u32, j: u32| img.get_pixel(beyond(i, w), beyond(j, h)).0.map(|c| c as f32 / 255.0);
            let row = |j: u32| blend(of(i, j), of(i + 1, j), x.fract());
            blend(row(j), row(j + 1), y.fract())
        };
        blend(on(level as usize), on((level as usize + 1).min(self.levels.len() - 1)), level.fract())
    }
}

fn blend(a: V, b: V, t: f32) -> V {
    [0, 1, 2].map(|i| mix(a[i], b[i], t))
}

impl Block {
    /// Where a place on it is in its image. On a wall its lower edge is the image's, on an area
    /// the middle is.
    fn on_paint(&self, p: V, n: V, paint: &Paint) -> [f32; 2] {
        let ([x, y, z], n) = (round(sub(p, self.middle()), -self.solid.turn), round(n, -self.solid.turn));
        let [w, h, d] = self.solid.size;
        let middle = paint.metres[0] / 2.0;
        match self.solid.form {
            Form::Area => [middle + x, paint.metres[1] / 2.0 - z],
            // Around its corners it goes on.
            _ if n[0].abs() > 0.7 => [middle + n[0].signum() * (w / 2.0 + d / 2.0) - n[0].signum() * z, y],
            _ if n[1] > 0.7 => [middle + x, h + d / 2.0 - z],
            _ => [middle + x, y],
        }
    }
}

/// From which side an object is seen, and where its picture is.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Side {
    /// In degrees: how far it is turned for whoever looks at it, and from how far above.
    turn: f32,
    above: f32,
    size: V,
    /// Left, top, right and bottom, in metres to the right of and below the middle of its foot.
    card: [f32; 4],
}

/// How far the side can change before the picture looks wrong.
const TURNED: f32 = 6.0;

impl Side {
    fn of(block: &Block, eye: &Eye) -> Self {
        let from = sub(eye.at(), block.middle());
        Self { turn: block.solid.turn - eye.bearing(block.at), above: from[1].atan2(from[0].hypot(from[2])).to_degrees(), size: block.solid.size, card: [0.0; 4] }
    }

    /// Numbers from a file can be anything.
    pub fn is_fine(&self) -> bool {
        self.card.iter().chain(&self.size).chain([&self.turn, &self.above]).all(|v| v.abs() < 1e4) && self.card[0] < self.card[2] && self.card[1] < self.card[3]
    }
}

/// The finished picture of an object, seen from one side, with nothing around it.
pub struct Skin {
    /// Each half as large as the one before. The colours are as dark as they are clear.
    levels: Vec<RgbaImage>,
    image: RgbaImage,
    pub side: Side,
}

impl Skin {
    pub fn new(image: RgbaImage, mut side: Side) -> Self {
        // Only as large as the object is.
        let (w, h) = image.dimensions();
        let [mut l, mut t, mut r, mut b] = [w, h, 0, 0];
        for (x, y, _) in image.enumerate_pixels().filter(|(_, _, p)| p.0[3] > 12) {
            (l, t, r, b) = (l.min(x), t.min(y), r.max(x + 1), b.max(y + 1));
        }
        let image = if l < r {
            let [a, c, d, e] = side.card;
            let at = |v: u32, all: u32, from: f32, to: f32| mix(from, to, v as f32 / all as f32);
            side.card = [at(l, w, a, d), at(t, h, c, e), at(r, w, a, d), at(b, h, c, e)];
            image::imageops::crop_imm(&image, l, t, r - l, b - t).to_image()
        } else {
            image
        };
        let mut first = image.clone();
        for p in first.pixels_mut() {
            let a = p.0[3] as u32;
            p.0 = [0, 1, 2, 3].map(|c| if c < 3 { (p.0[c] as u32 * a / 255) as u8 } else { a as u8 });
        }
        let mut levels = vec![first];
        while let Some(last) = levels.last().filter(|l| l.width().min(l.height()) > 8) {
            let new = image::imageops::thumbnail(last, last.width() / 2, last.height() / 2);
            levels.push(new);
        }
        Self { levels, image, side }
    }

    pub fn image(&self) -> &RgbaImage {
        &self.image
    }

    /// Whether it still looks right on this object, for this eye.
    pub fn fits(&self, block: &Block, eye: &Eye) -> bool {
        let now = Side::of(block, eye);
        let turn = (now.turn - self.side.turn + 540.0).rem_euclid(360.0) - 180.0;
        turn.abs() < TURNED && (now.above - self.side.above).abs() < TURNED && now.size.iter().zip(&self.side.size).all(|(a, b)| (a / b - 1.0).abs() < 0.03)
    }

    /// Where it is in the picture, and how many pixels a metre has there.
    fn place(&self, block: &Block, eye: &Eye) -> Option<([f32; 4], f32)> {
        let far = eye.far(block.middle());
        if far < 0.1 {
            return None;
        }
        let ([x, y], k) = (eye.see(block.middle()), eye.lens / far);
        let [l, t, r, b] = self.side.card.map(|v| v * k);
        Some(([x + l, y + t, x + r, y + b], k))
    }

    /// What is seen of it at a pixel. `place`: where it is.
    fn at(&self, [l, t, r, b]: [f32; 4], [x, y]: [f32; 2]) -> [f32; 4] {
        let (u, v) = ((x - l) / (r - l), (y - t) / (b - t));
        if !(0.0..1.0).contains(&u) || !(0.0..1.0).contains(&v) {
            return [0.0; 4];
        }
        let level = (self.image.width() as f32 / (r - l)).max(1.0).log2().round().min((self.levels.len() - 1) as f32);
        let img = &self.levels[level as usize];
        let (w, h) = img.dimensions();
        let (x, y) = ((u * w as f32 - 0.5).max(0.0), (v * h as f32 - 0.5).max(0.0));
        let of = |i: u32, j: u32| img.get_pixel(i.min(w - 1), j.min(h - 1)).0.map(|c| c as f32 / 255.0);
        let (i, j) = (x as u32, y as u32);
        let mixed = |a: [f32; 4], b: [f32; 4], t: f32| [0, 1, 2, 3].map(|c| mix(a[c], b[c], t));
        mixed(mixed(of(i, j), of(i + 1, j), x.fract()), mixed(of(i, j + 1), of(i + 1, j + 1), x.fract()), y.fract())
    }
}

/// Whether a shape is there at a pixel that it could be at: a bench has gaps where its box has none.
fn covers(i: usize, blocks: &[Block], skins: &[Option<&Skin>], eye: &Eye, pixel: [f32; 2]) -> bool {
    let Some(skin) = skins.get(i).copied().flatten() else { return true };
    skin.place(&blocks[i], eye).is_none_or(|(place, _)| skin.at(place, pixel)[3] > 0.5)
}

impl Block {
    /// The part of the picture that its own picture needs, with room for a back or for leaves.
    /// None if the eye is too close.
    pub fn room(&self, eye: &Eye) -> Option<[f32; 4]> {
        let [x, y, z] = self.solid.size;
        let mut all = [f32::MAX, f32::MAX, f32::MIN, f32::MIN];
        for i in 0..8 {
            let c = add(round([if i & 1 > 0 { x } else { -x } / 2.0, if i & 2 > 0 { y } else { 0.0 }, if i & 4 > 0 { z } else { -z } / 2.0], self.solid.turn), self.middle());
            if eye.far(c) < 0.2 {
                return None;
            }
            let [x, y] = eye.see(c);
            all = [all[0].min(x), all[1].min(y), all[2].max(x), all[3].max(y)];
        }
        let [l, t, r, b] = all;
        let (w, h) = (r - l, b - t);
        Some([l - w / 6.0, t - h.min(0.6 * w).max(h / 4.0), r + w / 6.0, b + h.min(w) / 5.0])
    }

    /// Only this one, large and grey on a light background, for the model that finishes it.
    pub fn alone(&self, eye: &Eye, size: [u32; 2]) -> Option<(RgbImage, Side)> {
        let [l, t, r, b] = self.room(eye)?;
        let [w, h] = size.map(|v| v as f32);
        let k = (w / (r - l)).min(h / (b - t));
        // The rest of the shape is room at both sides and above.
        let (l, t) = ((l + r) / 2.0 - w / k / 2.0, b - h / k);
        let near = Eye { middle: (eye.middle - l) * k, horizon: (eye.horizon - t) * k, lens: eye.lens * k, ..*eye };
        let (grey, at) = draw_block(0, &[*self], &[], Some(&[]), None, &near, size, true);
        let mut out = RgbImage::from_pixel(size[0], size[1], image::Rgb([225; 3]));
        for (x, y, p) in grey.enumerate_pixels() {
            let a = p.0[3] as u32;
            if a > 0 {
                out.get_pixel_mut(x + at[0], y + at[1]).0 = [0, 1, 2].map(|c| ((p.0[c] as u32 * a + 225 * (255 - a)) / 255) as u8);
            }
        }
        let (foot, metre) = (near.see(self.middle()), near.lens / near.far(self.middle()));
        let card = [-foot[0], -foot[1], w - foot[0], h - foot[1]].map(|v| v / metre);
        Some((out, Side { card, ..Side::of(self, eye) }))
    }
}

/// An object that has its picture, without what the others hide of it, and its left upper corner.
pub fn draw_skin(one: usize, blocks: &[Block], skins: &[Option<&Skin>], shades: Option<&[Shade]>, eye: &Eye, size: [u32; 2], fine: bool) -> (RgbaImage, [u32; 2]) {
    let nothing = (RgbaImage::new(1, 1), [0, 0]);
    let Some(skin) = skins.get(one).copied().flatten() else { return nothing };
    let Some((place, _)) = skin.place(&blocks[one], eye) else { return nothing };
    let end = |v: f32, most: u32| v.clamp(0.0, most as f32) as u32;
    let [l, t, r, b] = [end(place[0], size[0]), end(place[1], size[1]), end(place[2] + 1.0, size[0]), end(place[3] + 1.0, size[1])];
    let w = r.saturating_sub(l).max(1);
    let mut img = RgbaImage::new(w, b.saturating_sub(t).max(1));
    let middle = eye.far(blocks[one].middle());
    lines(&mut img, w as usize * 4, |y, line| {
        for (x, pixel) in line.chunks_exact_mut(4).enumerate() {
            let at = [(l as usize + x) as f32 + 0.5, (t as usize + y) as f32 + 0.5];
            let [r, g, b, a] = skin.at(place, at);
            if a < 0.004 {
                continue;
            }
            let way = eye.way(at);
            let own = blocks[one].hit(eye.at(), way);
            let far = own.map_or(middle, |h| h.0);
            if blocks.iter().enumerate().any(|(i, b)| i != one && b.hit(eye.at(), way).is_some_and(|h| h.0 < far * 0.995) && covers(i, blocks, skins, eye, at)) {
                continue;
            }
            // The shadow of whoever sits on it.
            let lit = own.filter(|_| fine).map_or(1.0, |(far, n)| {
                let (lit, open) = light(add(eye.at(), mul(way, far)), n, shades, blocks);
                mix(1.0, shaded(lit, open, n), 0.7)
            });
            pixel.copy_from_slice(&[r / a * lit, g / a * lit, b / a * lit, a].map(|v| (v * 255.0).round() as u8));
        }
    });
    (img, [l, t])
}

/// How the light on an image differs from full light.
fn shaded(lit: f32, open: f32, n: V) -> f32 {
    grey(lit, open, n) / grey(1.0, 1.0, n).max(0.01)
}

fn looks(fine: bool) -> &'static [[f32; 2]] {
    if fine { &[[0.25, 0.25], [0.75, 0.25], [0.25, 0.75], [0.75, 0.75]] } else { &[[0.5, 0.5]] }
}

/// One shape without what the others hide of it, and its left upper corner in the scene.
#[allow(clippy::too_many_arguments)]
pub fn draw_block(one: usize, blocks: &[Block], skins: &[Option<&Skin>], shades: Option<&[Shade]>, paint: Option<&Paint>, eye: &Eye, size: [u32; 2], fine: bool) -> (RgbaImage, [u32; 2]) {
    let [l, t, r, b] = blocks[one].around(eye, size);
    let w = (r - l).max(1);
    let mut img = RgbaImage::new(w, (b - t).max(1));
    let each = (looks(fine).len() as f32).sqrt();
    lines(&mut img, w as usize * 4, |y, line| {
        for (x, pixel) in line.chunks_exact_mut(4).enumerate() {
            // The light is looked up once for each side that shows in a pixel.
            let mut known: Option<(V, (f32, f32))> = None;
            let all = looks(fine).iter().filter_map(|o| {
                let at = [(l as usize + x) as f32 + o[0], (t as usize + y) as f32 + o[1]];
                let way = eye.way(at);
                let (far, n) = blocks[one].hit(eye.at(), way)?;
                if blocks.iter().enumerate().any(|(i, b)| i != one && b.hit(eye.at(), way).is_some_and(|h| h.0 < far) && covers(i, blocks, skins, eye, at)) {
                    return None;
                }
                let (lit, open) = match known {
                    _ if !fine => (1.0, 1.0),
                    Some((m, light)) if dot(m, n) > 0.99 => light,
                    _ => known.insert((n, light(add(eye.at(), mul(way, far)), n, shades, blocks))).1,
                };
                let Some(paint) = paint else { return Some(([grey(lit, open, n); 3], 1.0)) };
                let slope = (dot(n, way).abs() / dot(way, way).sqrt()).max(0.02).sqrt();
                let colour = paint.at(blocks[one].on_paint(add(eye.at(), mul(way, far)), n, paint), far / eye.lens / each / slope);
                Some((mul(colour, shaded(lit, open, n)), 1.0))
            });
            mean(pixel, looks(fine).len(), all);
        }
    });
    (img, [l, t])
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Ground {
    /// Lines for the user, with soft shade under what stands there. Nothing in the image.
    #[default]
    Lines,
    /// Nothing at all: models draw shadows that fit the light of the place, and kept those that
    /// were already there.
    Clear,
    /// The shadow of the lamp, too.
    Shadows,
    /// Grey like everything else.
    Solid,
}

/// The ground up to the horizon.
pub fn draw_ground(how: Ground, blocks: &[Block], shades: Option<&[Shade]>, paint: Option<&Paint>, eye: &Eye, size: [u32; 2], fine: bool) -> RgbaImage {
    const N: V = [0.0, 1.0, 0.0];
    if how == Ground::Clear {
        return RgbaImage::new(size[0], size[1]);
    }
    // Shadows are soft: one look for four pixels is enough, and in between it's a mix.
    let (w, h) = (size[0] as usize / 2 + 2, size[1] as usize / 2 + 2);
    let mut light_at = vec![(1f32, 1f32); if fine { w * h } else { 0 }];
    lines(&mut light_at, w, |y, line| {
        for (x, v) in line.iter_mut().enumerate() {
            let way = eye.way([x as f32 * 2.0, y as f32 * 2.0]);
            if way[1] < -eye.high / 40.0 {
                *v = light(add(eye.at(), mul(way, eye.high / -way[1])), N, shades, blocks);
            }
        }
    });
    let light = |[x, y]: [f32; 2]| {
        if !fine {
            return (1.0, 1.0);
        }
        let (x, y) = (x / 2.0, y / 2.0);
        let (i, j) = (x as usize, y as usize);
        let of = |i: usize, j: usize| light_at[j * w + i];
        let row = |j: usize| (mix(of(i, j).0, of(i + 1, j).0, x.fract()), mix(of(i, j).1, of(i + 1, j).1, x.fract()));
        let (a, b) = (row(j), row(j + 1));
        (mix(a.0, b.0, y.fract()), mix(a.1, b.1, y.fract()))
    };
    let each = (looks(fine).len() as f32).sqrt();
    let look = |pixel: [f32; 2]| {
        let way = eye.way(pixel);
        if way[1] > -1e-4 {
            return None;
        }
        let t = eye.high / -way[1];
        let p = add(eye.at(), mul(way, t));
        let (lit, open) = light(pixel);
        if how == Ground::Solid {
            let Some(paint) = paint else { return Some(([mix(grey(lit, open, N), 0.62, (t / 80.0).min(0.6)); 3], 1.0)) };
            let slope = (-way[1] / dot(way, way).sqrt()).max(0.005).sqrt();
            let colour = paint.at([p[0] + paint.metres[0] / 2.0, -p[2]], t / eye.lens / each / slope);
            return Some((mul(colour, shaded(lit, open, N)), 1.0));
        }
        let lit = if how == Ground::Shadows { lit } else { 1.0 };
        let dark = (0.62 * (1.0 - lit * (0.35 + 0.65 * open))).clamp(0.0, 0.62);
        // One line for each metre, as wide as a pixel or two: how far the next pixels are on it.
        let lines = if how == Ground::Lines {
            let next = |o: [f32; 2]| {
                let way = eye.way([pixel[0] + o[0], pixel[1] + o[1]]);
                let q = mul(way, eye.high / (-way[1]).max(1e-4));
                sub(add(eye.at(), q), p)
            };
            let (a, b) = (next([1.0, 0.0]), next([0.0, 1.0]));
            let (x, z) = (a[0].abs().max(b[0].abs()), a[2].abs().max(b[2].abs()));
            let line = |v: f32, wide: f32| (1.0 - (v - v.round()).abs() / (wide * 0.9).max(0.004)).clamp(0.0, 1.0);
            line(p[0], x).max(line(p[2], z)) * (1.0 - x.max(z) * 1.6).clamp(0.0, 1.0) * 0.55
        } else {
            0.0
        };
        let solid = 1.0 - (1.0 - dark) * (1.0 - lines);
        (solid > 0.004).then(|| ([lines / solid; 3], solid))
    };
    let mut img = RgbaImage::new(size[0], size[1]);
    lines(&mut img, size[0] as usize * 4, |y, line| {
        for (x, pixel) in line.chunks_exact_mut(4).enumerate() {
            mean(pixel, looks(fine).len(), looks(fine).iter().filter_map(|o| look([x as f32 + o[0], y as f32 + o[1]])));
        }
    });
    img
}

#[cfg(test)]
mod tests {
    use super::*;

    const EYE: Eye = Eye { middle: 832.0, horizon: 500.0, lens: 1500.0, high: 1.5, at: [0.0; 2], turn: 0.0, tilt: 0.0 };

    #[test]
    fn a_pixel_on_the_ground_is_seen_where_it_is() {
        for pixel in [[200.0, 700.0], [832.0, 1100.0], [1600.0, 560.0]] {
            let [x, far] = EYE.floor(pixel, 0.0);
            let [u, v] = EYE.see([x, 0.0, -far]);
            assert!((u - pixel[0]).abs() < 0.1 && (v - pixel[1]).abs() < 0.1);
        }
        assert_eq!(EYE.floor([832.0, 300.0], 0.0)[1], LAST);
    }

    #[test]
    fn an_image_stays_on_its_wall() {
        // Red on the left, blue on the right, dark below.
        let img = RgbImage::from_fn(64, 32, |x, y| image::Rgb([if x < 32 { 200 } else { 0 }, 0, if x < 32 { 0 } else { 200 }].map(|v: u8| if y < 16 { v } else { v / 2 })));
        let paint = Paint::new(img, [2.0, 1.0]);
        let wall = Block { solid: Solid { size: [2.0, 1.0, 0.1], turn: 25.0, ..Solid::new(Form::Wall) }, at: [0.0, 5.0], up: 0.0 };
        for eye in [EYE, EYE.orbit([0.0, 0.5, -5.0], 30.0, 5.0)] {
            let (img, [l, t]) = draw_block(0, &[wall], &[], Some(&[]), Some(&paint), &eye, [1664, 1248], true);
            let on = |x: f32, y: f32| {
                let p = eye.see(add(round([x, y, 0.05], 25.0), wall.middle()));
                img.get_pixel(p[0] as u32 - l, p[1] as u32 - t).0
            };
            let [a, b, c, d] = [on(-0.6, 0.8), on(0.6, 0.8), on(-0.6, 0.2), on(0.6, 0.2)];
            assert!(a[0] > 180 && a[2] < 5 && b[2] > 180 && b[0] < 5, "{a:?} {b:?}");
            assert!((90..110).contains(&c[0]) && (90..110).contains(&d[2]), "{c:?} {d:?}");
        }
        // Beyond its edge it is mirrored, and far away it is its mean.
        assert_eq!(paint.at([-0.3, 0.8], 0.001), paint.at([0.3, 0.8], 0.001));
        assert!((paint.at([0.3, 0.8], 50.0)[0] - paint.at([1.7, 0.2], 50.0)[0]).abs() < 0.01);
        // As a tile it starts again.
        let tile = Paint { tiled: true, ..paint.clone() };
        assert_eq!(tile.at([-0.3, 0.8], 0.001), tile.at([1.7, 0.8], 0.001));
        assert!(tile.at([-0.3, 0.8], 0.001)[2] > 0.7 && !Paint::is_seamless(paint.image()));
        let waves = RgbImage::from_fn(64, 64, |x, y| image::Rgb([((x as f32 / 64.0 * std::f32::consts::TAU).sin() * 90.0 + 128.0) as u8, ((y as f32 / 64.0 * std::f32::consts::TAU).cos() * 90.0 + 128.0) as u8, 90]));
        assert!(Paint::is_seamless(&waves));
    }

    #[test]
    fn an_object_keeps_its_picture_where_it_was() {
        let seat = Block { solid: Solid { size: [1.5, 0.45, 0.5], turn: 12.0, ..Solid::new(Form::Box) }, at: [-0.9, 4.5], up: 0.0 };
        let size = [1664, 1248];
        let (img, side) = seat.alone(&EYE, [1376, 880]).unwrap();
        // The model gave back the same, and its background was cut away.
        let cut = RgbaImage::from_fn(img.width(), img.height(), |x, y| {
            let [r, g, b] = img.get_pixel(x, y).0;
            image::Rgba([r, g, b, if r == 225 { 0 } else { 255 }])
        });
        let skin = Skin::new(cut, side);
        assert!(skin.fits(&seat, &EYE) && side.is_fine());
        let (a, p) = draw_block(0, &[seat], &[], Some(&[]), None, &EYE, size, true);
        let (b, q) = draw_skin(0, &[seat], &[Some(&skin)], Some(&[]), &EYE, size, true);
        let mut wrong = 0;
        for (x, y, v) in a.enumerate_pixels() {
            let w = (x + p[0]).checked_sub(q[0]).zip((y + p[1]).checked_sub(q[1])).and_then(|(x, y)| b.get_pixel_checked(x, y)).map_or([0; 4], |p| p.0);
            wrong += ((v.0[3] as i32 - w[3] as i32).abs() > 128 || v.0[3] == 255 && w[3] == 255 && (v.0[0] as i32 - w[0] as i32).abs() > 12) as u32;
        }
        assert!(wrong < a.width() * a.height() / 100, "{wrong}");
        // Going around it is like turning it. It fits again after both.
        let around = EYE.orbit(seat.middle(), 25.0, 0.0);
        assert!(!skin.fits(&seat, &around));
        assert!(skin.fits(&Block { solid: Solid { turn: 12.0 + 25.0, ..seat.solid }, ..seat }, &around));
        // Nearer is only larger. Something else is not the same.
        assert!(skin.fits(&seat, &EYE.nearer(seat.middle(), 1.1)));
        assert!(!skin.fits(&Block { solid: Solid { size: [1.0, 0.45, 0.5], ..seat.solid }, ..seat }, &EYE));
        // A wall behind it shows through its gaps.
        let wall = Block { solid: Solid { size: [6.0, 3.0, 0.1], ..Solid::new(Form::Wall) }, at: [0.0, 6.0], up: 0.0 };
        let empty = Skin::new(RgbaImage::new(64, 64), side);
        let seen = |skins: &[Option<&Skin>]| draw_block(0, &[wall, seat], skins, Some(&[]), None, &EYE, size, false).0.pixels().filter(|p| p.0[3] > 0).count();
        assert!(seen(&[None, Some(&empty)]) > seen(&[None, None]) + 10_000);
    }

    #[test]
    fn the_eye_moves_and_nothing_else() {
        let place = [0.5, 0.9, -5.0];
        let seen = EYE.see(place);
        for (turn, tilt) in [(40.0, 0.0), (-120.0, 35.0), (180.0, 80.0), (10.0, -5.0)] {
            let eye = EYE.orbit(place, turn, tilt);
            let now = eye.see(place);
            assert!((now[0] - seen[0]).abs() < 0.2 && (now[1] - seen[1]).abs() < 0.2, "{now:?}");
            assert!((len(sub(place, eye.at())) - len(sub(place, EYE.at()))).abs() < 1e-3);
            // What is seen on the ground is there.
            let at = eye.floor([900.0, 900.0], 0.0);
            let back = eye.see([at[0], 0.0, -at[1]]);
            assert!((back[0] - 900.0).abs() < 0.5 && (back[1] - 900.0).abs() < 0.5, "{turn} {tilt} {back:?}");
        }
        // And back again.
        let there = EYE.orbit(place, 70.0, 20.0).orbit(place, -70.0, -20.0);
        assert!((there.high - 1.5).abs() < 1e-3 && there.at.iter().all(|v| v.abs() < 1e-3), "{there:?}");
        assert!(EYE.orbit(place, 0.0, -30.0).high > 0.09);
        // Straight above, it's in the middle.
        let top = EYE.looking(place, 9.0, 0.0, 89.9, [1664.0, 1248.0]);
        assert!((top.see(place)[0] - 832.0).abs() < 0.1 && (top.see(place)[1] - 624.0).abs() < 0.1);
        let (aside, by) = EYE.aside([30.0, -20.0], place);
        assert!((aside.see(place)[0] - seen[0] - 30.0).abs() < 0.1 && (aside.see(place)[1] - seen[1] + 20.0).abs() < 0.1, "{by:?}");
    }

    #[test]
    fn a_mannequin_stands_on_the_ground_or_on_a_box() {
        let f = Figure::new(crate::pose(0).0);
        let stand = Stand::new([0.4, 5.0]);
        let alone = Placed::new(f, &stand, &EYE, &[]);
        let (_, at, scale) = alone.touch(&EYE);
        assert!((at[1] - 950.0).abs() < 0.1, "{at:?}");
        let near = Placed::new(f, &Stand::new([0.4, 2.5]), &EYE, &[]);
        assert!((near.touch(&EYE).2 / scale - 2.0).abs() < 1e-3 && near.figure.above > alone.figure.above);
        // On a box it stands higher, and what the box hides is gone.
        let one = Block { solid: Solid { turn: 0.0, ..Solid::new(Form::Box) }, at: [0.4, 5.0], up: 0.0 };
        let on = Placed::new(f, &stand, &EYE, &[one]);
        assert!((on.touch(&EYE).1[1] - (950.0 - 0.45 * 300.0)).abs() < 0.2);
        let front = Block { at: [0.4, 4.0], ..one };
        let whole = |img: RgbaImage| img.pixels().filter(|p| p.0[3] > 128).count();
        let (all, less) = (whole(alone.draw(false, &EYE, &[], &[])), whole(alone.draw(false, &EYE, &[front], &[])));
        assert!(less < all * 95 / 100 && less > all / 2, "{all} {less}");
        assert_eq!(floor(&EYE, &[one], EYE.see([0.4, 0.45, -5.0])).map(|v| (v * 100.0).round()), [40.0, 500.0]);
    }

    #[test]
    fn shapes_are_hit_from_every_side() {
        for form in Form::ALL {
            let b = Block { solid: Solid { size: [1.0, 1.0, 1.0], turn: 30.0, form, outline: None }, at: [0.0, 4.0], up: 0.0 };
            for a in 0..12 {
                let (s, c) = (a as f32 * 30f32.to_radians()).sin_cos();
                let from = [s * 5.0, 0.15, c * 5.0 - 4.0];
                let (t, n) = b.hit(from, [-s, 0.0, -c]).expect("it is there");
                assert!((3.9..5.0).contains(&t) && dot(n, [s, 0.0, c]) > 0.0, "{form:?} {a}: {t} {n:?}");
            }
            let (t, n) = b.hit([0.0, 3.0, -4.2], [0.0, -1.0, 0.0]).expect("it is there");
            assert!(n[1] > 0.5 && (3.0 - t - b.top([0.0, 4.2]).unwrap()).abs() < 1e-3, "{form:?}");
        }
    }

    #[test]
    fn drawn_shapes_have_the_corners_that_were_clicked() {
        let same = |a: &[[f32; 2]], b: &[[f32; 2]]| a.len() == b.len() && a.iter().zip(b).all(|(a, b)| (a[0] - b[0]).hypot(a[1] - b[1]) < 1.0);
        let floor = [[300.0, 900.0], [900.0, 1100.0], [1200.0, 800.0], [900.0, 820.0], [700.0, 700.0]];
        let area = Block::drawn(Form::Area, &floor, &EYE).unwrap();
        assert!(same(&area.corners(&EYE), &floor), "{:?}", area.corners(&EYE));
        assert!(area.top(EYE.floor([800.0, 950.0], 0.0)).is_some() && area.top(EYE.floor([900.0, 760.0], 0.0)).is_none());
        let wall = [[300.0, 200.0], [1000.0, 350.0], [1000.0, 700.0], [300.0, 950.0]];
        let panel = Block::drawn(Form::Panel, &wall, &EYE).unwrap();
        assert!(same(&panel.corners(&EYE), &wall), "{:?}", panel.corners(&EYE));
        let (_, n) = panel.hit(EYE.at(), EYE.way([600.0, 500.0])).expect("it is there");
        assert!(n[2] > 0.0 && n[0] > 0.0, "{n:?}");
        assert!(panel.hit(EYE.at(), EYE.way([600.0, 150.0])).is_none());
    }

    #[test]
    fn a_rectangle_on_the_ground_says_where_the_horizon_is() {
        let guess = Eye { horizon: 300.0, lens: 1000.0, ..EYE };
        for turn in [30.0, -50.0, 0.0] {
            let p: Vec<_> = [[-0.6, -1.0], [0.6, -1.0], [0.6, 1.0], [-0.6, 1.0]].iter().map(|[x, z]| EYE.see(add(round([*x, 0.0, *z], turn), [0.3, 0.0, -4.0]))).collect();
            let eye = guess.of_rectangle(&p).unwrap();
            assert!((eye.horizon - EYE.horizon).abs() < 1.0, "{turn}: {eye:?}");
            assert!(turn == 0.0 || (eye.lens - EYE.lens).abs() < 5.0, "{turn}: {eye:?}");
        }
    }

    /// `SET=a.png cargo test -p figure a_whole_set -- --ignored`
    #[test]
    #[ignore = "writes a picture to look at"]
    fn a_whole_set() {
        let size = [1664, 1248];
        let block = |form, at| Block { solid: Solid::new(form), at, up: 0.0 };
        let blocks = [block(Form::Wall, [0.0, 7.0]), block(Form::Box, [-1.0, 4.4]), block(Form::Stairs, [1.6, 5.4]), block(Form::Cylinder, [0.6, 3.6]), block(Form::Ramp, [-2.4, 5.6])];
        let man = |n: usize, at| (Figure::new(crate::pose(n).0), Stand::new(at));
        let men = [man(1, [0.1, 4.6]), man(4, [-0.85, 4.0]), man(8, [1.6, 5.7]), (Figure::new(crate::pose(6).0), Stand { up: 0.5, ..Stand::new([-1.9, 3.6]) })];
        let now = std::time::Instant::now();
        let shades: Vec<Shade> = men.iter().map(|(f, s)| Shade::new(Placed::new(*f, s, &EYE, &blocks))).collect();
        println!("{:?} for shadows", now.elapsed());
        let mut out = RgbaImage::from_pixel(size[0], size[1], image::Rgba([120, 140, 170, 255]));
        let ground = draw_ground(if std::env::var("LINES").is_ok() { Ground::Lines } else { Ground::Solid }, &blocks, Some(&shades), None, &EYE, size, true);
        println!("{:?} with the ground", now.elapsed());
        image::imageops::overlay(&mut out, &ground, 0, 0);
        for i in 0..blocks.len() {
            let (img, at) = draw_block(i, &blocks, &[], Some(&shades), None, &EYE, size, true);
            image::imageops::overlay(&mut out, &img, at[0] as i64, at[1] as i64);
        }
        println!("{:?} with the shapes", now.elapsed());
        for s in &shades {
            let img = s.placed.draw(true, &EYE, &blocks, &[]);
            let (from, to, k) = s.placed.touch(&EYE);
            let side = (super::super::SIDE as f32 * k) as u32;
            let img = image::imageops::resize(&img, side, side, image::imageops::FilterType::Triangle);
            image::imageops::overlay(&mut out, &img, (to[0] - from[0] * k) as i64, (to[1] - from[1] * k) as i64);
        }
        out.save(std::env::var("SET").expect("the file in SET")).unwrap();
    }
}
