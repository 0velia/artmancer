//! Picture sizes. Krea 2 Turbo makes 1K to 2K pictures, and both sides must be
//! a multiple of 16 (VAE factor 8 times patch size 2).

pub const STEP: u32 = 16;
/// Shortest side offered for a custom size.
pub const MIN_SIDE: u32 = 512;
/// Longest side offered for a custom size.
pub const MAX_SIDE: u32 = 2720;
/// About 4 megapixels, the 2048 x 2048 that Krea names as Turbo's upper end.
pub const MAX_PIXELS: u32 = 2368 * 1776;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Size {
    pub w: u32,
    pub h: u32,
}

/// Shapes to choose from, in rows of three: a name, and the sides.
pub const SHAPES: [(&str, u32, u32); 9] = [
    ("Square", 1, 1),
    ("Portrait", 3, 4),
    ("Landscape", 4, 3),
    ("Post", 4, 5),
    ("Tall", 9, 16),
    ("Wide", 16, 9),
    ("Tall photo", 2, 3),
    ("Photo", 3, 2),
    ("Panorama", 2, 1),
];

/// How large, in millions of 1024 x 1024.
const AREAS: [f32; 5] = [1.0, 1.5, 2.0, 3.0, 4.0];

/// Five sizes in exactly this shape, from small to large.
pub fn of_shape((_, a, b): (&str, u32, u32)) -> [Size; 5] {
    AREAS.map(|area| {
        let (a, b) = (a * STEP, b * STEP);
        let fits = |n: u32| n * n * a * b <= MAX_PIXELS && n * a.max(b) <= MAX_SIDE;
        let mut n = (area * 1024.0 * 1024.0 / (a * b) as f32).sqrt().round() as u32;
        while !fits(n) {
            n -= 1;
        }
        Size { w: n * a, h: n * b }
    })
}

/// The shape of a size, if it is one of ours.
pub fn shape_of(s: Size) -> Option<usize> {
    SHAPES.iter().position(|(_, a, b)| s.w * b == s.h * a)
}

impl Size {
    pub fn megapixels(self) -> f32 {
        (self.w * self.h) as f32 / 1e6
    }

    pub fn times(self, n: u32) -> Self {
        Self { w: self.w * n, h: self.h * n }
    }
}

/// Sides in the shape of a picture of `w` x `h`, for about `pixels`, that Qwen Image 2.1
/// can edit.
pub fn with_shape(w: u32, h: u32, pixels: u32) -> (u32, u32) {
    let step = krea2::qwen21_pipeline::EDIT_STEP as f64;
    let side = |ratio: f64| ((pixels as f64 * ratio).sqrt() / step).round().max(1.0) as u32 * step as u32;
    (side(w as f64 / h as f64), side(h as f64 / w as f64))
}

/// Turns whatever was typed into a size the model accepts.
pub fn custom(w: u32, h: u32) -> Size {
    let side = |v: u32| (v.clamp(MIN_SIDE, MAX_SIDE) + STEP / 2) / STEP * STEP;
    let (mut w, mut h) = (side(w), side(h));
    // Too many pixels: take from the longer side, so the shorter one stays as typed.
    while w * h > MAX_PIXELS {
        if w >= h {
            w -= STEP;
        } else {
            h -= STEP;
        }
    }
    Size { w, h }
}

/// The same shape, with no side longer than `most`.
pub fn within(s: Size, most: u32) -> Size {
    if s.w.max(s.h) <= most {
        return s;
    }
    let ours = shape_of(s).and_then(|i| of_shape(SHAPES[i]).into_iter().rev().find(|s| s.w.max(s.h) <= most));
    ours.unwrap_or_else(|| {
        let side = |v: u32| (v as u64 * most as u64 / s.w.max(s.h) as u64) as u32;
        custom(side(s.w), side(s.h))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stays_within_what_a_model_can_make() {
        assert_eq!(within(Size { w: 1184, h: 1776 }, 2048), Size { w: 1184, h: 1776 });
        assert_eq!(within(Size { w: 1664, h: 2496 }, 2048), Size { w: 1184, h: 1776 });
        assert_eq!(within(Size { w: 2720, h: 1008 }, 2048), Size { w: 2048, h: 752 });
        // Each shape has a size for it.
        for shape in SHAPES {
            for s in of_shape(shape) {
                assert!(shape_of(within(s, 2048)) == shape_of(s) && within(s, 2048).w.max(within(s, 2048).h) <= 2048);
            }
        }
    }

    #[test]
    fn keeps_the_shape() {
        assert_eq!(with_shape(300, 300, 1 << 20), (1024, 1024));
        assert_eq!(with_shape(3328, 4992, 1 << 20), (832, 1248));
        assert_eq!(with_shape(4000, 3000, 1 << 20), (1184, 896));
    }

    #[test]
    fn every_shape_fits_the_model() {
        for (i, shape) in SHAPES.into_iter().enumerate() {
            let sizes = of_shape(shape);
            println!("{shape:?} {sizes:?}");
            assert!(sizes.windows(2).all(|s| s[0].w < s[1].w));
            for s in sizes {
                assert_eq!((custom(s.w, s.h), shape_of(s)), (s, Some(i)));
            }
        }
        assert_eq!(of_shape(SHAPES[0])[0], Size { w: 1024, h: 1024 });
        assert_eq!(of_shape(SHAPES[1])[0], Size { w: 864, h: 1152 });
        assert_eq!(of_shape(SHAPES[1])[4], Size { w: 1776, h: 2368 });
    }

    #[test]
    fn custom_sizes_are_rounded_and_limited() {
        assert_eq!(custom(1000, 1000), Size { w: 1008, h: 1008 });
        assert_eq!(custom(1, 700), Size { w: 512, h: 704 });
        for (w, h) in [(9999, 9999), (2720, 2000), (0, 5000)] {
            let s = custom(w, h);
            assert!(s.w.is_multiple_of(STEP) && s.h.is_multiple_of(STEP) && s.w * s.h <= MAX_PIXELS);
            assert!(s.w >= MIN_SIDE && s.h >= MIN_SIDE);
        }
    }
}
