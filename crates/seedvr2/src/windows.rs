//! The picture is cut into windows of about 15 x 27 tokens, whatever its size.
//! Every second layer moves them by half a window.

use std::collections::BTreeMap;
use std::ops::Range;

/// Where the windows are along both sides.
#[derive(Debug, PartialEq, Eq)]
pub struct Windows {
    pub rows: Vec<Range<usize>>,
    pub cols: Vec<Range<usize>>,
}

impl Windows {
    pub fn new(h: usize, w: usize, shifted: bool) -> Self {
        // As many as a 720p picture would have in a grid of 3 x 3.
        let scale = (3600.0 / (h * w) as f64).sqrt();
        // Python rounds halves to the even number.
        let size = |n: usize| ((n as f64 * scale).round_ties_even() / 3.0).ceil().max(1.0) as usize;
        let cut = |n: usize| {
            let size = size(n);
            let first = if shifted && size < n { size / 2 } else { 0 };
            let odd = if shifted && size < n { size % 2 } else { 0 };
            let mut parts = Vec::new();
            let mut i = 0;
            loop {
                // Edges are at (i - 1/2) * size, rounded down.
                let (from, to) = if first + odd > 0 {
                    (((2 * i) as isize - 1) * size as isize / 2, ((2 * i + 1) * size / 2).min(n))
                } else {
                    ((i * size) as isize, ((i + 1) * size).min(n))
                };
                let from = from.max(0) as usize;
                if from >= n {
                    return parts;
                }
                if to > from {
                    parts.push(from..to);
                }
                i += 1;
            }
        };
        Self { rows: cut(h), cols: cut(w) }
    }

    /// The windows sorted by their size, as the places of their tokens in a
    /// picture that is `w` wide.
    pub fn by_size(&self, w: usize) -> BTreeMap<(usize, usize), Vec<Vec<u32>>> {
        let mut sizes = BTreeMap::<_, Vec<_>>::new();
        for r in &self.rows {
            for c in &self.cols {
                let tokens = r.clone().flat_map(|y| c.clone().map(move |x| (y * w + x) as u32)).collect();
                sizes.entry((r.len(), c.len())).or_default().push(tokens);
            }
        }
        sizes
    }

    pub fn count(&self) -> usize {
        self.rows.len() * self.cols.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_cover_every_token_once() {
        for (h, w) in [(1, 1), (3, 200), (40, 34), (45, 80), (216, 288), (301, 77)] {
            for shifted in [false, true] {
                let windows = Windows::new(h, w, shifted);
                let mut all: Vec<u32> = windows.by_size(w).into_values().flatten().flatten().collect();
                all.sort_unstable();
                assert_eq!(all, (0..(h * w) as u32).collect::<Vec<_>>(), "{h} x {w}, {shifted}");
            }
        }
    }

    #[test]
    fn the_official_windows() {
        // From window.py, for 40 x 34 and 45 x 80.
        let w = Windows::new(45, 80, true);
        assert_eq!(w.rows, [0..7, 7..22, 22..37, 37..45]);
        assert_eq!(w.cols, [0..13, 13..40, 40..67, 67..80]);
        assert_eq!(Windows::new(45, 80, false).rows, [0..15, 15..30, 30..45]);
    }
}
