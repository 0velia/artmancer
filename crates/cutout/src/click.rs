//! Finds the thing that somebody clicks on. The model is MobileSAM by Chaoning Zhang and others
//! (Apache 2.0, 40 MB), which is Meta's Segment Anything with a small backbone. Looking at the
//! picture takes a few seconds on the processor, and then each click only a moment.

use std::path::Path;

use candle_core::{bail, DType, Device, IndexOp, Result, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::segment_anything::sam::{Sam, IMAGE_SIZE};
use image::imageops::FilterType;
use image::{GrayImage, Luma, RgbImage};

/// Pixels of the model's picture for each one of its mask.
const COARSE: f32 = 4.0;

pub struct Click(Sam);

/// What the model remembers of a picture.
pub struct Seen {
    of: Tensor,
    /// The sides of the picture, and as large as the model saw it.
    size: (u32, u32),
    small: (u32, u32),
}

impl Click {
    /// The file as its makers give it out, from PyTorch.
    pub fn open(path: &Path) -> Result<Self> {
        let all = candle_core::pickle::read_all(path)?.into_iter().collect();
        Sam::new_tiny(VarBuilder::from_tensors(all, DType::F32, &Device::Cpu)).map(Self)
    }

    pub fn look(&self, picture: &RgbImage) -> Result<Seen> {
        let (w, h) = picture.dimensions();
        let scale = IMAGE_SIZE as f32 / w.max(h) as f32;
        let side = |v: u32| ((v as f32 * scale).round() as u32).clamp(1, IMAGE_SIZE as u32);
        let small = (side(w), side(h));
        let img = image::imageops::resize(picture, small.0, small.1, FilterType::Triangle);
        let x = Tensor::from_vec(img.into_raw(), (small.1 as usize, small.0 as usize, 3), &Device::Cpu)?.permute((2, 0, 1))?;
        Ok(Seen { of: self.0.embeddings(&x)?, size: (w, h), small })
    }

    /// The thing at these places, each from 0 to 1, and `false` for what doesn't belong to it.
    /// White where it is, as large as the picture.
    pub fn mask(&self, seen: &Seen, points: &[([f32; 2], bool)]) -> Result<GrayImage> {
        let points: Vec<_> = points.iter().map(|(p, yes)| (p[0] as f64, p[1] as f64, *yes)).collect();
        // One click can mean a sleeve, a coat or the whole person, so there are three answers.
        // With more, there is only one.
        let one = points.len() == 1;
        let (masks, sure) = self.0.forward_for_embeddings(&seen.of, seen.small.1 as usize, seen.small.0 as usize, &points, one)?;
        let sure = sure.flatten_all()?.to_vec1::<f32>()?;
        let Some(best) = (0..sure.len()).max_by(|a, b| sure[*a].total_cmp(&sure[*b])) else { bail!("the model gave no mask") };
        let mask = masks.i((0, best))?;
        let (h, w) = mask.dims2()?;
        let all = mask.flatten_all()?.to_vec1::<f32>()?;
        // The rest of its square is empty. Between two places it goes straight from one to the other.
        let last = |v: u32| v as f32 / COARSE;
        let (across, down) = (last(seen.small.0), last(seen.small.1));
        Ok(GrayImage::from_fn(seen.size.0, seen.size.1, |x, y| {
            let at = |v: u32, side: u32, all: f32, most: usize| ((v as f32 + 0.5) / side as f32 * all - 0.5).clamp(0.0, most as f32 - 1.0);
            let (x, y) = (at(x, seen.size.0, across, w), at(y, seen.size.1, down, h));
            let (x0, y0) = (x as usize, y as usize);
            let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
            let (fx, fy) = (x - x0 as f32, y - y0 as f32);
            let line = |y: usize| all[y * w + x0] * (1.0 - fx) + all[y * w + x1] * fx;
            Luma([if line(y0) * (1.0 - fy) + line(y1) * fy > 0.0 { 255 } else { 0 }])
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// CLICK is the model, CLICK_AT "picture x y [x y …]" with places from 0 to 1, several with ;
    #[test]
    #[ignore]
    fn finds_what_is_clicked() -> Result<()> {
        let model = Click::open(Path::new(&std::env::var("CLICK").expect("CLICK")))?;
        for (i, all) in std::env::var("CLICK_AT").expect("CLICK_AT").split(';').enumerate() {
            let mut all = all.split_whitespace();
            let picture = image::open(all.next().expect("a picture")).expect("a picture").into_rgb8();
            let numbers: Vec<f32> = all.map(|n| n.parse().expect("a number")).collect();
            let points: Vec<_> = numbers.chunks_exact(2).map(|p| ([p[0], p[1]], true)).collect();
            let start = std::time::Instant::now();
            let seen = model.look(&picture)?;
            let looked = start.elapsed();
            let mask = model.mask(&seen, &points)?;
            println!("{i}: looked {looked:?}, clicked {:?}", start.elapsed() - looked);
            crate::refined(&picture, &mask).save(format!("/tmp/click-{i}.png")).expect("to write");
        }
        Ok(())
    }
}
