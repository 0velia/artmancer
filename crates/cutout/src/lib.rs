//! Finds hair, face, body and clothes in a picture, with Google's MediaPipe model "Selfie
//! Multiclass" (Apache 2.0, 16 MB). It is a small network that needs a second or less on the
//! processor, so the graphics card stays free.
//!
//! The file is read as it comes from Google, and its layers are done one after the other.

mod file;
mod layers;
mod mask;

use std::path::Path;

use candle_core::{bail, Result};
use file::Table;
use layers::{Array, Layer};
pub use mask::{refined, Wanted};

/// The sides of the picture that the model sees.
pub const SIDE: usize = 256;

/// What each place of a picture can be.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Part {
    Background,
    Hair,
    Body,
    Face,
    Clothes,
    /// Glasses, jewellery, things in the hand.
    Other,
}

pub const PARTS: [Part; 6] = [Part::Background, Part::Hair, Part::Body, Part::Face, Part::Clothes, Part::Other];

struct Step {
    layer: Layer,
    from: Vec<usize>,
    to: usize,
}

pub struct Cutout {
    /// What is in the file: weights, and nothing yet for what is worked out on the way.
    known: Vec<Option<Array>>,
    steps: Vec<Step>,
    first: usize,
    last: usize,
}

/// How sure the model is of each part, for each of its places, row by row.
pub struct Found(Vec<f32>);

impl Found {
    /// From 0 to 1, for all of these parts together.
    pub fn sure_of(&self, parts: &[Part]) -> Vec<f32> {
        self.0.chunks_exact(PARTS.len()).map(|p| parts.iter().map(|part| p[*part as usize]).sum::<f32>().min(1.0)).collect()
    }
}

impl Cutout {
    pub fn open(path: &Path) -> Result<Self> {
        Self::read(&std::fs::read(path)?)
    }

    pub fn read(all: &[u8]) -> Result<Self> {
        let model = Table::root(all)?;
        let codes = model.tables(1)?.iter().map(|c| Ok(c.int(3, 0)?.max(c.byte(0)? as i32))).collect::<Result<Vec<_>>>()?;
        let buffers = model.tables(4)?;
        let [graph] = model.tables(2)?[..] else { bail!("the model has several networks") };
        let known = graph.tables(0)?.iter().map(|t| {
            let shape: Vec<usize> = t.ints(0)?.iter().map(|n| (*n).max(0) as usize).collect();
            let Some(buffer) = buffers.get(t.int(2, 0)? as usize) else { bail!("a weight is missing") };
            let data = buffer.list(0, 1)?;
            if data.is_empty() {
                return Ok(None);
            }
            let data = match t.byte(1)? {
                0 => file::floats(data),
                // Shapes and orders. All of them are small numbers.
                2 => file::ints(data).iter().map(|n| *n as f32).collect(),
                other => bail!("weights of the kind {other} are not known here"),
            };
            Array::new(shape, data).map(Some)
        }).collect::<Result<Vec<_>>>()?;
        let place = |n: i32| match usize::try_from(n) {
            Ok(n) if n < known.len() => Ok(n),
            _ => bail!("a layer takes something that isn't there"),
        };
        let steps = graph.tables(3)?.iter().map(|o| {
            let Some(code) = codes.get(o.int(0, 0)? as usize) else { bail!("a layer has no name") };
            let [to] = o.ints(2)?[..] else { bail!("a layer has several results") };
            // -1 stands for something that is left out.
            let from = o.ints(1)?.into_iter().filter(|n| *n >= 0).map(place).collect::<Result<_>>()?;
            Ok(Step { layer: Layer::read(*code, o.table(4)?)?, from, to: place(to)? })
        }).collect::<Result<Vec<_>>>()?;
        let ([first], [last]) = (&graph.ints(1)?[..], &graph.ints(2)?[..]) else { bail!("the model has several inputs") };
        let (first, last) = (place(*first)?, place(*last)?);
        Ok(Self { known, steps, first, last })
    }

    /// For a picture of 256 x 256, as red, green and blue from 0 to 1.
    pub fn find(&self, rgb: Vec<f32>) -> Result<Found> {
        let mut made: Vec<Option<Array>> = self.known.iter().map(|_| None).collect();
        made[self.first] = Some(Array::new(vec![1, SIDE, SIDE, 3], rgb)?);
        // The last step that needs each one, so that it can go after that.
        let mut needed = vec![0; made.len()];
        self.steps.iter().enumerate().for_each(|(i, s)| s.from.iter().for_each(|f| needed[*f] = i));
        for (i, step) in self.steps.iter().enumerate() {
            let from = step.from.iter().map(|f| match made[*f].as_ref().or(self.known[*f].as_ref()) {
                Some(a) => Ok(a),
                None => bail!("a layer comes before what it needs"),
            }).collect::<Result<Vec<_>>>()?;
            let new = step.layer.run(&from)?;
            for f in step.from.iter().filter(|f| needed[**f] == i) {
                made[*f] = None;
            }
            made[step.to] = Some(new);
        }
        let Some(last) = made[self.last].take() else { bail!("the model has no result") };
        if last.shape != [1, SIDE, SIDE, PARTS.len()] {
            bail!("the model finds other things: {:?}", last.shape)
        }
        // They come as they are, not as shares of a whole.
        Layer::Softmax(1.0).run(&[&last]).map(|a| Found(a.data))
    }
}
