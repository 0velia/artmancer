//! Finds hair, face, body and clothes in a picture, with Google's MediaPipe model "Selfie
//! Multiclass" (Apache 2.0, 16 MB). It is a small network that needs a second or less on the
//! processor, so the graphics card stays free.
//!
//! `People` finds how people stand, in the same way, with another one of Google's models.
//!
//! The files are read as they come from Google, and their layers are done one after the other.

mod click;
mod face;
mod file;
mod fill;
mod hand;
mod layers;
mod mask;
mod net;
mod people;
mod things;

use std::path::Path;

use candle_core::{bail, Result};
use layers::{Array, Layer};
pub use click::{Click, Seen};
pub use fill::Fill;
pub use face::{Face, Faces, Mien, OVAL};
pub use hand::{Hand, Hands};
pub use mask::{refined, Wanted};
use net::Net;
pub use people::{People, Person};
pub use things::Things;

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

pub struct Cutout(Net);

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
        Net::read(all).map(Self)
    }

    /// For a picture of 256 x 256, as red, green and blue from 0 to 1.
    pub fn find(&self, rgb: Vec<f32>) -> Result<Found> {
        let [last] = &self.0.run(Array::new(vec![1, SIDE, SIDE, 3], rgb)?)?[..] else { bail!("the model has several results") };
        if last.shape != [1, SIDE, SIDE, PARTS.len()] {
            bail!("the model finds other things: {:?}", last.shape)
        }
        // They come as they are, not as shares of a whole.
        Layer::Softmax(1.0).run(&[last]).map(|a| Found(a.data))
    }
}
