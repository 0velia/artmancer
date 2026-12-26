//! Finds the face, hair or clothes in a picture of a RefMod, with a small model that is
//! fetched the first time.

use std::path::PathBuf;
use std::sync::mpsc::{channel, Receiver, TryRecvError};
use std::time::Duration;

use cutout::{Cutout, Wanted};
use download::{Download, Model, Phase, RemoteFile};
use eframe::egui::Context;
use image::{GrayImage, RgbImage};

use crate::refmods::Kind;
use crate::store;

const FILE: &str = "segmentation/selfie_multiclass_256x256.tflite";

fn model() -> Model {
    let file = RemoteFile {
        path: FILE.into(),
        size: 16_371_837,
        sha256: "c6748b1253a99067ef71f7e26ca71096cd449baefa8f101900ea23016507e0e0".into(),
        elsewhere: None,
        url: Some("https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite".into()),
    };
    Model { repo: String::new(), commit: String::new(), files: vec![file] }
}

fn file() -> PathBuf {
    store::models().join(FILE)
}

/// Whether the model is there already.
pub fn ready() -> bool {
    model().status(&store::models()).to_fetch == 0
}

/// What is looked for in a RefMod of this kind, and how to say so.
pub fn wanted(kind: Kind) -> Option<(Wanted, &'static str)> {
    match kind {
        Kind::Character => Some((Wanted::Head, "face and hair")),
        Kind::Hairstyle => Some((Wanted::Hair, "hair")),
        Kind::Clothing => Some((Wanted::Clothes, "clothes")),
        Kind::Light | Kind::Style => None,
    }
}

/// A picture, and what was found in it.
type Found = (RgbImage, Result<Option<GrayImage>, String>);

pub struct Finder {
    picture: RgbImage,
    wanted: Wanted,
    step: Step,
}

enum Step {
    Fetch(Download),
    Look(Receiver<Found>),
}

impl Finder {
    pub fn start(ctx: &Context, picture: RgbImage, wanted: Wanted) -> Self {
        let step = if ready() { look(ctx, picture.clone(), wanted) } else { Step::Fetch(Download::start(&model(), store::models())) };
        Self { picture, wanted, step }
    }

    /// What it does right now.
    pub fn words(&self) -> String {
        match &self.step {
            Step::Fetch(d) => {
                let p = d.progress();
                format!("Fetching the small model, {}%…", 100 * p.done / p.total.max(1))
            }
            Step::Look(_) => "Looking…".into(),
        }
    }

    /// Call it in every frame, until it gives the result.
    pub fn tend(&mut self, ctx: &Context) -> Option<Found> {
        ctx.request_repaint_after(Duration::from_millis(100));
        match &self.step {
            Step::Fetch(d) if d.running() => None,
            Step::Fetch(d) => match d.progress().phase {
                Phase::Done => {
                    self.step = look(ctx, self.picture.clone(), self.wanted);
                    None
                }
                Phase::Failed(e) => Some((std::mem::take(&mut self.picture), Err(e))),
                _ => Some((std::mem::take(&mut self.picture), Err("The download was stopped.".into()))),
            },
            Step::Look(inbox) => match inbox.try_recv() {
                Ok(found) => Some(found),
                Err(TryRecvError::Empty) => None,
                Err(TryRecvError::Disconnected) => Some((std::mem::take(&mut self.picture), Err("It could not look at this picture. Paint it by hand.".into()))),
            },
        }
    }
}

/// On a thread of its own. It takes about a second on the processor.
fn look(ctx: &Context, picture: RgbImage, wanted: Wanted) -> Step {
    let (out, inbox) = channel();
    let ctx = ctx.clone();
    std::thread::spawn(move || {
        let found = Cutout::open(&file()).and_then(|c| c.mask(&picture, wanted)).map_err(|e| {
            store::log(&format!("finding {wanted:?} failed: {e}"));
            "It could not look at this picture. Paint it by hand.".to_string()
        });
        // Nobody listens any more if the form was closed.
        let _ = out.send((picture, found));
        ctx.request_repaint();
    });
    Step::Look(inbox)
}
