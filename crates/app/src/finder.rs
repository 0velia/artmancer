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

/// What can be looked for in a RefMod of this kind, and how to say so.
pub fn wanted(kind: Kind) -> &'static [(Wanted, &'static str)] {
    match kind {
        Kind::Character => &[(Wanted::Head, "Find the face and hair"), (Wanted::Face, "Face only")],
        Kind::Hairstyle => &[(Wanted::Hair, "Find the hair")],
        Kind::Clothing => &[(Wanted::Clothes, "Find the clothes")],
        Kind::Light | Kind::Style => &[],
    }
}

/// A picture, and what was found in it.
pub type Found = (RgbImage, Result<Option<GrayImage>, String>);

pub struct Finder {
    wanted: Wanted,
    /// The outline follows the picture, for cutting it out.
    fine: bool,
    step: Step,
    all: usize,
    done: usize,
}

enum Step {
    /// The model is on its way, and the pictures wait.
    Fetch(Download, Vec<RgbImage>),
    Look(Receiver<Found>),
}

impl Finder {
    pub fn start(ctx: &Context, pictures: Vec<RgbImage>, wanted: Wanted, fine: bool) -> Self {
        let all = pictures.len();
        let step = if ready() { look(ctx, pictures, wanted, fine) } else { Step::Fetch(Download::start(&model(), store::models()), pictures) };
        Self { wanted, fine, step, all, done: 0 }
    }

    /// What it does right now.
    pub fn words(&self) -> String {
        match &self.step {
            Step::Fetch(d, _) => {
                let p = d.progress();
                format!("Fetching the small model, {}%…", 100 * p.done / p.total.max(1))
            }
            Step::Look(_) if self.all > 1 => format!("Looking, {} of {}…", (self.done + 1).min(self.all), self.all),
            Step::Look(_) => "Looking…".into(),
        }
    }

    /// Call it in every frame, until it says that it is done. Gives what was found since.
    pub fn tend(&mut self, ctx: &Context) -> Result<(Vec<Found>, bool), String> {
        ctx.request_repaint_after(Duration::from_millis(100));
        if let Step::Fetch(d, pictures) = &mut self.step {
            if d.running() {
                return Ok((Vec::new(), false));
            }
            match d.progress().phase {
                Phase::Done => self.step = look(ctx, std::mem::take(pictures), self.wanted, self.fine),
                Phase::Failed(e) => return Err(e),
                _ => return Err("The download was stopped.".into()),
            }
        }
        let Step::Look(inbox) = &self.step else { return Ok((Vec::new(), false)) };
        let mut found = Vec::new();
        loop {
            match inbox.try_recv() {
                Ok(f) => found.push(f),
                Err(end) => {
                    self.done += found.len();
                    return Ok((found, end == TryRecvError::Disconnected));
                }
            }
        }
    }
}

/// On a thread of its own. Each takes about a second on the processor.
fn look(ctx: &Context, pictures: Vec<RgbImage>, wanted: Wanted, fine: bool) -> Step {
    let (out, inbox) = channel();
    let ctx = ctx.clone();
    std::thread::spawn(move || {
        let model = Cutout::open(&file()).map_err(|e| e.to_string());
        for picture in pictures {
            let found = model.as_ref().map_err(String::clone).and_then(|c| c.mask(&picture, wanted).map_err(|e| e.to_string()));
            let found = found.map(|m| m.map(|m| if fine { cutout::refined(&picture, &m) } else { m }));
            if let Err(e) = &found {
                store::log(&format!("finding {wanted:?} failed: {e}"));
            }
            // Nobody listens any more if the form was closed.
            if out.send((picture, found)).is_err() {
                return;
            }
            ctx.request_repaint();
        }
    });
    Step::Look(inbox)
}
