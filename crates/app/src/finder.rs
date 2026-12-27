//! Finds the face, hair or clothes in a picture, or how people stand in it, with small models
//! that are fetched the first time.

use std::sync::mpsc::{channel, Receiver, TryRecvError};
use std::sync::Arc;
use std::time::Duration;

use cutout::{Cutout, People, Person, Wanted};
use download::{Download, Model, Phase, RemoteFile};
use eframe::egui::Context;
use image::{GrayImage, RgbImage};

use crate::refmods::Kind;
use crate::store;

const FILE: &str = "segmentation/selfie_multiclass_256x256.tflite";
const POSES: &str = "poses/pose_landmarker_heavy.task";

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

fn poses() -> Model {
    let file = RemoteFile {
        path: POSES.into(),
        size: 30_664_242,
        sha256: "64437af838a65d18e5ba7a0d39b465540069bc8aae8308de3e318aad31fcbc7b".into(),
        elsewhere: None,
        url: Some("https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task".into()),
    };
    Model { repo: String::new(), commit: String::new(), files: vec![file] }
}

/// Whether the model is there already.
pub fn ready() -> bool {
    is_here(&model())
}

/// The same for the one that finds poses.
pub fn poses_ready() -> bool {
    is_here(&poses())
}

fn is_here(model: &Model) -> bool {
    model.status(&store::models()).to_fetch == 0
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
pub type Found<T> = (RgbImage, Result<T, String>);
type Eye<T> = Box<dyn Fn(&RgbImage) -> Result<T, String>>;
/// Opens the model.
type Open<T> = Arc<dyn Fn() -> Result<Eye<T>, String> + Send + Sync>;

/// `T` is what it finds: a mask, or the people.
pub struct Finder<T> {
    open: Open<T>,
    step: Step<T>,
    all: usize,
    done: usize,
}

enum Step<T> {
    /// The model is on its way, and the pictures wait.
    Fetch(Download, Vec<RgbImage>),
    Look(Receiver<Found<T>>),
}

pub type Masks = Finder<Option<GrayImage>>;
pub type Poses = Finder<Vec<Person>>;

impl Masks {
    /// `fine`: the outline follows the picture, for cutting it out.
    pub fn start(ctx: &Context, pictures: Vec<RgbImage>, wanted: Wanted, fine: bool) -> Self {
        let open: Open<_> = Arc::new(move || {
            let model = Cutout::open(&store::models().join(FILE)).map_err(|e| e.to_string())?;
            Ok(Box::new(move |picture: &RgbImage| {
                let mask = model.mask(picture, wanted).map_err(|e| e.to_string())?;
                Ok(mask.map(|m| if fine { cutout::refined(picture, &m) } else { m }))
            }))
        });
        Self::with(ctx, pictures, &model(), open)
    }
}

impl Poses {
    pub fn people(ctx: &Context, picture: RgbImage) -> Self {
        let open: Open<_> = Arc::new(|| {
            let model = People::open(&store::models().join(POSES)).map_err(|e| e.to_string())?;
            Ok(Box::new(move |picture: &RgbImage| model.find(picture).map_err(|e| e.to_string())))
        });
        Self::with(ctx, vec![picture], &poses(), open)
    }
}

impl<T: Send + 'static> Finder<T> {
    fn with(ctx: &Context, pictures: Vec<RgbImage>, model: &Model, open: Open<T>) -> Self {
        let all = pictures.len();
        let step = if is_here(model) { look(ctx, pictures, open.clone()) } else { Step::Fetch(Download::start(model, store::models()), pictures) };
        Self { open, step, all, done: 0 }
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
    pub fn tend(&mut self, ctx: &Context) -> Result<(Vec<Found<T>>, bool), String> {
        ctx.request_repaint_after(Duration::from_millis(100));
        if let Step::Fetch(d, pictures) = &mut self.step {
            if d.running() {
                return Ok((Vec::new(), false));
            }
            match d.progress().phase {
                Phase::Done => self.step = look(ctx, std::mem::take(pictures), self.open.clone()),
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
fn look<T: Send + 'static>(ctx: &Context, pictures: Vec<RgbImage>, open: Open<T>) -> Step<T> {
    let (out, inbox) = channel();
    let ctx = ctx.clone();
    std::thread::spawn(move || {
        let eye = open();
        for picture in pictures {
            let found = eye.as_ref().map_err(String::clone).and_then(|eye| eye(&picture));
            if let Err(e) = &found {
                store::log(&format!("looking at a picture failed: {e}"));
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
