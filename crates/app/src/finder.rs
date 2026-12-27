//! Finds the face, hair or clothes in a picture, or how people stand in it, with small models
//! that are fetched the first time.

use std::sync::mpsc::{channel, Receiver, Sender, TryRecvError};
use std::sync::Arc;
use std::time::Duration;

use cutout::{Click, Cutout, Face, Hands, People, Person, Things, Wanted};
use download::{Download, Model, Phase, RemoteFile};
use eframe::egui::Context;
use image::{GrayImage, RgbImage, RgbaImage};

use crate::refmods::Kind;
use crate::store;

const FILE: &str = "segmentation/selfie_multiclass_256x256.tflite";
const POSES: &str = "poses/pose_landmarker_heavy.task";
const HANDS: &str = "poses/hand_landmarker.task";
const THINGS: &str = "segmentation/BiRefNet-general-bb_swin_v1_tiny-epoch_232.pth";
const CLICKS: &str = "segmentation/mobile_sam.pt";
const FILLS: &str = "segmentation/big-lama.pt";
const FACES: &str = "faces/face_landmarker.task";

/// A model that is one file at an address of its own.
fn single(path: &str, size: u64, sha256: &str, url: &str) -> Model {
    let file = RemoteFile { path: path.into(), size, sha256: sha256.into(), elsewhere: None, url: Some(url.into()) };
    Model { repo: String::new(), commit: String::new(), files: vec![file] }
}

fn model() -> Model {
    let url = "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite";
    single(FILE, 16_371_837, "c6748b1253a99067ef71f7e26ca71096cd449baefa8f101900ea23016507e0e0", url)
}

fn poses() -> Model {
    let url = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task";
    let mut both = single(POSES, 30_664_242, "64437af838a65d18e5ba7a0d39b465540069bc8aae8308de3e318aad31fcbc7b", url);
    let url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";
    both.files.extend(faces().files);
    both.files.extend(single(HANDS, 7_819_105, "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1", url).files);
    both
}

fn things() -> Model {
    let url = "https://github.com/ZhengPeng7/BiRefNet/releases/download/v1/BiRefNet-general-bb_swin_v1_tiny-epoch_232.pth";
    single(THINGS, 177_791_685, "6a1e050c6ec2697e5ed268455df544782b023acf8643ab771250979094875ab1", url)
}

fn clicks() -> Model {
    let url = "https://raw.githubusercontent.com/ChaoningZhang/MobileSAM/f706ad9c4eb7f219c00d9050e46328518ffb65d2/weights/mobile_sam.pt";
    single(CLICKS, 40_728_226, "6dbb90523a35330fedd7f1d3dfc66f995213d81b29a5ca8108dbcdd4e37d6c2f", url)
}

fn fills() -> Model {
    let url = "https://github.com/Sanster/models/releases/download/add_big_lama/big-lama.pt";
    single(FILLS, 205_669_692, "344c77bbcb158f17dd143070d1e789f38a66c04202311ae3a258ef66667a9ea9", url)
}

fn faces() -> Model {
    let url = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task";
    single(FACES, 3_758_596, "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff", url)
}

/// Whether the model is there already.
pub fn ready() -> bool {
    is_here(&model())
}

/// The same for the one that finds poses.
pub fn poses_ready() -> bool {
    is_here(&poses())
}

/// The same for the one that takes the background away.
pub fn things_ready() -> bool {
    is_here(&things())
}

pub fn fills_ready() -> bool {
    is_here(&fills())
}

pub fn clicks_ready() -> bool {
    is_here(&clicks())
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
    paints: bool,
}

enum Step<T> {
    /// The model is on its way, and the pictures wait.
    Fetch(Download, Vec<RgbImage>),
    Look(Receiver<Found<T>>),
}

pub type Masks = Finder<Option<GrayImage>>;
pub type Poses = Finder<Vec<Person>>;
/// Whole pictures, with their holes painted over.
pub type Fills = Finder<RgbImage>;
/// Somebody whose place another one takes: where their face, hair and skin are, who stands there
/// instead (see `Painted::stand`), and what their face does.
pub struct Leaving {
    pub bare: GrayImage,
    pub stand: RgbaImage,
    pub mien: String,
}
pub type Leavings = Finder<Option<Leaving>>;
/// From a picture, all that isn't worn, the head with its hair, and the people.
pub type Draw = fn(&RgbImage, &GrayImage, Option<&GrayImage>, &[Person]) -> RgbaImage;
pub type Faces = Finder<Option<Face>>;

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

    /// Whatever stands out, a person or a thing, without its background.
    pub fn things(ctx: &Context, picture: RgbImage) -> Self {
        let open: Open<_> = Arc::new(|| {
            let model = Things::open(&store::models().join(THINGS)).map_err(|e| e.to_string())?;
            Ok(Box::new(move |picture: &RgbImage| model.mask(picture).map_err(|e| e.to_string())))
        });
        Self::with(ctx, vec![picture], &things(), open)
    }
}

impl Fills {
    /// Paints the background where `hole` is white. It is as large as the picture.
    pub fn close(ctx: &Context, picture: RgbImage, hole: GrayImage) -> Self {
        let open: Open<_> = Arc::new(move || {
            let (model, hole) = (cutout::Fill::open(&store::models().join(FILLS)).map_err(|e| e.to_string())?, hole.clone());
            Ok(Box::new(move |picture: &RgbImage| model.paint(picture, &hole).map_err(|e| e.to_string())))
        });
        Self { paints: true, ..Self::with(ctx, vec![picture], &fills(), open) }
    }
}

impl Leavings {
    pub fn leaving(ctx: &Context, picture: RgbImage, draw: Draw) -> Self {
        let open: Open<_> = Arc::new(move || {
            let (model, people) = (Cutout::open(&store::models().join(FILE)).map_err(|e| e.to_string())?, all_people()?);
            Ok(Box::new(move |picture: &RgbImage| {
                let mask = |wanted| model.mask(picture, wanted).map_err(|e| e.to_string());
                let Some(bare) = mask(Wanted::Skin)? else { return Ok(None) };
                let all = people.find(picture).map_err(|e| e.to_string())?;
                let mien = all.first().and_then(|p| p.mien.as_ref()).map_or(String::new(), |m| m.words());
                let stand = draw(picture, &bare, mask(Wanted::Head)?.as_ref(), &all);
                Ok(Some(Leaving { bare, stand, mien }))
            }))
        });
        let mut both = model();
        both.files.extend(poses().files);
        Self::with(ctx, vec![picture], &both, open)
    }
}

/// Finds people with their hands and faces.
fn all_people() -> Result<People, String> {
    let hands = Hands::open(&store::models().join(HANDS)).map_err(|e| e.to_string())?;
    let faces = cutout::Faces::open(&store::models().join(FACES)).map_err(|e| e.to_string())?;
    Ok(People::open(&store::models().join(POSES)).map_err(|e| e.to_string())?.with(hands, faces))
}

impl Poses {
    pub fn people(ctx: &Context, picture: RgbImage) -> Self {
        let open: Open<_> = Arc::new(|| {
            let model = all_people()?;
            Ok(Box::new(move |picture: &RgbImage| model.find(picture).map_err(|e| e.to_string())))
        });
        Self::with(ctx, vec![picture], &poses(), open)
    }
}

impl Faces {
    /// The largest face in each.
    pub fn faces(ctx: &Context, pictures: Vec<RgbImage>) -> Self {
        let open: Open<_> = Arc::new(|| {
            let model = cutout::Faces::open(&store::models().join(FACES)).map_err(|e| e.to_string())?;
            Ok(Box::new(move |picture: &RgbImage| model.find(picture).map_err(|e| e.to_string())))
        });
        Self::with(ctx, pictures, &faces(), open)
    }
}

impl<T: Send + 'static> Finder<T> {
    fn with(ctx: &Context, pictures: Vec<RgbImage>, model: &Model, open: Open<T>) -> Self {
        let all = pictures.len();
        let step = if is_here(model) { look(ctx, pictures, open.clone()) } else { Step::Fetch(Download::start(model, store::models()), pictures) };
        Self { open, step, all, done: 0, paints: false }
    }

    /// What it does right now.
    pub fn words(&self) -> String {
        match &self.step {
            Step::Fetch(d, _) => {
                let p = d.progress();
                format!("Fetching the small model, {}%…", 100 * p.done / p.total.max(1))
            }
            Step::Look(_) if self.paints => "Painting what was behind…".into(),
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

/// Gives the picture, and is asked once, on another thread.
pub type Source = Box<dyn FnOnce() -> Result<RgbImage, String> + Send>;
/// A click from 0 to 1 on both sides, and whether what is there is taken away.
type Asked = ([f32; 2], bool);
type Answer = Result<Option<(GrayImage, bool)>, String>;

/// Finds the thing under each click in one picture.
pub struct Clicks {
    fetch: Option<(Download, Source)>,
    asks: Sender<Asked>,
    /// Until it looks at the picture.
    inbox: Option<Receiver<Asked>>,
    answers: Receiver<Answer>,
    out: Sender<Answer>,
    /// It has looked at the picture.
    ready: bool,
    open: usize,
}

impl Clicks {
    pub fn new(ctx: &Context, picture: Source) -> Self {
        let ((asks, inbox), (out, answers)) = (channel(), channel());
        let mut new = Self { fetch: None, asks, inbox: Some(inbox), answers, out, ready: false, open: 0 };
        if clicks_ready() {
            new.look(ctx, picture);
        } else {
            new.fetch = Some((Download::start(&clicks(), store::models()), picture));
        }
        new
    }

    fn look(&mut self, ctx: &Context, picture: Source) {
        let (Some(inbox), out, ctx) = (self.inbox.take(), self.out.clone(), ctx.clone()) else { return };
        std::thread::spawn(move || {
            let say = |what: Answer| {
                if let Err(e) = &what {
                    store::log(&format!("clicking on a thing failed: {e}"));
                }
                let heard = out.send(what).is_ok();
                ctx.request_repaint();
                heard
            };
            let begin = || {
                let picture = picture()?;
                let model = Click::open(&store::models().join(CLICKS)).map_err(|e| e.to_string())?;
                let seen = model.look(&picture).map_err(|e| e.to_string())?;
                Ok((picture, model, seen))
            };
            let (picture, model, seen) = match begin() {
                Ok(all) => all,
                Err(e) => {
                    say(Err(e));
                    return;
                }
            };
            say(Ok(None));
            // Until the window closes.
            for (at, erase) in inbox {
                let mask = model.mask(&seen, &[(at, true)]).map(|m| Some((cutout::refined(&picture, &m), erase)));
                if !say(mask.map_err(|e| e.to_string())) {
                    return;
                }
            }
        });
    }

    pub fn ask(&mut self, at: [f32; 2], erase: bool) {
        if self.asks.send((at, erase)).is_ok() {
            self.open += 1;
        }
    }

    /// What it does right now, if that takes a while.
    pub fn words(&self) -> Option<String> {
        if let Some((d, _)) = &self.fetch {
            let p = d.progress();
            return Some(format!("Fetching the small model, {}%…", 100 * p.done / p.total.max(1)));
        }
        (!self.ready).then(|| "Looking at the image…".into()).or((self.open > 0).then(|| "Looking…".into()))
    }

    /// Call it in every frame. Gives what was found since, and whether that is taken away.
    pub fn tend(&mut self, ctx: &Context) -> Result<Vec<(GrayImage, bool)>, String> {
        if self.words().is_some() {
            ctx.request_repaint_after(Duration::from_millis(100));
        }
        if self.fetch.as_ref().is_some_and(|(d, _)| !d.running()) {
            if let Some((d, picture)) = self.fetch.take() {
                match d.progress().phase {
                    Phase::Done => self.look(ctx, picture),
                    Phase::Failed(e) => return Err(e),
                    _ => return Err("The download was stopped.".into()),
                }
            }
        }
        let mut found = Vec::new();
        while let Ok(answer) = self.answers.try_recv() {
            match answer? {
                None => self.ready = true,
                Some(mask) => {
                    self.open = self.open.saturating_sub(1);
                    found.push(mask);
                }
            }
        }
        Ok(found)
    }
}
