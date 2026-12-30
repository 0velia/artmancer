use std::collections::{BTreeMap, HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use eframe::egui::{self, Align, Align2, Color32, FontId, Layout, Margin, Pos2, Rect, RichText, Sense, Stroke, StrokeKind, UiBuilder, Vec2};

use krea2::pipeline::{Files, Progress};
use krea2::qwen21_pipeline::rename;
use krea2::write::First;

use crate::downloads::Downloads;
use crate::credits;
use crate::frame;
use crate::gallery::{self, Gallery};
use crate::glass;
use crate::icons::{self, Icon};
use crate::models::{self, Family, Found, Part};
use crate::costume::{Outfit, Recipe, Whom};
use crate::gambit::{Card, Gambit};
use crate::person::{Character, Panel};
use crate::quips;
use crate::batch::{self, Batch};
use crate::refmod_panel::{Act, RefModPanel};
use crate::refmods::{self, RefMod};
use crate::sizes::{self, Size};
use crate::store::{self, AttentionMode, BackendChoice, Length, Settings};
use crate::studio::{self, Studio};
use crate::styles::{self, Library, Picker, Shelf, Style};
use crate::tasks::{self, Tasks, BUILT_IN};
use crate::painter::{self, Painter};
use crate::mask::Painted;
use crate::update::Update;
use crate::video;
use crate::viewer::Viewer;
use crate::words;
use crate::list_panel;
use crate::lists::{self, Drawn, Lists};
use crate::info::Info;
use crate::theme;
use crate::worker::{
    self, backend_capabilities, family_supports_edit, family_supports_lora,
    BackendCapabilities, BackendKind, BackendStatus, Job, News, Order, Upscale, VideoOrder, Worker,
};

/// What Krea 2 Turbo was made for.
/// The strength that Pixaroma's node starts with.
const USUAL_BOOST: f64 = 1.0;
/// In one go.
const MOST_IMAGES: u32 = 100;
/// Of VSF. Tried with Qwen Image 2.1: 1 does little, 12 keeps nearly everything out, 3 is enough for most things and leaves the rest alone.
const USUAL_VSF: f64 = 3.0;
const VSF: &str = "VSF (Value Sign Flip) keeps the things you name out of the image, like a negative prompt. It turns their meaning around inside the model, so it works with turbo models and takes no extra time. Each word is pushed away on its own: to avoid photos write photo, not realistic drawing, or drawings go as well.";
const USUAL_CREATIVITY: usize = kandinsky::upscale::USUAL;
/// How much of its work is kept. All of it is often too sharp.
const USUAL_KANDINSKY: f32 = 0.8;
const USUAL_SEEDVR2: f32 = 0.7;
/// How many times the words of a style count.
const USUAL_STYLE: f64 = 2.0;
const USUAL_VARIETY: f64 = 0.5;
/// How much of an image changes in a remix.
const USUAL_DENOISE: f64 = 0.6;

const VIDEO_IDEAS: [(&str, &str); 3] = [
    ("A fox in fresh snow", "A red fox runs across fresh snow at dusk, cinematic, 35mm film"),
    ("A train through the mountains", "A steam train crossing a stone viaduct through misty mountains, wide shot, cinematic"),
    ("Rain on a café window", "A cup of coffee steaming on a windowsill while rain runs down the glass, close-up, soft morning light"),
];

const IDEAS: [(&str, &str); 3] = [
    ("A harvest mouse on a branch", "A tiny harvest mouse clinging to a thin branch among green leaves, soft natural light, macro photograph"),
    ("A coast road at sunset", "Digital painting of a dark convertible on a winding coastal cliff road, golden hour, white birds in the foreground"),
    ("A quiet reading corner", "A cosy reading corner by a rainy window, warm lamp light, stacked books, watercolour"),
];

enum Stage {
    Idle,
    /// A model is being read from the disk: its name, and how much is there.
    Loading(&'static str, f32),
    Working(Progress),
    /// The picture is there, and is made larger. How far that is, from 0 to 1.
    Upscaling(f32),
    /// A better prompt is being written.
    Writing,
}

/// More than this is slow, or too much for many graphics cards: how many times, and
/// how many megapixels.
const LARGE_TIMES: u32 = 4;
const LARGE_PICTURE: f32 = 40.0;
/// The most a video is upscaled to: 4K. The H.264 file and the RTX upscaler are not made for more.
const H3_UPSCALE_PIXELS: u32 = 3840 * 2160;

/// Whether a video of `size` made `times` as large stays within [`H3_UPSCALE_PIXELS`].
fn h3_upscale_fits(size: Size, times: u32) -> bool {
    (size.w * times) * (size.h * times) <= H3_UPSCALE_PIXELS
}

/// The size of the Generate button, a label that stands upright.
const GO: Vec2 = Vec2::new(92.0, 236.0);
/// From its lower end to the end of the window.
const BELOW_GO: f32 = 24.0;
/// The empty space on the left and right of the window.
const EDGE: f32 = 56.0;
const TOP: f32 = 64.0;
const PROMPT_HEIGHT: f32 = 224.0;
/// The tabs that pull out the styles and the character.
const TAB: f32 = 28.0;
const TABS: [(Drawer, &str, f32, egui::Key, &str); 3] = [
    (Drawer::Styles, "STYLES", 116.0, egui::Key::L, "Looks to pick by an example (Ctrl+L)"),
    (Drawer::Character, "CHARACTER", 156.0, egui::Key::K, "Describe a person with lists and dice (Ctrl+K)"),
    (Drawer::RefMods, "REFMODS", 136.0, egui::Key::R, "Your characters and styles, each from a few pictures (Ctrl+R)"),
];
const DELETE: &str = "Delete: moves it to the Recycle Bin";
const CLOSE_PREVIEW: &str = "Close the preview (Esc)";
const INFO: &str = "Info: the model, LoRAs, seed and everything else it was made with";
/// The names in front of the choices.
const NAMES: f32 = 112.0;

#[derive(Clone, Copy, PartialEq)]
enum Page {
    Folders,
    Downloads,
    Task,
    Styles,
    Lists,
    About,
}

#[derive(Clone, Copy, PartialEq)]
enum Drawer {
    Styles,
    Character,
    RefMods,
}

/// What a loaded picture is for.
#[derive(Clone, Copy, PartialEq)]
enum With {
    /// The model sees it and changes what the prompt says.
    Edit,
    /// The new picture starts from it, instead of from noise alone.
    Remix,
    /// Only the prompt is written from it.
    Describe,
}

/// Which picture slot is being chosen from the pictures made in the app.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Pick {
    FirstFrame,
    LastFrame,
    Reference,
}

/// A picture to work from.
struct Reference {
    file: PathBuf,
    /// A small copy.
    texture: egui::TextureHandle,
    size: Size,
    /// The part that is made new, if not all of it, and how that looks.
    painted: Option<(Painted, egui::TextureHandle)>,
}

/// A picture the next video starts from or ends on.
struct Keyframe {
    file: PathBuf,
    /// A small copy, for the preview beside its choice.
    texture: egui::TextureHandle,
}

/// Pixels that an edited picture starts with, as in Qwen's own script.
const EDITED: u32 = 1 << 20;

/// Z-Image was trained with smaller pictures, and repeats itself beyond this.
const ZIMAGE_LONGEST: u32 = 2048;

/// The field of the prompt.
const PROMPT: &str = "prompt";
/// The height of a trigger word's pill in the prompt, and the room between two.
const PILL: f32 = 24.0;
const PILL_GAP: f32 = 6.0;


/// Asking Civitai about a LoRA.
enum Ask {
    Asking(std::sync::mpsc::Receiver<Result<Option<download::OnCivitai>, String>>),
    Found(download::OnCivitai),
    Failed(String),
}

#[derive(Clone)]
struct Trigger {
    word: String,
    /// Empty when it is the name of the RefMod.
    lora: PathBuf,
    on: bool,
}

impl Trigger {
    fn is_name(&self) -> bool {
        self.lora.as_os_str().is_empty()
    }
}

pub struct App {
    /// The picture that is being made, as far as it is.
    preview: Option<egui::TextureHandle>,
    prompt: String,
    /// The LoRA whose trigger word is being typed, and what has been typed so far.
    trigger_edit: Option<(PathBuf, String)>,
    /// The trigger field should take the keyboard.
    trigger_focus: bool,
    /// What Civitai says about a LoRA.
    trigger_ask: Option<(PathBuf, Ask)>,
    size: Size,
    custom: Option<(u32, u32)>,
    gallery: Gallery,
    /// A finished picture, large, in front of everything else.
    viewer: Option<Viewer>,
    painter: Option<Painter>,
    studio: Studio,
    /// The image that is being made comes from Studio.
    blending: bool,
    /// What follows on the image of the scene.
    casting: VecDeque<(Step, Order)>,
    /// The trigger words in the files of LoRAs, each read once.
    own_triggers: std::cell::RefCell<BTreeMap<PathBuf, Option<String>>>,
    /// The last scene of Studio with all of its people, before any style.
    composed: Option<PathBuf>,
    /// What is made there now is a finished image, and not a step on the way.
    studio_last: bool,
    info: Option<Info>,
    /// The texts for whoever writes the prompts.
    tasks: Tasks,
    /// The new name of one, while it is typed.
    naming: Option<String>,
    /// The style of the image that Studio is making.
    studio_look: Option<&'static str>,
    /// The styles are shown over Studio.
    /// The drawer that is out in Studio, and the one that was the last time.
    studio_drawer: Option<Drawer>,
    last_studio_drawer: Drawer,
    /// The styles in their panel, once it was open.
    styles: Option<Picker>,
    library: Library,
    /// What is pulled out on the right, and what was there last.
    drawer: Option<Drawer>,
    last_drawer: Drawer,
    character: Panel,
    refmods: RefModPanel,
    moodboards_problem: Option<String>,
    /// The example of the chosen style, small.
    style_picture: Option<(&'static str, egui::TextureHandle)>,
    stage: Stage,
    notice: Option<String>,
    show_sizes: bool,
    show_upscale: bool,
    steps: usize,
    guidance: f64,
    /// Both, as they are best for the chosen files. When this changes, they follow.
    usual: (usize, f64),
    seed: u32,
    keep_seed: bool,
    /// Of the last picture.
    last_seed: Option<u32>,
    /// Size and steps of the image that is being made. The choices may already be for the next one.
    making: Option<(Size, usize)>,
    /// The quip that this start of the app begins with.
    quip: u32,
    /// The prompt as it was before it was enhanced.
    idea: Option<String>,
    /// Pictures to edit, in the order of their numbers. The prompt is only written from the first.
    references: Vec<Reference>,
    /// The size before it followed the picture to edit, and the one since.
    followed: Option<(Size, Size)>,
    /// The same for a size that the model can't make.
    shrunk: Option<(Size, Size)>,
    /// Bring the reference picture into view once.
    show_reference: bool,
    /// When the first step was done, and how many seconds are left after the last one.
    pace: Option<(Instant, f32)>,
    /// What the text model made of it. Not done again unless it is changed.
    enhanced: Option<String>,
    /// Make the picture as soon as the prompt is written.
    then_generate: bool,
    /// What is being written is for Studio.
    for_studio: bool,
    /// How many images one press of Generate makes, each with its own seed.
    images: u32,
    /// Another style for every image, and the ones there were since all had their turn.
    dice: bool,
    rolled: Vec<String>,
    /// Words to pick from, and what they made of the prompt for this image.
    lists: Lists,
    drawn: Option<Drawn>,
    /// What somebody does whom only the card describes, another one for each image.
    pose: Option<String>,
    list_editor: list_panel::Editor,
    /// The menu of lists is open, for the words before this place in the prompt.
    listing: Option<usize>,
    /// What came of them, for the strip below the picture.
    batch: Batch,
    /// Which of how many the next one is.
    turn: (u32, u32),
    /// The cards of Zen mode.
    gambit: Gambit,
    /// Whether Windows blurs what is behind the window.
    glass: bool,
    /// What is being made, for the ones after it.
    order: Option<Box<Order>>,
    worker: Worker,
    backend_status: BackendStatus,
    loaded_model: Option<String>,
    pub settings: Settings,
    pub found: Found,
    /// During the search, how many files it has been through.
    pub looking: Option<usize>,
    remembered: BTreeMap<Part, PathBuf>,
    /// What is typed above the open list, and the button it belongs to.
    search: Option<(egui::Id, String)>,
    pub show_settings: bool,
    page: Page,
    pub downloads: Downloads,
    pub update: Update,
    /// Generate was pressed before the models were found.
    waiting: bool,
    /// The MiniMax H3 clip on the main screen, while one is shown or playing.
    video: Option<video::Player>,
    /// Whether the clip's player was drawn on the main screen this frame.
    video_drawn: bool,
    /// A saved clip being read back from its video file: its first-frame picture, and the
    /// answer on its way.
    video_load: Option<(PathBuf, std::sync::mpsc::Receiver<Result<Arc<video::ClipData>, String>>)>,
    /// Every clip made this run, by its first-frame picture, so that it plays again.
    videos: HashMap<PathBuf, Arc<video::ClipData>>,
    /// The pictures the next MiniMax H3 clip starts from and ends on, for image-to-video.
    h3_first: Option<Keyframe>,
    h3_last: Option<Keyframe>,
    /// The picture slot that is being picked from the gallery, while the picker is open.
    generated_pick: Option<Pick>,
    /// Whether `size` and `custom` hold MiniMax H3's choice rather than a picture model's.
    video_sized: bool,
}

impl App {
    pub fn new(cc: &eframe::CreationContext<'_>, glass: bool) -> Self {
        theme::install(&cc.egui_ctx);
        let mut settings = Settings::load();
        let mut tasks = Tasks::load(tasks::folder(store::home()));
        if let Some(name) = settings.task.take().and_then(|t| tasks::from_before(&mut tasks, &t)) {
            settings.instructions = Some(name);
            // If that fails, it is tried again with the next change.
            let _ = tasks.save().and_then(|_| settings.save());
        }
        let (library, read) = Library::new(settings.moodboards.as_deref());
        let mut app = App {
            prompt: String::new(),
            trigger_edit: None,
            trigger_focus: false,
            trigger_ask: None,
            size: settings.size.map_or(sizes::of_shape(sizes::SHAPES[0])[0], |(w, h)| sizes::custom(w, h)),
            custom: None,
            gallery: Gallery::new(&cc.egui_ctx, store::pictures()),
            viewer: None,
            painter: None,
            studio: Studio::default(),
            blending: false,
            casting: VecDeque::new(),
            own_triggers: Default::default(),
            composed: None,
            studio_last: true,
            info: None,
            tasks,
            naming: None,
            studio_look: None,
            studio_drawer: None,
            last_studio_drawer: Drawer::Styles,
            styles: None,
            library,
            drawer: None,
            last_drawer: Drawer::Styles,
            character: Panel::default(),
            refmods: RefModPanel::new(store::refmods()),
            moodboards_problem: None,
            style_picture: None,
            video_drawn: false,
            video_load: None,
            stage: Stage::Idle,
            notice: read.err(),
            show_sizes: false,
            show_upscale: false,
            steps: 0,
            guidance: 0.0,
            usual: (0, 0.0),
            seed: new_seed(),
            keep_seed: false,
            last_seed: None,
            making: None,
            quip: new_seed(),
            idea: None,
            enhanced: None,
            references: Vec::new(),
            followed: None,
            shrunk: None,
            show_reference: false,
            pace: None,
            then_generate: false,
            for_studio: false,
            images: if cfg!(debug_assertions) { std::env::var("APP_DEMO_IMAGES").ok().and_then(|n| n.parse().ok()).unwrap_or(1) } else { 1 },
            dice: cfg!(debug_assertions) && std::env::var_os("APP_DEMO_DICE").is_some(),
            rolled: Vec::new(),
            batch: Batch::default(),
            turn: (1, 1),
            gambit: Gambit::default(),
            glass,
            order: None,
            worker: Worker::start(cc.egui_ctx.clone()),
            backend_status: BackendStatus { choice: settings.backend, ..Default::default() },
            loaded_model: None,
            settings,
            found: Found::default(),
            looking: None,
            remembered: BTreeMap::new(),
            preview: None,
            search: None,
            show_settings: false,
            page: Page::Folders,
            lists: Lists::load(store::home().join("user/lists")),
            drawn: None,
            pose: None,
            list_editor: list_panel::Editor::default(),
            listing: None,
            downloads: Downloads::default(),
            update: Update::default(),
            waiting: false,
            video: None,
            videos: HashMap::new(),
            h3_first: None,
            h3_last: None,
            generated_pick: None,
            video_sized: false,
        };
        app.look();
        app.worker.start_job(Job::ProbeBackend(app.settings.backend));
        #[cfg(debug_assertions)]
        app.demo(&cc.egui_ctx);
        #[cfg(not(debug_assertions))]
        app.look_for_update(&cc.egui_ctx);
        app
    }

    /// `APP_DEMO=reference|edit|remix|edit-several|view|done|loading|working|preview|upscaling|upscale|writing|sizes|models|task|about|update|updating|updated|more-styles|downloads|download|family|gallery|styles|style|character|character-on|refmod|refmod-on|refmod-form|long|page|hidden|no-side|no-prompt|notice`: fills the screen with the
    /// pictures in `APP_HOME`, for looking at the design.
    #[cfg(debug_assertions)]
    fn demo(&mut self, ctx: &egui::Context) {
        let Ok(mode) = std::env::var("APP_DEMO") else { return };
        if let Some(f) = self.gallery.pictures.first().and_then(|p| p.file.as_ref()) {
            self.prompt = crate::gallery::prompt_in(f).unwrap_or_default();
            self.size = sizes::of_shape(sizes::SHAPES[2])[4];
            self.gallery.show(0);
        }
        if let (true, Some((w, h))) = (mode == "page", std::env::var("APP_DEMO_SIZE").ok().and_then(|s| s.split_once('x').and_then(|(w, h)| Some((w.parse().ok()?, h.parse().ok()?))))) {
            self.size = Size { w, h };
        }
        if mode == "working" {
            self.stage = Stage::Working(Progress::Step(3));
        }
        if let (true, Some(p)) = (mode == "view", self.gallery.pictures.first_mut()) {
            // Shrunk, it stands in for the one before upscaling.
            let small = p.file.as_ref().and_then(|f| image::open(f).ok()).map(|i| i.thumbnail(500, 500).to_rgb8());
            p.before = small.map(|i| std::sync::Arc::new(gallery::for_screen(i)));
        }
        if mode == "done" {
            self.settings.boost = Some(true);
        }
        if mode == "upscale" {
            (self.settings.upscale, self.settings.times) = (true, 6);
            self.show_upscale = true;
        }
        if mode == "preview" || mode == "upscaling" {
            // A blurry copy stands in for it: the demo has no models.
            if let Some(i) = self.gallery.pictures.first().and_then(|p| image::open(p.file.as_ref()?).ok()) {
                let small = i.thumbnail(72, 72).to_rgb8();
                let color = egui::ColorImage::from_rgb([small.width() as usize, small.height() as usize], &small);
                self.preview = Some(ctx.load_texture("preview", color, egui::TextureOptions::LINEAR));
            }
            self.pace = Some((Instant::now(), 12.0));
            self.stage = if mode == "preview" { Stage::Working(Progress::Step(std::env::var("APP_STEP").ok().and_then(|s| s.parse().ok()).unwrap_or(3))) } else { Stage::Upscaling(0.42) };
        }
        if mode == "reference" {
            self.settings.enhance = true;
            if let Some(f) = self.gallery.pictures.first().and_then(|p| p.file.clone()) {
                self.refer_to(ctx, f);
            }
            self.prompt = "blonde hair".into();
        }
        if mode == "images" {
            (self.images, self.turn, self.stage) = (8, (4, 8), Stage::Working(Progress::Step(3)));
        }
        if mode.starts_with("images") {
            self.images = 8;
            self.batch.begin(8);
            let files: Vec<_> = self.gallery.pictures.iter().filter_map(|p| p.file.clone()).take(3).collect();
            for (n, f) in files.into_iter().enumerate() {
                self.batch.add(Some(f), Some(3757406527 + n as u32), None, String::new());
            }
            if mode == "images-done" {
                self.batch.end();
                self.gallery.show(1.min(self.gallery.pictures.len() - 1));
            }
        }
        if mode == "remix" {
            self.settings.remix = true;
            if let Some(f) = self.gallery.pictures.first().and_then(|p| p.file.clone()) {
                self.refer_to(ctx, f);
            }
            self.prompt = "a watercolour of an old car in a lake at night".into();
        }
        if mode == "edit" || mode == "edit-sizes" {
            if let Some(f) = self.gallery.pictures.first().and_then(|p| p.file.clone()) {
                self.refer_to(ctx, f);
            }
            self.prompt = "make the sky a warm sunset".into();
        }
        if mode == "paint" || mode == "painted" {
            if let Some(f) = self.gallery.pictures.first().and_then(|p| p.file.clone()) {
                self.refer_to(ctx, f);
            }
            self.prompt = "a red scarf".into();
            self.paint(ctx);
            if let Some(p) = &mut self.painter {
                p.demo();
            }
            if let (true, Some(p), Some(r)) = (mode == "painted", self.painter.take_if(|_| mode == "painted"), self.references.first_mut()) {
                r.painted = p.done().1.map(|p| (p.clone(), painter::overlay(ctx, &p.mask)));
            }
        }
        if mode == "edit-several" {
            // Not `add_references`: the models are not found yet.
            for file in self.gallery.pictures.iter().filter_map(|p| p.file.clone()).take(4).collect::<Vec<_>>() {
                self.add_reference(ctx, file);
            }
            self.prompt = "The cat from".into();
            self.name_in_prompt(ctx, 1);
            self.name_in_prompt(ctx, 2);
        }
        if mode.starts_with("refmod") {
            let files: Vec<PathBuf> = self.gallery.pictures.iter().filter_map(|p| p.file.clone()).collect();
            let names = ["Old Car", "Neon Rain", "Old Knight", "Ice Age", "Diver", "Campfire"];
            for (i, name) in names.iter().enumerate().take(files.len()) {
                let kind = if i % 2 == 1 && i < 4 { refmods::Kind::Style } else { refmods::Kind::Character };
                let pages = (0..=(i * 2) % 3).map(|n| refmods::Page::open(&files[(i + n) % files.len()]).expect("a picture").0).collect();
                let file = self.refmods.shelf.save(&refmods::Album { name: name.to_string(), kind, whom: None, pages }, None).expect("saved");
                if i == 2 {
                    self.settings.refmod = Some(file);
                }
            }
            self.prompt = "eats noodles at a street stall".into();
            self.drawer = (mode != "refmod-on").then_some(Drawer::RefMods);
            if mode == "refmod-form" {
                self.refmods.demo(ctx, &files[..3.min(files.len())]);
            }
        }
        if mode == "trigger" {
            let lora = self.settings.loras[0].0.clone();
            self.trigger_edit = Some((lora.clone(), self.settings.lora_triggers[&lora].clone()));
            self.trigger_ask = Some((lora, Ask::Found(download::OnCivitai { words: vec!["a word".into()], page: "https://civitai.com".into() })));
        }
        if mode == "loading" {
            self.stage = Stage::Loading("the model", 0.45);
        }
        if mode == "long" {
            self.settings.enhance = true;
            self.prompt = "a long and detailed prompt with many words, ".repeat(40);
        }
        if mode == "writing" {
            self.stage = Stage::Writing;
        }
        if mode == "done" {
            self.idea = Some("a car on a coast road".into());
            self.settings.enhance = true;
        }
        self.settings.hide_sidebar = mode == "hidden" || mode == "no-side";
        self.settings.hide_prompt = mode == "hidden" || mode == "no-prompt";
        if mode == "notice" {
            self.notice = Some("Not upscaled, this is the image in its normal size. Your graphics card ran out of memory. Try fewer times.".into());
        }
        self.gallery.open = mode == "gallery";
        if let Ok(f) = std::env::var("APP_DEMO_MOODBOARDS") {
            self.library = Library::new(Some(f.as_ref())).0;
        }
        if mode == "styles" || mode == "style" {
            self.settings.style = Some("watercolor".into());
            self.prompt = "a cat on a roof".into();
            self.settings.favourite_styles.insert("classical-oil-painting".into());
            self.drawer = (mode == "styles").then_some(Drawer::Styles);
            let mut picker = Picker::new(if self.library.moodboards > 0 { Shelf::Moodboards } else { Shelf::All });
            picker.search = std::env::var("APP_DEMO_SEARCH").unwrap_or_default();
            self.styles = Some(picker);
        }
        if mode == "character" || mode == "character-on" {
            self.settings.character = Default::default();
            self.settings.character.on = true;
            self.settings.character.order.seed = 7;
            self.settings.character.order.picks.insert("hair_color".into(), character::Pick::Fixed("copper".into()));
            self.prompt = "she holds a cup of coffee".into();
            self.drawer = (mode == "character").then_some(Drawer::Character);
            self.character = Panel::demo(std::env::var("APP_STEP").ok().and_then(|s| s.parse().ok()).unwrap_or(2));
        }
        if mode == "outfit" {
            self.settings.character = Default::default();
            self.settings.character.outfit = Some(Outfit::new(crate::costume::Kind::Archetype, crate::costume::Wish::Any(None), 5, &mut Vec::new()));
            self.prompt = "2 robots, a duck".into();
            self.drawer = Some(Drawer::Character);
        }
        if mode.starts_with("studio") {
            self.settings.studio = true;
            let files: Vec<PathBuf> = std::env::var("APP_DEMO_LAYERS").unwrap_or_default().split(';').filter(|f| !f.is_empty()).map(PathBuf::from).collect();
            // The last picture is that of a RefMod, for the mannequin that is picked.
            let mut files = files;
            if mode == "studio-cast" {
                let page = refmods::Page::open(&files.pop().expect("a picture")).expect("a picture").0;
                self.refmods.shelf.save(&refmods::Album { name: "Petunia".into(), kind: refmods::Kind::Character, whom: None, pages: vec![page] }, None).expect("saved");
            }
            let mode = mode.replace("studio-cast", "studio-figure");
            self.studio.demo(ctx, &files, &mode, self.refmods.shelf.all.first());
            self.gallery.shown = None;
            self.studio_drawer = std::env::var("APP_DEMO_DRAWER").ok().and_then(|d| [Drawer::Styles, Drawer::Character, Drawer::RefMods].into_iter().zip(["styles", "character", "refmods"]).find(|n| n.1 == d).map(|n| n.0));
            if mode == "studio-styles" {
                self.settings.studio_styles = self.library.styles.iter().zip([1.0, 2.5, 3.0]).map(|(s, n)| (s.id.clone(), n)).collect();
                self.studio_drawer = Some(Drawer::Styles);
            }
            if mode == "studio-making" {
                (self.blending, self.stage) = (true, Stage::Working(Progress::Step(3)));
            }
            if mode == "studio-made" {
                let img = image::open(files.last().expect("a file")).expect("a picture").into_rgb8();
                self.studio.made(ctx, ctx.load_texture("made", gallery::for_screen(img), egui::TextureOptions::LINEAR), files.last().cloned());
            }
        }
        if mode == "gambit" {
            self.settings.zen = true;
            self.prompt = "2 robots, a duck".into();
            self.gambit.demo(&self.library.styles, &self.lists);
        }
        self.show_sizes = mode == "sizes" || mode == "edit-sizes";
        self.show_settings = ["models", "task", "downloads", "more-styles", "lists", "about", "update", "updating", "updated"].contains(&mode.as_str());
        match mode.as_str() {
            "task" => self.page = Page::Task,
            "typing" => {
                self.prompt = "a {red|blue|golden} dragon with __objects__ in __pl".into();
                let id = egui::Id::unique(PROMPT);
                let mut state = egui::widgets::text_edit::TextEditState::default();
                state.cursor.set_char_range(Some(egui::text::CCursorRange::one(egui::text::CCursor::new(self.prompt.chars().count()))));
                state.store(ctx, id);
                ctx.memory_mut(|m| m.request_focus(id));
            }
            "more-styles" => self.page = Page::Styles,
            "lists" => self.page = Page::Lists,
            "downloads" => self.page = Page::Downloads,
            "about" => self.page = Page::About,
            "update" | "updating" | "updated" | "news" => self.update.demo(&mode),
            _ => {}
        }
        if std::env::var_os("APP_DEMO_NEWS").is_some() {
            self.update.demo("news");
            egui::Popup::open_id(ctx, egui::Id::unique("news"));
        }
        if let Ok(lora) = std::env::var("APP_DEMO_LORA") {
            self.settings.loras = vec![(lora.into(), 0.8)];
        }
    }

    pub fn look(&mut self) {
        (self.found, self.looking) = (Found::default(), Some(0));
        // The files picked last can be used before the search comes to them.
        self.remembered = self.settings.files.clone();
        self.remembered.retain(|_, f| f.is_file());
        self.worker.look(self.settings.folders.clone());
    }

    /// Without a card that it can use, the window looks as it would with one.
    fn active_backend_kind(&self) -> BackendKind {
        let usual = if cfg!(feature = "vulkan") && !cfg!(feature = "cuda") { BackendKind::Vulkan } else { BackendKind::Cuda };
        self.backend_status.active.unwrap_or(usual)
    }

    /// The name of the graphics card, or why there is none to use. `None` until it is known.
    fn card_words(&self) -> Option<Result<String, String>> {
        let BackendStatus { device_label, error, .. } = &self.backend_status;
        device_label.clone().map(Ok).or(error.clone().map(Err))
    }

    /// Remix, RefMods, painting over a part and the style slider need our own code for the
    /// models. Vulkan has another engine.
    fn has_own_engine(&self) -> bool {
        self.active_backend_kind() == BackendKind::Cuda
    }

    /// Whether this model can take a RefMod.
    fn takes_refmods(&self) -> bool {
        self.family().takes_refmods() && self.has_own_engine()
    }

    fn capabilities(&self) -> BackendCapabilities {
        backend_capabilities(self.active_backend_kind())
    }

    fn is_supported_part_file(&self, part: Part, path: &Path) -> bool {
        let backend = self.active_backend_kind();
        if backend == BackendKind::Vulkan && part == Part::Klein9 {
            // Sandman Overlock is explicitly excluded in C11.
            let lower = models::name(path).to_lowercase();
            if lower.contains("sandman") || lower.contains("overlock") {
                return false;
            }
        }
        if part != Part::ZImageText {
            return true;
        }
        let is_gguf = path.extension().is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
        let is_fp8_mixed = models::name(path).to_lowercase().contains("fp8_mixed");
        match backend {
            BackendKind::Vulkan => is_gguf || !is_fp8_mixed,
            BackendKind::Cuda => !is_gguf,
            BackendKind::None => true,
        }
    }

    /// The file to use for a part: the one picked last, if it is still there.
    fn chosen(&self, part: Part) -> Option<&PathBuf> {
        if let (Some(_), Some(f)) = (self.looking, self.remembered.get(&part)) {
            if self.is_supported_part_file(part, f) {
                return Some(f);
            }
        }
        let all = self.found.all(part);
        all.iter()
            .filter(|f| self.is_supported_part_file(part, f))
            .find(|f| Some(*f) == self.settings.files.get(&part))
            .or_else(|| all.iter().find(|f| self.is_supported_part_file(part, f)))
    }

    /// The kind of image model in use. Another one steps in where it is missing.
    fn family(&self) -> Family {
        let caps = self.capabilities();
        let allowed = |f: Family| caps.families.is_empty() || caps.families.contains(&f);
        let there = |f: Family| allowed(f) && self.chosen(f.parts()[0]).is_some();
        let wanted = self.settings.family;
        if there(wanted) {
            wanted
        } else {
            caps.families
                .iter()
                .copied()
                .find(|f| there(*f))
                .or_else(|| caps.families.first().copied())
                .unwrap_or_else(|| Family::ALL.into_iter().find(|f| there(*f)).unwrap_or(wanted))
        }
    }

    fn loras(&mut self) -> &mut Vec<(PathBuf, f64)> {
        match self.family() {
            Family::Krea2 => &mut self.settings.loras,
            Family::Moss => &mut self.settings.moss_loras,
            Family::Qwen21 => &mut self.settings.qwen21_loras,
            Family::ZImage => &mut self.settings.zimage_loras,
            Family::Klein4 => &mut self.settings.klein4_loras,
            Family::Klein9 => &mut self.settings.klein9_loras,
            Family::QwenEdit2511 => &mut self.settings.qwen_edit2511_loras,
            Family::MiniMaxH3 => &mut self.settings.h3_loras,
        }
    }

    /// The LoRAs in use for the chosen model, without changing anything.
    fn using_loras(&self) -> &[(PathBuf, f64)] {
        self.loras_of(self.family())
    }

    fn loras_of(&self, family: Family) -> &[(PathBuf, f64)] {
        match family {
            Family::Krea2 => &self.settings.loras,
            Family::Moss => &self.settings.moss_loras,
            Family::Qwen21 => &self.settings.qwen21_loras,
            Family::ZImage => &self.settings.zimage_loras,
            Family::Klein4 => &self.settings.klein4_loras,
            Family::Klein9 => &self.settings.klein9_loras,
            Family::QwenEdit2511 => &self.settings.qwen_edit2511_loras,
            Family::MiniMaxH3 => &self.settings.h3_loras,
        }
    }

    /// Every trigger word of the LoRAs in use, without repeats.
    fn all_triggers(&self) -> Vec<Trigger> {
        if !family_supports_lora(self.active_backend_kind(), self.family()) {
            return Vec::new();
        }
        let mut words: Vec<Trigger> = Vec::new();
        for (lora, _) in self.using_loras() {
            let off = self.settings.lora_triggers_off.get(lora);
            for word in self.settings.lora_triggers.get(lora).into_iter().flat_map(|w| each_trigger(w)) {
                if !words.iter().any(|w| w.word.eq_ignore_ascii_case(&word)) {
                    words.push(Trigger { on: off.is_none_or(|o| !o.contains(&word)), word, lora: lora.clone() });
                }
            }
        }
        words
    }

    fn active_triggers(&self) -> Vec<String> {
        self.all_triggers().into_iter().filter(|t| t.on).map(|t| t.word).collect()
    }

    fn switch_trigger(&mut self, t: &Trigger) {
        if t.is_name() {
            if let Some(file) = self.settings.refmod.clone() {
                let off = &mut self.settings.refmod_names_off;
                if t.on { off.insert(file); } else { off.remove(&file); }
                self.save_settings();
            }
            return;
        }
        let off = self.settings.lora_triggers_off.entry(t.lora.clone()).or_default();
        if t.on {
            off.insert(t.word.clone());
        } else {
            off.remove(&t.word);
        }
        if off.is_empty() {
            self.settings.lora_triggers_off.remove(&t.lora);
        }
        self.save_settings();
    }

    /// The prompt with the trigger words of the LoRAs in use at its end.
    fn with_triggers(&self, prompt: &str) -> String {
        append_triggers(prompt, &self.active_triggers())
    }

    /// Saves what is typed in the open trigger field, and closes it.
    fn keep_trigger(&mut self) -> bool {
        let Some((lora, draft)) = self.trigger_edit.take() else { return false };
        // An address to look up is no word.
        let words = if download::civitai_version(&draft).is_some() { Vec::new() } else { each_trigger(&draft) };
        if words.is_empty() && !draft.trim().is_empty() {
            return false;
        }
        if let Some(off) = self.settings.lora_triggers_off.get_mut(&lora) {
            off.retain(|w| words.contains(w));
        }
        self.settings.lora_triggers_off.retain(|_, off| !off.is_empty());
        if words.is_empty() {
            self.settings.lora_triggers.remove(&lora);
        } else {
            self.settings.lora_triggers.insert(lora, words.join(", "));
        }
        true
    }

    /// What came of asking Civitai goes into the field. The words of the first line are on, and
    /// the others, often for another outfit or pose, wait to be switched on.
    fn hear_civitai(&mut self) {
        let Some((lora, Ask::Asking(answer))) = &self.trigger_ask else { return };
        let Ok(answer) = answer.try_recv() else { return };
        let lora = lora.clone();
        let next = match answer {
            Ok(Some(found)) => {
                if let Some((_, draft)) = self.trigger_edit.as_mut().filter(|(l, _)| *l == lora) {
                    let mut all = if download::civitai_version(draft).is_some() { Vec::new() } else { each_trigger(draft) };
                    let empty = all.is_empty();
                    for (line, words) in found.words.iter().enumerate() {
                        for word in each_trigger(words) {
                            if all.iter().any(|w| w.eq_ignore_ascii_case(&word)) {
                                continue;
                            }
                            if line > 0 || !empty {
                                self.settings.lora_triggers_off.entry(lora.clone()).or_default().insert(word.clone());
                            }
                            all.push(word);
                        }
                    }
                    *draft = all.join(", ");
                    if !all.is_empty() {
                        self.settings.lora_triggers.insert(lora.clone(), draft.clone());
                        self.save_settings();
                    }
                }
                Ask::Found(found)
            }
            Ok(None) => Ask::Failed("Civitai doesn't know this file. Paste the link of its page or its AIR here, and try again.".into()),
            Err(e) => Ask::Failed(e),
        };
        self.trigger_ask = Some((lora, next));
    }

    /// The open field for the trigger words of a LoRA. Returns whether they changed.
    fn trigger_field(&mut self, ui: &mut egui::Ui, lora: &Path) -> bool {
        self.hear_civitai();
        let Some((_, draft)) = &mut self.trigger_edit else { return false };
        let version = download::civitai_version(draft);
        let focus = std::mem::take(&mut self.trigger_focus);
        let mut finish = None;
        let area = ui.vertical(|ui| {
            let mut start = false;
            ui.horizontal(|ui| {
                let field = egui::TextEdit::singleline(draft)
                    .id(egui::Id::unique(("lora-trigger", lora)))
                    .hint_text("Trigger words, with commas between")
                    .desired_width((ui.available_width() - 76.0).max(80.0))
                    .margin(Margin::symmetric(8, 6))
                    .background_color(theme::RAISED);
                let field = ui.add(field).on_hover_text("They go to the end of your prompt whenever this LoRA is on. For example: sks person");
                if focus {
                    field.request_focus();
                }
                if field.lost_focus() {
                    let (enter, escape) = ui.input(|i| (i.key_pressed(egui::Key::Enter), i.key_pressed(egui::Key::Escape)));
                    start = enter && version.is_some();
                    finish = if start { None } else if enter { Some(true) } else { escape.then_some(false) };
                }
                if icon_button(ui, "Save", &icons::CHECK).clicked() {
                    finish = Some(true);
                }
                if icon_button(ui, "Cancel", &icons::CLOSE).clicked() {
                    finish = Some(false);
                }
            });
            let ask = self.trigger_ask.as_ref().filter(|(l, _)| l == lora).map(|(_, ask)| ask);
            match ask {
                Some(Ask::Asking(_)) => drop(ui.label(theme::muted("Looking on Civitai…"))),
                Some(Ask::Found(found)) if version.is_none() => {
                    ui.horizontal(|ui| {
                        ui.label(theme::muted(if found.words.is_empty() { "Its page names no trigger words." } else { "Click a word above your prompt to switch it." }));
                        ui.hyperlink_to(RichText::new("Its page").color(theme::YELLOW), &found.page);
                    });
                }
                other => {
                    if let Some(Ask::Failed(e)) = other {
                        ui.label(theme::muted(e.as_str()).color(theme::WARN));
                    }
                    let hint = "Sends the fingerprint of this file to civitai.com, which answers with its trigger words and its page. With a page's link or an AIR in the field, it asks for that instead. The app never does that by itself.";
                    start |= action(ui, &icons::DOWN, "Find on Civitai", true).on_hover_text(hint).clicked();
                }
            }
            start
        });
        if area.inner {
            let file = lora.to_path_buf();
            self.trigger_ask = Some((file.clone(), Ask::Asking(crate::update::aside(ui.ctx(), move || match version {
                Some(version) => download::civitai_by_version(version),
                None => download::on_civitai(&file),
            }))));
        }
        // A click anywhere else keeps what is typed. The LoRA's own row, with the pencil, is above.
        let near = area.response.rect.with_min_y(area.response.rect.top() - 40.0).with_max_x(f32::INFINITY);
        if ui.input(|i| i.pointer.any_pressed() && i.pointer.interact_pos().is_some_and(|p| !near.contains(p))) {
            finish = finish.or(Some(true));
        }
        match finish {
            Some(true) => self.keep_trigger(),
            Some(false) => {
                self.trigger_edit = None;
                false
            }
            None => false,
        }
    }

    /// Whether a negative prompt does anything. It is what guidance steers away from, so models
    /// made to be quick, which go without guidance, have none.
    fn avoids(&self) -> bool {
        if self.video() {
            return false;
        }
        // Qwen Image 2.1 hardly listens to one, but well to VSF.
        let steers = match self.family() {
            Family::Krea2 => false,
            Family::Qwen21 => !self.can_flip(),
            _ => true,
        };
        self.flips() || !self.zen() && steers && self.guidance > 1.0
    }

    /// What the image should not have, without weights.
    fn unwanted(&self) -> String {
        if !self.avoids() {
            return String::new();
        }
        words::against(&self.settings.negative, 1.0).into_iter().map(|(word, _)| word).collect::<Vec<_>>().join(", ")
    }

    /// Zen mode shows only what an image needs. What it hides counts as if nobody had touched
    /// it, so nothing unseen changes an image, and is back in Advanced mode.
    fn zen(&self) -> bool {
        self.settings.zen
    }

    /// Steps and guidance.
    fn pace(&self) -> (usize, f64) {
        if self.zen() { self.usual } else { (self.steps, self.guidance) }
    }

    fn keeps_seed(&self) -> bool {
        self.keep_seed && !self.zen()
    }

    fn boost(&self) -> f64 {
        self.settings.boost_strength.filter(|_| !self.zen()).unwrap_or(USUAL_BOOST)
    }

    /// Whether this model can stay away from words without guidance, which takes no more time.
    fn can_flip(&self) -> bool {
        self.family().flips() && self.has_own_engine()
    }

    /// Whether it does so now. Then it needs no negative prompt.
    fn flips(&self) -> bool {
        self.can_flip() && self.settings.vsf
    }

    /// Another model or LoRA may need other steps.
    fn follow_files(&mut self) {
        let family = self.family();
        let model = self.chosen(family.parts()[0]).cloned();
        let loras: Vec<PathBuf> = self.loras().iter().map(|l| l.0.clone()).collect();
        let usual = family.usual(model.iter().chain(&loras).map(PathBuf::as_path));
        if usual != self.usual {
            self.usual = usual;
            (self.steps, self.guidance) = usual;
        }
        // Video and pictures keep their own last size: sides that MiniMax H3 needs are
        // not those of a picture, and switching back must not leave a custom size behind.
        let video = family == Family::MiniMaxH3;
        if video != self.video_sized {
            if self.video_sized {
                self.settings.h3_size = Some((self.size.w, self.size.h));
            } else {
                self.settings.size = Some((self.size.w, self.size.h));
            }
            self.video_sized = video;
            self.followed = None;
            self.shrunk = None;
            self.custom = None;
            self.size = if video {
                let (w, h) = self.settings.h3_size.filter(|&(w, h)| video::is_size(w, h)).unwrap_or((video::ZEN.0, video::ZEN.1));
                Size { w, h }
            } else {
                // Only one a picture model can make: an old video dimension is left out.
                let fallback = sizes::of_shape(sizes::SHAPES[0])[0];
                self.settings
                    .size
                    .map(|(w, h)| Size { w, h })
                    .filter(|&s| sizes::custom(s.w, s.h) == s)
                    .unwrap_or(fallback)
            };
            self.save_settings();
        }
    }

    /// Only Krea 2 on CUDA has prompt boost, for new pictures.
    fn boosts(&self) -> bool {
        let caps = self.capabilities();
        caps.kind == BackendKind::Cuda && caps.families.contains(&Family::Krea2) && (self.zen() || self.settings.boosts()) && self.family() == Family::Krea2 && !self.edits()
    }

    pub fn save_settings(&mut self) {
        self.notice = self.tasks.save().and_then(|_| self.settings.save()).err();
    }

    /// The button was pressed, so it may be someone new. Not for a prompt that is used as
    /// it is, from an older picture.
    fn go(&mut self) {
        if self.video() {
            if self.draw_words() {
                self.generate();
            }
            return;
        }
        if self.plays() {
            // The cards go on the user's own words, one card for each image.
            self.forget_enhanced();
            self.gambit.play(self.turn.0 as usize - 1);
        }
        let as_it_is = self.enhanced.as_ref() == Some(&self.prompt) && self.idea.is_none();
        if self.has_person() && self.settings.character.every && !as_it_is {
            self.character.roll(&mut self.settings.character);
            self.forget_enhanced();
            self.save_settings();
        }
        // After the person, whom it has to suit.
        let own = self.settings.character.outfit.as_ref();
        if own.is_some_and(Outfit::is_any) && self.outfit() == own && !as_it_is {
            self.character.whom = self.whom();
            self.character.roll_outfit(&mut self.settings.character);
            self.forget_enhanced();
            self.save_settings();
        }
        // Nothing else says it, and the RefMod's picture would give every image its own.
        let pose = self.gambit.played().is_some() && self.names_only();
        self.pose = if pose { self.lists.draw("__poses__", new_seed()).ok().map(|d| d.text) } else { None };
        if self.dice && self.gambit.played().is_none() {
            self.roll_style();
        }
        if as_it_is || self.draw_words() {
            self.generate();
            if matches!(self.stage, Stage::Idle) && !self.waiting {
                // It could not start.
                self.end_game();
            }
        } else {
            (self.order, self.turn) = (None, (1, 1));
            self.batch.end();
            self.end_game();
        }
    }

    /// Whether the picked cards decide what is made.
    fn plays(&self) -> bool {
        self.zen() && self.gambit.picked() > 0
    }

    /// How many images Generate makes.
    fn to_make(&self) -> u32 {
        if self.plays() { self.gambit.picked() as u32 } else { self.images }
    }

    /// The card's style and outfit were only for its image.
    fn end_game(&mut self) {
        if self.gambit.played().is_some() {
            self.forget_enhanced();
            self.gambit.end();
        }
    }

    /// What chance picked for this image, for the strip.
    fn picked_words(&self) -> String {
        let outfit = self.outfit().filter(|o| o.is_any() || self.gambit.played().is_some()).map(|o| o.name.clone());
        let idea = self.gambit.played().and_then(|c| c.words()).map(String::from);
        let lists = self.drawn.iter().flat_map(|d| d.picked.iter().cloned());
        outfit.into_iter().chain(idea).chain(lists).collect::<Vec<_>>().join(", ")
    }

    /// Picks the words for this image, if the prompt asks for some. False when one of its
    /// lists is not there.
    fn draw_words(&mut self) -> bool {
        self.drawn = None;
        let own = if self.enhanced.as_ref() == Some(&self.prompt) { self.idea.as_ref().unwrap_or(&self.prompt) } else { &self.prompt };
        if !lists::has(own) {
            return true;
        }
        // Other words need another prompt.
        self.forget_enhanced();
        match self.lists.draw(&self.prompt, new_seed()) {
            Ok(drawn) => {
                self.drawn = Some(drawn);
                true
            }
            Err(name) => {
                self.notice = Some(format!("There is no list called \"{name}\". Settings, Lists shows those that there are."));
                false
            }
        }
    }

    /// The user's words, with those from the lists in their places.
    fn own_words(&self) -> &str {
        self.drawn.as_ref().filter(|d| d.from == self.prompt).map_or(&self.prompt, |d| &d.text)
    }

    /// Another style by chance, from those that the Styles panel shows. None comes twice
    /// before all had their turn.
    fn roll_style(&mut self) {
        let shown = self.styles.as_ref().map(|p| p.matching(&self.library, &self.settings.favourite_styles)).filter(|s| !s.is_empty());
        let shown = shown.unwrap_or_else(|| self.library.styles.clone());
        let mut left: Vec<_> = shown.iter().filter(|s| !self.rolled.contains(&s.id)).collect();
        if left.is_empty() {
            self.rolled.clear();
            left = shown.iter().collect();
        }
        if let Some(style) = left.get(new_seed() as usize % left.len().max(1)) {
            let id = style.id.clone();
            self.rolled.push(id.clone());
            self.set_style(Some(id));
        }
    }

    /// Whether MiniMax H3, which makes videos, is the chosen model.
    fn video(&self) -> bool {
        self.family() == Family::MiniMaxH3
    }

    /// The frames the next video has, from the saved choice.
    fn h3_frames(&self) -> usize {
        self.settings.h3_frames.filter(|f| video::LENGTHS.iter().any(|(_, n)| n == f)).unwrap_or(video::USUAL_FRAMES)
    }

    /// Makes a video with MiniMax H3 instead of a picture.
    fn generate_video(&mut self) {
        self.notice = None;
        if self.active_backend_kind() != BackendKind::Cuda {
            self.notice = Some(
                self.backend_status
                    .error
                    .clone()
                    .unwrap_or_else(|| "MiniMax H3 makes videos on an NVIDIA graphics card (CUDA). Settings, Backend can pick CUDA.".into()),
            );
            return;
        }
        let parts = Family::MiniMaxH3.parts();
        let chosen = (self.chosen(parts[0]).cloned(), self.chosen(parts[1]).cloned(), self.chosen(parts[2]).cloned());
        let (Some(model), Some(text), Some(vae)) = chosen else {
            self.waiting = self.looking.is_some();
            if !self.waiting {
                self.open_downloads();
            }
            if self.waiting {
                self.notice = Some("Still looking for the MiniMax H3 files. Your video starts as soon as they are found.".into());
            }
            return;
        };
        if self.enhances() && self.enhanced.as_ref() != Some(&self.prompt) && self.has_idea() {
            if self.writer().is_some() {
                return self.enhance(true);
            }
            self.waiting = self.looking.is_some();
            if self.waiting {
                self.notice = Some("Still looking for a model that can write your prompt. Your video starts as soon as it is found.".into());
                return;
            }
            self.notice = Some("Your prompt was used as it is. Enhance prompt needs a model that writes, such as Qwen3.5 9B from the Downloads page.".into());
        }
        if !self.keeps_seed() {
            self.seed = new_seed();
        }
        self.last_seed = Some(self.seed);
        let (size, frames, steps) = if self.zen() {
            (Size { w: video::ZEN.0, h: video::ZEN.1 }, video::USUAL_FRAMES, video::USUAL_STEPS)
        } else {
            let saved = self.settings.h3_size.filter(|&(w, h)| video::is_size(w, h)).map(|(w, h)| Size { w, h });
            let size = if video::is_size(self.size.w, self.size.h) { self.size } else { saved.unwrap_or(Size { w: video::ZEN.0, h: video::ZEN.1 }) };
            (size, self.h3_frames(), self.steps.clamp(1, 100))
        };
        self.size = size;
        if self.settings.h3_size != Some((size.w, size.h)) {
            // Kept apart from the size of pictures, so going back to another model finds ours again.
            self.settings.h3_size = Some((size.w, size.h));
            self.save_settings();
        }
        let files = Files { image_model: model, text_encoder: vec![text], decoder: vae };
        let upscale = if self.rtx_card() && self.settings.h3_upscale {
            let dir = self.vfx_dir();
            if nvvfx::installed(&dir) {
                Some(worker::VideoUpscale { times: self.h3_upscale_times(), dir })
            } else {
                self.waiting = self.looking.is_some();
                if self.waiting {
                    self.notice = Some("Still looking for the RTX upscaler. Your video starts as soon as it is found.".into());
                } else {
                    self.open_downloads();
                    self.notice = Some("The RTX upscaler is not downloaded. Settings can download it, or switch Upscale off to make the video as it is.".into());
                }
                return;
            }
        } else {
            None
        };
        let prompt = self.with_triggers(&self.prompt);
        let loras = self.loras().clone();
        self.stage = Stage::Loading("the text encoder", 0.0);
        self.making = Some((size, steps));
        self.pace = None;
        self.gallery.open = false;
        self.drawer = None;
        self.preview = None;
        self.video = None;
        let order = Box::new(VideoOrder {
            backend: self.settings.backend,
            attention_mode: self.settings.attention_mode,
            files,
            prompt,
            width: size.w as usize,
            height: size.h as usize,
            frames,
            steps,
            seed: self.seed.into(),
            audio_vae: self.chosen(Part::H3AudioVae).cloned(),
            loras,
            first: self.h3_first.as_ref().map(|k| k.file.clone()),
            last: self.h3_last.as_ref().map(|k| k.file.clone()),
            upscale,
        });
        self.worker.start_job(Job::Video(order));
    }

    /// Uses a picture as the first or the last frame of the next clip. False and a notice if it can't be read.
    fn set_keyframe(&mut self, ctx: &egui::Context, first: bool, file: PathBuf) -> bool {
        match gallery::open(&file) {
            Ok(img) => {
                let texture = ctx.load_texture("keyframe", gallery::for_screen(img.thumbnail(256, 256).into_rgb8()), egui::TextureOptions::LINEAR);
                let frame = Keyframe { file, texture };
                if first {
                    self.h3_first = Some(frame);
                } else {
                    self.h3_last = Some(frame);
                }
                self.notice = None;
                true
            }
            Err(e) => {
                self.notice = Some(format!("This image can't be read: {e}"));
                false
            }
        }
    }

    /// A picture row for image-to-video: Load image, From generated, the preview and a way to take it off.
    fn video_keyframe_line(&mut self, ui: &mut egui::Ui, label: &str, first: bool) {
        const SIDE: f32 = 84.0;
        let ctx = ui.ctx().clone();
        let drawn = if first { self.h3_first.as_ref() } else { self.h3_last.as_ref() };
        let has_frame = drawn.is_some();
        let hint = if first { "A picture the video starts from" } else { "A picture the video ends on" };
        let (mut load, mut from_generated, mut clear) = (false, false, false);
        line(ui, label, |ui| {
            ui.horizontal_wrapped(|ui| {
                load |= action(ui, &icons::LOAD, "Load image", true).on_hover_text(hint).clicked();
                from_generated |= action(ui, &icons::GALLERY, "From generated", true).on_hover_text("Uses an image you made").clicked();
                if has_frame {
                    clear |= icon_button(ui, "Takes the picture away", &icons::TRASH).clicked();
                }
            });
            if let Some(k) = drawn {
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    let (area, r) = ui.allocate_exact_size(Vec2::splat(SIDE), Sense::hover());
                    square(ui, &k.texture, area);
                    r.on_hover_ui(|ui| drop(ui.add(egui::Image::from_texture(&k.texture).max_size(Vec2::splat(256.0)))));
                    ui.add_space(6.0);
                    let name = k.file.file_name().map_or_else(|| k.file.display().to_string(), |n| n.to_string_lossy().into_owned());
                    ui.add(egui::Label::new(theme::muted(name)).truncate()).on_hover_text(k.file.display().to_string());
                });
                ui.add_space(6.0);
            }
        });
        if load {
            let dialog = rfd::FileDialog::new().set_title(label).add_filter("Image", &["png", "jpg", "jpeg", "webp"]);
            if let Some(f) = dialog.pick_file() {
                self.set_keyframe(&ctx, first, f);
            }
        }
        if clear {
            if first {
                self.h3_first = None;
            } else {
                self.h3_last = None;
            }
        }
        if from_generated {
            self.pick_generated(if first { Pick::FirstFrame } else { Pick::LastFrame });
        }
    }

    /// Opens the picker of pictures made in the app for one of the picture slots.
    fn pick_generated(&mut self, pick: Pick) {
        self.gallery.refresh();
        self.generated_pick = Some(pick);
    }

    /// Chooses a first frame, last frame or reference picture from the pictures made in the app.
    fn generated_picker(&mut self, ctx: &egui::Context) {
        let Some(pick) = self.generated_pick else { return };
        let (title, about) = match pick {
            Pick::FirstFrame => ("FIRST FRAME FROM GENERATED", "Pick a picture you made for the first frame."),
            Pick::LastFrame => ("LAST FRAME FROM GENERATED", "Pick a picture you made for the last frame."),
            Pick::Reference => ("REFERENCE FROM GENERATED", "Pick a picture you made to use as your reference."),
        };
        let look = egui::Frame::new().fill(theme::PANEL).stroke(Stroke::new(1.0, theme::LINE)).inner_margin(Margin::same(24));
        let id = egui::Id::unique("generated picker");
        let area = egui::Modal::default_area(id).anchor(Align2::CENTER_CENTER, Vec2::new(0.0, 14.0));
        let current = match pick {
            Pick::FirstFrame => self.h3_first.as_ref().map(|k| k.file.clone()),
            Pick::LastFrame => self.h3_last.as_ref().map(|k| k.file.clone()),
            Pick::Reference => self.references.first().map(|r| r.file.clone()),
        };
        let mut picked: Option<PathBuf> = None;
        let mut open = true;
        let modal = egui::Modal::new(id).area(area).frame(look).show(ctx, |ui| {
            ui.set_width(620.0);
            ui.horizontal(|ui| {
                ui.label(RichText::new(title).font(theme::black(20.0)));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    open &= !icon_button(ui, "Close (Esc)", &icons::CLOSE).clicked();
                });
            });
            ui.label(theme::muted(about));
            ui.add_space(10.0);
            const GAP: f32 = 8.0;
            let count = self.gallery.pictures.len();
            if count == 0 {
                ui.label(theme::muted("No images yet. Make one first, then choose it here."));
                return;
            }
            let width = ui.available_width() - 16.0;
            let columns = ((width + GAP) / (130.0 + GAP)).floor().max(1.0) as usize;
            let side = ((width + GAP) / columns as f32 - GAP).floor().max(60.0);
            egui::ScrollArea::vertical().id_salt("generated picker grid").max_height(420.0).auto_shrink([false, true]).show_rows(ui, side + GAP, count.div_ceil(columns), |ui, rows| {
                for row in rows {
                    ui.horizontal(|ui| {
                        for i in row * columns..((row + 1) * columns).min(count) {
                            self.gallery.want_small(i);
                            let p = &self.gallery.pictures[i];
                            let clickable = p.file.is_some() && !p.broken;
                            let (rect, r) = ui.allocate_exact_size(Vec2::splat(side), if clickable { Sense::click() } else { Sense::hover() });
                            match p.small.as_ref().or(p.full.as_ref()) {
                                Some(t) => egui::Image::from_texture(t).paint_at(ui, rect),
                                None => {
                                    ui.painter().rect_filled(rect, 0.0, theme::RAISED);
                                    if p.broken {
                                        ui.painter().text(rect.center(), Align2::CENTER_CENTER, "Can't be read", FontId::proportional(13.5), theme::MUTED);
                                    }
                                }
                            }
                            if p.file.as_ref().is_some_and(|f| Some(f) == current.as_ref()) || r.hovered() || r.has_focus() {
                                ui.painter().rect_stroke(rect, 0.0, Stroke::new(3.0, theme::YELLOW), StrokeKind::Inside);
                            }
                            let r = if p.prompt.is_empty() { r } else { r.on_hover_text(&p.prompt) };
                            if r.clicked() && clickable {
                                picked = p.file.clone();
                            }
                        }
                    });
                }
            });
        });
        if let Some(file) = picked {
            match pick {
                Pick::FirstFrame | Pick::LastFrame => {
                    self.set_keyframe(ctx, pick == Pick::FirstFrame, file);
                }
                Pick::Reference => self.add_references(ctx, vec![file]),
            }
            self.generated_pick = None;
        } else if !open || modal.should_close() {
            self.generated_pick = None;
        }
    }

    /// The video choices in the sidebar: in Zen only what it makes, otherwise length and the rest.
    fn video_lines(&mut self, ui: &mut egui::Ui) {
        self.video_keyframe_line(ui, "First frame", true);
        if !self.zen() {
            self.video_keyframe_line(ui, "Last frame", false);
        }
        if self.zen() {
            line(ui, "Length", |ui| {
                ui.label(theme::muted(format!("About {:.0} seconds, {} steps", video::seconds(video::USUAL_FRAMES).round(), video::USUAL_STEPS)))
                    .on_hover_text("Zen mode makes 832 × 480 in 20 steps with MiniMax H3. Advanced lets you choose the size, length, steps and seed.");
            });
            // Those in use always count, so they are always seen. Who has some may want one.
            if !self.loras().is_empty() || self.may_add_lora() {
                self.lora_line(ui);
            }
            return;
        }
        line(ui, "Length", |ui| {
            let frames = self.h3_frames();
            let button = dropdown(ui, video::length_name(frames), theme::TEXT);
            let mut picked = None;
            egui::Popup::menu(&button).align(egui::RectAlign::BOTTOM_START).gap(6.0).show(|ui| {
                ui.set_width(300.0);
                for (name, n) in video::LENGTHS {
                    if choice_row(ui, name, &format!("{n} frames"), n == frames).clicked() {
                        picked = Some(n);
                        ui.close();
                    }
                }
                ui.label(theme::muted("MiniMax H3 makes videos in lengths of 17 frames plus 5."));
            });
            if let Some(n) = picked {
                self.settings.h3_frames = Some(n);
                self.save_settings();
            }
        });
        self.lora_line(ui);
        self.video_upscale_line(ui);
    }

    /// How many times as large RTX Video Super Resolution makes a clip: the saved choice, or
    /// the largest one below it that still fits in 4K.
    fn h3_upscale_times(&self) -> u32 {
        let size = self.h3_size();
        let saved = self.settings.h3_upscale_times.filter(|n| (2..=4).contains(n)).unwrap_or(2);
        (2..=saved).rev().find(|&n| h3_upscale_fits(size, n)).unwrap_or(2)
    }

    /// Whether the active graphics card can run RTX Video Super Resolution: RTX cards only.
    fn rtx_card(&self) -> bool {
        self.active_backend_kind() == BackendKind::Cuda && self.backend_status.device_label.as_deref().is_some_and(video::is_rtx)
    }

    /// Where Settings unpacks the RTX upscaler.
    fn vfx_dir(&self) -> PathBuf {
        store::models().join(nvvfx::DIR)
    }

    /// The size the next video is made at, as the size menu shows it.
    fn h3_size(&self) -> Size {
        if video::is_size(self.size.w, self.size.h) {
            self.size
        } else {
            self.settings
                .h3_size
                .filter(|&(w, h)| video::is_size(w, h))
                .map(|(w, h)| Size { w, h })
                .unwrap_or(Size { w: video::ZEN.0, h: video::ZEN.1 })
        }
    }

    /// Upscale for MiniMax H3 clips in the sidebar. It only works on RTX cards.
    fn video_upscale_line(&mut self, ui: &mut egui::Ui) {
        let rtx = self.rtx_card();
        line(ui, "Upscale", |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                let mut on = rtx && self.settings.h3_upscale;
                let shown = if on { "" } else { "Off" };
                let r = switch(ui, &mut on, rtx, "Upscale", shown);
                let r = if rtx {
                    r.on_hover_text("Makes every video larger and sharper with NVIDIA RTX Video Super Resolution. It only works on NVIDIA RTX graphics cards.")
                } else {
                    r.on_disabled_hover_text("Video upscaling only works on NVIDIA RTX graphics cards")
                };
                if r.changed() {
                    self.settings.h3_upscale = on;
                    self.save_settings();
                }
                if on {
                    self.video_upscale_times(ui);
                }
            });
        });
    }

    /// How many times as large, and the size it gives. False when the RTX runtime is not here.
    fn video_upscale_times(&mut self, ui: &mut egui::Ui) -> bool {
        if !nvvfx::installed(&self.vfx_dir()) {
            if self.looking.is_none() {
                let button = dropdown(ui, "Needs the RTX runtime", theme::WARN);
                if button.on_hover_text("Download it from Settings, or choose its folder").clicked() {
                    self.open_downloads();
                }
            }
            return false;
        }
        let times = self.h3_upscale_times();
        let size = self.h3_size();
        let row = |n: u32| (format!("{n}×"), format!("{} × {}", size.w * n, size.h * n));
        let button = dropdown(ui, &format!("{}, {}", row(times).0, row(times).1), theme::TEXT);
        let mut new = times;
        egui::Popup::menu(&button).align(egui::RectAlign::BOTTOM_START).gap(6.0).show(|ui| {
            ui.set_width(260.0);
            ui.spacing_mut().item_spacing.y = 2.0;
            for n in (2..=4).filter(|&n| h3_upscale_fits(size, n)) {
                let (name, size) = row(n);
                if choice_row(ui, &name, &size, n == times).clicked() {
                    new = n;
                    ui.close();
                }
            }
        });
        if new != times {
            self.settings.h3_upscale_times = Some(new);
            self.save_settings();
        }
        true
    }

    /// The sizes offered for MiniMax H3: a shape, then its sizes from small to about 2 MP.
    fn video_size_menu(&mut self, button: &egui::Response) {
        egui::Popup::menu(button)
            .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
            .align(egui::RectAlign::BOTTOM_START)
            .gap(8.0)
            .show(|ui| {
                ui.set_width(380.0);
                let shape = video::shape_of(self.size);
                ui.label(theme::muted("Shape"));
                let mut picked_shape = None;
                for (row, shapes) in video::SHAPES.chunks(3).enumerate() {
                    ui.columns(3, |cols| {
                        for (i, (ui, &s)) in cols.iter_mut().zip(shapes).enumerate() {
                            let i = row * 3 + i;
                            if video_shape_chip(ui, s, shape == Some(i)).clicked() && shape != Some(i) {
                                picked_shape = Some(i);
                            }
                        }
                    });
                }
                let shown = picked_shape.or(shape);
                let mut picked = None;
                if let Some(i) = shown {
                    ui.add_space(6.0);
                    ui.label(theme::muted("Size, small is fastest"));
                    for s in video::sizes_of(i) {
                        if size_row(ui, s, s == self.size).clicked() {
                            picked = Some(s);
                            ui.close();
                        }
                    }
                }
                // Another shape keeps about the same megapixels as before.
                if let Some(i) = picked_shape {
                    let far = |s: &Size| (s.megapixels() / self.size.megapixels()).ln().abs();
                    let sizes = video::sizes_of(i);
                    picked = sizes.iter().min_by(|a, b| far(a).total_cmp(&far(b))).copied();
                }
                if let Some(s) = picked {
                    self.size = s;
                    self.custom = None;
                    self.settings.h3_size = Some((s.w, s.h));
                    if self.zen() {
                        // Zen hides the choices, so picking one shows Advanced, where it counts.
                        self.settings.zen = false;
                    }
                    self.save_settings();
                }
                ui.add_space(4.0);
                ui.label(theme::muted("Zen mode makes 832 × 480, about 5 seconds, in 20 steps."));
            });
    }

    /// Takes the picture or the clip off the main screen.
    fn close_preview(&mut self) {
        self.video = None;
        self.gallery.shown = None;
        self.gallery.back = None;
    }

    /// The loudness video clips play at, from 0 to 1, as the user left it.
    fn video_volume(&self) -> f32 {
        self.settings.video_volume.filter(|v| (0.0..=1.0).contains(v)).unwrap_or(1.0)
    }

    /// A player for a clip, with the loudness and mute left on the last one.
    fn clip_player(&self, png: Option<PathBuf>, mp4: Option<PathBuf>, clip: Arc<video::ClipData>) -> video::Player {
        video::Player::new(png, mp4, clip, self.video_volume(), self.settings.video_muted)
    }

    /// The clip for a first-frame picture: from what was made this run, or read back from
    /// its video file. Starts reading it on a thread the first time. `None` while it is on
    /// its way, or when it could not be read.
    fn take_saved_clip(&mut self, ctx: &egui::Context, png: &Path) -> Option<Arc<video::ClipData>> {
        if let Some(clip) = self.videos.get(png).cloned() {
            return Some(clip);
        }
        let arrived = match &self.video_load {
            Some((path, rx)) if path == png => Some(rx.try_recv()),
            _ => None,
        };
        match arrived {
            Some(Ok(Ok(clip))) => {
                self.video_load = None;
                self.videos.insert(png.to_path_buf(), clip.clone());
                return Some(clip);
            }
            Some(Ok(Err(e))) => {
                self.video_load = None;
                self.notice = Some(format!("This video could not be played: {e}"));
                return None;
            }
            Some(Err(std::sync::mpsc::TryRecvError::Disconnected)) => {
                self.video_load = None;
                self.notice = Some("This video could not be played.".into());
                return None;
            }
            Some(Err(std::sync::mpsc::TryRecvError::Empty)) => return None,
            None => {}
        }
        let (tx, rx) = std::sync::mpsc::channel();
        let (file, ctx) = (png.to_path_buf(), ctx.clone());
        let _ = std::thread::Builder::new().name("clip-load".into()).spawn(move || {
            let _ = tx.send(video::from_file(&file));
            ctx.request_repaint();
        });
        self.video_load = Some((png.to_path_buf(), rx));
        None
    }

    /// Whether the picture on the main screen is the first frame of the clip that is playing.
    fn shown_video(&self) -> bool {
        let Some(player) = &self.video else { return false };
        match &player.png {
            Some(png) => self.gallery.shown.and_then(|i| self.gallery.pictures.get(i)).and_then(|p| p.file.as_ref()) == Some(png),
            // A clip that could not be saved stays only here.
            None => true,
        }
    }

    /// The player in the place of the picture: the clip, with play and pause and what belongs to it.
    fn video_area(&mut self, ui: &mut egui::Ui, area: Rect) {
        let ctx = ui.ctx().clone();
        let Some(mut player) = self.video.take() else { return };
        self.video_drawn = true;
        let clip = player.clip.clone();
        let rect = fit(Vec2::new(clip.width as f32, clip.height as f32), area);
        let texture = player.tick(&ctx);
        egui::Image::from_texture(texture).paint_at(ui, rect);
        let at = player.png.as_ref().and_then(|f| self.gallery.place_of(f));
        let prompt = at.map(|i| self.gallery.pictures[i].prompt.clone()).unwrap_or_default();
        let mut hover = if player.playing { "Click to pause".to_string() } else { "Click to play".to_string() };
        if !prompt.is_empty() {
            hover = format!("{prompt}\n{hover}");
        }
        if ui.interact(rect, ui.scope_id().with("video player"), Sense::click()).on_hover_text(hover).clicked() {
            player.toggle();
        }
        if ui.rect_contains_pointer(rect) {
            ctx.set_cursor_icon(egui::CursorIcon::PointingHand);
        }
        let overlay = Rect::from_min_max(Pos2::new(rect.left(), rect.bottom() - 40.0), rect.right_bottom());
        ui.painter().rect_filled(overlay, 0.0, Color32::from_black_alpha(170));
        let frames = clip.count.saturating_sub(1).max(1) as f32;
        let has_sound = player.has_sound();
        let (mut toggle, mut mute) = (false, false);
        let (mut seek, mut volume) = (None, None);
        ui.scope_builder(UiBuilder::new().max_rect(overlay.shrink2(Vec2::new(8.0, 0.0))).layout(Layout::left_to_right(Align::Center)), |ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            let play = if player.playing { &icons::PAUSE } else { &icons::PLAY };
            let hint = if player.playing { "Pause the clip and its sound" } else { "Play the clip and its sound" };
            toggle |= icon_button(ui, hint, play).clicked();
            let width = (ui.available_width() - 96.0 - 30.0 - 80.0 - 18.0).max(40.0);
            let share = player.frame as f32 / frames;
            seek = bar(ui, width, share, "Drag to go to another part of the clip", true);
            let time = format!("{:.1} / {:.1} s", player.frame as f32 / minimax_h3::pipeline::FPS, clip.count as f32 / minimax_h3::pipeline::FPS);
            ui.add_sized([96.0, 30.0], egui::Label::new(theme::muted(time)));
            let silent = player.shown_volume() == 0.0;
            let icon = if silent { &icons::MUTE } else { &icons::VOLUME };
            let hint = match (has_sound, silent) {
                (false, _) => "This clip has no sound",
                (true, true) => "Turn the sound on",
                (true, false) => "Mute the sound",
            };
            ui.add_enabled_ui(has_sound, |ui| mute |= icon_button(ui, hint, icon).clicked());
            volume = bar(ui, 80.0, player.shown_volume(), "Drag to change the loudness", has_sound);
        });
        let width = rect.width().max(400.0).min(area.width());
        let left = (rect.center().x - width / 2.0).min(area.right() - width).max(area.left());
        let row = Rect::from_min_size(Pos2::new(left, rect.bottom() + 10.0), Vec2::new(width, 36.0));
        let (mut about, mut remove, mut reveal, mut shut) = (false, false, false, false);
        ui.scope_builder(UiBuilder::new().max_rect(row).layout(Layout::left_to_right(Align::Center)), |ui| {
            ui.label(format!("{} × {}", clip.width, clip.height));
            ui.label(theme::muted(format!("{:.1} s · {} frames", clip.count as f32 / minimax_h3::pipeline::FPS, clip.count)));
            if clip.sound {
                ui.label(theme::muted("with sound")).on_hover_text("Plays with the clip, and is saved in the video file");
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                remove |= icon_button(ui, DELETE, &icons::TRASH).clicked();
                shut |= icon_button(ui, CLOSE_PREVIEW, &icons::CLOSE).clicked();
                about |= at.is_some() && icon_button(ui, INFO, &icons::INFO).clicked();
                if !prompt.is_empty() {
                    copy_button(ui, "Copy the prompt", &prompt);
                }
                reveal |= icon_button(ui, "Shows the video file in its folder", &icons::FOLDER).clicked();
            });
        });
        if shut {
            self.close_preview();
            return;
        }
        if reveal {
            let folder = player.mp4.as_ref().and_then(|p| p.parent().map(Path::to_path_buf)).unwrap_or_else(store::pictures);
            self.notice = open_folder(&folder).err();
        }
        if about {
            if let Some(i) = at {
                self.tell_about(i);
            }
        }
        if remove {
            if let Some(i) = at {
                self.notice = self.throw_away_picture(i);
            } else if let Some(mp4) = &player.mp4 {
                let _ = trash::delete(mp4);
            }
            if let Some(png) = &player.png {
                self.videos.remove(png);
            }
            self.video = None;
            return;
        }
        let before = (player.volume, player.muted);
        if let Some(share) = seek {
            player.seek((share * frames).round() as usize);
        }
        if let Some(share) = volume {
            player.set_volume(share);
        }
        if mute {
            player.toggle_mute();
        }
        if toggle {
            player.toggle();
        }
        if (player.volume, player.muted) != before {
            // Where the user leaves the loudness, the next clip and the next start find it.
            self.settings.video_volume = Some(player.volume);
            self.settings.video_muted = player.muted;
            self.save_settings();
        }
        self.video = Some(player);
    }

    /// Moves the picture at `i` to the Recycle Bin, and the video file beside it when it is a
    /// clip, and lets go of the clip. Returns what went wrong, when something did.
    fn throw_away_picture(&mut self, i: usize) -> Option<String> {
        let file = self.gallery.pictures.get(i).and_then(|p| p.file.clone());
        if let Some(err) = self.gallery.throw_away(i).err() {
            return Some(err);
        }
        if let Some(file) = file {
            let mp4 = file.with_extension("mp4");
            if mp4.is_file() {
                if let Err(e) = trash::delete(&mp4) {
                    store::log(&format!("could not move {} to the Recycle Bin: {e}", mp4.display()));
                }
            }
            self.videos.remove(&file);
            if self.video_load.as_ref().is_some_and(|(path, _)| *path == file) {
                self.video_load = None;
            }
            if self.video.as_ref().is_some_and(|p| p.png.as_ref() == Some(&file)) {
                self.video = None;
            }
        }
        None
    }

    fn generate(&mut self) {
        if self.video() {
            return self.generate_video();
        }
        self.notice = None;
        if self.backend_status.active.is_none() {
            if let Some(err) = &self.backend_status.error {
                self.notice = Some(err.clone());
                return;
            }
        }
        let caps = self.capabilities();
        if let Some(n) = self.unknown_picture() {
            let loaded = if self.edits() { self.references.len() } else { 0 };
            self.notice = Some(match self.references.len() {
                _ if self.refmod_pictures() > 0 => format!("Your prompt names {}, but there are only {} images, with those of the RefMod.", name_of(n), loaded + self.refmod_pictures()),
                0 => format!("Your prompt names {}, but no image is loaded. Load one in the sidebar.", name_of(n)),
                _ if !self.edits() => format!("Your prompt names {}, but the image is not set to Edit.", name_of(n)),
                count => format!("Your prompt names {}, but there {} {count} image{} in the sidebar.", name_of(n), if count == 1 { "is only" } else { "are only" }, if count == 1 { "" } else { "s" }),
            });
            return;
        }
        let most = self.family().most_pictures();
        if self.edits() && self.references.len() > most {
            self.notice = Some(too_many(most));
            return;
        }
        self.follow_files();
        let family = self.family();
        let [Some(model), Some(text), Some(vae)] = family.parts().map(|p| self.chosen(p)) else {
            // Perhaps the search still comes to it.
            self.waiting = self.looking.is_some();
            if !self.waiting {
                self.open_downloads();
            }
            if self.waiting {
                self.notice = Some("Still looking for your models. Your image starts as soon as they are found.".into());
            }
            return;
        };
        let files = Files { image_model: model.clone(), text_encoder: vec![text.clone()], decoder: vae.clone() };
        if caps.upscale && self.upscales() && self.upscale().is_none() {
            // Its files may still turn up, too.
            self.waiting = self.looking.is_some();
            if self.waiting {
                self.notice = Some("Still looking for the upscaler. Your image starts as soon as it is found.".into());
                return;
            }
            self.notice = Some("Not upscaled, because the upscaler or its VAE was not found. Settings can download them.".into());
        }
        if self.enhances() && self.enhanced.as_ref() != Some(&self.prompt) && self.has_idea() {
            if self.writer().is_some() {
                return self.enhance(true);
            }
            self.waiting = self.looking.is_some();
            if self.waiting {
                self.notice = Some("Still looking for a model that can write your prompt. Your image starts as soon as it is found.".into());
                return;
            }
            self.notice = Some("Your prompt was used as it is. Enhance prompt needs a model that writes, such as Qwen3.5 9B from the Downloads page.".into());
        }
        if !self.keeps_seed() {
            self.seed = new_seed();
        }
        self.last_seed = Some(self.seed);
        // The size of an edited picture is only for that one.
        let size = self.followed.or(self.shrunk).filter(|f| f.1 == self.size).map_or(self.size, |f| f.0);
        let size = Some((size.w, size.h));
        if self.settings.size != size {
            self.settings.size = size;
            self.save_settings();
        }
        self.stage = Stage::Loading("the model", 0.0);
        self.making = Some((self.size, self.pace().0));
        self.gallery.open = false;
        // The new image gets the room.
        self.drawer = None;
        let kind = self.active_backend_kind();
        let loras = if family_supports_lora(kind, family) { self.loras().clone() } else { Vec::new() };
        let order = Box::new(Order {
            backend: self.settings.backend,
            attention_mode: self.settings.attention_mode,
            family,
            files,
            loras,
            prompt: self.with_triggers(&self.styled()),
            recipe: self.recipe(),
            style: self.style().map(|s| s.name.as_str()),
            look: self.style().map(|s| (s.look().to_string(), self.style_strength())).into_iter().collect(),
            character: self.has_person().then_some(self.settings.character.order.seed),
            size: self.size,
            steps: self.pace().0,
            guidance: self.pace().1,
            negative: if self.avoids() { self.settings.negative.split_whitespace().collect::<Vec<_>>().join(" ") } else { String::new() },
            vsf: if self.flips() && !self.settings.negative.trim().is_empty() { self.settings.vsf_strength.unwrap_or(USUAL_VSF) } else { 0.0 },
            boost: if self.boosts() { self.boost() } else { 0.0 },
            variety: self.variety(),
            seed: self.seed.into(),
            edit: if self.edits() { self.references.iter().map(|r| r.file.clone()).collect() } else { Vec::new() },
            refmod: self.refmod().filter(|_| self.takes_refmods()).map(|r| refmods::Use { file: r.file.clone(), name: r.name.clone(), kind: r.kind, strength: self.settings.refmod_strength.unwrap_or(1.0), likeness: self.settings.refmod_likeness.filter(|_| !self.zen()) }),
            over: self.references.first().filter(|_| self.remixes()).map(|r| (r.file.clone(), self.denoise())),
            painted: self.references.first().filter(|_| self.has_own_engine() && (self.edits() || self.remixes())).and_then(|r| Some(r.painted.as_ref()?.0.clone())),
            upscale: self.upscale(),
        });
        self.order = (self.turn.0 < self.turn.1).then(|| order.clone());
        self.worker.start_job(Job::Picture(order));
    }

    /// The user's own words for a LoRA, or those that its file brings.
    fn trigger_of(&self, lora: &PathBuf) -> Option<String> {
        self.settings.lora_triggers.get(lora).cloned().or_else(|| self.own_triggers.borrow_mut().entry(lora.clone()).or_insert_with(|| refmods::trigger_in(lora)).clone())
    }

    /// The models for Studio that are ready. Klein is the best at giving people the light of
    /// their new place.
    fn blend_with(&self) -> studio::Blend {
        let families = self.capabilities().families;
        let ready: Vec<Family> = [Family::Klein9, Family::Qwen21, Family::Klein4, Family::QwenEdit2511].into_iter().filter(|f| families.contains(f) && f.parts().iter().all(|p| self.chosen(*p).is_some())).collect();
        let family = self.settings.studio_family.filter(|f| ready.contains(f)).or(ready.first().copied());
        let file_of = |f: Family| self.found.all(f.parts()[0]).iter().filter(move |p| self.is_supported_part_file(f.parts()[0], p)).map(move |p| (f, p.clone()));
        let mut with = studio::Blend {
            files: ready.iter().flat_map(|f| file_of(*f)).collect(),
            file: family.and_then(|f| self.chosen(f.parts()[0]).cloned()),
            painters: families.iter().copied().filter(|f| *f != Family::QwenEdit2511 && f.parts().iter().all(|p| self.chosen(*p).is_some())).collect(),
            missing: if self.looking.is_some() { "Looking for your models…" } else { "Blending needs FLUX.2 Klein or Qwen Image 2.1. Settings, Downloads has them." },
            writes: self.capabilities().enhance.then_some(matches!(self.stage, Stage::Idle)),
            family,
            light: self.settings.studio_light,
            styles: self.settings.studio_styles.iter().filter_map(|(id, strength)| self.library.called(id).map(|s| studio::Styled { name: &s.name, words: studio::only_look(s.look()), strength: *strength })).collect(),
            medium: self.settings.studio_medium.as_deref().and_then(studio::Medium::called),
            mix: self.settings.studio_mix,
            larger: self.capabilities().upscale.then(|| (self.settings.studio_upscale, self.upscale_by(self.times()).map(|u| u.times))),
            styling: self.studio_drawer == Some(Drawer::Styles),
            refmods: self.refmods.shelf.all.clone(),
            loras: Vec::new(),
            flavour: studio::Flavour {
                styles: self.settings.studio_styles.clone(),
                mix: self.settings.studio_mix,
                light: self.settings.studio_light,
                medium: self.settings.studio_medium.clone(),
                model: self.settings.studio_family,
                new_scene: false,
            },
            person: self.words_for(self.studio.target().as_ref()),
            ready,
        };
        if let Some(family) = with.family.filter(|f| family_supports_lora(self.active_backend_kind(), *f)) {
            with.loras = self.found.all(family.lora()).iter().map(|p| studio::Lora { path: p.clone(), name: models::name(p), triggers: self.trigger_of(p).map(|t| each_trigger(&t)).unwrap_or_default() }).collect();
        }
        with
    }

    /// Makes one image of the scene in Studio, or of a new scene with what is in it.
    fn blend(&mut self) {
        // The image is made by its own camera, wherever somebody looks from.
        self.studio.shot();
        let with = self.blend_with();
        let Some(mut order) = self.studio_order(&with) else { return };
        let done = if self.studio.fresh {
            self.studio.anew(&with, order.family.most_pictures()).map(|(words, pictures, loras)| {
                (order.prompt, order.edit) = (words, pictures);
                order.loras.extend(loras);
                Vec::new()
            })
        } else {
            order.prompt = self.studio.wish(order.family, with.light, &with.refmods);
            // Alone in the scene, nobody else can turn into them.
            if let Some((lora, triggers)) = self.studio.only_lora(&with.loras) {
                if !triggers.is_empty() {
                    order.prompt += &format!(" The person is {triggers}.");
                }
                order.loras.retain(|l| l.0 != lora.0);
                order.loras.push(lora);
            }
            // Changing a part of an image needs our own engine.
            let roles = if self.has_own_engine() { self.studio.roles(&with.refmods, &with.loras) } else { Ok(Vec::new()) };
            self.studio.flat(with.light, !order.family.is_klein()).and_then(|f| {
                order.edit = vec![f];
                roles
            })
        };
        let roles = match done {
            Ok(roles) => roles,
            Err(e) => {
                self.notice = Some(e);
                return;
            }
        };
        if let Some(m) = with.medium.filter(|m| m.is_photo()) {
            order.prompt += &m.says();
        }
        // Everything is put together first, and then everybody becomes who they are. A style on the
        // way made RefMods and LoRAs weak.
        self.casting.clear();
        self.composed = None;
        self.casting.push_back((Step::Scene, order.clone()));
        // Before anybody gets a face, as it may change a little.
        if !self.studio.fresh && !order.family.is_klein() && with.light != studio::Light::Own && self.studio.has_cuts() && self.has_own_engine() {
            let seed = (order.seed as u32).wrapping_add(1).into();
            self.casting.push_back((Step::Light, Order { prompt: studio::relit(with.light), seed, edit: Vec::new(), over: Some((PathBuf::new(), studio::HELD)), painted: None, ..order.clone() }));
        }
        // The image to change is there once the one before is done.
        for (n, r) in roles.into_iter().enumerate() {
            let loras = order.loras.iter().filter(|l| r.lora.as_ref().is_none_or(|own| own.0 != l.0)).cloned().chain(r.lora.clone()).collect();
            self.casting.push_back((Step::Person, Order { prompt: r.words, edit: r.pictures, painted: Some(r.painted), loras, seed: (order.seed as u32).wrapping_add(n as u32).into(), ..order.clone() }));
        }
        self.add_styles(&order, &with);
        let Some((_, first)) = self.casting.pop_front() else { return };
        self.start_studio(first);
    }

    /// One more step for each style, on the same finished scene and with the same seed, so that
    /// nothing but the style differs. The upscaler comes at the very end.
    fn add_styles(&mut self, order: &Order, with: &studio::Blend) {
        let medium = with.remade();
        let mut order = order.clone();
        // Or the face would drift away from it again.
        if let Some(lora) = self.studio.last_lora(&with.loras).filter(|_| !self.studio.fresh) {
            order.loras.retain(|l| l.0 != lora.0);
            order.loras.push(lora);
        }
        for looks in with.takes().into_iter().filter(|l| !l.is_empty() || medium.is_some()) {
            let look = looks.iter().map(|l| (l.words.clone(), l.strength)).collect();
            // With the noise of the scene, parts of it would stay as they were.
            let seed = (order.seed as u32).wrapping_add(1).into();
            self.casting.push_back((Step::Style, Order { prompt: [studio::restyled(looks, medium), self.studio.edges()].join(" ").trim_end().into(), style: looks.first().map(|l| l.name).or(medium.map(|m| m.name)), look, seed, edit: Vec::new(), over: self.has_own_engine().then(|| (PathBuf::new(), studio::HELD)), painted: None, ..order.clone() }));
        }
        if self.settings.studio_upscale {
            match self.upscale_by(self.times()).filter(|_| self.capabilities().upscale) {
                Some(how) => finished_ones(&mut self.casting, |order| order.upscale = Some(how.clone())),
                None => self.notice = Some("Not upscaled, because the upscaler was not found. Settings can download it.".into()),
            }
        }
    }

    /// The styles for a scene that is finished already.
    fn style_made(&mut self, made: PathBuf) {
        let with = self.blend_with();
        let Some(order) = self.studio_order(&with) else { return };
        self.casting.clear();
        self.add_styles(&order, &with);
        let Some((_, mut first)) = self.casting.pop_front() else { return };
        // Not on top of the last style.
        begin_from(&mut first, self.composed.get_or_insert(made).clone());
        self.start_studio(first);
    }

    /// Paints what was behind something that is taken out of a layer.
    fn fill(&mut self, fill: studio::Fill) {
        let mut with = self.blend_with();
        // Without a picture to start from, more of them can do it.
        with.family = fill.family.filter(|f| with.ready.contains(f) || fill.picture.is_none() && with.painters.contains(f)).or(with.family);
        let order = if fill.painted.is_none() || self.has_own_engine() {
            self.studio_order(&with)
        } else {
            self.notice = Some("Taking things out of an image needs Artmancer's own engine, which runs on NVIDIA cards.".into());
            None
        };
        let Some(mut order) = order else { return self.studio.failed() };
        if fill.new_seed {
            let seed = new_seed();
            (order.seed, self.last_seed) = (seed.into(), Some(seed));
        }
        self.casting.clear();
        self.start_studio(Order { prompt: fill.words, edit: fill.picture.into_iter().collect(), painted: fill.painted, size: fill.size.unwrap_or(order.size), ..order });
    }

    fn start_studio(&mut self, order: Order) {
        (self.order, self.turn) = (None, (1, 1 + self.casting.len() as u32));
        // Only the last image of each style goes into the strip.
        let styles = self.casting.iter().filter(|c| c.0 == Step::Style).count() as u32 + u32::from(order.style.is_some());
        self.studio_last = order.style.is_some() || self.casting.is_empty();
        self.batch.begin(styles.max(1));
        self.studio_look = order.style;
        self.studio.begin();
        self.blending = true;
        self.stage = Stage::Loading("the model", 0.0);
        self.making = Some((order.size, order.steps));
        self.worker.start_job(Job::Picture(Box::new(order)));
    }

    /// Everything but the words and the pictures. `None` if it can't be done, and then the user
    /// knows why.
    fn studio_order(&mut self, with: &studio::Blend) -> Option<Order> {
        self.notice = None;
        if let (None, Some(e)) = (self.backend_status.active, &self.backend_status.error) {
            self.notice = Some(e.clone());
            return None;
        }
        let Some(family) = with.family else {
            if self.looking.is_some() {
                self.notice = Some("Still looking for your models. Try again in a moment.".into());
            } else {
                self.open_downloads();
            }
            return None;
        };
        let [Some(model), Some(text), Some(vae)] = family.parts().map(|p| self.chosen(p).cloned()) else { return None };
        let loras = if family_supports_lora(self.active_backend_kind(), family) { self.loras_of(family).to_vec() } else { Vec::new() };
        // The user's own numbers are for the model in Canvas.
        let usual = family.usual(std::iter::once(&model).chain(loras.iter().map(|l| &l.0)).map(PathBuf::as_path));
        let (steps, guidance) = if family == self.family() { self.pace() } else { usual };
        self.seed = if self.keeps_seed() { self.seed } else { new_seed() };
        self.last_seed = Some(self.seed);
        Some(Order {
            backend: self.settings.backend,
            attention_mode: self.settings.attention_mode,
            family,
            files: Files { image_model: model, text_encoder: vec![text], decoder: vae },
            loras,
            prompt: String::new(),
            recipe: String::new(),
            style: None,
            look: Vec::new(),
            character: None,
            size: self.studio.size(),
            steps,
            guidance,
            negative: String::new(),
            vsf: 0.0,
            boost: 0.0,
            variety: 0.0,
            seed: self.seed.into(),
            edit: Vec::new(),
            refmod: None,
            over: None,
            painted: None,
            upscale: None,
        })
    }

    /// The next mannequin of the scene becomes the character of its RefMod, in this image, or
    /// the scene is made again in the next style.
    fn cast_next(&mut self, image: PathBuf) -> bool {
        let Some((step, mut order)) = self.casting.pop_front() else { return false };
        match step {
            Step::Scene => {}
            Step::Light => begin_from(&mut order, image),
            Step::Person => order.edit.insert(0, image),
            Step::Style => begin_from(&mut order, self.composed.get_or_insert(image).clone()),
        }
        self.studio_last = step == Step::Style || self.casting.is_empty();
        self.studio_look = order.style;
        self.turn.0 += 1;
        self.blending = true;
        self.stage = Stage::Loading("the model", 0.0);
        self.making = Some((order.size, order.steps));
        self.worker.start_job(Job::Picture(Box::new(order)));
        true
    }

    /// The next of several, if there is one. It is like the first, whatever was changed since.
    fn next_image(&mut self) {
        let Some(mut order) = self.order.take() else {
            self.turn = (1, 1);
            return;
        };
        self.turn.0 += 1;
        if self.dice || self.drawn.is_some() || self.gambit.played().is_some() || self.settings.character.changes() {
            // Someone new needs new words, and so does another style.
            return self.go();
        }
        let seed = if self.keeps_seed() { (order.seed as u32).wrapping_add(1) } else { new_seed() };
        order.seed = seed.into();
        self.last_seed = Some(seed);
        self.stage = Stage::Loading("the model", 0.0);
        self.making = Some((order.size, order.steps));
        self.order = (self.turn.0 < self.turn.1).then(|| order.clone());
        self.worker.start_job(Job::Picture(order));
    }

    /// The other models make different images by themselves.
    fn varies(&self) -> bool {
        self.capabilities().variety && (self.family() == Family::ZImage || self.family() == Family::Krea2 && !self.edits())
    }

    fn variety(&self) -> f64 {
        let own = if self.family() == Family::ZImage { self.settings.zimage_variety } else { self.settings.variety };
        if self.varies() { own.filter(|_| !self.zen()).unwrap_or(USUAL_VARIETY) } else { 0.0 }
    }

    /// Each kind of model remembers its own.
    fn upscales(&self) -> bool {
        if !self.capabilities().upscale {
            return false;
        }
        match self.family() {
            Family::Krea2 => self.settings.upscale,
            Family::Moss => self.settings.moss_upscale,
            Family::Qwen21 => self.settings.qwen21_upscale,
            Family::ZImage => self.settings.zimage_upscale,
            Family::Klein4 | Family::Klein9 => self.settings.klein_upscale,
            Family::QwenEdit2511 => self.settings.qwen_edit2511_upscale,
            Family::MiniMaxH3 => false,
        }
    }

    fn upscales_mut(&mut self) -> &mut bool {
        match self.family() {
            Family::Krea2 => &mut self.settings.upscale,
            Family::Moss => &mut self.settings.moss_upscale,
            Family::Qwen21 => &mut self.settings.qwen21_upscale,
            Family::ZImage => &mut self.settings.zimage_upscale,
            Family::Klein4 | Family::Klein9 => &mut self.settings.klein_upscale,
            Family::QwenEdit2511 => &mut self.settings.qwen_edit2511_upscale,
            Family::MiniMaxH3 => &mut self.settings.h3_upscale,
        }
    }

    /// What the upscaler has to do, unless it is off or its files are missing.
    fn upscale(&self) -> Option<Upscale> {
        if self.upscales() { self.upscale_by(self.times()) } else { None }
    }

    /// Before the upscaler. With a painted part, the picture keeps its own size.
    fn result_size(&self) -> Size {
        self.painting().map_or(self.size, |r| r.size)
    }

    /// The picture of which only a painted part changes.
    fn painting(&self) -> Option<&Reference> {
        self.references.first().filter(|r| (self.edits() || self.remixes()) && r.painted.is_some())
    }

    fn times(&self) -> u32 {
        match self.settings.times.clamp(2, 8) {
            2 => 2,
            _ if self.with_kandinsky() => 4,
            n => n,
        }
    }

    /// Whether Kandinsky makes pictures larger, and not SeedVR2.
    fn with_kandinsky(&self) -> bool {
        self.has_own_engine() && self.chosen(Part::Kandinsky).is_some() && (self.settings.kandinsky || self.chosen(Part::Upscaler).is_none())
    }

    /// Kandinsky was made with the official one. For Z-Image, people also use changed ones.
    fn plain_flux1_vae(&self) -> Option<&PathBuf> {
        let plain = |f: &&PathBuf| models::name(f).eq_ignore_ascii_case("ae");
        self.found.all(Part::ZImageDecoder).iter().find(plain).or(self.chosen(Part::ZImageDecoder))
    }

    fn creativity(&self) -> usize {
        self.settings.creativity.filter(|_| !self.zen()).unwrap_or(USUAL_CREATIVITY)
    }

    /// Each upscaler has its own, because they are not equally strong.
    fn upscale_strength(&self) -> f32 {
        let (own, usual) = if self.with_kandinsky() { (self.settings.kandinsky_strength, USUAL_KANDINSKY) } else { (self.settings.seedvr2_strength, USUAL_SEEDVR2) };
        own.filter(|_| !self.zen()).unwrap_or(usual)
    }

    fn upscale_by(&self, times: u32) -> Option<Upscale> {
        let kandinsky = self.with_kandinsky();
        let (model, vae) = if kandinsky { (Part::Kandinsky, self.plain_flux1_vae()?) } else { (Part::Upscaler, self.chosen(Part::UpscalerVae)?) };
        // The small file works as well as the large one, and is read in less than half the time.
        let small = self.found.all(Part::Kandinsky).iter().find(|f| kandinsky && models::name(f).to_lowercase().contains("int8"));
        let files = seedvr2::upscale::Files { model: small.or(self.chosen(model))?.clone(), vae: vae.clone() };
        Some(Upscale { files, creativity: kandinsky.then(|| self.creativity()), strength: self.upscale_strength(), times })
    }

    /// Makes a full prompt out of a few words, and perhaps the picture after it.
    fn enhance(&mut self, then_generate: bool) {
        self.notice = None;
        let Some(text_encoder) = self.writer().cloned() else {
            self.show_settings = true;
            return;
        };
        self.stage = Stage::Writing;
        self.for_studio = false;
        self.then_generate = then_generate;
        self.idea = Some(self.prompt.clone());
        let video = self.video();
        let first = if self.settings.picture_first { First::Picture } else { First::Prompt };
        // A video prompt is written from the user's words alone: styles, characters and
        // RefMods are hidden for video and take no part in it.
        let styled = if video { self.prompt.clone() } else { self.styled() };
        let (avoid, more, reference) = if video {
            (String::new(), String::new(), None)
        } else {
            (
                self.unwanted(),
                self.refmod().filter(|_| self.refmod_pictures() > 0).map_or(String::new(), |r| refmods::for_writer(&r.name, r.kind)),
                // The RefMod is what counts then.
                self.references.first().filter(|_| self.refmod_pictures() == 0).map(|r| (r.file.clone(), first)),
            )
        };
        self.worker.start_job(Job::Enhance {
            text_encoder,
            task: if video { Some(krea2::write::video_task(self.video_task_text(), self.settings.length.words())) } else { self.task().map(String::from) },
            words: self.settings.length.words(),
            idea: words::plain(&styled),
            avoid,
            more,
            reference,
            seed: new_seed().into(),
        });
    }

    /// Edits this picture, or writes the next prompt from it as well. The ones before it go.
    fn refer_to(&mut self, ctx: &egui::Context, file: PathBuf) {
        let before = std::mem::take(&mut self.references);
        self.unfollow();
        // It is shown there.
        self.settings.studio = false;
        if !self.add_reference(ctx, file) {
            self.references = before;
        }
    }

    /// The same for the words in Studio. The model knows what is in the scene.
    fn enhance_scene(&mut self, ask: studio::Ask) {
        self.notice = None;
        let Some(text_encoder) = self.writer().cloned() else {
            self.studio.own_words();
            self.show_settings = true;
            return;
        };
        (self.stage, self.for_studio) = (Stage::Writing, true);
        self.worker.start_job(Job::Enhance {
            text_encoder,
            task: Some(ask.task),
            words: self.settings.length.words(),
            idea: ask.idea,
            avoid: String::new(),
            more: String::new(),
            reference: None,
            seed: new_seed().into(),
        });
    }

    /// Pictures join those that are edited. Only one is of use for a prompt.
    fn add_references(&mut self, ctx: &egui::Context, files: Vec<PathBuf>) {
        for file in files {
            let most = self.family().most_pictures();
            if self.references.is_empty() || !self.edits() {
                self.refer_to(ctx, file);
                if !self.edits() {
                    return;
                }
            } else if self.references.len() >= most {
                self.notice = Some(too_many(most));
                return;
            } else if !self.add_reference(ctx, file) {
                return;
            }
        }
    }

    fn add_reference(&mut self, ctx: &egui::Context, file: PathBuf) -> bool {
        match crate::gallery::open(&file) {
            Ok(img) => {
                let size = Size { w: img.width(), h: img.height() };
                let texture = ctx.load_texture("reference", crate::gallery::for_screen(img.thumbnail(256, 256).into_rgb8()), egui::TextureOptions::LINEAR);
                self.references.push(Reference { file, texture, size, painted: None });
                self.enhanced = None;
                self.notice = None;
                self.show_reference = true;
                self.settings.hide_sidebar = false;
                if !self.settings.enhance && self.with_picture() == With::Describe {
                    self.settings.enhance = true;
                    self.save_settings();
                }
                true
            }
            Err(e) => {
                self.notice = Some(format!("This image can't be read: {e}"));
                false
            }
        }
    }

    /// The names of the others in the prompt follow their new numbers.
    fn drop_reference(&mut self, i: usize) {
        self.references.remove(i);
        self.prompt = rename(&self.prompt, |n| match n.cmp(&(i + 1)) {
            std::cmp::Ordering::Less => name_of(n),
            std::cmp::Ordering::Equal => String::new(),
            std::cmp::Ordering::Greater => name_of(n - 1),
        });
        if i == 0 {
            self.unfollow();
        }
    }

    /// Puts the name of a picture where the cursor is, or was last.
    fn name_in_prompt(&mut self, ctx: &egui::Context, number: usize) {
        self.write_in_prompt(ctx, name_of(number));
    }

    fn write_in_prompt(&mut self, ctx: &egui::Context, mut name: String) {
        let id = egui::Id::unique(PROMPT);
        let mut state = egui::TextEdit::load_state(ctx, id).unwrap_or_default();
        let count = self.prompt.chars().count();
        let at = state.cursor.char_range().map_or(count, |r| r.primary.index.0.min(count));
        let (before, after): (String, String) = (self.prompt.chars().take(at).collect(), self.prompt.chars().skip(at).collect());
        if before.ends_with(|c: char| !c.is_whitespace()) {
            name.insert(0, ' ');
        }
        if after.starts_with(|c: char| c.is_alphanumeric()) {
            name.push(' ');
        }
        let end = at + name.chars().count();
        self.prompt = before + &name + &after;
        state.cursor.set_char_range(Some(egui::text::CCursorRange::one(egui::text::CCursor::new(end))));
        state.store(ctx, id);
        ctx.memory_mut(|m| m.request_focus(id));
    }

    /// The first picture in the prompt that is not there.
    fn unknown_picture(&self) -> Option<usize> {
        let count = if self.edits() { self.references.len() } else { 0 } + self.refmod_pictures();
        let mut unknown = None;
        rename(&self.prompt, |n| {
            if n == 0 || n > count {
                unknown.get_or_insert(n);
            }
            String::new()
        });
        unknown.filter(|_| self.can_edit())
    }

    /// Whether the picture itself is changed. Otherwise only the prompt is written from it.
    fn edits(&self) -> bool {
        !self.references.is_empty() && self.with_picture() == With::Edit
    }

    /// Whether the new picture starts from it.
    fn remixes(&self) -> bool {
        !self.references.is_empty() && self.with_picture() == With::Remix
    }

    /// Whether a loaded picture itself goes into the new one.
    fn edits_or_remixes(&self) -> bool {
        self.with_picture() != With::Describe
    }

    fn with_picture(&self) -> With {
        match (self.settings.remix && self.has_own_engine(), self.can_edit() && !self.settings.only_describe) {
            (true, _) => With::Remix,
            (_, true) => With::Edit,
            _ => With::Describe,
        }
    }

    fn denoise(&self) -> f64 {
        self.settings.denoise.unwrap_or(USUAL_DENOISE)
    }

    fn can_edit(&self) -> bool {
        let taught = |(file, strength): &(PathBuf, f64)| *strength > 0.0 && models::edits_with(file).is_some();
        let backend = self.active_backend_kind();
        let family = self.family();
        family_supports_edit(backend, family)
            && (family.edits() || family == Family::Krea2 && self.settings.loras.iter().any(taught))
    }

    /// Whether Enhance prompt has a say. It would turn "make the hair red" into the
    /// description of a new picture. For a video it writes the video prompt.
    fn enhances(&self) -> bool {
        self.capabilities().enhance && self.settings.enhance && !self.goes_as_it_is() && !self.enhance_rests()
    }

    /// A card and a RefMod have said everything. Written anew, the face gets lost in it.
    fn enhance_rests(&self) -> bool {
        self.plays() && self.refmod_name().is_some()
    }

    /// Whether the prompt speaks of pictures by their number, or tells what to change in one.
    fn goes_as_it_is(&self) -> bool {
        self.edits() || self.refmod_pictures() > 0 && self.names_pictures()
    }

    fn names_pictures(&self) -> bool {
        let mut named = false;
        rename(&self.prompt, |_| {
            named = true;
            String::new()
        });
        named
    }

    /// The chosen one, if its file is still there.
    fn refmod(&self) -> Option<&RefMod> {
        self.refmods.shelf.called(self.settings.refmod.as_ref()?)
    }

    /// How many of its pictures the model gets, after those that are loaded.
    fn refmod_pictures(&self) -> usize {
        let family = self.family();
        let loaded = if self.edits() { self.references.len() } else { 0 };
        self.refmod().filter(|_| self.takes_refmods()).map_or(0, |r| r.pictures.min(family.most_of_refmod()).min(family.most_pictures().saturating_sub(loaded)))
    }

    fn set_refmod(&mut self, file: Option<String>) {
        self.forget_enhanced();
        self.settings.refmod = file;
        self.save_settings();
    }

    fn drop_on_refmods(&mut self, ctx: &egui::Context, files: Vec<PathBuf>) {
        if !files.is_empty() {
            self.drawer = Some(Drawer::RefMods);
            let acts = self.refmods.take(ctx, files);
            self.refmod_acts(acts);
        }
    }

    fn refmod_acts(&mut self, acts: Vec<Act>) {
        for act in acts {
            match act {
                Act::Use(file) => self.set_refmod(file),
                Act::Tell(problem) => self.notice = Some(problem),
            }
        }
    }

    /// An edited picture keeps its shape, unless the user picks another one after that.
    fn follow_picture(&mut self) {
        // A video starts from its first and last frames, not from the pictures loaded for an edit.
        if self.video() {
            return;
        }
        match self.references.first() {
            Some(r) if self.edits() || self.remixes() => {
                if self.followed.is_none() {
                    // The first is what the models are used to for editing. The other is not less than the picture has.
                    let pixels = if self.edits() { EDITED } else { (r.size.w * r.size.h).clamp(EDITED, sizes::MAX_PIXELS) };
                    let (w, h) = sizes::with_shape(r.size.w, r.size.h, pixels);
                    let new = sizes::custom(w, h);
                    self.followed = Some((self.size, new));
                    self.size = new;
                    self.custom = None;
                }
            }
            _ => self.unfollow(),
        }
    }

    /// The longest side that the model can make well.
    fn longest(&self) -> u32 {
        if self.family() == Family::ZImage { ZIMAGE_LONGEST } else { sizes::MAX_SIDE }
    }

    /// Another model may need a smaller size. It comes back with the one before.
    fn fit_model(&mut self) {
        let new = sizes::within(self.size, self.longest());
        if new != self.size {
            (self.shrunk, self.size, self.custom) = (Some((self.size, new)), new, None);
        } else if let Some((before, _)) = self.shrunk.filter(|s| s.0.w.max(s.0.h) <= self.longest()) {
            if self.shrunk.take().is_some_and(|s| s.1 == self.size) {
                (self.size, self.custom) = (before, None);
            }
        }
    }

    fn unfollow(&mut self) {
        if let Some((before, _)) = self.followed.take().filter(|f| f.1 == self.size) {
            self.size = before;
            self.custom = None;
        }
    }

    /// What is worn in the next image: the choice in the panel, or else that of the card.
    fn outfit(&self) -> Option<&Outfit> {
        let who = &self.settings.character;
        match self.gambit.played() {
            None => who.outfit.as_ref(),
            Some(card) if self.gambit.alone() => card.outfit(),
            Some(card) => who.on_card(card.outfit()),
        }
    }

    /// Whether the described person is in the next image.
    fn has_person(&self) -> bool {
        self.settings.character.on && !self.gambit.alone()
    }

    fn style(&self) -> Option<&'static Style> {
        if let Some(card) = self.gambit.played() {
            return Some(card.style);
        }
        self.library.called(self.settings.style.as_ref()?)
    }

    /// The user's words about the character, in the chosen style. A prompt that was written
    /// for them, or taken from an older picture, already has both.
    fn styled(&self) -> String {
        if self.enhanced.as_ref() != Some(&self.prompt) || self.prompt_waits() {
            return self.dressed(self.own_words());
        }
        // Whoever wrote it may have watered the style down: its own words go around that.
        let written = &self.own_name().map_or(self.prompt.trim().to_string(), |n| refmods::with_name(self.prompt.trim(), n));
        match self.style().filter(|s| self.style_strength() > 1.0 && !written.contains(s.look())) {
            Some(style) => style.prompt(written),
            None => written.to_string(),
        }
    }

    /// How many times the words of the style count.
    fn style_strength(&self) -> f64 {
        let strength = self.chosen_style_strength();
        // More of it, and whoever is in the prompt doesn't make it into the picture.
        if self.gambit.played().is_some() { strength.min(USUAL_STYLE) } else { strength }
    }

    fn chosen_style_strength(&self) -> f64 {
        match self.family() {
            Family::Krea2 => self.settings.style_strength.unwrap_or(USUAL_STYLE),
            // Not tried enough to be more from the start.
            Family::Qwen21 => self.settings.qwen21_style_strength.unwrap_or(1.0),
            Family::Moss => self.settings.moss_style_strength.unwrap_or(1.0),
            Family::ZImage => self.settings.zimage_style_strength.unwrap_or(1.0),
            Family::Klein4 | Family::Klein9 => self.settings.klein_style_strength.unwrap_or(1.0),
            Family::QwenEdit2511 | Family::MiniMaxH3 => 1.0,
        }
    }

    /// The prompt in its parts, kept with the image so that each can be changed on its own
    /// later. Empty for a prompt that comes from an older image.
    fn recipe(&self) -> String {
        let written = self.enhanced.as_ref() == Some(&self.prompt);
        let words = match &self.idea {
            _ if self.prompt_waits() => self.refmod_name().unwrap_or_default(),
            Some(idea) if written => idea,
            None if written => return String::new(),
            _ => self.own_words(),
        };
        let who = &self.settings.character;
        let recipe = Recipe {
            words: words.into(),
            idea: self.gambit.played().and_then(|c| c.words()).map(String::from),
            outfit: self.outfit().cloned(),
            person: self.has_person().then(|| who.order.clone()),
            style: self.style().map(|s| s.id.clone()),
        };
        serde_json::to_string(&recipe).unwrap_or_default()
    }

    /// What the RefMod in use says about its character.
    fn refmod_whom(&self) -> Option<Whom> {
        self.refmod().filter(|_| self.refmod_pictures() > 0).and_then(|r| r.whom)
    }

    /// Whom a random outfit has to suit, unless anybody may wear anything.
    fn whom(&self) -> Option<Whom> {
        let who = &self.settings.character;
        self.refmod_whom().or_else(|| who.whom_now(self.own_words())).filter(|_| !who.mixed)
    }

    /// The character of the RefMod in use, which the prompt has to name.
    fn refmod_name(&self) -> Option<&str> {
        let r = self.refmod().filter(|r| r.kind == refmods::Kind::Character)?;
        (self.refmod_pictures() > 0).then(|| r.name.trim())
    }

    /// With Krea 2, a card and the name are enough, and the app writes the name.
    fn name_and_card(&self) -> bool {
        self.enhance_rests() && self.family() == Family::Krea2
    }

    /// A few words of the user's own say what happens there. A long text would take the
    /// likeness away, so it waits until no card is picked.
    fn prompt_waits(&self) -> bool {
        const FEW: usize = 25;
        self.name_and_card() && self.idea.as_deref().unwrap_or(self.own_words()).split_whitespace().nth(FEW).is_some()
    }

    /// The same, if the app writes it wherever the prompt doesn't have it.
    fn own_name(&self) -> Option<&str> {
        let off = self.settings.refmod.as_ref().is_some_and(|r| self.settings.refmod_names_off.contains(r));
        self.refmod_name().filter(|_| !off && !self.names_pictures())
    }

    /// Whether the prompt has words, but not the name of the RefMod's character, and the user
    /// doesn't want it written for them.
    fn misses_name(&self) -> bool {
        let words = self.own_words();
        !words.trim().is_empty() && self.own_name().is_none() && !self.names_pictures() && self.refmod_name().is_some_and(|n| !refmods::says(words, n))
    }

    /// Whether the image is of the RefMod's character and nothing says what happens.
    fn names_only(&self) -> bool {
        let who = &self.settings.character;
        !(self.has_person() && who.is_posed()) && self.refmod_name().is_some_and(|n| self.prompt_waits() || refmods::is_only(self.own_words(), n))
    }

    fn dressed(&self, words: &str) -> String {
        let style = self.style();
        // With nothing else to go by, the picture is of whoever the RefMod shows.
        let name = self.refmod_name();
        let words = if self.gambit.played().is_some() && self.prompt_waits() { "" } else { words };
        let words = if words.trim().is_empty() && !self.has_person() { name.unwrap_or(words) } else { words };
        // Whoever is in the picture comes first.
        let with_name = match self.own_name().filter(|_| !self.has_person()) {
            Some(name) => refmods::with_name(words, name),
            None => words.to_string(),
        };
        let words = with_name.as_str();
        let words = match self.gambit.played().and_then(|c| c.words()) {
            // An idea of the user's own, so it stands as it is.
            Some(idea) if words.trim().is_empty() => idea.to_string(),
            Some(idea) => format!("{}, {idea}", words.trim().trim_end_matches(['.', ','])),
            None => words.to_string(),
        };
        // What happens and where comes before the description, which is whole sentences.
        let pose = self.pose.as_deref().filter(|_| self.gambit.played().is_some() && self.names_only());
        // Nothing but the name was typed, so the place comes from the card too.
        let only_name = name.is_some_and(|n| self.prompt_waits() || refmods::is_only(self.own_words(), n));
        let place = self.outfit().filter(|_| only_name && !(self.has_person() && self.settings.character.is_somewhere()) && self.gambit.played().is_some()).map(|o| o.worn().scene);
        let words = match (pose, place.as_deref().filter(|p| !p.is_empty())) {
            (None, None) => words,
            (pose, place) => [Some(words.trim().trim_end_matches(['.', ','])).filter(|w| !w.is_empty()), pose, place].into_iter().flatten().collect::<Vec<_>>().join(", "),
        };
        let who = Character { on: self.has_person(), ..self.settings.character.clone() };
        let who = if name.is_some() { who.without_face() } else { who };
        let words = who.words(&words, style.is_some(), self.outfit(), self.references.is_empty() && self.refmod().is_none());
        // The described person and the one of the RefMod are the same.
        let words = match self.own_name().filter(|n| self.has_person() && !refmods::says(&words, n)) {
            Some(name) => refmods::introduced(&words, name),
            None => words,
        };
        style.map_or(words.clone(), |s| s.prompt(&words))
    }

    fn set_style(&mut self, id: Option<String>) {
        if self.settings.style == id {
            return;
        }
        self.forget_enhanced();
        self.settings.style = id;
        self.save_settings();
    }

    /// The old style and character are part of what was written: back to the user's own words.
    fn forget_enhanced(&mut self) {
        if self.enhanced.as_ref() == Some(&self.prompt) {
            self.undo_enhance();
        }
        self.enhanced = None;
    }

    /// Whether there is anything to make a picture from.
    fn has_words(&self) -> bool {
        self.has_idea() || self.own_name().is_some() || !self.active_triggers().is_empty()
    }

    /// The same without the trigger words, which are nothing to enhance.
    fn has_idea(&self) -> bool {
        !self.prompt.trim().is_empty() || self.settings.character.counts() || self.plays() || (self.enhances() && !self.references.is_empty() && self.refmod_pictures() == 0)
    }

    /// Whether Enhance prompt would only shorten what is in the box. Nothing is said about
    /// what it wrote itself, or what is used as it is.
    fn is_detailed(&self) -> bool {
        let new = self.idea.is_none() && self.enhanced.as_ref() != Some(&self.prompt);
        self.enhances() && !self.writing() && new && self.prompt.split_whitespace().nth(Length::Long.words().1).is_some()
    }

    /// The model that enhances prompts: the user's choice, or the text encoder.
    fn writer(&self) -> Option<&PathBuf> {
        self.writers().find(|f| Some(*f) == self.settings.writer.as_ref()).or(self.chosen(Part::TextEncoder)).or(self.chosen(Part::MossText))
    }

    fn writers(&self) -> impl Iterator<Item = &PathBuf> {
        self.found.all(Part::TextEncoder).iter().chain(self.found.all(Part::MossText)).chain(self.found.all(Part::Writer))
    }

    /// Back to the user's own words.
    fn undo_enhance(&mut self) {
        if let Some(idea) = self.idea.take() {
            self.prompt = idea;
        }
    }

    /// While a prompt is written, nothing it depends on may change. While an image is
    /// made, everything may: it has its own copy, and the choices are for the next one.
    fn writing(&self) -> bool {
        matches!(self.stage, Stage::Writing)
    }

    fn making(&self) -> (Size, usize) {
        self.making.unwrap_or((self.size, self.pace().0))
    }

    /// What the worker has to say since the last frame.
    fn listen(&mut self, ctx: &egui::Context) {
        self.gallery.listen();
        while let Ok(news) = self.worker.news.try_recv() {
            match news {
                News::RefMod => self.refmods.shelf.look(),
                News::Found { found, files, done } => {
                    if let Some(f) = found {
                        self.found = f;
                    }
                    self.looking = (!done).then_some(files);
                    // Video upscale is RTX Video Super Resolution, not the picture upscalers.
                    let ready = self.family().parts().iter().all(|p| self.chosen(*p).is_some())
                        && (self.family() == Family::MiniMaxH3 || !self.upscales() || self.upscale().is_some());
                    if self.waiting && (ready || done) {
                        self.waiting = false;
                        self.generate();
                    }
                }
                News::Preview(p) => {
                    let color = egui::ColorImage::from_rgb([p.width, p.height], &p.rgb);
                    self.preview = Some(ctx.load_texture("preview", color, egui::TextureOptions::LINEAR));
                }
                News::Loading(what, part) => self.stage = Stage::Loading(what, part),
                News::Progress(p) => {
                    let steps = self.making().1;
                    self.pace = match (p, self.pace) {
                        (Progress::Step(1), _) => Some((Instant::now(), 0.0)),
                        (Progress::Step(n), Some((first, _))) if n > 1 => {
                            let one = first.elapsed().as_secs_f32() / (n - 1) as f32;
                            Some((first, one * (steps - n.min(steps)) as f32))
                        }
                        _ => None,
                    };
                    self.stage = Stage::Working(p);
                }
                News::Upscaling(done) => self.stage = Stage::Upscaling(done),
                News::Done { image, before, size, prompt, remark, file } => {
                    self.gallery.back = Some(gallery::backdrop(ctx, &image));
                    self.gambit.made(ctx, &image);
                    let texture = ctx.load_texture("picture", image, egui::TextureOptions::LINEAR);
                    let file = match file {
                        Ok(f) => Some(f),
                        Err(e) => {
                            self.notice = Some(format!("This image could not be saved: {e}"));
                            None
                        }
                    };
                    if remark.is_some() {
                        self.notice = remark;
                    }
                    let scene = if std::mem::take(&mut self.blending) {
                        self.studio.made(ctx, texture.clone(), file.clone());
                        file.clone()
                    } else {
                        None
                    };
                    let held = self.batch.held(&self.gallery).and_then(|i| self.gallery.pictures[i].file.clone());
                    if scene.is_none() {
                        self.batch.add(file.clone(), self.last_seed, self.style().map(|s| s.name.as_str()), self.picked_words());
                    } else if self.studio_last {
                        self.batch.add(file.clone(), self.last_seed, self.studio_look, String::new());
                    }
                    self.gallery.add(file, prompt, size, self.last_seed.map(u64::from), texture, before);
                    // Whoever looks at an earlier one of the batch goes on doing so.
                    if let Some(i) = held.and_then(|f| self.gallery.place_of(&f)) {
                        self.gallery.show(i);
                    }
                    self.preview = None;
                    self.stage = Stage::Idle;
                    if !scene.is_some_and(|f| self.cast_next(f)) {
                        self.casting.clear();
                        self.next_image();
                    }
                    if matches!(self.stage, Stage::Idle) {
                        self.batch.end();
                        self.end_game();
                    }
                }
                News::Video(made) => {
                    let worker::VideoMade { frames, width, height, count, png, mp4, prompt, size, seed, took, sound, audio, error, remark } = *made;
                    self.preview = None;
                    self.stage = Stage::Idle;
                    self.making = None;
                    self.pace = None;
                    if let Some(err) = error {
                        self.notice = Some(err);
                    } else if let Some(remark) = remark {
                        self.notice = Some(remark);
                    }
                    let first = egui::ColorImage::from_rgb([width, height], &frames[0]);
                    self.gallery.back = Some(gallery::backdrop(ctx, &first));
                    let clip = Arc::new(video::ClipData { frames, width, height, count, sound, audio });
                    let texture = ctx.load_texture("picture", first, egui::TextureOptions::LINEAR);
                    if let Some(path) = &png {
                        self.videos.insert(path.clone(), clip.clone());
                        self.gallery.add(Some(path.clone()), prompt, size, Some(seed), texture, None);
                        self.gallery.set_took(took);
                    }
                    self.batch.end();
                    self.end_game();
                    self.order = None;
                    self.turn = (1, 1);
                    let player = self.clip_player(png, mp4, clip);
                    self.video = Some(player);
                }
                News::Prompt(text, all) if self.for_studio => {
                    self.studio.wrote(text, all);
                    if all {
                        (self.stage, self.for_studio) = (Stage::Idle, false);
                    }
                }
                News::Prompt(text, false) => self.prompt = text,
                News::Prompt(text, true) => {
                    self.stage = Stage::Idle;
                    self.prompt = text;
                    if self.prompt.is_empty() {
                        self.undo_enhance();
                    }
                    self.enhanced = Some(self.prompt.clone());
                    if self.then_generate {
                        self.generate();
                    }
                }
                News::Stopped | News::Failed(_) => {
                    if std::mem::take(&mut self.for_studio) {
                        self.studio.own_words();
                    } else if matches!(self.stage, Stage::Writing) {
                        self.undo_enhance();
                    }
                    self.preview = None;
                    self.stage = Stage::Idle;
                    self.blending = false;
                    self.studio.failed();
                    self.casting.clear();
                    // Stop is for all of them.
                    (self.order, self.turn) = (None, (1, 1));
                    self.batch.end();
                    self.end_game();
                    if let News::Failed(e) = news {
                        self.notice = Some(e);
                    }
                }
                News::Backend(status) => {
                    self.backend_status = status;
                    if cfg!(debug_assertions) && std::env::var_os("APP_DEMO").is_some() {
                        self.backend_status.device_label = Some("NVIDIA GeForce RTX 4070 SUPER, 12 GB".into());
                        self.backend_status.error = None;
                    }
                }
                News::ModelLoaded(name) => {
                    self.loaded_model = name;
                }
            }
        }
    }

    /// The kind of image model. The LoRAs and the files are those made for it. Beside it is how much
    /// of the rest is shown.
    fn family_line(&mut self, ui: &mut egui::Ui) {
        let now = self.family();
        line(ui, "Model", |ui| {
            let button = ui.horizontal(|ui| {
                let button = dropdown(ui, now.name(), theme::TEXT);
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| self.zen_switch(ui));
                button
            });
            let button = button.inner;
            if cfg!(debug_assertions) && std::env::var("APP_DEMO").is_ok_and(|m| m == "family") {
                egui::Popup::open_id(&button.ctx, egui::Popup::default_response_id(&button));
            }
            if let Some(file) = self.chosen(now.parts()[0]).map(|f| models::name(f)) {
                button.clone().on_hover_text(file);
            }
            let mut wanted = None;
            egui::Popup::menu(&button).align(egui::RectAlign::BOTTOM_START).gap(6.0).show(|ui| {
                ui.set_width(440.0);
                ui.spacing_mut().button_padding = Vec2::new(10.0, 6.0);
                ui.spacing_mut().item_spacing.y = 0.0;
                let there: Vec<_> = self.capabilities().families.iter().copied().filter(|f| self.chosen(f.parts()[0]).is_some()).collect();
                for f in &there {
                    let row = ui.selectable_label(*f == now, f.name());
                    // Only what is not made to be quick steers away from something.
                    let steers = f.usual(self.chosen(f.parts()[0]).iter().map(|p| p.as_path())).1 > 1.0;
                    let flips = f.flips() && self.has_own_engine();
                    let takes = format!("{}{}", f.takes(), if steers && *f != Family::Qwen21 { ", Negative prompt" } else if flips { ", VSF" } else { "" });
                    let ink = if *f == now { theme::INK } else { theme::YELLOW };
                    ui.painter().text(row.rect.right_center() - Vec2::new(10.0, 0.0), Align2::RIGHT_CENTER, takes, FontId::proportional(13.0), ink);
                    if row.clicked() {
                        wanted = Some(*f);
                    }
                    ui.horizontal(|ui| {
                        ui.add_space(10.0);
                        ui.label(theme::muted(f.good_at()));
                    });
                    ui.add_space(4.0);
                }
                if there.len() < self.capabilities().families.len() {
                    ui.separator();
                    if ui.selectable_label(false, "Get more models").clicked() {
                        self.open_downloads();
                    }
                }
            });
            if let Some(f) = wanted.filter(|f| *f != now) {
                self.settings.family = f;
                self.save_settings();
            }
        });
    }

    fn zen_switch(&mut self, ui: &mut egui::Ui) {
        // From right to left, as the line is.
        let ways = [
            (false, "Advanced", "Everything: model files, steps, guidance, seed, and how strong the upscaler is. Your own values are kept while you are in Zen mode."),
            (true, "Zen", "Only what an image needs. The app chooses the rest, whatever is set in Advanced mode."),
        ];
        if let Some(zen) = ui.allocate_ui(Vec2::new(152.0, 28.0), |ui| choices(ui, self.zen(), &ways)).inner {
            self.settings.zen = zen;
            self.save_settings();
        }
    }

    /// The files of one kind, from the folders in the settings.
    fn file_menu(&mut self, ui: &mut egui::Ui, part: Part, title: &str) {
        line(ui, title, |ui| {
            let all: Vec<PathBuf> = self.found.all(part).iter().filter(|f| self.is_supported_part_file(part, f)).cloned().collect();
            let current = self.chosen(part).cloned();
            let text = match (self.looking, &current) {
                (Some(_), None) => ("Looking…".into(), theme::MUTED),
                (_, Some(f)) => (models::name(f), theme::TEXT),
                _ => ("Not found yet".into(), theme::WARN),
            };
            let button = dropdown(ui, &text.0, text.1);
            let Some(current) = current else {
                if button.on_hover_text("Download it, or choose its folder").clicked() {
                    self.open_downloads();
                }
                return;
            };
            let button = button.on_hover_text(models::name(&current));
            if let Some(f) = self.pick(&button, &all, Some(&current)) {
                self.settings.files.insert(part, f.clone());
                self.remembered.insert(part, f);
                self.save_settings();
            }
        });
    }

    /// The list that opens under a button, with a search box on top. Returns the
    /// file that was clicked, or the first one after Enter. Files with a star come first.
    fn pick(&mut self, button: &egui::Response, files: &[PathBuf], current: Option<&PathBuf>) -> Option<PathBuf> {
        let (mut picked, mut starred) = (None, None);
        let popup = egui::Popup::menu(button)
            .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
            .align(egui::RectAlign::BOTTOM_START)
            .gap(6.0);
        let open = popup.show(|ui| {
            ui.set_width(440.0);
            let new = self.search.as_ref().is_none_or(|(id, _)| *id != button.id);
            if new {
                self.search = Some((button.id, String::new()));
            }
            let text = &mut self.search.as_mut().expect("set above").1;
            let edit = egui::TextEdit::singleline(text).hint_text("Search").desired_width(f32::INFINITY).margin(Margin::symmetric(10, 8)).background_color(theme::RAISED);
            let edit = ui.add(edit);
            if new {
                edit.request_focus();
            }
            let enter = edit.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
            let favourites = &self.settings.favourites;
            let (mut matching, others): (Vec<_>, Vec<_>) = files.iter().filter(|f| models::matches(f, text)).partition(|f| favourites.contains(*f));
            let stars = matching.len();
            matching.extend(others);
            ui.add_space(4.0);
            if self.looking.is_some() {
                ui.label(theme::muted("Still looking for more…"));
            } else if matching.is_empty() {
                ui.label(theme::muted(if files.is_empty() { "Nothing more to add" } else { "No file with that name" }));
            }
            egui::ScrollArea::vertical().max_height(360.0).show(ui, |ui| {
                ui.spacing_mut().button_padding.x = 10.0;
                ui.spacing_mut().item_spacing.y = 2.0;
                for (i, f) in matching.iter().enumerate() {
                    if i == stars && i > 0 {
                        ui.separator();
                    }
                    ui.horizontal(|ui| {
                        if star(ui, i < stars).clicked() {
                            starred = Some((*f).clone());
                        }
                        let row = ui.selectable_label(Some(*f) == current, models::name(f));
                        if row.on_hover_text(f.display().to_string()).clicked() {
                            picked = Some((*f).clone());
                        }
                    });
                }
            });
            if enter {
                picked = matching.first().map(|f| (*f).clone());
            }
            if picked.is_some() {
                ui.close();
            }
        });
        if open.is_none() && self.search.as_ref().is_some_and(|(id, _)| *id == button.id) {
            self.search = None;
        }
        if let Some(f) = starred {
            if !self.settings.favourites.remove(&f) {
                self.settings.favourites.insert(f);
            }
            self.save_settings();
        }
        picked
    }

    /// What the model is told when it enhances a prompt.
    fn task_settings(&mut self, ui: &mut egui::Ui) {
        ui.label("The instructions (system prompt) for the model that writes your prompt.");
        ui.label(theme::muted("Your words are added after this text. Your own instructions say themselves how long the prompt should be."));
        let now = self.instructions().map(|(name, _)| name.to_string());
        let own = self.tasks.own.iter().position(|o| self.settings.instructions.as_ref() == Some(&o.name));
        let mut text = match (own, self.task()) {
            (Some(i), _) => self.tasks.own[i].text.clone(),
            (None, Some(t)) => t.into(),
            _ => krea2::write::TASK.into(),
        };
        let shown = own.map(|i| self.tasks.own[i].name.clone()).or(now);
        ui.horizontal(|ui| {
            const USUAL: &str = "The original";
            let button = ui.scope(|ui| {
                ui.set_max_width(280.0);
                dropdown(ui, shown.as_deref().unwrap_or(USUAL), theme::TEXT)
            });
            let names: Vec<String> = BUILT_IN.iter().map(|b| b.0.to_string()).chain(self.tasks.own.iter().map(|o| o.name.clone())).collect();
            egui::Popup::menu(&button.inner).align(egui::RectAlign::BOTTOM_START).gap(6.0).show(|ui| {
                ui.set_width(320.0);
                ui.spacing_mut().item_spacing.y = 2.0;
                for name in std::iter::once(None).chain(names.into_iter().map(Some)) {
                    if choice_row(ui, name.as_deref().unwrap_or(USUAL), "", name == shown).clicked() {
                        self.settings.instructions = name;
                        self.naming = None;
                        self.save_settings();
                        ui.close();
                    }
                }
            });
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if let Some(i) = own {
                    if icon_button(ui, "Delete: moves the file to the Recycle Bin", &icons::TRASH).clicked() {
                        let left = self.tasks.throw_away(i);
                        if left.is_ok() {
                            (self.settings.instructions, self.naming) = (None, None);
                            self.save_settings();
                        }
                        self.notice = left.err().or(self.notice.take());
                        return;
                    }
                }
                let hint = "A new one of your own that starts with this text";
                if action(ui, &icons::COPY, "Copy and change", true).on_hover_text(hint).clicked() {
                    let name = self.tasks.add(shown.as_deref().unwrap_or("My instructions"), &text);
                    (self.settings.instructions, self.naming) = (Some(name), None);
                    self.save_settings();
                }
            });
        });
        // Deleted or added just now: the rest is right in the next frame.
        let own = own.filter(|i| self.tasks.own.get(*i).is_some_and(|o| self.settings.instructions.as_ref() == Some(&o.name)));
        if let Some(i) = own {
            ui.horizontal(|ui| {
                ui.label(theme::muted("Name"));
                let mut name = self.naming.take().unwrap_or_else(|| self.tasks.own[i].name.clone());
                let r = ui.add(egui::TextEdit::singleline(&mut name).desired_width(280.0).margin(Margin::symmetric(10, 6)).background_color(theme::CANVAS));
                if r.lost_focus() {
                    self.settings.instructions = Some(self.tasks.rename(i, &name));
                    self.save_settings();
                } else if r.has_focus() {
                    self.naming = Some(name);
                }
            });
        }
        egui::ScrollArea::vertical().id_salt("task").max_height(340.0).show(ui, |ui| {
            let edit = egui::TextEdit::multiline(&mut text).desired_width(f32::INFINITY).margin(Margin::same(10)).background_color(theme::CANVAS);
            let r = ui.add(edit.interactive(own.is_some()));
            if let (Some(i), true) = (own, r.changed()) {
                self.tasks.write(i, text);
            }
            if r.lost_focus() {
                self.save_settings();
            }
        });
        if own.is_none() {
            ui.label(theme::muted("This one comes with the app. Copy it to change it."));
        }
        ui.add_space(10.0);
        ui.label("Video instruction");
        ui.label(theme::muted("Used instead of the above when a video model writes the prompt. Your words are added after it."));
        let mut video = self.video_task_text().to_string();
        egui::ScrollArea::vertical().id_salt("video_task").max_height(200.0).show(ui, |ui| {
            let r = ui.add(egui::TextEdit::multiline(&mut video).desired_width(f32::INFINITY).margin(Margin::same(10)).background_color(theme::CANVAS));
            if r.changed() {
                self.settings.video_instruction = Some(video.clone());
            }
            if r.lost_focus() {
                self.save_settings();
            }
        });
        ui.horizontal(|ui| {
            if self.settings.video_instruction.is_none() {
                ui.label(theme::muted("This one comes with the app. Change it to make your own."));
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if ui.button("Done").clicked() {
                    ui.close();
                }
                if self.settings.video_instruction.is_some() && ui.button("Use the app's").on_hover_text("Goes back to the instruction that comes with the app").clicked() {
                    self.settings.video_instruction = None;
                    self.save_settings();
                }
            });
        });
    }

    /// Where more styles come from.
    fn style_settings(&mut self, ui: &mut egui::Ui) {
        ui.label("The Styles tab can also show Krea's moodboards, more than 3,500 looks with example images.");
        ui.label(theme::muted("They belong to Krea and its users, so the app does not bring them along. It only reads them from your disk."));
        ui.add_space(6.0);
        ui.label("1.  Open the page of ComfyUI Krea Moodboards Local. Click Code, then Download ZIP, and unpack it.");
        if action(ui, &icons::DOWN, "Open the page", true).on_hover_text(styles::MOODBOARDS_PAGE).clicked() {
            ui.ctx().open_url(egui::OpenUrl::new_tab(styles::MOODBOARDS_PAGE));
        }
        ui.add_space(6.0);
        ui.label("2.  Choose the unpacked folder. If you have it as a ComfyUI node, choose that one.");
        let mut new = None;
        ui.horizontal(|ui| {
            if ui.button("Choose folder…").clicked() {
                new = rfd::FileDialog::new().set_title("Folder with Krea moodboards").pick_folder().map(Some);
            }
            if let Some(f) = &self.settings.moodboards {
                if icon_button(ui, "Stop using this folder. Its files stay as they are.", &icons::CLOSE).clicked() {
                    new = Some(None);
                }
                ui.add(egui::Label::new(f.display().to_string()).truncate());
            }
        });
        if let Some(folder) = new {
            let (library, read) = Library::new(folder.as_deref());
            // A wrong folder changes nothing.
            self.moodboards_problem = read.err();
            if self.moodboards_problem.is_none() {
                (self.library, self.settings.moodboards) = (library, folder);
                self.styles = None;
                self.save_settings();
            }
        }
        match &self.moodboards_problem {
            Some(e) => drop(ui.colored_label(theme::WARN, e)),
            None if self.library.moodboards > 0 => drop(ui.label(theme::muted(format!("{} moodboards found. For newer ones, download the page's copy again and choose that folder.", self.library.moodboards)))),
            None => {}
        }
        ui.add_space(12.0);
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            if ui.button("Done").clicked() {
                ui.close();
            }
        });
    }

    /// Tells the user something that happened, in the notice line.
    pub fn notify(&mut self, text: impl Into<String>) {
        self.notice = Some(text.into());
    }

    /// For whoever lacks a model. The page about folders is beside it.
    fn open_downloads(&mut self) {
        (self.show_settings, self.page) = (true, Page::Downloads);
    }

    pub fn open_models_folder(&mut self) {
        self.notice = open_folder(&store::models()).err();
    }

    /// Where the files for the menus come from.
    fn settings_window(&mut self, ctx: &egui::Context) {
        if !self.show_settings {
            return;
        }
        let working = !matches!(self.stage, Stage::Idle);
        let look = egui::Frame::new().fill(theme::PANEL).stroke(Stroke::new(1.0, theme::LINE)).inner_margin(Margin::same(24));
        // Lower than the middle, to leave the window's buttons free.
        let id = egui::Id::unique("settings");
        let area = egui::Modal::default_area(id).anchor(Align2::CENTER_CENTER, Vec2::new(0.0, 14.0));
        let shown = egui::Modal::new(id).area(area).frame(look).show(ctx, |ui| {
            ui.set_width(640.0);
            ui.horizontal(|ui| {
                ui.label(RichText::new("SETTINGS").font(theme::black(20.0)));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    self.update_button(ui);
                    ui.label(theme::muted(store::version()));
                });
            });
            let top = ui.cursor().top();
            self.update_line(ui, working);
            let room = ui.cursor().top() - top;
            ui.data_mut(|d| d.insert_temp(egui::Id::unique(ABOVE), room));
            match self.card_words() {
                Some(Ok(card)) => drop(ui.label(theme::muted(format!("Graphics card: {card}")))),
                Some(Err(why)) => drop(ui.label(theme::muted(format!("No graphics card to use: {why}")).color(theme::WARN))),
                None => {}
            }
            ui.horizontal(|ui| {
                for (page, name) in [(Page::Folders, "Folders"), (Page::Downloads, "Downloads"), (Page::Task, "Enhance prompt"), (Page::Styles, "Styles"), (Page::Lists, "Lists"), (Page::About, "About")] {
                    if ui.add(egui::Button::new(name).selected(self.page == page)).clicked() {
                        self.page = page;
                    }
                }
            });
            ui.add_space(6.0);
            match self.page {
                Page::Folders => {}
                Page::Downloads => return self.download_settings(ui),
                Page::Task => return self.task_settings(ui),
                Page::Styles => return self.style_settings(ui),
                Page::Lists => return self.list_editor.show(ui, &mut self.lists),
                Page::About => {
                    let mut quips = !self.settings.serious;
                    let mut glass = !self.settings.solid;
                    let mut news = !self.settings.no_news;
                    if credits::show(ui, &mut quips, &mut news, glass::can().then_some(&mut glass)) {
                        self.settings.serious = !quips;
                        self.settings.solid = !glass;
                        self.settings.no_news = !news;
                    }
                    return;
                }
            }
            ui.label("Choose where your models are. One folder is enough when it is ComfyUI's models folder.");
            ui.label(theme::muted("The app only reads these folders, and never changes them."));
            let both = cfg!(all(feature = "cuda", feature = "vulkan"));
            let top = ui.cursor().top();
            // With only one of them there is nothing to choose.
            if both {
                ui.horizontal(|ui| {
                    ui.label("GPU Backend");
                    for choice in BackendChoice::ALL {
                        let available = match choice {
                            BackendChoice::Auto => true,
                            BackendChoice::Cuda => self.backend_status.cuda_available,
                            BackendChoice::Vulkan => self.backend_status.vulkan_available,
                        };
                        let selected = self.settings.backend == choice;
                        let resp = ui.add_enabled(!working && available, egui::Button::new(choice.label()).selected(selected));
                        let resp = if available {
                            resp
                        } else {
                            resp.on_disabled_hover_text(match choice {
                                BackendChoice::Cuda => "CUDA is not available in this build or on this system",
                                BackendChoice::Vulkan => "Vulkan GPU is not available in this build or on this system",
                                BackendChoice::Auto => "",
                            })
                        };
                        if resp.clicked() && !selected {
                            self.settings.backend = choice;
                            self.save_settings();
                            self.worker.start_job(Job::ProbeBackend(choice));
                        }
                    }
                    if let Some(dev) = &self.backend_status.device_label {
                        ui.label(theme::muted(dev));
                    } else if let Some(err) = &self.backend_status.error {
                        ui.label(theme::muted(err).color(theme::WARN));
                    }
                });
            }
            if self.active_backend_kind() == BackendKind::Vulkan {
                ui.horizontal(|ui| {
                    ui.label("Attention Mode");
                    let family = self.family();
                    for mode in AttentionMode::ALL {
                        let support = worker::attention_mode_supported(
                            BackendKind::Vulkan,
                            family,
                            mode,
                            self.backend_status.device_label.as_deref(),
                        );
                        let selected = self.settings.attention_mode == mode;
                        let hint = match (family, mode) {
                            (Family::Krea2, AttentionMode::Fast) => {
                                "Wave32 Flash Attention. Caution on Krea 2 Turbo FP8 at 1024x1024: Fast can be slower and use more VRAM than Precise on 16 GiB GPUs due to memory precheck/eviction behavior."
                            }
                            (Family::ZImage | Family::Klein9, AttentionMode::Fast) => {
                                "Wave32 Flash Attention. On this model, Fast substantially reduces runtime and VRAM on 1024x1024 images, with moderate numerical differences from Precise."
                            }
                            _ => mode.tooltip(),
                        };
                        let resp = ui.add_enabled(!working && support.is_ok(), egui::Button::new(mode.label()).selected(selected));
                        let resp = match &support {
                            Ok(()) => resp.on_hover_text(hint),
                            Err(reason) => resp.on_disabled_hover_text(format!("{hint}\n\nUnavailable: {reason}")),
                        };
                        if resp.clicked() && !selected {
                            self.settings.attention_mode = mode;
                            self.save_settings();
                        }
                    }
                });
            }
            let caps = self.capabilities();
            let mut changed = false;
            let room = list_height(ui) - (ui.cursor().top() - top);
            egui::ScrollArea::vertical().id_salt("folders").max_height(room).show(ui, |ui| {
                // One folder is enough for the upscaler and its VAE.
                for (part, title, wanted) in models::KINDS.into_iter().filter(|k| k.0 != Part::UpscalerVae) {
                    let supported = if part == Part::Upscaler {
                        caps.upscale
                    } else if part == Part::Kandinsky {
                        self.has_own_engine()
                    } else if part == Part::Writer {
                        caps.enhance
                    } else {
                        caps.families.iter().any(|f| f.parts().contains(&part) || (family_supports_lora(caps.kind, *f) && f.lora() == part))
                    };
                    ui.add_space(6.0);
                    ui.horizontal(|ui| {
                        ui.label(format!("{title} folder"));
                        match self.found.all(part).len() {
                            0 if self.looking.is_some() => ui.label(theme::muted("Looking…")),
                            0 if !supported => ui.label(theme::muted(format!("Not supported on {}", caps.name))),
                            0 if !self.family().parts().contains(&part) => ui.label(theme::muted("None found, not needed")),
                            0 => ui.label(theme::muted(format!("Not found yet: {wanted}")).color(theme::WARN)),
                            n => ui.label(theme::muted(format!("{n} found"))),
                        };
                    });
                    ui.horizontal(|ui| {
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if ui.add_enabled(!working, egui::Button::new("Choose folder…")).clicked() {
                                let mut dialog = rfd::FileDialog::new().set_title(format!("Folder for: {title}"));
                                if let Some(f) = self.settings.folders.get(&part).or(self.settings.folders.values().next()) {
                                    dialog = dialog.set_directory(f);
                                }
                                if let Some(f) = dialog.pick_folder() {
                                    self.settings.folders.insert(part, f);
                                    changed = true;
                                }
                            }
                            let picked = self.settings.folders.contains_key(&part);
                            if picked && ui.add_enabled_ui(!working, |ui| icon_button(ui, "Stop using this folder. Its files stay as they are.", &icons::CLOSE)).inner.clicked() {
                                self.settings.folders.remove(&part);
                                changed = true;
                            }
                            ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                                let text = match self.settings.folders.get(&part) {
                                    Some(f) => RichText::new(f.display().to_string()),
                                    None if self.settings.folders.is_empty() => theme::muted("The app's models folder"),
                                    None => theme::muted("Looked for in the other folders"),
                                };
                                ui.add(egui::Label::new(text).truncate());
                            });
                        });
                    });
                }
            });
            if changed {
                self.save_settings();
            }
            ui.add_space(12.0);
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 20.0;
                if action(ui, &icons::FOLDER, "Open the app's models folder", true).clicked() {
                    self.open_models_folder();
                }
                if action(ui, &icons::RELOAD, "Look again", true).clicked() || changed {
                    self.look();
                }
                if let Some(n) = self.looking {
                    ui.label(theme::muted(format!("Looking… {n} files so far")));
                }
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if ui.button("Done").clicked() {
                        ui.close();
                    }
                });
            });
        });
        if shown.should_close() {
            self.show_settings = false;
            self.save_settings();
        }
    }

    fn top_bar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            let (mark, _) = ui.allocate_exact_size(Vec2::splat(24.0), Sense::hover());
            theme::logo(ui.painter(), mark.min, 24.0);
            let name = theme::name(ui.painter(), 17.0);
            let (rect, r) = ui.allocate_exact_size(Vec2::new(name.size().x, 30.0), Sense::hover());
            r.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Label, true, crate::NAME));
            ui.painter().galley(rect.left_center() - Vec2::new(0.0, name.size().y / 2.0), name, theme::TEXT);
            ui.add_space(4.0);
            let news = self.update_news(ui);
            let version = if news { None } else { Some(ui.label(theme::muted(store::VERSION).size(12.5))) };
            match self.card_words() {
                Some(Ok(card)) => drop(version.map(|v| v.on_hover_text(format!("Uses {card}")))),
                Some(Err(why)) => drop(ui.label(theme::muted("No graphics card to use").size(12.5).color(theme::WARN)).on_hover_text(format!("Images can't be made on this computer yet: {why}."))),
                None => {}
            }
            ui.add_space(20.0);
            if let Some(studio) = studio::switch(ui, self.settings.studio) {
                self.settings.studio = studio;
                self.gallery.open = false;
                self.drawer = None;
                self.save_settings();
            }
            ui.add_space(12.0);
            if self.settings.studio {
                self.studio.top(ui);
            } else {
                self.hide_buttons(ui);
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if icon_button(ui, "Settings", &icons::SETTINGS).clicked() {
                    self.show_settings = true;
                }
                ui.add_space(8.0);
                let open = self.gallery.open;
                let hint = if open { "Close the gallery (Esc)" } else { "Gallery (Ctrl+G)" };
                let keys = ui.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND, egui::Key::G));
                let leave = open && !self.show_settings && ui.input(|i| i.key_pressed(egui::Key::Escape));
                let button = icon_button(ui, hint, &icons::GALLERY);
                if open {
                    ui.painter().rect_filled(button.rect, 0.0, theme::YELLOW);
                    theme::icon(ui.painter(), &icons::GALLERY, button.rect.center(), theme::ICON, theme::INK);
                }
                if button.clicked() || keys || leave {
                    self.gallery.open = !open;
                    self.gallery.refresh();
                }
            });
        });
    }

    /// For more room around the image.
    fn hide_buttons(&mut self, ui: &mut egui::Ui) {
        let hidden = self.settings.hide_sidebar;
        let (hint, icon) = if hidden { ("Show the choices (Ctrl+B)", &icons::RIGHT) } else { ("Hide the choices (Ctrl+B)", &icons::LEFT) };
        let keys = ui.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND, egui::Key::B));
        if icon_button(ui, hint, icon).clicked() || keys {
            self.settings.hide_sidebar = !hidden;
            self.gallery.open = false;
        }
        let hidden = self.settings.hide_prompt;
        let (hint, icon) = if hidden { ("Show the prompt (Ctrl+J)", &icons::UP) } else { ("Hide the prompt (Ctrl+J)", &icons::DOWN) };
        let keys = ui.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND, egui::Key::J));
        if icon_button(ui, hint, icon).clicked() || keys {
            self.settings.hide_prompt = !hidden;
            self.gallery.open = false;
        }
    }

    /// Generate, or Stop while a picture is being made.
    fn go_button(&mut self, ui: &mut egui::Ui, area: Rect) {
        let working = !matches!(self.stage, Stage::Idle);
        let caps = self.capabilities();
        let can_stop = working && caps.cancel;
        let studio = self.settings.studio;
        let ready = if working { can_stop } else if studio { !self.studio.is_empty() } else { self.has_words() };
        let count = if studio { 1 } else { self.to_make() };
        let label = match count {
            _ if working => "STOP".to_string(),
            _ if studio && self.studio.fresh => "GENERATE".into(),
            _ if studio => "BLEND".into(),
            1 => "GENERATE".into(),
            n => format!("GENERATE {n}"),
        };
        let r = ui.interact(area, egui::Id::unique("generate"), if ready { Sense::click() } else { Sense::hover() });
        r.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, ready, &label));
        let (fill, ink) = if ready { (theme::YELLOW, theme::INK) } else { (theme::RAISED, theme::MUTED) };
        let fill = if ready && (r.hovered() || r.has_focus()) { Color32::from_rgb(0xff, 0xd7, 0x4f) } else { fill };
        let p = ui.painter();
        p.rect_filled(area, 0.0, fill);
        // The longer word is smaller and higher, so that both have stripes below them.
        let (size, up) = match count {
            _ if working => (25.0, 0.0),
            _ if studio => (25.0, 30.0),
            1 => (22.0, 14.0),
            2..=9 => (18.0, 16.0),
            _ => (16.0, 14.0),
        };
        let text = theme::heavy(p, &label, size, ink);
        // It reads from the bottom to the top.
        let place = Rect::from_center_size(area.center() - Vec2::new(0.0, up), Vec2::new(text.size().y, text.size().x));
        if ready {
            // Behind Stop they show how far the work is; Generate has them at its foot.
            // There are always a few, or the app looks stuck while a large file is read.
            let full = if working { self.done().max(0.12) } else { 0.375 };
            theme::stripes(p, area.with_min_y(area.bottom() - area.height() * full), theme::INK, working);
            p.rect_filled(place.expand2(Vec2::new(4.0, 12.0)).intersect(area), 0.0, fill);
        }
        p.add(egui::epaint::TextShape::new(place.left_bottom(), text, ink).with_angle(-std::f32::consts::FRAC_PI_2));
        if r.has_focus() {
            p.rect_stroke(area, 0.0, Stroke::new(2.0, theme::TEXT), StrokeKind::Outside);
        }
        let hint = if working {
            if can_stop { "Stop" } else { "Cancellation is not supported on this backend" }
        } else {
            if studio { "Makes one image of your scene (Ctrl+Enter)" } else { "Generate (Ctrl+Enter)" }
        };
        let keys = ui.input(|i| i.modifiers.command && i.key_pressed(egui::Key::Enter));
        if r.on_hover_text(hint).clicked() || (ready && !working && keys) {
            if working {
                if can_stop {
                    self.worker.stop();
                }
            } else if studio {
                self.blend();
            } else {
                self.turn = (1, count);
                self.batch.begin(count);
                self.go();
            }
        }
    }

    /// How far the work is, from 0 to 1.
    fn done(&self) -> f32 {
        match self.stage {
            Stage::Idle | Stage::Writing => 0.0,
            Stage::Loading(_, part) | Stage::Upscaling(part) => part,
            Stage::Working(Progress::Reading) => 0.0,
            Stage::Working(Progress::Step(n)) => n as f32 / self.making().1 as f32,
            Stage::Working(Progress::Decoding) => 1.0,
        }
    }

    /// What happens now in a few small words, and how far it is in a few large letters.
    fn count(&self) -> (String, String) {
        let percent = |part: f32| format!("{:.0}%", part * 100.0);
        match self.stage {
            Stage::Idle => Default::default(),
            Stage::Writing => ("Writing your prompt".into(), String::new()),
            Stage::Loading(what, part) => (format!("Loading {what}"), percent(part)),
            Stage::Upscaling(part) => ("Upscaling".into(), percent(part)),
            Stage::Working(Progress::Reading) => ("Reading your prompt".into(), String::new()),
            Stage::Working(Progress::Step(n)) => ("step".into(), format!("{:02}", (n + 1).min(self.making().1))),
            Stage::Working(Progress::Decoding) => ("Finishing".into(), self.making().1.to_string()),
        }
    }

    /// The count, in the lower right corner of the image that is being made. Steps need no
    /// words; whatever else is counted has its name below the number.
    fn paint_count(&self, p: &egui::Painter, image: Rect) {
        let (small, large) = self.count();
        let step = matches!(self.stage, Stage::Working(Progress::Step(_)));
        let high = if step { (image.width() * 0.26).clamp(76.0, 130.0) } else { (image.width() * 0.14).clamp(40.0, 64.0) };
        let number = p.layout_no_wrap(large.clone(), theme::numbers(high), theme::YELLOW);
        // Puts the letters themselves in the corner, without the empty space around them.
        // Nothing is behind them, so a soft shadow parts them from a bright image.
        let put = |text: std::sync::Arc<egui::Galley>, corner: Pos2, ink: Color32| {
            let at = corner - text.mesh_bounds.max.to_vec2();
            for (far, dark) in [(1.0, 40), (2.5, 22), (4.5, 12)] {
                for i in 0..12 {
                    let aside = Vec2::angled(i as f32 / 12.0 * std::f32::consts::TAU) * far;
                    p.galley_with_override_text_color(at + aside, text.clone(), Color32::from_black_alpha(dark));
                }
            }
            p.galley(at, text, ink);
        };
        let mut corner = image.max - Vec2::splat(if step { 5.0 } else { 8.0 });
        if !step {
            let words = p.layout_no_wrap(small, FontId::proportional(15.0), theme::TEXT);
            let above = words.mesh_bounds.height() + 9.0;
            put(words, corner, theme::TEXT);
            corner.y -= above;
        }
        if !large.is_empty() {
            put(number, corner, theme::YELLOW);
        }
    }

    /// The choices, all of which may be left alone.
    fn side(&mut self, ui: &mut egui::Ui, narrow: f32) {
        egui::ScrollArea::vertical().auto_shrink(false).show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 2.0;
            self.title(ui);
            ui.add_space(24.0);
            ui.set_max_width(narrow);
            if let Some((words, failed)) = self.download_words() {
                line(ui, "Download", |ui| {
                    if dropdown(ui, &words, if failed { theme::WARN } else { theme::TEXT }).clicked() {
                        self.open_downloads();
                    }
                });
            }
            ui.add_enabled_ui(!self.writing(), |ui| {
                let parts = self.family().parts();
                let mut files: Vec<(Part, &str)> = vec![(parts[0], "Model file"), (parts[1], "Text encoder"), (parts[2], if self.video() { "Video VAE" } else { "VAE" })];
                if self.video() {
                    files.push((Part::H3AudioVae, "Audio VAE"));
                }
                // What is missing must not hide in Zen mode.
                let missing = |app: &Self, part| app.looking.is_none() && app.chosen(part).is_none();
                for &(part, title) in &files {
                    if missing(self, part) {
                        self.file_menu(ui, part, title);
                    }
                }
                if !missing(self, parts[0]) {
                    self.family_line(ui);
                }
                if self.video() {
                    self.video_lines(ui);
                } else {
                    self.style_line(ui);
                    self.character_line(ui);
                    self.refmod_line(ui);
                    // Those in use always count, so they are always seen. Who has some may want one.
                    if !self.zen() || !self.loras().is_empty() || self.may_add_lora() {
                        self.lora_line(ui);
                    }
                    self.upscale_menu(ui);
                    self.images_line(ui);
                    self.reference_line(ui);
                    if self.zen() {
                        self.gambit_table(ui);
                    }
                }
                if !self.zen() {
                    for &(part, title) in &files {
                        if !missing(self, part) {
                            self.file_menu(ui, part, title);
                        }
                    }
                    self.steps_and_seed(ui);
                    if let Some(loaded) = self.loaded_model.clone() {
                        let idle = matches!(self.stage, Stage::Idle);
                        line(ui, "Memory", |ui| {
                            ui.horizontal(|ui| {
                                if ui.add_enabled(idle, egui::Button::new("Unload model"))
                                    .on_hover_text(format!("Release {loaded} from GPU memory"))
                                    .clicked()
                                {
                                    self.worker.start_job(Job::Unload);
                                }
                            });
                        });
                    }
                }
            });
        });
    }

    /// The size in large letters, which opens its menu.
    fn title(&mut self, ui: &mut egui::Ui) {
        let shape = if self.video() {
            "VIDEO".to_string()
        } else {
            let shape = sizes::shape_of(self.size).filter(|_| self.custom.is_none());
            shape.map_or("Custom", |i| sizes::SHAPES[i].0).to_uppercase()
        };
        let size = format!("{}×{}", self.size.w, self.size.h);
        const LARGE: f32 = 50.0;
        const LIST: f32 = 48.0;
        let p = ui.painter().clone();
        // The widest possible one sets the letters, so all sizes look the same.
        let widest = theme::heavy(&p, "LANDSCAPE", LARGE, theme::YELLOW).size().x.max(theme::heavy(&p, "2368×1776", LARGE, theme::YELLOW).size().x + LIST);
        let large = LARGE * (ui.available_width() / widest).min(1.0);
        let row = large * 1.08;
        let open = !self.writing();
        let lines = [shape, size].map(|t| theme::heavy(&p, &t, large, theme::YELLOW));
        let width = lines[0].size().x.max(lines[1].size().x + if open { LIST } else { 0.0 });
        let (rect, r) = ui.allocate_exact_size(Vec2::new(width, row * 2.0), if open { Sense::click() } else { Sense::hover() });
        r.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, open, format!("Size, {} × {}", self.size.w, self.size.h)));
        let end = rect.left() + lines[1].size().x;
        for (i, line) in lines.into_iter().enumerate() {
            let middle = rect.top() + row * (i as f32 + 0.5);
            p.galley(Pos2::new(rect.left(), middle - line.size().y / 2.0), line, theme::YELLOW);
        }
        if open {
            let ink = if r.hovered() || r.has_focus() { theme::TEXT } else { theme::YELLOW };
            theme::icon(&p, &icons::MENU, Pos2::new(end + LIST / 2.0 + 4.0, rect.bottom() - row / 2.0), LIST, ink);
            let r = r.on_hover_text(if self.video() { "Choose another size of the video" } else { "Choose another shape or size" });
            if self.video() {
                self.video_size_menu(&r);
            } else {
                self.size_menu(&r);
            }
        }
    }

    fn may_add_lora(&self) -> bool {
        family_supports_lora(self.active_backend_kind(), self.family()) && !self.found.all(self.family().lora()).is_empty()
    }

    fn lora_line(&mut self, ui: &mut egui::Ui) {
        let caps = self.capabilities();
        let all = self.found.all(self.family().lora()).to_vec();
        let what = if self.video() { "the video" } else { "the image" };
        if all.is_empty() && self.loras().is_empty() {
            // Some thought that there are none in the app, because nothing said so.
            line(ui, "LoRA", |ui| {
                ui.set_min_height(30.0);
                if self.looking.is_some() {
                    ui.label(theme::muted("Looking…"));
                } else if action(ui, &icons::FOLDER, "None for this model yet", true).on_hover_text("Put LoRAs in one of your model folders, and they can be chosen here, as many as you like. Shows your folders.").clicked() {
                    (self.show_settings, self.page) = (true, Page::Folders);
                }
            });
            return;
        }
        if !family_supports_lora(self.active_backend_kind(), self.family()) {
            line(ui, "LoRA", |ui| {
                ui.label(theme::muted(format!("Not supported for this model on {}", caps.name)));
            });
            return;
        }
        line(ui, "LoRA", |ui| {
            let count = self.loras().len();
            if let Some(lora) = self.trigger_edit.as_ref().map(|(lora, _)| lora.clone()) {
                if !self.loras().iter().any(|(path, _)| *path == lora) {
                    self.trigger_edit = None;
                }
            }
            let (mut gone, mut changed, mut open) = (None, false, None);
            for i in 0..count {
                let path = self.loras()[i].0.clone();
                let trigger = tidy_trigger(self.settings.lora_triggers.get(&path).map(String::as_str).unwrap_or(""));
                let editing = self.trigger_edit.as_ref().is_some_and(|(lora, _)| *lora == path);
                ui.horizontal(|ui| {
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if icon_button(ui, "Remove", &icons::CLOSE).clicked() {
                            gone = Some(i);
                        }
                        let hint = if trigger.is_empty() {
                            "Trigger words: added to your prompt automatically while this LoRA is on".to_string()
                        } else {
                            format!("Trigger words: {trigger}. Click to change them")
                        };
                        if trigger_button(ui, &hint, editing).clicked() {
                            open = Some(path.clone());
                        }
                        ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                            ui.add(egui::Label::new(models::name(&path)).truncate());
                        });
                    });
                });
                if editing {
                    changed |= self.trigger_field(ui, &path);
                }
                ui.spacing_mut().slider_width = 150.0;
                {
                    let strength = &mut self.loras()[i].1;
                    // Most need this short way. The number beside it goes further.
                    let slider = rail(ui, egui::Slider::new(strength, 0.0..=2.0).step_by(0.05).fixed_decimals(2).clamping(egui::SliderClamping::Never));
                    *strength = strength.clamp(-15.0, 15.0);
                    changed |= settled(&slider.on_hover_text(format!("How strongly it changes {what}. 1 is the usual strength. Some LoRAs are made to be sliders and take much more, or less than 0: click the number and type from -15 to 15.")));
                }
            }
            if let Some(i) = gone {
                store::log("a LoRA was taken off with its button");
                let removed = self.loras()[i].0.clone();
                if self.trigger_edit.as_ref().is_some_and(|(lora, _)| *lora == removed) {
                    self.trigger_edit = None;
                }
                self.loras().remove(i);
                changed = true;
            }
            if let Some(path) = open {
                let same = self.trigger_edit.as_ref().is_some_and(|(lora, _)| *lora == path);
                if same {
                    // The pencil closes the field when it is open already.
                    changed |= self.keep_trigger();
                } else {
                    // Many LoRAs bring theirs in the file.
                    let text = self.settings.lora_triggers.get(&path).cloned().or_else(|| refmods::trigger_in(&path)).unwrap_or_default();
                    self.trigger_edit = Some((path, text));
                    self.trigger_focus = true;
                }
            }
            let button = dropdown(ui, "Add", theme::TEXT);
            let used = self.loras().clone();
            let unused: Vec<_> = all.into_iter().filter(|l| used.iter().all(|(u, _)| u != l)).collect();
            if let Some(l) = self.pick(&button, &unused, None) {
                self.loras().push((l, 1.0));
                changed = true;
            }
            if changed {
                self.save_settings();
            }
            let quick = |f: &PathBuf| models::quick(f).is_some();
            // Krea 2 is always the one for few steps, whatever its name.
            let model = self.family() != Family::Krea2 && self.chosen(self.family().parts()[0]).is_some_and(quick);
            if self.loras().iter().filter(|(f, strength)| quick(f) && *strength > 0.0).count() + model as usize > 1 {
                ui.label(theme::muted("Made for few steps twice, which can look rough. One is enough."))
                    .on_hover_text("The names of the model and the LoRAs say so. A turbo LoRA is for a model that is not turbo yet.");
            }
        });
    }

    /// How many times as large the picture becomes, and for which kind of picture.
    fn upscale_menu(&mut self, ui: &mut egui::Ui) {
        line(ui, "Upscale", |ui| self.upscale_choices(ui));
    }

    /// How many times. False when files are missing.
    fn upscale_times(&mut self, ui: &mut egui::Ui) -> bool {
        let kandinsky = self.with_kandinsky();
        let parts = if kandinsky { [Part::Kandinsky, Part::ZImageDecoder] } else { [Part::Upscaler, Part::UpscalerVae] };
        let missing = parts.into_iter().find(|p| self.chosen(*p).is_none());
        if let (Some(part), None) = (missing, self.looking) {
            let text = match part {
                Part::Upscaler if self.has_own_engine() => "Needs an upscaler",
                Part::Upscaler => "Needs SeedVR2 7B",
                Part::ZImageDecoder => "Needs the FLUX.1 VAE",
                _ => "Needs SeedVR2's VAE",
            };
            let button = dropdown(ui, text, theme::WARN);
            if button.on_hover_text("Download it, or choose its folder").clicked() {
                self.open_downloads();
            }
            return false;
        }
        let times = self.times();
        let size = self.result_size();
        let row = |n: u32| {
            let s = size.times(n);
            (format!("{n}×"), format!("{} × {}", s.w, s.h))
        };
        let button = dropdown(ui, &format!("{}, {}", row(times).0, row(times).1), theme::TEXT);
        if std::mem::take(&mut self.show_upscale) {
            egui::Popup::open_id(ui.ctx(), egui::Popup::default_response_id(&button));
        }
        let mut new = times;
        egui::Popup::menu(&button).align(egui::RectAlign::BOTTOM_START).gap(6.0).show(|ui| {
            ui.set_width(260.0);
            ui.spacing_mut().item_spacing.y = 2.0;
            for n in (2..=8).filter(|n| !kandinsky || [2, 4].contains(n)) {
                let (name, size) = row(n);
                if choice_row(ui, &name, &size, n == times).clicked() {
                    new = n;
                    ui.close();
                }
            }
        });
        if new != times {
            self.settings.times = new;
            self.save_settings();
        }
        true
    }

    fn images_line(&mut self, ui: &mut egui::Ui) {
        ui.add_space(4.0);
        if self.plays() {
            line(ui, "Batch", |ui| {
                ui.add_space(6.0);
                ui.label(match self.gambit.picked() {
                    1 => "1 card picked, 1 image".into(),
                    n => format!("{n} cards picked, {n} images"),
                });
                self.batch_state(ui);
            });
            return;
        }
        line(ui, "Batch", |ui| {
            let hint = "How many images one press of Generate makes, one after another, all with the same prompt";
            let kinds = [(1, "1", hint), (2, "2", hint), (4, "4", hint), (8, "8", hint), (20, "20", hint)];
            if let Some(images) = choices(ui, self.images, &kinds) {
                self.images = images;
            }
            ui.horizontal(|ui| {
                ui.add_sized([44.0, 28.0], egui::DragValue::new(&mut self.images).range(1..=MOST_IMAGES).speed(0.1)).on_hover_text("Click to type any number, up to 100");
                let hint = "A random style for every image, from those the Styles panel shows: all of them, your favourites, or what you searched for. With a fixed seed you can compare styles.";
                if toggle(ui, hint, &icons::DICE, self.dice).clicked() {
                    self.dice = !self.dice;
                    self.rolled.clear();
                }
                let words = match (self.images, self.dice, self.keeps_seed()) {
                    (1, false, _) => "image for each press of Generate",
                    (1, true, _) => "image, in a random style",
                    (_, false, false) => "images, each with a new random seed",
                    (_, false, true) => "images, counting up from your seed",
                    (_, true, false) => "images, each in a random style",
                    (_, true, true) => "images with your seed, each in a random style",
                };
                ui.add(egui::Label::new(theme::muted(words)).truncate());
            });
            self.batch_state(ui);
        });
    }

    fn batch_state(&self, ui: &mut egui::Ui) {
        if self.turn.1 > 1 && !matches!(self.stage, Stage::Idle) {
            ui.label(theme::muted(format!("Making {} of {}. Stop ends them all", self.turn.0, self.turn.1)));
        }
    }

    /// Ideas for those who have none, in the room that Zen mode leaves.
    fn gambit_table(&mut self, ui: &mut egui::Ui) {
        ui.add_space(14.0);
        let shown = self.styles.as_ref().map(|p| p.matching(&self.library, &self.settings.favourite_styles)).filter(|s| !s.is_empty());
        let styles = shown.unwrap_or_else(|| self.library.styles.clone());
        let whom = self.refmod_whom();
        let switches = |who: &Character| (who.mixed, who.free_face);
        let before = switches(&self.settings.character);
        self.gambit.show(ui, &styles, &self.lists, &mut self.settings.character, self.idea.as_ref().unwrap_or(&self.prompt), whom);
        if switches(&self.settings.character) != before {
            self.save_settings();
        }
    }

    fn upscale_choices(&mut self, ui: &mut egui::Ui) {
        let caps = self.capabilities();
        if !caps.upscale {
            let mut off = false;
            switch(ui, &mut off, false, "Upscale", "Off")
                .on_disabled_hover_text(format!("Upscaling is not supported on {}", caps.name));
            ui.label(theme::muted(format!("Not supported on {}", caps.name)));
            return;
        }
        let row = ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            let mut on = self.upscales();
            let name = if on { "" } else { "Off" };
            if switch(ui, &mut on, ui.is_enabled(), "Upscale", name).on_hover_text("Makes every image larger and sharper.").changed() {
                *self.upscales_mut() = on;
                self.save_settings();
            }
            on && self.upscale_times(ui)
        });
        if !row.inner {
            return;
        }
        self.upscaler_choices(ui);
        if self.painting().is_some() {
            ui.label(theme::muted("Switch it off to keep the size of your image"));
        }
        self.warn_of_size(ui, self.result_size());
    }

    fn warn_of_size(&self, ui: &mut egui::Ui, size: Size) {
        let times = self.times();
        if times > LARGE_TIMES || size.times(times).megapixels() > LARGE_PICTURE {
            let warning = "This is very large. It takes long, and may be too much for your graphics card. If it fails, you keep the normal image.";
            ui.label(RichText::new(warning).size(13.5).color(theme::WARN));
        }
    }

    /// Which one, and how strong.
    fn upscaler_choices(&mut self, ui: &mut egui::Ui) {
        // The kinds, when there are files for both.
        let all = self.found.all(Part::Upscaler).to_vec();
        let sharp = self.chosen(Part::Upscaler).is_some_and(|f| models::is_sharp(f));
        let (some, both) = (!all.is_empty(), all.iter().any(|f| models::is_sharp(f)) && !all.iter().all(|f| models::is_sharp(f)));
        let kandinsky = self.with_kandinsky();
        #[derive(Clone, Copy, PartialEq)]
        enum Kind {
            Photo,
            Drawing,
            Kandinsky,
        }
        let mut kinds = Vec::new();
        if both {
            kinds.push((Kind::Photo, "Photo", "SeedVR2 7B. Good for most images."));
            kinds.push((Kind::Drawing, "Illustration", "SeedVR2 7B sharp. For drawings and clear lines."));
        } else if some {
            kinds.push((if sharp { Kind::Drawing } else { Kind::Photo }, "SeedVR2", "SeedVR2 7B, for 2 to 8 times."));
        }
        if self.has_own_engine() && self.chosen(Part::Kandinsky).is_some() {
            kinds.push((Kind::Kandinsky, "Kandinsky", "Kandinsky ImageSR 2.0, for 2 or 4 times. You choose how much detail it may invent."));
        }
        let now = if kandinsky { Kind::Kandinsky } else if sharp { Kind::Drawing } else { Kind::Photo };
        if let Some(kind) = (kinds.len() > 1).then(|| choices(ui, now, &kinds)).flatten() {
            self.settings.kandinsky = kind == Kind::Kandinsky;
            if let Some(f) = all.iter().find(|f| !self.settings.kandinsky && models::is_sharp(f) == (kind == Kind::Drawing)) {
                self.settings.files.insert(Part::Upscaler, f.clone());
                self.remembered.insert(Part::Upscaler, f.clone());
            }
            self.save_settings();
        }
        // Asked again, because the choice above may just have changed it.
        let kandinsky = self.with_kandinsky();
        let mut strength = self.upscale_strength();
        let sliders = !self.zen();
        ui.horizontal(|ui| {
            if !sliders {
                return;
            }
            let name = ui.label("Strength").rect.width();
            if kandinsky {
                ui.add_space(62.0 - name); // as wide as the name below
            }
            ui.spacing_mut().slider_width = 110.0;
            let slider = rail(ui, egui::Slider::new(&mut strength, 0.1..=1.0).step_by(0.05).fixed_decimals(2));
            let slider = slider.on_hover_text("How much of the upscaler's work gets into your image. The rest is your image as it was, only larger. Take less when it looks too sharp, or shows things that were not there.");
            if slider.changed() {
                *(if kandinsky { &mut self.settings.kandinsky_strength } else { &mut self.settings.seedvr2_strength }) = Some(strength);
            }
            if settled(&slider) {
                self.save_settings();
            }
        });
        if kandinsky && sliders {
            let mut creativity = self.creativity();
            ui.horizontal(|ui| {
                ui.label("Creativity");
                ui.spacing_mut().slider_width = 110.0;
                let slider = rail(ui, egui::Slider::new(&mut creativity, 0..=kandinsky::upscale::LEVELS - 1));
                let slider = slider.on_hover_text("How much detail it may invent. 4 is usual. Take 0 to 2 for small writing and faces that must stay the same, more for a soft or poor image.");
                if slider.changed() {
                    self.settings.creativity = Some(creativity);
                }
                if settled(&slider) {
                    self.save_settings();
                }
            });
        }
    }

    /// The same for the images of Studio, over their button.
    fn studio_upscale(&mut self, ui: &mut egui::Ui) {
        let caps = self.capabilities();
        if !caps.upscale {
            ui.label(theme::muted(format!("Not supported on {}", caps.name)));
            return;
        }
        if self.upscale_by(self.times()).is_none() {
            ui.label("This needs an upscaler: SeedVR2 or Kandinsky.");
            if ui.button("Download one…").clicked() {
                self.open_downloads();
                ui.close();
            }
            return;
        }
        let mut on = self.settings.studio_upscale;
        let name = if on { "Every image" } else { "Off" };
        if switch(ui, &mut on, true, "Upscale", name).on_hover_text("Makes every new image of the scene larger and sharper, once it is finished with all of its people.").changed() {
            self.settings.studio_upscale = on;
            self.save_settings();
        }
        let (now, size) = (self.times(), self.studio.size());
        let steps: &[(u32, &str, &str)] = &[(2, "2×", ""), (3, "3×", ""), (4, "4×", ""), (6, "6×", ""), (8, "8×", "")];
        let fits = |n: u32| !self.with_kandinsky() || [2, 4].contains(&n);
        let hints: Vec<String> = steps.iter().map(|s| size.times(s.0)).map(|s| format!("{} × {}", s.w, s.h)).collect();
        let all: Vec<_> = steps.iter().zip(&hints).filter(|(s, _)| fits(s.0)).map(|(s, hint)| (s.0, s.1, hint.as_str())).collect();
        if let Some(n) = choices(ui, now, &all) {
            self.settings.times = n;
            self.save_settings();
        }
        let s = size.times(self.times());
        ui.label(theme::muted(format!("{} × {}", s.w, s.h)));
        self.upscaler_choices(ui);
        self.warn_of_size(ui, size);
    }

    /// Makes the finished image of Studio larger, as a new one.
    fn enlarge_made(&mut self, picture: PathBuf) {
        let Some(how) = self.upscale_by(self.times()) else { return self.open_downloads() };
        (self.notice, self.order, self.turn) = (None, None, (1, 1));
        self.casting.clear();
        self.batch.begin(1);
        // It can be looked at in the meantime.
        self.preview = self.studio.finished();
        self.blending = true;
        self.stage = Stage::Upscaling(0.0);
        self.worker.start_job(Job::Upscale { picture, how, backend: self.settings.backend, attention_mode: self.settings.attention_mode });
    }

    /// Beside the switch for enhancing.
    fn boost_switch(&mut self, ui: &mut egui::Ui, shown: &str) {
        let hint = "The image follows your prompt more closely, down to faces and small details. Adapted from Krea2 Enhancer in ComfyUI-Pixaroma.";
        let mut on = self.settings.boosts();
        if switch(ui, &mut on, ui.is_enabled(), "Prompt boost", shown).on_hover_text(hint).changed() {
            self.settings.boost = Some(on);
            self.save_settings();
        }
    }

    fn vsf_strength(&mut self, ui: &mut egui::Ui) {
        let mut strength = self.settings.vsf_strength.unwrap_or(USUAL_VSF);
        ui.spacing_mut().slider_width = 80.0;
        let slider = rail(ui, egui::Slider::new(&mut strength, 0.5..=15.0).step_by(0.5).fixed_decimals(1));
        let slider = slider.on_hover_text(format!("{VSF} 3 is usual. Raise it if they still show up, up to about 12. More also changes more of the rest."));
        if slider.changed() {
            self.settings.vsf_strength = Some(strength);
        }
        if settled(&slider) {
            self.save_settings();
        }
    }

    /// Value Sign Flip, for the models that can do it.
    fn vsf_switch(&mut self, ui: &mut egui::Ui, writing: bool) {
        if !self.can_flip() {
            return;
        }
        let mut on = self.settings.vsf;
        if switch(ui, &mut on, !writing, "VSF, keeps things out of the image", "VSF").on_hover_text(format!("{VSF} Opens a line for them.")).changed() {
            self.settings.vsf = on;
            self.save_settings();
        }
    }

    fn boost_strength(&mut self, ui: &mut egui::Ui) {
        let mut strength = self.boost();
        ui.spacing_mut().slider_width = 80.0;
        let slider = rail(ui, egui::Slider::new(&mut strength, 0.05..=2.0).step_by(0.05).fixed_decimals(2));
        let slider = slider.on_hover_text("Strength of the boost. 1 is usual. Higher values can look overdone, and change text and logos.");
        if slider.changed() {
            self.settings.boost_strength = Some(strength);
        }
        if settled(&slider) {
            self.save_settings();
        }
    }

    fn steps_and_seed(&mut self, ui: &mut egui::Ui) {
        line(ui, "Steps", |ui| {
            let hint = match self.family() {
                Family::Krea2 => "Krea 2 Turbo is made for 8. More steps take longer.",
                Family::Moss => "MOSS-Image is made for 50. With a turbo LoRA, 4 to 8 are enough.",
                Family::Qwen21 => "Qwen Image 2.1 Turbo is made for 8. The normal one needs 25 to 40, or few with a LoRA made for that.",
                Family::ZImage => "Z-Image Turbo is made for 8. The normal one needs 30 to 50.",
                Family::Klein4 | Family::Klein9 => "FLUX.2 Klein is made for 4. Its base model needs 50.",
                Family::QwenEdit2511 => "Qwen Image Edit 2511 Lightning is made for 4 steps.",
                Family::MiniMaxH3 => "MiniMax H3 is made for 20 steps. Fewer are quicker and rougher.",
            };
            let steps = egui::DragValue::new(&mut self.steps).range(1..=100).speed(0.1);
            ui.add_sized([64.0, 28.0], steps).on_hover_text(hint);
        });
        if !matches!(self.family(), Family::Krea2 | Family::MiniMaxH3) {
            let family = self.family();
            line(ui, "Guidance", |ui| {
                let guidance = egui::DragValue::new(&mut self.guidance).range(1.0..=10.0).speed(0.02).fixed_decimals(1);
                let hint = match family {
                    Family::Qwen21 => "Qwen Image 2.1 is made for 1, which is off. Higher values steer harder towards your prompt, and take twice the time. To leave something out, use VSF below the prompt.",
                    Family::ZImage => "Z-Image Turbo is made for 1, which is off. For the normal one 4 is usual, which takes twice the time and gives you a line for a negative prompt.",
                    Family::Klein4 | Family::Klein9 => "FLUX.2 Klein is made for 1, which is off. For its base model 4 is usual, which takes twice the time and gives you a line for a negative prompt.",
                    _ => "How hard it steers towards your prompt. 3 is usual. 1 turns it off, and the negative prompt with it. That takes half the time and is right for turbo LoRAs.",
                };
                ui.add_sized([64.0, 28.0], guidance).on_hover_text(hint);
            });
        }
        line(ui, "Seed", |ui| {
            ui.spacing_mut().item_spacing.y = 6.0;
            let kinds = if self.video() {
                [(false, "Random", "A new video every time"), (true, "Fixed", "The same prompt, size and seed make the same video again")]
            } else {
                [(false, "Random", "A new image every time"), (true, "Fixed", "The same prompt, size and seed make the same image again")]
            };
            if let Some(keep) = choices(ui, self.keep_seed, &kinds) {
                self.keep_seed = keep;
            }
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                if ui.add_sized([128.0, 28.0], egui::DragValue::new(&mut self.seed).speed(1.0)).changed() {
                    self.keep_seed = true;
                }
                if icon_button(ui, "Another seed, and keep it", &icons::SHUFFLE).clicked() {
                    (self.seed, self.keep_seed) = (new_seed(), true);
                }
                let last = ui.add_enabled_ui(self.last_seed.is_some(), |ui| icon_button(ui, "The seed of the last image, and keep it", &icons::UNDO));
                if last.inner.clicked() {
                    (self.seed, self.keep_seed) = (self.last_seed.unwrap_or(self.seed), true);
                }
                copy_button(ui, "Copy the seed", &self.seed.to_string());
            });
        });
        if !self.varies() {
            if matches!(self.family(), Family::Krea2 | Family::ZImage) {
                let caps = self.capabilities();
                line(ui, "Variety", |ui| {
                    ui.label(theme::muted(format!("Not supported on {}", caps.name)));
                });
            }
            return;
        }
        line(ui, "Variety", |ui| {
            let mut variety = self.variety();
            ui.spacing_mut().slider_width = 128.0;
            ui.spacing_mut().interact_size.y = 28.0;
            let slider = rail(ui, egui::Slider::new(&mut variety, 0.0..=3.0).step_by(0.1).fixed_decimals(1));
            let hint = "How much images differ from seed to seed. 0.5 is a little, 1 is balanced. High values follow the prompt less, and 0 turns it off. Adapted from Seed Variance Enhancer by HARUKI and ChangeTheConstants.";
            let slider = slider.on_hover_text(hint);
            if slider.changed() {
                match self.family() {
                    Family::ZImage => self.settings.zimage_variety = Some(variety),
                    _ => self.settings.variety = Some(variety),
                }
            }
            if settled(&slider) {
                self.save_settings();
            }
        });
    }

    fn prompt_bar(&mut self, ui: &mut egui::Ui) {
        // Whether there is a second row of buttons.
        let (writer, boost) = self.second_row();
        let second = writer || boost;
        let detailed = self.is_detailed();
        let avoids = self.avoids();
        let buttons = if second { 60.0 } else { 30.0 } + if detailed { 20.0 } else { 0.0 } + if avoids { 30.0 } else { 0.0 };
        let writing = self.writing();
        // Those that are written there already need no label.
        let name = self.refmod_name().filter(|n| !self.video() && !self.names_pictures() && !refmods::says(&self.prompt, n));
        let name = name.map(|n| Trigger { word: n.into(), lora: PathBuf::new(), on: self.own_name().is_some() });
        let triggers: Vec<_> = name.into_iter().chain(self.all_triggers().into_iter().filter(|t| !mentions(&self.prompt, &t.word))).collect();
        let full = self.with_triggers(&self.own_name().map_or(self.prompt.clone(), |n| refmods::with_name(&self.prompt, n)));
        let hint = if self.video() {
            if self.h3_first.is_some() { "Describe how the video moves from the first frame" } else { "Describe the video you want" }
        } else {
            match (self.edits(), self.references.len()) {
                (true, _) if self.references[0].painted.is_some() => "Write what the painted part should become",
                (true, 1) => "Write what should change",
                (true, _) => "The woman from <image_1> in the dress from <image_2>",
                _ => "Describe the image you want",
            }
        };
        let id = egui::Id::unique(PROMPT);
        // Tab takes the first of the open menu.
        let tab = self.listing.is_some() && ui.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Tab));
        let mut colour = |ui: &egui::Ui, text: &dyn egui::TextBuffer, width: f32| {
            let text = text.as_str();
            let ink = ui.visuals().widgets.inactive.text_color();
            let look = |ink| egui::TextFormat::simple(FontId::proportional(16.0), ink);
            let mut job = egui::text::LayoutJob::default();
            job.wrap.max_width = width;
            let mut at = 0;
            for place in lists::places(text) {
                job.append(&text[at..place.start], 0.0, look(ink));
                job.append(&text[place.clone()], 0.0, look(theme::YELLOW));
                at = place.end;
            }
            job.append(&text[at..], 0.0, look(ink));
            ui.fonts_mut(|f| f.layout_job(job))
        };
        // The rest of the block is for the buttons.
        // Lines are a whole number of pixels high.
        let dots = ui.pixels_per_point();
        let row = (ui.fonts_mut(|f| f.row_height(&FontId::proportional(16.0))) * dots).round() / dots;
        let text = ((ui.available_height() - buttons - if second { 6.0 } else { 8.0 }) / row).floor() * row + 2.0;
        let whole = Rect::from_min_size(ui.cursor().min, Vec2::new(ui.available_width(), text));
        let room = (whole.width() - 34.0 - 4.0).max(40.0);
        let pills = pack_pills(ui, &triggers, room);
        let pills_height = if pills.is_empty() { 0.0 } else { pills.len() as f32 * (PILL + PILL_GAP) + 6.0 };
        if !pills.is_empty() {
            if let Some(t) = paint_pills(ui, whole.min + Vec2::new(2.0, 2.0), &pills) {
                self.switch_trigger(&t);
            }
        }
        let edit = egui::TextEdit::multiline(&mut self.prompt)
            .layouter(&mut colour)
            .id(id)
            .hint_text(RichText::new(hint).color(theme::MUTED))
            .font(FontId::proportional(16.0))
            .desired_width(f32::INFINITY)
            .margin(Margin::symmetric(2, 2))
            .frame(egui::Frame::NONE);
        let area = Rect::from_min_max(Pos2::new(whole.min.x, whole.min.y + pills_height), Pos2::new(whole.right() - 34.0, whole.max.y));
        let size = Vec2::new((area.width() - 12.0).max(24.0), (area.height() - 2.0).max(row));
        let typing = ui.scope_builder(UiBuilder::new().max_rect(area), |ui| {
            egui::ScrollArea::vertical().auto_shrink(false).show(ui, |ui| {
                ui.add_enabled_ui(!writing, |ui| {
                    let out = edit.min_size(size).show(ui);
                    let at = out.cursor_range.filter(|r| r.is_empty()).map(|r| r.primary);
                    at.map(|at| (at.index.0, out.galley.pos_from_cursor(at).translate(out.galley_pos.to_vec2())))
                })
                .inner
            })
            .inner
        });
        self.list_menu(ui.ctx(), typing.inner, tab && !writing);
        // The icons are smaller than their buttons: they end where the block ends, on the first
        // line. A child of its own, so that the block does not grow with them.
        let corner = Rect::from_min_size(whole.right_top() + Vec2::new(-27.0, row / 2.0 - 14.0), Vec2::new(30.0, 90.0));
        let mut side = ui.new_child(UiBuilder::new().max_rect(corner));
        side.spacing_mut().item_spacing.y = 0.0;
        side.add_enabled_ui(!full.is_empty(), |ui| copy_button(ui, "Copy the prompt", &full));
        let hint = if self.prompt.is_empty() { "Paste" } else { "Paste in place of this prompt. Ctrl+Z brings it back" };
        if side.add_enabled_ui(!writing, |ui| icon_button(ui, hint, &icons::PASTE)).inner.clicked() {
            select_all(ui.ctx(), &self.prompt);
            ui.ctx().send_viewport_cmd(egui::ViewportCommand::RequestPaste);
        }
        if !self.zen() && !writing {
            let button = icon_button(&mut side, "A word from a list, another one for each image. Typing __ does the same, and {red|blue} picks one of these", &icons::DICE);
            let mut picked = None;
            egui::Popup::menu(&button).align(egui::RectAlign::TOP_END).gap(6.0).show(|ui| {
                picked = list_panel::menu(ui, &self.lists, "", None, 420.0);
                ui.separator();
                if choice_row(ui, "Your own lists…", "", false).clicked() {
                    (self.show_settings, self.page) = (true, Page::Lists);
                }
            });
            if let Some(name) = picked {
                self.write_in_prompt(ui.ctx(), format!("__{name}__"));
            }
        }
        ui.spacing_mut().item_spacing.y = 0.0;
        // The buttons stand at the end, whatever is left between.
        ui.add_space((ui.available_height() - buttons).max(0.0));
        if avoids {
            ui.allocate_ui_with_layout(Vec2::new(ui.available_width(), 30.0), Layout::left_to_right(Align::Center), |ui| {
                ui.set_min_height(30.0);
                let flips = self.flips();
                let mut room = f32::INFINITY;
                if flips {
                    ui.label(theme::muted("Without")).on_hover_text("What the image should not have. To avoid one thing more than the others, give it a weight: apple:1.4, text");
                    room = ui.available_width() - 142.0;
                } else {
                    ui.label(theme::muted("Negative prompt")).on_hover_text("What the image should not have. This model steers away from it.");
                }
                let hint = RichText::new(if flips { "what to leave out" } else { "blurry, text, extra fingers" }).color(theme::RAIL);
                let edit = egui::TextEdit::singleline(&mut self.settings.negative).hint_text(hint).desired_width(room).margin(Margin::ZERO).align(Align2::LEFT_CENTER).frame(egui::Frame::NONE);
                if ui.add_enabled(!writing, edit).lost_focus() {
                    self.save_settings();
                }
                if flips {
                    ui.add_enabled_ui(!writing, |ui| self.vsf_strength(ui));
                }
            });
        }
        if detailed {
            ui.allocate_ui_with_layout(Vec2::new(ui.available_width(), 20.0), Layout::left_to_right(Align::Center), |ui| {
                ui.set_min_height(20.0);
                let words = if ui.available_width() > 420.0 { "Your prompt is detailed already, so try it without Enhance prompt too" } else { "Detailed already: try it without Enhance" };
                ui.add(egui::Label::new(theme::muted(words)).truncate());
            });
        }
        self.enhance_row(ui);
    }

    /// The lists to choose from, as soon as `__` is typed. `typing` is the place of the
    /// cursor in the prompt and on the screen.
    fn list_menu(&mut self, ctx: &egui::Context, typing: Option<(usize, Rect)>, take: bool) {
        let id = egui::Id::unique("lists while typing");
        // A click into the menu takes the cursor out of the prompt.
        let inside = ctx.memory(|m| m.area_rect(id)).zip(ctx.pointer_latest_pos()).is_some_and(|(area, p)| area.contains(p));
        let at = typing.map(|t| t.0).or(self.listing.filter(|_| inside));
        let before = at.map(|at| self.prompt.chars().take(at).collect::<String>());
        let Some((before, part)) = before.as_ref().and_then(|b| Some((b, lists::typed(b)?.to_string()))) else {
            self.listing = None;
            return;
        };
        self.listing = at;
        let place = typing.map(|t| t.1.left_top()).or(ctx.memory(|m| m.area_rect(id)).map(|r| r.left_bottom())).unwrap_or_default();
        let frame = egui::Frame::popup(&ctx.global_style()).inner_margin(Margin::same(6));
        let area = egui::Area::new(id).order(egui::Order::Foreground).pivot(Align2::LEFT_BOTTOM).fixed_pos(place - Vec2::new(0.0, if typing.is_some() { 6.0 } else { 0.0 }));
        let picked = area.show(ctx, |ui| frame.show(ui, |ui| list_panel::menu(ui, &self.lists, &part, None, 380.0)).inner).inner;
        let first = || self.lists.all().into_iter().map(|l| l.0).find(|n| n.to_lowercase().starts_with(&part.to_lowercase())).map(String::from);
        let Some(name) = picked.or_else(|| take.then(first).flatten()) else { return };
        let start = before.len() - part.len();
        let end = before.len();
        self.prompt.replace_range(start..end, &format!("{name}__"));
        let prompt = egui::Id::unique(PROMPT);
        let mut state = egui::TextEdit::load_state(ctx, prompt).unwrap_or_default();
        let at = self.prompt[..start].chars().count() + name.chars().count() + 2;
        state.cursor.set_char_range(Some(egui::text::CCursorRange::one(egui::text::CCursor::new(at))));
        state.store(ctx, prompt);
        ctx.memory_mut(|m| m.request_focus(prompt));
        self.listing = None;
    }

    /// The pictures to edit, or the one that the prompt is written from and which of the two wins.
    fn reference_line(&mut self, ui: &mut egui::Ui) {
        const SIDE: f32 = 84.0;
        let top = ui.cursor().top();
        line(ui, "Reference", |ui| {
            let Some(texture) = self.references.first().map(|r| r.texture.clone()) else {
                ui.horizontal_wrapped(|ui| {
                    self.load_image(ui);
                    if action(ui, &icons::GALLERY, "From generated", true).on_hover_text("Uses an image you made").clicked() {
                        self.pick_generated(Pick::Reference);
                    }
                });
                let can = if self.can_edit() { "Edit, combine, paint over a part, or image to image" } else { "Image to image, paint over a part, or describe it" };
                ui.label(theme::muted(can));
                return;
            };
            let room = !self.edits() || self.references.len() < self.family().most_pictures();
            ui.horizontal_wrapped(|ui| {
                if self.edits() {
                    ui.set_min_height(30.0);
                    let most = self.family().most_pictures();
                    let count = format!("{} of {most} images", self.references.len());
                    ui.label(count).on_hover_text(if self.family() == Family::Krea2 {
                        "Krea 2 can use two images: first the place, then who or what goes there".into()
                    } else {
                        format!("This model can use up to {most} images in one edit")
                    });
                } else {
                    self.load_image(ui);
                }
                if room && action(ui, &icons::GALLERY, "From generated", true).on_hover_text(if self.edits() { "Adds an image you made" } else { "Uses an image you made" }).clicked() {
                    self.pick_generated(Pick::Reference);
                }
                if icon_button(ui, if self.references.len() > 1 { "Leave all images out" } else { "Leave the image out" }, &icons::CLOSE).clicked() {
                    self.references.clear();
                    self.enhanced = None;
                }
            });
            let ways = [
                (With::Edit, "Edit", "Changes the image as your prompt says, and keeps the rest. With several, name them: the woman from <image_1> in the dress from <image_2>."),
                (With::Remix, "Remix", "Image to image: covers this image with noise and paints it again with your prompt. Describe the whole image you want. Denoise sets how much may change."),
                (With::Describe, "Describe", "Only writes a prompt from it, and makes a new image."),
            ];
            let can = |way: &With| match way {
                With::Edit => self.can_edit(),
                With::Remix => self.has_own_engine(),
                With::Describe => true,
            };
            let ways: Vec<_> = ways.into_iter().filter(|w| can(&w.0)).collect();
            if let Some(way) = choices(ui, self.with_picture(), &ways) {
                self.settings.remix = way == With::Remix;
                if way != With::Remix {
                    self.settings.only_describe = way == With::Describe && self.can_edit();
                }
                self.enhanced = None;
                self.unfollow();
                self.save_settings();
            }
            ui.label(theme::muted(match self.with_picture() {
                With::Edit => "Changes what you ask for, and keeps the rest",
                With::Remix => "Image to image: paints it again with your prompt",
                With::Describe => "Turns it into words, for a new image",
            }));
            if self.with_picture() == With::Describe && !self.can_edit() {
                self.way_to_edit(ui);
            }
            let edits = self.edits();
            if self.remixes() {
                self.remix_line(ui, SIDE);
                return;
            }
            if !edits && self.refmod_pictures() > 0 {
                ui.label(theme::muted("Not used, because a RefMod is in use"));
                return;
            }
            if !edits && !self.settings.enhance {
                ui.label(theme::muted("Not used, because Enhance prompt is off"));
                return;
            }
            ui.add_space(4.0);
            if edits {
                self.numbered(ui, SIDE);
                self.paint_line(ui);
                ui.add_space(6.0);
                return;
            }
            ui.horizontal(|ui| {
                let (area, r) = ui.allocate_exact_size(Vec2::splat(SIDE), Sense::hover());
                square(ui, &texture, area);
                r.on_hover_ui(|ui| drop(ui.add(egui::Image::from_texture(&texture).max_size(Vec2::splat(256.0)))));
                ui.add_space(6.0);
                let mut picture = self.settings.picture_first;
                if picture_or_words(ui, &mut picture).changed() {
                    self.settings.picture_first = picture;
                    self.enhanced = None;
                    self.save_settings();
                }
            });
            ui.add_space(6.0);
        });
        // A new picture may land below what is in view.
        if std::mem::take(&mut self.show_reference) {
            ui.scroll_to_rect(Rect::from_x_y_ranges(ui.max_rect().x_range(), top..=ui.cursor().top()), None);
        }
    }

    /// The picture to start from, and how much of it changes.
    fn remix_line(&mut self, ui: &mut egui::Ui, side: f32) {
        let Some((picture, painted)) = self.references.first().map(|r| (r.texture.clone(), r.painted.as_ref().map(|p| p.1.clone()))) else { return };
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            let (area, r) = ui.allocate_exact_size(Vec2::splat(side), Sense::hover());
            square(ui, &picture, area);
            if let Some(painted) = &painted {
                square(ui, painted, area);
            }
            r.on_hover_ui(|ui| drop(ui.add(egui::Image::from_texture(&picture).max_size(Vec2::splat(256.0)))));
            ui.add_space(6.0);
            ui.vertical(|ui| {
                ui.add_space(4.0);
                ui.label("Denoise");
                let mut denoise = self.denoise();
                ui.spacing_mut().slider_width = 128.0;
                ui.spacing_mut().interact_size.y = 28.0;
                let slider = rail(ui, egui::Slider::new(&mut denoise, 0.05..=1.0).step_by(0.05).fixed_decimals(2));
                let slider = slider.on_hover_text("How much of the image may change, as in ComfyUI. Up to 0.35 the changes stay small, above 0.5 new things appear, from 0.7 the composition changes too, and at 1 nothing is left of it.");
                if slider.changed() {
                    self.settings.denoise = Some(denoise);
                }
                if settled(&slider) {
                    self.save_settings();
                }
                ui.label(theme::muted(match denoise {
                    d if d < 0.375 => "Keeps nearly everything",
                    d if d < 0.525 => "Same things, new look",
                    d if d < 0.675 => "Same composition, new things",
                    d if d < 0.775 => "Keeps rough shapes",
                    d if d < 0.975 => "Hardly a trace of it",
                    _ => "Keeps nothing of it",
                }));
            });
        });
        self.paint_line(ui);
        ui.add_space(6.0);
    }

    /// The best one of those that take pictures along, if the user has any.
    fn better_family(&self) -> Option<(Family, &'static str)> {
        let families = self.capabilities().families;
        let ready = |f: &Family| families.contains(f) && f.parts().iter().all(|p| self.chosen(*p).is_some());
        [(Family::Qwen21, "Qwen Image 2.1"), (Family::QwenEdit2511, "Qwen Image Edit 2511"), (Family::Klein9, "FLUX.2 Klein"), (Family::Klein4, "FLUX.2 Klein")].into_iter().find(|(f, _)| ready(f))
    }

    /// For a picture that this model cannot change: what can, best one first.
    fn way_to_edit(&mut self, ui: &mut egui::Ui) {
        let better = self.better_family();
        let lora = models::best_editor(self.found.all(Part::Lora), false);
        let lora = lora.filter(|_| self.family() == Family::Krea2 && family_supports_lora(self.active_backend_kind(), Family::Krea2)).cloned();
        let mut edit = false;
        if let Some((family, name)) = better {
            let hint = "Changes to this model and keeps your image. You can go back in the Model line.";
            if action(ui, &icons::WRITE, &format!("Edit it with {name}"), true).on_hover_text(hint).clicked() {
                self.settings.family = family;
                edit = true;
            }
        }
        if let Some(lora) = &lora {
            let hint = format!("Keeps Krea 2, and adds the LoRA {}.", models::name(lora));
            if action(ui, &icons::WRITE, "Edit it with Krea 2 and a LoRA", true).on_hover_text(hint).clicked() {
                self.add_edit_lora(lora.clone());
                edit = true;
            }
        }
        if better.is_none() && lora.is_none() {
            ui.label(theme::muted("To change it, get Qwen Image 2.1")).on_hover_text("Settings, Downloads has it. This model can't change images.");
        }
        if edit {
            (self.settings.only_describe, self.settings.remix) = (false, false);
            self.enhanced = None;
            self.save_settings();
        }
    }

    fn add_edit_lora(&mut self, lora: PathBuf) {
        let loras = self.loras();
        loras.retain(|(l, _)| *l != lora); // it may be there with a strength of 0
        loras.push((lora, 1.0));
    }

    /// Whether all of the first picture may change, or only what is painted over.
    fn paint_line(&mut self, ui: &mut egui::Ui) {
        if !self.has_own_engine() {
            return;
        }
        let several = self.references.len() > 1;
        let Some(first) = self.references.first_mut() else { return };
        let mut paint = false;
        ui.horizontal(|ui| {
            let (name, hint) = match &first.painted {
                None if several => ("Paint what changes in image 1", "Only the part you paint over is made new. The rest keeps every pixel."),
                None => ("Paint what changes", "Only the part you paint over is made new. The rest keeps every pixel."),
                Some(_) => ("Only the painted part", "Click to paint more or less. The image keeps its size."),
            };
            paint = action(ui, &icons::BRUSH, name, true).on_hover_text(hint).clicked();
            if first.painted.is_some() && icon_button(ui, "Let the whole image change", &icons::CLOSE).clicked() {
                first.painted = None;
            }
        });
        if paint {
            self.paint(&ui.ctx().clone());
        }
    }

    /// Opens the window to paint on the first picture.
    fn paint(&mut self, ctx: &egui::Context) {
        if let Some(r) = self.references.first() {
            self.painter = Some(Painter::new(ctx, r.file.clone(), r.size, r.texture.clone(), r.painted.as_ref().map(|p| p.0.clone())));
        }
    }

    /// The window to paint in, until it is closed.
    fn tend_painter(&mut self, ctx: &egui::Context) {
        let Some(mut painter) = self.painter.take() else { return };
        if painter.show(ctx) {
            self.painter = Some(painter);
            return;
        }
        let (file, painted) = painter.done();
        if let Some(r) = self.references.first_mut().filter(|r| r.file == file) {
            r.painted = painted.map(|p| {
                let look = painter::overlay(ctx, &p.mask);
                (p, look)
            });
        }
    }

    /// The pictures to edit, each with its number, and a place for the next one. A click puts
    /// its name in the prompt.
    fn numbered(&mut self, ui: &mut egui::Ui, side: f32) {
        let (mut named, mut gone) = (None, None);
        let several = self.references.len() > 1;
        let room = self.references.len() < self.family().most_pictures();
        let mut add = false;
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = Vec2::splat(6.0);
            for (i, r) in self.references.iter().enumerate() {
                let (area, picture) = ui.allocate_exact_size(Vec2::splat(side), Sense::click());
                square(ui, &r.texture, area);
                if let Some((_, painted)) = &r.painted {
                    square(ui, painted, area);
                }
                if several {
                    let corner = Rect::from_min_size(area.min, Vec2::splat(22.0));
                    ui.painter().rect_filled(corner, 0.0, theme::YELLOW);
                    ui.painter().text(corner.center(), Align2::CENTER_CENTER, i + 1, FontId::proportional(15.0), Color32::BLACK);
                    let corner = Rect::from_min_size(area.right_top() - Vec2::new(22.0, 0.0), Vec2::splat(22.0));
                    let close = ui.interact(corner, ui.scope_id().with(("leave out", i)), Sense::click());
                    close.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, format!("Leave image {} out", i + 1)));
                    ui.painter().rect_filled(corner, 0.0, Color32::from_black_alpha(200));
                    theme::icon(ui.painter(), &icons::CLOSE, corner.center(), 18.0, if pointed(&close) { theme::TEXT } else { theme::YELLOW });
                    if close.on_hover_text("Leave this image out").clicked() {
                        gone = Some(i);
                    }
                }
                let name = name_of(i + 1);
                let picture = picture.on_hover_ui(|ui| {
                    ui.add(egui::Image::from_texture(&r.texture).max_size(Vec2::splat(256.0)));
                    if i == 0 && several {
                        ui.label("The new image gets the shape of this one, until you choose another.");
                    }
                    ui.label(format!("Click to put {name} in your prompt."));
                });
                picture.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, format!("Image {}", i + 1)));
                if picture.clicked() {
                    named = Some(i + 1);
                }
            }
            if room {
                let next = self.references.len() + 1;
                let (area, tile) = ui.allocate_exact_size(Vec2::splat(side), Sense::click());
                let ink = if pointed(&tile) { theme::TEXT } else { theme::YELLOW };
                ui.painter().rect_stroke(area, 0.0, Stroke::new(1.0, theme::LINE), StrokeKind::Inside);
                for size in [Vec2::new(22.0, 4.0), Vec2::new(4.0, 22.0)] {
                    ui.painter().rect_filled(Rect::from_center_size(area.center() - Vec2::new(0.0, 9.0), size), 0.0, ink);
                }
                let below = area.center_bottom() - Vec2::new(0.0, 17.0);
                ui.painter().text(below, Align2::CENTER_CENTER, format!("Image {next}"), FontId::proportional(13.0), theme::TEXT);
                tile.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, format!("Add image {next}")));
                add = tile.on_hover_text(format!("Add another image to combine, as {}. You can also drop it on the window.", name_of(next))).clicked();
            }
        });
        if add {
            self.pick_images(&ui.ctx().clone());
            return;
        }
        if let Some(n) = named {
            self.name_in_prompt(&ui.ctx().clone(), n);
        }
        if let Some(i) = gone {
            self.drop_reference(i);
        }
    }

    /// The style in use. It is picked in its own panel, on the right.
    fn style_line(&mut self, ui: &mut egui::Ui) {
        const SIDE: f32 = 84.0;
        let Some(style) = self.style() else { return };
        if self.style_picture.as_ref().is_none_or(|(id, _)| *id != style.id) {
            self.style_picture = Some((&style.id, style.texture(ui.ctx())));
        }
        line(ui, "Style", |ui| {
            ui.horizontal(|ui| {
                ui.set_min_height(30.0);
                let name = Vec2::new(ui.available_width() - 36.0, 30.0);
                ui.allocate_ui_with_layout(name, Layout::left_to_right(Align::Center), |ui| {
                    ui.add(egui::Label::new(&style.name).truncate()).on_hover_text(style.prompt("…"));
                });
                if icon_button(ui, "No style", &icons::CLOSE).clicked() {
                    self.set_style(None);
                }
            });
            ui.horizontal(|ui| {
                let (area, r) = ui.allocate_exact_size(Vec2::splat(SIDE), Sense::click());
                let texture = self.style_picture.as_ref().expect("set above").1.clone();
                egui::Image::from_texture(&texture).paint_at(ui, area);
                if r.on_hover_ui(|ui| drop(ui.add(egui::Image::from_texture(&texture).max_size(Vec2::splat(256.0))))).clicked() {
                    self.drawer = (self.drawer != Some(Drawer::Styles)).then_some(Drawer::Styles);
                }
                ui.add_space(6.0);
                if !self.has_own_engine() {
                    return;
                }
                let mut strength = self.chosen_style_strength();
                ui.spacing_mut().slider_width = 128.0;
                ui.spacing_mut().interact_size.y = 28.0;
                let slider = rail(ui, egui::Slider::new(&mut strength, 1.0..=5.0).step_by(0.5).fixed_decimals(1));
                let scale = if self.family() == Family::Krea2 { "2 is gentle, 3 is clear, 4 is strong, and 1 is the model without help." } else { "1 is the model without help, which is often enough here." };
                let slider = slider.on_hover_text(format!("How much the style counts beside your prompt. {scale} Higher values can change what the image shows."));
                if slider.changed() {
                    match self.family() {
                        Family::Krea2 => self.settings.style_strength = Some(strength),
                        Family::Qwen21 => self.settings.qwen21_style_strength = Some(strength),
                        Family::Moss => self.settings.moss_style_strength = Some(strength),
                        Family::ZImage => self.settings.zimage_style_strength = Some(strength),
                        Family::Klein4 | Family::Klein9 => self.settings.klein_style_strength = Some(strength),
                        Family::QwenEdit2511 | Family::MiniMaxH3 => {}
                    }
                }
                if settled(&slider) {
                    self.save_settings();
                }
            });
            ui.add_space(6.0);
        });
    }

    /// Who is in the image. Everything about them is in its own panel.
    fn character_line(&mut self, ui: &mut egui::Ui) {
        if !self.settings.character.counts() {
            return;
        }
        line(ui, "Character", |ui| {
            ui.horizontal(|ui| {
                ui.set_min_height(30.0);
                let name = Vec2::new(ui.available_width() - 36.0, 30.0);
                ui.allocate_ui_with_layout(name, Layout::left_to_right(Align::Center), |ui| {
                    let who = self.settings.character.clone();
                    let who = if self.refmod_name().is_some() { who.without_face() } else { who }.name();
                    if dropdown_with(ui, &who, theme::TEXT, &icons::RIGHT).on_hover_text("Change them in the panel on the right").clicked() {
                        self.drawer = (self.drawer != Some(Drawer::Character)).then_some(Drawer::Character);
                    }
                });
                if icon_button(ui, "No character", &icons::CLOSE).clicked() {
                    self.forget_enhanced();
                    (self.settings.character.on, self.settings.character.outfit) = (false, None);
                    self.save_settings();
                }
            });
        });
    }

    /// The RefMod in use. It is chosen in its own panel.
    fn refmod_line(&mut self, ui: &mut egui::Ui) {
        const SIDE: f32 = 84.0;
        let Some(r) = self.refmod().cloned() else { return };
        let (used, loaded) = (self.refmod_pictures(), if self.edits() { self.references.len() } else { 0 });
        line(ui, "RefMod", |ui| {
            ui.horizontal(|ui| {
                ui.set_min_height(30.0);
                let name = Vec2::new(ui.available_width() - 36.0, 30.0);
                ui.allocate_ui_with_layout(name, Layout::left_to_right(Align::Center), |ui| {
                    ui.add(egui::Label::new(&r.name).truncate());
                });
                if icon_button(ui, "No RefMod", &icons::CLOSE).clicked() {
                    self.set_refmod(None);
                }
            });
            ui.horizontal(|ui| {
                let (area, picture) = ui.allocate_exact_size(Vec2::splat(SIDE), Sense::click());
                if let Some(t) = self.refmods.shelf.card(ui.ctx(), &r.file) {
                    square(ui, t, area);
                }
                if picture.on_hover_text("Show your RefMods").clicked() {
                    self.drawer = (self.drawer != Some(Drawer::RefMods)).then_some(Drawer::RefMods);
                }
                ui.add_space(6.0);
                ui.vertical(|ui| {
                    let about = ui.label(theme::muted(r.about()));
                    if used > 0 {
                        let numbers = if used == 1 { name_of(loaded + 1) } else { format!("{} to {}", name_of(loaded + 1), name_of(loaded + used)) };
                        about.on_hover_text(format!("In your prompt they are {numbers}, but you don't need to name them."));
                    }
                    if self.misses_name() {
                        ui.label(theme::muted("Its name isn't in your prompt").color(theme::WARN));
                        let hint = format!("Write {} where you say who does what. Without the name, somebody else can appear. This lets the app write it at the start by itself.", r.name.trim());
                        if action(ui, &icons::WRITE, "Put the name in", true).on_hover_text(hint).clicked() {
                            self.settings.refmod_names_off.remove(r.file.file_name().and_then(|f| f.to_str()).unwrap_or_default());
                            self.save_settings();
                        }
                    }
                    if self.prompt_waits() && !self.prompt.trim().is_empty() && !refmods::is_only(&self.prompt, r.name.trim()) {
                        ui.label(theme::muted("Long prompts wait while a card is picked")).on_hover_text("With Krea 2, many words take the likeness away. Up to 25 go in beside the card. The name goes in by itself.");
                    }
                    let krea = self.family() == Family::Krea2;
                    if used > 0 && !krea {
                        self.refmod_strength(ui, r.kind);
                    }
                    if used > 0 && krea && self.can_edit() && !self.zen() {
                        self.refmod_likeness(ui, r.masked);
                    }
                    if used == 0 && !self.takes_refmods() {
                        ui.label(theme::muted("This model can't use it").color(theme::WARN));
                        match self.better_family().filter(|_| self.has_own_engine()) {
                            None if !self.has_own_engine() => drop(ui.label(theme::muted("RefMods need an NVIDIA card for now"))),
                            Some((family, name)) => {
                                let hint = "This model can't take pictures along. You can go back in the Model line.";
                                if action(ui, &icons::WRITE, &format!("Use it with {name}"), true).on_hover_text(hint).clicked() {
                                    self.settings.family = family;
                                    self.enhanced = None;
                                    self.save_settings();
                                }
                            }
                            None => {
                                let hint = "This model can't take pictures along, but Qwen Image 2.1 can. Opens Downloads.";
                                if action(ui, &icons::DOWN, "Get Qwen Image 2.1 for it", true).on_hover_text(hint).clicked() {
                                    self.open_downloads();
                                }
                            }
                        }
                    } else if used == 0 {
                        ui.label(theme::muted("No room beside your images").color(theme::WARN));
                    } else if krea && !self.can_edit() {
                        ui.label(theme::muted("Krea 2 alone makes it only similar"));
                        let lora = models::best_editor(self.found.all(Part::Lora), true).cloned();
                        if let Some(lora) = lora {
                            let hint = format!("Adds the LoRA {}, which lets Krea 2 look closely.", models::name(&lora));
                            let name = match r.kind {
                                refmods::Kind::Character => "Keep the same face, adds a LoRA",
                                _ => "Make it more alike, adds a LoRA",
                            };
                            if action(ui, &icons::WRITE, name, true).on_hover_text(hint).clicked() {
                                self.add_edit_lora(lora);
                                self.enhanced = None;
                                self.save_settings();
                            }
                        } else {
                            let hint = "Krea 2 needs an editing LoRA for that. Opens the page of Identity Edit by conradlocke in your browser. Put the file beside your other LoRAs, then click Look again in Settings, Folders. The help page has every step.";
                            if action(ui, &icons::DOWN, "Get what keeps the same face", true).on_hover_text(hint).clicked() {
                                ui.ctx().open_url(egui::OpenUrl::new_tab(models::IDENTITY_EDIT_PAGE));
                            }
                        }
                    } else if let Some((old, new)) = self.newer_identity().filter(|_| krea) {
                        ui.label(theme::muted("Your LoRA is an older version"));
                        let hint = format!("Takes {} in place of {}. Version 2 keeps the face better. It's not for commercial use.", models::name(&new), models::name(&old));
                        if action(ui, &icons::WRITE, "Use version 2", true).on_hover_text(hint).clicked() {
                            if let Some(l) = self.loras().iter_mut().find(|l| l.0 == old) {
                                *l = (new, 1.0);
                            }
                            self.save_settings();
                        }
                    } else if krea && r.pictures > 1 {
                        ui.label(theme::muted("Krea 2 looks at its first picture"));
                    } else if used < r.pictures {
                        ui.label(theme::muted(format!("Only {used} of them fit beside your images")).color(theme::WARN));
                    } else if self.settings.refmod_strength.unwrap_or(1.0) < 0.695 {
                        ui.label(theme::muted("Hardly shows below 0.7"));
                    } else if r.kind == refmods::Kind::Character {
                        ui.label(theme::muted("Say who it is, and what they wear"));
                    } else {
                        ui.label(theme::muted("Your prompt says what to show"));
                    }
                });
            });
            ui.add_space(6.0);
        });
    }

    fn refmod_strength(&mut self, ui: &mut egui::Ui, kind: refmods::Kind) {
        ui.horizontal(|ui| {
            let mut strength = self.settings.refmod_strength.unwrap_or(1.0);
            ui.spacing_mut().slider_width = 128.0;
            ui.spacing_mut().interact_size.y = 28.0;
            let hint = if kind == refmods::Kind::Light {
                "How much of this light the image gets. 1 is all of it. Below 1, every step takes twice as long."
            } else {
                "How long the RefMod is looked at while the image is made. 1 is until the end, and right for most. Lower values leave the last steps to your prompt. Below 0.7, little of the RefMod is left."
            };
            let slider = rail(ui, egui::Slider::new(&mut strength, 0.1..=1.0).step_by(0.05).fixed_decimals(2)).on_hover_text(hint);
            if slider.changed() {
                self.settings.refmod_strength = Some(strength);
            }
            if settled(&slider) {
                self.save_settings();
            }
        });
    }

    /// The first version of Identity Edit that is in use, and the second one, if it is there too.
    fn newer_identity(&self) -> Option<(PathBuf, PathBuf)> {
        let identity = |l: &Path| models::edits_with(l).is_some() && models::name(l).to_lowercase().contains("identity");
        let second = |l: &Path| models::name(l).to_lowercase().contains("v2");
        let used = &self.settings.loras;
        let old = used.iter().find(|l| l.1 > 0.0 && identity(&l.0) && !second(&l.0))?;
        let new = models::best_editor(self.found.all(Part::Lora), true).filter(|l| identity(l) && second(l))?;
        used.iter().all(|l| l.0 != *new).then(|| (old.0.clone(), new.clone()))
    }

    fn refmod_likeness(&mut self, ui: &mut egui::Ui, masked: bool) {
        let lora = self.loras().iter().filter_map(|l| models::edits_with(&l.0)).max().unwrap_or(1);
        let usual = refmods::usual_likeness(lora, masked);
        ui.horizontal(|ui| {
            let mut likeness = self.settings.refmod_likeness.unwrap_or(usual);
            ui.spacing_mut().slider_width = 100.0;
            ui.spacing_mut().interact_size.y = 28.0;
            ui.label("Likeness");
            let hint = format!("How closely Krea 2 looks at the picture. Higher is more alike, but more of everything in the picture comes along, unless a mask leaves it out. {usual} is usual here. Lower it to about 2 if the face should laugh or look angry.");
            let slider = rail(ui, egui::Slider::new(&mut likeness, refmods::LIKENESS)).on_hover_text(hint);
            if slider.changed() {
                self.settings.refmod_likeness = (likeness != usual).then_some(likeness);
            }
            if settled(&slider) {
                self.save_settings();
            }
        });
    }

    /// The person and the outfit from the Character panel, for a mannequin. A RefMod brings the
    /// person itself.
    fn words_for(&self, target: Option<&studio::Target>) -> String {
        let shape = target.map_or("a person", |t| t.shape);
        let known = target.is_some_and(|t| t.cast.is_some());
        mannequin_words(&self.settings.character, shape, known)
    }

    /// The drawers of Studio, which slide up from the lower edge of the stage.
    fn studio_drawers(&mut self, ui: &mut egui::Ui, out: f32, high: f32) {
        let Some(stage) = self.studio.place else { return };
        let strip = stage.with_min_y(stage.bottom() - studio::STRIP);
        let words = stage.width() > 1000.0;
        let mut left = strip.left() + 12.0;
        for (drawer, name, _, key, what) in TABS {
            let icon = match drawer {
                Drawer::Styles => &icons::BRUSH,
                Drawer::Character => &icons::HUMAN,
                Drawer::RefMods => &icons::IMAGE,
            };
            let text = words.then(|| theme::heavy(ui.painter(), name, 13.0, theme::YELLOW));
            let area = Rect::from_min_size(Pos2::new(left, strip.top() + 8.0), Vec2::new(text.as_ref().map_or(40.0, |t| t.size().x + 50.0), 34.0));
            left = area.right() + 6.0;
            let open = self.studio_drawer == Some(drawer);
            let r = ui.interact(area, egui::Id::unique(("studio", name)), Sense::click());
            r.widget_info(|| egui::WidgetInfo::selected(egui::Role::Button, true, open, name));
            let bright = open || r.hovered() || r.has_focus();
            let (fill, ink) = if bright { (theme::YELLOW, theme::INK) } else { (theme::RAISED, theme::YELLOW) };
            ui.painter().rect_filled(area, 0.0, fill);
            theme::icon(ui.painter(), icon, Pos2::new(area.left() + 20.0, area.center().y), theme::ICON, ink);
            if let Some(t) = text {
                ui.painter().galley_with_override_text_color(Pos2::new(area.left() + 38.0, area.center().y - t.size().y / 2.0), t, ink);
            }
            let keys = ui.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND, key));
            if r.on_hover_text(if open { "Close it (Esc)" } else { what }).clicked() || keys {
                self.studio_drawer = (!open).then_some(drawer);
            }
        }
        self.studio.tabs = left - strip.left();
        if out == 0.0 {
            if let Some(picker) = &mut self.styles {
                picker.rest();
            }
            return;
        }
        // All of it is there from the start, and comes out from behind the strip.
        let seen = Rect::from_min_max(Pos2::new(stage.left(), strip.top() - high * out), strip.right_top());
        let panel = Rect::from_min_size(seen.min, Vec2::new(seen.width(), high));
        ui.interact(seen, egui::Id::unique("studio drawer"), Sense::click_and_drag());
        ui.painter().rect_filled(seen, 0.0, theme::PANEL);
        let drawer = self.last_studio_drawer;
        let inside = panel.shrink2(Vec2::new(16.0, 12.0));
        let name = ["studio styles", "studio character", "studio refmods"][drawer as usize];
        ui.scope_builder(UiBuilder::new().id_salt(name).max_rect(inside), |ui| {
            ui.shrink_clip_rect(seen);
            match drawer {
                Drawer::Styles => self.beside(ui, 360.0, Self::studio_looks, Self::styles_panel),
                Drawer::Character => self.beside(ui, 250.0, Self::studio_person, Self::character_panel),
                Drawer::RefMods => self.studio_refmods(ui),
            }
        });
    }

    /// A narrow part on the left, and the large one beside it.
    fn beside(&mut self, ui: &mut egui::Ui, wide: f32, left: fn(&mut Self, &mut egui::Ui), right: fn(&mut Self, &mut egui::Ui)) {
        let all = ui.available_rect_before_wrap();
        let line = all.left() + wide.min(all.width() * 0.4);
        ui.scope_builder(UiBuilder::new().id_salt("left").max_rect(all.with_max_x(line)), |ui| left(self, ui));
        ui.scope_builder(UiBuilder::new().id_salt("right").max_rect(all.with_min_x(line + 24.0)), |ui| right(self, ui));
    }

    /// What the Character panel gives to a mannequin.
    fn studio_person(&mut self, ui: &mut egui::Ui) {
        let Some(target) = self.studio.target() else {
            ui.label(theme::muted("Click a mannequin in the scene. Then choose an outfit or a person here, and give it to them.").color(theme::YELLOW));
            return;
        };
        let words = self.words_for(Some(&target));
        let clicked = action(ui, &icons::CHECK, &format!("Give to {}", target.name), !words.is_empty()).on_hover_text("These words take the place of what is under Who. Ctrl+Z brings the old ones back.");
        ui.add_space(6.0);
        let empty = if target.cast.is_some() { "The RefMod brings the face. Choose clothes, hair or an outfit for them." } else { "Choose an outfit." };
        let clicked = clicked.on_disabled_hover_text(empty).clicked();
        let text = if words.is_empty() { empty } else { words.as_str() };
        egui::ScrollArea::vertical().id_salt("words for a mannequin").show(ui, |ui| ui.label(theme::muted(text)));
        if clicked {
            self.studio.describe(&target, words);
        }
    }

    fn studio_refmods(&mut self, ui: &mut egui::Ui) {
        let target = self.studio.target();
        let clothes = self.refmods.shelf.only == Some(refmods::Kind::Clothing);
        let used = target.as_ref().and_then(|t| if clothes { t.wears.clone() } else { t.cast.clone() });
        self.refmods.whom = Some(target.as_ref().map_or("the mannequin you pick".into(), |t| t.name.clone()));
        let open = !self.writing();
        let acts = self.refmods.show(ui, used.as_deref(), open);
        self.refmods.whom = None;
        for act in acts {
            let file = match act {
                Act::Tell(problem) => {
                    self.notice = Some(problem);
                    continue;
                }
                Act::Use(file) => file.or(used.clone()),
            };
            let Some(file) = file else { continue };
            let kind = self.refmods.shelf.called(&file).map(|r| r.kind);
            self.notice = match (&target, kind) {
                (Some(t), Some(kind)) => self.studio.give(t, &file, kind).err(),
                (None, _) => Some("Click a mannequin in the scene first, and then the card for it.".into()),
                _ => None,
            };
        }
    }

    fn character_panel(&mut self, ui: &mut egui::Ui) {
        let target = self.studio.target().filter(|_| self.settings.studio);
        let text = if self.settings.studio { self.words_for(target.as_ref()) } else { self.dressed(&self.prompt) };
        let mut who = self.settings.character.clone();
        let open = !self.writing();
        self.character.known = if self.settings.studio { target.as_ref().is_some_and(|t| t.cast.is_some()) } else { self.refmod_name().is_some() };
        self.character.whom = if self.settings.studio { target.as_ref().and_then(|t| t.whom) } else { self.whom() };
        if self.character.known {
            let masked = !self.settings.studio && self.family() == Family::Krea2 && self.refmod().is_some_and(|r| r.masked);
            ui.label(theme::muted(if masked {
                "Your RefMod brings the face and the age. For other hair, change it with the pencil on its card and click Face only."
            } else {
                "Your RefMod brings the face and the age. The rest is up to you."
            }));
            ui.add_space(6.0);
        }
        let low = self.settings.studio;
        ui.add_enabled_ui(open, |ui| if low { self.character.show_low(ui, &mut who) } else { self.character.show(ui, &mut who, &text) });
        if who != self.settings.character {
            // A choice is for the images, so it also turns the character on.
            who.on |= who.order != self.settings.character.order;
            if !self.settings.studio {
                self.forget_enhanced();
            }
            self.settings.character = who;
            self.save_settings();
        }
    }

    /// The tabs on the right edge. Each pulls its panel out.
    fn tabs(&mut self, ui: &mut egui::Ui, corner: Pos2) {
        let mut top = corner.y;
        for (drawer, name, height, key, what) in TABS {
            // Faces and reference pictures do not hold steady in a video yet.
            if self.video() && matches!(drawer, Drawer::Character | Drawer::RefMods) {
                continue;
            }
            let area = Rect::from_min_size(Pos2::new(corner.x, top), Vec2::new(TAB, height));
            top += height + 6.0;
            let open = self.drawer == Some(drawer);
            let r = ui.interact(area, egui::Id::unique(name), Sense::click());
            r.widget_info(|| egui::WidgetInfo::selected(egui::Role::Button, true, open, name));
            let bright = open || r.hovered() || r.has_focus();
            let (fill, ink) = if bright { (theme::YELLOW, theme::INK) } else { (theme::RAISED, theme::YELLOW) };
            let p = ui.painter();
            p.rect_filled(area, 0.0, fill);
            let text = theme::heavy(p, name, 14.0, ink);
            let place = Rect::from_center_size(area.center(), Vec2::new(text.size().y, text.size().x));
            p.add(egui::epaint::TextShape::new(place.left_bottom(), text, ink).with_angle(-std::f32::consts::FRAC_PI_2));
            let keys = ui.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND, key));
            // At the press, not the release: the tab moves away, and while pictures load, the
            // window may be too slow to see a click.
            let (press, release) = ui.input(|i| (i.pointer.primary_pressed(), i.pointer.any_released()));
            let chosen = (r.is_pointer_button_down_on() && press) || (r.clicked() && (press || !release)) || keys;
            r.on_hover_text(if open { "Close it" } else { what });
            if chosen {
                self.drawer = (!open).then_some(drawer);
            }
        }
    }

    /// All styles with their examples. It stays open, to try one after the other.
    fn styles_panel(&mut self, ui: &mut egui::Ui) {
        const GAP: f32 = 8.0;
        const NAME: f32 = 26.0;
        let open = !self.writing();
        let favourites = &self.settings.favourite_styles;
        let library = &self.library;
        let picker = self.styles.get_or_insert_with(|| Picker::new(if favourites.is_empty() { Shelf::All } else { Shelf::Favourites }));
        let (mut picked, mut starred, mut more) = (None, None, false);
        let chosen: Vec<&String> = if self.settings.studio { self.settings.studio_styles.iter().map(|s| &s.0).collect() } else { self.settings.style.iter().collect() };
        let edit = egui::TextEdit::singleline(&mut picker.search).hint_text("Search all styles").desired_width(f32::INFINITY).margin(Margin::symmetric(10, 8)).background_color(theme::RAISED);
        ui.add(edit);
        let searching = !picker.search.trim().is_empty();
        let matching = picker.matching(library, favourites);
        ui.horizontal(|ui| {
            let button = dropdown(ui, if searching { "Found" } else { library.name(picker.shelf) }, theme::TEXT);
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| ui.label(theme::muted(matching.len().to_string())));
            egui::Popup::menu(&button).align(egui::RectAlign::BOTTOM_START).gap(6.0).show(|ui| {
                ui.set_width(260.0);
                egui::ScrollArea::vertical().max_height(420.0).show(ui, |ui| {
                    ui.spacing_mut().item_spacing.y = 0.0;
                    if library.moodboards == 0 && choice_row(ui, "Add Krea moodboards…", "", false).clicked() {
                        more = true;
                        ui.close();
                    }
                    for shelf in library.shelves() {
                        if choice_row(ui, library.name(shelf), "", !searching && picker.shelf == shelf).clicked() {
                            (picker.shelf, picker.search) = (shelf, String::new());
                            ui.close();
                        }
                    }
                });
            });
        });
        if library.moodboards == 0 {
            more |= action(ui, &icons::DOWN, "Add 3,500 more: Krea's moodboards", true).on_hover_text("Shows where to get them. They are not part of the app.").clicked();
        }
        ui.add_space(4.0);
        if matching.is_empty() {
            let text = if searching { "No style like that" } else { "None yet. The star on a style keeps it here." };
            ui.label(theme::muted(text));
        }
        ui.spacing_mut().item_spacing = Vec2::splat(GAP);
        let width = ui.available_width() - 14.0;
        let columns = ((width + GAP) / (116.0 + GAP)).floor().max(1.0);
        let side = ((width + GAP) / columns - GAP).floor();
        let columns = columns as usize;
        // Another shelf or search starts at the top.
        let scroll = egui::ScrollArea::vertical().id_salt((library.name(picker.shelf), &picker.search)).auto_shrink(false);
        scroll.show_rows(ui, side + NAME, matching.len().div_ceil(columns), |ui, rows| {
            let seen = &matching[rows.start * columns..(rows.end * columns).min(matching.len())];
            picker.tidy(seen);
            for row in seen.chunks(columns) {
                ui.horizontal(|ui| {
                    for &style in row {
                        let on = chosen.contains(&&style.id);
                        let starry = favourites.contains(&style.id);
                        let (rect, r) = ui.allocate_exact_size(Vec2::new(side, side + NAME), if open { Sense::click() } else { Sense::hover() });
                        r.widget_info(|| egui::WidgetInfo::selected(egui::Role::RadioButton, open, on, &style.name));
                        let picture = Rect::from_min_size(rect.min, Vec2::splat(side));
                        match picker.picture(ui.ctx(), style) {
                            Some(t) => egui::Image::from_texture(t).paint_at(ui, picture),
                            None => drop(ui.painter().rect_filled(picture, 0.0, theme::RAISED)),
                        }
                        let over = ui.rect_contains_pointer(rect);
                        if on || (over && open) || r.has_focus() {
                            ui.painter().rect_stroke(picture, 0.0, Stroke::new(3.0, theme::YELLOW), StrokeKind::Inside);
                        }
                        let ink = if on { theme::YELLOW } else { theme::TEXT };
                        let mut name = egui::text::LayoutJob::simple_singleline(style.name.clone(), FontId::proportional(13.0), ink);
                        name.wrap = egui::text::TextWrapping::truncate_at_width(side);
                        let name = ui.painter().layout_job(name);
                        ui.painter().galley(picture.left_bottom() + Vec2::new(0.0, 5.0), name, ink);
                        if r.on_hover_text(&style.name).clicked() {
                            // A second click takes it off again.
                            picked = Some((!on, style.id.clone()));
                        }
                        if starry || over {
                            let corner = Rect::from_min_size(picture.right_top() - Vec2::new(28.0, 0.0), Vec2::splat(28.0));
                            ui.painter().rect_filled(corner, 0.0, theme::PANEL);
                            if ui.scope_builder(UiBuilder::new().max_rect(corner), |ui| star(ui, starry)).inner.clicked() {
                                starred = Some(style.id.clone());
                            }
                        }
                    }
                });
            }
        });
        if let Some(id) = starred {
            if !self.settings.favourite_styles.remove(&id) {
                self.settings.favourite_styles.insert(id);
            }
            self.save_settings();
        }
        match picked {
            Some((on, style)) if self.settings.studio => {
                self.settings.studio_styles.retain(|s| s.0 != style);
                if on {
                    self.settings.studio_styles.push((style, 1.0));
                }
                self.save_settings();
            }
            Some((on, style)) => self.set_style(on.then_some(style)),
            None => {}
        }
        if more {
            (self.show_settings, self.page) = (true, Page::Styles);
        }
    }

    fn load_image(&mut self, ui: &mut egui::Ui) {
        let hint = if self.can_edit() {
            "Images to change or combine, or one to start from or to write a prompt from. You can also drop them on the window."
        } else if self.family() == Family::Krea2 {
            "An image to start from, or to write a prompt from. To change it by words, choose an editing LoRA for Krea 2, such as Identity Edit."
        } else {
            "An image to start from, or to write a prompt from. You can also drop one on the window."
        };
        if action(ui, &icons::LOAD, "Load image", true).on_hover_text(hint).clicked() {
            self.pick_images(ui.ctx());
        }
    }

    fn pick_images(&mut self, ctx: &egui::Context) {
        let kinds = ["png", "jpg", "jpeg"];
        let dialog = rfd::FileDialog::new().set_title("Reference image").add_filter("Image", &kinds);
        let files = if self.can_edit() { dialog.pick_files() } else { dialog.pick_file().map(|f| vec![f]) };
        self.add_references(ctx, files.unwrap_or_default());
    }

    /// Whether there is a line below the switches for who writes the prompt, and for the boost.
    /// In Zen mode only when the writer is missing or has special instructions.
    fn second_row(&self) -> (bool, bool) {
        if self.video() {
            return (false, false);
        }
        let zen = self.zen();
        (self.settings.enhance && !self.enhance_rests() && (!zen || self.writer().is_none() || self.task().is_some()), self.boosts() && !zen)
    }

    fn enhance_row(&mut self, ui: &mut egui::Ui) {
        let writing = self.writing();
        let idle = matches!(self.stage, Stage::Idle);
        let rests = self.enhance_rests();
        let mut on = self.settings.enhance && !rests;
        if self.goes_as_it_is() {
            ui.horizontal(|ui| {
                ui.set_min_height(30.0);
                self.vsf_switch(ui, writing);
                if self.edits() && self.references.len() > 1 && !self.names_pictures() {
                    ui.label(RichText::new("Click an image to add its name here").color(theme::YELLOW));
                } else {
                    let with = self.refmod_pictures() > 0;
                    ui.label(theme::muted(if with { "Your words go to the model together with the RefMod" } else { "Your words go to the model as they are" }));
                }
            });
            return;
        }
        ui.horizontal(|ui| {
            let caps = self.capabilities();
            let names = if ui.available_width() > 400.0 { ("Enhance prompt", "Prompt boost") } else { ("Enhance", "Boost") };
            let hint = if rests {
                "Not needed here: the card brings the clothes and the style, and your RefMod the face. It is back when no card is picked.".to_string()
            } else if caps.enhance {
                "Turns a few words into a full description before the image is made.".to_string()
            } else {
                format!("Enhance prompt is not supported on {}", caps.name)
            };
            if switch(ui, &mut on, !writing && !rests && caps.enhance, "Enhance prompt", names.0)
                .on_hover_text(&hint)
                .on_disabled_hover_text(&hint)
                .changed()
            {
                self.settings.enhance = on;
                self.save_settings();
            }
            ui.add_space(8.0);
            if self.family() == Family::Krea2 && !self.zen() {
                ui.add_enabled_ui(!writing, |ui| self.boost_switch(ui, names.1));
            }
            self.vsf_switch(ui, writing);
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if writing {
                    ui.label(theme::muted("Writing…"));
                    return;
                }
                let ready = idle && self.has_words();
                // The word only where there is room for it.
                let wide = ui.available_width() > 160.0;
                let write = |ui: &mut egui::Ui| {
                    if wide {
                        return action(ui, &icons::WRITE, "Write now", ready).on_hover_text("Writes only the prompt, so you can change it first");
                    }
                    ui.add_enabled_ui(ready, |ui| icon_button(ui, "Write now: only the prompt, so you can change it first", &icons::WRITE)).inner
                };
                if on && write(ui).clicked() && self.draw_words() {
                    self.enhance(false);
                }
                if self.idea.is_some() && ui.add_enabled_ui(!writing, |ui| icon_button(ui, "Back to your own words", &icons::UNDO)).inner.clicked() {
                    self.undo_enhance();
                }
            });
        });
        let (writer, boost) = self.second_row();
        if !writer && !boost {
            return;
        }
        ui.horizontal(|ui| {
            // The names of the instructions are longer than those of the lengths.
            let named = ui.available_width() > if writer && self.task().is_some() { 520.0 } else { 400.0 };
            let strength = if !boost { 0.0 } else if named { 192.0 } else { 146.0 };
            let rest = Vec2::new(ui.available_width() - strength, 30.0);
            ui.allocate_ui_with_layout(rest, Layout::left_to_right(Align::Center), |ui| {
                ui.set_min_size(rest);
                if writer {
                    self.writer_menu(ui, writing);
                }
            });
            if boost {
                if named {
                    ui.label(theme::muted("Boost"));
                }
                ui.add_enabled_ui(!writing, |ui| self.boost_strength(ui));
            }
        });
    }

    fn writer_menu(&mut self, ui: &mut egui::Ui, writing: bool) {
        ui.horizontal(|ui| {
            let Some(current) = self.writer().cloned() else {
                let get = dropdown(ui, "Needs a model that writes", theme::WARN);
                if get.on_hover_text("Download Qwen3.5 9B for it, or switch Enhance prompt off. Images can be made without it").clicked() {
                    self.open_downloads();
                }
                return;
            };
            // The name needs the room more.
            if ui.available_width() > 420.0 {
                ui.label(theme::muted("Written by"));
            }
            let all: Vec<PathBuf> = self.writers().cloned().collect();
            let how = self.instructions().map_or(self.settings.length.name(), |(name, _)| name).to_string();
            // Room for both names when they are long.
            let room = ui.available_width();
            let named = if self.task().is_some() { (room * 0.42).max(92.0) } else { 92.0 };
            let room = Vec2::new(room - named, 30.0);
            // How it is packed is in the list. Here it would push out which one it is.
            let name = models::name(&current);
            let name = ["_int8_convrot", "_int8", "_fp8_scaled", "_bf16"].iter().find_map(|end| name.strip_suffix(end)).unwrap_or(&name);
            let button = ui.allocate_ui(room, |ui| ui.add_enabled_ui(!writing, |ui| dropdown(ui, name, theme::TEXT)).inner).inner;
            let button = button.on_hover_text("The model that writes. It leaves the graphics card before the image starts.");
            if let Some(f) = self.pick(&button, &all, Some(&current)) {
                self.settings.writer = Some(f);
                self.save_settings();
            }
            self.instructions_menu(ui, writing, &how);
        });
    }

    /// The chosen ones with their text, if they are not the usual ones.
    fn instructions(&self) -> Option<(&str, &str)> {
        let name = self.settings.instructions.as_deref()?;
        Some((name, self.tasks.text(name)?))
    }

    fn task(&self) -> Option<&str> {
        self.instructions().map(|(_, text)| text)
    }

    /// The instructions for a video prompt: the user's own, or the built-in ones.
    fn video_task_text(&self) -> &str {
        self.settings.video_instruction.as_deref().filter(|t| !t.trim().is_empty()).unwrap_or(krea2::write::TASK_VIDEO)
    }

    /// How the prompt is written: a length of the usual instructions, or other ones.
    fn instructions_menu(&mut self, ui: &mut egui::Ui, writing: bool, how: &str) {
        let button = ui.add_enabled_ui(!writing, |ui| dropdown(ui, how, theme::TEXT)).inner.on_hover_text("How the prompt is written");
        let usual = self.instructions().is_none();
        let now = self.settings.length;
        let others: Vec<(String, &str)> = BUILT_IN.iter().map(|b| (b.0.to_string(), b.1)).chain(self.tasks.own.iter().map(|o| (o.name.clone(), ""))).collect();
        egui::Popup::menu(&button).align(egui::RectAlign::BOTTOM_START).gap(6.0).show(|ui| {
            ui.set_width(340.0);
            ui.spacing_mut().item_spacing.y = 2.0;
            for l in Length::ALL {
                let (least, most) = l.words();
                if choice_row(ui, l.name(), &format!("{least} to {most} words"), usual && l == now).clicked() {
                    (self.settings.length, self.settings.instructions) = (l, None);
                    self.save_settings();
                    ui.close();
                }
            }
            ui.separator();
            for (name, note) in &others {
                if choice_row(ui, name, note, !usual && self.settings.instructions.as_ref() == Some(name)).clicked() {
                    self.settings.instructions = Some(name.clone());
                    self.save_settings();
                    ui.close();
                }
            }
            ui.separator();
            if choice_row(ui, "Write your own…", "", false).clicked() {
                (self.show_settings, self.page) = (true, Page::Task);
                ui.close();
            }
        });
    }

    fn size_menu(&mut self, button: &egui::Response) {
        if std::mem::take(&mut self.show_sizes) {
            egui::Popup::open_id(&button.ctx, egui::Popup::default_response_id(button));
        }
        egui::Popup::menu(button)
            .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
            .align(egui::RectAlign::BOTTOM_START)
            .gap(8.0)
            .show(|ui| {
                ui.set_width(380.0);
                let shape = sizes::shape_of(self.size).filter(|_| self.custom.is_none());
                ui.label(theme::muted("Shape"));
                for (row, shapes) in sizes::SHAPES.chunks(3).enumerate() {
                    ui.columns(3, |cols| {
                        for (i, (ui, &s)) in cols.iter_mut().zip(shapes).enumerate() {
                            let i = row * 3 + i;
                            if shape_chip(ui, s, shape == Some(i)).clicked() && shape != Some(i) {
                                // As large as before.
                                let far = |s: &Size| (s.megapixels() / self.size.megapixels()).ln().abs();
                                let sizes = sizes::of_shape(s).map(|s| sizes::within(s, self.longest()));
                                self.size = *sizes.iter().min_by(|a, b| far(a).total_cmp(&far(b))).expect("five");
                                self.custom = None;
                                self.settings.size = Some((self.size.w, self.size.h));
                                self.save_settings();
                            }
                        }
                    });
                }
                if let (None, true, Some(r)) = (shape, self.edits(), self.references.first()) {
                    let source = r.size;
                    ui.add_space(6.0);
                    // The shape of the picture that is edited.
                    for pixels in [1.0, 1.5, 2.0, 3.0, 4.0].map(|m| (m * EDITED as f32) as u32) {
                        let (w, h) = sizes::with_shape(source.w, source.h, pixels);
                        let s = sizes::custom(w, h);
                        if size_row(ui, s, s == self.size).clicked() {
                            self.size = s;
                            self.custom = None;
                            self.settings.size = Some((s.w, s.h));
                            self.save_settings();
                            ui.close();
                        }
                    }
                }
                if let Some(i) = shape {
                    ui.add_space(6.0);
                    ui.label(theme::muted("Size, small is fastest"));
                    let longest = self.longest();
                    for s in sizes::of_shape(sizes::SHAPES[i]).into_iter().filter(|s| s.w.max(s.h) <= longest) {
                        if size_row(ui, s, s == self.size).clicked() {
                            self.size = s;
                            self.settings.size = Some((s.w, s.h));
                            self.save_settings();
                            ui.close();
                        }
                    }
                }
                ui.separator();
                ui.horizontal(|ui| {
                    ui.label("Custom");
                    let (mut w, mut h) = self.custom.unwrap_or((self.size.w, self.size.h));
                    // Menus draw their buttons without a background; these two are fields.
                    ui.visuals_mut().widgets.inactive.weak_bg_fill = theme::RAISED;
                    ui.visuals_mut().widgets.inactive.bg_stroke = Stroke::new(1.0, Color32::from_rgb(0x6a, 0x6a, 0x68));
                    let field = |v| egui::DragValue::new(v).range(sizes::MIN_SIDE..=self.longest()).speed(4.0);
                    let a = ui.add_sized([72.0, 30.0], field(&mut w)).on_hover_text("Width");
                    ui.label("×");
                    let b = ui.add_sized([72.0, 30.0], field(&mut h)).on_hover_text("Height");
                    if a.changed() || b.changed() {
                        self.custom = Some((w, h));
                    }
                    if let Some((w, h)) = self.custom {
                        self.size = sizes::within(sizes::custom(w, h), self.longest());
                        if self.size != (Size { w, h }) {
                            ui.label(theme::muted(format!("Makes {} × {}", self.size.w, self.size.h)));
                        }
                        let now = Some((self.size.w, self.size.h));
                        if self.settings.size != now {
                            self.settings.size = now;
                            if settled(&a) || settled(&b) {
                                self.save_settings();
                            }
                        }
                    }
                });
            });
    }

    /// Every picture, newest first. A click shows it large.
    fn gallery(&mut self, ui: &mut egui::Ui) {
        const GAP: f32 = 8.0;
        let working = !matches!(self.stage, Stage::Idle);
        let count = self.gallery.pictures.len();
        ui.horizontal(|ui| {
            ui.label(RichText::new("GALLERY").font(theme::black(20.0)));
            ui.label(theme::muted(match count {
                0 => "No images yet".into(),
                1 => "1 image".into(),
                n => format!("{n} images"),
            }));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if action(ui, &icons::FOLDER, "Open folder", true).on_hover_text("Where every image you made is saved").clicked() {
                    self.notice = open_folder(&store::pictures()).err();
                }
            });
        });
        ui.add_space(8.0);
        ui.spacing_mut().item_spacing = Vec2::splat(GAP);
        // Room for the scroll bar and for the line around a picture.
        let width = ui.available_width() - 16.0;
        let columns = ((width + GAP) / (190.0 + GAP)).floor().max(1.0);
        let side = ((width + GAP) / columns - GAP).floor();
        let columns = columns as usize;
        let (mut away, mut reuse, mut play, mut about) = (None, None, None, None);
        let mut layer = None;
        egui::ScrollArea::vertical().auto_shrink(false).show_rows(ui, side, count.div_ceil(columns), |ui, rows| {
            for row in rows {
                ui.horizontal(|ui| {
                    ui.add_space(3.0);
                    for i in row * columns..((row + 1) * columns).min(count) {
                        self.gallery.want_small(i);
                        let p = &self.gallery.pictures[i];
                        let (rect, r) = ui.allocate_exact_size(Vec2::splat(side), if working { Sense::hover() } else { Sense::click() });
                        match p.small.as_ref().or(p.full.as_ref()) {
                            Some(t) => egui::Image::from_texture(t).paint_at(ui, rect),
                            None => {
                                ui.painter().rect_filled(rect, 0.0, theme::PANEL);
                                if p.broken {
                                    ui.painter().text(rect.center(), Align2::CENTER_CENTER, "Can't be read", FontId::proportional(13.5), theme::MUTED);
                                }
                            }
                        }
                        // A clip plays again here when it is clicked, also one saved earlier.
                        if p.file.as_ref().is_some_and(|f| self.videos.contains_key(f) || video::has_file(f)) {
                            let badge = Rect::from_min_size(rect.min + Vec2::splat(8.0), Vec2::splat(22.0));
                            ui.painter().rect_filled(badge, 0.0, theme::CANVAS);
                            let c = badge.center();
                            ui.painter().add(egui::Shape::convex_polygon(
                                vec![c + Vec2::new(-4.0, -6.0), c + Vec2::new(-4.0, 6.0), c + Vec2::new(6.0, 0.0)],
                                theme::YELLOW,
                                Stroke::NONE,
                            ));
                        }
                        if r.hovered() || r.has_focus() {
                            ui.painter().rect_stroke(rect, 0.0, Stroke::new(3.0, theme::YELLOW), StrokeKind::Inside);
                        }
                        // On top of the picture, only while the pointer is there.
                        if !working && ui.rect_contains_pointer(rect) {
                            let words = !p.prompt.is_empty();
                            let wide = if words { 98.0 } else { 66.0 };
                            let corner = Rect::from_min_max(rect.max - Vec2::new(wide + 6.0, 40.0), rect.max - Vec2::splat(6.0));
                            ui.painter().rect_filled(corner, 0.0, theme::CANVAS);
                            let mut ui = ui.new_child(UiBuilder::new().max_rect(corner.shrink(2.0)).layout(Layout::left_to_right(Align::Center)));
                            ui.spacing_mut().item_spacing.x = 2.0;
                            if icon_button(&mut ui, INFO, &icons::INFO).clicked() {
                                about = Some(i);
                            }
                            if words {
                                copy_button(&mut ui, "Copy the prompt", &p.prompt);
                            }
                            if icon_button(&mut ui, DELETE, &icons::TRASH).clicked() {
                                away = Some(i);
                            }
                        }
                        let broken = p.broken;
                        let r = if p.prompt.is_empty() { r } else { r.on_hover_text(&p.prompt) };
                        r.context_menu(|ui| {
                            ui.set_width(170.0);
                            if use_prompt(ui, &p.prompt) {
                                reuse = Some(i);
                            }
                            if self.card_of(i).is_some() && play_again(ui) {
                                play = Some(i);
                            }
                            if ui.button("Add to the scene").on_hover_text("As a layer in Studio").clicked() {
                                layer = p.file.clone();
                            }
                            if ui.button("Delete").on_hover_text(DELETE).clicked() {
                                away = Some(i);
                            }
                        });
                        if r.clicked() && !broken && self.settings.studio && p.file.is_some() {
                            layer = p.file.clone();
                        } else if r.clicked() && !broken {
                            self.gallery.show(i);
                            self.gallery.open = false;
                            if !self.gallery.pictures[i].file.as_ref().is_some_and(|f| self.videos.contains_key(f)) {
                                self.video = None;
                            }
                        }
                    }
                });
            }
        });
        if let Some(i) = away {
            self.notice = self.throw_away_picture(i);
        } else if let Some(file) = layer {
            (self.settings.studio, self.gallery.open) = (true, false);
            self.studio.add_files(ui.ctx(), vec![file]);
        } else if let Some(i) = reuse {
            self.reuse_prompt(i);
        } else if let Some(i) = play {
            self.bring_back(&ui.ctx().clone(), i);
        } else if let Some(i) = about {
            self.tell_about(i);
        }
    }

    fn picture(&mut self, ui: &mut egui::Ui) {
        // The line below it.
        const LINE: f32 = 52.0;
        let mut area = ui.max_rect();
        if !self.gallery.open && self.batch.is_there() {
            self.batch_strip(ui, area);
            area.max.y -= batch::HEIGHT;
        }
        area.max.y -= LINE;
        let held = self.batch.held(&self.gallery).filter(|_| !matches!(self.stage, Stage::Idle));
        match (&self.stage, self.gallery.shown) {
            _ if self.gallery.open => self.gallery(ui),
            _ if held.is_some() => {
                let i = held.expect("asked above");
                self.gallery.want_full(i);
                let picture = &self.gallery.pictures[i];
                let Some(texture) = picture.full.as_ref().or(picture.small.as_ref()) else {
                    ui.centered_and_justified(|ui| ui.spinner());
                    return;
                };
                let shape = picture.size.map_or(texture.resolution_vec2(), |s| Vec2::new(s.w as f32, s.h as f32));
                let rect = fit(shape, area);
                egui::Image::from_texture(texture).paint_at(ui, rect);
                let row = Rect::from_min_size(rect.left_bottom() + Vec2::new(0.0, 10.0), Vec2::new(area.right() - rect.left(), 36.0));
                ui.painter().with_clip_rect(row).text(row.left_center(), Align2::LEFT_CENTER, self.batch.about_held(), FontId::proportional(14.5), theme::TEXT);
            }
            (Stage::Idle | Stage::Writing, _) if self.shown_video() => self.video_area(ui, area),
            (Stage::Idle | Stage::Writing, None) => self.first_time(ui),
            (Stage::Working(_) | Stage::Loading(..) | Stage::Upscaling(_), _) => {
                let larger = matches!(self.stage, Stage::Upscaling(_) | Stage::Loading("the upscaler", _));
                let old = self.gallery.shown.filter(|_| larger).and_then(|i| self.gallery.pictures[i].full.as_ref());
                let texture = self.preview.as_ref().or(old);
                let size = self.making().0;
                let shape = texture.map_or(Vec2::new(size.w as f32, size.h as f32), |t| t.resolution_vec2());
                let rect = fit(shape, area);
                let p = ui.painter();
                match texture {
                    Some(t) => egui::Image::from_texture(t).paint_at(ui, rect),
                    None => {
                        p.rect_filled(rect, 0.0, Color32::from_black_alpha(150));
                        theme::brackets(p, rect.shrink(1.0), theme::MUTED);
                    }
                }
                self.paint_count(p, rect);
                let below = match (&self.stage, self.pace) {
                    (Stage::Loading("the frames", _), _) => "Decoding the frames".into(),
                    (Stage::Loading(..), _) => "Only when a model is used for the first time".into(),
                    (Stage::Working(Progress::Step(_)), Some((_, left))) if left >= 1.0 => format!("About {left:.0} seconds left"),
                    _ => String::new(),
                };
                let mut under = rect.left_bottom() + Vec2::new(0.0, 28.0);
                if matches!(self.stage, Stage::Loading(..)) && !self.settings.serious {
                    let line = quips::at(self.quip, ui.input(|i| i.time));
                    p.text(under - Vec2::new(0.0, 8.0), Align2::LEFT_CENTER, line, FontId::proportional(16.0), theme::YELLOW);
                    under.y += 14.0;
                }
                p.text(under, Align2::LEFT_CENTER, below, FontId::proportional(14.5), theme::TEXT);
            }
            (Stage::Idle | Stage::Writing, Some(i)) => {
                if let Some(clip) = self.gallery.pictures[i].file.as_ref().and_then(|f| self.videos.get(f).cloned()) {
                    let png = self.gallery.pictures[i].file.clone();
                    let player = self.clip_player(png.clone(), png.map(|p| p.with_extension("mp4")), clip);
                    self.video = Some(player);
                    self.video_area(ui, area);
                    return;
                }
                if let Some(png) = self.gallery.pictures[i].file.clone().filter(|f| video::has_file(f)) {
                    // A clip saved earlier: read it back from the video file beside its picture.
                    if let Some(clip) = self.take_saved_clip(ui.ctx(), &png) {
                        let player = self.clip_player(Some(png.clone()), Some(png.with_extension("mp4")), clip);
                        self.video = Some(player);
                        self.video_area(ui, area);
                        return;
                    }
                    if self.video_load.as_ref().is_some_and(|(path, _)| *path == png) {
                        // On its way: the first frame stands there meanwhile.
                        self.video = None;
                        self.gallery.want_full(i);
                        let texture = self.gallery.pictures[i].full.clone();
                        let size = self.gallery.pictures[i].size;
                        let rect = match &texture {
                            Some(t) => fit(t.resolution_vec2(), area),
                            None => fit(size.map_or(Vec2::new(16.0, 9.0), |s| Vec2::new(s.w as f32, s.h as f32)), area),
                        };
                        match &texture {
                            Some(t) => egui::Image::from_texture(t).paint_at(ui, rect),
                            None => {
                                ui.painter().rect_filled(rect, 0.0, Color32::from_black_alpha(150));
                            }
                        }
                        ui.painter().text(rect.center(), Align2::CENTER_CENTER, "Loading the clip…", FontId::proportional(16.0), theme::YELLOW);
                        ui.ctx().request_repaint_after(std::time::Duration::from_millis(100));
                        return;
                    }
                }
                self.video = None;
                self.gallery.want_full(i);
                let (mut save, mut copy, mut again, mut play, mut reuse, mut refer, mut part, mut join, mut about, mut away, mut larger, mut close) = (false, false, false, false, false, false, false, false, false, false, None, false);
                let how = self.upscale_by(self.times()).filter(|_| matches!(self.stage, Stage::Idle));
                let picture = &self.gallery.pictures[i];
                let Some(texture) = &picture.full else {
                    ui.centered_and_justified(|ui| if picture.broken { ui.label("This image can't be read.") } else { ui.spinner() });
                    return;
                };
                let rect = fit(texture.resolution_vec2(), area);
                egui::Image::from_texture(texture).paint_at(ui, rect);
                let whole = ui.interact(rect, ui.scope_id().with("picture"), Sense::click());
                let mut view = whole.double_clicked();
                whole.context_menu(|ui| {
                    ui.set_width(200.0);
                    save |= ui.button("Save as…").clicked();
                    copy |= ui.button("Copy").clicked();
                    again |= ui.button("Try again").on_hover_text("The same prompt, a new image").clicked();
                    play |= self.card_of(i).is_some() && play_again(ui);
                    reuse |= use_prompt(ui, &picture.prompt);
                    refer |= picture.file.is_some() && ui.button("Use as reference").on_hover_text(match self.with_picture() {
                        With::Edit => "Changes this image as your next prompt says",
                        With::Remix => "Starts the next image from this one",
                        With::Describe => "Writes your next prompt from this image",
                    }).clicked();
                    if self.can_edit() && picture.file.is_some() {
                        part |= ui.button("Change a part…").on_hover_text("Paint over what should change. The rest stays as it is.").clicked();
                    }
                    if self.edits() && self.references.len() < self.family().most_pictures() && picture.file.is_some() {
                        let name = name_of(self.references.len() + 1);
                        join |= ui.button(format!("Add as image {}", self.references.len() + 1)).on_hover_text(format!("Goes with the images that are edited, as {name}")).clicked();
                    }
                    if let Some(how) = how.filter(|_| picture.file.is_some()) {
                        if ui.button(format!("Upscale {}×", how.times)).on_hover_text("With the choices under Upscale in the sidebar").clicked() {
                            larger = Some(how);
                        }
                    }
                    away |= ui.button("Delete").on_hover_text(DELETE).clicked();
                });
                // A narrow picture has a wider line.
                let width = rect.width().max(400.0).min(area.width());
                // Not `clamp`: that ends the app when rounding puts the two edges the wrong way around.
                let left = (rect.center().x - width / 2.0).min(area.right() - width).max(area.left());
                let row = Rect::from_min_size(Pos2::new(left, rect.bottom() + 10.0), Vec2::new(width, 36.0));
                ui.scope_builder(UiBuilder::new().max_rect(row).layout(Layout::left_to_right(Align::Center)), |ui| {
                    let size = picture.size.map_or(String::new(), |s| format!("{} × {}", s.w, s.h));
                    if let Some(seed) = picture.seed {
                        let sign = seed_label(ui, seed);
                        let mut about = format!("{size}. The same seed always has the same sign.\nClick to copy the seed.");
                        if let Some(f) = &picture.file {
                            about += &format!("\nSaved as {}", f.display());
                        }
                        if sign.on_hover_text(about).clicked() {
                            ui.ctx().copy_text(seed.to_string());
                        }
                    } else {
                        ui.label(size);
                    }
                    if let Some(took) = picture.took {
                        let text = if took < 100 { format!("{took} s") } else { format!("{}:{:02} min", took / 60, took % 60) };
                        let what = if self.video() { "video" } else { "image" };
                        ui.label(theme::muted(text)).on_hover_text(format!("How long this {what} took, from Generate until it was there. The first one with a model also waits until that is loaded"));
                    }
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let mut others = |ui: &mut egui::Ui| {
                            ui.spacing_mut().item_spacing.x = 4.0;
                            away |= icon_button(ui, DELETE, &icons::TRASH).clicked();
                            close |= icon_button(ui, CLOSE_PREVIEW, &icons::CLOSE).clicked();
                            if !picture.prompt.is_empty() {
                                copy_button(ui, "Copy the prompt", &picture.prompt);
                            }
                            about |= picture.file.is_some() && icon_button(ui, INFO, &icons::INFO).clicked();
                        };
                        // Two of them with words need this much, beside the seed.
                        if width < 500.0 {
                            ui.spacing_mut().item_spacing.x = 4.0;
                            save |= icon_button(ui, "Save as", &icons::SAVE).clicked();
                            view |= icon_button(ui, "Preview", &icons::PREVIEW).clicked();
                            return others(ui);
                        }
                        ui.spacing_mut().item_spacing.x = 20.0;
                        save |= action(ui, &icons::SAVE, "Save as", true).clicked();
                        view |= action(ui, &icons::PREVIEW, "Preview", true).on_hover_text("Large, with zoom. Double-clicking the image does the same.").clicked();
                        others(ui);
                    });
                });
                #[cfg(debug_assertions)]
                {
                    view |= std::env::var("APP_DEMO").is_ok_and(|m| m == "view");
                }
                if let (true, Some(size), Stage::Idle) = (view, picture.size, &self.stage) {
                    self.viewer = Some(Viewer::new(ui.ctx(), size, texture.clone(), picture.file.clone(), picture.before.clone()));
                    return;
                }
                if let (Some(how), Some(file)) = (larger, picture.file.clone()) {
                    self.notice = None;
                    self.stage = Stage::Upscaling(0.0);
                    self.worker.start_job(Job::Upscale { picture: file, how, backend: self.settings.backend, attention_mode: self.settings.attention_mode });
                    return;
                }
                if close {
                    self.close_preview();
                    return;
                }
                if away {
                    self.notice = self.throw_away_picture(i);
                    return;
                }
                if save || copy {
                    self.notice = self.take_out(ui.ctx(), i, copy).err();
                }
                if let (true, Some(file)) = (refer || part, self.gallery.pictures[i].file.clone()) {
                    // A remix needs the whole description, which is often there already.
                    if !self.settings.remix {
                        self.prompt.clear();
                        self.idea = None;
                    }
                    if part && !self.edits_or_remixes() {
                        self.settings.only_describe = false;
                        self.settings.remix = !self.can_edit();
                    }
                    self.refer_to(&ui.ctx().clone(), file);
                    if part {
                        self.paint(&ui.ctx().clone());
                    }
                    return;
                }
                if let (true, Some(file)) = (join, self.gallery.pictures[i].file.clone()) {
                    self.add_references(&ui.ctx().clone(), vec![file]);
                    return;
                }
                if about {
                    self.tell_about(i);
                    return;
                }
                if reuse {
                    self.reuse_prompt(i);
                }
                if play {
                    self.bring_back(&ui.ctx().clone(), i);
                    return;
                }
                if again {
                    self.reuse_prompt(i);
                    let picture = &self.gallery.pictures[i];
                    // Not when a VAE doubled it: the model cannot make that size.
                    if let Some(size) = picture.size.filter(|s| sizes::custom(s.w, s.h) == *s) {
                        self.size = size;
                        self.custom = None;
                    }
                    (self.keep_seed, self.drawn) = (false, None);
                    self.batch.begin(1);
                    self.generate();
                }
            }
        }
    }

    fn batch_strip(&mut self, ui: &mut egui::Ui, area: Rect) {
        let part = self.done();
        match self.batch.show(ui, area, &mut self.gallery, part) {
            Some(batch::Act::Watch) => self.gallery.show(0),
            Some(batch::Act::Show(i)) => self.gallery.show(i),
            Some(batch::Act::Keep(i)) => {
                let Some(kept) = self.gallery.pictures[i].file.clone() else { return };
                for file in self.batch.others(&kept) {
                    let Some(i) = self.gallery.place_of(&file) else { continue };
                    if let Some(e) = self.throw_away_picture(i) {
                        self.notice = Some(e);
                        break;
                    }
                }
                if let Some(i) = self.gallery.place_of(&kept) {
                    self.gallery.show(i);
                }
            }
            None => {}
        }
    }

    fn tell_about(&mut self, i: usize) {
        let p = &self.gallery.pictures[i];
        self.info = p.file.as_ref().map(|f| Info::new(f, p.size));
    }

    /// Puts a picture's prompt in the box, as it was and not to be enhanced once more.
    fn reuse_prompt(&mut self, i: usize) {
        self.settings.studio = false;
        self.prompt = self.gallery.pictures[i].prompt.clone();
        self.idea = None;
        self.enhanced = Some(self.prompt.clone());
        self.settings.hide_prompt = false;
        self.gallery.open = false;
    }

    /// The costume and the style of an image, unless its cards are still being used.
    fn card_of(&self, i: usize) -> Option<Card> {
        let recipe = self.gallery.pictures[i].recipe.as_ref().filter(|_| self.gambit.played().is_none())?;
        Card::of(recipe, |id| self.library.called(id))
    }

    /// The look of an image for the next ones. What happens in them is up to the user.
    fn bring_back(&mut self, ctx: &egui::Context, i: usize) {
        let Some(card) = self.card_of(i) else { return };
        self.settings.studio = false;
        // A whole prompt from an image already has a costume and a style in it.
        let whole = self.enhanced.as_ref() == Some(&self.prompt) && self.idea.is_none();
        self.forget_enhanced();
        let picture = &self.gallery.pictures[i];
        if whole || self.prompt.trim().is_empty() {
            self.prompt = picture.recipe.as_ref().map(|r| r.words.clone()).unwrap_or_default();
        }
        // One that was just made isn't in the grid yet.
        let small = picture.small.clone().or_else(|| gallery::small(ctx, picture.file.as_ref()?));
        let card = card.with(small);
        self.gambit.bring_back(card, &self.library.styles, &self.lists);
        self.gallery.open = false;
        self.settings.hide_prompt = false;
        self.settings.zen = true;
        // Someone described comes back too, dressed the same. Otherwise the card decides it all.
        let recipe = self.gallery.pictures[i].recipe.as_ref();
        if let Some(person) = recipe.and_then(|r| r.person.clone()) {
            let outfit = recipe.and_then(|r| r.outfit.as_ref()).map(Outfit::kept);
            self.character.bring_back(&mut self.settings.character, person, outfit);
            self.gambit.set_aside(false);
        } else {
            self.gambit.set_aside(true);
        }
        self.save_settings();
    }

    /// Copies a picture to the clipboard, or to a file of the user's choice.
    fn take_out(&self, ctx: &egui::Context, i: usize, clipboard: bool) -> Result<(), String> {
        let from = self.gallery.pictures[i].file.as_ref().ok_or("This image has no file, because saving it failed.")?;
        if clipboard {
            let img = image::open(from).map_err(|e| format!("The image could not be read: {e}"))?.to_rgb8();
            ctx.copy_image(egui::ColorImage::from_rgb([img.width() as usize, img.height() as usize], img.as_raw()));
            return Ok(());
        }
        let name = from.file_name().unwrap_or_default().to_string_lossy();
        let Some(to) = rfd::FileDialog::new().set_file_name(name).add_filter("Image", &["png"]).save_file() else { return Ok(()) };
        std::fs::copy(from, to).map(drop).map_err(|e| format!("The image could not be saved there: {e}"))
    }

    fn first_time(&mut self, ui: &mut egui::Ui) {
        let area = ui.max_rect();
        theme::brackets(ui.painter(), area.with_max_y(area.bottom() - 52.0), theme::LINE);
        let middle = area.center().y - 26.0;
        ui.scope_builder(UiBuilder::new().max_rect(Rect::from_x_y_ranges(area.shrink(20.0).x_range(), middle - 90.0..=area.bottom())), |ui| {
            ui.vertical_centered(|ui| {
                ui.label(RichText::new("What would you like to see?").font(theme::michroma(17.0)));
                ui.add_space(2.0);
                ui.label(theme::muted("Describe it below, or start from one of these."));
                ui.add_space(14.0);
                for (name, prompt) in if self.video() { VIDEO_IDEAS } else { IDEAS } {
                    if ui.add(egui::Button::new(name).min_size(Vec2::new(280.0, 38.0))).clicked() {
                        self.prompt = prompt.into();
                        self.settings.hide_prompt = false;
                    }
                }
            });
        });
    }
}

/// The room that the news of an update takes above the lists in Settings.
pub const ABOVE: &str = "room above the lists";

/// For a list in the settings: what a small window has left beside the rest of the page.
pub fn list_height(ui: &egui::Ui) -> f32 {
    ui.ctx().content_rect().height() - 260.0 - ui.data(|d| d.get_temp::<f32>(egui::Id::unique(ABOVE))).unwrap_or(0.0)
}

/// A yellow pixel icon to click, without a frame. It turns white under the pointer, where its
/// name also appears.
pub fn icon_button(ui: &mut egui::Ui, hint: &str, icon: &Icon) -> egui::Response {
    let (rect, button) = ui.allocate_exact_size(Vec2::splat(30.0), Sense::click());
    button.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, ui.is_enabled(), hint));
    theme::icon(ui.painter(), icon, rect.center(), theme::ICON, if pointed(&button) { theme::TEXT } else { theme::YELLOW });
    button.on_hover_text(hint)
}

/// A bar to drag along, in the pixel style of the icons: a line, its yellow part, and a square
/// handle. Returns the share it is set to when the pointer is on it.
fn bar(ui: &mut egui::Ui, width: f32, share: f32, hint: &str, enabled: bool) -> Option<f32> {
    let sense = if enabled { Sense::click_and_drag() } else { Sense::hover() };
    let (rect, response) = ui.allocate_exact_size(Vec2::new(width, 30.0), sense);
    let line = Rect::from_center_size(rect.center(), Vec2::new(width, 4.0));
    let x = line.left() + line.width() * share.clamp(0.0, 1.0);
    let ink = if !enabled { theme::MUTED } else if pointed(&response) { theme::TEXT } else { theme::YELLOW };
    let painter = ui.painter();
    painter.rect_filled(line, 0.0, theme::MUTED);
    painter.rect_filled(Rect::from_min_max(line.left_top(), Pos2::new(x, line.bottom())), 0.0, ink);
    painter.rect_filled(Rect::from_center_size(Pos2::new(x, rect.center().y), Vec2::new(8.0, 16.0)), 0.0, ink);
    let moved = if enabled && response.is_pointer_button_down_on() {
        ui.input(|i| i.pointer.interact_pos()).map(|pos| ((pos.x - line.left()) / line.width()).clamp(0.0, 1.0))
    } else {
        None
    };
    response.on_hover_text(hint);
    moved
}

/// The pencil beside a LoRA, yellow all over while its trigger field is open.
fn trigger_button(ui: &mut egui::Ui, hint: &str, on: bool) -> egui::Response {
    let (rect, button) = ui.allocate_exact_size(Vec2::splat(30.0), Sense::click());
    button.widget_info(|| egui::WidgetInfo::selected(egui::Role::Button, ui.is_enabled(), on, hint));
    if on {
        ui.painter().rect_filled(rect.shrink(1.0), 0.0, theme::YELLOW);
    }
    let ink = if on { theme::INK } else if pointed(&button) { theme::TEXT } else { theme::YELLOW };
    theme::icon(ui.painter(), &icons::PENCIL, rect.center(), theme::ICON, ink);
    button.on_hover_text(hint)
}

/// A trigger word cleaned up for the prompt: no space at the ends, single spaces inside.
fn tidy_trigger(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// The words of a LoRA one by one. Commas are between them.
fn each_trigger(text: &str) -> Vec<String> {
    let mut all: Vec<String> = Vec::new();
    for word in text.split([',', ';', '\n']).map(tidy_trigger).filter(|w| !w.is_empty()) {
        if !all.iter().any(|w| w.eq_ignore_ascii_case(&word)) {
            all.push(word);
        }
    }
    all
}

/// Whether `words` already has `phrase` in it as whole words, ignoring case.
fn mentions(words: &str, phrase: &str) -> bool {
    let phrase = phrase.trim().to_lowercase();
    if phrase.is_empty() {
        return true;
    }
    let words = words.to_lowercase();
    let word_char = |c: char| c.is_alphanumeric() || c == '_';
    words.match_indices(&phrase).any(|(at, hit)| {
        let before = words[..at].chars().next_back();
        let after = words[at + hit.len()..].chars().next();
        !before.is_some_and(word_char) && !after.is_some_and(word_char)
    })
}

/// `prompt` with the trigger words that are not in it yet at the end, without repeats.
fn append_triggers(prompt: &str, triggers: &[String]) -> String {
    let mut seen: Vec<String> = Vec::new();
    let mut missing: Vec<&str> = Vec::new();
    for trigger in triggers {
        let word = trigger.trim();
        if word.is_empty() || mentions(prompt, word) || seen.iter().any(|w| w.eq_ignore_ascii_case(word)) {
            continue;
        }
        seen.push(word.to_lowercase());
        missing.push(word);
    }
    if missing.is_empty() {
        return prompt.to_string();
    }
    let prompt = prompt.trim_end();
    if prompt.is_empty() {
        missing.join(", ")
    } else {
        format!("{prompt}, {}", missing.join(", "))
    }
}

/// A trigger word in the prompt's pill, with its size and the LoRA it belongs to.
struct TriggerPill {
    trigger: Trigger,
    galley: std::sync::Arc<egui::Galley>,
    width: f32,
}

/// Puts the trigger pills in rows no wider than `width`. The text is made smaller only when
/// it is the only thing in the row and too long for it.
fn pack_pills(ui: &egui::Ui, triggers: &[Trigger], width: f32) -> Vec<Vec<TriggerPill>> {
    const PAD: f32 = 10.0;
    let font = FontId::proportional(13.0);
    let most = (width - 2.0 * PAD).max(12.0);
    let (mut rows, mut row) = (Vec::new(), Vec::new());
    let mut x = 0.0;
    for trigger in triggers {
        let (word, ink) = (&trigger.word, if trigger.on { theme::YELLOW } else { theme::MUTED });
        let mut shown = word.clone();
        let mut galley = ui.painter().layout_no_wrap(shown.clone(), font.clone(), ink);
        if galley.size().x > most {
            let letters: Vec<char> = word.chars().collect();
            for kept in (1..letters.len()).rev() {
                shown = letters[..kept].iter().copied().chain(std::iter::once('…')).collect();
                galley = ui.painter().layout_no_wrap(shown.clone(), font.clone(), ink);
                if galley.size().x <= most {
                    break;
                }
            }
        }
        let w = (galley.size().x + 2.0 * PAD).min(width.max(1.0));
        if !row.is_empty() && x + PILL_GAP + w > width {
            rows.push(std::mem::take(&mut row));
            x = 0.0;
        }
        x += if row.is_empty() { 0.0 } else { PILL_GAP } + w;
        row.push(TriggerPill { trigger: trigger.clone(), galley, width: w });
    }
    if !row.is_empty() {
        rows.push(row);
    }
    rows
}

/// Draws the trigger pills at the top of the prompt. Returns the one that was clicked.
fn paint_pills(ui: &mut egui::Ui, top_left: Pos2, rows: &[Vec<TriggerPill>]) -> Option<Trigger> {
    let mut switched = None;
    let mut y = top_left.y;
    for (row, pills) in rows.iter().enumerate() {
        let mut x = top_left.x;
        for (column, pill) in pills.iter().enumerate() {
            let rect = Rect::from_min_size(Pos2::new(x, y), Vec2::new(pill.width, PILL));
            let id = ui.scope_id().with(("trigger-pill", row, column, &pill.trigger.word));
            let t = &pill.trigger;
            let hint = match t.on {
                true if t.is_name() => "The name of your RefMod goes to the start of your prompt, or where you type it. Click to leave it out".into(),
                false if t.is_name() => "The name of your RefMod is left out, so somebody else can appear. Click to add it".into(),
                true => format!("Goes to the end of your prompt, for the LoRA {}. Click to leave it out", models::name(&t.lora)),
                false => format!("Left out of your prompt. Click to add it, for the LoRA {}", models::name(&t.lora)),
            };
            let r = ui.interact(rect, id, Sense::click()).on_hover_text(hint);
            r.widget_info(|| egui::WidgetInfo::selected(egui::Role::CheckBox, true, t.on, &t.word));
            if r.clicked() {
                switched = Some(t.clone());
            }
            let hovered = pointed(&r);
            let fill = if hovered { theme::HOVER } else if t.on { theme::RAISED } else { theme::CANVAS };
            let edge = Stroke::new(1.0, if hovered { theme::YELLOW } else { theme::LINE });
            let paint = ui.painter();
            paint.rect(rect, 0.0, fill, edge, StrokeKind::Inside);
            paint.galley(Pos2::new(x + 10.0, y + (PILL - pill.galley.size().y) / 2.0), pill.galley.clone(), if t.on { theme::YELLOW } else { theme::MUTED });
            x += pill.width + PILL_GAP;
        }
        y += PILL + PILL_GAP;
    }
    switched
}

/// Like `icon_button`, yellow all over while it is on.
fn toggle(ui: &mut egui::Ui, hint: &str, icon: &Icon, on: bool) -> egui::Response {
    let (rect, button) = ui.allocate_exact_size(Vec2::splat(30.0), Sense::click());
    button.widget_info(|| egui::WidgetInfo::selected(egui::Role::CheckBox, ui.is_enabled(), on, "Random style"));
    if on {
        ui.painter().rect_filled(rect.shrink(1.0), 0.0, theme::YELLOW);
    }
    let ink = if on { theme::INK } else if pointed(&button) { theme::TEXT } else { theme::YELLOW };
    theme::icon(ui.painter(), icon, rect.center(), theme::ICON, ink);
    button.on_hover_text(hint)
}

/// Shows a tick for a moment, because nothing else tells that it worked.
pub fn copy_button(ui: &mut egui::Ui, hint: &str, text: &str) {
    const SHOWN: f64 = 1.2;
    let (id, now) = (egui::Id::unique(("copied", text)), ui.input(|i| i.time));
    let left = ui.data(|d| d.get_temp::<f64>(id)).map_or(0.0, |then| then + SHOWN - now);
    let icon = if left > 0.0 { &icons::CHECK } else { &icons::COPY };
    if left > 0.0 {
        ui.ctx().request_repaint_after_secs(left as f32);
    }
    if icon_button(ui, hint, icon).clicked() {
        ui.ctx().copy_text(text.into());
        ui.data_mut(|d| d.insert_temp(id, now));
    }
}

/// Puts the keyboard into the prompt with all of it chosen, so that what comes next takes its place.
fn select_all(ctx: &egui::Context, prompt: &str) {
    let id = egui::Id::unique(PROMPT);
    let mut state = egui::TextEdit::load_state(ctx, id).unwrap_or_default();
    let at = |n| egui::text::CCursor::new(n);
    state.cursor.set_char_range(Some(egui::text::CCursorRange::two(at(0), at(prompt.chars().count()))));
    state.store(ctx, id);
    ctx.memory_mut(|m| m.request_focus(id));
}

/// Why there cannot be more than `most` pictures to edit.
fn too_many(most: usize) -> String {
    let other = if most < 10 { " Qwen Image 2.1 takes up to 10." } else { "" };
    format!("{most} images are the most that this model can use at once.{other}")
}

/// How the prompt calls a picture that is edited.
fn name_of(number: usize) -> String {
    format!("<image_{number}>")
}

/// The middle of a picture.
pub fn square(ui: &egui::Ui, texture: &egui::TextureHandle, area: Rect) {
    let shape = texture.resolution_vec2();
    let part = Vec2::splat(shape.min_elem()) / shape / 2.0;
    let middle = Rect::from_min_max((Vec2::splat(0.5) - part).to_pos2(), (Vec2::splat(0.5) + part).to_pos2());
    egui::Image::from_texture(texture).uv(middle).paint_at(ui, area);
}

/// Under the pointer, or with the keyboard on it.
fn pointed(r: &egui::Response) -> bool {
    r.enabled() && (r.hovered() || r.has_focus())
}

/// Words that can be clicked: white, and yellow when pointed at.
fn lit(r: &egui::Response) -> Color32 {
    if pointed(r) { theme::YELLOW } else { theme::TEXT }
}

/// An icon with a word, without a frame.
pub fn action(ui: &mut egui::Ui, icon: &Icon, name: &str, ready: bool) -> egui::Response {
    ui.add_enabled_ui(ready, |ui| {
        let text = ui.painter().layout_no_wrap(name.into(), FontId::proportional(14.5), theme::TEXT);
        let (rect, r) = ui.allocate_exact_size(Vec2::new(32.0 + text.size().x, 30.0), Sense::click());
        r.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, ready, name));
        let ink = lit(&r);
        theme::icon(ui.painter(), icon, rect.left_center() + Vec2::new(12.0, 0.0), theme::ICON, theme::YELLOW);
        ui.painter().galley_with_override_text_color(rect.left_center() + Vec2::new(32.0, -text.size().y / 2.0), text, ink);
        r
    })
    .inner
}

/// The sign and the number of a seed.
fn seed_label(ui: &mut egui::Ui, seed: u64) -> egui::Response {
    let text = ui.painter().layout_no_wrap(format!("Seed {seed}"), FontId::proportional(14.5), theme::TEXT);
    let (rect, r) = ui.allocate_exact_size(Vec2::new(42.0 + text.size().x, 30.0), Sense::click());
    r.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, format!("Seed {seed}")));
    let ink = lit(&r);
    theme::paint_seed(ui.painter(), seed, rect.left_center() + Vec2::new(14.0, 0.0), 28.0, theme::YELLOW);
    ui.painter().galley_with_override_text_color(rect.left_center() + Vec2::new(42.0, -text.size().y / 2.0), text, ink);
    r
}

/// A slider has a new value, and is not on its way to another one.
fn settled(slider: &egui::Response) -> bool {
    slider.drag_stopped() || (slider.changed() && !slider.dragged())
}

/// A choice with its name in front.
pub fn line(ui: &mut egui::Ui, name: &str, inside: impl FnOnce(&mut egui::Ui)) {
    ui.horizontal_top(|ui| {
        ui.spacing_mut().item_spacing.x = 0.0;
        let (rect, _) = ui.allocate_exact_size(Vec2::new(NAMES, 30.0), Sense::hover());
        ui.painter().text(rect.left_center(), Align2::LEFT_CENTER, name, FontId::proportional(14.5), theme::MUTED);
        ui.vertical(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(8.0, 2.0);
            inside(ui);
        });
    });
}

/// Two or more words next to each other, of which one is on. Returns another one after a click.
pub fn choices<T: Copy + PartialEq>(ui: &mut egui::Ui, now: T, all: &[(T, &str, &str)]) -> Option<T> {
    let least = (ui.available_width() / all.len() as f32).min(84.0);
    let mut picked = None;
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 0.0;
        for (value, name, hint) in all {
            let button = egui::Button::new(*name).selected(*value == now).min_size(Vec2::new(least, 28.0));
            if ui.add(button).on_hover_text(*hint).clicked() && *value != now {
                picked = Some(*value);
            }
        }
    });
    picked
}

/// The star in front of a file: yellow for a favourite.
fn star(ui: &mut egui::Ui, on: bool) -> egui::Response {
    let (area, r) = ui.allocate_exact_size(Vec2::splat(28.0), Sense::click());
    let ink = if on { theme::YELLOW } else if r.hovered() { theme::TEXT } else { theme::HOVER };
    theme::icon(ui.painter(), &icons::STAR, area.center(), theme::ICON, ink);
    r.widget_info(|| egui::WidgetInfo::selected(egui::Role::CheckBox, true, on, "Favourite"));
    r.on_hover_text(if on { "Take it off the top" } else { "Keep it on top" })
}

/// 32 bits are plenty, and ComfyUI's seed box takes them too.
/// `known`: a RefMod brings the person, so there are only words for the hair, the clothes and the
/// rest that is not their face.
fn mannequin_words(who: &Character, shape: &str, known: bool) -> String {
    // The lists only know adults.
    let child = shape == "a child";
    let mut who = who.person_only();
    if known {
        who = who.without_face();
        who.order.picks.remove("gender");
    }
    who.on = !child && (who.on || who.outfit.is_none()) && !(known && who.order.picks.is_empty());
    if (known || child) && !who.on && who.outfit.is_none() {
        return String::new();
    }
    // A child stays one, whatever it wears.
    let base = match shape {
        _ if child => shape,
        _ if known => "someone",
        _ if who.on => "",
        _ => shape,
    };
    let words = who.words(base, true, who.outfit.as_ref(), false);
    let words = words.strip_prefix("portrait of ").unwrap_or(&words);
    words.trim_start_matches("someone").trim_start_matches([',', ' ']).to_string()
}

/// What an order for Studio does.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Step {
    /// Puts the scene together.
    Scene,
    /// The light of the place falls on what was cut out of photos.
    Light,
    /// Somebody in it becomes who they are.
    Person,
    /// The finished scene gets a style.
    Style,
}

/// A style is made from the finished scene: the model looks at it, and starts out from it.
fn begin_from(order: &mut Order, scene: PathBuf) {
    if let Some((file, _)) = &mut order.over {
        file.clone_from(&scene);
    }
    order.edit = vec![scene];
}

/// Of the orders for Studio, those that give a finished image: each style, or else the last one.
fn finished_ones<T>(all: &mut VecDeque<(Step, T)>, change: impl Fn(&mut T)) {
    if all.iter().any(|(step, _)| *step == Step::Style) {
        all.iter_mut().filter(|(step, _)| *step == Step::Style).for_each(|(_, one)| change(one));
    } else if let Some((_, last)) = all.back_mut() {
        change(last);
    }
}

pub fn new_seed() -> u32 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(1, |d| (d.as_nanos() / 100) as u32)
}

/// The largest rectangle of this shape inside `area`, centred.
pub fn fit(shape: Vec2, area: Rect) -> Rect {
    let scale = (area.width() / shape.x).min(area.height() / shape.y);
    Rect::from_center_size(area.center(), shape * scale)
}

/// In the menu of a picture: puts its prompt in the box.
fn use_prompt(ui: &mut egui::Ui, prompt: &str) -> bool {
    !prompt.is_empty() && ui.button("Use prompt").on_hover_text("Puts it in the prompt box, so you can change it or try another model").clicked()
}

fn play_again(ui: &mut egui::Ui) -> bool {
    ui.button("Play this card again").on_hover_text("Puts its costume and style on Gambit's table, so your next images keep this look in another scene.").clicked()
}

/// Words that open a list, with an arrow at the end. A name that is too long loses its
/// middle, because the version is often at the end.
pub fn dropdown(ui: &mut egui::Ui, text: &str, ink: Color32) -> egui::Response {
    dropdown_with(ui, text, ink, &icons::MENU)
}

fn dropdown_with(ui: &mut egui::Ui, text: &str, ink: Color32, arrow: &Icon) -> egui::Response {
    const ARROW: f32 = 30.0;
    let room = ui.available_width() - ARROW;
    let lay = |ui: &egui::Ui, t: String| ui.painter().layout_no_wrap(t, FontId::proportional(14.5), ink);
    let mut line = lay(ui, text.into());
    let letters: Vec<char> = text.chars().collect();
    let mut kept = letters.len();
    while line.size().x > room && kept > 4 {
        kept -= 1;
        let (start, end) = (kept.div_ceil(2), letters.len() - kept / 2);
        line = lay(ui, letters[..start].iter().chain(&['…']).chain(&letters[end..]).collect());
    }
    let (rect, r) = ui.allocate_exact_size(Vec2::new(line.size().x + ARROW, 30.0), Sense::click());
    r.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, ui.is_enabled(), text));
    let on = pointed(&r);
    let p = ui.painter();
    theme::icon(p, arrow, Pos2::new(rect.right() - 13.0, rect.center().y), theme::ICON, if on { theme::TEXT } else { theme::YELLOW });
    p.galley_with_override_text_color(rect.left_center() - Vec2::new(0.0, line.size().y / 2.0), line, if on { theme::YELLOW } else { ink });
    r
}

fn open_folder(folder: &std::path::Path) -> Result<(), String> {
    let program = if cfg!(windows) {
        "explorer"
    } else if cfg!(target_os = "macos") {
        "open"
    } else {
        "xdg-open"
    };
    std::fs::create_dir_all(folder)
        .and_then(|()| std::process::Command::new(program).arg(folder).spawn())
        .map(drop)
        .map_err(|e| format!("The folder could not be opened: {e}. It is {}", folder.display()))
}

/// A slider whose rail can be seen on the dark window, yellow up to its handle.
pub fn rail(ui: &mut egui::Ui, slider: egui::Slider) -> egui::Response {
    ui.scope(|ui| {
        let v = ui.visuals_mut();
        for state in [&mut v.widgets.inactive, &mut v.widgets.hovered, &mut v.widgets.active] {
            state.bg_fill = theme::RAIL;
        }
        ui.add(slider.trailing_fill(true))
    })
    .inner
}

pub fn switch(ui: &mut egui::Ui, on: &mut bool, enabled: bool, name: &str, shown: &str) -> egui::Response {
    const TRACK: Vec2 = Vec2::new(32.0, 16.0);
    let text = ui.painter().layout_no_wrap(shown.into(), FontId::proportional(14.5), Color32::PLACEHOLDER);
    let size = Vec2::new(TRACK.x + 12.0 + text.size().x, 30.0);
    let (rect, mut r) = ui.allocate_exact_size(size, if enabled { Sense::click() } else { Sense::hover() });
    if r.clicked() {
        *on = !*on;
        r.mark_changed();
    }
    r.widget_info(|| egui::WidgetInfo::selected(egui::Role::CheckBox, enabled, *on, name));
    let move_ = ui.ctx().animate_bool(r.id, *on);
    let track = Rect::from_center_size(rect.left_center() + Vec2::new(TRACK.x / 2.0, 0.0), TRACK);
    // Yellow only while on: with a yellow edge, off looked like on.
    let edge = if r.has_focus() || r.hovered() { theme::TEXT } else if enabled && *on { theme::YELLOW } else { theme::MUTED };
    let (fill, knob) = if *on { (theme::YELLOW, theme::INK) } else { (Color32::TRANSPARENT, edge) };
    let paint = ui.painter();
    paint.rect(track, 0.0, fill, Stroke::new(1.5, edge), StrokeKind::Inside);
    let x = egui::lerp(track.left() + 9.0..=track.right() - 9.0, move_);
    paint.rect_filled(Rect::from_center_size(Pos2::new(x, track.center().y), Vec2::new(12.0, 10.0)), 0.0, knob);
    paint.galley(Pos2::new(track.right() + 12.0, rect.center().y - text.size().y / 2.0), text, if enabled && *on { theme::TEXT } else { theme::MUTED });
    r
}

/// Which of the two wins: a slide between a picture and a letter, with the choice in words below.
fn picture_or_words(ui: &mut egui::Ui, picture: &mut bool) -> egui::Response {
    let (rect, mut r) = ui.allocate_exact_size(Vec2::new(ui.available_width().min(200.0), 46.0), Sense::click_and_drag());
    let before = *picture;
    let line = rect.top() + 14.0;
    if let Some(at) = r.interact_pointer_pos() {
        *picture = at.x < rect.center().x;
    } else if r.clicked() {
        // From the keyboard.
        *picture = !*picture;
    }
    if *picture != before {
        r.mark_changed();
    }
    let (name, hint) = if *picture {
        ("Image first", "Makes a similar image, with the changes your words ask for")
    } else {
        ("Prompt first", "Makes what your words say, in the style of the image")
    };
    r.widget_info(|| egui::WidgetInfo::selected(egui::Role::CheckBox, ui.is_enabled(), *picture, name));
    let ink = |on: bool| if on { theme::YELLOW } else { theme::MUTED };
    let p = ui.painter();
    theme::icon(p, &icons::IMAGE, Pos2::new(rect.left() + 12.0, line), theme::ICON, ink(*picture));
    theme::icon(p, &icons::WORDS, Pos2::new(rect.right() - 12.0, line), theme::ICON, ink(!*picture));
    let track = Rect::from_min_max(Pos2::new(rect.left() + 34.0, line - 8.0), Pos2::new(rect.right() - 34.0, line + 8.0));
    let edge = if r.has_focus() || r.hovered() { theme::TEXT } else { theme::MUTED };
    p.rect(track, 0.0, Color32::TRANSPARENT, Stroke::new(1.5, edge), StrokeKind::Inside);
    let x = egui::lerp(track.left() + 13.0..=track.right() - 13.0, ui.ctx().animate_bool(r.id, !*picture));
    p.rect_filled(Rect::from_center_size(Pos2::new(x, line), Vec2::new(20.0, 10.0)), 0.0, theme::YELLOW);
    p.text(Pos2::new(rect.center().x, rect.bottom()), Align2::CENTER_BOTTOM, name, FontId::proportional(13.5), theme::MUTED);
    r.on_hover_text(hint)
}

/// A shape to click, drawn as it is, with its name and the words below it.
fn chip(ui: &mut egui::Ui, name: &str, width: f32, height: f32, below: &str, said: String, on: bool) -> egui::Response {
    let (rect, r) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 78.0), Sense::click());
    r.widget_info(|| egui::WidgetInfo::selected(egui::Role::RadioButton, true, on, said.clone()));
    let paint = ui.painter();
    let (fill, ink, soft) = if on { (theme::YELLOW, theme::INK, theme::INK) } else { (theme::RAISED, theme::TEXT, theme::MUTED) };
    let fill = if r.hovered() && !on { theme::HOVER } else { fill };
    let edge = if r.has_focus() { Stroke::new(2.0, theme::TEXT) } else { Stroke::NONE };
    paint.rect(rect, 0.0, fill, edge, StrokeKind::Inside);
    let icon = fit(Vec2::new(width, height), Rect::from_center_size(rect.center_top() + Vec2::new(0.0, 25.0), Vec2::splat(28.0)));
    paint.rect_stroke(icon, 0.0, Stroke::new(2.0, soft), StrokeKind::Inside);
    paint.text(rect.center_top() + Vec2::new(0.0, 52.0), Align2::CENTER_CENTER, name, FontId::proportional(13.5), ink);
    paint.text(rect.center_top() + Vec2::new(0.0, 67.0), Align2::CENTER_CENTER, below, FontId::proportional(13.0), soft);
    r
}

/// A shape to click, drawn as it is.
pub fn shape_chip(ui: &mut egui::Ui, (name, a, b): (&str, u32, u32), on: bool) -> egui::Response {
    chip(ui, name, a as f32, b as f32, &format!("{a}:{b}"), format!("{name} {a}:{b}"), on)
}

/// A video shape to click, drawn in its shape, with its ratio below.
pub fn video_shape_chip(ui: &mut egui::Ui, (name, a, b): (&str, u32, u32), on: bool) -> egui::Response {
    chip(ui, name, a as f32, b as f32, &format!("{a}:{b}"), format!("{name} {a}:{b}"), on)
}

pub fn size_row(ui: &mut egui::Ui, s: Size, on: bool) -> egui::Response {
    choice_row(ui, &format!("{} × {}", s.w, s.h), &format!("{:.1} MP", s.megapixels()), on)
}

/// A line in a list, with something muted at its end.
pub fn choice_row(ui: &mut egui::Ui, name: &str, end: &str, on: bool) -> egui::Response {
    let (rect, r) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 30.0), Sense::click());
    r.widget_info(|| egui::WidgetInfo::selected(egui::Role::RadioButton, true, on, name));
    let paint = ui.painter();
    if on || r.hovered() || r.has_focus() {
        paint.rect_filled(rect, 0.0, if on { theme::YELLOW } else { theme::HOVER });
    }
    let (ink, soft) = if on { (theme::INK, theme::INK) } else { (theme::TEXT, theme::MUTED) };
    let end = paint.text(rect.right_center() - Vec2::new(12.0, 0.0), Align2::RIGHT_CENTER, end, FontId::proportional(13.5), soft);
    let mut line = egui::text::LayoutJob::simple_singleline(name.into(), FontId::proportional(14.5), ink);
    line.wrap = egui::text::TextWrapping::truncate_at_width(end.left() - rect.left() - 20.0);
    let line = paint.layout_job(line);
    paint.galley(rect.left_center() + Vec2::new(12.0, -line.size().y / 2.0), line, ink);
    r
}

impl eframe::App for App {
    fn on_exit(&mut self) {
        self.studio.keep();
        self.save_settings();
    }

    /// Everything is painted over it, except where the window is glass.
    fn clear_color(&self, _: &egui::Visuals) -> [f32; 4] {
        [0.0; 4]
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        #[cfg(debug_assertions)]
        picture_of_itself(ui.ctx());
        self.listen(ui.ctx());
        self.video_drawn = false;
        // Character and RefMods are hidden for video: close their panels if one was open.
        if self.video() && matches!(self.drawer, Some(Drawer::Character | Drawer::RefMods)) {
            self.drawer = None;
        }
        // Esc closes the picture or clip on the main screen, unless something in front of it takes Esc.
        let bare = matches!(self.stage, Stage::Idle)
            && (self.gallery.shown.is_some() || self.video.is_some())
            && !self.show_settings
            && !self.gallery.open
            && self.viewer.is_none()
            && self.info.is_none()
            && self.painter.is_none()
            && self.generated_pick.is_none()
            && !self.settings.studio
            && !egui::Popup::is_any_open(ui.ctx());
        if bare && ui.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Escape)) {
            self.close_preview();
        }
        self.follow_files();
        self.follow_picture();
        self.fit_model();
        let dropped: Vec<PathBuf> = ui.input(|i| i.raw.dropped_files.iter().map(|f| f.path().to_path_buf()).collect());
        if !dropped.is_empty() && self.show_settings && self.page == Page::Lists {
            self.list_editor.take(&mut self.lists, &dropped);
        } else if !dropped.is_empty() && (self.settings.studio || dropped.iter().any(|f| studio::is_scene(f))) {
            (self.settings.studio, self.gallery.open) = (true, false);
            self.studio.add_files(ui.ctx(), dropped);
        } else if !dropped.is_empty() && !self.writing() {
            if self.video() {
                // A picture dropped on a video is the one it starts from.
                if let Some(file) = dropped.into_iter().next() {
                    self.set_keyframe(&ui.ctx().clone(), true, file);
                }
            } else {
                let (refmods, pictures) = dropped.into_iter().partition(|f| self.drawer == Some(Drawer::RefMods) || refmods::is_refmod_file(f));
                self.drop_on_refmods(ui.ctx(), refmods);
                self.add_references(&ui.ctx().clone(), pictures);
            }
        }
        // Ctrl+Enter still works behind it.
        let idle = matches!(self.stage, Stage::Idle);
        self.viewer = self.viewer.take().filter(|_| idle).and_then(|mut v| v.show(ui.ctx()).then_some(v));
        self.tend_painter(&ui.ctx().clone());
        if self.settings.studio {
            self.studio.tend(ui.ctx());
        }
        self.info = self.info.take().filter(|i| i.show(ui.ctx()));
        self.settings_window(ui.ctx());
        let ctx = ui.ctx().clone();
        self.generated_picker(&ctx);
        self.settings.window = frame::size(&ctx).or(self.settings.window);
        let window = ctx.content_rect();
        self.background(ui.painter(), window);
        self.tend_downloads(ui.ctx());
        self.tend_update(ui.ctx());
        frame::show(ui, TOP, self.show_settings || self.viewer.is_some() || self.painter.is_some() || self.info.is_some() || self.settings.studio && self.studio.covers());
        // How much of each is there: both slide out over their edge of the window. The
        // gallery takes their place for as long as it is open.
        let part = |name: &str, shown| egui::emath::easing::cubic_in_out(ctx.animate_bool_with_time(egui::Id::unique(name), shown && !self.gallery.open, 0.22));
        let (side, prompt) = (part("side slides", !self.settings.hide_sidebar), part("prompt slides", !self.settings.hide_prompt));
        let pulled = part("drawer slide", self.drawer.is_some());
        // The one that slides away is still the last one.
        self.last_drawer = self.drawer.unwrap_or(self.last_drawer);
        let part_of = |name: &'static str, area: Rect| UiBuilder::new().id_salt(name).max_rect(area);
        ui.scope_builder(part_of("top", Rect::from_min_max(window.min + Vec2::new(EDGE, 17.0), Pos2::new(window.right() - if frame::OWN { frame::WIDE } else { EDGE - 3.0 }, window.top() + 47.0))), |ui| self.top_bar(ui));

        if self.settings.studio && !self.gallery.open {
            self.stop_hidden_video();
            return self.studio_screen(ui, window);
        }
        // Where the choices and the prompt end, and the picture begins.
        let wide = (window.width() * 0.46).clamp(430.0, 680.0);
        // A drawer pushes everything else to the left, or covers the picture in a small window.
        let mut drawer = (window.width() * 0.31).clamp(320.0, 620.0);
        if window.width() - wide - drawer < 300.0 {
            drawer = window.width() - wide - TAB;
        }
        let end = window.right() - drawer * pulled;
        let split = window.left() + egui::lerp(end - window.left()..=wide, side);
        let go = window.left() + egui::lerp(end - window.left() - EDGE + 12.0..=wide, side);
        let go = Rect::from_min_size(Pos2::new(go - GO.x, window.bottom() - BELOW_GO - GO.y), GO);
        let block = Rect::from_min_size(Pos2::new(window.left(), window.bottom() - PROMPT_HEIGHT * prompt), Vec2::new(split - window.left(), PROMPT_HEIGHT));
        if side > 0.0 {
            let seen = Rect::from_min_max(Pos2::new(window.left(), window.top() + TOP), Pos2::new(window.left() + wide * side, block.top()));
            let whole = seen.with_max_x(window.left() + wide - 16.0).with_min_x(window.left() + EDGE).translate(Vec2::new(-wide * (1.0 - side), 0.0));
            let whole = whole.with_min_y(whole.top() + 24.0).with_max_y(whole.bottom() - 12.0);
            ui.scope_builder(part_of("side", whole), |ui| {
                ui.shrink_clip_rect(seen);
                self.side(ui, wide - EDGE - GO.x - 20.0);
            });
        }
        if prompt > 0.0 {
            ui.painter().rect_filled(block, 0.0, Color32::from_black_alpha(184));
            let inside = Rect::from_min_max(block.min + Vec2::new(EDGE, 22.0), Pos2::new(go.left() - 24.0, block.bottom() - 18.0));
            ui.scope_builder(part_of("prompt", inside), |ui| self.prompt_bar(ui));
        }

        // With the choices the picture stands beside them, without them above the prompt.
        let right = end - EDGE - 34.0;
        let beside = Rect::from_min_max(Pos2::new(window.left() + wide + 36.0, window.top() + TOP + 12.0), Pos2::new(right, window.bottom() - 20.0));
        let above = Rect::from_min_max(
            Pos2::new(window.left() + EDGE, beside.top()),
            Pos2::new(egui::lerp(go.left() - 60.0..=right, prompt), egui::lerp(beside.bottom()..=go.top() - 8.0, prompt)),
        );
        let mut area = Rect::from_min_max(above.min.lerp(beside.min, side), above.max.lerp(beside.max, side));
        if let Some(n) = &self.notice {
            let text = ui.painter().layout(n.clone(), FontId::proportional(16.0), theme::YELLOW, area.width() - 14.0);
            area.max.y -= text.size().y + 12.0;
            let place = area.left_bottom() + Vec2::new(14.0, 12.0);
            ui.painter().rect_filled(Rect::from_min_size(area.left_bottom() + Vec2::new(0.0, 12.0), Vec2::new(4.0, text.size().y)), 0.0, theme::YELLOW);
            ui.painter().galley(place, text, theme::YELLOW);
        }
        // In a small window a drawer leaves no room for it.
        if area.width() > 160.0 {
            ui.scope_builder(part_of("picture", area), |ui| self.picture(ui));
            if !self.gallery.open {
                self.latest(ui, Pos2::new(egui::lerp(go.right()..=end - 44.0, side.max(prompt)), area.center().y - 26.0));
            }
        }
        self.go_button(ui, go);
        if pulled > 0.0 && (self.last_drawer == Drawer::Styles || !self.video()) {
            let panel = Rect::from_min_size(Pos2::new(end, window.top() + TOP), Vec2::new(drawer, window.height() - TOP));
            let look = if self.is_glass(ui.ctx()) { theme::PANEL.gamma_multiply(0.86) } else { theme::PANEL };
            ui.painter().rect_filled(panel, 0.0, look);
            let inside = Rect::from_min_max(panel.min + Vec2::splat(16.0), panel.max - Vec2::new(8.0, 12.0));
            let name = match self.last_drawer {
                Drawer::Styles => "styles",
                Drawer::Character => "character",
                Drawer::RefMods => "refmods",
            };
            ui.scope_builder(part_of(name, inside), |ui| {
                ui.shrink_clip_rect(panel);
                match self.last_drawer {
                    Drawer::Styles => self.styles_panel(ui),
                    Drawer::Character => self.character_panel(ui),
                    Drawer::RefMods => {
                        let open = !self.writing();
                        let acts = self.refmods.show(ui, self.settings.refmod.as_deref(), open);
                        self.refmod_acts(acts);
                    }
                }
            });
        }
        if pulled == 0.0 && self.video() && self.last_drawer != Drawer::Styles {
            self.last_drawer = Drawer::Styles;
        }
        if pulled == 0.0 || self.last_drawer != Drawer::Styles {
            if let Some(picker) = &mut self.styles {
                picker.rest();
            }
        }
        if !self.gallery.open {
            self.tabs(ui, Pos2::new(end - TAB, window.top() + TOP + 12.0));
        }
        self.stop_hidden_video();
    }
}

impl App {
    /// Stops a clip from playing, and its sound, when its player was not on screen this
    /// frame: in another view such as Studio, the gallery or a running job, or under a
    /// window in front of it. It stays where it stopped, ready for Play.
    fn stop_hidden_video(&mut self) {
        let hidden = !self.video_drawn
            || self.show_settings
            || self.gallery.open
            || self.viewer.is_some()
            || self.info.is_some()
            || self.painter.is_some()
            || self.generated_pick.is_some()
            || self.settings.studio;
        if hidden {
            if let Some(player) = &mut self.video {
                player.pause();
            }
        }
    }
}

impl App {
    fn studio_screen(&mut self, ui: &mut egui::Ui, window: Rect) {
        let area = Rect::from_min_max(window.min + Vec2::new(24.0, TOP + 12.0), window.max - Vec2::splat(BELOW_GO));
        let go = Rect::from_min_size(area.max - GO, GO);
        let mut by = self.blend_with();
        let before = (by.family, by.light);
        let file = by.file.clone();
        self.studio.renders = self.settings.studio_surface;
        let free = !self.studio.covers() && !self.show_settings && !egui::Popup::is_any_open(ui.ctx()) && !ui.ctx().egui_wants_keyboard_input();
        if self.studio_drawer.is_some() && free && ui.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Escape)) {
            self.studio_drawer = None;
        }
        self.last_studio_drawer = self.studio_drawer.unwrap_or(self.last_studio_drawer);
        let out = egui::emath::easing::cubic_in_out(ui.ctx().animate_bool_with_time(egui::Id::unique("studio drawer slide"), self.studio_drawer.is_some(), 0.22));
        let high = self.studio.place.map_or(300.0, |p| (p.height() * 0.52).clamp(230.0, 460.0));
        self.studio.drawn = high * out;
        let mut notice = self.notice.take();
        let mut studio = std::mem::take(&mut self.studio);
        let making = |p: &egui::Painter, place: Rect| {
            match &self.preview {
                Some(t) => drop(p.image(t.id(), place, Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE)),
                None => theme::brackets(p, place, theme::YELLOW),
            }
            self.paint_count(p, place);
        };
        let working = self.blending && !matches!(self.stage, Stage::Idle);
        studio.show(ui, area, go, &mut by, &mut notice, if working { Some(&making) } else { None });
        (self.studio, self.notice) = (studio, notice);
        if self.studio.renders != self.settings.studio_surface {
            self.settings.studio_surface = self.studio.renders;
            self.save_settings();
        }
        if let (Some(family), Some(new)) = (by.family, by.file.take().filter(|f| Some(f) != file.as_ref())) {
            let part = family.parts()[0];
            self.settings.files.insert(part, new.clone());
            self.remembered.insert(part, new);
            self.save_settings();
        }
        if by.medium.map(|m| m.name) != self.settings.studio_medium.as_deref() {
            self.settings.studio_medium = by.medium.map(|m| m.name.to_string());
            self.save_settings();
        }
        if (by.family, by.light) != before {
            // A model that was not picked may make room for a better one later.
            self.settings.studio_family = by.family.filter(|f| Some(*f) != before.0).or(self.settings.studio_family);
            self.settings.studio_light = by.light;
            self.save_settings();
        }
        self.go_button(ui, go);
        if let Some(button) = self.studio.upscaler.take() {
            #[cfg(debug_assertions)]
            if std::env::var_os("APP_DEMO_UPSCALE").is_some() {
                egui::Popup::open_id(ui.ctx(), egui::Popup::default_response_id(&button));
            }
            egui::Popup::menu(&button).align(egui::RectAlign::TOP_START).gap(6.0).close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside).show(|ui| {
                ui.set_width(300.0);
                self.studio_upscale(ui);
            });
        }
        if let Some(file) = self.studio.restyle.take().filter(|_| matches!(self.stage, Stage::Idle)) {
            self.style_made(file);
        }
        if let Some(file) = self.studio.enlarge.take().filter(|_| matches!(self.stage, Stage::Idle)) {
            self.enlarge_made(file);
        }
        if by.styling != (self.studio_drawer == Some(Drawer::Styles)) {
            self.studio_drawer = by.styling.then_some(Drawer::Styles);
        }
        self.studio_drawers(ui, out, high);
        if let Some(f) = self.studio.flavour.take() {
            (self.settings.studio_styles, self.settings.studio_mix, self.settings.studio_light) = (f.styles, f.mix, f.light);
            self.settings.studio_medium = f.medium;
            (self.settings.studio_family, self.studio.fresh) = (f.model, f.new_scene);
            self.save_settings();
        }
        if let Some(album) = self.studio.table.album.take() {
            let old = self.studio.table.refmod.as_ref().and_then(|f| self.refmods.shelf.called(f)).map(|r| r.file.clone());
            match self.refmods.shelf.save(&album, old.as_deref()) {
                Ok(file) => (self.studio.table.refmod, self.studio.table.said) = (Some(file), Some(format!("{} is in your RefMods now, and under RefMod for every mannequin.", album.name))),
                Err(e) => self.studio.table.problem = Some(e),
            }
        }
        if std::mem::take(&mut self.studio.table.stop) {
            self.worker.stop();
        }
        if let Some(ask) = self.studio.next_ask() {
            self.enhance_scene(ask);
        }
        // One after the other.
        if matches!(self.stage, Stage::Idle) {
            if let Some(fill) = self.studio.next_fill() {
                self.fill(fill);
            }
        }
    }

    /// The styles that were picked for the scene, each with its strength.
    fn studio_looks(&mut self, ui: &mut egui::Ui) {
        let known = |id: &String| self.library.called(id);
        let mut all = self.settings.studio_styles.clone();
        if all.is_empty() {
            ui.label(theme::muted("Click one or more styles. A second click takes one off."));
            ui.add_space(6.0);
            return;
        }
        let (mut done, mut gone, mut mix) = (false, None, self.settings.studio_mix);
        egui::ScrollArea::vertical().id_salt("picked styles").max_height(136.0).auto_shrink([false, true]).show(ui, |ui| {
            for (i, (id, strength)) in all.iter_mut().enumerate() {
                let Some(style) = known(id) else { continue };
                ui.horizontal(|ui| {
                    ui.set_min_height(30.0);
                    ui.allocate_ui_with_layout(Vec2::new(132.0, 30.0), Layout::left_to_right(Align::Center), |ui| {
                        ui.set_min_width(132.0);
                        ui.add(egui::Label::new(&style.name).truncate()).on_hover_text(style.look());
                    });
                    ui.spacing_mut().slider_width = 128.0;
                    ui.spacing_mut().interact_size.y = 28.0;
                    let slider = rail(ui, egui::Slider::new(strength, 1.0..=5.0).step_by(0.5).fixed_decimals(1)).on_hover_text("How much this style counts. 1 is the model without help.");
                    done |= settled(&slider);
                    if icon_button(ui, "Take it off", &icons::CLOSE).clicked() {
                        gone = Some(i);
                    }
                });
            }
        });
        if all.len() > 1 {
            let ways = [(false, "One image each", "The same scene and seed in every style, to compare"), (true, "Mixed into one", "One image with all of these styles together")];
            if let Some(way) = ui.horizontal(|ui| choices(ui, mix, &ways)).inner {
                (mix, done) = (way, true);
            }
        }
        ui.add_space(8.0);
        if let Some(i) = gone {
            all.remove(i);
            done = true;
        }
        (self.settings.studio_styles, self.settings.studio_mix) = (all, mix);
        if done {
            self.save_settings();
        }
    }

    /// The picture itself, very dark and blurred, behind everything.
    fn background(&self, p: &egui::Painter, window: Rect) {
        let glass = self.is_glass(p.ctx());
        p.rect_filled(window, 0.0, if glass { Color32::from_black_alpha(glass::DARK) } else { theme::CANVAS });
        if let Some(back) = &self.gallery.back {
            // As much of it as has the window's shape.
            let shape = back.resolution_vec2();
            let part = window.size() / shape;
            let part = part / part.max_elem() / 2.0;
            let uv = Rect::from_center_size(Pos2::new(0.5, 0.5), Vec2::new(part.x, part.y) * 2.0);
            p.image(back.id(), window, uv, if glass { Color32::from_white_alpha(glass::PICTURE) } else { Color32::WHITE });
        }
    }

    fn is_glass(&self, ctx: &egui::Context) -> bool {
        self.glass && !self.settings.solid && glass::shows(ctx)
    }

    /// Squares for the latest pictures, to go through them.
    fn latest(&mut self, ui: &mut egui::Ui, middle: Pos2) {
        const MANY: usize = 6;
        const STEP: f32 = 22.0;
        let Some(shown) = self.gallery.shown.filter(|_| matches!(self.stage, Stage::Idle)) else { return };
        let count = self.gallery.pictures.len();
        if count < 2 {
            return;
        }
        let many = MANY.min(count);
        let first = shown.saturating_sub(many - 1);
        for n in 0..many {
            let i = first + n;
            let at = middle + Vec2::new(0.0, (n as f32 - (many - 1) as f32 / 2.0) * STEP);
            let r = ui.interact(Rect::from_center_size(at, Vec2::splat(STEP)), egui::Id::unique(("latest", n)), Sense::click());
            r.widget_info(|| egui::WidgetInfo::selected(egui::Role::RadioButton, true, i == shown, format!("Image {}", i + 1)));
            let (side, ink) = match i == shown {
                true => (10.0, theme::YELLOW),
                false if r.hovered() || r.has_focus() => (10.0, theme::TEXT),
                false => (6.0, Color32::from_gray(0x80)),
            };
            ui.painter().rect_filled(Rect::from_center_size(at, Vec2::splat(side)), 0.0, ink);
            if r.on_hover_text(if i == 0 { "Newest image" } else { "An earlier image" }).clicked() {
                self.gallery.show(i);
            }
        }
    }
}

/// `APP_PICTURE=file.png`: saves a picture of the window and closes, after `APP_WAIT` seconds.
#[cfg(debug_assertions)]
fn picture_of_itself(ctx: &egui::Context) {
    use std::sync::{Once, OnceLock};
    use std::time::{Duration, Instant};
    static START: OnceLock<Instant> = OnceLock::new();
    static ASKED: Once = Once::new();
    let Ok(file) = std::env::var("APP_PICTURE") else { return };
    ctx.request_repaint_after(Duration::from_millis(100));
    if START.get_or_init(Instant::now).elapsed().as_secs_f32() > std::env::var("APP_WAIT").ok().and_then(|s| s.parse().ok()).unwrap_or(1.5) {
        ASKED.call_once(|| {
            let ctx2 = ctx.clone();
            ctx.request_screenshot(move |s| {
                let px = s.pixels().iter().flat_map(|p| [p.r(), p.g(), p.b()]).collect();
                image::RgbImage::from_raw(s.width() as u32, s.height() as u32, px).expect("size matches").save(file).expect("saved");
                ctx2.send_viewport_cmd(egui::ViewportCommand::Close);
                ctx2.request_repaint();
            });
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pasting_takes_the_place_of_the_prompt() {
        let ctx = egui::Context::default();
        let mut prompt = String::from("Ein Käfer\non a leaf");
        let mut time = 0.0;
        let mut show = |prompt: &mut String, events: Vec<egui::Event>| {
            time += 0.1;
            let input = egui::RawInput { time: Some(time), focused: true, events, ..Default::default() };
            let mut out = ctx.run_ui(input, |ui| drop(ui.add(egui::TextEdit::multiline(prompt).id(egui::Id::unique(PROMPT)))));
            out.textures_delta.clear();
        };
        show(&mut prompt, vec![]);
        select_all(&ctx, &prompt);
        show(&mut prompt, vec![egui::Event::Paste("a cat\non a roof".into())]);
        assert_eq!(prompt, "a cat\non a roof");
        let undo = egui::Event::Key { key: egui::Key::Z, physical_key: None, pressed: true, repeat: false, modifiers: egui::Modifiers::COMMAND };
        show(&mut prompt, vec![undo]);
        assert_eq!(prompt, "Ein Käfer\non a leaf");
    }

    #[test]
    fn only_finished_images_are_upscaled() {
        let mut all: VecDeque<_> = [(Step::Scene, 0), (Step::Person, 0), (Step::Style, 0), (Step::Style, 0)].into();
        finished_ones(&mut all, |n| *n = 1);
        assert_eq!(all, [(Step::Scene, 0), (Step::Person, 0), (Step::Style, 1), (Step::Style, 1)]);
        all.truncate(2);
        finished_ones(&mut all, |n| *n = 1);
        assert_eq!(all, [(Step::Scene, 0), (Step::Person, 1)]);
    }

    #[test]
    fn a_refmod_can_wear_what_is_picked_in_the_lists() {
        let mut who = Character { on: true, ..Character::default() };
        who.order.picks = [("gender", "woman"), ("origin_age", "early sixties"), ("top_type", "polo shirt"), ("hair_color", "copper")].map(|(k, v)| (k.to_string(), character::Pick::Fixed(v.into()))).into();
        let known = mannequin_words(&who, "a woman", true);
        assert!(known.contains("polo shirt") && known.contains("copper") && !known.contains("sixties") && !known.starts_with("someone"), "{known}");
        assert!(mannequin_words(&who, "a woman", false).contains("sixties"));
        assert_eq!(mannequin_words(&who, "a child", true), "");
        // It is given with a button, so the switch for Canvas doesn't matter.
        who.on = false;
        assert_eq!(mannequin_words(&who, "a woman", true), known);
        // Only a face, which the RefMod has.
        who.order.picks.retain(|k, _| k.as_str() == "origin_age");
        assert_eq!(mannequin_words(&who, "a woman", true), "");
    }

    #[test]
    fn trigger_words_join_the_prompt_once() {
        let words = vec!["sks person".to_string(), "oldschool".to_string()];
        assert_eq!(append_triggers("a cat", &words), "a cat, sks person, oldschool");
        assert_eq!(append_triggers("", &words), "sks person, oldschool");
        assert_eq!(append_triggers("a cat, sks person", &words), "a cat, sks person, oldschool");
        assert_eq!(append_triggers("a (SKS person:1.2)", &words), "a (SKS person:1.2), oldschool");
        assert_eq!(append_triggers("a catalog", &words), "a catalog, sks person, oldschool");
        assert_eq!(append_triggers("a cat", &words[..1]), "a cat, sks person");
        assert!(mentions("sks_person", "sks_person"));
        assert!(mentions("sks person", "sks"));
        assert!(!mentions("a catalog", "cat"));
        assert_eq!(tidy_trigger("  sks   person \n"), "sks person");
        assert_eq!(each_trigger(" sks  person, red dress,, SKS person "), ["sks person", "red dress"]);
        let mut settings = Settings::default();
        settings.lora_triggers.insert(PathBuf::from("a.safetensors"), "sks person".into());
        let json = serde_json::to_string(&settings).unwrap();
        let back: Settings = serde_json::from_str(&json).unwrap();
        assert_eq!(back.lora_triggers.get(&PathBuf::from("a.safetensors")).map(String::as_str), Some("sks person"));
    }
}
