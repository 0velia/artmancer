//! Studio: a scene is put together from pictures on top of each other, and a model makes one
//! image of it. The idea to compose first and to blend later is Pixaroma's (Image Composer,
//! MIT) and VNCCS's (UniCanvas, MIT). The code is our own.

mod faces;
mod kitchen;
mod mix;
mod poses;
mod scene;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{channel, Receiver, TryRecvError};
use std::sync::Arc;
use std::time::{Duration, Instant};

use cutout::{Person, Wanted};
use eframe::egui::{
    self, Align, Align2, Color32, ColorImage, Context, CursorIcon, FontId, Key, Layout, Modifiers, PointerButton, Popup, Pos2, Rect, RichText, Sense, Stroke, TextureHandle, TextureOptions, UiBuilder, Vec2,
};
use figure::set::{Block, Eye, Form, Ground, Paint, Side, Skin, Solid};
use figure::{Figure, Grip, Joint};
use image::{GrayImage, RgbImage, RgbaImage};
use serde::{Deserialize, Serialize};

use crate::app::{action, choice_row, choices, dropdown, fit, icon_button, rail, shape_chip, size_row};
use crate::finder::{self, Fills, Leavings, Masks, Poses};
use crate::gallery;
use crate::icons::{self, Icon};
use crate::costume::Whom;
use crate::mask::{Mask, Painted};
use crate::models::Family;
use crate::painter::Painter;
use crate::refmods::{self, Album, Kind, RefMod};
use crate::sizes::{self, Size};
use crate::store;
use crate::theme;
use crate::worker;
pub use kitchen::Flavour;
use poses::Cards;
use scene::{Layer, Scene};

/// How many times one can go back.
const BACK: usize = 60;
/// Layers are drawn with no side longer than this. The image is made from the whole picture.
const SHARP: u32 = 1536;
const TOOLS: f32 = 96.0;
const LAYERS: f32 = 328.0;
/// The words below the stage.
const WORDS: f32 = 104.0;
const ROW: f32 = 60.0;
/// How near the pointer has to be to a handle.
const NEAR: f32 = 13.0;
/// How far the handle to turn it stands above a layer.
const ABOVE: f32 = 28.0;
/// The scene is kept by itself when nothing has changed for so long.
const REST: Duration = Duration::from_secs(4);
const ENDING: &str = "scene";

/// What the model is asked to do with the scene, before the words of the user.
const BLEND: &str = "Turn this collage into one seamless image.";
const KEEP: &str = "Keep every person and every object at the same place, with the same size, pose, face and clothes, and keep the background. Match the light, the shadows, the reflections, the colours and the sharpness of everything, so that nothing looks cut out and pasted.";

/// What happens to the light on people and things. Tried with FLUX.2 Klein, which follows it.
/// Qwen Image 2.1 only made everything darker, so there the light has a step of its own: `relit`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub enum Light {
    /// They keep that of the picture they were cut out of.
    Own,
    #[default]
    Natural,
    /// Neon, a stage, the night. It turns a morning into dusk.
    Strong,
}

impl Light {
    fn words(self) -> &'static str {
        match self {
            Light::Own => "",
            Light::Natural => "The people and objects in front come from other photographs, so take their old light away. Light them again only with the light that is already there in the background: from the same sides, just as bright or as dark, in the same colour, and strongest on the edges of hair, face and clothes. Hair, skin and clothes keep their own natural colours under it.",
            Light::Strong => "The people were photographed in a studio, so take that old light away. Now they are only lit by what the background shows, as dark as it is there, with strong coloured light on the edges of hair, face and clothes.",
        }
    }
}

/// What makes the image of a scene, and how. The user can change the last two.
pub struct Blend {
    /// The models that are there and can do it, best one first.
    pub ready: Vec<Family>,
    /// Their files, and the one in use. A family can have several, such as Turbo and Base.
    pub files: Vec<(Family, PathBuf)>,
    pub file: Option<PathBuf>,
    /// The models that can paint a wall or a floor, which starts from words alone.
    pub painters: Vec<Family>,
    /// What to say if there is none.
    pub missing: &'static str,
    /// Whether a model can enhance the words now. `None` if it can't here at all.
    pub writes: Option<bool>,
    pub family: Option<Family>,
    pub light: Light,
    /// The styles for the whole image.
    pub styles: Vec<Styled>,
    /// What the whole image is made with, such as oil paint.
    pub medium: Option<&'static Medium>,
    /// All of them go into one image, instead of one image for each.
    pub mix: bool,
    /// Whether each image becomes larger, and how many times. `None` if there is no upscaler, or
    /// if it can't be done here at all.
    pub larger: Option<(bool, Option<u32>)>,
    /// Whether the styles are shown.
    pub styling: bool,
    /// All that can be given to a mannequin.
    pub refmods: Vec<RefMod>,
    /// The LoRAs for the model in use.
    pub loras: Vec<Lora>,
    /// The one from the Character panel, in words.
    pub person: String,
    /// All of the above that a recipe keeps.
    pub flavour: Flavour,
}

/// What an image is made with. A style says how, and can come on top.
#[derive(Debug, PartialEq)]
pub struct Medium {
    pub name: &'static str,
    /// With its article, for a sentence.
    a: &'static str,
    how: &'static str,
}

pub const MEDIA: [Medium; 17] = [
    Medium { name: "Photograph", a: "a photograph", how: "real skin, real fabric and real materials, with natural light and fine photographic detail" },
    Medium { name: "Oil painting", a: "an oil painting on canvas", how: "visible brushwork, layered paint and rich, blended colours" },
    Medium { name: "Watercolour", a: "a watercolour painting", how: "translucent washes, soft blooms of pigment, diffuse edges and textured paper that shines through" },
    Medium { name: "Gouache", a: "a gouache painting", how: "flat, matt, opaque colours, simple shapes and dry brush marks" },
    Medium { name: "Pastel", a: "a pastel drawing", how: "powdery pigment, visible strokes, soft edges and textured paper" },
    Medium { name: "Pencil drawing", a: "a pencil drawing", how: "visible graphite strokes, light hatching and textured paper, in grey only" },
    Medium { name: "Charcoal", a: "a charcoal drawing", how: "deep black strokes, smudged shadows and erased highlights, in black and white only" },
    Medium { name: "Ink drawing", a: "an ink drawing", how: "clean black lines, bold contours and hatched shadows on white paper" },
    Medium { name: "Comic", a: "a comic-book drawing", how: "bold ink outlines, flat colours, graphic shadows and a fine halftone pattern" },
    Medium { name: "Anime", a: "a frame of a hand-drawn anime film", how: "clean, expressive lines, cel shading and a painted background" },
    Medium { name: "Digital painting", a: "a digital painting", how: "smooth, painted shapes, controlled light and fine painted detail" },
    Medium { name: "3D render", a: "a 3D render of an animated film", how: "rounded, modelled forms, polished materials and soft light" },
    Medium { name: "Clay", a: "a photo of a clay animation set", how: "everybody and everything is modelled in clay by hand, with fingerprints and small uneven spots" },
    Medium { name: "Papercut", a: "a papercut picture", how: "stacked layers of cut paper, clean edges and small shadows between the layers" },
    Medium { name: "Linocut", a: "a linocut print", how: "carved lines, rough edges, few flat colours and the texture of printing ink" },
    Medium { name: "Collage", a: "a paper collage", how: "torn paper, printed textures, painted marks and overlapping edges" },
    Medium { name: "Pixel art", a: "pixel art", how: "clearly visible square pixels, hard edges and a small palette" },
];

impl Medium {
    pub fn called(name: &str) -> Option<&'static Self> {
        MEDIA.iter().find(|m| m.name == name)
    }

    /// A scene is one already, so it takes no step of its own.
    pub fn is_photo(&self) -> bool {
        self.name == "Photograph"
    }

    /// For the words of the scene.
    pub fn says(&self) -> String {
        format!(" The whole image is {}: {}.", self.a, self.how)
    }
}

/// A style that was picked.
#[derive(Clone, Debug, PartialEq)]
pub struct Styled {
    pub name: &'static str,
    /// The words that make it.
    pub words: String,
    /// How many times they count.
    pub strength: f64,
}

impl Blend {
    /// The medium, if it takes a step of its own at the end.
    pub fn remade(&self) -> Option<&'static Medium> {
        self.medium.filter(|m| !m.is_photo() || !self.styles.is_empty())
    }

    /// The styles of each image to make. Without any there is one image, as it is.
    pub fn takes(&self) -> Vec<&[Styled]> {
        if self.mix || self.styles.len() < 2 { vec![&self.styles] } else { self.styles.chunks(1).collect() }
    }
}

pub struct Lora {
    pub path: PathBuf,
    pub name: String,
    /// What to say so that it does something.
    pub triggers: Vec<String>,
}

impl Lora {
    /// How a scene names it.
    fn file(&self) -> String {
        refmods::file_name(&self.path)
    }
}

/// The words, the pictures and the LoRAs with their strengths.
type Anew = (String, Vec<PathBuf>, Vec<(PathBuf, f64)>);

/// What the model paints for one layer: an image for a wall or the ground, a finished object, or
/// what was behind something that is taken out of its picture.
pub struct Fill {
    pub words: String,
    /// What it starts from, and where it paints.
    pub picture: Option<PathBuf>,
    pub painted: Option<Painted>,
    pub size: Option<Size>,
    /// The model that is best at it, if not the one that blends.
    pub family: Option<Family>,
    /// Not the one of the image it starts from, even if the user keeps the seed: with the same
    /// noise, parts of that image stay as they were.
    pub new_seed: bool,
}

/// How an image for something flat is asked for.
fn flat_of(l: &Layer, [w, h]: [f32; 2]) -> String {
    let what = l.who.trim().trim_end_matches('.');
    let (from, not) = match (l.solid.map(|s| s.form), l.ground) {
        (Some(Form::Area), _) | (_, Some(_)) => ("from straight above, like a map", "no horizon, no walls and no feet"),
        _ => ("straight from the front", "no ground, no sky"),
    };
    let metres = |v: f32| format!("{}", (v * 10.0).round().max(1.0) / 10.0);
    let mut first = what.chars();
    let what: String = first.next().into_iter().flat_map(char::to_uppercase).chain(first).collect();
    format!("{what}, seen flat and {from}. It fills the whole picture from edge to edge, and the picture shows {} by {} metres of it. Only this surface: {not}, nothing in front of it, no frame, no perspective. Soft, even light without shadows, sharp from corner to corner.", metres(w), metres(h))
}

/// How a background is asked for. Whoever stands in front of it comes later.
fn backdrop_of(place: &str, scene: &Scene) -> String {
    let place = place.trim_end_matches('.');
    let mut words = format!("{}{}. ", place.chars().next().into_iter().flat_map(char::to_uppercase).collect::<String>(), place.chars().skip(1).collect::<String>());
    words += "This is the empty background for a scene: a wide view with free, open space on the ground in the foreground and in the middle, where nobody and nothing stands. Any people are small and far away.";
    // Mannequins stand on a ground that the camera sees from its own height.
    if scene.has_set() {
        let at = match scene.eye.skyline() / scene.size.h as f32 {
            y if y < 0.15 => "The camera looks down, so the horizon, or the eye level indoors, is at the upper edge of the picture or above it.",
            y if y < 0.42 => "The horizon, or the eye level indoors, is in the upper third of the picture.",
            y if y < 0.58 => "The horizon, or the eye level indoors, is in the middle of the picture.",
            y if y < 0.85 => "The horizon, or the eye level indoors, is in the lower third of the picture.",
            _ => "The camera looks up, so the horizon, or the eye level indoors, is at the lower edge of the picture or below it.",
        };
        words = format!("{words} {at}");
    }
    words + " Sharp from front to back, with fine, real detail."
}

/// A place from the Character panel, as a thing and not as where somebody is.
fn as_place(words: &str) -> &str {
    ["inside ", "in ", "at ", "on ", "along "].iter().find_map(|p| words.strip_prefix(p)).unwrap_or(words)
}

/// The places of the Character panel. What is clicked replaces the words.
fn places(ui: &mut egui::Ui, who: &mut String) {
    choice(ui, "Place", |ui| {
        let all = character::choices("setting");
        let now = all.iter().copied().find(|p| as_place(p) == who.trim());
        let button = dropdown(ui, now.map_or("Choose one", as_place), if now.is_some() { theme::TEXT } else { theme::MUTED });
        let id = button.id.with("search");
        let shown = Popup::menu(&button).close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside).align(egui::RectAlign::LEFT_START).gap(6.0).show(|ui| {
            ui.set_width(420.0);
            let old = ui.data(|d| d.get_temp::<String>(id));
            let mut search = old.clone().unwrap_or_default();
            let edit = egui::TextEdit::singleline(&mut search).hint_text("Search").desired_width(f32::INFINITY).margin(egui::Margin::symmetric(10, 8));
            let edit = ui.add(edit.background_color(theme::RAISED));
            if old.is_none() {
                edit.request_focus();
            }
            let words = search.to_lowercase();
            ui.data_mut(|d| d.insert_temp(id, search));
            egui::ScrollArea::vertical().max_height(360.0).show(ui, |ui| {
                ui.spacing_mut().item_spacing.y = 0.0;
                for p in all.iter().copied().filter(|p| words.split_whitespace().all(|w| p.to_lowercase().contains(w))) {
                    if choice_row(ui, as_place(p), "", now == Some(p)).on_hover_text(p).clicked() {
                        *who = as_place(p).to_string();
                        ui.close();
                    }
                }
            });
        });
        if shown.is_none() {
            ui.data_mut(|d| d.remove::<String>(id));
        }
    });
}

/// An image with nothing where the mask is black. Its edge loses the last of the background.
fn without_back(img: &image::RgbImage, mask: &GrayImage) -> RgbaImage {
    let (w, h) = img.dimensions();
    let resized;
    let mask = if mask.dimensions() == (w, h) { mask } else { resized = image::imageops::resize(mask, w, h, image::imageops::FilterType::Triangle); &resized };
    // The model's own grey.
    let back = img.get_pixel(w / 50, h / 50).0;
    RgbaImage::from_fn(w, h, |x, y| {
        let (p, a) = (img.get_pixel(x, y).0, mask.get_pixel(x, y).0[0]);
        let clear = 1.0 - a as f32 / 255.0;
        let [r, g, b] = if a > 250 { p } else { [0, 1, 2].map(|c| ((p[c] as f32 - back[c] as f32 * clear) / (1.0 - clear).max(0.05)).clamp(0.0, 255.0) as u8) };
        image::Rgba([r, g, b, a])
    })
}

/// How the grey shape becomes an object.
fn object_of(what: &str, form: Form) -> String {
    let what = what.trim().trim_end_matches('.');
    let name = form.name().to_lowercase();
    format!("Turn the grey {name} into {what} with its real material and details, at the same place, as large, and in the same perspective.{} It is the only thing in the picture. The background stays plain light grey, without a shadow. A sharp, detailed photo in soft, even light.", gone(what, &name))
}

/// Klein set a bench beside its box, which had become a block of concrete.
fn gone(what: &str, name: &str) -> String {
    let hard = ["stone", "concrete", "brick", "rock", "marble", "granite"].iter().any(|w| what.to_lowercase().contains(w));
    format!(" It takes the place of the whole grey {name}: nothing of the {name} is left{}.", if hard { "" } else { ", neither as concrete nor as stone" })
}

/// As large as one good image is, in this shape.
fn size_of([w, h]: [f32; 2]) -> Size {
    let k = (1.2e6 / (w * h)).sqrt();
    crate::sizes::custom((w * k) as u32, (h * k) as u32)
}

/// For a hole that is closed already, but not as sharp as the rest.
const SHARPEN: &str = "In <image_1>, one part of the background was repaired and is a little blurry and patchy there. Paint that part again with the same surface as right beside it on its left and right, with the same colour, brightness, pattern, sharpness and grain, so that nobody can tell where it was. It stays empty background: no person, no figure, no new object, no shadow. Everything else stays as it is.";
/// How far around a thing its background is made new, too: its shadow and the last of its edge.
const HOLE: f32 = 0.02;
/// What a picture for the model has at most on its longer side.
const SHOT: u32 = 1536;
/// What the grey shapes are for.
const SHAPES: &str = "The grey shapes only stand in, too: turn each into the real thing that it stands for, with its real material, at the same place, as large, and in the same perspective. Nothing grey is left of them.";
/// The place for buttons at the lower edge of the stage.
pub const STRIP: f32 = 50.0;

/// How wide a seamless texture or a photo of a floor is at first, in metres.
const TILE: f32 = 2.0;

/// The width of the buttons beside the words.
const ENHANCE: f32 = 112.0;

const FRESH: &str = "Make one new image, a real scene in which all of this comes together:";
const FRESH_KEEP: &str = "People keep their faces, hair, bodies and clothes, and things keep their shape and colours. But everything has a new place, a new pose and a new angle that fit the scene, in one light for all. Of a cut-out, only the one in front counts, not what is blurred behind. A name is only a name: nothing else of that name appears. It is no collage.";

/// What the painting window is open for.
#[derive(Clone, Copy, PartialEq)]
enum Why {
    Cut,
    /// It goes away, or it becomes a layer of its own.
    Take { lift: bool },
}

/// What is asked of the model that blends.
fn wish(words: &str, people: &str, family: Family, light: Light) -> String {
    let words = words.split_whitespace().collect::<Vec<_>>().join(" ");
    let light = if family.is_klein() { light.words() } else { "" };
    [BLEND, KEEP, people, light, &words].into_iter().filter(|w| !w.is_empty()).collect::<Vec<_>>().join(" ")
}

/// How much of the finished scene may change for its style, as in a remix. With Qwen Image, 0.75
/// showed nothing of a style and 0.85 left a watercolour a photo, and at 0.95 everybody still
/// stood where they were.
pub const HELD: f64 = 0.95;

/// The words of a style without what they say about where things stand and how near they are. In a
/// finished scene that is settled, and "centered frames using wide shots" moved people away.
pub fn only_look(words: &str) -> String {
    const PLACES: [&str; 14] = ["composition", "framing", "framed", "centered", "centred", "wide shot", "close-up", "closeup", "camera angle", "viewpoint", "symmetr", "rule of thirds", "negative space", "foreground"];
    let places = |part: &str| {
        let part = part.to_lowercase();
        PLACES.iter().any(|p| part.contains(p))
    };
    let mut all = Vec::new();
    for sentence in words.trim().trim_end_matches(['.', ',', ' ']).split(". ") {
        // Some of them are lists with a name: "Composition: ...". The name alone tells enough.
        let (name, rest) = sentence.split_once(": ").filter(|(n, _)| n.len() < 40).unwrap_or(("", sentence));
        if places(name) {
            continue;
        }
        let kept: Vec<&str> = rest.split("; ").map(|p| p.trim()).filter(|p| !places(p)).collect();
        let kept = if kept.len() == rest.split("; ").count() && !places(rest) { rest.to_string() } else { kept.join("; ") };
        let kept = if places(&kept) { String::new() } else { kept };
        // A long list with commas loses only what is about places.
        let kept = if kept.is_empty() && !rest.contains("; ") { rest.split(", ").filter(|p| !places(p)).collect::<Vec<_>>().join(", ") } else { kept };
        if !kept.is_empty() {
            all.push(if name.is_empty() { kept } else { format!("{name}: {kept}") });
        }
    }
    if all.is_empty() { words.trim().trim_end_matches(['.', ',', ' ']).into() } else { all.join(". ") }
}

/// A step that only changes the light, for a model that leaves everybody in the light of their
/// own photo while it puts them together.
pub fn relit(light: Light) -> String {
    let how = match light {
        Light::Strong => "The light is dramatic: deep shadows, and strong coloured light on the edges of hair, shoulders, arms and clothes.",
        _ => "The light is natural and believable.",
    };
    format!("Relight <image_1>. The people and things in front were photographed somewhere else in flat light, and look pasted on. Light them only with what already shines in this place, just as bright as it is there. No lamp is added or switched on. The side that faces a light takes on its brightness and its colour, the side that is turned away falls into shadow, and a light behind them draws a rim along hair and shoulders. Skin, hair and clothes are as bright or as dark as anything else at that spot, with the colour of the surroundings on them, and soft shadows and reflections lie where they touch the ground. {how} It is one photo, taken at this place in one shot. Only the light changes: the same people with the same faces, hair, clothes and poses, at the same place and as large, and the same background.")
}

/// The last step: a finished scene in another style. It is for all of the image, or people would
/// stay photographs in a painting.
pub fn restyled(looks: &[Styled], medium: Option<&Medium>) -> String {
    let each: Vec<&str> = looks.iter().map(|l| l.words.as_str()).collect();
    let how = if each.len() > 1 { "in one style that mixes these" } else { "in one style" };
    let style = format!("{how}: {}.", each.join("; "));
    const SAME: &str = "Everything in it stays where it is and as large: the same people with the same faces, hair, clothes and poses, the same objects, the same place and the same view. Nobody comes nearer, moves away or moves to the middle, and whoever is cut off by the edge of the image stays cut off there.";
    let Some(Medium { a, how, .. }) = medium else {
        return format!("Make <image_1> again in another style. {SAME} Only the style changes. The whole new image, with its people, its objects and its background, is made {style}");
    };
    let mut words = format!("Make <image_1> again as {a}. {SAME} Only what it is made with changes. The whole new image is {a}, the faces, the skin, the hair and the clothes of the people just like the objects and the background: {how}.");
    if !each.is_empty() {
        words += &format!(" It is made {style} Whatever that style is usually made with, this image is {a}.");
    }
    words
}

/// The mannequins that can be seen, from left to right.
fn mannequins(scene: &Scene) -> Vec<(&Layer, Figure)> {
    let mut all: Vec<_> = scene.layers.iter().filter(|l| l.shown && l.opacity > 0.0).filter_map(|l| Some((l, l.figure?))).collect();
    all.sort_by(|a, b| a.0.place.at[0].total_cmp(&b.0.place.at[0]));
    all
}

/// The same, and people in pictures who become somebody else. Those have no figure.
fn cast(scene: &Scene) -> Vec<(&Layer, Option<Figure>)> {
    let mut all: Vec<_> = scene.layers.iter().filter(|l| l.shown && l.opacity > 0.0 && (l.figure.is_some() || l.is_recast())).map(|l| (l, l.figure)).collect();
    all.sort_by(|a, b| a.0.place.at[0].total_cmp(&b.0.place.at[0]));
    all
}

fn of_file<'a>(file: &Option<String>, refmods: &'a [RefMod]) -> Option<&'a RefMod> {
    refmods.iter().find(|r| Some(refmods::file_name(&r.file)) == *file)
}

/// Where the lower edge of the image cuts somebody off, if it does. A model that is asked for
/// shoes, or only sees legs that end somewhere, steps back until the feet are in the image.
fn cut_at(scene: &Scene, l: &Layer, figure: &Figure) -> Option<&'static str> {
    let below = |j: fn(usize) -> Joint| (0..2).all(|i| l.of_picture(figure.joint(j(i)))[1] > scene.size.h as f32);
    match () {
        _ if l.of_picture(figure.joint(Joint::Hips))[1] > scene.size.h as f32 => Some("above the hips"),
        _ if below(Joint::Knee) => Some("at the thighs"),
        _ if below(Joint::Foot) => Some("at the shins"),
        _ => None,
    }
}

/// Hands that their own body hides, in a sentence. Models like to bring them out to the front.
fn behind(l: &Layer, figure: &Figure, who: &str) -> String {
    let mut hidden = [figure.hides(0), figure.hides(1)];
    // In a mirrored picture the left hand is the right one.
    if l.place.flip {
        hidden.swap(0, 1);
    }
    let at = |back: bool| if back { "behind the back" } else { "behind the body" };
    match hidden {
        [Some(a), Some(b)] => format!(" {who} keeps both hands {}: the body hides them, and they can't be seen.", at(a && b)),
        [Some(a), None] => format!(" {who} keeps the left hand {}: the body hides it, and it can't be seen.", at(a)),
        [None, Some(b)] => format!(" {who} keeps the right hand {}: the body hides it, and it can't be seen.", at(b)),
        _ => String::new(),
    }
}

/// Whom the edge cuts off and whose hands are hidden, in sentences.
fn edges(scene: &Scene) -> String {
    let all = mannequins(scene);
    let one = all.len() == 1;
    let count = all.len();
    let each = all.into_iter().enumerate().filter_map(|(i, (l, f))| {
        let who = match i {
            _ if one => "The person",
            0 => "The person on the left",
            i if i + 1 == count => "The person on the right",
            _ => "The person in between",
        };
        let hands = behind(l, &f, who).trim().to_string();
        let Some(at) = cut_at(scene, l, &f) else { return Some(hands).filter(|h| !h.is_empty()) };
        Some(format!("{who} is close to the camera, and the lower edge of the image cuts them off {at}: the feet and shoes are outside of the image and can't be seen, whatever else is said about them. {hands}").trim_end().to_string())
    });
    each.collect::<Vec<_>>().join(" ")
}

/// Says who they are, in words. Those with a RefMod become somebody of that kind first.
fn people(scene: &Scene, refmods: &[RefMod]) -> String {
    let all = mannequins(scene);
    if all.is_empty() {
        return String::new();
    }
    let count = all.len();
    let one = count == 1;
    // Their feet are bare like the mannequins' otherwise.
    let bare = all.iter().any(|(l, f)| l.who.to_lowercase().contains("bare") || cut_at(scene, l, f).is_some());
    let mut text = format!("The grey mannequin{} only {} in: turn {} into a real person with skin, hair on the head, a face of their own, and clothes{} instead of the grey suit, in exactly the same pose, at the same place and as large. Nothing of the mannequin{} is left. Shadows are only those that the light of this place makes.", if one { "" } else { "s" }, if one { "stands" } else { "stand" }, if one { "it" } else { "each of them" }, if bare { "" } else { " and shoes" }, if one { "" } else { "s" });
    for (i, (l, figure)) in all.into_iter().enumerate() {
        let cast = of_file(&l.cast, refmods);
        let words = l.who.trim().trim_end_matches('.');
        // The shape says something, too.
        let shape = match cast.and_then(|r| r.whom) {
            Some(Whom::Woman) => "a woman",
            Some(Whom::Man) => "a man",
            None if figure.age < 0.5 => "a child",
            None if figure.shape > 0.6 => "a woman",
            None if figure.shape < 0.25 => "a man",
            None => "",
        };
        // Small in the image, and hard to make out in grey.
        let points = match (0..2).filter(|i| figure.pose.is_pointing(*i)).count() {
            0 => "",
            1 => " One hand points with a straight index finger, and its other fingers are closed.",
            _ => " Both hands point with a straight index finger, and the other fingers are closed.",
        };
        let face = face_of(l);
        // Qwen Image let them keep the grey suit if nothing else was named.
        let clothes = match l.wears.is_some() || names_clothes(words) {
            true => "",
            false if words.is_empty() => " The tight grey suit is gone: they wear loose ordinary clothes in other colours that suit this place, such as a shirt with buttons and long trousers, with folds and seams.",
            false => " The tight grey suit is gone: they wear loose clothes in other colours that suit who they are and this place, with folds and seams.",
        };
        let who = match (words, shape, cast) {
            ("", "", None) => "a person".into(),
            ("", "", Some(_)) => "a person".to_string(),
            ("", shape, _) => shape.to_string(),
            (words, _, None) => words.to_string(),
            (words, shape, Some(_)) => format!("{}, {words}", if shape.is_empty() { "a person" } else { shape }),
        };
        let place = match (i, count) {
            (_, 1) => "The mannequin".to_string(),
            (0, _) => "The mannequin on the left".into(),
            (i, n) if i + 1 == n => "The mannequin on the right".into(),
            (_, 3) => "The mannequin in the middle".into(),
            (i, _) => format!("Mannequin number {} from the left", i + 1),
        };
        text += &format!(" {place} is {who}.{clothes}{points}{face}");
    }
    let edges = edges(scene);
    if !edges.is_empty() {
        text += &format!(" {edges}");
    }
    text
}

/// A sentence about the face of a mannequin, if there is something to say.
fn face_of(l: &Layer) -> String {
    let mien = l.mien.trim().trim_end_matches('.');
    if mien.is_empty() || l.figure.is_none() { String::new() } else { format!(" The expression on the face: {mien}.") }
}

/// Where a layer is, for somebody who looks at the image.
fn place_of(scene: &Scene, l: &Layer) -> &'static str {
    let c = l.corners();
    let wide = scene.size.w as f32;
    // Only the part inside the image counts.
    let (from, to) = c.iter().fold((f32::MAX, f32::MIN), |(a, b), p| (a.min(p[0]), b.max(p[0])));
    let (from, to) = (from.clamp(0.0, wide) / wide, to.clamp(0.0, wide) / wide);
    match (from + to) / 2.0 {
        _ if to - from > 0.8 => "across the image",
        m if m < 0.38 => "on the left",
        m if m > 0.62 => "on the right",
        _ => "in the middle",
    }
}

/// What a model that only reads words has to know about the scene to write about it.
fn facts(scene: &Scene, refmods: &[RefMod], fresh: bool) -> String {
    let mut all = Vec::new();
    for l in scene.layers.iter().filter(|l| l.shown && l.opacity > 0.0) {
        let words = l.who.trim().trim_end_matches('.');
        let place = if fresh { String::new() } else { format!(" {}", place_of(scene, l)) };
        let is = |thing: &str| if words.is_empty() { String::new() } else { format!("- The {thing} is {words}.") };
        let fact = match (&l.figure, l.solid.map(|s| s.form), l.ground) {
            (Some(_), ..) => {
                let name = of_file(&l.cast, refmods).map_or("", |r| r.name.as_str());
                let mien = l.mien.trim().trim_end_matches('.');
                let who = [name, words, mien].into_iter().filter(|w| !w.is_empty()).collect::<Vec<_>>().join(", ");
                format!("- A person{place}{}{who}.", if who.is_empty() { "" } else { ": " })
            }
            (_, Some(Form::Area), _) => is(&format!("area on the ground{place}")),
            (_, Some(Form::Wall | Form::Panel), _) => is(&format!("wall{place}")),
            (_, Some(_), _) => is(&format!("object{place}")),
            (.., Some(_)) => is("ground"),
            _ if l.cut.is_none() && scene.layers.first().is_some_and(|b| b.id == l.id) => is("background"),
            _ => is(&format!("picture{place}")),
        };
        if !fact.is_empty() {
            all.push(fact);
        }
    }
    all.join("\n")
}

/// The instructions for enhancing the words of a scene. The words follow them.
fn task(facts: &str, fresh: bool, styled: bool) -> String {
    let known = if facts.is_empty() { String::new() } else { format!("\n\nWHAT IS IN THE SCENE:\n{facts}") };
    let way = if fresh {
        "The people and things listed come together in one new image. Say what they do, where they are, how they stand to each other and from where they are seen, as the user's words ask."
    } else {
        "The people and things listed already have their place, their size and their pose in a sketch, and keep them. Write about who and what they are, the place, the weather, the light and the mood. Leave poses, movements, sizes, camera angles and the order of things to the sketch."
    };
    let medium = if styled {
        "A style is added later: name a medium or a style only if the user's words do."
    } else {
        "Begin with the medium, such as a photograph or an oil painting, in the user's own words for it, and take a photograph if they name none."
    };
    format!("You write the description of a scene for an image model. Turn the user's words into one paragraph of plain English, between 40 and 80 words.\n\n{way}\n\nKeep every subject, name, colour and place in the user's words and in the list, exactly as they are. Use only the people, animals and objects named there, and as many of them as there are. If the place is named nowhere, write only about the light and the mood. Say what the surfaces are made of and what the light does on them. {medium} Words that shall be read in the picture stand in double quotes.\n\nWrite ordinary sentences: only what can be seen, never what is missing. Write only the paragraph, with no title, list, label or remark.{known}\n\nTHE USER'S WORDS:")
}

/// Says what the images, the shapes and the ground are, as far as the user did.
fn things(scene: &Scene) -> String {
    let mut all = Vec::new();
    let mut grey = Vec::new();
    let mut done = Vec::new();
    for (i, l) in scene.layers.iter().enumerate().filter(|(_, l)| l.shown && l.opacity > 0.0 && l.figure.is_none()) {
        let what = l.who.trim().trim_end_matches('.');
        let place = place_of(scene, l);
        match (l.solid, l.ground) {
            _ if scene.is_finished(l) => {
                let name = match (l.solid.map(|s| s.form), l.ground) {
                    (_, Some(_)) => "ground".to_string(),
                    (Some(Form::Area), _) => format!("area on the ground {place}"),
                    (Some(Form::Wall | Form::Panel), _) => format!("wall {place}"),
                    _ => format!("object {place}"),
                };
                done.push(if what.is_empty() { format!("the {name}") } else { format!("the {name}, which is {what}") });
            }
            (Some(solid), _) => {
                let name = match solid.form {
                    Form::Area => "area on the ground".to_string(),
                    form => form.name().to_lowercase(),
                };
                let whole = match solid.form {
                    _ if what.is_empty() => String::new(),
                    Form::Wall | Form::Panel | Form::Area => String::new(),
                    _ => gone(what, &name),
                };
                let what = if what.is_empty() { "whatever fits the scene there" } else { what };
                grey.push(format!("The grey {name} {place} is {what}.{whole}"));
            }
            (_, Some(Ground::Solid)) => grey.push(format!("The grey ground is {}.", if what.is_empty() { "a ground that fits the scene" } else { what })),
            _ if what.is_empty() => {}
            _ if l.is_blank() => grey.push(format!("All the plain grey behind them is the background: {what}.")),
            (_, Some(_)) => all.push(format!("The ground is {what}.")),
            _ if i == 0 && l.cut.is_none() => all.push(format!("The background is {what}.")),
            _ => all.push(format!("What stands {place} in front of the background is {what}.")),
        }
    }
    if !done.is_empty() {
        all.push(format!("Already finished: {}. Keep the material, the pattern and the perspective there exactly as they are. But they were photographed in plain, even light that does not belong to this scene: make them exactly as bright or as dark, and as wet or as dry, as the place around them, with its light, reflections and shadows on them.", done.join("; ")));
    }
    if !grey.is_empty() {
        all.push(SHAPES.into());
        all.append(&mut grey);
    }
    all.join(" ")
}

/// One person in the finished image, who then becomes the one of a RefMod. Two at once got mixed
/// up, and only with its own part of the image did Klein get the face right.
pub struct Role {
    pub words: String,
    /// Those of the RefMods, after the image itself.
    pub pictures: Vec<PathBuf>,
    /// Only for this one.
    pub lora: Option<(PathBuf, f64)>,
    pub painted: Painted,
}

/// Before what is asked for if a picture has a grey head instead of the old one.
const STAND: &str = "In <image_1> a grey dummy head, or a blur, and grey skin stand in for somebody who isn't painted yet. ";

/// Who stands in a picture for the people in it, while they become somebody else: no hair, no
/// face of their own and no colour, but a head that looks the same way. See `Painted::stand`.
fn stand_in(picture: &RgbImage, bare: &GrayImage, head: Option<&GrayImage>, people: &[Person]) -> RgbaImage {
    let (w, h) = picture.dimensions();
    let nothing = GrayImage::new(w, h);
    let head = head.unwrap_or(&nothing);
    let rows: Vec<u32> = head.enumerate_pixels().filter(|p| p.2.0[0] > 100).map(|p| p.1).collect();
    let high = rows.iter().max().zip(rows.iter().min()).map_or(0, |(b, t)| b - t);
    // Loose hair and soft edges, too.
    let sharp = |m: &GrayImage, least: u8| GrayImage::from_fn(w, h, |x, y| image::Luma([if m.get_pixel(x, y).0[0] > least { 255 } else { 0 }]));
    let head = scene::grown(&sharp(head, 60), (high as f32 * 0.05).round() as i64);
    // Never on the clothes: a grey edge there became a grey hem in the new image.
    let mut dressed = sharp(bare, 150);
    image::imageops::invert(&mut dressed);
    let mut bare = scene::grown(&dressed, (h as f32 * 0.003).round() as i64);
    image::imageops::invert(&mut bare);
    let mut out = RgbaImage::from_fn(w, h, |x, y| image::Rgba([head.get_pixel(x, y).0[0], bare.get_pixel(x, y).0[0], 0, 0]));
    let mut scene = Scene::default();
    scene.size = Size { w, h };
    let id = scene.add(String::new(), RgbaImage::new(w, h));
    // The largest is in front.
    for p in people.iter().rev() {
        let f = posed(&Figure::new(figure::pose(0).0), p);
        let Some(l) = scene.cover(id, String::new(), f, &same_places(&f, p)).and_then(|id| scene.layer(id)) else { continue };
        let bust = l.figure.unwrap_or(f).bust();
        for (x, y, p) in out.enumerate_pixels_mut().filter(|(_, _, p)| p.0[0] > 0) {
            if let Some(q) = l.pixel_in([x as f32 + 0.5, y as f32 + 0.5]).map(|(x, y)| bust.get_pixel(x, y).0).filter(|q| q[3] > 0) {
                (p.0[2], p.0[3]) = (q[0], q[3]);
            }
        }
    }
    out
}

/// The room for the gallery, the settings and the window's own buttons.
const RIGHT_BUTTONS: f32 = 215.0;

/// How many pictures of a character go along.
const VIEWS: usize = 3;

/// What is asked for one of them. `faces` and `clothes`: how many pictures there are of each.
fn role(words: &str, whom: Option<Whom>, faces: usize, whole: bool, clothes: usize) -> String {
    let list = |from: usize, count: usize| {
        let all: Vec<String> = (from..from + count).map(|n| format!("<image_{n}>")).collect();
        match &all[..] {
            [before @ .., last] if !before.is_empty() => format!("{} and {last}", before.join(", ")),
            _ => all.concat(),
        }
    };
    const KEPT: &str = "Keep the pose, the place, the size, the direction of the head, the light and the background of <image_1>.";
    let mut text = if faces > 0 {
        let who = match whom {
            Some(Whom::Woman) => "woman",
            Some(Whom::Man) => "man",
            None => "person",
        };
        let all = list(2, faces);
        let same = if faces > 1 { " These are pictures of one and the same person." } else { "" };
        format!("Replace the person in the middle of <image_1> with the {who} shown in {all}.{same} {KEPT} The new person must be recognised at once: the same face, the same sex and age, the same hair in colour, length and curls, the same skin{} as in {all}.", if whole { ", body and clothes" } else { " and body" })
    } else if clothes == 0 {
        // Only a LoRA: its words are all that says who it is.
        let new = if words.is_empty() { "somebody else" } else { words };
        return format!("Replace the person in the middle of <image_1> with {new}. {KEPT} The new person must be recognised at once: the face, the hair, the skin and the body are those of {new}, and nothing of the old face is left.");
    } else {
        format!("Change only the clothes of the person in the middle of <image_1>. {KEPT} The person stays the same.")
    };
    if clothes > 0 {
        let all = list(2 + faces, clothes);
        text += &format!(" The person in the middle wears exactly the clothes shown in {all}, but is not a person from {all}.");
    }
    if !words.is_empty() {
        text += &format!(" In the new image this is {words}.");
        if faces > 0 && clothes == 0 && names_clothes(words) {
            text += &format!(" So the clothes are the ones that the person in <image_1> wears already, and not those in {}. Only take the person from there.", list(2, faces));
        }
    }
    text
}

/// The same for the head alone, once the rest is right.
fn head_role(whom: Option<Whom>, faces: usize) -> String {
    let who = match whom {
        Some(Whom::Woman) => "woman",
        Some(Whom::Man) => "man",
        None => "person",
    };
    let all: Vec<String> = (2..2 + faces).map(|n| format!("<image_{n}>")).collect();
    let all = all.join(" and ");
    format!("Give the person in <image_1> the head of the {who} shown in {all}: exactly the same face with the same eyes, eyebrows, nose, mouth, jaw and ears, the same age, the same skin with its marks, and the same hair in colour and cut. Anybody who knows this {who} recognises them at once. Keep the direction and the tilt of the head, its place and size, the neck, the clothes, the light and the background of <image_1>.")
}

/// Whether the head is only a small part of all that is painted.
fn is_small(head: &GrayImage, all: &GrayImage) -> bool {
    let high = |m: &GrayImage| {
        let on = |y: &u32| (0..m.width()).any(|x| m.get_pixel(x, *y).0[0] > 127);
        (0..m.height()).filter(on).count()
    };
    high(head) * 2 < high(all)
}

/// Whether the words say what somebody wears.
fn names_clothes(words: &str) -> bool {
    let words = format!(" {} ", words.to_lowercase());
    ["wear", "dress", "clothe", "outfit", "costume", "uniform", "suit", "shirt", "jacket", "coat", "skirt", "trousers", "jeans", "sweater", "hoodie", "shorts", " in a ", " in an "].iter().any(|w| words.contains(w))
}

/// The first pictures of a RefMod as files, for the model. Only the part that counts, if there is
/// a mask. Also whether all of them are whole.
fn views(refmod: &RefMod, most: usize, name: &str) -> Result<(Vec<PathBuf>, bool), String> {
    let pages = Album::open(&refmod.file)?.pages;
    let whole = pages.iter().take(most).all(|p| p.mask.is_none());
    let one = |(n, page): (usize, refmods::Page)| {
        let all = image::DynamicImage::ImageRgb8(page.picture).into_rgba8();
        let part = page.mask.and_then(|m| worker::only(&all, &m)).unwrap_or(all);
        let img = image::DynamicImage::ImageRgba8(part).into_rgb8();
        let file = store::home().join(format!("user/scene-{name}-{}.png", n + 1));
        store::write_png(&file, &img, img.width(), img.height(), "", "", "").map_err(|e| e.to_string())?;
        Ok(file)
    };
    Ok((pages.into_iter().take(most).enumerate().map(one).collect::<Result<_, String>>()?, whole))
}

const CUTS: [(Wanted, &str); 5] = [(Wanted::People, "The person"), (Wanted::Head, "Face and hair"), (Wanted::Face, "Only the face"), (Wanted::Hair, "Only the hair"), (Wanted::Clothes, "Only the clothes")];

/// How a layer looks on the stage, and what it was made from.
struct Look {
    from: (usize, usize, [u32; 4]),
    small: Layer,
    soft: f32,
    texture: TextureHandle,
}

#[derive(Clone, Copy, PartialEq)]
enum Part {
    Inside,
    Corner,
    Turn,
    /// Of a mannequin.
    Joint(Joint),
    /// Of something drawn with corners.
    Vertex(usize),
    Horizon,
}

/// What the pointer holds: the layer as it was, and where it was taken.
struct Grab {
    layer: Layer,
    part: Part,
    from: [f32; 2],
}

/// The image that was made of the scene.
struct Made {
    texture: TextureHandle,
    file: Option<PathBuf>,
}

type Read = Result<(String, RgbaImage), String>;
/// Without a file it is the last one, which comes back by itself.
type Opened = (Option<PathBuf>, Result<Scene, String>);
/// Paints how far a new image is.
type Making<'a> = Option<&'a dyn Fn(&egui::Painter, Rect)>;

/// The mannequin that a card from a drawer is for.
pub struct Target {
    id: u64,
    pub name: String,
    /// Its shape in words, to dress.
    pub shape: &'static str,
    pub whom: Option<Whom>,
    pub cast: Option<String>,
    pub wears: Option<String>,
}

/// How the camera follows the pointer.
#[derive(Clone, Copy, Default, PartialEq)]
enum Way {
    #[default]
    Around,
    Aside,
    Nearer,
}

/// The words of the scene while and after a model enhances them.
#[derive(Default)]
struct Writing {
    /// Somebody pressed the button: what the model gets.
    ask: Option<Ask>,
    /// The user's own words, and what became of them once that is ready.
    own: Option<(String, Option<String>)>,
}

/// What a model needs to write the words of a scene.
pub struct Ask {
    pub task: String,
    pub idea: String,
}

#[derive(Default)]
pub struct Studio {
    scene: Scene,
    /// Its file, once it has one.
    file: Option<PathBuf>,
    pub words: String,
    pencil: Writing,
    /// As it was when the pointer let go the last time.
    settled: Scene,
    before: Vec<Scene>,
    after: Vec<Scene>,
    picked: Option<u64>,
    looks: BTreeMap<u64, Look>,
    grab: Option<Grab>,
    /// The corners that were clicked so far, for a piece of ground or a wall.
    pen: Option<(Form, Vec<[f32; 2]>)>,
    /// The pointer moves the camera, around this place.
    camera: Option<[f32; 3]>,
    /// What it does then.
    way: Way,
    /// The drag began where nothing can be moved, so it goes around the scene.
    roaming: bool,
    /// What a click picks, while a drag moves the picture behind it.
    tap: Option<u64>,
    /// The joint under the pointer.
    over: Option<Joint>,
    /// This mannequin was only drawn quickly while it moved.
    rough: Option<u64>,
    /// The new name of a layer, while it is typed.
    naming: Option<(u64, String)>,
    /// `None` fits the scene to its place.
    zoom: Option<f32>,
    offset: Vec2,
    /// How much of the stage a drawer takes from below, and how wide its tabs are.
    pub drawn: f32,
    pub tabs: f32,
    /// Where the stage was the last time.
    pub place: Option<Rect>,
    /// How large it was painted the last time, for a size like this.
    painted: (f32, Size),
    reading: Vec<Receiver<Read>>,
    opening: Option<Receiver<Opened>>,
    finder: Option<(u64, Masks)>,
    /// Looks for the face, the hair and the skin in a picture whose person becomes another.
    barer: Option<(u64, Leavings)>,
    /// Pictures in which nobody was found.
    nobody: Vec<u64>,
    /// Paints what was behind something in the picture of a layer, and where.
    closing: Option<(u64, GrayImage, Fills)>,
    /// The last hole that was closed.
    closed: Option<(u64, GrayImage)>,
    /// Looks for people in the picture of a layer, or in a photo for this mannequin.
    poses: Option<(u64, Poses)>,
    painter: Option<(u64, Painter, Why)>,
    cards: Cards,
    /// What the model should fill next, and the layer it does that for.
    fill: Option<Fill>,
    filling: Option<u64>,
    /// The side a finished object is seen from, until its background is cut away.
    side: Option<Side>,
    dressing: Option<(u64, Side, Masks)>,
    /// The model for walls, floors and objects, if it is not the one for the whole image.
    pub renders: Option<Family>,
    /// Layers that wait for an image of their own.
    waiting: Vec<u64>,
    /// The layers only show who and what is in a new scene.
    pub fresh: bool,
    made: Option<Made>,
    /// The button for its choices, which the app shows.
    pub upscaler: Option<egui::Response>,
    /// The name of a finished image that becomes a layer, which covers all of the scene.
    joins: Option<String>,
    /// The finished image that somebody wants in the chosen styles.
    pub restyle: Option<PathBuf>,
    /// The finished image that somebody wants larger.
    pub enlarge: Option<PathBuf>,
    /// The file of the last image of this scene, for the card of its recipe.
    last_made: Option<PathBuf>,
    /// The last scene was asked for.
    began: bool,
    /// When it changed, if that is not kept yet.
    changed: Option<Instant>,
    keeping: Option<Receiver<Result<(), String>>>,
    saving: Option<Receiver<Result<(), String>>>,
    /// Scenes in the folder, read when the menu opens.
    all: Option<Vec<(PathBuf, String, Option<TextureHandle>)>>,
    problem: Option<String>,
    said: Option<(&'static str, Instant)>,
    drawer: kitchen::Drawer,
    /// Where somebody new is put together.
    pub table: faces::Table,
    /// The recipe that the scene came from.
    recipe: Option<PathBuf>,
    /// The styles, the light and the model of a recipe that was opened just now.
    pub flavour: Option<Flavour>,
}

fn folder() -> PathBuf {
    store::home().join("user/scenes")
}

/// What is painted anew when this is taken out: a bit more than the thing itself.
fn hole_for(mask: &GrayImage) -> GrayImage {
    let far = (mask.width().max(mask.height()) as f32 * HOLE).ceil() as i64;
    scene::grown(&GrayImage::from_fn(mask.width(), mask.height(), |x, y| image::Luma([if mask.get_pixel(x, y).0[0] > 60 { 255 } else { 0 }])), far)
}

/// The scene that was there when the app was closed.
fn last() -> PathBuf {
    store::home().join("user/last.scene")
}

pub fn is_scene(file: &Path) -> bool {
    scene::is_json(file) || file.extension().is_some_and(|e| e.eq_ignore_ascii_case(ENDING))
}

/// Without what no file name may have.
fn file_name(name: &str) -> String {
    let name: String = name.chars().map(|c| if c.is_control() || "<>:\"/\\|?*".contains(c) { ' ' } else { c }).collect();
    let name = name.split_whitespace().collect::<Vec<_>>().join(" ");
    let name: String = name.trim_matches('.').chars().take(80).collect();
    if name.trim().is_empty() { "Scene".into() } else { name.trim().into() }
}

/// What a picture is called as a layer: the start of its prompt, if we made it.
fn name_for(file: &Path) -> String {
    let words = gallery::prompt_in(file).unwrap_or_default();
    let words: Vec<&str> = words.split_whitespace().take(4).collect();
    let name = if words.is_empty() { file.file_stem().unwrap_or_default().to_string_lossy().into_owned() } else { words.join(" ") };
    name.trim_end_matches([',', '.', ';', ':']).chars().take(40).collect()
}

fn rgb(picture: &RgbaImage) -> RgbImage {
    RgbImage::from_fn(picture.width(), picture.height(), |x, y| {
        // Where nothing is there may be any colour.
        let [r, g, b, a] = picture.get_pixel(x, y).0.map(u32::from);
        image::Rgb([r, g, b].map(|c| ((c * a + scene::BACK as u32 * (255 - a)) / 255) as u8))
    })
}

impl Studio {
    pub fn is_empty(&self) -> bool {
        !self.scene.layers.iter().any(|l| l.shown && l.opacity > 0.0)
    }

    pub fn size(&self) -> Size {
        self.scene.size
    }

    /// While this is open, it lies over everything.
    pub fn covers(&self) -> bool {
        self.painter.is_some() || self.table.open
    }

    /// What is asked of the model that blends.
    pub fn wish(&self, family: Family, light: Light, refmods: &[RefMod]) -> String {
        let who = [people(&self.scene, refmods), things(&self.scene)].into_iter().filter(|t| !t.is_empty()).collect::<Vec<_>>().join(" ");
        wish(&self.words, &who, family, light)
    }

    /// Who is cut off by the lower edge. Every step has to know, or they move back.
    pub fn edges(&self) -> String {
        edges(&self.scene)
    }

    /// What is changed afterwards, one after the other.
    pub fn roles(&self, refmods: &[RefMod], loras: &[Lora]) -> Result<Vec<Role>, String> {
        let mut all = Vec::new();
        for (i, (l, figure)) in cast(&self.scene).into_iter().enumerate() {
            let (cast, wears) = (of_file(&l.cast, refmods), of_file(&l.wears, refmods));
            let get = |r: Option<&RefMod>, most, name: &str| r.map_or(Ok((Vec::new(), true)), |r| views(r, most, &format!("{i}-{name}")));
            let ((mut pictures, whole), (clothes, _)) = (get(cast, VIEWS, "who")?, get(wears, 1, "wears")?);
            let lora = l.lora.as_ref().and_then(|(file, strength)| Some((loras.iter().find(|o| o.file() == *file)?, *strength as f64)));
            if pictures.is_empty() && clothes.is_empty() && lora.is_none() {
                continue;
            }
            if figure.is_none() && l.bare.is_none() && l.wears.is_none() {
                return Err(match &self.barer {
                    Some((_, f)) => format!("The person in {} is still being looked for: {}", l.name, f.words()),
                    None => format!("No face, hair or skin was found in {}. Take its RefMod and LoRA away to blend it as it is.", l.name),
                });
            }
            let own = l.who.trim().trim_end_matches('.');
            // Its trigger words are what a LoRA listens to.
            let own = &lora.iter().flat_map(|(l, _)| l.triggers.iter().map(String::as_str)).chain(Some(own).filter(|o| !o.is_empty())).collect::<Vec<_>>().join(", ");
            // Pictures of somebody new win over an old face. The words of a LoRA don't: then it
            // mustn't be seen.
            let stand = if cast.is_none() && lora.is_some() { self.scene.absent(l) } else { None };
            let words = role(own, cast.and_then(|r| r.whom), pictures.len(), whole && clothes.is_empty() && own.is_empty(), clothes.len());
            // In a whole body the face has too few pixels to look like anybody. So it's made once
            // more, from near by.
            let near = if pictures.is_empty() { None } else { self.scene.head(l).filter(|h| is_small(h, &self.scene.around(l))) }.map(|mask| {
                let mien = match (&l.absent, face_of(l)) {
                    (Some((_, m)), f) if f.is_empty() && !m.is_empty() => format!(" The expression on the face: {m}."),
                    (_, f) => f,
                };
                Role { words: head_role(cast.and_then(|r| r.whom), pictures.len()) + &mien, pictures: pictures.clone(), lora: lora.map(|(l, strength)| (l.path.clone(), strength)), painted: Painted { mask: Mask(mask), soft: 8.0, close: true, alone: true, stand: None } }
            });
            let front = if self.scene.is_covered(l) { " Whatever is in front of this person stays in front, exactly as it is, and hides the same parts of the new one." } else { "" };
            let face = match (face_of(l), pictures.is_empty()) {
                (f, _) if f.is_empty() => f,
                (f, true) => f,
                (f, false) => f + " Only the expression changes: every feature of the face stays that of the other images.",
            };
            let Some(figure) = figure else {
                let there = stand.is_some();
                let words = if there { STAND.to_string() + &words } else { words };
                let kept = if clothes.is_empty() { " The clothes stay exactly those of <image_1>, with the same folds, and the hands keep holding what they hold." } else { "" };
                let look = if let Some((_, mien)) = l.absent.as_ref().filter(|_| there) {
                    let mien = if mien.is_empty() { String::new() } else { format!(" The expression on the face: {mien}.") };
                    mien + " The head is turned and tilted just like the grey one. Nothing is grey or blurred any more: it is a real head with a face and hair of its own, and real skin of one colour on the face, the arms and the hands."
                } else { " The new face has the same expression and looks the same way as the face in <image_1>.".to_string() };
                pictures.extend(clothes);
                all.push(Role { words: words + kept + &look + front, pictures, lora: lora.map(|(l, strength)| (l.path.clone(), strength)), painted: Painted { mask: Mask(self.scene.around(l)), soft: 6.0, close: true, alone: true, stand: stand.map(Arc::new) } });
                all.extend(near);
                continue;
            };
            let edge = cut_at(&self.scene, l, &figure).map_or(String::new(), |at| format!(" The lower edge of the image cuts this person off {at}, and that stays so: the feet and shoes can't be seen."));
            let words = words + &face + &edge + &behind(l, &figure, "The person") + front;
            pictures.extend(clothes);
            all.push(Role { words, pictures, lora: lora.map(|(l, strength)| (l.path.clone(), strength)), painted: Painted { mask: Mask(self.scene.around(l)), soft: 6.0, close: true, alone: true, stand: None } });
            all.extend(near);
        }
        Ok(all)
    }

    /// The LoRA of the mannequin, if there is only one of them, and its trigger words.
    pub fn only_lora(&self, loras: &[Lora]) -> Option<((PathBuf, f64), String)> {
        let [(l, _)] = mannequins(&self.scene)[..] else { return None };
        Self::lora_of(l, loras)
    }

    /// The same for a finished scene, where somebody from a photo has become who they are, too.
    pub fn last_lora(&self, loras: &[Lora]) -> Option<(PathBuf, f64)> {
        let [(l, _)] = cast(&self.scene)[..] else { return None };
        Some(Self::lora_of(l, loras)?.0)
    }

    fn lora_of(l: &Layer, loras: &[Lora]) -> Option<((PathBuf, f64), String)> {
        let (file, strength) = l.lora.as_ref()?;
        let lora = loras.iter().find(|o| o.file() == *file)?;
        Some(((lora.path.clone(), *strength as f64), lora.triggers.join(", ")))
    }

    /// For a new scene: what to ask, the pictures it is about, and the LoRAs of its mannequins.
    pub fn anew(&self, by: &Blend, most: usize) -> Result<Anew, String> {
        let words = self.words.split_whitespace().collect::<Vec<_>>().join(" ");
        if words.is_empty() {
            return Err("Write below what happens in the new scene. The layers only show who and what is in it.".into());
        }
        // Flat grey behind a cut-out came back as a grey wall.
        let place = self.scene.layers.iter().find(|l| l.shown && l.opacity > 0.0).filter(|l| l.is_picture() && !l.is_blank() && l.cut.is_none()).map(|l| l.shot(64, None));
        let (mut shown, mut others, mut pictures, mut loras) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for (i, l) in self.scene.layers.iter().filter(|l| l.shown && l.opacity > 0.0).enumerate() {
            let who = l.who.trim().trim_end_matches('.');
            if l.is_blank() {
                if !who.is_empty() {
                    others.push(format!("the place, {who}"));
                }
                continue;
            }
            if l.solid.is_some() || l.ground.is_some() {
                if !who.is_empty() {
                    others.push(if l.ground.is_some() { format!("the ground, {who}") } else { who.to_string() });
                }
                continue;
            }
            if l.figure.is_none() {
                let file = store::home().join(format!("user/scene-part-{i}.png"));
                let img = l.shot(SHOT, place.as_ref());
                std::fs::create_dir_all(store::home().join("user")).map_err(|e| e.to_string())?;
                store::write_png(&file, &img, img.width(), img.height(), "", "", "").map_err(|e| e.to_string())?;
                pictures.push(file);
                let n = pictures.len();
                shown.push(if i == 0 && l.cut.is_none() { format!("the place in <image_{n}>") } else { format!("the one in <image_{n}>, called \"{}\"", l.name.trim()) } + &if who.is_empty() { String::new() } else { format!(" ({who})") });
                continue;
            }
            let mut who = who.to_string();
            if let Some((lora, strength)) = l.lora.as_ref().and_then(|(f, s)| Some((by.loras.iter().find(|o| o.file() == *f)?, *s))) {
                loras.push((lora.path.clone(), strength as f64));
                who = lora.triggers.iter().cloned().chain(Some(who).filter(|w| !w.is_empty())).collect::<Vec<_>>().join(", ");
            }
            let mut picture = |file: &Option<String>, what: &str| -> Result<Option<String>, String> {
                let Some(r) = of_file(file, &by.refmods) else { return Ok(None) };
                pictures.extend(views(r, 1, &format!("{i}-{what}"))?.0);
                Ok(Some(format!("<image_{}>", pictures.len())))
            };
            let (cast, wears) = (picture(&l.cast, "who")?, picture(&l.wears, "wears")?);
            let mut text = match (&cast, who.is_empty()) {
                (Some(p), true) => format!("the person in {p}"),
                (Some(p), false) => format!("the person in {p} ({who})"),
                (None, false) => who,
                (None, true) => "a person".into(),
            };
            if let Some(p) = wears {
                text += &format!(", who wears the clothes shown in {p}");
            }
            let mien = l.mien.trim().trim_end_matches('.');
            if !mien.is_empty() {
                text += &format!(", with this expression on the face: {mien}");
            }
            others.push(text);
        }
        if pictures.is_empty() && others.is_empty() {
            return Err("All layers are hidden. Show at least one.".into());
        }
        if pictures.len() > most {
            return Err(format!("This model takes at most {most} pictures for a new scene, and there are {}. Hide some layers with their eye.", pictures.len()));
        }
        shown.extend(others);
        Ok((format!("{FRESH} {}. {FRESH_KEEP} {words}", shown.join("; ")), pictures, loras))
    }

    /// What is to be filled next, if something is.
    pub fn next_fill(&mut self) -> Option<Fill> {
        while self.fill.is_none() && self.filling.is_none() && self.dressing.is_none() && !self.waiting.is_empty() {
            let id = self.waiting.remove(0);
            let Some(l) = self.scene.layer(id).filter(|l| !l.who.trim().is_empty()) else { continue };
            if l.backdrop.is_some() {
                self.fill = Some(Fill { words: backdrop_of(l.who.trim(), &self.scene.as_shot()), picture: None, painted: None, size: Some(self.scene.size), family: self.renders, new_seed: false });
                self.filling = Some(id);
                continue;
            }
            if let Some(metres) = l.plane() {
                self.fill = Some(Fill { words: flat_of(l, metres), picture: None, painted: None, size: Some(size_of(metres)), family: self.renders, new_seed: false });
                self.filling = Some(id);
            } else if let Some(solid) = l.solid {
                match self.alone(id) {
                    Ok((picture, side, size)) => {
                        self.fill = Some(Fill { words: object_of(&l.who, solid.form), picture: Some(picture), painted: None, size: Some(size), family: self.renders, new_seed: false });
                        (self.filling, self.side) = (Some(id), Some(side));
                    }
                    Err(e) => self.problem = Some(e),
                }
            }
        }
        if self.fill.is_none() && self.filling.is_none() && self.dressing.is_none() {
            return self.table.next();
        }
        self.fill.take()
    }

    /// A grey object on its own, as the camera of the image sees it.
    fn alone(&self, id: u64) -> Result<(PathBuf, Side, Size), String> {
        let scene = self.scene.as_shot();
        let block = scene.block(id).ok_or("It is hidden.")?;
        let near = "The camera is too close to it, or inside of it.";
        let [l, t, r, b] = block.room(&scene.eye).ok_or(near)?;
        let size = size_of([r - l, b - t]);
        let (img, side) = block.alone(&scene.eye, [size.w, size.h]).ok_or(near)?;
        let file = store::home().join("user/scene-object.png");
        std::fs::create_dir_all(store::home().join("user")).map_err(|e| e.to_string())?;
        store::write_png(&file, &img, size.w, size.h, "", "", "").map_err(|e| format!("The image could not be written: {e}"))?;
        Ok((file, side, size))
    }

    /// The walls, the ground and the objects that are described and still grey.
    fn grey(&self) -> Vec<u64> {
        let scene = self.scene.as_shot();
        scene.layers.iter().filter(|l| l.shown && (l.is_blank() || l.plane().is_some() || l.solid.is_some()) && !scene.is_finished(l) && !l.who.trim().is_empty() && !matches!(l.ground, Some(Ground::Lines | Ground::Clear | Ground::Shadows))).map(|l| l.id).collect()
    }

    /// The mannequin that is picked, or the only one.
    pub fn target(&self) -> Option<Target> {
        let mut all = self.scene.layers.iter().filter(|l| l.figure.is_some());
        let l = match self.picked.and_then(|id| self.scene.layer(id)).filter(|l| l.figure.is_some()) {
            Some(l) => l,
            None => all.next().filter(|_| all.next().is_none())?,
        };
        let f = l.figure?;
        let (shape, whom) = match f.shape {
            _ if f.age < 0.5 => ("a child", None),
            s if s > 0.6 => ("a woman", Some(Whom::Woman)),
            s if s < 0.25 => ("a man", Some(Whom::Man)),
            _ => ("a person", None),
        };
        Some(Target { id: l.id, name: l.name.clone(), shape, whom, cast: l.cast.clone(), wears: l.wears.clone() })
    }

    /// Who a mannequin becomes, in words.
    pub fn describe(&mut self, target: &Target, words: String) {
        if let Some(l) = self.scene.layer_mut(target.id) {
            l.who = words;
            (self.picked, self.made) = (Some(target.id), None);
        }
    }

    /// Gives a RefMod to a mannequin, or takes it off if it has that one. Says why if it can't.
    pub fn give(&mut self, target: &Target, file: &str, kind: Kind) -> Result<(), String> {
        let Some(l) = self.scene.layer_mut(target.id) else { return Ok(()) };
        let place = match kind {
            Kind::Character => &mut l.cast,
            Kind::Clothing => &mut l.wears,
            _ => return Err(format!("A RefMod for {} works in Canvas. A mannequin takes characters and clothes.", kind.name().to_lowercase())),
        };
        *place = if place.as_deref() == Some(file) { None } else { Some(file.into()) };
        (self.picked, self.made) = (Some(target.id), None);
        Ok(())
    }

    fn is_waiting(&self, id: u64) -> bool {
        self.filling == Some(id) || self.dressing.as_ref().is_some_and(|d| d.0 == id) || self.waiting.contains(&id) || self.closing.as_ref().is_some_and(|c| c.0 == id)
    }

    /// The last image did not come.
    pub fn failed(&mut self) {
        self.table.failed();
        (self.filling, self.fill, self.side) = (None, None, None);
        self.waiting.clear();
    }

    /// Takes the painted part out of the picture of a layer.
    fn take_out(&mut self, ctx: &Context, id: u64, mask: GrayImage, lift: bool) {
        let Some(l) = self.scene.layer(id) else { return };
        let (w, h) = l.picture.dimensions();
        let picture = rgb(&l.picture);
        let mask = if mask.dimensions() == (w, h) { mask } else { image::imageops::resize(&mask, w, h, image::imageops::FilterType::Triangle) };
        let hole = hole_for(&mask);
        if lift {
            self.picked = self.scene.lift(id, &mask).or(self.picked);
        }
        (self.problem, self.closed) = (None, None);
        self.closing = Some((id, hole.clone(), Fills::close(ctx, picture, hole)));
    }

    /// What was behind something is there now.
    fn tend_closing(&mut self, ctx: &Context) {
        let Some((id, _, fills)) = &mut self.closing else { return };
        let id = *id;
        let (found, done) = fills.tend(ctx).unwrap_or_else(|e| {
            self.problem = Some(e);
            (Vec::new(), true)
        });
        let hole = if done { self.closing.take().map(|c| c.1) } else { None };
        for (_, picture) in found {
            match (picture, self.scene.layer_mut(id)) {
                (Ok(picture), Some(l)) => {
                    l.repaint(&picture);
                    self.closed = hole.clone().map(|h| (id, h));
                }
                (Err(e), _) => self.problem = Some(format!("The background could not be painted: {e}")),
                (_, None) => {}
            }
        }
    }

    /// A model goes over the last hole once more, for details. Klein hardly changes it, so it is
    /// Qwen wherever that is installed.
    fn sharpen(&mut self) {
        let Some((id, hole)) = self.closed.take() else { return };
        let Some(l) = self.scene.layer(id) else { return };
        let (w, h) = l.picture.dimensions();
        let file = store::home().join("user/scene-hole.png");
        let done = std::fs::create_dir_all(store::home().join("user")).map_err(|e| e.to_string()).and_then(|()| store::write_png(&file, &rgb(&l.picture), w, h, "", "", "").map_err(|e| e.to_string()));
        if let Err(e) = done {
            self.problem = Some(format!("The image could not be written: {e}"));
            return;
        }
        self.fill = Some(Fill { words: SHARPEN.into(), picture: Some(file), painted: Some(Painted { mask: Mask(hole), soft: 5.0, close: true, alone: false, stand: None }), size: None, family: Some(Family::Qwen21), new_seed: true });
        self.filling = Some(id);
    }

    /// The scene as a file, for the model.
    /// Whether somebody or something was cut out of a photo, and brings its light along.
    pub fn has_cuts(&self) -> bool {
        self.scene.layers.iter().any(|l| l.shown && l.opacity > 0.0 && l.is_picture() && l.cut.is_some())
    }

    /// `dim`: the cut-outs come nearer to the light of the background, for a model that copies them.
    pub fn flat(&self, light: Light, dim: bool) -> Result<PathBuf, String> {
        let file = store::home().join("user/scene.png");
        std::fs::create_dir_all(store::home().join("user")).map_err(|e| e.to_string())?;
        let mut scene = self.scene.for_model();
        if light != Light::Own {
            scene.tone_finished();
            if dim {
                scene.tone_cuts();
            }
        }
        let img = scene.flat();
        store::write_png(&file, &img, img.width(), img.height(), "", "", "").map_err(|e| e.to_string())?;
        Ok(file)
    }

    pub fn made(&mut self, ctx: &Context, texture: TextureHandle, file: Option<PathBuf>) {
        if self.table.made(ctx, file.as_deref()) {
            return;
        }
        if let Some(id) = self.filling.take() {
            let side = self.side.take();
            let img = file.ok_or("it was not saved".to_string()).and_then(|f| gallery::open(&f).map_err(|e| e.to_string()));
            if let (Some(side), Ok(img)) = (side, &img) {
                self.dressing = Some((id, side, Masks::things(ctx, img.to_rgb8())));
                return;
            }
            if let (Ok(img), true) = (&img, self.scene.layer(id).is_some_and(|l| l.backdrop.is_some())) {
                return self.scene.set_backdrop(id, img.to_rgb8());
            }
            match (img, self.scene.layer_mut(id)) {
                (Ok(img), Some(l)) => match l.plane() {
                    Some(metres) => l.cover(Some(img.into_rgb8()), metres),
                    None => l.repaint(&img.into_rgb8()),
                },
                (Err(e), _) => self.problem = Some(format!("The new image can't be read: {e}")),
                (_, None) => {}
            }
            return;
        }
        self.last_made = file.clone().or(self.last_made.take());
        self.made = Some(Made { texture, file });
    }

    /// The finished image, if it is shown.
    pub fn finished(&self) -> Option<TextureHandle> {
        self.made.as_ref().map(|m| m.texture.clone())
    }

    /// Something new is being made.
    pub fn begin(&mut self) {
        (self.made, self.problem) = (None, None);
    }

    /// Each becomes a layer, a scene becomes the scene.
    pub fn add_files(&mut self, ctx: &Context, files: Vec<PathBuf>) {
        if let Some(f) = files.iter().find(|f| kitchen::is_face(f)) {
            return self.table.open_file(ctx, f.clone());
        }
        if self.table.open {
            return self.table.add_files(ctx, files);
        }
        let (scenes, pictures): (Vec<_>, Vec<_>) = files.into_iter().partition(|f| is_scene(f));
        if let Some(f) = scenes.into_iter().next() {
            self.open(ctx, f);
        }
        if pictures.is_empty() {
            return;
        }
        self.problem = None;
        let (out, inbox) = channel();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            for f in pictures {
                let read = gallery::open(&f).map(|i| (name_for(&f), scene::at_most(i.into_rgba8(), scene::LONGEST)));
                let _ = out.send(read.map_err(|e| format!("{} can't be read: {e}", f.file_name().unwrap_or_default().to_string_lossy())));
                ctx.request_repaint();
            }
        });
        self.reading.push(inbox);
    }

    fn open(&mut self, ctx: &Context, file: PathBuf) {
        let (out, inbox) = channel();
        let (ctx, file) = (ctx.clone(), Some(file).filter(|f| *f != last()).ok_or(last()));
        std::thread::spawn(move || {
            let from = match &file {
                Ok(f) | Err(f) => f.clone(),
            };
            let _ = out.send((file.ok(), Scene::open(&from)));
            ctx.request_repaint();
        });
        self.opening = Some(inbox);
    }

    fn put_on_stage(&mut self, scene: Scene, file: Option<PathBuf>) {
        if !scene.words.trim().is_empty() {
            self.words = scene.words.clone();
            self.pencil = Writing::default();
        }
        self.scene = scene.clone();
        self.settled = scene;
        self.file = file;
        (self.before, self.after) = (Vec::new(), Vec::new());
        (self.picked, self.grab, self.naming, self.made, self.finder, self.poses, self.pen, self.camera) = (None, None, None, None, None, None, None, None);
        (self.zoom, self.offset, self.last_made, self.closing, self.closed) = (None, Vec2::ZERO, None, None, None);
        self.looks.clear();
    }

    /// What goes on beside the window, once in every frame.
    pub fn tend(&mut self, ctx: &Context) {
        if !std::mem::replace(&mut self.began, true) && last().is_file() {
            self.open(ctx, last());
        }
        if let Some((file, scene)) = self.opening.as_ref().and_then(|o| o.try_recv().ok()) {
            self.opening = None;
            match scene {
                Ok(mut s) => {
                    let old = self.settled.clone();
                    let file = match s.flavour.take() {
                        // Saving the scene later must not change the recipe.
                        Some(f) => {
                            self.flavour = Some(f);
                            self.recipe = file;
                            None
                        }
                        None => {
                            self.recipe = None;
                            file
                        }
                    };
                    self.put_on_stage(s, file);
                    if self.recipe.is_some() && !old.layers.is_empty() {
                        self.before.push(old);
                    }
                }
                // Nobody asked for it.
                Err(e) if file.is_none() => store::log(&format!("the last scene was not opened: {e}")),
                Err(e) => self.problem = Some(format!("This scene can't be opened: {e}")),
            }
        }
        let mut read = Vec::new();
        self.reading.retain(|r| loop {
            match r.try_recv() {
                Ok(p) => read.push(p),
                Err(end) => return end == TryRecvError::Empty,
            }
        });
        for r in read {
            match r {
                Ok((name, picture)) => {
                    let covers = self.joins.take_if(|j| *j == name).is_some();
                    let id = self.scene.add(name, picture);
                    let size = self.scene.size;
                    if let Some(l) = self.scene.layer_mut(id).filter(|_| covers) {
                        l.place.scale = (size.w as f32 / l.sides()[0]).max(size.h as f32 / l.sides()[1]);
                    }
                    (self.picked, self.made) = (Some(id), None);
                }
                Err(e) => self.problem = Some(e),
            }
        }
        self.table.tend(ctx);
        self.tend_finder(ctx);
        self.tend_bare(ctx);
        self.tend_dressing(ctx);
        self.tend_closing(ctx);
        self.tend_poses(ctx);
        if let Some((id, mut painter, why)) = self.painter.take() {
            if painter.show(ctx) {
                self.painter = Some((id, painter, why));
            } else if let Why::Take { lift } = why {
                if let Some(p) = painter.done().1 {
                    self.take_out(ctx, id, p.mask.0, lift);
                }
            } else {
                let mask = painter.done().1.map(|p| p.mask.0);
                if let Some(l) = self.scene.layer_mut(id) {
                    let (w, h) = l.picture.dimensions();
                    let mask = mask.map(|m| if m.dimensions() == (w, h) { m } else { image::imageops::resize(&m, w, h, image::imageops::FilterType::Triangle) });
                    l.set_cut(mask);
                }
            }
        }
        for (inbox, words) in [(&mut self.keeping, None), (&mut self.saving, Some("Saved"))] {
            if let Some(done) = inbox.as_ref().and_then(|k| k.try_recv().ok()) {
                *inbox = None;
                match done {
                    Ok(()) => {
                        self.said = words.map(|w| (w, Instant::now())).or(self.said);
                        self.drawer.forget();
                    }
                    Err(e) => self.problem = Some(format!("The scene could not be saved: {e}")),
                }
            }
        }
        self.settle(ctx);
    }

    /// A finished object loses its plain background and goes where its grey shape is.
    fn tend_dressing(&mut self, ctx: &Context) {
        let Some((id, side, finder)) = &mut self.dressing else { return };
        let (id, side) = (*id, *side);
        let (found, done) = finder.tend(ctx).unwrap_or_else(|e| {
            self.problem = Some(e);
            (Vec::new(), true)
        });
        if done {
            self.dressing = None;
        }
        for (img, mask) in found {
            match mask {
                Ok(Some(mask)) => {
                    if let Some(l) = self.scene.layer_mut(id) {
                        l.dress(Some(Skin::new(without_back(&img, &mask), side)));
                    }
                }
                Ok(None) => self.problem = Some("There was nothing in the new image. Render it again, or say it in other words.".into()),
                Err(e) => self.problem = Some(e),
            }
        }
    }

    fn tend_finder(&mut self, ctx: &Context) {
        let Some((id, finder)) = &mut self.finder else { return };
        let id = *id;
        match finder.tend(ctx) {
            Ok((found, done)) => {
                if done {
                    self.finder = None;
                }
                for (_, mask) in found {
                    match mask {
                        Ok(Some(mask)) => {
                            if let Some(l) = self.scene.layer_mut(id) {
                                l.set_cut(Some(mask));
                            }
                        }
                        Ok(None) => self.problem = Some("Nothing like that was found in this image. Cut out, By hand always works.".into()),
                        Err(e) => self.problem = Some(e),
                    }
                }
            }
            Err(e) => {
                self.finder = None;
                self.problem = Some(e);
            }
        }
    }

    fn tend_bare(&mut self, ctx: &Context) {
        if self.barer.is_none() {
            let nobody = &self.nobody;
            if let Some(l) = self.scene.layers.iter().find(|l| l.shown && l.is_recast() && l.bare.is_none() && !nobody.contains(&l.id)) {
                self.barer = Some((l.id, Leavings::leaving(ctx, rgb(&l.picture), stand_in)));
            }
        }
        let Some((id, finder)) = &mut self.barer else { return };
        let id = *id;
        let (found, done) = finder.tend(ctx).unwrap_or_else(|e| {
            self.problem = Some(e);
            self.nobody.push(id);
            (Vec::new(), true)
        });
        if done {
            self.barer = None;
        }
        for (_, who) in found {
            match who {
                Ok(Some(who)) => {
                    // It fits only the picture that was looked at.
                    if let Some(l) = self.scene.layer_mut(id).filter(|l| l.picture.dimensions() == who.bare.dimensions()) {
                        l.bare = Some(Arc::new(who.bare));
                        l.absent = Some((Arc::new(who.stand), who.mien));
                    }
                }
                Ok(None) => {
                    self.nobody.push(id);
                    self.problem = Some("No face, hair or skin was found in this image, so nobody in it can become somebody else.".into());
                }
                Err(e) => {
                    self.nobody.push(id);
                    self.problem = Some(e);
                }
            }
        }
    }

    fn tend_poses(&mut self, ctx: &Context) {
        let Some((id, finder)) = &mut self.poses else { return };
        let id = *id;
        let (found, done) = finder.tend(ctx).unwrap_or_else(|e| {
            self.problem = Some(e);
            (Vec::new(), true)
        });
        if done {
            self.poses = None;
        }
        for (_, people) in found {
            match people {
                Ok(people) if people.is_empty() => self.problem = Some("No person was found in this image. It works best when the whole body can be seen.".into()),
                Ok(people) => self.take_poses(id, &people),
                Err(e) => self.problem = Some(e),
            }
        }
    }

    /// A mannequin takes the pose of the largest person. A picture gets a mannequin for each.
    fn take_poses(&mut self, id: u64, people: &[Person]) {
        let Some(l) = self.scene.layer_mut(id) else { return };
        if let Some(old) = l.figure {
            if let Some(mien) = &people[0].mien {
                l.mien = mien.words();
            }
            return l.set_figure(posed(&old, &people[0]), true);
        }
        // The largest is in front.
        for p in people.iter().rev() {
            let f = posed(&Figure::new(figure::pose(0).0), p);
            let name = self.next_mannequin();
            let new = self.scene.cover(id, name, f, &same_places(&f, p));
            if let (Some(l), Some(mien)) = (new.and_then(|id| self.scene.layer_mut(id)), &p.mien) {
                l.mien = mien.words();
            }
            self.picked = new.or(self.picked);
        }
    }

    fn next_mannequin(&self) -> String {
        let count = self.scene.layers.iter().filter(|l| l.figure.is_some()).count();
        if count == 0 { "Mannequin".into() } else { format!("Mannequin {}", count + 1) }
    }

    /// Once nothing is held or typed, what has changed can be undone, and is kept.
    fn settle(&mut self, ctx: &Context) {
        if let Some(id) = self.rough.take_if(|_| !ctx.input(|i| i.pointer.any_down())) {
            if let Some(l) = self.scene.layer_mut(id) {
                if let Some(f) = l.figure {
                    l.set_figure(f, true);
                }
            }
        }
        self.scene.arrange(!ctx.input(|i| i.pointer.any_down()));
        if !ctx.input(|i| i.pointer.any_down()) && self.naming.is_none() && !self.scene.as_shot().same(&self.settled) {
            self.before.push(std::mem::replace(&mut self.settled, self.scene.as_shot()));
            if self.before.len() > BACK {
                self.before.remove(0);
            }
            self.after.clear();
            self.changed = Some(Instant::now());
        }
        match self.changed {
            Some(when) if when.elapsed() >= REST && self.keeping.is_none() => {
                self.changed = None;
                self.keeping = Some(save(ctx, self.with_words(), last()));
            }
            Some(_) => ctx.request_repaint_after(REST),
            None => {}
        }
    }

    /// Before the app closes.
    pub fn keep(&mut self) {
        if self.changed.take().is_some() {
            if let Some(k) = self.keeping.take() {
                let _ = k.recv();
            }
            if let Err(e) = self.with_words().save(&last()) {
                store::log(&format!("the last scene was not kept: {e}"));
            }
        }
    }

    fn undo(&mut self, forth: bool) {
        let (from, to) = if forth { (&mut self.after, &mut self.before) } else { (&mut self.before, &mut self.after) };
        if let Some(s) = from.pop() {
            // Whoever looks around goes on doing so.
            let view = self.scene.back_to_shot();
            to.push(std::mem::replace(&mut self.scene, s));
            // No id may be used again.
            self.scene.follow(&self.settled);
            self.settled = self.scene.clone();
            if let Some(view) = view {
                self.scene.look(view);
            }
            self.changed = Some(Instant::now());
            self.made = None;
        }
    }

    fn with_words(&self) -> Scene {
        let mut scene = self.scene.as_shot();
        scene.words = self.words.clone();
        if self.scene.shot.is_some() {
            scene.arrange(false);
        }
        scene
    }

    fn save_json(&mut self, ctx: &Context) {
        let name = format!("{}.json", file_name(&self.scene.name));
        if let Some(file) = rfd::FileDialog::new().set_title("Save the scene as JSON").add_filter("JSON", &["json"]).set_file_name(name).save_file() {
            self.saving = Some(save(ctx, self.with_words(), file));
        }
    }

    fn save_scene(&mut self, ctx: &Context) {
        let name = file_name(&self.scene.name);
        if self.scene.name.trim().is_empty() {
            self.scene.name = name.clone();
        }
        // Its own file is written again, another scene's never.
        let own = self.file.as_ref().filter(|f| !scene::is_json(f) && f.file_stem().is_some_and(|s| s.to_string_lossy() == name)).cloned();
        let file = own.unwrap_or_else(|| {
            let names = std::iter::once(name.clone()).chain((2..).map(|n| format!("{name} {n}")));
            names.map(|n| folder().join(format!("{n}.{ENDING}"))).find(|f| !f.exists()).expect("there is no end of numbers")
        });
        self.saving = Some(save(ctx, self.with_words(), file.clone()));
        self.file = Some(file);
    }

    /// The scene as a card in the Kitchen, with everything that makes its image.
    fn save_recipe(&mut self, ctx: &Context, flavour: Flavour) {
        let name = file_name(if self.scene.name.trim().is_empty() { "Recipe" } else { &self.scene.name });
        if self.scene.name.trim().is_empty() {
            self.scene.name = name.clone();
        }
        // The one it came from is written again, another one never.
        let own = self.recipe.clone().filter(|f| f.file_stem().is_some_and(|s| s.to_string_lossy() == name));
        let file = own.unwrap_or_else(|| kitchen::free(&name, ENDING));
        let mut scene = self.with_words();
        scene.flavour = Some(Flavour { new_scene: self.fresh, ..flavour });
        scene.cover = self.last_made.as_ref().and_then(|f| gallery::open(f).ok()).map(|i| i.into_rgb8()).or_else(|| scene::small_picture(&file)).map(Arc::new);
        self.saving = Some(save(ctx, scene, file.clone()));
        self.recipe = Some(file);
    }

    /// The Kitchen, in the place of the layers.
    fn recipes(&mut self, ui: &mut egui::Ui, by: &Blend) {
        let can = !self.scene.layers.is_empty() && self.saving.is_none();
        let face = (!self.table.is_empty()).then(|| self.table.card());
        let act = self.drawer.show(ui, self.recipe.as_deref(), face, can);
        let ctx = ui.ctx();
        match act {
            Some(kitchen::Act::Face) => self.table.open = true,
            Some(kitchen::Act::Open(f)) if kitchen::is_face(&f) => self.table.open_file(ctx, f),
            Some(kitchen::Act::Open(f)) => self.open(ctx, f),
            Some(kitchen::Act::Save) => self.save_recipe(ctx, by.flavour.clone()),
            Some(kitchen::Act::Problem(e)) => self.problem = Some(e),
            None => {}
        }
    }

    fn cut_out(&mut self, ctx: &Context, wanted: Wanted) {
        if let Some(l) = self.picked.and_then(|id| self.scene.layer(id)) {
            self.problem = None;
            self.finder = Some((l.id, Masks::start(ctx, vec![rgb(&l.picture)], wanted, true)));
        }
    }

    /// Whatever stands out in the picture stays.
    fn cut_background(&mut self, ctx: &Context) {
        if let Some(l) = self.picked.and_then(|id| self.scene.layer(id)) {
            self.problem = None;
            self.finder = Some((l.id, Masks::things(ctx, rgb(&l.picture))));
        }
    }

    /// `click`: whole things are chosen with a click, to begin with.
    fn cut_by_hand(&mut self, ctx: &Context, click: bool) {
        if let Some(l) = self.picked.and_then(|id| self.scene.layer(id)) {
            let old = l.cut.as_ref().filter(|_| !click).map(|c| GrayImage::clone(c));
            let task = if click { "Click on everything that stays. The rest is cut away, and can come back." } else { "Paint over what stays. The rest is cut away, and can come back." };
            let painter = Painter::choosing(ctx, rgb(&l.picture), old, task);
            self.painter = Some((l.id, if click { painter.clicking() } else { painter }, Why::Cut));
        }
    }

    fn choose_to_take(&mut self, ctx: &Context, lift: bool) {
        if let Some(l) = self.picked.and_then(|id| self.scene.layer(id)) {
            let task = if lift { "Click on what gets a layer of its own. When you are done, what was behind it is painted." } else { "Click on everybody and everything that should go. Brush over shadows, reflections and loose hair, too. When you are done, what was behind is painted." };
            self.painter = Some((l.id, Painter::choosing(ctx, rgb(&l.picture), None, task).clicking(), Why::Take { lift }));
        }
    }

    /// The picked layer, unless it is locked.
    fn free(&self) -> Option<&Layer> {
        self.scene.layer(self.picked?).filter(|l| !l.locked)
    }

    fn remove(&mut self) {
        if let Some(id) = self.free().map(|l| l.id) {
            self.picked = None;
            self.scene.layers.retain(|l| l.id != id);
        }
    }

    /// The scene's name and what is done with all of it, for the bar at the top.
    pub fn top(&mut self, ui: &mut egui::Ui) {
        self.top_buttons(ui);
        // In a narrow window the keys do the same.
        if self.scene.layers.is_empty() && self.made.is_none() || ui.available_width() < RIGHT_BUTTONS + 190.0 {
            return;
        }
        ui.add_space(12.0);
        let one = 1.0 / ui.ctx().pixels_per_point();
        let ways = [(false, "Fit", "All of the canvas (Ctrl+0). The wheel zooms in."), (true, "100%", "Every pixel as it is (Ctrl+1). Drag with the middle mouse button to move it.")];
        ui.spacing_mut().item_spacing.x = 0.0;
        for (whole, name, hint) in ways {
            let on = if whole { self.zoom == Some(one) } else { self.zoom.is_none() };
            if ui.add(egui::Button::new(name).selected(on).min_size(Vec2::new(54.0, 28.0))).on_hover_text(hint).clicked() {
                (self.zoom, self.offset) = (whole.then_some(one), Vec2::ZERO);
            }
        }
        ui.add_space(10.0);
        if self.painted.0 > 0.0 && self.zoom != Some(one) {
            ui.label(theme::muted(format!("{:.0}%", self.painted.0 / one * 100.0)));
        }
    }

    fn undo_buttons(&mut self, ui: &mut egui::Ui) {
        ui.add_enabled_ui(!self.before.is_empty(), |ui| {
            if icon_button(ui, "Undo (Ctrl+Z)", &icons::UNDO).clicked() {
                self.undo(false);
            }
        });
        ui.add_enabled_ui(!self.after.is_empty(), |ui| {
            if icon_button(ui, "Redo (Ctrl+Y)", &icons::REDO).clicked() {
                self.undo(true);
            }
        });
    }

    fn top_buttons(&mut self, ui: &mut egui::Ui) {
        let wide = (ui.available_width() - RIGHT_BUTTONS - 230.0).min(160.0);
        let name = egui::TextEdit::singleline(&mut self.scene.name).hint_text("Name this scene").font(FontId::proportional(15.0)).margin(egui::Margin::symmetric(8, 6)).desired_width(wide);
        // Undo and Redo have keys, too.
        let narrow = wide < 60.0;
        if !narrow {
            ui.add(name);
        }
        let ctx = ui.ctx().clone();
        if !narrow {
            self.undo_buttons(ui);
        }
        let open = icon_button(ui, "Open a scene", &icons::FOLDER);
        self.scenes_menu(&open);
        let busy = self.saving.is_some();
        ui.add_enabled_ui(!busy && !self.scene.layers.is_empty(), |ui| {
            let button = icon_button(ui, "Save this scene, with all its layers (Ctrl+S)", &icons::SAVE);
            let (mut whole, mut json) = (false, false);
            Popup::menu(&button).align(egui::RectAlign::BOTTOM_START).gap(6.0).show(|ui| {
                ui.set_width(200.0);
                whole = ui.button("Save").on_hover_text("One file with everything in it, listed under Open (Ctrl+S)").clicked();
                json = ui.button("Save as JSON…").on_hover_text("A text file with the descriptions, poses, places, ground and walls. Your images go into a folder beside it.").clicked();
            });
            if whole {
                self.save_scene(&ctx);
            }
            if json {
                self.save_json(&ctx);
            }
        });
        if icon_button(ui, "Start a new scene. This one can come back with Undo.", &icons::FILE).clicked() {
            let size = self.scene.size;
            self.scene.layers.clear();
            self.scene.name.clear();
            self.scene.size = size;
            (self.file, self.picked, self.made, self.last_made) = (None, None, None, None);
        }
        if let Some((words, when)) = self.said {
            let left = 2.5 - when.elapsed().as_secs_f32();
            if left > 0.0 {
                ui.label(RichText::new(words).color(theme::YELLOW));
                ctx.request_repaint_after(Duration::from_secs_f32(left));
            } else {
                self.said = None;
            }
        }
    }

    fn scenes_menu(&mut self, button: &egui::Response) {
        let mut open = None;
        let shown = Popup::menu(button).align(egui::RectAlign::BOTTOM_START).gap(6.0).show(|ui| {
            ui.set_width(280.0);
            let ctx = ui.ctx().clone();
            let all = self.all.get_or_insert_with(|| {
                let mut files: Vec<_> = std::fs::read_dir(folder()).into_iter().flatten().flatten().map(|f| f.path()).filter(|f| is_scene(f)).collect();
                files.sort_by_key(|f| std::cmp::Reverse(f.metadata().and_then(|m| m.modified()).ok()));
                files
                    .into_iter()
                    .map(|f| {
                        let small = scene::small_picture(&f).map(|i| ctx.load_texture("scene", gallery::at_most(i, 160), TextureOptions::LINEAR));
                        (f.clone(), f.file_stem().unwrap_or_default().to_string_lossy().into_owned(), small)
                    })
                    .collect()
            });
            if all.is_empty() {
                ui.label(theme::muted("Scenes that you save are listed here."));
            }
            egui::ScrollArea::vertical().max_height(420.0).show(ui, |ui| {
                for (file, name, small) in all.iter() {
                    let (rect, r) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 58.0), Sense::click());
                    if r.hovered() || r.has_focus() {
                        ui.painter().rect_filled(rect, 0.0, theme::HOVER);
                    }
                    if let Some(t) = small {
                        let place = fit(t.resolution_vec2(), Rect::from_min_size(rect.min + Vec2::splat(4.0), Vec2::new(72.0, 50.0)));
                        egui::Image::from_texture(t).paint_at(ui, place);
                    }
                    let text = Rect::from_min_max(Pos2::new(rect.left() + 88.0, rect.top()), rect.max);
                    ui.painter().with_clip_rect(text).text(text.left_center(), Align2::LEFT_CENTER, name, FontId::proportional(14.5), theme::TEXT);
                    r.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, name));
                    if r.clicked() {
                        open = Some(file.clone());
                        ui.close();
                    }
                }
            });
            if action(ui, &icons::LOAD, "From another folder…", true).clicked() {
                open = rfd::FileDialog::new().set_title("Open a scene").add_filter("Scene", &[ENDING, "json"]).pick_file();
                ui.close();
            }
        });
        if shown.is_none() {
            // It may be another list the next time.
            self.all = None;
        }
        if let Some(f) = open {
            self.open(&button.ctx, f);
        }
    }

    /// Everything below the bar at the top. `go` is where the button stands. `making` paints how
    /// far a new image is, once it is on its way.
    pub fn show(&mut self, ui: &mut egui::Ui, area: Rect, go: Rect, by: &mut Blend, notice: &mut Option<String>, making: Making) {
        self.keys(ui.ctx());
        let part = |name: &'static str, rect: Rect| UiBuilder::new().id_salt(name).max_rect(rect);
        let tools = Rect::from_min_size(area.min, Vec2::new(TOOLS, area.height() - WORDS));
        ui.scope_builder(part("studio tools", tools), |ui| self.tools(ui, making.is_some()));
        let right = Rect::from_min_max(Pos2::new(area.right() - LAYERS, area.top()), Pos2::new(area.right(), go.top() - 18.0));
        ui.painter().rect_filled(right, 0.0, theme::PANEL);
        ui.scope_builder(part("studio layers", right.shrink2(Vec2::new(16.0, 14.0))), |ui| {
            ui.shrink_clip_rect(right);
            self.panel(ui, by);
        });
        let mut stage = Rect::from_min_max(Pos2::new(tools.right() + 16.0, area.top()), Pos2::new(right.left() - 20.0, area.bottom() - WORDS - 16.0));
        // Ours first: the notice may be about something older.
        if let Some(text) = self.problem.as_ref().or(notice.as_ref()) {
            let text = ui.painter().layout(text.clone(), FontId::proportional(15.0), theme::YELLOW, stage.width() - 48.0);
            stage.max.y -= text.size().y + 14.0;
            let corner = stage.left_bottom() + Vec2::new(0.0, 12.0);
            ui.painter().rect_filled(Rect::from_min_size(corner, Vec2::new(4.0, text.size().y)), 0.0, theme::YELLOW);
            let high = text.size().y;
            ui.painter().galley(corner + Vec2::new(14.0, 0.0), text, theme::YELLOW);
            let close = Rect::from_center_size(Pos2::new(stage.right() - 15.0, corner.y + high / 2.0), Vec2::splat(30.0));
            if ui.scope_builder(part("studio problem", close), |ui| icon_button(ui, "Close", &icons::CLOSE).clicked()).inner {
                (self.problem, *notice) = (None, None);
            }
        }
        self.table.show(ui.ctx(), &by.ready, by.missing, making);
        self.stage(ui, stage, making, by);
        let words = Rect::from_min_max(Pos2::new(stage.left(), area.bottom() - WORDS), Pos2::new(go.left() - 24.0, area.bottom()));
        ui.scope_builder(part("studio words", words), |ui| {
            // Without the names of the menus in a narrow window, and what is still too wide scrolls.
            let roomy = ui.available_width() > 1010.0;
            let label = |ui: &mut egui::Ui, text: &str| {
                if roomy {
                    ui.label(theme::muted(text).size(14.5));
                }
            };
            let apart = if roomy { 12.0 } else { 2.0 };
            let bar = egui::ScrollArea::horizontal().id_salt("scene choices").scroll_bar_visibility(egui::scroll_area::ScrollBarVisibility::AlwaysHidden);
            bar.show(ui, |ui| ui.horizontal(|ui| {
                let Some(now) = by.family else {
                    ui.label(RichText::new(by.missing).color(theme::WARN));
                    return;
                };
                label(ui, "Model");
                let file = by.file.as_deref().map_or(now.name().to_string(), crate::models::name);
                let button = ui.scope(|ui| {
                    ui.set_max_width(if roomy { 270.0 } else { 170.0 });
                    dropdown(ui, &file, theme::TEXT).on_hover_text(format!("{}, for the whole image\n{file}", now.name()))
                });
                Popup::menu(&button.inner).align(egui::RectAlign::TOP_START).gap(6.0).show(|ui| {
                    ui.set_width(440.0);
                    ui.spacing_mut().item_spacing.y = 2.0;
                    egui::ScrollArea::vertical().max_height(420.0).show(ui, |ui| {
                        for (f, path) in &by.files {
                            if choice_row(ui, &crate::models::name(path), f.name(), by.file.as_ref() == Some(path)).on_hover_text("The same file is used in Canvas for this kind of model").clicked() {
                                (by.family, by.file) = (Some(*f), Some(path.clone()));
                                ui.close();
                            }
                        }
                    });
                });
                ui.add_space(apart);
                let ways = [(false, "Blend", "Everything keeps its place, its size and its pose"), (true, "New scene", "The layers only show who and what is in it. Your words say what happens, and everything gets a new place, pose and angle.")];
                self.fresh = choices(ui, self.fresh, &ways).unwrap_or(self.fresh);
                ui.add_space(apart);
                label(ui, "Style");
                let button = ui.scope(|ui| {
                    ui.set_max_width(170.0);
                    let name = match by.styles.as_slice() {
                        [] if !roomy => "No style".to_string(),
                        [] => "None".to_string(),
                        [one] => one.name.to_string(),
                        all if by.mix => format!("{} mixed", all.len()),
                        all => format!("{} images", all.len()),
                    };
                    let hint = by.styles.iter().map(|s| format!("{}, {:.1}", s.name, s.strength)).collect::<Vec<_>>().join("\n");
                    dropdown(ui, &name, theme::TEXT).on_hover_text(if hint.is_empty() { "One or more styles for the whole image, as in Canvas".into() } else { hint })
                });
                if button.inner.clicked() {
                    by.styling = !by.styling;
                }
                ui.add_space(apart);
                label(ui, "Medium");
                let button = dropdown(ui, by.medium.map_or(if roomy { "As it is" } else { "No medium" }, |m| m.name), theme::TEXT).on_hover_text("What the whole image is made with, people included. A style can come on top.");
                #[cfg(debug_assertions)]
                if std::env::var_os("APP_DEMO_MEDIUM").is_some() {
                    Popup::open_id(ui.ctx(), Popup::default_response_id(&button));
                }
                Popup::menu(&button).align(egui::RectAlign::TOP_START).gap(6.0).show(|ui| {
                    ui.set_width(220.0);
                    egui::ScrollArea::vertical().max_height(560.0).show(ui, |ui| {
                        ui.spacing_mut().item_spacing.y = 0.0;
                        for m in std::iter::once(None).chain(MEDIA.iter().map(Some)) {
                            if choice_row(ui, m.map_or("As it is", |m| m.name), "", m == by.medium).clicked() {
                                by.medium = m;
                                ui.close();
                            }
                        }
                    });
                });
                if let Some((on, times)) = by.larger {
                    ui.add_space(apart);
                    label(ui, "Upscale");
                    let name = times.filter(|_| on).map_or(if roomy { "Off" } else { "No upscale" }.into(), |n| format!("{n}×"));
                    self.upscaler = Some(dropdown(ui, &name, theme::TEXT).on_hover_text("Makes the finished image larger and sharper"));
                }
                if !self.fresh {
                    ui.add_space(apart);
                    label(ui, "Light");
                    let all = [
                        (Light::Own, "As it is", "People and things keep the light of their own photo"),
                        (Light::Natural, "Natural", "They take on the light of the background"),
                        (Light::Strong, "Strong", "Strong coloured light, for neon, a stage or the night. It makes the whole scene darker."),
                    ];
                    let button = dropdown(ui, all.iter().find(|l| l.0 == by.light).map_or("", |l| l.1), theme::TEXT).on_hover_text("How the light of the background falls on people and things");
                    Popup::menu(&button).align(egui::RectAlign::TOP_START).gap(6.0).show(|ui| {
                        ui.set_width(200.0);
                        ui.spacing_mut().item_spacing.y = 0.0;
                        for (light, name, hint) in all {
                            if choice_row(ui, name, "", light == by.light).on_hover_text(hint).clicked() {
                                by.light = light;
                                ui.close();
                            }
                        }
                    });
                }
            }));
            #[cfg(debug_assertions)]
            if let Ok(words) = std::env::var("APP_DEMO_WORDS") {
                (self.words, self.pencil.own) = (words.clone(), Some((String::new(), Some(words))));
            }
            ui.horizontal_top(|ui| {
                let writing = self.is_writing();
                let room = if by.writes.is_some() { ENHANCE + ui.spacing().item_spacing.x } else { 0.0 };
                let wide = ui.available_width() - room;
                let edit = egui::TextEdit::multiline(&mut self.words).hint_text(if self.fresh { "Say what happens: Petunia drinks coffee in the old car, seen from behind, a photograph" } else { "If you like, say what it is: two friends on a rainy neon street at night, a photograph" }).font(FontId::proportional(16.0)).desired_width(wide).desired_rows(3).margin(egui::Margin::symmetric(12, 8));
                // A long text scrolls instead of growing out of the window.
                let high = ui.available_height();
                let inside = Rect::from_min_size(ui.cursor().min, Vec2::new(wide, high));
                ui.allocate_ui_with_layout(inside.size(), egui::Layout::top_down(egui::Align::Min), |ui| {
                    egui::ScrollArea::vertical().id_salt("scene words").max_height(high).auto_shrink([false, false]).stick_to_bottom(writing).show(ui, |ui| ui.add(edit.interactive(!writing)));
                });
                if let Some(ready) = by.writes {
                    ui.vertical(|ui| self.enhance_buttons(ui, ready, by));
                }
            });
        });
    }

    fn enhance_buttons(&mut self, ui: &mut egui::Ui, ready: bool, by: &Blend) {
        ui.set_width(ENHANCE);
        if self.is_writing() {
            ui.add_space(8.0);
            ui.label(theme::muted("Writing…"));
            return;
        }
        let facts = facts(&self.scene, &by.refmods, self.fresh);
        let ready = ready && (!self.words.trim().is_empty() || !facts.is_empty());
        let hint = "Turns a few words into a full description of this scene. It knows what you wrote about each layer, and you can change the text before the image is made.";
        if action(ui, &icons::WRITE, "Enhance", ready).on_hover_text(hint).clicked() {
            // Once more, for another text, starts from the user's words again.
            let own = match self.pencil.own.take() {
                Some((own, Some(made))) if made == self.words => own,
                _ => self.words.clone(),
            };
            let idea = own.split_whitespace().collect::<Vec<_>>().join(" ");
            let idea = if idea.is_empty() { "the scene as it is described above".into() } else { idea };
            self.pencil = Writing { ask: Some(Ask { task: task(&facts, self.fresh, !by.styles.is_empty() || by.medium.is_some()), idea }), own: Some((own, None)) };
        }
        if self.pencil.own.is_some() && icon_button(ui, "Back to your own words", &icons::UNDO).clicked() {
            self.own_words();
        }
    }

    fn is_writing(&self) -> bool {
        matches!(self.pencil.own, Some((_, None)))
    }

    /// The words to enhance, if somebody asked for that.
    pub fn next_ask(&mut self) -> Option<Ask> {
        self.pencil.ask.take()
    }

    /// The enhanced words so far, or all of them. Another scene may be open by now.
    pub fn wrote(&mut self, text: String, all: bool) {
        if !self.is_writing() {
            return;
        }
        if all && text.trim().is_empty() {
            return self.own_words();
        }
        self.words = text;
        if let Some((_, made)) = self.pencil.own.as_mut().filter(|_| all) {
            *made = Some(self.words.clone());
        }
    }

    pub fn own_words(&mut self) {
        if let Some((own, _)) = std::mem::take(&mut self.pencil).own {
            self.words = own;
        }
    }

    fn keys(&mut self, ctx: &Context) {
        if self.covers() {
            return;
        }
        if ctx.input_mut(|i| i.consume_key(Modifiers::COMMAND, Key::S)) && !self.scene.layers.is_empty() && self.saving.is_none() {
            self.save_scene(ctx);
        }
        if ctx.egui_wants_keyboard_input() || Popup::is_any_open(ctx) {
            return;
        }
        let pressed = |m, k| ctx.input_mut(|i| i.consume_key(m, k));
        if pressed(Modifiers::COMMAND | Modifiers::SHIFT, Key::Z) || pressed(Modifiers::COMMAND, Key::Y) {
            self.undo(true);
        } else if pressed(Modifiers::COMMAND, Key::Z) {
            self.undo(false);
        }
        if pressed(Modifiers::COMMAND, Key::Num0) {
            (self.zoom, self.offset) = (None, Vec2::ZERO);
        } else if pressed(Modifiers::COMMAND, Key::Num1) {
            (self.zoom, self.offset) = (Some(1.0 / ctx.pixels_per_point()), Vec2::ZERO);
        }
        if self.pen.is_some() {
            if pressed(Modifiers::NONE, Key::Escape) {
                self.pen = None;
            }
            if pressed(Modifiers::NONE, Key::Enter) {
                self.close_pen();
            }
            return;
        }
        if self.made.is_some() {
            if pressed(Modifiers::NONE, Key::Escape) {
                self.made = None;
            }
            return;
        }
        if self.camera.is_some() && pressed(Modifiers::NONE, Key::Escape) {
            self.camera = None;
        }
        let Some(id) = self.picked else { return };
        if pressed(Modifiers::COMMAND, Key::D) {
            self.picked = self.scene.copy(id);
        }
        if pressed(Modifiers::NONE, Key::Delete) || pressed(Modifiers::NONE, Key::Backspace) {
            self.remove();
        }
        if pressed(Modifiers::NONE, Key::Escape) {
            self.picked = None;
        }
        for (key, x, y) in [(Key::ArrowLeft, -1.0, 0.0), (Key::ArrowRight, 1.0, 0.0), (Key::ArrowUp, 0.0, -1.0), (Key::ArrowDown, 0.0, 1.0)] {
            for (keys, far) in [(Modifiers::SHIFT, 20.0), (Modifiers::NONE, 2.0)] {
                let times = ctx.input_mut(|i| i.count_and_consume_key(keys, key)) as f32;
                if let Some(l) = self.scene.layer(id).filter(|l| times > 0.0 && !l.locked).cloned() {
                    self.scene.move_by(&l, [x * far * times, y * far * times]);
                }
            }
        }
    }

    /// Everything that a scene can be made of.
    fn add_menu(&mut self, ctx: &Context, button: &egui::Response) {
        let (mut image, mut backdrop, mut figure, mut ground, mut new, mut pen) = (false, false, false, false, None, None);
        #[cfg(debug_assertions)]
        if std::env::var_os("APP_DEMO_ADD").is_some() {
            Popup::open_id(ctx, Popup::default_response_id(button));
        }
        Popup::menu(button).align(egui::RectAlign::RIGHT_START).gap(8.0).show(|ui| {
            ui.set_width(220.0);
            image = action(ui, &icons::LOAD, "Image…", true).on_hover_text("Pictures from your computer, each as a layer. You can also drop them on the window. A person that you cut out of a photo is the easiest way to put somebody into the scene.").clicked();
            backdrop = action(ui, &icons::IMAGE, "Background", true).on_hover_text("Made for you: write what it is, or choose one of the places from the Character panel, and press Render.").clicked();
            figure = action(ui, &icons::HUMAN, "Mannequin", true).on_hover_text("For a pose of your own, or one from another picture. In the image it becomes a person.").clicked();
            ui.separator();
            ui.label(theme::muted("Objects in 3D"));
            ground = action(ui, &icons::GROUND, "Ground", true).on_hover_text("A floor up to the horizon. Mannequins stand on it.").clicked();
            for form in Form::ALL {
                if ui.button(form.name()).on_hover_text("Say what it is, and render it. Mannequins stand on the ground around it, and throw shadows.").clicked() {
                    new = Some(form);
                }
            }
            ui.separator();
            for (form, name, hint) in [(Form::Area, "Draw on the ground…", "Click four corners, or more with Shift: a carpet, a path, a stage"), (Form::Panel, "Draw a wall…", "Click four corners, or more with Shift. The two lowest ones stand on the ground.")] {
                if ui.button(name).on_hover_text(hint).clicked() {
                    pen = Some(form);
                }
            }
            if image || backdrop || figure || ground || new.is_some() || pen.is_some() {
                ui.close();
            }
        });
        if image {
            self.ask_for_files(ctx);
        }
        if backdrop || figure || ground || new.is_some() || pen.is_some() {
            // Whoever adds something wants to see the scene, not the last image.
            self.made = None;
        }
        if figure {
            let name = self.next_mannequin();
            let (pose, around) = figure::pose(0);
            let ground = self.scene.has_set();
            let count = self.scene.layers.iter().filter(|l| l.figure.is_some()).count();
            let id = self.scene.add_figure(name, Figure { around, ..Figure::new(pose) });
            if ground {
                self.scene.put_new_on_ground(id, count);
            }
            self.picked = Some(id);
        }
        if backdrop {
            self.picked = Some(self.scene.add_backdrop());
        }
        if ground {
            self.picked = Some(self.scene.add_ground());
        }
        if let Some(form) = new {
            self.picked = Some(self.scene.add_solid(Solid::new(form), None));
        }
        if let Some(form) = pen {
            self.scene.add_ground();
            (self.pen, self.picked) = (Some((form, Vec::new())), None);
        }
    }

    fn tools(&mut self, ui: &mut egui::Ui, busy: bool) {
        ui.spacing_mut().item_spacing.y = 6.0;
        let ctx = ui.ctx().clone();
        let add = tool(ui, &icons::PLUS, "Add", "Images, mannequins, walls and other objects", true);
        opens(ui, &add, true);
        self.add_menu(&ctx, &add);
        let camera = tool(ui, &icons::CAMERA, "Camera", "Go around the scene, nearer or aside. Only the camera moves. The one that makes the image waits until you say so. The right mouse button does the same at any time.", !self.scene.layers.is_empty());
        if camera.clicked() {
            self.made = None;
            self.camera = if self.camera.is_some() { None } else { Some(self.start_camera()) };
        }
        if self.camera.is_some() {
            // It is on.
            ui.painter().rect_filled(Rect::from_min_size(camera.rect.min, Vec2::new(4.0, camera.rect.height())), 0.0, theme::YELLOW);
        }
        let ready = self.picked.is_some() && self.made.is_none();
        let free = ready && self.free().is_some();
        let picture = self.picked.and_then(|id| self.scene.layer(id)).is_some_and(Layer::is_picture);
        let set = self.picked.and_then(|id| self.scene.layer(id)).is_some_and(|l| l.solid.is_some() || l.ground.is_some());
        let cut = tool(ui, &icons::SCISSORS, "Cut out", "Keeps a part of the layer and hides the rest", ready && picture && self.finder.is_none());
        opens(ui, &cut, ready && picture && self.finder.is_none());
        if ready && picture {
            let mut wanted = None;
            let (mut hand, mut click, mut things) = (false, false, false);
            let whole = self.picked.and_then(|id| self.scene.layer(id)).is_some_and(|l| l.cut.is_some());
            let mut back = false;
            Popup::menu(&cut).align(egui::RectAlign::RIGHT_START).gap(8.0).show(|ui| {
                ui.set_width(190.0);
                let more = if finder::things_ready() { "" } else { " The first time, it fetches a small model (BiRefNet, 178 MB), free for any use." };
                things = ui.button("Remove background").on_hover_text(format!("Keeps whatever stands out, a person or a thing. Takes some seconds.{more}")).clicked();
                click = ui.button("Click on it…").on_hover_text("Keeps what you click on").clicked();
                ui.separator();
                for (what, name) in CUTS {
                    if ui.button(name).clicked() {
                        wanted = Some(what);
                    }
                }
                ui.separator();
                hand = ui.button(if whole { "Change it by hand…" } else { "By hand…" }).on_hover_text("Paint over what should stay").clicked();
                if whole {
                    back = ui.button("Show all of it again").clicked();
                }
            });
            if let Some(w) = wanted {
                self.cut_out(&ctx, w);
            }
            if things {
                self.cut_background(&ctx);
            }
            if hand || click {
                self.cut_by_hand(&ctx, click);
            }
            if let (true, Some(l)) = (back, self.picked.and_then(|id| self.scene.layer_mut(id))) {
                l.set_cut(None);
            }
        }
        let can_take = ready && picture && self.closing.is_none();
        let sharpens = self.closed.as_ref().is_some_and(|c| self.scene.layer(c.0).is_some());
        let take = tool(ui, &icons::ERASER, "Take out", "Removes people or things from the image, and paints what was behind them", can_take);
        opens(ui, &take, can_take);
        if can_take {
            let (mut how, mut sharpen) = (None, false);
            let more = if finder::fills_ready() { "" } else { " The first time, it fetches a small model (LaMa, 206 MB), free for any use." };
            Popup::menu(&take).align(egui::RectAlign::RIGHT_START).gap(8.0).show(|ui| {
                ui.set_width(190.0);
                if ui.button("Remove it…").on_hover_text(format!("Click on what should go, and the background closes behind it. Takes some seconds on the processor.{more}")).clicked() {
                    how = Some(false);
                }
                if ui.button("Give it its own layer…").on_hover_text(format!("Then you can move it, and the background is whole behind it.{more}")).clicked() {
                    how = Some(true);
                }
                if sharpens {
                    ui.separator();
                    sharpen = ui.add_enabled(!busy, egui::Button::new("Sharpen what was painted")).on_hover_text("If it looks soft: a model goes over the last place once more. Qwen Image 2.1 does it best, and is used if you have it. Ctrl+Z brings this version back.").clicked();
                }
            });
            if let Some(lift) = how {
                self.choose_to_take(&ctx, lift);
            }
            if sharpen {
                self.sharpen();
            }
        }
        if tool(ui, &icons::FLIP, "Flip", "Left becomes right", free && !set).clicked() {
            if let Some(l) = self.picked.and_then(|id| self.scene.layer_mut(id)) {
                l.place.flip = !l.place.flip;
            }
        }
        if tool(ui, &icons::COPY, "Copy", "The same layer once more (Ctrl+D)", ready).clicked() {
            self.picked = self.picked.and_then(|id| self.scene.copy(id));
        }
        if tool(ui, &icons::TRASH, "Delete", if ready && !free { "It is locked. Its lock is in the list of layers." } else { "Takes the layer away (Delete)" }, free).clicked() {
            self.remove();
        }
    }

    fn pose_from_photo(&mut self, ctx: &Context, id: u64) {
        let Some(file) = rfd::FileDialog::new().set_title("A photo with the pose").add_filter("Image", &["png", "jpg", "jpeg", "webp"]).pick_file() else { return };
        self.problem = None;
        match gallery::open(&file) {
            Ok(photo) => self.poses = Some((id, Poses::people(ctx, rgb(&scene::at_most(photo.into_rgba8(), scene::LONGEST))))),
            Err(e) => self.problem = Some(format!("This photo can't be read: {e}")),
        }
    }

    fn ask_for_files(&mut self, ctx: &Context) {
        let files = rfd::FileDialog::new().set_title("Images for your scene").add_filter("Image", &["png", "jpg", "jpeg", "webp"]).pick_files();
        self.add_files(ctx, files.unwrap_or_default());
    }

    fn panel(&mut self, ui: &mut egui::Ui, by: &Blend) {
        let head = |ui: &mut egui::Ui, text: &str| {
            let text = theme::heavy(ui.painter(), text, 17.0, theme::YELLOW);
            let (rect, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 26.0), Sense::hover());
            ui.painter().galley(rect.left_center() - Vec2::new(0.0, text.size().y / 2.0), text, theme::YELLOW);
        };
        ui.horizontal(|ui| {
            for (kitchen, name) in [(false, "LAYERS"), (true, "RECIPES")] {
                let on = self.drawer.open == kitchen;
                let text = theme::heavy(ui.painter(), name, 13.5, theme::YELLOW);
                let (rect, r) = ui.allocate_exact_size(Vec2::new(text.size().x, 26.0), Sense::click());
                r.widget_info(|| egui::WidgetInfo::selected(egui::Role::Button, true, on, name));
                let ink = if on { theme::YELLOW } else if r.hovered() || r.has_focus() { theme::TEXT } else { theme::MUTED };
                ui.painter().galley_with_override_text_color(rect.left_center() - Vec2::new(0.0, text.size().y / 2.0), text, ink);
                if r.clicked() {
                    self.drawer.open = kitchen;
                    self.drawer.forget();
                }
                ui.add_space(2.0);
            }
            if self.drawer.open {
                return;
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let Size { w, h } = self.scene.size;
                let button = dropdown(ui, &format!("{w}×{h}"), theme::TEXT).on_hover_text("The size of the scene, and of your image");
                self.size_menu(&button);
            });
        });
        if self.drawer.open {
            ui.add_space(6.0);
            return self.recipes(ui, by);
        }
        // The choices for one layer stay in sight below the list.
        let below = match self.picked.and_then(|id| self.scene.layer(id)) {
            Some(l) if l.figure.is_some() => 540.0,
            Some(l) if l.ground.is_some() => 290.0,
            Some(l) if l.is_blank() => 200.0,
            Some(l) if l.backdrop.is_some() => 400.0,
            Some(l) if l.solid.is_some() => 390.0,
            Some(_) => 284.0,
            None => 0.0,
        };
        let all = ui.available_height();
        let high = (all - below).max(all * 0.3).max(ROW);
        egui::ScrollArea::vertical().max_height(high).auto_shrink([false, true]).show(ui, |ui| self.list(ui));
        ui.add_space(6.0);
        let ground = self.scene.has_set();
        let (mut eye, size) = (self.scene.eye, self.scene.size);
        let Some(l) = self.picked.and_then(|id| self.scene.layer_mut(id)) else { return };
        let name = l.name.chars().take(18).collect::<String>().to_uppercase();
        head(ui, &name);
        let l_id = l.id;
        let (mut rough, mut photo, mut people, mut stand) = (false, false, false, false);
        let free = self.poses.is_none();
        let waits = self.is_waiting(l_id);
        let aside = self.scene.shot.is_some();
        let fits = self.scene.layer(l_id).is_some_and(|l| self.scene.is_finished(l));
        let grey = self.grey();
        let (fresh, above) = (self.fresh, self.scene.layers.first().is_some_and(|l| l.id != l_id));
        let Some(l) = self.scene.layer_mut(l_id) else { return };
        let (mut render, mut renders) = (None, self.renders);
        egui::ScrollArea::vertical().id_salt("choices for a layer").auto_shrink([false, true]).show(ui, |ui| {
            (rough, photo) = figure_choices(ui, l, by, &mut self.cards, &mut self.problem);
            if l.figure.is_none() {
                description(ui, l);
            }
            // Only for somebody on their own. In a new scene, the model puts everybody anew.
            if l.is_picture() && !fresh && (l.cut.is_some() || above || l.is_recast()) {
                becomes(ui, l, by);
            }
            if l.backdrop.is_some() {
                places(ui, &mut l.who);
            }
            if l.backdrop.is_some() || l.plane().is_some() || l.solid.is_some() {
                render = surface(ui, l, waits, fits, aside, grey.iter().filter(|g| **g != l.id).count());
                surface_model(ui, &mut renders, if l.is_object() { &by.ready } else { &by.painters }, by.family);
            }
            if l.ground.is_some() {
                return ground_choices(ui, l, &mut eye, size);
            }
            if l.solid.is_some() {
                return solid_choices(ui, l, &mut eye);
            }
            if l.figure.is_some() {
                stand = stand_choices(ui, l, ground);
            }
            if l.is_blank() {
                return;
            }
            layer_choices(ui, l);
            if l.is_picture() {
                ui.add_space(6.0);
                let more = if finder::poses_ready() { "" } else { " The first time, it fetches a small model by Google (42 MB), free for any use." };
                people = ui.add_enabled(free, egui::Button::new("Turn its people into mannequins")).on_hover_text(format!("Puts a mannequin over each person, in the same pose.{more}")).clicked();
            }
        });
        self.renders = renders;
        match render {
            Some(Surface::This) => self.waiting.push(l_id),
            Some(Surface::All) => {
                self.waiting.extend(grey.into_iter().filter(|g| *g != l_id));
                self.waiting.push(l_id);
            }
            None => {}
        }
        let Some(l) = self.scene.layer(l_id) else { return };
        let (id, picture) = (l.id, people.then(|| rgb(&l.picture)));
        self.scene.eye = eye;
        if stand {
            self.scene.put_on_ground(id);
        }
        if rough {
            self.rough = Some(id);
        }
        if let Some(picture) = picture {
            self.problem = None;
            self.poses = Some((id, Poses::people(ui.ctx(), picture)));
        }
        if photo && free {
            self.pose_from_photo(ui.ctx(), id);
        }
    }

    fn size_menu(&mut self, button: &egui::Response) {
        let now = self.scene.size;
        let mut new = None;
        Popup::menu(button).align(egui::RectAlign::BOTTOM_END).gap(6.0).close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside).show(|ui| {
            ui.set_width(300.0);
            let shape = sizes::shape_of(now);
            for (r, three) in sizes::SHAPES.chunks(3).enumerate() {
                ui.columns(3, |uis| {
                    for (i, s) in three.iter().enumerate() {
                        if shape_chip(&mut uis[i], *s, shape == Some(r * 3 + i)).clicked() {
                            // About as large as before.
                            let far = |s: &Size| (s.megapixels() - now.megapixels()).abs();
                            new = sizes::of_shape(*s).into_iter().min_by(|a, b| far(a).total_cmp(&far(b)));
                        }
                    }
                });
            }
            for s in shape.map(|i| sizes::of_shape(sizes::SHAPES[i])).into_iter().flatten() {
                if size_row(ui, s, s == now).clicked() {
                    new = Some(s);
                }
            }
        });
        if let Some(s) = new.filter(|s| *s != now) {
            self.scene.set_size(s);
            self.made = None;
        }
    }

    /// The uppermost layer comes first. Pull one up or down to change the order.
    fn list(&mut self, ui: &mut egui::Ui) {
        ui.spacing_mut().item_spacing.y = 0.0;
        if self.scene.layers.is_empty() {
            ui.label(theme::muted("Nothing here yet. Add an image, a mannequin or an object. The first image becomes the background."));
            return;
        }
        let count = self.scene.layers.len();
        let top = ui.cursor().top();
        let mut put = None;
        for n in (0..count).rev() {
            let id = self.scene.layers[n].id;
            let (rect, r) = ui.allocate_exact_size(Vec2::new(ui.available_width(), ROW), Sense::hover());
            let on = self.picked == Some(id);
            let eye = Rect::from_center_size(Pos2::new(rect.left() + 18.0, rect.center().y), Vec2::splat(30.0));
            let lock = eye.translate(Vec2::new(28.0, 0.0));
            let rest = rect.with_min_x(lock.right());
            let row = ui.interact(rest, egui::Id::unique(("layer", id)), Sense::click_and_drag());
            if on || row.hovered() {
                ui.painter().rect_filled(rect, 0.0, if on { theme::RAISED } else { Color32::from_gray(0x1c) });
            }
            if on {
                ui.painter().rect_filled(rect.with_max_x(rect.left() + 3.0), 0.0, theme::YELLOW);
            }
            let l = &mut self.scene.layers[n];
            let see = ui.interact(eye, egui::Id::unique(("layer shown", id)), Sense::click());
            see.widget_info(|| egui::WidgetInfo::selected(egui::Role::CheckBox, true, l.shown, "Shown"));
            let ink = if see.hovered() { theme::TEXT } else if l.shown { theme::YELLOW } else { theme::MUTED };
            theme::icon(ui.painter(), if l.shown { &icons::EYE } else { &icons::EYE_OFF }, eye.center(), theme::ICON, ink);
            if see.on_hover_text(if l.shown { "Hide it" } else { "Show it" }).clicked() {
                l.shown = !l.shown;
            }
            let hold = ui.interact(lock, egui::Id::unique(("layer locked", id)), Sense::click());
            hold.widget_info(|| egui::WidgetInfo::selected(egui::Role::CheckBox, true, l.locked, "Locked"));
            let ink = if hold.hovered() { theme::TEXT } else if l.locked { theme::YELLOW } else { Color32::from_gray(0x58) };
            theme::icon(ui.painter(), if l.locked { &icons::LOCK } else { &icons::UNLOCK }, lock.center(), theme::ICON, ink);
            if hold.on_hover_text(if l.locked { "Unlock it" } else { "Lock it: it can't be moved, posed or deleted by accident, and clicks on the canvas go to what is behind it" }).clicked() {
                l.locked = !l.locked;
            }
            let place = Rect::from_min_size(Pos2::new(rest.left() + 4.0, rect.top() + 6.0), Vec2::splat(ROW - 12.0));
            ui.painter().rect_filled(place, 0.0, Color32::from_gray(0x50));
            if let Some(look) = self.looks.get(&id) {
                egui::Image::from_texture(&look.texture).paint_at(ui, fit(look.texture.resolution_vec2(), place));
            }
            let text = Rect::from_min_max(Pos2::new(place.right() + 12.0, rect.top()), Pos2::new(rect.right() - 6.0, rect.bottom()));
            if let Some((_, name)) = self.naming.as_mut().filter(|(i, _)| *i == id) {
                let edit = ui.put(text.shrink2(Vec2::new(0.0, 15.0)), egui::TextEdit::singleline(name));
                edit.request_focus();
                if edit.lost_focus() || ui.input(|i| i.key_pressed(Key::Enter) || i.key_pressed(Key::Escape)) || ui.input(|i| i.pointer.primary_pressed()) && !edit.contains_pointer() {
                    let name = self.naming.take().map(|n| n.1.trim().to_string()).unwrap_or_default();
                    if !name.is_empty() {
                        l.name = name;
                    }
                }
            } else {
                let p = ui.painter().with_clip_rect(text.intersect(ui.clip_rect()));
                p.text(Pos2::new(text.left(), text.center().y - 9.0), Align2::LEFT_CENTER, &l.name, FontId::proportional(15.0), if l.shown { theme::TEXT } else { theme::MUTED });
                let what = if !l.who.trim().is_empty() { l.who.trim() } else if l.figure.is_some() { "Mannequin" } else if l.solid.is_some() { "Shape" } else if l.ground.is_some() { "Up to the horizon" } else if l.cut.is_some() { "Cut out" } else if l.is_blank() { "Say what it is" } else { "Image" };
                p.text(Pos2::new(text.left(), text.center().y + 10.0), Align2::LEFT_CENTER, what, FontId::proportional(13.0), theme::MUTED);
            }
            row.widget_info(|| egui::WidgetInfo::selected(egui::Role::Button, true, on, &self.scene.layers[n].name));
            if row.double_clicked() {
                self.naming = Some((id, self.scene.layers[n].name.clone()));
            }
            if row.clicked() || row.drag_started() {
                self.picked = Some(id);
            }
            let fixed = self.scene.layers[n].locked;
            if let (true, Some(at)) = (row.dragged() && !fixed, row.interact_pointer_pos()) {
                ui.set_cursor_icon(CursorIcon::Grabbing);
                let from_top = ((at.y - top) / ROW).floor().clamp(0.0, (count - 1) as f32) as usize;
                put = Some((id, count - 1 - from_top));
            }
            r.on_hover_text("Drag it up or down to change the order. Double-click to rename it.");
        }
        if let Some((id, to)) = put {
            self.scene.put(id, to);
        }
    }

    /// Textures for all layers, made again only for what has changed.
    fn follow_looks(&mut self, ctx: &Context) {
        self.looks.retain(|id, _| self.scene.layers.iter().any(|l| l.id == *id));
        for l in &self.scene.layers {
            let from = (Arc::as_ptr(&l.picture) as usize, l.cut.as_ref().map_or(0, |c| Arc::as_ptr(c) as usize), l.frame);
            let old = self.looks.get(&l.id);
            if old.is_some_and(|o| o.from == from && o.soft == l.soft) {
                continue;
            }
            let mut small = old.filter(|o| o.from == from).map_or_else(|| l.small(SHARP).cleaned(), |o| o.small.clone());
            small.soft = l.soft;
            let img = small.drawn();
            let pixels = img.pixels().map(|p| Color32::from_rgba_premultiplied(p.0[0], p.0[1], p.0[2], p.0[3])).collect();
            let color = ColorImage::new([img.width() as usize, img.height() as usize], pixels);
            let options = TextureOptions { mipmap_mode: Some(egui::TextureFilter::Linear), ..TextureOptions::LINEAR };
            let texture = ctx.load_texture("layer", color, options);
            self.looks.insert(l.id, Look { from, small, soft: l.soft, texture });
        }
    }

    /// What the camera goes around. Without a ground there is nothing to go around yet.
    fn start_camera(&mut self) -> [f32; 3] {
        if !self.scene.has_set() {
            let floating: Vec<u64> = self.scene.layers.iter().filter(|l| l.figure.is_some() && !l.locked).map(|l| l.id).collect();
            self.scene.add_ground();
            for id in floating {
                self.scene.put_on_ground(id);
            }
        }
        (self.pen, self.grab) = (None, None);
        let stand = self.picked.and_then(|id| self.scene.layer(id)).and_then(|l| l.stand);
        stand.map_or(self.scene.center().0, |s| [s.at[0], 0.9, -s.at[1]])
    }

    /// The pointer moves the camera.
    fn move_camera(&mut self, ui: &egui::Ui, r: &egui::Response, point: [f32; 2], zoom: f32) {
        ui.set_cursor_icon(if r.dragged() { CursorIcon::Grabbing } else { CursorIcon::Grab });
        let shift = ui.input(|i| i.modifiers.shift);
        let way = match self.way {
            _ if shift || r.dragged_by(PointerButton::Middle) => Way::Aside,
            _ if r.dragged_by(PointerButton::Secondary) => Way::Around,
            way => way,
        };
        self.go(way, r.drag_delta(), zoom);
        self.wheel(ui, r);
        if r.clicked() {
            // From now on around this.
            self.picked = self.scene.at(point);
            if let Some(s) = self.picked.and_then(|id| self.scene.layer(id)).and_then(|l| l.stand) {
                self.camera = Some([s.at[0], 0.9, -s.at[1]]);
            }
        }
    }

    /// The camera goes along with a drag this long.
    fn go(&mut self, way: Way, by: Vec2, zoom: f32) {
        if by == Vec2::ZERO {
            return;
        }
        let place = match self.camera {
            Some(place) => place,
            None => self.start_camera(),
        };
        let eye = self.scene.eye;
        self.scene.look(match way {
            Way::Around => eye.orbit(place, by.x * 0.35, by.y * 0.25),
            Way::Nearer => eye.nearer(place, (-by.y * 0.012).exp()),
            Way::Aside => {
                let (new, far) = eye.aside([by.x / zoom, by.y / zoom], place);
                if let Some(c) = &mut self.camera {
                    *c = [place[0] + far[0], place[1] + far[1], place[2] + far[2]];
                }
                new
            }
        });
    }

    /// The wheel brings the camera nearer.
    fn wheel(&mut self, ui: &egui::Ui, r: &egui::Response) {
        let turned = ui.input(|i| i.smooth_scroll_delta().y / 300.0 + i.zoom_delta().ln());
        if turned != 0.0 && r.contains_pointer() {
            let place = self.camera.unwrap_or_else(|| self.start_camera());
            self.scene.look(self.scene.eye.nearer(place, turned.exp()));
        }
    }

    /// Whether there is anything to go around.
    fn is_3d(&self) -> bool {
        self.scene.has_set() || self.scene.layers.iter().any(|l| l.figure.is_some())
    }

    /// Nothing that a drag should move: the ground, the background, or a photo that is only a
    /// shadow of itself while the camera is elsewhere.
    fn is_open(&self, under: Option<u64>) -> bool {
        let Some(l) = under.and_then(|id| self.scene.layer(id)) else { return true };
        let flat = l.stand.is_none() && l.figure.is_none();
        let back = l.cut.is_none() && self.scene.layers.first().is_some_and(|b| b.id == l.id);
        l.ground.is_some() || flat && (back || self.scene.shot.is_some())
    }

    /// All that stands in the scene, seen from one side.
    fn view_from(&mut self, turn: f32, tilt: f32) {
        let (middle, wide) = self.scene.center();
        let (w, h) = (self.scene.size.w as f32, self.scene.size.h as f32);
        let far = (2.3 * wide * self.scene.eye.lens / w.min(h)).max(3.0);
        self.scene.look(self.scene.eye.looking(middle, far, turn, tilt, [w, h]));
        if self.camera.is_some() {
            self.camera = Some(middle);
        }
    }

    /// The camera in the upper right corner: a ball to go around with, whose axes are the sides
    /// to look from, and below it one handle to go aside and one to go nearer.
    fn gizmo(&mut self, ui: &mut egui::Ui, area: Rect, zoom: f32) {
        if !self.scene.has_set() && self.scene.layers.iter().all(|l| l.figure.is_none()) {
            return;
        }
        const LONG: f32 = 36.0;
        let middle = Pos2::new(area.right() - 64.0, area.top() + 64.0);
        let ball = ui.interact(Rect::from_center_size(middle, Vec2::splat(104.0)), egui::Id::unique("camera ball"), Sense::click_and_drag());
        let p = ui.painter().clone();
        p.circle_filled(middle, 52.0, Color32::from_black_alpha(if ball.hovered() || ball.dragged() { 215 } else { 150 }));
        let eye = self.scene.eye;
        let mut ends: Vec<_> = [("F", "Front", [0.0, 0.0, 1.0], 0.0, 0.0), ("R", "Right", [1.0, 0.0, 0.0], 90.0, 0.0), ("T", "Top", [0.0, 1.0, 0.0], 0.0, 89.9), ("", "Back", [0.0, 0.0, -1.0], 180.0, 0.0), ("", "Left", [-1.0, 0.0, 0.0], -90.0, 0.0)]
            .into_iter()
            .map(|(letter, name, way, turn, tilt)| {
                let [x, y, near] = eye.points(way);
                (letter, name, middle + Vec2::new(x, -y) * LONG, near, turn, tilt)
            })
            .collect();
        ends.sort_by(|a, b| a.3.total_cmp(&b.3));
        let over = ball.hover_pos().filter(|_| !ball.dragged()).and_then(|at| ends.iter().rposition(|e| e.2.distance(at) < 11.0));
        for (i, (letter, _, at, near, ..)) in ends.iter().enumerate() {
            let ink = if over == Some(i) { theme::TEXT } else { theme::YELLOW.gamma_multiply(0.62 + 0.38 * near.max(-1.0)) };
            if letter.is_empty() {
                p.circle_filled(*at, 7.0, theme::INK);
                p.circle_stroke(*at, 6.0, Stroke::new(1.5, ink));
            } else {
                p.line_segment([middle, *at], Stroke::new(2.0, ink));
                p.circle_filled(*at, 10.0, ink);
                p.text(*at, Align2::CENTER_CENTER, letter, FontId::proportional(13.0), theme::INK);
            }
        }
        let chosen = over.map(|i| (ends[i].1, ends[i].4, ends[i].5));
        let hint = chosen.map_or("Drag to go around the scene. Click on an end to look from there.".to_string(), |c| c.0.to_string());
        let handle = |ui: &egui::Ui, i: f32, icon, name: &'static str| {
            let place = Rect::from_center_size(middle + Vec2::new(i * 20.0, 74.0), Vec2::splat(34.0));
            let r = ui.interact(place, egui::Id::unique(name), Sense::click_and_drag());
            r.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, name));
            let on = r.hovered() || r.dragged();
            ui.painter().rect_filled(place, 0.0, Color32::from_black_alpha(if on { 215 } else { 150 }));
            theme::icon(ui.painter(), icon, place.center(), 24.0, if on { theme::TEXT } else { theme::YELLOW });
            let by = r.drag_delta();
            r.on_hover_text(name);
            by
        };
        let aside = handle(ui, -1.0, &icons::PAN, "Drag to go aside");
        let nearer = handle(ui, 1.0, &icons::ZOOM, "Drag up to go nearer, down to go away").y;
        let around = ball.drag_delta();
        let clicked = chosen.filter(|_| ball.clicked());
        ball.on_hover_text(hint);
        if clicked.is_none() && aside == Vec2::ZERO && nearer == 0.0 && around == Vec2::ZERO {
            return;
        }
        if let Some((_, turn, tilt)) = clicked {
            if !self.scene.has_set() {
                self.start_camera();
            }
            self.view_from(turn, tilt);
        } else if aside != Vec2::ZERO {
            self.go(Way::Aside, aside, zoom);
        } else if nearer != 0.0 {
            self.go(Way::Nearer, Vec2::new(0.0, nearer), zoom);
        } else {
            // The ball is small.
            self.go(Way::Around, around * 2.6, zoom);
        }
    }

    /// The camera that makes the image, as it stands in the scene, for whoever looks around.
    fn show_shot(&self, p: &egui::Painter, to_screen: impl Fn([f32; 2]) -> Pos2) {
        let (Some(shot), eye) = (self.scene.shot, self.scene.eye) else { return };
        let (w, h) = (self.scene.size.w as f32, self.scene.size.h as f32);
        let from = shot.at();
        let frame = shot.frame([w, h], 0.45);
        if frame.iter().chain([&from]).any(|c| eye.far(*c) < 0.2) {
            return;
        }
        let on = |v| to_screen(eye.see(v));
        let (from, frame) = (on(from), frame.map(on));
        let line = Stroke::new(2.0, theme::YELLOW);
        p.add(egui::Shape::closed_line(frame.to_vec(), line));
        for c in frame {
            p.line_segment([from, c], line);
        }
        // Which side is up.
        let (a, b) = (frame[0], frame[1]);
        let up = (a - frame[3]) * 0.3;
        p.add(egui::Shape::convex_polygon(vec![a + (b - a) * 0.3, a + (b - a) * 0.5 + up, a + (b - a) * 0.7], theme::YELLOW, Stroke::NONE));
        let low = frame.iter().map(|c| c.y).fold(from.y, f32::max);
        p.text(Pos2::new(frame[2].lerp(frame[3], 0.5).x, low + 6.0), Align2::CENTER_TOP, "Shot", FontId::proportional(13.0), theme::YELLOW);
    }

    /// The buttons of the camera, at the lower edge of the stage.
    fn camera_bar(&mut self, ui: &mut egui::Ui, area: Rect) {
        let looks = self.scene.shot.is_some();
        let on = self.camera.is_some();
        if !on && !looks {
            return;
        }
        let long = |sides: bool| if looks { 262.0 } else { 0.0 } + if sides { 190.0 } else { 0.0 } + if on { 246.0 } else { 0.0 };
        // The ball above has the sides, too.
        let area = area.with_min_x(area.left() + self.tabs);
        let sides = !on || long(true) < area.width() - 18.0;
        let size = Vec2::new(long(sides) + 18.0, 42.0);
        let bar = Rect::from_center_size(Pos2::new(area.center().x, area.bottom() - 25.0), size);
        ui.painter().rect_filled(bar, 0.0, Color32::from_black_alpha(215));
        let (mut view, mut keep, mut back) = (None, false, false);
        ui.scope_builder(UiBuilder::new().id_salt("camera").max_rect(bar.shrink(6.0)).layout(Layout::left_to_right(Align::Center)), |ui| {
            if on {
                let all = [(Way::Around, "Around", "Drag to go around the scene"), (Way::Aside, "Aside", "Drag to go left, right, up or down"), (Way::Nearer, "Nearer", "Drag up to go nearer, down to go away")];
                self.way = choices(ui, self.way, &all).unwrap_or(self.way);
                ui.add_space(8.0);
            }
            for (name, hint, turn, tilt) in [("Front", "From the front, as a new scene is seen", 0.0, 0.0), ("Side", "From the right side", 90.0, 0.0), ("Top", "From above: the best view to put things in their places", 0.0, 89.9)].into_iter().filter(|_| sides) {
                if ui.button(name).on_hover_text(hint).clicked() {
                    view = Some((turn, tilt));
                }
            }
            if looks {
                if sides {
                    ui.separator();
                }
                keep = ui.button("Use this view").on_hover_text("The image is made from here. A background photo keeps the angle it was taken from, so hide it or use New scene.").clicked();
                back = ui.button("Back to the shot").on_hover_text("To the camera that makes the image, as you left it").clicked();
            }
        });
        if let Some((turn, tilt)) = view {
            self.view_from(turn, tilt);
        }
        if keep {
            (self.scene.shot, self.camera) = (None, None);
        }
        if back {
            self.shot();
        }
    }

    /// Sees the scene as the image will be.
    pub fn shot(&mut self) {
        self.scene.back_to_shot();
        self.scene.arrange(true);
        self.camera = None;
    }

    fn stage(&mut self, ui: &mut egui::Ui, area: Rect, making: Making, by: &Blend) {
        self.follow_looks(&ui.ctx().clone());
        ui.painter().rect_filled(area, 0.0, Color32::from_black_alpha(150));
        let size = Vec2::new(self.scene.size.w as f32, self.scene.size.h as f32);
        // The drawers and the buttons of the camera stand below the canvas, not on it.
        self.place = Some(area);
        let mut room = area.shrink(18.0);
        room.max.y -= STRIP - 16.0 + self.drawn;
        room.max.y = room.max.y.max(room.min.y + 60.0);
        let whole = fit(size, room);
        let least = whole.width() / size.x;
        let r = ui.interact(area, egui::Id::unique("stage"), Sense::click_and_drag());
        if self.painted.1 != self.scene.size {
            // Another shape would be cut off at the old zoom.
            self.zoom = None;
        }
        // The camera is elsewhere, so the wheel moves it, too.
        let looks = self.scene.shot.is_some();
        let open = making.is_none() && self.made.is_none() && self.camera.is_none() && self.pen.is_none() && self.is_3d();
        if open && looks {
            self.wheel(ui, &r);
        } else if let Some(at) = r.hover_pos().filter(|_| making.is_none() && self.camera.is_none()) {
            let turned = ui.input(|i| i.smooth_scroll_delta().y / 300.0 + i.zoom_delta().ln());
            if turned != 0.0 {
                let old = self.zoom.unwrap_or(least);
                let new = (old * turned.exp()).clamp(least.min(old), 8.0);
                // What is under the pointer stays there.
                let middle = room.center() + self.offset;
                self.offset += (at - middle) * (1.0 - new / old);
                self.zoom = ((new / least - 1.0).abs() > 0.001).then_some(new);
            }
        }
        if self.zoom.is_none() {
            self.offset = Vec2::ZERO;
        }
        let zoom = self.zoom.unwrap_or(least);
        let (middle, right) = (r.dragged_by(PointerButton::Middle), r.dragged_by(PointerButton::Secondary));
        if open && right {
            self.go(if ui.input(|i| i.modifiers.shift) { Way::Aside } else { Way::Around }, r.drag_delta(), zoom);
        } else if open && middle && (looks || self.zoom.is_none()) {
            self.go(Way::Aside, r.drag_delta(), zoom);
        } else if self.camera.is_none() && (middle || right || self.made.is_some() && r.dragged()) {
            self.offset += r.drag_delta();
        }
        // No further than to its edges.
        let most = ((size * zoom - area.size()) / 2.0 + Vec2::splat(18.0)).max(Vec2::ZERO);
        self.offset = self.offset.clamp(-most, most);
        self.painted = (zoom, self.scene.size);
        let canvas = Rect::from_center_size(room.center() + self.offset, size * zoom);
        let to_screen = |p: [f32; 2]| canvas.min + Vec2::new(p[0], p[1]) * zoom;
        let to_scene = |p: Pos2| [(p.x - canvas.min.x) / zoom, (p.y - canvas.min.y) / zoom];
        let p = ui.painter().with_clip_rect(area.intersect(ui.clip_rect()));
        let inside = p.with_clip_rect(canvas.intersect(p.clip_rect()));

        if self.made.is_some() && making.is_none() {
            return self.show_made(ui, area, canvas, by);
        }
        if self.scene.layers.is_empty() && making.is_none() {
            return self.invite(ui, canvas, &r);
        }
        inside.rect_filled(canvas, 0.0, Color32::from_gray(scene::BACK));
        let draw = |p: &egui::Painter, l: &Layer, solid: f32| {
            let Some(look) = self.looks.get(&l.id) else { return };
            let mut mesh = egui::Mesh::with_texture(look.texture.id());
            let ink = Color32::from_white_alpha((l.opacity * solid * 255.0).round() as u8);
            for (at, uv) in l.corners().into_iter().zip([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]) {
                mesh.vertices.push(egui::epaint::Vertex { pos: to_screen(at), uv: uv.into(), color: ink });
            }
            mesh.indices = vec![0, 1, 2, 0, 2, 3];
            p.add(mesh);
        };
        // What is not in the image can still be seen while it is moved.
        if let Some(l) = self.picked.and_then(|id| self.scene.layer(id)).filter(|l| l.shown && making.is_none()) {
            draw(&p, l, 0.22);
            inside.rect_filled(canvas, 0.0, Color32::from_gray(scene::BACK));
        }
        for l in self.scene.layers.iter().filter(|l| l.shown) {
            // What is flat has only one side.
            let flat = self.scene.shot.is_some() && l.stand.is_none() && l.ground.is_none();
            draw(&inside, l, if flat { 0.07 } else { 1.0 });
        }
        if let Some(making) = making {
            inside.rect_filled(canvas, 0.0, Color32::from_black_alpha(130));
            return making(&inside, canvas);
        }
        let words = self.finder.as_ref().map(|f| f.1.words()).or(self.closing.as_ref().map(|c| c.2.words())).or(self.poses.as_ref().map(|f| f.1.words())).or((!self.reading.is_empty()).then(|| "Reading…".into())).or(self.opening.is_some().then(|| "Opening…".into())).or(self.over.map(|j| j.hint().into()));
        if let Some(text) = words {
            let text = p.layout_no_wrap(text, FontId::proportional(14.0), theme::TEXT);
            let around = Rect::from_min_size(canvas.min.max(area.min), text.size() + Vec2::new(20.0, 10.0));
            p.rect_filled(around, 0.0, Color32::from_black_alpha(200));
            p.galley(around.min + Vec2::new(10.0, 5.0), text, theme::TEXT);
        }

        self.show_shot(&inside, to_screen);
        // On a small canvas it would hide the scene.
        if canvas.width() > 360.0 && canvas.height() > 260.0 {
            self.gizmo(ui, canvas.intersect(area), zoom);
        }
        if self.camera.is_some() {
            if let Some(at) = ui.ctx().pointer_latest_pos() {
                self.move_camera(ui, &r, to_scene(at), zoom);
            }
            let text = p.layout_no_wrap(match self.way {
                Way::Around => "Drag to go around. The wheel goes nearer. Click on something to go around it.",
                Way::Aside => "Drag to go aside. The wheel goes nearer.",
                Way::Nearer => "Drag up to go nearer, down to go away.",
            }.into(), FontId::proportional(14.0), theme::TEXT);
            let around = Rect::from_min_size(area.min, text.size() + Vec2::new(20.0, 10.0));
            p.rect_filled(around, 0.0, Color32::from_black_alpha(200));
            p.galley(around.min + Vec2::new(10.0, 5.0), text, theme::TEXT);
            return self.camera_bar(ui, area);
        }
        self.camera_bar(ui, area);
        if let Some((form, _)) = &self.pen {
            let text = format!("Click four corners of {}. Hold Shift for more, then click the first one again. Esc stops.", if *form == Form::Area { "it on the ground" } else { "the wall" });
            let text = p.layout_no_wrap(text, FontId::proportional(14.0), theme::TEXT);
            let around = Rect::from_min_size(canvas.min.max(area.min), text.size() + Vec2::new(20.0, 10.0));
            p.rect_filled(around, 0.0, Color32::from_black_alpha(200));
            p.galley(around.min + Vec2::new(10.0, 5.0), text, theme::TEXT);
            return self.draw_with_pen(ui, &p, &r, to_screen, to_scene);
        }
        self.hold(ui, &r, to_scene, zoom);
        if self.free().is_some_and(|l| l.ground.is_some()) {
            // Its horizon can be dragged.
            let y = to_screen([0.0, self.scene.eye.skyline()]).y;
            p.line_segment([Pos2::new(canvas.left(), y), Pos2::new(canvas.right(), y)], Stroke::new(1.5, theme::YELLOW));
            let spot = Rect::from_center_size(Pos2::new(canvas.center().x, y), Vec2::splat(11.0));
            p.rect_filled(spot, 0.0, theme::INK);
            p.rect_filled(spot.shrink(2.0), 0.0, theme::YELLOW);
            return;
        }
        if let Some(l) = self.picked.and_then(|id| self.scene.layer(id)) {
            let corners = l.corners().map(to_screen);
            let handle = turn_handle(&corners, l.place.flip);
            let line = Stroke::new(1.5, theme::YELLOW);
            if l.locked {
                // Nothing to take hold of.
                if l.ground.is_none() {
                    p.add(egui::Shape::closed_line(corners.to_vec(), Stroke::new(1.5, theme::MUTED)));
                }
                return;
            }
            p.add(egui::Shape::closed_line(corners.to_vec(), line));
            p.line_segment([(corners[0] + corners[1].to_vec2()) / 2.0, handle], line);
            // Those of a mannequin, the first ones on top.
            let held = self.grab.as_ref().and_then(|g| if let Part::Joint(j) = g.part { Some(j) } else { None }).or(self.over);
            for j in l.figure.iter().flat_map(|_| Joint::ALL.iter().rev()) {
                let c = to_screen(l.of_picture(l.figure.expect("it is one").joint(*j)));
                if held == Some(*j) {
                    p.circle_stroke(c, 13.0, Stroke::new(1.5, theme::YELLOW));
                }
                let spot = Rect::from_center_size(c, Vec2::splat(9.0));
                p.rect_filled(spot, 0.0, theme::INK);
                p.rect_filled(spot.shrink(1.5), 0.0, if held == Some(*j) { theme::TEXT } else { theme::YELLOW });
            }
            for c in self.scene.vertices(l).into_iter().map(to_screen) {
                p.circle_filled(c, 6.5, theme::INK);
                p.circle_filled(c, 4.5, theme::TEXT);
            }
            for c in corners.into_iter().chain([handle]) {
                let spot = Rect::from_center_size(c, Vec2::splat(11.0));
                p.rect_filled(spot, 0.0, theme::INK);
                p.rect_filled(spot.shrink(2.0), 0.0, theme::YELLOW);
            }
        }
    }

    /// The corners become a piece of ground or a wall.
    fn close_pen(&mut self) {
        let Some((form, pixels)) = self.pen.take() else { return };
        match Block::drawn(form, &pixels, &self.scene.eye) {
            Some(b) => {
                let id = self.scene.add_solid(b.solid, Some(b.at));
                self.picked = Some(id);
            }
            None => self.problem = Some("Click at least three corners. Those of a wall start where it stands on the ground.".into()),
        }
    }

    /// Clicks with the pen, and what is drawn so far.
    fn draw_with_pen(&mut self, ui: &egui::Ui, p: &egui::Painter, r: &egui::Response, to_screen: impl Fn([f32; 2]) -> Pos2, to_scene: impl Fn(Pos2) -> [f32; 2]) {
        let Some((_, corners)) = &mut self.pen else { return };
        ui.set_cursor_icon(CursorIcon::Crosshair);
        let line = Stroke::new(1.5, theme::YELLOW);
        let spots: Vec<Pos2> = corners.iter().map(|c| to_screen(*c)).collect();
        for pair in spots.windows(2) {
            p.line_segment([pair[0], pair[1]], line);
        }
        let near = |at: Pos2| spots.len() > 2 && spots[0].distance(at) < NEAR;
        if let Some(at) = r.hover_pos() {
            if let Some(last) = spots.last() {
                p.line_segment([*last, if near(at) { spots[0] } else { at }], line);
            }
        }
        for (i, c) in spots.iter().enumerate() {
            let closes = i == 0 && r.hover_pos().is_some_and(near);
            let spot = Rect::from_center_size(*c, Vec2::splat(if closes { 17.0 } else { 11.0 }));
            p.rect_filled(spot, 0.0, theme::INK);
            p.rect_filled(spot.shrink(2.0), 0.0, theme::YELLOW);
        }
        let (pressed, at, shift) = ui.input(|i| (i.pointer.primary_pressed(), i.pointer.latest_pos(), i.modifiers.shift));
        let Some(at) = at.filter(|_| pressed && r.contains_pointer()) else { return };
        let closes = near(at);
        if !closes {
            corners.push(to_scene(at));
        }
        if closes || corners.len() == 4 && !shift || corners.len() == figure::set::CORNERS {
            self.close_pen();
        }
    }

    /// Takes, moves, scales and turns what is under the pointer.
    fn hold(&mut self, ui: &egui::Ui, r: &egui::Response, to_scene: impl Fn(Pos2) -> [f32; 2], zoom: f32) {
        let ctx = ui.ctx();
        let (pressed, down, shift, command) = ctx.input(|i| (i.pointer.primary_pressed(), i.pointer.primary_down(), i.modifiers.shift, i.modifiers.command));
        let Some(at) = ctx.pointer_latest_pos() else { return };
        let point = to_scene(at);
        if self.roaming && r.clicked() {
            self.picked = self.scene.at(point);
        }
        if let Some(id) = self.tap.take_if(|_| !down).filter(|_| r.clicked()) {
            self.picked = Some(id);
        }
        if !down {
            (self.grab, self.over, self.roaming) = (None, None, false);
        }
        if self.roaming {
            ctx.set_cursor_icon(CursorIcon::Grabbing);
            if r.dragged_by(PointerButton::Primary) {
                self.go(Way::Around, r.drag_delta(), zoom);
            }
            return;
        }
        if r.contains_pointer() && !down || pressed && r.is_pointer_button_down_on() {
            let near = |c: [f32; 2]| (c[0] - point[0]).hypot(c[1] - point[1]) * zoom < NEAR;
            let picked = self.picked.and_then(|id| self.scene.layer(id));
            let part = picked.filter(|l| !l.locked).and_then(|l| {
                let corners = l.corners();
                let handle = turn_handle(&corners.map(|c| Pos2::new(c[0], c[1]) * zoom), l.place.flip) / zoom;
                let gap = |j: &Joint| {
                    let c = l.of_picture(l.figure?.joint(*j));
                    Some(((c[0] - point[0]).hypot(c[1] - point[1]) * zoom, *j))
                };
                let joint = Joint::ALL.iter().filter_map(gap).filter(|g| g.0 < NEAR).min_by(|a, b| a.0.total_cmp(&b.0));
                let vertex = self.scene.vertices(l).into_iter().position(near);
                if let Some(n) = vertex {
                    Some(Part::Vertex(n))
                } else if l.ground.is_some() {
                    ((self.scene.eye.skyline() - point[1]).abs() * zoom < NEAR).then_some(Part::Horizon)
                } else if let Some((_, j)) = joint {
                    Some(Part::Joint(j))
                } else if near([handle.x, handle.y]) {
                    Some(Part::Turn)
                } else {
                    corners.into_iter().any(near).then_some(Part::Corner)
                }
            });
            let under = self.scene.at(point);
            // A picture that is picked keeps the drag, or nobody could move the background behind
            // a mannequin.
            let held = part.is_none() && self.scene.shot.is_none() && picked.is_some_and(|l| !l.locked && l.is_picture() && l.stand.is_none() && l.shown && l.is_at(point) && (under == Some(l.id) || !under.and_then(|id| self.scene.layer(id)).is_some_and(Layer::is_picture)));
            // With Ctrl even a background that isn't picked moves.
            let open = part.is_none() && !held && !command && self.is_3d() && self.is_open(under);
            self.over = part.and_then(|p| if let Part::Joint(j) = p { Some(j) } else { None });
            ctx.set_cursor_icon(match (part, under) {
                (Some(Part::Turn), _) => CursorIcon::Alias,
                (Some(Part::Joint(_) | Part::Vertex(_)), _) => CursorIcon::Grab,
                (Some(Part::Horizon), _) => CursorIcon::ResizeVertical,
                (Some(_), _) => CursorIcon::ResizeNwSe,
                _ if open => CursorIcon::Grab,
                (None, Some(_)) => CursorIcon::Move,
                _ => CursorIcon::Default,
            });
            if pressed {
                ctx.memory_mut(|m| m.stop_text_input());
                if open {
                    self.roaming = true;
                    return;
                }
                if held {
                    self.tap = under;
                } else if part.is_none() {
                    self.picked = under;
                }
                let layer = self.picked.and_then(|id| self.scene.layer(id)).cloned();
                self.grab = layer.map(|layer| Grab { layer, part: part.unwrap_or(Part::Inside), from: point });
            }
        }
        if let (true, Some(j), Some(l)) = (r.double_clicked(), self.over, self.picked.and_then(|id| self.scene.layer_mut(id))) {
            if let Some(mut f) = l.figure {
                f.through(j);
                l.set_figure(f, true);
            }
        }
        let Some(g) = &self.grab else { return };
        // What belongs to the 3D set moves on the ground.
        let by = [point[0] - g.from[0], point[1] - g.from[1]];
        let far = by[0].hypot(by[1]) * zoom > 2.0;
        match g.part {
            Part::Horizon => {
                if far {
                    let high = self.scene.size.h as f32;
                    let eye = &mut self.scene.eye;
                    eye.horizon += point[1].clamp(-high, high * 0.99) - eye.skyline();
                }
                return;
            }
            Part::Vertex(n) => {
                if far {
                    self.scene.move_vertex(&g.layer, n, point);
                }
                return;
            }
            Part::Inside if g.layer.ground.is_some() => return,
            Part::Inside if g.layer.stand.is_some() => {
                if far || self.scene.layer(g.layer.id).is_some_and(|l| l.stand != g.layer.stand) {
                    let by = if !shift { by } else if by[0].abs() > by[1].abs() { [by[0], 0.0] } else { [0.0, by[1]] };
                    self.scene.move_by(&g.layer, by);
                }
                return;
            }
            _ => {}
        }
        let Some(l) = self.scene.layer_mut(g.layer.id) else { return };
        let old = g.layer.place;
        let from_middle = |p: [f32; 2]| Vec2::new(p[0] - old.at[0], p[1] - old.at[1]);
        match g.part {
            Part::Inside => {
                let mut by = Vec2::new(point[0] - g.from[0], point[1] - g.from[1]);
                if shift {
                    // Straight, whichever way it goes further.
                    by = if by.x.abs() > by.y.abs() { Vec2::new(by.x, 0.0) } else { Vec2::new(0.0, by.y) };
                }
                // A click alone moves nothing.
                if by.length() * zoom > 2.0 || l.place.at != old.at {
                    l.place.at = [old.at[0] + by.x, old.at[1] + by.y];
                }
            }
            Part::Joint(j) => {
                let Some(mut f) = g.layer.figure else { return };
                let (from, to) = (g.layer.to_picture(g.from), g.layer.to_picture(point));
                if (to[0] - from[0]).hypot(to[1] - from[1]) * old.scale * zoom > 2.0 || l.figure != g.layer.figure {
                    let start = f.joint(j);
                    // Twice, because what is nearer looks larger.
                    (0..2).for_each(|_| f.pull(j, [start[0] + to[0] - from[0], start[1] + to[1] - from[1]]));
                    if l.figure != Some(f) {
                        l.set_figure(f, false);
                        self.rough = Some(g.layer.id);
                    }
                }
            }
            Part::Horizon | Part::Vertex(_) => {}
            Part::Corner if l.stand.is_some() => {
                let k = (from_middle(point).length() / from_middle(g.from).length().max(1.0)).clamp(0.05, 20.0);
                if let (Some(solid), Some(old)) = (&mut l.solid, g.layer.solid) {
                    *solid = old;
                    solid.resize(old.size.map(|v| v * k));
                } else if let (Some(stand), Some(old)) = (&mut l.stand, g.layer.stand) {
                    stand.tall = (old.tall * k).clamp(0.05, 20.0);
                }
            }
            Part::Turn if l.solid.is_some() => {
                if let (Some(solid), Some(old)) = (&mut l.solid, g.layer.solid) {
                    let turn = old.turn - (from_middle(point).angle() - from_middle(g.from).angle()).to_degrees();
                    let turn = if shift { (turn / 15.0).round() * 15.0 } else { turn };
                    solid.turn = (turn + 180.0).rem_euclid(360.0) - 180.0;
                }
            }
            Part::Corner => l.resize(old.scale * from_middle(point).length() / from_middle(g.from).length().max(1.0)),
            Part::Turn => {
                let turn = old.turn + from_middle(point).angle() - from_middle(g.from).angle();
                let step = 15f32.to_radians();
                l.place.turn = if shift { (turn / step).round() * step } else { turn };
            }
        }
    }

    /// An empty stage.
    fn invite(&mut self, ui: &mut egui::Ui, canvas: Rect, r: &egui::Response) {
        theme::brackets(ui.painter(), canvas, theme::YELLOW);
        let busy = !self.reading.is_empty() || self.opening.is_some();
        let (large, small) = if busy { ("ONE MOMENT", "") } else { ("BUILD A SCENE", "Drop images here, or click to choose them. The first one becomes the background.") };
        let text = theme::heavy(ui.painter(), large, 30.0, theme::YELLOW);
        ui.painter().galley(canvas.center() - Vec2::new(text.size().x / 2.0, text.size().y), text, theme::YELLOW);
        ui.painter().text(canvas.center() + Vec2::new(0.0, 14.0), Align2::CENTER_TOP, small, FontId::proportional(15.0), theme::MUTED);
        if r.hovered() && !busy {
            ui.set_cursor_icon(CursorIcon::PointingHand);
        }
        if r.clicked() && !busy {
            self.ask_for_files(&ui.ctx().clone());
        }
    }

    /// The new image, in the place of the scene.
    fn show_made(&mut self, ui: &mut egui::Ui, area: Rect, canvas: Rect, by: &Blend) {
        let Some(made) = &self.made else { return };
        let p = ui.painter().with_clip_rect(area.with_max_y(area.bottom() - STRIP - self.drawn).intersect(ui.clip_rect()));
        let place = fit(made.texture.resolution_vec2(), canvas);
        p.image(made.texture.id(), place, Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);
        let bar = Rect::from_min_max(Pos2::new(area.left() + self.tabs + 8.0, area.bottom() - STRIP + 3.0), Pos2::new(area.right(), area.bottom() - 3.0));
        let (mut back, mut join) = (false, None);
        ui.scope_builder(UiBuilder::new().id_salt("studio made").max_rect(bar.shrink2(Vec2::new(8.0, 7.0))), |ui| {
            ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                back = action(ui, &icons::UNDO, "Back to the scene", true).on_hover_text("Everything is still there (Esc)").clicked();
                if let Some(f) = &made.file {
                    if action(ui, &icons::PLUS, "Add as a layer", true).on_hover_text("On top of the scene, to go on from here").clicked() {
                        join = Some(f.clone());
                    }
                }
                if let Some(f) = made.file.as_ref().filter(|_| (by.remade().is_some() || !by.styles.is_empty()) && by.family.is_some()) {
                    if action(ui, &icons::BRUSH, if by.styles.is_empty() { "Change the medium" } else if by.styles.len() > 1 && !by.mix { "Add the styles" } else { "Add the style" }, true).on_hover_text("Only the medium and the style are made, in one step. The scene stays as it is, without the ones it had before.").clicked() {
                        self.restyle = Some(f.clone());
                    }
                }
                if let (Some(f), Some(n)) = (&made.file, by.larger.and_then(|l| l.1)) {
                    if action(ui, &icons::FULL, &format!("Upscale {n}×"), true).on_hover_text("Larger and sharper, as a new image. The choices are under Upscale below.").clicked() {
                        self.enlarge = Some(f.clone());
                    }
                }
                ui.label(theme::muted("It is in your gallery, too."));
            });
        });
        if let Some(f) = join {
            self.joins = Some(name_for(&f));
            self.add_files(&ui.ctx().clone(), vec![f]);
        }
        if back {
            self.made = None;
        }
    }

    /// A scene to look at, without a click.
    #[cfg(debug_assertions)]
    pub fn demo(&mut self, ctx: &Context, files: &[PathBuf], mode: &str, cast: Option<&RefMod>) {
        self.began = true;
        self.drawer.open = mode.starts_with("studio-kitchen");
        if mode.starts_with("studio-face") {
            return self.table.demo(ctx, files, mode == "studio-face-cooked");
        }
        for (i, f) in files.iter().enumerate() {
            let id = self.scene.add(name_for(f), gallery::open(f).expect("a picture").into_rgba8());
            if i > 0 {
                let wide = self.scene.size.w as f32;
                let far = wide * (0.2 + 0.4 * i as f32 / files.len() as f32);
                let l = self.scene.layer_mut(id).expect("just added");
                l.place.at[0] += far - wide * 0.35;
                l.place.turn = if mode == "studio-turned" { 0.2 } else { 0.0 };
                self.picked = Some(id);
            }
        }
        if mode == "studio-figure" {
            let one = |n: usize, shape: f32| {
                let (pose, around) = figure::pose(n);
                Figure { shape, around, ..Figure::new(pose) }
            };
            for (n, shape, x, who) in [(7, 1.0, 0.3, "a woman in a football jersey"), (3, 0.0, 0.68, "a man in a denim jacket")] {
                let id = self.scene.add_figure(if n == 3 { "Runner".into() } else { "Chaser".into() }, one(n, shape));
                let Size { w, h } = self.scene.size;
                let l = self.scene.layer_mut(id).expect("just added");
                (l.place.at, l.who) = ([w as f32 * x, h as f32 * 0.56], who.into());
                l.resize(l.place.scale * 0.85);
                self.picked = Some(id);
            }
        }
        if let (Some(l), "studio-pose") = (self.scene.layers.first(), mode) {
            self.poses = Some((l.id, Poses::people(ctx, rgb(&l.picture))));
            self.picked = Some(l.id);
        }
        self.scene.name = if files.is_empty() { String::new() } else { "Rainy night".into() };
        self.words = if files.is_empty() { String::new() } else { "a woman in a green raincoat on a rainy neon street at night, a photograph".into() };
        if mode == "studio-figure" {
            self.words = "a chase through a rainy neon street at night, a photograph".into();
            if let (Some(file), Some(l)) = (cast, self.picked.and_then(|id| self.scene.layer_mut(id))) {
                (l.cast, l.who) = (Some(refmods::file_name(&file.file)), String::new());
                l.set_figure(Figure { shape: 0.8, ..l.figure.expect("a mannequin") }, true);
            }
            println!("{}", self.wish(Family::Klein9, Light::Natural, cast.map_or(&[], std::slice::from_ref)));
        }
        if mode == "studio-pose" {
            (self.scene.name, self.words) = ("Under the tree".into(), "an astronaut resting under a tree at night, a photograph".into());
        }
        if let (Some(id), "studio-cut") = (self.picked, mode) {
            // Beside the middle, on the ground.
            let Size { w, h } = self.scene.size;
            let l = self.scene.layer_mut(id).expect("picked");
            l.place.at = [w as f32 * 0.33, h as f32 - l.sides()[1] * l.place.scale / 2.0];
            self.cut_out(ctx, Wanted::People);
        }
        if let (Some(l), "studio-recast") = (self.picked.and_then(|id| self.scene.layer_mut(id)), mode) {
            l.cast = refmods::Shelf::new(store::home().join("user/refmods")).all.first().map(|r| refmods::file_name(&r.file));
        }
        if mode == "studio-things" {
            // Something lies in front of a mannequin.
            let (pose, around) = figure::pose(0);
            let id = self.scene.add_figure("Mannequin".into(), Figure { around, ..Figure::new(pose) });
            self.scene.put(id, 1);
            self.cut_background(ctx);
        }
        if mode == "studio-take" {
            self.picked = self.scene.layers.first().map(|l| l.id);
            self.choose_to_take(ctx, false);
            if let Some((_, painter, _)) = &mut self.painter {
                painter.demo_click(ctx, [0.5, 0.6]);
            }
        }
        if mode.starts_with("studio-set") || mode == "studio-styles" || mode == "studio-ground" || mode == "studio-pen" {
            let name = |s: &mut Scene, id: u64, who: &str| {
                if let Some(l) = s.layer_mut(id) {
                    l.who = who.into();
                }
            };
            let h = self.scene.size.h as f32;
            self.scene.eye.horizon = h * 0.55;
            let ground = self.scene.add_ground();
            name(&mut self.scene, ground, "wet cobblestones");
            let wall = self.scene.add_solid(Solid { size: [3.4, 2.4, 0.2], turn: -50.0, ..Solid::new(Form::Wall) }, Some([2.1, 5.2]));
            name(&mut self.scene, wall, "a mossy stone wall");
            let seat = self.scene.add_solid(Solid { size: [1.5, 0.45, 0.5], turn: 12.0, ..Solid::new(Form::Box) }, Some([-0.9, 4.5]));
            name(&mut self.scene, seat, "an old park bench");
            for (n, shape, at, who) in [(4, 1.0, [-0.95, 4.05], "a woman in a green raincoat"), (3, 0.0, [0.75, 4.4], "a man in a denim jacket")] {
                let (pose, around) = figure::pose(n);
                let id = self.scene.add_figure(self.next_mannequin(), Figure { shape, around, ..Figure::new(pose) });
                let l = self.scene.layer_mut(id).expect("just added");
                (l.stand, l.who) = (Some(figure::set::Stand::new(at)), who.into());
                self.picked = Some(id);
            }
            match mode {
                "studio-set-paint" | "studio-set-paint-around" => {
                    // Pictures of the demo, as a wall and as the ground.
                    for (id, file) in [(ground, "APP_DEMO_GROUND"), (wall, "APP_DEMO_WALL")] {
                        let img = std::env::var(file).ok().and_then(|f| gallery::open(Path::new(&f)).ok());
                        if let (Some(img), Some(l)) = (img, self.scene.layer_mut(id)) {
                            lay(l, img.into_rgb8());
                        }
                    }
                    let done = self.alone(seat);
                    if let (Ok((_, side, _)), Some(img)) = (done, std::env::var("APP_DEMO_OBJECT").ok().and_then(|f| gallery::open(Path::new(&f)).ok())) {
                        self.scene.layer_mut(seat).expect("just added").dress(Some(Skin::new(img.into_rgba8(), side)));
                    }
                    self.picked = Some(if std::env::var_os("APP_DEMO_TILE").is_some() { ground } else { seat });
                }
                "studio-ground" => self.picked = Some(ground),
                "studio-set-backdrop" => {
                    let id = self.scene.add_backdrop();
                    self.scene.layer_mut(id).expect("just added").who = std::env::var("APP_DEMO_PLACE").unwrap_or_default();
                    self.picked = Some(id);
                }
                "studio-pen" => self.pen = Some((Form::Panel, vec![[200.0, 420.0], [620.0, 560.0], [620.0, 860.0]])),
                _ => {}
            }
            if std::env::var_os("APP_DEMO_LOCK").is_some() {
                self.scene.layers.iter_mut().for_each(|l| l.locked = true);
            }
            let (middle, wide) = self.scene.center();
            match mode {
                "studio-set-around" | "studio-set-paint-around" => {
                    self.camera = Some(middle);
                    self.scene.look(self.scene.eye.orbit(middle, 55.0, 22.0));
                }
                "studio-set-away" => {
                    self.scene.look(self.scene.eye.orbit(middle, 118.0, 24.0).nearer(middle, 0.42));
                }
                "studio-set-top" => {
                    self.camera = Some(middle);
                    self.scene.look(self.scene.eye.looking(middle, 2.3 * wide * self.scene.eye.lens / h, 0.0, 89.9, [self.scene.size.w as f32, h]));
                }
                _ => {}
            }
            self.scene.arrange(true);
            println!("{}", self.wish(Family::Klein9, Light::Natural, &[]));
            if std::env::var_os("APP_DEMO_HIGH").is_some() {
                self.scene.size = Size { w: 1184, h: 1776 };
                self.scene.arrange(true);
            }
        }
        if mode == "studio-poses" {
            let (pose, around) = figure::pose(3);
            self.picked = Some(self.scene.add_figure("Mannequin".into(), Figure { around, ..Figure::new(pose) }));
            self.cards.open = true;
        }
        self.settled = self.scene.clone();
        self.changed = Some(Instant::now());
    }
}

fn choice(ui: &mut egui::Ui, name: &str, inside: impl FnOnce(&mut egui::Ui)) {
    ui.horizontal(|ui| {
        let (rect, _) = ui.allocate_exact_size(Vec2::new(66.0, 30.0), Sense::hover());
        ui.painter().text(rect.left_center(), Align2::LEFT_CENTER, name, FontId::proportional(14.5), theme::MUTED);
        inside(ui);
    });
}

fn slide(ui: &mut egui::Ui, name: &str, slider: egui::Slider, hint: &str) {
    choice(ui, name, |ui| {
        // All numbers in boxes of the same width, or each row would push the next one out.
        ui.spacing_mut().interact_size.x = 72.0;
        ui.spacing_mut().slider_width = ui.available_width() - 72.0 - ui.spacing().item_spacing.x;
        rail(ui, slider).on_hover_text(hint);
    });
}

fn description(ui: &mut egui::Ui, l: &mut Layer) {
    choice(ui, "What", |ui| {
        let hint = match (l.solid.map(|s| s.form), l.ground) {
            (Some(Form::Wall | Form::Panel), _) => "a mossy stone wall",
            (Some(Form::Area), _) => "a red carpet",
            (Some(Form::Stairs), _) => "old wooden stairs",
            (Some(_), _) => "a park bench",
            (_, Some(_)) => "wet cobblestones",
            _ if l.backdrop.is_some() => "a quiet street in Kyoto after rain",
            _ => "a rusty car",
        };
        let edit = egui::TextEdit::singleline(&mut l.who).hint_text(hint).desired_width(f32::INFINITY).margin(egui::Margin::symmetric(8, 6));
        ui.add(edit).on_hover_text("What it is, in your words. The model hears it, and where it is.");
    });
}

/// Which images were asked for.
enum Surface {
    This,
    /// And all the others that are grey.
    All,
}

/// An image for a wall or the ground, made on its own. It stays the same from every side.
fn surface(ui: &mut egui::Ui, l: &mut Layer, waits: bool, fits: bool, aside: bool, others: usize) -> Option<Surface> {
    let mut asked = None;
    ui.add_space(4.0);
    ui.horizontal_wrapped(|ui| {
        if waits {
            ui.spinner();
            ui.label(theme::muted("Its image is being made"));
            return;
        }
        let painted = l.is_painted() || l.skin.is_some() || l.backdrop == Some(true);
        let object = l.is_object();
        let said = !l.who.trim().is_empty();
        let hint = if l.backdrop.is_some() { "Makes only this place, with room for everybody who comes in front of it. Try again until you like it. Ctrl+Z brings the last one back." } else if object { "Makes only this object, from where the camera of your image stands, and puts it in its place. Try again until you like it. If you turn it or go around it, it is grey until you render it for the new side." } else { "Makes an image of only this surface and lays it on in 3D. It stays the same from every angle, and the last image only has to light it." };
        if ui.add_enabled(said, egui::Button::new(if painted { "Render again" } else { "Render" })).on_hover_text(hint).on_disabled_hover_text("Say what it is first").clicked() {
            asked = Some(Surface::This);
        }
        if others > 0 && ui.add_enabled(said, egui::Button::new(format!("And {others} more"))).on_hover_text("Also everything else that you described and that is still grey: walls, the ground and objects").clicked() {
            asked = Some(Surface::All);
        }
        if !object && l.backdrop.is_none() && ui.button("Image…").on_hover_text("Your own picture of a surface, like a photo of a wall or a floor, taken straight on").clicked() {
            let file = rfd::FileDialog::new().set_title("A picture of a surface").add_filter("Image", &["png", "jpg", "jpeg", "webp"]).pick_file();
            if let Some(img) = file.and_then(|f| gallery::open(&f).ok()) {
                lay(l, image::DynamicImage::ImageRgba8(scene::at_most(img.into_rgba8(), 2048)).into_rgb8());
            }
        }
        if painted && l.backdrop.is_none() && ui.button("Grey").on_hover_text("Takes its image off").clicked() {
            l.cover(None, [1.0; 2]);
            l.dress(None);
        }
    });
    if let Some((metres, tiled)) = l.paint.as_ref().filter(|_| l.is_painted()).map(|p| (p.metres, p.tiled)) {
        let mut wide = metres[0];
        slide(ui, "Tile", egui::Slider::new(&mut wide, 0.1..=20.0).logarithmic(true).suffix(" m").max_decimals(2), "How wide one image of it is. Smaller makes the stones, bricks or boards smaller, and lays more of them.");
        let mut again = tiled;
        choice(ui, "Edges", |ui| {
            let ways = [(true, "Repeat", "Starts again at its edges. For seamless textures."), (false, "Mirror", "Goes on as in a mirror, so that no seam shows. For photos and rendered surfaces.")];
            again = choices(ui, tiled, &ways).unwrap_or(tiled);
        });
        // The slider rounds what it shows.
        let times = if (wide - metres[0]).abs() > 0.004 { wide / metres[0] } else { 1.0 };
        l.tile(metres.map(|m| m * times), again);
    }
    if l.skin.is_some() && !fits && !waits {
        let words = if aside { "Its image only fits the side that your shot sees. It is still there." } else { "Its image was made for another side. Turn it back, or render it again." };
        ui.label(theme::muted(words));
    }
    asked
}

/// Which model renders walls, floors and objects.
fn surface_model(ui: &mut egui::Ui, now: &mut Option<Family>, all: &[Family], whole: Option<Family>) {
    if all.len() < 2 {
        return;
    }
    // One that can't do this is not used for it.
    let picked = now.filter(|f| all.contains(f));
    choice(ui, "Model", |ui| {
        let same = "Same as the image";
        let button = dropdown(ui, picked.map_or(same, Family::name), theme::TEXT).on_hover_text("The model for Render. The whole image has its own, below the canvas.");
        Popup::menu(&button).align(egui::RectAlign::BOTTOM_START).gap(6.0).show(|ui| {
            ui.set_width(280.0);
            ui.spacing_mut().item_spacing.y = 2.0;
            for f in std::iter::once(None).chain(all.iter().copied().map(Some)) {
                let end = if f.is_none() { whole.map_or("", Family::name) } else { "" };
                if choice_row(ui, f.map_or(same, Family::name), end, f == picked).clicked() {
                    *now = f;
                    ui.close();
                }
            }
        });
    });
}

/// The user's own picture of a surface goes on it.
fn lay(l: &mut Layer, img: RgbImage) {
    let Some([w, h]) = l.plane() else { return };
    // Its own shape stays. It covers the longer side.
    let shape = img.width() as f32 / img.height() as f32;
    let metres = if w / h > shape { [w, w / shape] } else { [h * shape, h] };
    let tiled = Paint::is_seamless(&img);
    // A texture that was made to be laid again and again shows a few steps of a wall, and so
    // does a photo of a floor.
    let less = if tiled || l.ground.is_some() { (TILE / metres[0]).min(1.0) } else { 1.0 };
    let metres = metres.map(|m| m * less);
    l.cover(Some(img), metres);
    l.tile(metres, tiled);
}

/// Whether a mannequin stands on the ground. Says when it should.
fn stand_choices(ui: &mut egui::Ui, l: &mut Layer, ground: bool) -> bool {
    let Some(stand) = &mut l.stand else {
        ui.add_space(4.0);
        let hint = if ground { "It stands where its feet are now. Further back it gets smaller." } else { "Lays a ground below it. Then it stands there, and gets smaller further back." };
        return ui.button("Put on the ground").on_hover_text(hint).clicked();
    };
    let mut up = stand.up * 100.0;
    slide(ui, "Lift", egui::Slider::new(&mut up, 0.0..=250.0).suffix(" cm").max_decimals(0), "How high above the ground it is, for a jump. Its shadow stays below.");
    if (up - stand.up * 100.0).abs() > 0.01 {
        stand.up = up / 100.0;
    }
    ui.add_space(4.0);
    if ui.button("Let it float again").on_hover_text("Then it goes wherever you drag it, in any size").clicked() {
        l.stand = None;
    }
    false
}

fn ground_choices(ui: &mut egui::Ui, l: &mut Layer, eye: &mut Eye, size: Size) {
    choice(ui, "Shows", |ui| {
        let all = [(Ground::Lines, "Lines", "Lines for you. They aren't in the image, and the model draws its own shadows."), (Ground::Shadows, "Sun", "Hard shadows, too, as from a sun at the upper left"), (Ground::Solid, "Grey", "A grey ground that becomes what you describe. It covers the background below the horizon.")];
        l.ground = choices(ui, l.ground.unwrap_or_default(), &all).or(l.ground);
    });
    let high = size.h as f32;
    let mut v = eye.horizon / high * 100.0;
    slide(ui, "Horizon", egui::Slider::new(&mut v, -50.0..=99.0).suffix("%").max_decimals(0), "How far down in the image the ground ends. You can also drag its line. Draw a tile, a carpet or a door mat on the ground, and it can be found from that.");
    if (v - eye.horizon / high * 100.0).abs() > 0.01 {
        eye.horizon = v / 100.0 * high;
    }
    slide(ui, "Eye", egui::Slider::new(&mut eye.high, 0.2..=12.0).logarithmic(true).suffix(" m").max_decimals(1), "How high the camera is above the ground. Lower makes everybody larger.");
    // As a photographer would say it, for a picture 24 mm high.
    let mut lens = eye.lens / high * 24.0;
    let old = lens;
    slide(ui, "Lens", egui::Slider::new(&mut lens, 14.0..=135.0).logarithmic(true).suffix(" mm").max_decimals(0), "Short: wide, and what is near looks large. Long: far away, and flat.");
    if (lens - old).abs() > 0.01 {
        eye.lens = lens / 24.0 * high;
    }
}

fn solid_choices(ui: &mut egui::Ui, l: &mut Layer, eye: &mut Eye) {
    let (Some(solid), Some(stand)) = (&mut l.solid, &mut l.stand) else { return };
    let mut size = solid.size;
    let names: &[(usize, &str)] = match solid.form {
        Form::Wall | Form::Panel => &[(0, "Width"), (1, "Height")],
        _ => &[(0, "Width"), (1, "Height"), (2, "Depth")],
    };
    for (i, name) in names {
        slide(ui, name, egui::Slider::new(&mut size[*i], 0.02..=20.0).logarithmic(true).clamping(egui::SliderClamping::Never).suffix(" m").max_decimals(2), "In metres. A person is about 1.7 m, a chair 0.45 m.");
    }
    if size != solid.size {
        solid.resize(size);
    }
    // The slider alone would round it, even when nobody touches it.
    let mut turn = solid.turn.round();
    slide(ui, "Turn", egui::Slider::new(&mut turn, -180.0..=180.0).suffix("°").max_decimals(0), "Turns it on the ground");
    if turn != solid.turn.round() {
        solid.turn = turn;
    }
    slide(ui, "Lift", egui::Slider::new(&mut stand.up, 0.0..=5.0).suffix(" m").max_decimals(2), "How high it hangs above the ground");
    if solid.form == Form::Area && solid.outline.is_some_and(|o| o.corners().len() == 4) {
        ui.add_space(6.0);
        let block = Block { solid: *solid, at: stand.at, up: 0.0 };
        let pixels = block.corners(eye);
        let new = eye.of_rectangle(&pixels).filter(|_| eye.is_level());
        let hint = "Is it a rectangle in real life, like a tile, a carpet or a door mat? Then this finds the horizon and the lens of your picture.";
        if ui.add_enabled(new.is_some(), egui::Button::new("Fit the ground to it")).on_hover_text(hint).on_disabled_hover_text("No level camera sees a rectangle like that").clicked() {
            if let Some(new) = new {
                if let Some(b) = Block::drawn(Form::Area, &pixels, &new) {
                    let high = solid.size[1];
                    (*solid, stand.at) = (b.solid, b.at);
                    solid.size[1] = high;
                }
                *eye = new;
            }
        }
    }
}

/// Where a layer is, and how it looks.
fn layer_choices(ui: &mut egui::Ui, l: &mut Layer) {
    if let Some(stand) = &mut l.stand {
        let mut tall = stand.tall * 100.0;
        slide(ui, "Size", egui::Slider::new(&mut tall, 20.0..=300.0).logarithmic(true).clamping(egui::SliderClamping::Never).suffix("%").max_decimals(0), "Against a usual body. Drag it up in the image to bring it further away.");
        if (tall - stand.tall * 100.0).abs() > 0.01 {
            stand.tall = (tall / 100.0).clamp(0.05, 20.0);
        }
        return;
    }
    let mut size = l.place.scale * 100.0;
    slide(ui, "Size", egui::Slider::new(&mut size, 2.0..=400.0).logarithmic(true).clamping(egui::SliderClamping::Never).suffix("%").max_decimals(0), "100% is one pixel of the picture for one of the scene. Above that it gets blurry.");
    if size != l.place.scale * 100.0 {
        l.resize(size / 100.0);
    }
    let round = |v: f32| (v + 180.0).rem_euclid(360.0) - 180.0;
    let before = round(l.place.turn.to_degrees());
    let mut turn = before;
    slide(ui, if l.figure.is_some() { "Tilt" } else { "Turn" }, egui::Slider::new(&mut turn, -180.0..=180.0).suffix("°").max_decimals(0), "You can also pull the handle above it. Hold Shift for steps of 15°.");
    if turn != before {
        l.place.turn = turn.to_radians();
    }
    if l.figure.is_some() {
        return;
    }
    let mut solid = l.opacity * 100.0;
    slide(ui, "Opacity", egui::Slider::new(&mut solid, 0.0..=100.0).suffix("%").max_decimals(0), "How solid it is");
    if solid != l.opacity * 100.0 {
        l.opacity = solid / 100.0;
    }
    slide(ui, "Soft edge", egui::Slider::new(&mut l.soft, 0.0..=100.0).max_decimals(0), "Lets its edge fade into what is below");
}

/// Whom a mannequin or somebody in a picture becomes.
fn becomes(ui: &mut egui::Ui, l: &mut Layer, by: &Blend) {
    let (refmods, picture) = (&by.refmods, l.is_picture());
    let hint = if picture { "One of your characters, whom the person in this image becomes. Pose, clothes and hands stay as they are. That takes one more step after the blend. If either is a real person, ask them first." } else { "One of your characters, whom it becomes. That takes one more step after the blend. FLUX.2 Klein keeps the pose best, Qwen Image likes to turn the face to the viewer." };
    refmod_choice(ui, "RefMod", Kind::Character, &mut l.cast, refmods, hint);
    if l.wears.is_some() || refmods.iter().any(|r| r.kind == Kind::Clothing) {
        refmod_choice(ui, "Wears", Kind::Clothing, &mut l.wears, refmods, if picture { "Other clothes, from one of your RefMods. None keeps those in the image." } else { "Clothes from one of your RefMods" });
    }
    let mut lora = l.lora.as_ref().map(|l| l.0.clone());
    let all: Vec<_> = by.loras.iter().map(|l| (l.file(), l.name.as_str())).collect();
    let hint = if picture { "A LoRA of a character, only for the person in this image. Its trigger words from Canvas come along, and pose and clothes stay. If either is a real person, ask them first." } else { "A LoRA of a character, only for this mannequin. Its trigger words from Canvas come along. That takes one more step after the blend." };
    one_of(ui, "LoRA", &mut lora, &all, "LoRAs for the model you blend with appear here", hint);
    if lora != l.lora.as_ref().map(|l| l.0.clone()) {
        l.lora = lora.map(|file| (file, 1.0));
    }
    if let Some((_, strength)) = &mut l.lora {
        slide(ui, "Strength", egui::Slider::new(strength, 0.0..=2.0).step_by(0.05).fixed_decimals(2).clamping(egui::SliderClamping::Never), "How strong the LoRA is. 1 is the usual strength.");
    }
}

/// Who a mannequin is and what it does. Says whether it was drawn again, quickly.
/// One of these, by the file it is kept in, or none.
fn one_of(ui: &mut egui::Ui, name: &str, now: &mut Option<String>, all: &[(String, &str)], none: &str, hint: &str) {
    choice(ui, name, |ui| {
        if all.is_empty() && now.is_none() {
            ui.label(theme::muted("None yet")).on_hover_text(none);
            return;
        }
        let words = match now.as_ref().map(|n| all.iter().find(|a| a.0 == *n)) {
            None => "None",
            Some(None) => "Not there",
            Some(Some(a)) => a.1,
        };
        let button = dropdown(ui, words, theme::TEXT).on_hover_text(hint);
        Popup::menu(&button).align(egui::RectAlign::BOTTOM_START).gap(6.0).show(|ui| {
            ui.set_width(220.0);
            egui::ScrollArea::vertical().max_height(300.0).show(ui, |ui| {
                if choice_row(ui, "None", "", now.is_none()).clicked() {
                    *now = None;
                }
                for (file, name) in all {
                    if choice_row(ui, name, "", now.as_ref() == Some(file)).clicked() {
                        *now = Some(file.clone());
                    }
                }
            });
        });
    });
}

fn refmod_choice(ui: &mut egui::Ui, name: &str, kind: Kind, now: &mut Option<String>, refmods: &[RefMod], hint: &str) {
    let all: Vec<_> = refmods.iter().filter(|r| r.kind == kind).map(|r| (refmods::file_name(&r.file), r.name.trim())).collect();
    one_of(ui, name, now, &all, "Make one from a few pictures of a character: Canvas, REFMODS", hint);
}

/// Who a mannequin is and what it does. Says whether it was drawn again, quickly, and whether a
/// photo was asked for.
fn figure_choices(ui: &mut egui::Ui, l: &mut Layer, by: &Blend, cards: &mut Cards, problem: &mut Option<String>) -> (bool, bool) {
    let Some(old) = l.figure else { return (false, false) };
    let mut f = old;
    let mut photo = false;
    choice(ui, "Who", |ui| {
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            let ready = !by.person.is_empty();
            let hint = if ready { format!("Take the one from your Character panel: {}", by.person) } else { "In Canvas, the Character panel (Ctrl+K) describes a person. This button brings those words here.".into() };
            if ui.add_enabled_ui(ready, |ui| icon_button(ui, &hint, &icons::HUMAN)).inner.clicked() {
                l.who = by.person.clone();
            }
            let hint = if l.cast.is_some() { "smiling, in a red jacket" } else { "a man in a red jacket" };
            let edit = egui::TextEdit::singleline(&mut l.who).hint_text(hint).desired_width(f32::INFINITY).margin(egui::Margin::symmetric(8, 6));
            ui.add(edit).on_hover_text("Who it becomes in the image. Clothes and hair, too.");
        });
    });
    choice(ui, "Face", |ui| {
        let edit = egui::TextEdit::singleline(&mut l.mien).hint_text("smiling, eyes closed").desired_width(f32::INFINITY).margin(egui::Margin::symmetric(8, 6));
        ui.add(edit).on_hover_text("The expression. A pose from a photo fills this in, and you can change it. Empty leaves it to the model. The mannequin itself stays calm.");
    });
    becomes(ui, l, by);
    choice(ui, "Pose", |ui| {
        let name = cards.called(&f).unwrap_or("Your own").to_string();
        let button = dropdown(ui, &name, theme::TEXT).on_hover_text("Pose cards: choose one, or save this pose as one");
        let (card, wants_photo, trouble) = cards.show(ui, &button, &f);
        photo = wants_photo;
        if let Some(card) = card {
            f = card.on(f);
        }
        *problem = trouble.or(problem.take());
    });
    for (i, name) in ["Left hand", "Right hand"].into_iter().enumerate() {
        choice(ui, name, |ui| {
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let turn = egui::DragValue::new(&mut f.pose.palms[i]).range(-180.0..=180.0).suffix("°").max_decimals(0);
                ui.add_sized([58.0, 30.0], turn).on_hover_text("Turns the palm. Drag to the left or right, or click to type.");
                let photo = f.pose.fingers[i].is_some();
                let button = dropdown(ui, if photo { "From the photo" } else { f.pose.hands[i].name() }, theme::TEXT).on_hover_text("What the fingers do. Left and right are the mannequin's own.");
                Popup::menu(&button).align(egui::RectAlign::BOTTOM_START).gap(6.0).show(|ui| {
                    ui.set_width(200.0);
                    for grip in Grip::ALL {
                        if choice_row(ui, grip.name(), "", !photo && f.pose.hands[i] == grip).clicked() {
                            f.pose.hands[i] = grip;
                            f.pose.fingers[i] = None;
                        }
                    }
                });
            });
        });
    }
    // The slider alone would round it, even when nobody touches it.
    let mut turn = f.around.round();
    slide(ui, "Turn", egui::Slider::new(&mut turn, -180.0..=180.0).suffix("°").max_decimals(0), "Turns the figure around");
    if turn != f.around.round() {
        f.around = turn;
    }
    // On the ground, that follows from where it stands.
    if l.stand.is_none() {
        slide(ui, "Above", egui::Slider::new(&mut f.above, -80.0..=80.0).suffix("°").max_decimals(0), "Seen from above, or from below");
    }
    for (name, value, hint) in [("Shape", &mut f.shape, "From a man's shape to a woman's"), ("Build", &mut f.build, "From slim to heavy"), ("Muscles", &mut f.muscles, "From soft to strong. Children have none."), ("Age", &mut f.age, "From a small child to a grown-up")] {
        let mut v = *value * 100.0;
        slide(ui, name, egui::Slider::new(&mut v, 0.0..=100.0).max_decimals(0), hint);
        if (v - *value * 100.0).abs() > 0.01 {
            *value = v / 100.0;
        }
    }
    if f == old {
        return (false, photo);
    }
    l.set_figure(f, false);
    (true, photo)
}

/// The pose of somebody in a picture, with their hands.
/// A figure that stands like this person, and has their proportions.
fn posed(base: &Figure, p: &Person) -> Figure {
    figure::copied(base, &p.body(), &p.points, &p.seen, std::array::from_fn(|i| p.hands[i].as_ref().map(cutout::Hand::shape)))
}

/// Places of the body that both have, on the figure and in the picture. Only what can be seen.
fn same_places(f: &Figure, p: &Person) -> Vec<scene::Pair> {
    let all = [(Joint::Shoulder(0), 11), (Joint::Elbow(0), 13), (Joint::Hand(0), 15), (Joint::Knee(0), 25), (Joint::Foot(0), 27)];
    let sides = all.iter().flat_map(|(j, i)| {
        let other = match j {
            Joint::Shoulder(_) => Joint::Shoulder(1),
            Joint::Elbow(_) => Joint::Elbow(1),
            Joint::Hand(_) => Joint::Hand(1),
            Joint::Knee(_) => Joint::Knee(1),
            _ => Joint::Foot(1),
        };
        [(*j, *i), (other, i + 1)]
    });
    let hips = [23, 24].map(|i| p.points[i]);
    sides
        // The shoulders are always taken, so that there is something to go by.
        .filter(|(_, i)| *i < 13 || p.seen[*i] > 0.5)
        .map(|(j, i)| (f.joint(j), p.points[i]))
        .chain([(f.joint(Joint::Hips), [0, 1].map(|i| (hips[0][i] + hips[1][i]) / 2.0))])
        .collect()
}

/// On a thread of its own: large pictures take a while.
fn save(ctx: &Context, scene: Scene, to: PathBuf) -> Receiver<Result<(), String>> {
    let (out, inbox) = channel();
    let ctx = ctx.clone();
    std::thread::spawn(move || {
        let _ = out.send(if scene::is_json(&to) { scene.save_json(&to) } else { scene.save(&to) });
        ctx.request_repaint();
    });
    inbox
}

/// Above the middle of the upper edge, in line with it.
fn turn_handle(corners: &[Pos2; 4], flip: bool) -> Pos2 {
    let middle = (corners[0] + corners[1].to_vec2()) / 2.0;
    let along = (corners[1] - corners[0]).normalized() * if flip { -1.0 } else { 1.0 };
    middle + Vec2::new(along.y, -along.x) * ABOVE
}

/// A large button with its name below.
fn tool(ui: &mut egui::Ui, icon: &Icon, name: &str, hint: &str, ready: bool) -> egui::Response {
    let (rect, r) = ui.allocate_exact_size(Vec2::new(TOOLS, 74.0), if ready { Sense::click() } else { Sense::hover() });
    r.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, ready, name));
    let on = ready && (r.hovered() || r.has_focus());
    if on {
        ui.painter().rect_filled(rect, 0.0, theme::RAISED);
    }
    let ink = if ready { theme::YELLOW } else { theme::HOVER };
    theme::icon(ui.painter(), icon, rect.center() - Vec2::new(0.0, 12.0), 30.0, ink);
    ui.painter().text(rect.center() + Vec2::new(0.0, 20.0), Align2::CENTER_CENTER, name, FontId::proportional(14.0), if ready { theme::TEXT } else { theme::RAIL });
    r.on_hover_text(hint)
}

/// Says that a button opens a menu.
fn opens(ui: &egui::Ui, button: &egui::Response, ready: bool) {
    let at = button.rect.center() + Vec2::new(27.0, 3.0);
    let ink = if ready { theme::YELLOW } else { theme::HOVER };
    ui.painter().add(egui::Shape::convex_polygon(vec![at, at - Vec2::new(8.0, 0.0), at - Vec2::new(0.0, 8.0)], ink, Stroke::NONE));
}

/// Between making single images and building a scene.
pub fn switch(ui: &mut egui::Ui, studio: bool) -> Option<bool> {
    choices(ui, studio, &[(false, "Canvas", "Write a prompt, get an image"), (true, "Studio", "Build a scene from images, then blend it into one")])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_make_good_files() {
        assert_eq!(file_name("  Night: the  chase? "), "Night the chase");
        assert_eq!(file_name("../.."), "Scene");
        assert_eq!(file_name(""), "Scene");
        assert!(is_scene(Path::new("a/Night.SCENE")) && !is_scene(Path::new("a/scene.png")));
    }

    #[test]
    fn the_wish_ends_with_the_words() {
        assert_eq!(wish(" \n", "", Family::Klein9, Light::Own), format!("{BLEND} {KEEP}"));
        assert!(wish("a rainy\n night", "", Family::Qwen21, Light::Strong).ends_with("pasted. a rainy night"));
        assert!(wish("a rainy\n night", "", Family::Klein9, Light::Strong).ends_with("clothes. a rainy night"));
    }

    #[test]
    fn the_model_hears_who_the_mannequins_are() {
        let mut s = Scene::default();
        assert_eq!(people(&s, &[]), "");
        let new = |s: &mut Scene, x: f32, who: &str| {
            let id = s.add_figure("M".into(), Figure::new(figure::pose(0).0));
            let l = s.layer_mut(id).unwrap();
            (l.place.at[0], l.who) = (x, who.into());
            id
        };
        let right = new(&mut s, 900.0, "a man in a red jacket.");
        assert!(people(&s, &[]).ends_with("that the light of this place makes. The mannequin is a man in a red jacket."), "{}", people(&s, &[]));
        let left = new(&mut s, 100.0, "");
        s.layer_mut(left).unwrap().figure.as_mut().unwrap().shape = 1.0;
        let text = people(&s, &[]);
        // Whoever has no clothes yet gets some, and nobody else does.
        assert!(text.contains("The mannequin on the left is a woman. The tight grey suit is gone") && text.matches("suit is gone").count() == 1, "{text}");
        assert!(text.ends_with("The mannequin on the right is a man in a red jacket."), "{text}");
        s.layer_mut(right).unwrap().shown = false;
        assert!(people(&s, &[]).contains("The mannequin is a woman. The tight"));
    }

    #[test]
    fn mannequins_become_refmods() {
        let dir = std::env::temp_dir().join(format!("artmancer-roles-{}", std::process::id()));
        let mut shelf = refmods::Shelf::new(dir.clone());
        std::fs::create_dir_all(&dir).unwrap();
        let page = |masked: bool| refmods::Page { picture: RgbImage::from_pixel(1024, 1024, image::Rgb([90; 3])), latent: None, from: None, mask: masked.then(|| GrayImage::from_fn(1024, 1024, |x, _| image::Luma([if x < 512 { 255 } else { 0 }]))), by_hand: false };
        for (name, kind, whom, pages) in [("Bram", Kind::Character, Some(Whom::Man), vec![page(true), page(true)]), ("Petunia", Kind::Character, Some(Whom::Woman), vec![page(false)]), ("Coat", Kind::Clothing, None, vec![page(false)])] {
            shelf.save(&Album { name: name.into(), kind, whom, pages }, None).unwrap();
        }
        let mut s = Studio::default();
        for (x, cast, wears) in [(900.0, "Petunia", None), (100.0, "Bram", Some("Coat")), (500.0, "Gone", None)] {
            let id = s.scene.add_figure("M".into(), Figure::new(figure::pose(0).0));
            let l = s.scene.layer_mut(id).unwrap();
            let file = |n: &str| Some(format!("{n}.safetensors"));
            (l.place.at[0], l.cast, l.wears) = (x, file(cast), wears.and_then(file));
        }
        let first = s.wish(Family::Klein9, Light::Own, &shelf.all);
        assert!(first.contains("on the left is a man. The mannequin in the middle is a person. The tight grey") && first.contains("on the right is a woman. The tight grey"), "{first}");
        let roles = s.roles(&shelf.all, &[]).unwrap();
        std::fs::remove_dir_all(dir).unwrap();
        let [bram, his_head, petunia, her_head] = &roles[..] else { panic!("{}", roles.len()) };
        assert_eq!((bram.pictures.len(), petunia.pictures.len()), (3, 1));
        for (role, part) in [(bram, "the man shown in <image_2> and <image_3>. These are"), (bram, "skin and body as in"), (bram, "clothes shown in <image_4>, but"), (petunia, "the woman shown in <image_2>. Keep"), (petunia, "skin, body and clothes as in <image_2>.")] {
            assert!(role.words.contains(part), "{part}\n{}", role.words);
        }
        // Then the head alone, with the same pictures but not those of clothes.
        assert_eq!((his_head.pictures.len(), her_head.pictures.len()), (2, 1));
        assert!(his_head.words.contains("the man shown in <image_2> and <image_3>:") && her_head.words.contains("the woman shown in <image_2>:"));
        for (role, all) in [(his_head, bram), (her_head, petunia)] {
            let count = |r: &Role| r.painted.mask.0.iter().filter(|v| **v > 0).count();
            assert!(count(role) > 300 && count(role) * 4 < count(all), "{} {}", count(role), count(all));
            let inside = role.painted.mask.0.iter().zip(all.painted.mask.0.iter()).filter(|(h, a)| **h > 0 && **a == 0).count();
            assert!(inside * 3 < count(role), "{inside}");
        }
        // Each only where it stands, with some room around it.
        let whole = s.scene.size;
        for (role, x) in [(bram, 100.0), (petunia, 900.0)] {
            let m = &role.painted.mask.0;
            let at = |x: f32| m.get_pixel((x / whole.w as f32 * m.width() as f32) as u32, m.height() / 2).0[0];
            assert!(at(x) == 255 && at(500.0) == 0, "{x}");
        }
    }

    /// `SCENE=a.scene REFMODS=folder cargo test -p app roles_of -- --ignored --nocapture` prints
    /// what is asked, and writes the masks beside the scene as a-1.png and so on.
    #[test]
    #[ignore = "for looking at a scene"]
    fn roles_of_a_scene() {
        let file = PathBuf::from(std::env::var("SCENE").expect("the file in SCENE"));
        let shelf = refmods::Shelf::new(std::env::var("REFMODS").expect("the folder in REFMODS").into());
        let s = Studio { scene: Scene::open(&file).unwrap(), ..Default::default() };
        println!("{}", s.wish(Family::Klein9, Light::Natural, &shelf.all));
        for (n, r) in s.roles(&shelf.all, &[]).unwrap().into_iter().enumerate() {
            println!("{}\n{:?}", r.words, r.pictures);
            r.painted.mask.0.save(file.with_file_name(format!("{}-{}.png", file_stem(&file), n + 1))).unwrap();
        }
    }

    fn file_stem(file: &Path) -> String {
        file.file_stem().unwrap_or_default().to_string_lossy().into_owned()
    }

    #[test]
    fn the_last_hole_is_sharpened_without_a_person_in_it() {
        let mut s = Studio::default();
        let id = s.scene.add("P".into(), RgbaImage::from_pixel(400, 300, image::Rgba([90, 120, 40, 255])));
        let mask = GrayImage::from_fn(400, 300, |x, y| image::Luma([if (100..150).contains(&x) && (100..200).contains(&y) { 255 } else { 0 }]));
        let hole = hole_for(&mask);
        // A bit more than the thing, and nothing far away.
        assert!(hole.get_pixel(94, 150).0[0] > 0 && hole.get_pixel(80, 150).0[0] == 0);
        s.closing = None;
        s.closed = Some((id, hole));
        s.sharpen();
        assert!(s.is_waiting(id) && s.closed.is_none());
        let fill = s.next_fill().expect("the last hole");
        assert!(fill.words.contains("no person") && !fill.words.contains("grey") && fill.painted.is_some());
    }

    /// Takes things out: PICTURE, and AT with a click for each, as "0.5 0.6;0.2 0.4". CLICK and
    /// LAMA are the models. Writes PICTURE.empty.png and PICTURE.mask.png.
    #[test]
    #[ignore]
    fn hole_of_a_picture() {
        let env = |name: &str| std::env::var(name).unwrap_or_else(|_| panic!("{name}"));
        let file = env("PICTURE");
        let picture = gallery::open(Path::new(&file)).unwrap().into_rgba8();
        let click = cutout::Click::open(Path::new(&env("CLICK"))).unwrap();
        let seen = click.look(&rgb(&picture)).unwrap();
        let mut mask = GrayImage::new(picture.width(), picture.height());
        for at in env("AT").split(';') {
            let p: Vec<f32> = at.split_whitespace().map(|n| n.parse().unwrap()).collect();
            let one = cutout::refined(&rgb(&picture), &click.mask(&seen, &[([p[0], p[1]], true)]).unwrap());
            mask.iter_mut().zip(one.iter()).for_each(|(m, o)| *m = (*m).max(*o));
        }
        let hole = hole_for(&mask);
        let picture = rgb(&picture);
        cutout::Fill::open(Path::new(&env("LAMA"))).unwrap().paint(&picture, &hole).unwrap().save(format!("{file}.empty.png")).unwrap();
        hole.save(format!("{file}.mask.png")).unwrap();
    }

    /// The words and pictures for a new scene: LAYERS as "a.jpg;b.jpg", and WORDS. With CUT, the
    /// background of all but the first is taken away with this model.
    #[test]
    #[ignore]
    fn a_new_scene_of_pictures() {
        let env = |name: &str| std::env::var(name).unwrap_or_else(|_| panic!("{name}"));
        let mut s = Studio { words: env("WORDS"), ..Default::default() };
        let cut = std::env::var("CUT").ok().map(|f| cutout::Things::open(Path::new(&f)).unwrap());
        for (i, f) in env("LAYERS").split(';').enumerate() {
            let id = s.scene.add(name_for(Path::new(f)), gallery::open(Path::new(f)).unwrap().into_rgba8());
            if let (true, Some(cut)) = (i > 0, &cut) {
                let l = s.scene.layer_mut(id).unwrap();
                let mask = cut.mask(&rgb(&l.picture)).unwrap();
                l.set_cut(mask);
            }
        }
        let by = Blend { larger: None, medium: None, flavour: Flavour::default(), styles: vec![], mix: false, styling: false, ready: vec![], files: vec![], file: None, painters: vec![], missing: "", writes: None, family: None, light: Light::Own, refmods: vec![], loras: vec![], person: String::new() };
        let (words, pictures, _) = s.anew(&by, 4).unwrap();
        println!("{words}\n{pictures:?}");
    }

    #[test]
    fn a_lora_is_only_for_its_mannequin() {
        let mut s = Studio::default();
        let grey = Figure::new(figure::pose(0).0);
        s.scene.add_figure("A".into(), grey);
        let id = s.scene.add_figure("B".into(), grey);
        (s.scene.layer_mut(id).unwrap().who, s.scene.layer_mut(id).unwrap().lora) = ("smiling".into(), Some(("Old Knight.safetensors".into(), 0.8)));
        let lora = Lora { path: "loras/Old Knight.safetensors".into(), name: "Old Knight".into(), triggers: vec!["0ldkn1ght".into(), "armour".into()] };
        let roles = s.roles(&[], &[lora]).unwrap();
        assert_eq!(roles.len(), 1);
        assert!(roles[0].words.starts_with("Replace the person in the middle of <image_1> with 0ldkn1ght, armour, smiling."), "{}", roles[0].words);
        assert!(roles[0].lora.as_ref().is_some_and(|l| l.0.ends_with("Old Knight.safetensors") && (l.1 - 0.8).abs() < 1e-6));
        // It is for another model.
        assert!(s.roles(&[], &[]).unwrap().is_empty());
    }

    #[test]
    fn a_style_does_not_move_anybody() {
        let look = only_look("Visual style, Analog: Palette: desaturated earthy tones. Lighting: diffused light. Composition: centered frames using wide shots; diagonal lines. Atmosphere: quiet, close-up intimacy, warm.");
        assert_eq!(look, "Visual style, Analog: Palette: desaturated earthy tones. Lighting: diffused light. Atmosphere: quiet, warm");
        assert_eq!(only_look("A loose watercolor painting, soft edges."), "A loose watercolor painting, soft edges");
        assert_eq!(only_look("wide shot"), "wide shot");
        let mut s = Studio::default();
        let id = s.scene.add_figure("A".into(), Figure::new(figure::pose(0).0));
        assert!(s.edges().is_empty() && people(&s.scene, &[]).contains("and shoes"));
        let l = s.scene.layer_mut(id).unwrap();
        l.stand = None;
        l.place.scale *= 1.6;
        let (feet, high) = (l.of_picture(l.figure.unwrap().joint(Joint::Foot(0)))[1], s.scene.size.h as f32);
        assert!(feet > high, "{feet} {high}");
        let text = people(&s.scene, &[]);
        assert!(text.contains("cuts them off") && !text.contains("and shoes instead"), "{text}");
    }

    #[test]
    fn people_in_pictures_become_somebody_else() {
        let mut s = Studio::default();
        let lora = Lora { path: "Old Knight.safetensors".into(), name: "Old Knight".into(), triggers: vec!["oldknight".into()] };
        let id = s.scene.add("Ann".into(), RgbaImage::from_pixel(600, 900, image::Rgba([90, 120, 200, 255])));
        assert!(s.roles(&[], std::slice::from_ref(&lora)).unwrap().is_empty());
        s.scene.layer_mut(id).unwrap().lora = Some(("Old Knight.safetensors".into(), 0.8));
        // It isn't known yet where the face is.
        assert!(s.roles(&[], std::slice::from_ref(&lora)).is_err());
        s.scene.layer_mut(id).unwrap().bare = Some(Arc::new(GrayImage::from_fn(600, 900, |_, y| image::Luma([if y < 400 { 255 } else { 0 }]))));
        let roles = s.roles(&[], std::slice::from_ref(&lora)).unwrap();
        assert!(roles.len() == 1 && roles[0].words.contains("oldknight") && roles[0].words.contains("The clothes stay exactly those of <image_1>"), "{}", roles[0].words);
        assert!(s.only_lora(std::slice::from_ref(&lora)).is_none() && s.last_lora(std::slice::from_ref(&lora)).is_some_and(|l| l.0.ends_with("Old Knight.safetensors")));
        // With the old head gone, nothing may ask for it.
        s.scene.layer_mut(id).unwrap().absent = Some((Arc::new(RgbaImage::from_pixel(600, 900, image::Rgba([255, 255, 120, 255]))), "smiling".into()));
        let new = s.roles(&[], std::slice::from_ref(&lora)).unwrap();
        assert!(new[0].painted.stand.is_some() && new[0].words.contains("dummy head") && new[0].words.contains("face: smiling."), "{}", new[0].words);
        assert!(!new[0].words.contains("as the face in"), "{}", new[0].words);
        // Only the upper part is painted.
        let mask = &roles[0].painted.mask.0;
        let at = |p: [f32; 2]| {
            let [x, y] = s.scene.layer(id).unwrap().of_picture(p);
            let k = mask.width() as f32 / s.scene.size.w as f32;
            mask.get_pixel((x * k) as u32, (y * k) as u32).0[0]
        };
        assert_eq!((at([300.0, 350.0]), at([300.0, 550.0])), (255, 0));
        // New hair has room around the old head, but not beside the hands.
        let spot = |x: u32, y: u32| (200..400).contains(&x) && (200..400).contains(&y);
        let l = s.scene.layer_mut(id).unwrap();
        l.bare = Some(Arc::new(GrayImage::from_fn(600, 900, |x, y| image::Luma([if spot(x, y) || y > 560 { 255 } else { 0 }]))));
        l.absent = Some((Arc::new(RgbaImage::from_fn(600, 900, |x, y| image::Rgba([255, 255, 120, if spot(x, y) { 255 } else { 0 }]))), String::new()));
        let mask = s.scene.around(s.scene.layer(id).unwrap());
        let at = |p: [f32; 2]| {
            let [x, y] = s.scene.layer(id).unwrap().of_picture(p);
            let k = mask.width() as f32 / s.scene.size.w as f32;
            mask.get_pixel((x * k) as u32, (y * k) as u32).0[0]
        };
        assert_eq!((at([155.0, 300.0]), at([120.0, 300.0]), at([300.0, 520.0])), (255, 0, 0));
    }

    #[test]
    fn hands_behind_the_back_are_said() {
        let mut s = Studio::default();
        let id = s.scene.add_figure("A".into(), Figure { around: 0.0, ..Figure::new(figure::pose(0).0) });
        assert!(!s.edges().contains("hand"), "{}", s.edges());
        let l = s.scene.layer_mut(id).unwrap();
        let f = l.figure.as_mut().unwrap();
        // Down and back, then in behind the trunk.
        f.pose.arms = [1.0f32, -1.0].map(|side| [[side * 0.35, -0.85, -0.4], [-side * 0.75, -0.55, -0.35]].map(|v: [f32; 3]| v.map(|c| c / v.iter().map(|c| c * c).sum::<f32>().sqrt())));
        assert!(s.edges().contains("The person keeps both hands behind the back"), "{}", s.edges());
        s.scene.layer_mut(id).unwrap().figure.as_mut().unwrap().around = 180.0;
        assert!(!s.edges().contains("hand"), "{}", s.edges());
    }

    #[test]
    fn everything_says_what_it_is() {
        let mut s = Studio::default();
        s.scene.add("sky".into(), RgbaImage::from_pixel(64, 48, image::Rgba([90, 120, 200, 255])));
        assert_eq!(things(&s.scene), "");
        let wall = s.scene.add_solid(Solid { size: [1.0, 2.0, 0.2], ..Solid::new(Form::Wall) }, Some([1.6, 5.0]));
        s.scene.layer_mut(wall).unwrap().who = "a mossy stone wall.".into();
        s.scene.add_solid(Solid::new(Form::Box), Some([-1.5, 5.0]));
        let ground = s.scene.add_ground();
        s.scene.layer_mut(ground).unwrap().who = "wet cobblestones".into();
        s.scene.arrange(true);
        let mut bench = s.scene.clone();
        for (who, says) in [("a park bench", true), ("a block of Marble", false)] {
            bench.layers.iter_mut().find(|l| l.solid.is_some_and(|s| s.form == Form::Box)).unwrap().who = who.into();
            let text = things(&bench);
            assert!(text.contains(&format!("is {who}. It takes the place of the whole grey box: nothing of the box is left")) && text.contains("neither as concrete") == says, "{text}");
        }
        let text = things(&s.scene);
        assert!(text.starts_with("The ground is wet cobblestones. The grey shapes") && text.contains("The grey wall on the right is a mossy stone wall. The grey box on the left is whatever fits"), "{text}");
        assert_eq!(facts(&s.scene, &[], false).lines().collect::<Vec<_>>(), ["- The ground is wet cobblestones.", "- The wall on the right is a mossy stone wall."]);
        assert!(facts(&s.scene, &[], true).contains("- The wall is a mossy stone wall."));
        let look = |words: &str| Styled { name: "", words: words.into(), strength: 1.0 };
        assert!(restyled(&[look("a watercolour")], None).ends_with("is made in one style: a watercolour."));
        assert!(restyled(&[look("a watercolour"), look("neon")], None).ends_with("mixes these: a watercolour; neon."));
        let mut by = Blend { larger: None, medium: None, flavour: Flavour::default(), styles: vec![look("a"), look("b")], mix: false, styling: false, ready: vec![], files: vec![], file: None, painters: vec![], missing: "", writes: None, family: None, light: Light::Own, refmods: vec![], loras: vec![], person: String::new() };
        assert_eq!(by.takes().iter().map(|t| t.len()).collect::<Vec<_>>(), [1, 1]);
        by.mix = true;
        assert_eq!(by.takes()[0].len(), 2);
        by.styles.clear();
        assert_eq!(by.takes(), [&[] as &[Styled]]);
    }

    #[test]
    fn enhanced_words_know_the_scene_and_go_back() {
        let mut s = Studio { words: "two friends".into(), ..Default::default() };
        // Nobody asked: nothing changes.
        s.wrote("else".into(), true);
        assert_eq!(s.words, "two friends");
        s.pencil.own = Some((s.words.clone(), None));
        s.wrote("Two".into(), false);
        assert!(s.is_writing() && s.words == "Two");
        s.wrote("Two friends in the rain.".into(), true);
        assert!(!s.is_writing() && s.words == "Two friends in the rain.");
        s.own_words();
        assert_eq!(s.words, "two friends");
        // An empty answer is none.
        s.pencil.own = Some((s.words.clone(), None));
        s.wrote(String::new(), true);
        assert!(s.words == "two friends" && !s.is_writing());

        assert!(!task("", false, false).contains("WHAT IS IN THE SCENE"));
        assert!(facts(&s.scene, &[], false).is_empty());
        let text = task("- The wall on the left is a mossy stone wall.", false, false);
        assert!(text.contains("mossy stone wall") && text.contains("keep them") && text.ends_with("THE USER'S WORDS:"));
        assert!(task("", true, false).contains("one new image") && !task("", true, true).contains("take a photograph"));
    }

    #[test]
    fn a_new_scene_needs_words() {
        let mut s = Studio::default();
        let id = s.scene.add_figure("A".into(), Figure::new(figure::pose(0).0));
        let by = Blend { larger: None, medium: None, flavour: Flavour::default(), styles: vec![], mix: false, styling: false, ready: vec![], files: vec![], file: None, painters: vec![], missing: "", writes: None, family: None, light: Light::Own, refmods: vec![], loras: vec![], person: String::new() };
        assert!(s.anew(&by, 3).is_err());
        s.words = "two friends  drink coffee".into();
        s.scene.layer_mut(id).unwrap().who = "a man in a red jacket.".into();
        let (words, pictures, _) = s.anew(&by, 3).unwrap();
        assert!(words.contains("comes together: a man in a red jacket. ") && words.ends_with(" two friends drink coffee") && pictures.is_empty(), "{words}");
        s.scene.layer_mut(id).unwrap().shown = false;
        assert!(s.anew(&by, 3).is_err());
    }

    #[test]
    fn a_wall_gets_its_own_image_and_keeps_it() {
        let mut s = Studio::default();
        let ids: Vec<u64> = (0..3).map(|i| s.scene.add_solid(Solid { size: [4.0, 2.0, 0.2], ..Solid::new(Form::Wall) }, Some([i as f32, 5.0]))).collect();
        for id in &ids[..2] {
            s.scene.layer_mut(*id).unwrap().who = "an old brick wall".into();
        }
        assert_eq!(s.grey(), ids[..2]);
        s.waiting = ids.clone();
        let file = std::env::temp_dir().join(format!("artmancer-wall-{}.png", std::process::id()));
        image::RgbImage::from_pixel(40, 20, image::Rgb([150, 70, 50])).save(&file).unwrap();
        let ctx = Context::default();
        let texture = || ctx.load_texture("t", egui::ColorImage::example(), egui::TextureOptions::LINEAR);
        for id in &ids[..2] {
            let fill = s.next_fill().expect("a wall");
            assert!(fill.picture.is_none() && fill.words.starts_with("An old brick wall, seen flat and straight from the front.") && fill.words.contains("4 by 2 metres"), "{}", fill.words);
            let size = fill.size.unwrap();
            assert!((size.w as f32 / size.h as f32 - 2.0).abs() < 0.1);
            // Only one at a time.
            assert!(s.next_fill().is_none() && s.is_waiting(*id));
            s.made(&ctx, texture(), Some(file.clone()));
        }
        // Nobody said what the third one is.
        assert!(s.next_fill().is_none() && s.grey().is_empty());
        let words = things(&s.scene);
        assert!(words.contains("Already finished: the wall") && words.contains("which is an old brick wall") && words.contains("The grey wall"), "{words}");
        // Smaller stones, which are kept, too.
        let l = s.scene.layer_mut(ids[0]).unwrap();
        l.tile([1.5, 0.75], true);
        assert!(l.is_painted() && l.paint.as_ref().unwrap().metres == [1.5, 0.75]);
        // It is there again when the scene is opened, and from another side.
        for ending in ["scene", "json"] {
            let saved = file.with_extension(ending);
            if ending == "json" { s.scene.save_json(&saved) } else { s.scene.save(&saved) }.unwrap();
            let mut new = Scene::open(&saved).unwrap();
            assert_eq!(new.layers.iter().filter(|l| l.is_painted()).count(), 2);
            let tiles: Vec<_> = new.layers.iter().filter_map(|l| l.paint.as_ref()).map(|p| (p.metres, p.tiled)).collect();
            assert!(tiles.len() == 2 && tiles.contains(&([1.5, 0.75], true)) && tiles.iter().any(|t| !t.1), "{tiles:?}");
            new.look(new.eye.orbit(new.center().0, 20.0, 5.0));
            new.arrange(true);
            // In whatever light, it is not grey.
            assert!(new.layers.iter().find(|l| l.is_painted()).unwrap().picture.pixels().any(|p| p.0[3] == 255 && p.0[0] as f32 > p.0[1] as f32 * 1.9), "{ending}: {:?} {:?}", new.eye, new.layers.iter().find(|l| l.is_painted()).unwrap().picture.pixels().find(|p| p.0[3] == 255));
            let _ = std::fs::remove_file(saved);
        }
        let _ = (std::fs::remove_file(&file), std::fs::remove_dir_all(file.with_file_name(format!("{} images", file.file_stem().unwrap().to_string_lossy()))));
        // Stop is for all of them.
        s.waiting = ids.clone();
        assert!(s.next_fill().is_some());
        s.failed();
        assert!(s.next_fill().is_none());
    }

    #[test]
    fn an_object_is_finished_for_one_side() {
        let mut s = Studio::default();
        let id = s.scene.add_solid(Solid { size: [1.5, 0.45, 0.5], ..Solid::new(Form::Box) }, Some([0.0, 5.0]));
        s.scene.layer_mut(id).unwrap().who = "an old park bench.".into();
        assert_eq!(s.grey(), [id]);
        let scene = s.scene.as_shot();
        let block = scene.block(id).unwrap();
        let [l, t, r, b] = block.room(&scene.eye).unwrap();
        let size = size_of([r - l, b - t]);
        let (img, side) = block.alone(&scene.eye, [size.w, size.h]).unwrap();
        let mask = GrayImage::from_fn(img.width(), img.height(), |x, y| image::Luma([if img.get_pixel(x, y).0[0] < 220 { 255 } else { 0 }]));
        let red = image::RgbImage::from_pixel(img.width(), img.height(), image::Rgb([200, 30, 30]));
        s.scene.layer_mut(id).unwrap().dress(Some(Skin::new(without_back(&red, &mask), side)));
        s.scene.arrange(true);
        let is_red = |s: &Scene| s.layer(id).unwrap().picture.pixels().any(|p| p.0[3] > 200 && p.0[0] > 100 && p.0[1] < 60);
        assert!(is_red(&s.scene) && s.grey().is_empty());
        let words = things(&s.scene);
        assert!(words.contains("the object in the middle, which is an old park bench") && !words.contains("grey"), "{words}");
        assert!(object_of("an old park bench.", Form::Box).starts_with("Turn the grey box into an old park bench with its real"));
        for ending in ["scene", "json"] {
            let file = std::env::temp_dir().join(format!("artmancer-bench-{}.{ending}", std::process::id()));
            if ending == "json" { s.scene.save_json(&file) } else { s.scene.save(&file) }.unwrap();
            let new = Scene::open(&file).unwrap();
            assert!(new.layers.iter().any(|l| l.skin.is_some() && new.is_finished(l)));
            let _ = (std::fs::remove_file(&file), std::fs::remove_dir_all(file.with_file_name(format!("{} images", file.file_stem().unwrap().to_string_lossy()))));
        }
        // From another side it is grey, and back again it is there.
        let (middle, _) = s.scene.center();
        s.scene.look(s.scene.eye.orbit(middle, 40.0, 10.0));
        s.scene.arrange(true);
        assert!(!is_red(&s.scene) && s.grey().is_empty());
        s.shot();
        assert!(is_red(&s.scene));
        s.scene.layer_mut(id).unwrap().solid.as_mut().unwrap().turn += 30.0;
        assert_eq!(s.grey(), [id]);
    }

    #[test]
    fn a_finished_wall_is_dark_at_night() {
        for (back, less) in [([20, 20, 40], true), ([120, 118, 115], false)] {
            let mut s = Scene::default();
            s.add("street".into(), RgbaImage::from_fn(64, 48, |x, _| if x == 5 { image::Rgba([255; 4]) } else { image::Rgba([back[0], back[1], back[2], 255]) }));
            let id = s.add_solid(Solid { size: [2.0, 2.0, 0.2], ..Solid::new(Form::Wall) }, Some([0.0, 5.0]));
            s.layer_mut(id).unwrap().cover(Some(RgbImage::from_pixel(8, 8, image::Rgb([110; 3]))), [2.0; 2]);
            s.arrange(true);
            let mean = |s: &Scene| {
                let all: Vec<u32> = s.layer(id).unwrap().picture.pixels().filter(|p| p.0[3] == 255).map(|p| p.0[0] as u32).collect();
                all.iter().sum::<u32>() as f32 / all.len() as f32
            };
            let before = mean(&s);
            s.tone_finished();
            let k = mean(&s) / before;
            assert!(if less { k < 0.4 } else { (0.9..1.2).contains(&k) }, "{k}");
        }
    }

    #[test]
    fn each_mannequin_keeps_its_own_words() {
        let mut s = Studio::default();
        let ids = ["1", "2"].map(|n| s.scene.add_figure(n.into(), Figure::new(figure::pose(0).0)));
        for (id, cast, words) in [(ids[0], None, "a man in a grey suit"), (ids[1], Some("ann.safetensors"), "wearing a polo shirt")] {
            s.picked = Some(id);
            s.scene.layer_mut(id).unwrap().cast = cast.map(str::to_string);
            let target = s.target().unwrap();
            assert_eq!((target.id, target.cast.as_deref()), (id, cast));
            s.describe(&target, words.into());
        }
        assert_eq!(ids.map(|id| s.scene.layer(id).unwrap().who.as_str()), ["a man in a grey suit", "wearing a polo shirt"]);
    }

    #[test]
    fn a_background_is_made_from_words() {
        let mut s = Studio::default();
        let size = s.scene.size;
        let old = s.scene.add("city".into(), RgbaImage::from_pixel(64, 64, image::Rgba([9, 9, 9, 255])));
        let who = s.scene.add_figure("M".into(), Figure::new(figure::pose(0).0));
        let id = s.scene.add_backdrop();
        assert_eq!(s.scene.layers.iter().map(|l| (l.id, l.shown)).collect::<Vec<_>>(), [(id, true), (old, false), (who, true)]);
        assert_eq!(s.scene.add_backdrop(), id);
        assert_eq!(s.scene.flat().get_pixel(0, 0), s.scene.flat().get_pixel(size.w - 1, size.h - 1));
        assert_eq!(s.scene.flat().get_pixel(0, 0).0, [96; 3]);
        // Without words there is nothing to make.
        s.waiting = vec![id];
        assert!(s.next_fill().is_none() && s.grey().is_empty());
        s.scene.layer_mut(id).unwrap().who = "a harbour at dawn.".into();
        assert_eq!(s.grey(), [id]);
        assert!(things(&s.scene).contains("the background: a harbour at dawn."));
        s.waiting = vec![id];
        let fill = s.next_fill().unwrap();
        assert!(fill.words.starts_with("A harbour at dawn. This is the empty") && fill.picture.is_none() && fill.size == Some(size), "{}", fill.words);
        s.filling = None;
        s.scene.set_backdrop(id, image::RgbImage::from_pixel(size.w, size.h, image::Rgb([200, 0, 0])));
        assert_eq!(s.scene.flat().get_pixel(0, 0).0, [200, 0, 0]);
        assert!(things(&s.scene).contains("The background is a harbour at dawn.") && s.grey().is_empty());
        // Moved, the next one stays there. Of another size, it fills the scene again.
        s.scene.layer_mut(id).unwrap().place.at[0] += 50.0;
        let at = s.scene.layer(id).unwrap().place.at;
        s.scene.set_backdrop(id, image::RgbImage::new(size.w, size.h));
        assert_eq!(s.scene.layer(id).unwrap().place.at, at);
        s.scene.set_backdrop(id, image::RgbImage::from_pixel(64, 64, image::Rgb([0, 200, 0])));
        assert!([(0, 0), (size.w - 1, size.h - 1)].iter().all(|p| s.scene.flat().get_pixel(p.0, p.1).0 == [0, 200, 0]));
    }

    #[test]
    fn places_are_things() {
        assert_eq!(as_place("inside a vintage theater"), "a vintage theater");
        assert_eq!(as_place("beside a lake"), "beside a lake");
        assert!(character::choices("setting").len() > 100);
    }

    #[test]
    fn a_medium_is_made_at_the_end() {
        let oil = Medium::called("Oil painting").unwrap();
        let look = Styled { name: "x", words: "amber light".into(), strength: 1.0 };
        let both = restyled(std::slice::from_ref(&look), Some(oil));
        assert!(both.contains("again as an oil painting") && both.contains("amber light. Whatever") && both.ends_with("is an oil painting on canvas."), "{both}");
        assert!(!restyled(&[], Some(oil)).contains("style"));
        assert!(restyled(std::slice::from_ref(&look), None).ends_with("in one style: amber light."));
        let mut by = Blend { larger: None, medium: Medium::called("Photograph"), flavour: Flavour::default(), styles: vec![], mix: false, styling: false, ready: vec![], files: vec![], file: None, painters: vec![], missing: "", writes: None, family: None, light: Light::Own, refmods: vec![], loras: vec![], person: String::new() };
        // The scene is a photograph already.
        assert!(by.remade().is_none());
        by.styles.push(look);
        assert!(by.remade().is_some());
        assert!(Medium::called("As it is").is_none() && MEDIA.iter().all(|m| Medium::called(m.name) == Some(m)));
    }

    #[test]
    fn undo_goes_back_and_forth() {
        let ctx = Context::default();
        let mut s = Studio { began: true, ..Default::default() };
        let id = s.scene.add("A".into(), RgbaImage::from_pixel(8, 8, image::Rgba([1, 2, 3, 255])));
        s.settle(&ctx);
        s.scene.layer_mut(id).unwrap().opacity = 0.5;
        s.settle(&ctx);
        s.settle(&ctx);
        assert_eq!(s.before.len(), 2);
        s.undo(false);
        assert_eq!(s.scene.layers[0].opacity, 1.0);
        s.settle(&ctx);
        s.undo(true);
        assert_eq!(s.scene.layers[0].opacity, 0.5);
        s.undo(false);
        s.undo(false);
        assert!(s.scene.layers.is_empty() && s.before.is_empty());
        // Something new gets an id that nobody had.
        assert!(s.scene.add("B".into(), RgbaImage::new(8, 8)) > id);
    }

    /// The pointer does on the stage what it promises.
    #[test]
    fn layers_move_grow_and_turn_under_the_pointer() {
        let ctx = Context::default();
        theme::install(&ctx);
        let mut s = Studio { began: true, ..Default::default() };
        let back = s.scene.add("Back".into(), RgbaImage::from_pixel(1664, 1248, image::Rgba([9, 9, 9, 255])));
        let id = s.scene.add("Box".into(), RgbaImage::from_pixel(400, 400, image::Rgba([200, 9, 9, 255])));
        s.scene.layer_mut(id).unwrap().resize(1.0);
        s.settled = s.scene.clone();
        let window = Rect::from_min_size(Pos2::ZERO, Vec2::new(1600.0, 1000.0));
        let time = std::cell::Cell::new(0.0);
        let frame = |s: &mut Studio, events: Vec<egui::Event>| {
            time.set(time.get() + 0.1);
            let input = egui::RawInput { screen_rect: Some(window), time: Some(time.get()), focused: true, events, ..Default::default() };
            let mut out = ctx.run_ui(input, |ui| {
                let go = Rect::from_min_size(Pos2::new(1484.0, 740.0), Vec2::new(92.0, 236.0));
                s.show(ui, window.shrink(24.0).with_min_y(76.0), go, &mut Blend { larger: None, medium: None, flavour: Flavour::default(), styles: vec![], mix: false, styling: false, ready: vec![], files: vec![], file: None, painters: vec![], missing: "", writes: None, family: None, refmods: vec![], loras: vec![], person: String::new(), light: Light::Natural }, &mut None, None);
                s.settle(ui.ctx());
            });
            out.textures_delta.clear();
        };
        frame(&mut s, vec![]);
        frame(&mut s, vec![]);
        // The stage of this window, worked out as `show` and `stage` do.
        let stage = Rect::from_min_max(Pos2::new(24.0 + TOOLS + 16.0, 76.0), Pos2::new(1576.0 - LAYERS - 20.0, 976.0 - WORDS - 16.0));
        let mut room = stage.shrink(18.0);
        room.max.y -= STRIP - 16.0;
        let canvas = fit(Vec2::new(1664.0, 1248.0), room);
        let zoom = canvas.width() / 1664.0;
        let on = |p: [f32; 2]| canvas.min + Vec2::new(p[0], p[1]) * zoom;
        let button = |pos, pressed| egui::Event::PointerButton { pos, button: PointerButton::Primary, pressed, modifiers: Modifiers::NONE };
        let drag = |s: &mut Studio, from: [f32; 2], to: [f32; 2]| {
            let (a, b) = (on(from), on(to));
            frame(s, vec![egui::Event::PointerMoved(a)]);
            frame(s, vec![button(a, true)]);
            frame(s, vec![egui::Event::PointerMoved(a + (b - a) / 2.0)]);
            frame(s, vec![egui::Event::PointerMoved(b)]);
            frame(s, vec![button(b, false)]);
            frame(s, vec![]);
        };
        let place = |s: &Studio| s.scene.layer(id).unwrap().place;
        let near = |a: f32, b: f32| assert!((a - b).abs() < 0.02 * b.abs().max(10.0), "{a} is not {b}");
        // Taken in its middle.
        drag(&mut s, [832.0, 624.0], [632.0, 524.0]);
        assert_eq!(s.picked, Some(id));
        near(place(&s).at[0], 632.0);
        near(place(&s).at[1], 524.0);
        // At a corner, to twice the distance.
        drag(&mut s, [832.0, 724.0], [1032.0, 924.0]);
        near(place(&s).scale, 2.0);
        // By the handle above it, to its right side.
        let above = 400.0 + ABOVE / zoom;
        drag(&mut s, [632.0, 524.0 - above], [632.0 + above, 524.0]);
        near(place(&s).turn.to_degrees(), 90.0);
        assert_eq!(s.before.len(), 3);
        // Beside it is the background, which goes along when it is taken.
        drag(&mut s, [1500.0, 100.0], [1500.0, 100.0]);
        assert_eq!((s.picked, s.before.len()), (Some(back), 3));
        // A mannequin's hand follows, the rest of it stays, and it's one step back.
        let who = s.scene.add_figure("M".into(), Figure::new(figure::pose(0).0));
        s.picked = Some(who);
        frame(&mut s, vec![]);
        let place = |s: &Studio, j| {
            let l = s.scene.layer(who).unwrap();
            l.of_picture(l.figure.unwrap().joint(j))
        };
        let (hand, hips, steps) = (place(&s, Joint::Hand(0)), place(&s, Joint::Hips), s.before.len());
        let to = [hand[0] + 120.0, hand[1] - 150.0];
        drag(&mut s, hand, to);
        let (now, still) = (place(&s, Joint::Hand(0)), place(&s, Joint::Hips));
        assert!((now[0] - to[0]).hypot(now[1] - to[1]) < 8.0, "{now:?} is not {to:?}");
        assert!((still[0] - hips[0]).hypot(still[1] - hips[1]) < 1.0);
        assert_eq!((s.before.len(), s.rough), (steps + 1, None));
        // A card from a drawer is for it, and the same one again takes it off.
        let t = s.target().unwrap();
        s.give(&t, "ann.safetensors", Kind::Character).unwrap();
        assert_eq!(s.target().unwrap().cast.as_deref(), Some("ann.safetensors"));
        s.give(&t, "ann.safetensors", Kind::Character).unwrap();
        assert!(s.target().unwrap().cast.is_none() && s.give(&t, "sun.safetensors", Kind::Light).is_err());
        // The background, picked in the list, moves even where the mannequin stands, and a click
        // there picks the mannequin.
        s.picked = Some(back);
        let (from, to) = (place(&s, Joint::Hips), s.scene.layer(back).unwrap().place.at);
        drag(&mut s, from, [from[0] + 90.0, from[1]]);
        near(s.scene.layer(back).unwrap().place.at[0], to[0] + 90.0);
        assert_eq!((s.picked, s.scene.shot, place(&s, Joint::Hips)), (Some(back), None, from));
        drag(&mut s, from, from);
        assert_eq!(s.picked, Some(who));
        // Locked, it stays as it is, whatever is done to it, and a drag goes to what is behind.
        s.scene.layer_mut(who).unwrap().locked = true;
        let (hand, old) = (place(&s, Joint::Hand(0)), s.scene.layer(back).unwrap().place.at);
        s.remove();
        assert!(s.scene.layer(who).is_some() && s.scene.at(from) != Some(who));
        s.scene.layer_mut(back).unwrap().locked = true;
        for at in [hand, from] {
            s.picked = Some(who);
            let scene = s.scene.clone();
            drag(&mut s, at, [at[0] + 90.0, at[1]]);
            assert_eq!((s.scene.layer(back).unwrap().place.at, place(&s, Joint::Hand(0))), (old, hand));
            s.scene = scene;
        }
        for id in [who, back] {
            s.scene.layer_mut(id).unwrap().locked = false;
        }
        s.picked = Some(who);
        frame(&mut s, vec![]);
        // The camera goes around it, which is no step to go back, and the shot stays.
        s.camera = Some(s.start_camera());
        frame(&mut s, vec![]);
        let (eye, steps, stand) = (s.scene.eye, s.before.len(), s.scene.layer(who).unwrap().stand);
        assert!(stand.is_some());
        drag(&mut s, [300.0, 300.0], [700.0, 420.0]);
        assert!(s.scene.shot == Some(eye) && s.scene.eye != eye && s.scene.eye.tilt > 1.0);
        assert_eq!((s.before.len(), s.scene.layer(who).unwrap().stand), (steps, stand));
        // Without the tool, too: a drag beside everything goes around, and moves nothing.
        s.camera = None;
        let (turned, all) = (s.scene.eye.turn, s.scene.layers.iter().map(|l| (l.place, l.stand)).collect::<Vec<_>>());
        s.picked = Some(who);
        drag(&mut s, [1600.0, 40.0], [1500.0, 90.0]);
        assert!(s.scene.eye.turn != turned && s.picked == Some(who) && s.before.len() == steps);
        assert!(s.scene.layers.iter().zip(&all).all(|(l, a)| l.stand == a.1));
        // From there it can still be put elsewhere, and that is a step.
        // The ball in the corner turns the view, too, and one of its ends is the top.
        let ball = Pos2::new(canvas.right() - 64.0, canvas.top() + 64.0);
        let back = |at: Pos2| [(at.x - canvas.min.x) / zoom, (at.y - canvas.min.y) / zoom];
        let before = s.scene.eye;
        drag(&mut s, back(ball + Vec2::new(0.0, 42.0)), back(ball + Vec2::new(30.0, 42.0)));
        assert!(s.scene.eye.turn != before.turn && s.scene.layer(who).unwrap().stand == stand);
        let [x, y, _] = s.scene.eye.points([0.0, 1.0, 0.0]);
        let top = back(ball + Vec2::new(x, -y) * 36.0);
        drag(&mut s, top, top);
        assert!(s.scene.eye.tilt > 89.0 && s.before.len() == steps);
        let hips = place(&s, Joint::Hips);
        let l = s.scene.layer(who).unwrap().clone();
        s.scene.move_by(&l, [hips[0] - 700.0, 60.0]);
        frame(&mut s, vec![]);
        assert!(s.before.len() == steps + 1 && s.scene.layer(who).unwrap().stand != stand);
        s.undo(false);
        assert!(s.scene.shot.is_some() && s.scene.layer(who).unwrap().stand == stand);
        s.shot();
        assert!(s.scene.shot.is_none() && s.scene.eye == eye);
    }

    /// `MODELS=dir PHOTOS=a.jpg,b.jpg cargo test -p app hands_from_photos -- --ignored` puts each
    /// photo, with what was found, beside its mannequin.
    #[test]
    #[ignore = "needs models and photos"]
    fn hands_from_photos() {
        let models = std::path::PathBuf::from(std::env::var("MODELS").unwrap());
        let open = |f: &str| models.join(f);
        let people = cutout::People::open(&open("pose_landmarker_heavy.task")).unwrap().with(cutout::Hands::open(&open("hand_landmarker.task")).unwrap(), cutout::Faces::open(&open("face_landmarker.task")).unwrap());
        for file in std::env::var("PHOTOS").unwrap().split(',') {
            let mut img = image::open(file).unwrap().into_rgb8();
            for (n, p) in people.find(&img).unwrap().iter().enumerate() {
                let f = posed(&Figure::new(figure::pose(0).0), p);
                let pose = f.pose;
                println!("{file} {n}: {:?}", p.mien.as_ref().map(cutout::Mien::words));
                println!("palms {:?}, wrists {:?}, left {:?}", pose.palms, pose.wrists, p.hands.each_ref().map(|h| h.as_ref().map(|h| h.left)));
                let ends = |k: usize| p.points.iter().map(|q| q[k]).fold((f32::MAX, f32::MIN), |(a, b), v| (a.min(v), b.max(v)));
                let ((l, r), (t, b)) = (ends(0), ends(1));
                let side = (r - l).max(b - t) * 1.25;
                let (x, y) = (((l + r - side) / 2.0).max(0.0), ((t + b - side) / 2.0).max(0.0));
                for (hand, color) in p.hands.iter().zip([[255, 60, 60], [60, 160, 255]]) {
                    for q in hand.iter().flat_map(|h| h.points) {
                        dot_at(&mut img, q, side / 400.0, color);
                    }
                }
                let one = image::imageops::crop_imm(&img, x as u32, y as u32, side as u32, side as u32).to_image();
                let k = 1000.0 / side;
                let one = image::imageops::thumbnail(&one, (one.width() as f32 * k) as u32, (one.height() as f32 * k) as u32);
                let mut out = image::RgbImage::from_pixel(2000, 1000, image::Rgb([60, 60, 66]));
                image::imageops::replace(&mut out, &one, 0, 0);
                let f = f.draw(true);
                for (x, y, c) in image::imageops::thumbnail(&f, 1000, 1000).enumerate_pixels().filter(|(_, _, c)| c.0[3] > 127) {
                    out.put_pixel(1000 + x, y, image::Rgb([c.0[0], c.0[1], c.0[2]]));
                }
                out.save(format!("/tmp/hands/{}-{n}.png", std::path::Path::new(file).file_stem().unwrap().to_string_lossy())).unwrap();
            }
        }
    }

    /// `MODELS=dir PHOTOS=a.jpg,b.jpg OUT=dir`: what of each person is painted anew, in red.
    #[test]
    #[ignore = "needs models and photos"]
    fn what_becomes_somebody_else() {
        let get = |n: &str| std::path::PathBuf::from(std::env::var(n).unwrap());
        let model = cutout::Cutout::open(&get("MODELS").join("selfie.tflite")).unwrap();
        for file in std::env::var("PHOTOS").unwrap().split(',') {
            let photo = scene::at_most(image::open(file).unwrap().into_rgba8(), 1400);
            let mut s = Studio::default();
            (s.scene.size.w, s.scene.size.h) = photo.dimensions();
            let id = s.scene.add("P".into(), photo.clone());
            let bare = model.mask(&rgb(&photo), Wanted::Skin).unwrap().expect("somebody");
            s.scene.layer_mut(id).unwrap().bare = Some(Arc::new(bare));
            let mask = s.scene.around(s.scene.layer(id).unwrap());
            let mut out = s.scene.flat();
            let k = mask.width() as f32 / out.width() as f32;
            for (x, y, p) in out.enumerate_pixels_mut() {
                if mask.get_pixel(((x as f32 * k) as u32).min(mask.width() - 1), ((y as f32 * k) as u32).min(mask.height() - 1)).0[0] > 127 {
                    p.0[0] = 255;
                }
            }
            out.save(get("OUT").join(format!("{}-bare.png", std::path::Path::new(file).file_stem().unwrap().to_string_lossy()))).unwrap();
        }
    }

    /// `CUT=things.pth PHOTOS=a.jpg OUT=dir`: cut out, on black, without and with cleaning.
    #[test]
    #[ignore = "needs a model and photos"]
    fn cuts_on_black() {
        let get = |n: &str| std::path::PathBuf::from(std::env::var(n).unwrap());
        let model = cutout::Things::open(&get("CUT")).unwrap();
        for file in std::env::var("PHOTOS").unwrap().split(',') {
            let photo = scene::at_most(image::open(file).unwrap().into_rgba8(), 1200);
            let mut s = Scene::default();
            let mask = model.mask(&rgb(&photo)).unwrap();
            let id = s.add("P".into(), photo);
            let l = s.layer_mut(id).unwrap();
            l.set_cut(mask);
            let l = l.small(u32::MAX);
            for (n, img) in [("before", l.drawn()), ("after", l.clone().cleaned().drawn())] {
                let img = image::DynamicImage::ImageRgba8(img).into_rgb8();
                img.save(get("OUT").join(format!("{}-{n}.png", std::path::Path::new(file).file_stem().unwrap().to_string_lossy()))).unwrap();
            }
        }
    }

    /// `MODELS=dir PHOTOS=a.jpg,b.jpg OUT=dir`: what the model sees instead of each person.
    #[test]
    #[ignore = "needs models and photos"]
    fn who_stands_in() {
        let get = |n: &str| std::path::PathBuf::from(std::env::var(n).unwrap());
        let open = |f: &str| get("MODELS").join(f);
        let model = cutout::Cutout::open(&open("selfie.tflite")).unwrap();
        let people = cutout::People::open(&open("pose_landmarker_heavy.task")).unwrap().with(cutout::Hands::open(&open("hand_landmarker.task")).unwrap(), cutout::Faces::open(&open("face_landmarker.task")).unwrap());
        for file in std::env::var("PHOTOS").unwrap().split(',') {
            let photo = scene::at_most(image::open(file).unwrap().into_rgba8(), 1400);
            let mut s = Studio::default();
            (s.scene.size.w, s.scene.size.h) = photo.dimensions();
            let id = s.scene.add("P".into(), photo.clone());
            let photo = rgb(&photo);
            let bare = model.mask(&photo, Wanted::Skin).unwrap().expect("somebody");
            let stand = stand_in(&photo, &bare, model.mask(&photo, Wanted::Head).unwrap().as_ref(), &people.find(&photo).unwrap());
            let l = s.scene.layer_mut(id).unwrap();
            (l.bare, l.absent) = (Some(Arc::new(bare)), Some((Arc::new(stand), String::new())));
            let l = s.scene.layer(id).unwrap();
            let painted = Painted { mask: Mask(s.scene.around(l)), soft: 6.0, close: true, alone: true, stand: s.scene.absent(l).map(Arc::new) };
            let (w, h) = photo.dimensions();
            painted.mask.0.save(get("OUT").join(format!("{}-mask.png", std::path::Path::new(file).file_stem().unwrap().to_string_lossy()))).unwrap();
            let seen = crate::mask::Patch::new(&painted, Size { w, h }, 1 << 20).unwrap().seen(&photo);
            seen.save(get("OUT").join(format!("{}-stand.png", std::path::Path::new(file).file_stem().unwrap().to_string_lossy()))).unwrap();
        }
    }

    /// `MODELS=dir PHOTOS=a.jpg,b.jpg OUT=dir`: each photo whole and cut out in several ways, with
    /// its mannequins over it, and how far their joints are from those that were found.
    #[test]
    #[ignore = "needs models and photos"]
    fn mannequins_lie_over_photos() {
        let models = std::path::PathBuf::from(std::env::var("MODELS").unwrap());
        let out = std::path::PathBuf::from(std::env::var("OUT").unwrap());
        let open = |f: &str| models.join(f);
        let people = cutout::People::open(&open("pose_landmarker_heavy.task")).unwrap().with(cutout::Hands::open(&open("hand_landmarker.task")).unwrap(), cutout::Faces::open(&open("face_landmarker.task")).unwrap());
        let things = std::env::var("CUT").ok().map(|f| cutout::Things::open(Path::new(&f)).unwrap());
        for file in std::env::var("PHOTOS").unwrap().split(',') {
            let photo = scene::at_most(image::open(file).unwrap().into_rgba8(), 1400);
            let mut ways = vec![("whole", photo.clone())];
            if let Some(things) = &things {
                let mask = things.mask(&rgb(&photo)).unwrap().unwrap();
                let clear = RgbaImage::from_fn(photo.width(), photo.height(), |x, y| {
                    let [r, g, b, a] = photo.get_pixel(x, y).0;
                    image::Rgba([r, g, b, (a as u32 * mask.get_pixel(x, y).0[0] as u32 / 255) as u8])
                });
                let on: Vec<_> = clear.enumerate_pixels().filter(|p| p.2.0[3] > 127).map(|p| (p.0, p.1)).collect();
                let (l, r) = (on.iter().map(|p| p.0).min().unwrap(), on.iter().map(|p| p.0).max().unwrap());
                let (t, b) = (on.iter().map(|p| p.1).min().unwrap(), on.iter().map(|p| p.1).max().unwrap());
                let tight = image::imageops::crop_imm(&clear, l, t, r - l + 1, b - t + 1).to_image();
                ways.extend([("clear", clear), ("tight", tight)]);
            }
            let name = std::path::Path::new(file).file_stem().unwrap().to_string_lossy().into_owned();
            let mut first: Option<figure::Pose> = None;
            for (way, img) in &ways {
                let mut s = Studio::default();
                (s.scene.size.w, s.scene.size.h) = img.dimensions();
                let id = s.scene.add("P".into(), img.clone());
                let found = people.find(&rgb(img)).unwrap();
                if found.is_empty() {
                    println!("{name} {way}: nobody");
                    continue;
                }
                s.take_poses(id, &found);
                let l = s.scene.layers.iter().rfind(|l| l.figure.is_some()).unwrap();
                let (f, p) = (l.figure.unwrap(), &found[0]);
                let photo_layer = s.scene.layer(id).unwrap();
                let high = p.points.iter().map(|q| q[1]).fold(f32::MIN, f32::max) - p.points.iter().map(|q| q[1]).fold(f32::MAX, f32::min);
                let high = high * photo_layer.place.scale;
                let all = [("sh", Joint::Shoulder as fn(usize) -> Joint, 11), ("el", Joint::Elbow, 13), ("ha", Joint::Hand, 15), ("kn", Joint::Knee, 25), ("fo", Joint::Foot, 27)];
                let off: Vec<String> = all.iter().flat_map(|(n, j, k)| [0, 1].map(|i| {
                    let (a, b) = (l.of_picture(f.joint(j(i))), photo_layer.of_picture(p.points[k + i]));
                    format!("{n}{i} {:.0}{}", 100.0 * (a[0] - b[0]).hypot(a[1] - b[1]) / high, if p.seen[k + i] > 0.5 { "" } else { "?" })
                })).collect();
                let turned = first.as_ref().map(|o| {
                    let angle = |a: [f32; 3], b: [f32; 3]| (0..3).map(|k| a[k] * b[k]).sum::<f32>().clamp(-1.0, 1.0).acos().to_degrees().round();
                    let (a, b) = (&f.pose, o);
                    format!("{:?} legs {:?} chest {} face {}", [0, 1].map(|i| [0, 1].map(|k| angle(a.arms[i][k], b.arms[i][k]))), [0, 1].map(|i| [0, 1].map(|k| angle(a.legs[i][k], b.legs[i][k]))), angle(a.chest_to, b.chest_to), angle(a.face, b.face))
                });
                println!("{name} {way}: {} people, % of height off: {}; against whole, degrees: {turned:?}", found.len(), off.join(" "));
                first = first.or(Some(f.pose));
                // At the left what was found, at the right the mannequin over it.
                let mut left = rgb(img);
                for (i, q) in p.points.iter().enumerate().skip(11) {
                    dot_at(&mut left, *q, img.height() as f32 / if p.seen[i] > 0.5 { 160.0 } else { 400.0 }, if i % 2 == 1 { [255, 60, 60] } else { [60, 160, 255] });
                }
                for q in p.hands.iter().flatten().flat_map(|h| h.points) {
                    dot_at(&mut left, q, img.height() as f32 / 500.0, [60, 255, 60]);
                }
                let right = s.scene.flat();
                let left = image::imageops::thumbnail(&left, 900 * left.width() / left.height(), 900);
                let right = image::imageops::thumbnail(&right, 900 * right.width() / right.height(), 900);
                let mut both = image::RgbImage::new(left.width() + right.width(), 900);
                image::imageops::replace(&mut both, &left, 0, 0);
                image::imageops::replace(&mut both, &right, left.width() as i64, 0);
                both.save(out.join(format!("{name}-{way}.png"))).unwrap();
                println!("  {:.2?}", f.sizes);
                println!("  seen {:?}, hands {:?}", [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28].map(|i| (p.seen[i] * 100.0) as i32), p.hands.each_ref().map(|h| h.is_some()));
            }
        }
    }

    fn dot_at(img: &mut image::RgbImage, [x, y]: [f32; 2], r: f32, color: [u8; 3]) {
        let r = r.max(1.0) as i64;
        for (dx, dy) in (-r..=r).flat_map(|a| (-r..=r).map(move |b| (a, b))) {
            let (x, y) = (x as i64 + dx, y as i64 + dy);
            if x >= 0 && y >= 0 && x < img.width() as i64 && y < img.height() as i64 {
                img.put_pixel(x as u32, y as u32, image::Rgb(color));
            }
        }
    }
}
