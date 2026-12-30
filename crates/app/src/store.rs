//! The app's own folders, beside the program, so they are easy to find, move and
//! delete: `models`, `output` with the pictures, and `user` with settings and logs.

use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::person::Character;
use crate::models::{Family, Known, Part};
use crate::NAME;

const FOLDERS: [&str; 4] = ["models", "output", "user/settings", "user/logs"];

/// Beside the program. Where that cannot be written, in the computer's folder for
/// app data. Makes the folders and starts a new log.
pub fn home() -> &'static Path {
    static HOME: OnceLock<PathBuf> = OnceLock::new();
    HOME.get_or_init(|| {
        if let Some(h) = std::env::var_os("APP_HOME").map(PathBuf::from) {
            prepare(&h);
            return h;
        }
        let beside = std::env::current_exe().ok().and_then(|e| Some(e.parent()?.to_path_buf()));
        let data = std::env::var_os("APPDATA").or_else(|| std::env::var_os("HOME")).map(|d| PathBuf::from(d).join(NAME));
        beside.into_iter().chain(data).find(|d| prepare(d)).unwrap_or_default()
    })
}

/// Whether the app can keep its things in this folder.
fn prepare(home: &Path) -> bool {
    if FOLDERS.iter().any(|f| std::fs::create_dir_all(home.join(f)).is_err()) {
        return false;
    }
    let user = home.join("user");
    // The first test versions kept everything right beside the program.
    bring(&home.join("settings.json"), &user.join("settings/settings.json"));
    bring(&home.join("known-models.json"), &user.join("settings/known-models.json"));
    bring(&home.join("log.txt"), &user.join("logs/log.txt"));
    for old in [home.join("pictures"), user.join("pictures")] {
        for f in std::fs::read_dir(&old).into_iter().flatten().flatten() {
            bring(&f.path(), &home.join("output").join(f.file_name()));
        }
        // Only goes when it is empty.
        let _ = std::fs::remove_dir(old);
    }

    let _ = std::fs::rename(user.join("logs/log.txt"), user.join("logs/log-before.txt"));
    std::fs::File::create(user.join("logs/log.txt")).is_ok()
}

/// Moves a file, unless there is one already.
fn bring(from: &Path, to: &Path) {
    if from.is_file() && !to.exists() {
        let _ = std::fs::rename(from, to);
    }
}

pub fn models() -> PathBuf {
    home().join("models")
}

/// One file for each RefMod, to copy, share and back up.
pub fn refmods() -> PathBuf {
    home().join("user/refmods")
}

/// Every picture goes here by itself.
pub fn pictures() -> PathBuf {
    home().join("output")
}

fn settings(file: &str) -> PathBuf {
    home().join("user/settings").join(file)
}

/// Its number is in the main Cargo.toml, and CHANGELOG.md says what is new in it.
/// A program that is only for testing says which one it is, with `ARTMANCER_VERSION="0.27.0 test 4"`
/// when it is built.
pub const VERSION: &str = match option_env!("ARTMANCER_VERSION") {
    Some(test) => test,
    None => env!("CARGO_PKG_VERSION"),
};

/// The version with the commit, which GitHub sets while it builds.
pub fn version() -> String {
    format!("version {VERSION} ({})", option_env!("GITHUB_SHA").map_or("own build", |c| &c[..7]))
}

/// How long the prompts are that Enhance prompt writes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Length {
    Short,
    #[default]
    Normal,
    Long,
}

impl Length {
    pub const ALL: [Self; 3] = [Self::Short, Self::Normal, Self::Long];

    pub fn name(self) -> &'static str {
        match self {
            Self::Short => "Short",
            Self::Normal => "Normal",
            Self::Long => "Long",
        }
    }

    /// At least and at most.
    pub fn words(self) -> (usize, usize) {
        match self {
            Self::Short => (30, 60),
            Self::Normal => krea2::write::USUAL_WORDS,
            Self::Long => (150, 250),
        }
    }
}

/// User-selected GPU backend preference.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum BackendChoice {
    #[default]
    Auto,
    Cuda,
    Vulkan,
}

impl BackendChoice {
    pub const ALL: [Self; 3] = [Self::Auto, Self::Cuda, Self::Vulkan];

    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::Cuda => "CUDA",
            Self::Vulkan => "Vulkan",
        }
    }
}

/// Mutually exclusive native Vulkan attention execution modes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum AttentionMode {
    /// K01: FP32 attention scores without Flash Attention (bit-exact default).
    #[default]
    Precise,
    /// K01 + K03: FP16 attention scores.
    Balanced,
    /// K01 + K04: Wave32 Flash Attention.
    Fast,
}

impl AttentionMode {
    pub const ALL: [Self; 3] = [Self::Precise, Self::Balanced, Self::Fast];

    pub fn label(self) -> &'static str {
        match self {
            Self::Precise => "Precise",
            Self::Balanced => "Balanced",
            Self::Fast => "Fast",
        }
    }

    pub fn native_attn_type(self) -> &'static str {
        match self {
            Self::Precise => "off",
            Self::Balanced => "fp16",
            Self::Fast => "flash",
        }
    }

    pub fn tooltip(self) -> &'static str {
        match self {
            Self::Precise => "FP32 attention scores without Flash Attention. Bit-exact reference output with highest VRAM usage.",
            Self::Balanced => "FP16 attention scores. Lower VRAM and often faster, with small numerical differences from Precise. Rejected on incompatible models such as Krea 2 FP8.",
            Self::Fast => "Wave32 Flash Attention. Substantially lower VRAM on large images, with moderate numerical differences from Precise. Speed and VRAM impact depend on the model and resolution (not always fastest).",
        }
    }
}

#[derive(Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    /// Preferred GPU backend (`Auto`, `Cuda`, or `Vulkan`).
    pub backend: BackendChoice,
    /// Preferred Vulkan attention mode (`Precise`, `Balanced`, or `Fast`).
    pub attention_mode: AttentionMode,
    /// Where each kind of file is, beside the app's own folder. Only read, never
    /// changed.
    pub folders: BTreeMap<Part, PathBuf>,
    /// What no image should have, for the models that can be steered away from it.
    pub negative: String,
    /// Whether Qwen Image 2.1 stays away from those words, and how hard. See `words::against`.
    pub vsf: bool,
    pub vsf_strength: Option<f64>,
    /// Shows only what an image needs. On for new users, see `load`.
    pub zen: bool,
    /// The only one, in the first test version.
    #[serde(skip_serializing)]
    other_models: Option<PathBuf>,
    /// The files picked last. Without a choice, the first one found is used.
    pub files: BTreeMap<Part, PathBuf>,
    /// Files with a star, on top in the lists.
    pub favourites: BTreeSet<PathBuf>,
    /// The look for every picture, until the user takes it off.
    pub style: Option<String>,
    /// How many times its words count.
    pub style_strength: Option<f64>,
    pub favourite_styles: BTreeSet<String>,
    /// The folder with Krea's moodboards, for more styles.
    pub moodboards: Option<PathBuf>,
    /// The RefMod in use: the name of its file.
    pub refmod: Option<String>,
    /// How much of the way to an image it is seen, from 0 to 1.
    pub refmod_strength: Option<f64>,
    /// How many times Krea 2 looks at it.
    pub refmod_likeness: Option<usize>,
    /// Who is in the images.
    pub character: Character,
    /// These two are not remembered: every start shows both panels.
    #[serde(skip)]
    pub hide_sidebar: bool,
    /// Studio is open in place of Canvas.
    pub studio: bool,
    /// The model that blends there, if another one than the best was picked, and the light.
    pub studio_family: Option<Family>,
    /// The one that renders walls, floors and objects, if it is another.
    pub studio_surface: Option<Family>,
    pub studio_light: crate::studio::Light,
    /// The styles of the images made there, each with its strength, and whether they go into
    /// one image instead of one each.
    pub studio_styles: Vec<(String, f64)>,
    pub studio_mix: bool,
    /// What they are made with, by its name.
    pub studio_medium: Option<String>,
    /// The images made there become larger and sharper at the end.
    pub studio_upscale: bool,
    #[serde(skip)]
    pub hide_prompt: bool,
    /// A text model writes a full prompt first.
    pub enhance: bool,
    /// Which one, when it is not the text encoder.
    pub writer: Option<PathBuf>,
    /// A reference picture wins over the user's words where they differ.
    pub picture_first: bool,
    /// Only takes the prompt from it, even where the model could edit it.
    pub only_describe: bool,
    /// Starts from it instead, with every kind of model.
    pub remix: bool,
    /// How much of it may change then, from 0 to 1.
    pub denoise: Option<f64>,
    /// No quips while a model loads.
    pub serious: bool,
    /// The window isn't glass, where Windows could do that.
    pub solid: bool,
    /// The app doesn't ask for a newer version when it starts.
    pub no_news: bool,
    /// The version that somebody wants later, and on which day they said so.
    pub later: Option<(String, u64)>,
    /// The user's own instructions for it, before each had a file.
    #[serde(skip_serializing)]
    pub task: Option<String>,
    /// The name of the instructions in use, or the usual ones.
    pub instructions: Option<String>,
    /// The instructions for a video prompt, when they are changed from the built-in ones.
    pub video_instruction: Option<String>,
    /// How much it writes with the built-in ones.
    pub length: Length,
    /// Every picture is made larger after it is made.
    pub upscale: bool,
    /// How many times as large, or 0 before the first choice.
    pub times: u32,
    /// Kandinsky does that, and not SeedVR2.
    pub kandinsky: bool,
    /// How much Kandinsky may make up, from 0 to 8.
    pub creativity: Option<usize>,
    /// How much of each upscaler's work gets into the picture, from 0.1 to 1.
    pub seedvr2_strength: Option<f32>,
    pub kandinsky_strength: Option<f32>,
    /// The model leans harder on the prompt, by this much. On until switched off,
    /// because without it Krea 2 gives everyone the same calm face.
    pub boost: Option<bool>,
    pub boost_strength: Option<f64>,
    /// How much more the seeds differ. On from the start, because turbo models
    /// make nearly the same image for every seed.
    pub variety: Option<f64>,
    /// The LoRAs in use, with their strengths. Only the user takes one off.
    pub loras: Vec<(PathBuf, f64)>,
    /// Trigger words of LoRAs, by the LoRA's file. Kept when a LoRA is taken off,
    /// so that it still has its words when it comes back.
    pub lora_triggers: BTreeMap<PathBuf, String>,
    /// Those of them that rest, because not all are wanted at once.
    pub lora_triggers_off: BTreeMap<PathBuf, BTreeSet<String>>,
    /// RefMods whose name the app leaves to the user.
    pub refmod_names_off: BTreeSet<String>,
    /// Which kind of model makes the pictures.
    pub family: Family,
    /// How versions before 0.18.0 said that it is MOSS-Image.
    #[serde(skip_serializing)]
    pub moss: bool,
    pub moss_loras: Vec<(PathBuf, f64)>,
    pub moss_upscale: bool,
    pub moss_style_strength: Option<f64>,
    pub qwen21_loras: Vec<(PathBuf, f64)>,
    pub qwen21_upscale: bool,
    pub qwen21_style_strength: Option<f64>,
    pub zimage_loras: Vec<(PathBuf, f64)>,
    pub zimage_upscale: bool,
    pub zimage_style_strength: Option<f64>,
    pub zimage_variety: Option<f64>,
    pub klein4_loras: Vec<(PathBuf, f64)>,
    pub klein9_loras: Vec<(PathBuf, f64)>,
    pub klein_upscale: bool,
    pub klein_style_strength: Option<f64>,
    pub qwen_edit2511_loras: Vec<(PathBuf, f64)>,
    pub qwen_edit2511_upscale: bool,
    /// MiniMax H3 has no LoRA support yet; the lists stay empty.
    pub h3_loras: Vec<(PathBuf, f64)>,
    /// Videos are made larger after MiniMax H3 is done, with RTX Video Super Resolution.
    pub h3_upscale: bool,
    /// How many times as large, from 2 to 4, or 0 before the first choice.
    pub h3_upscale_times: Option<u32>,
    /// How loud video clips play, from 0 to 1, and whether their sound is muted. Left where
    /// the user last put them, for the next clip and the next start.
    pub video_volume: Option<f32>,
    pub video_muted: bool,
    /// Length of the next MiniMax H3 clip, in the frames the model makes.
    pub h3_frames: Option<usize>,
    /// The size last asked for when MiniMax H3 was the chosen model.
    pub h3_size: Option<(u32, u32)>,
    /// Width and height of the window when it was closed.
    pub window: Option<[f32; 2]>,
    /// Width and height of the last size chosen for pictures.
    pub size: Option<(u32, u32)>,
}

impl Settings {
    pub fn load() -> Self {
        let text = std::fs::read_to_string(settings("settings.json")).unwrap_or_default();
        // Whoever has used the app before finds everything where it was.
        let mut s: Self = serde_json::from_str(&text).unwrap_or(Self { zen: true, ..Self::default() });
        if let Some(f) = s.other_models.take() {
            s.folders.entry(Part::ImageModel).or_insert(f);
        }
        for loras in [&mut s.loras, &mut s.moss_loras, &mut s.qwen21_loras, &mut s.zimage_loras, &mut s.klein4_loras, &mut s.klein9_loras, &mut s.h3_loras] {
            loras.retain(|(f, _)| f.is_file());
        }
        if std::mem::take(&mut s.moss) {
            s.family = Family::Moss;
        }
        s
    }

    pub fn boosts(&self) -> bool {
        self.boost.unwrap_or(true)
    }

    pub fn save(&self) -> Result<(), String> {
        let text = serde_json::to_string_pretty(self).expect("plain data");
        std::fs::write(settings("settings.json"), text).map_err(|e| format!("The settings could not be saved: {e}"))
    }
}

/// What is known of the model files. Losing it only costs time.
pub fn known_models() -> Known {
    let text = std::fs::read_to_string(settings("known-models.json")).unwrap_or_default();
    Known::read(&text)
}

pub fn save_known_models(known: &Known) {
    if let Ok(text) = serde_json::to_string(known) {
        let _ = std::fs::write(settings("known-models.json"), text);
    }
}

/// One line in `log.txt`, which starts empty each time the app opens. The one
/// from the time before is `log-before.txt`.
pub fn log(line: &str) {
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(home().join("user/logs/log.txt")) {
        let _ = writeln!(f, "{line}");
    }
}

/// Saves a picture with what is needed to make it again, and returns its path.
pub fn save_picture(rgb: &[u8], w: u32, h: u32, prompt: &str, settings: &str, recipe: &str) -> Result<PathBuf, String> {
    let folder = pictures();
    std::fs::create_dir_all(&folder).map_err(|e| e.to_string())?;
    let seconds = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
    let words: String = prompt.chars().map(|c| if c.is_alphanumeric() { c } else { ' ' }).collect();
    let words: Vec<&str> = words.split_whitespace().take(5).collect();
    let words: String = words.join("-").chars().take(48).collect();
    let stem = format!("{seconds}-{words}");
    let mut path = folder.join(format!("{stem}.png"));
    let mut suffix = 1u32;
    while path.exists() {
        path = folder.join(format!("{stem}-{suffix}.png"));
        suffix += 1;
    }
    write_png(&path, rgb, w, h, prompt, settings, recipe).map_err(|e| e.to_string())?;
    Ok(path)
}

pub fn write_png(path: &Path, rgb: &[u8], w: u32, h: u32, prompt: &str, settings: &str, recipe: &str) -> Result<(), png::EncodingError> {
    let mut e = png::Encoder::new(std::io::BufWriter::new(std::fs::File::create(path)?), w, h);
    e.set_color(png::ColorType::Rgb);
    e.set_depth(png::BitDepth::Eight);
    e.add_itxt_chunk("prompt".into(), prompt.into())?;
    e.add_itxt_chunk("settings".into(), settings.into())?;
    if !recipe.is_empty() {
        e.add_itxt_chunk("recipe".into(), recipe.into())?;
    }
    e.write_header()?.write_image_data(rgb)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn moves_old_files_into_their_folders() {
        let home = std::env::temp_dir().join(format!("user-folder-{}", std::process::id()));
        let read = |f: &str| std::fs::read_to_string(home.join(f)).unwrap();
        std::fs::create_dir_all(home.join("pictures")).unwrap();
        std::fs::create_dir_all(home.join("user/pictures")).unwrap();
        for f in ["settings.json", "known-models.json", "log.txt", "pictures/1-cat.png", "user/pictures/2-dog.png"] {
            std::fs::write(home.join(f), f).unwrap();
        }
        assert!(prepare(&home));
        assert_eq!(read("user/settings/settings.json"), "settings.json");
        assert_eq!(read("user/settings/known-models.json"), "known-models.json");
        assert_eq!(read("output/1-cat.png"), "pictures/1-cat.png");
        assert_eq!(read("output/2-dog.png"), "user/pictures/2-dog.png");
        assert_eq!(read("user/logs/log-before.txt"), "log.txt");
        assert_eq!(read("user/logs/log.txt"), "");
        assert!(!home.join("pictures").exists() && !home.join("user/pictures").exists() && !home.join("settings.json").exists());

        // Newer files in the user folder are never replaced.
        std::fs::write(home.join("settings.json"), "old").unwrap();
        assert!(prepare(&home));
        assert_eq!(read("user/settings/settings.json"), "settings.json");
        std::fs::remove_dir_all(&home).unwrap();
    }

    #[test]
    fn attention_mode_defaults_migration_and_mapping() {
        assert_eq!(AttentionMode::default(), AttentionMode::Precise);
        assert_eq!(AttentionMode::Precise.native_attn_type(), "off");
        assert_eq!(AttentionMode::Balanced.native_attn_type(), "fp16");
        assert_eq!(AttentionMode::Fast.native_attn_type(), "flash");

        // Old settings.json without `attention_mode` must migrate to `Precise`.
        let migrated: Settings = serde_json::from_str(r#"{"backend":"Vulkan"}"#).unwrap();
        assert_eq!(migrated.attention_mode, AttentionMode::Precise);
        assert_eq!(migrated.backend, BackendChoice::Vulkan);

        for mode in AttentionMode::ALL {
            let json = serde_json::to_string(&Settings { attention_mode: mode, ..Settings::default() }).unwrap();
            let roundtrip: Settings = serde_json::from_str(&json).unwrap();
            assert_eq!(roundtrip.attention_mode, mode);
        }
    }
}
