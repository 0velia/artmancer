//! Looks for models in the app's folder and in those the user picked.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::ffi::OsStr;
use std::fs::Metadata;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use krea2::recognise::recognise;
pub use krea2::recognise::Part;
use krea2::sampling::{Pace, KLEIN_GUIDANCE, KLEIN_STEPS, KLEIN_TURBO_STEPS, MOSS_GUIDANCE, MOSS_STEPS, QWEN21_STEPS, TURBO_STEPS, ZIMAGE_GUIDANCE, ZIMAGE_STEPS};
use serde::{Deserialize, Serialize};

/// The files of each kind, the best guess first.
#[derive(Clone, Debug, Default)]
pub struct Found(BTreeMap<Part, Vec<PathBuf>>);

/// How ComfyUI names the folders inside its `models`.
const COMFY: [&str; 8] = ["diffusion_models", "unet", "checkpoints", "text_encoders", "clip", "vae", "loras", "SEEDVR2"];

/// The folder, and when it is one of ComfyUI's or inside one, the others beside
/// it: whoever picks `diffusion_models` wants the text encoder and VAE as well.
fn with_neighbours(folder: &Path) -> Vec<PathBuf> {
    let kind = |f: &Path| f.file_name().is_some_and(|n| COMFY.iter().any(|k| n.eq_ignore_ascii_case(k)));
    let mut all = vec![folder.to_path_buf()];
    if let Some(home) = folder.ancestors().take(4).find(|f| kind(f)).and_then(Path::parent) {
        all.extend(COMFY.iter().map(|k| home.join(k)).filter(|f| f.is_dir()));
    }
    all
}

impl Found {
    /// For the log, which people send to others: how many files, not which ones.
    pub fn summary(&self) -> String {
        let counts: Vec<_> = KINDS.iter().map(|(part, name, _)| format!("{name}: {}", self.all(*part).len())).collect();
        format!("found {}", counts.join(", "))
    }

    pub fn all(&self, part: Part) -> &[PathBuf] {
        self.0.get(&part).map_or(&[], Vec::as_slice)
    }
}

/// The image models that the app knows, with the three files each needs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Family {
    #[default]
    Krea2,
    Moss,
    Qwen21,
    ZImage,
    /// FLUX.2 Klein in its two sizes, which share only the VAE.
    Klein4,
    Klein9,
    /// Qwen Image Edit 2511 (1.0), Vulkan backend.
    QwenEdit2511,
    /// MiniMax H3: short videos from words.
    MiniMaxH3,
}

impl Family {
    pub const ALL: [Self; 8] = [Family::Krea2, Family::ZImage, Family::Qwen21, Family::Moss, Family::Klein4, Family::Klein9, Family::QwenEdit2511, Family::MiniMaxH3];

    /// For those who do not know which one to take.
    pub fn good_at(self) -> &'static str {
        match self {
            Family::Krea2 => "Good all-rounder, best at people",
            Family::Moss => "Best at photos that look like real snapshots",
            Family::Qwen21 => "Best at editing images, posters and writing in them",
            Family::ZImage => "Small and quick, good at photos",
            Family::Klein4 => "For weaker graphics cards. Fine for simple edits, not for text",
            Family::Klein9 => "Better than the 4B, and quick. Fine for simple edits, not for text",
            Family::QwenEdit2511 => "Image editing and text-to-image (Qwen Image Edit 2511)",
            Family::MiniMaxH3 => "Videos from words. Slow, and needs a strong graphics card",
        }
    }

    pub fn parts(self) -> [Part; 3] {
        match self {
            Family::Krea2 => [Part::ImageModel, Part::TextEncoder, Part::Decoder],
            Family::Moss => [Part::Moss, Part::MossText, Part::MossDecoder],
            Family::Qwen21 => [Part::Qwen21, Part::Qwen21Text, Part::Qwen21Decoder],
            Family::ZImage => [Part::ZImage, Part::ZImageText, Part::ZImageDecoder],
            Family::Klein4 => [Part::Klein4, Part::ZImageText, Part::MossDecoder],
            Family::Klein9 => [Part::Klein9, Part::Klein9Text, Part::MossDecoder],
            Family::QwenEdit2511 => [Part::QwenEdit2511, Part::QwenEdit2511Text, Part::Decoder],
            Family::MiniMaxH3 => [Part::H3, Part::H3Text, Part::H3Vae],
        }
    }

    pub fn lora(self) -> Part {
        match self {
            Family::Krea2 => Part::Lora,
            Family::Moss => Part::MossLora,
            Family::Qwen21 => Part::Qwen21Lora,
            Family::ZImage => Part::ZImageLora,
            Family::Klein4 => Part::Klein4Lora,
            Family::Klein9 => Part::Klein9Lora,
            Family::QwenEdit2511 => Part::QwenEdit2511Lora,
            Family::MiniMaxH3 => Part::H3Lora,
        }
    }

    pub fn is_klein(self) -> bool {
        matches!(self, Family::Klein4 | Family::Klein9)
    }

    pub fn name(self) -> &'static str {
        let part = self.parts()[0];
        let title = KINDS.iter().find(|k| k.0 == part).expect("all are there").1;
        title.strip_suffix(" model").unwrap_or(title)
    }

    /// What it can do with pictures of the user.
    pub fn takes(self) -> &'static str {
        match self {
            Family::Krea2 => "Edit with a LoRA, Remix",
            Family::Moss | Family::ZImage => "Remix",
            Family::Qwen21 | Family::Klein4 | Family::Klein9 => "Edit, RefMods, Remix",
            Family::QwenEdit2511 => "Edit",
            Family::MiniMaxH3 => "",
        }
    }

    /// Whether VSF works. FLUX.2 Klein keeps what it should avoid, and falls apart when
    /// pushed harder.
    pub fn flips(self) -> bool {
        matches!(self, Family::Krea2 | Family::Qwen21 | Family::ZImage | Family::Moss)
    }

    /// Whether it can change pictures by itself. Krea 2 needs a LoRA, see `edits_with`.
    pub fn edits(self) -> bool {
        matches!(self, Family::Qwen21 | Family::QwenEdit2511) || self.is_klein()
    }

    /// How many pictures of a RefMod it takes. More than one brought Krea 2 no more likeness,
    /// and without an editing LoRA it made a collage of them.
    pub fn most_of_refmod(self) -> usize {
        if self == Family::Krea2 { 1 } else { self.most_pictures() }
    }

    /// Whether it can take a RefMod. Krea 2 could with an editing LoRA, and the code for it is
    /// still here, but its results changed too much from image to image: mostly close-ups.
    pub fn takes_refmods(self) -> bool {
        self.edits()
    }

    /// How many pictures it can use at once.
    pub fn most_pictures(self) -> usize {
        match self {
            Family::Krea2 => 2,
            Family::MiniMaxH3 => 1,
            _ => 10,
        }
    }

    /// Steps, and how hard to steer, for these files: what is made to be quick needs few
    /// steps, and cannot be steered.
    pub fn usual<'a>(self, files: impl Iterator<Item = &'a Path>) -> (usize, f64) {
        match self {
            Family::Krea2 => (TURBO_STEPS, 1.0),
            Family::Moss => files.filter_map(quick).min().map_or((MOSS_STEPS, MOSS_GUIDANCE), |n| (n, 1.0)),
            Family::Qwen21 => (files.filter_map(quick).min().unwrap_or(QWEN21_STEPS), 1.0),
            Family::Klein4 | Family::Klein9 => {
                let files: Vec<&Path> = files.collect();
                match files.iter().filter_map(|f| quick(f)).min() {
                    Some(n) => (n, 1.0),
                    None if files.first().is_some_and(|f| name(f).to_lowercase().contains("base")) => (KLEIN_STEPS, KLEIN_GUIDANCE),
                    None => (KLEIN_TURBO_STEPS, 1.0),
                }
            }
            Family::QwenEdit2511 => (files.filter_map(quick).min().unwrap_or(4), 1.0),
            // The turbo LoRA is not used, so it always takes the full 20 steps.
            Family::MiniMaxH3 => (minimax_h3::pipeline::STEPS, 1.0),
            Family::ZImage => {
                let files: Vec<&Path> = files.collect();
                let few = files.iter().filter_map(|f| quick(f)).min();
                // Most that people make from it start from Turbo, and not all of them say so.
                let slow = files.first().is_some_and(|f| is_first_zimage(f));
                match few {
                    Some(n) => (n, 1.0),
                    None if slow => (ZIMAGE_STEPS, ZIMAGE_GUIDANCE),
                    None => (TURBO_STEPS, 1.0),
                }
            }
        }
    }
}

pub const IDENTITY_EDIT_PAGE: &str = "https://huggingface.co/conradlocke/krea2-identity-edit";

/// Whether this LoRA teaches Krea 2 to edit, by its name, and how many times the new picture
/// has to look at the old one for it. The numbers are those of conradlocke, who made the
/// Identity Edit and General Edit LoRAs.
pub fn edits_with(lora: &Path) -> Option<usize> {
    let name: String = name(lora).to_lowercase().chars().filter(|c| c.is_ascii_alphanumeric()).collect();
    // Those by Ostris want their pictures in another way.
    if !name.contains("edit") || name.contains("ostris") {
        return None;
    }
    Some(match name.contains("v2") {
        true if name.contains("general") => 4,
        true if name.contains("identity") => 2,
        _ => 1,
    })
}

/// The best of these editing LoRAs: to keep a face, or for changes by words. The author of both
/// kinds calls version 2 much better at faces, and our own tries agree.
pub fn best_editor(loras: &[PathBuf], face: bool) -> Option<&PathBuf> {
    let worth = |l: &Path| {
        let name = name(l).to_lowercase();
        (name.contains(if face { "identity" } else { "general" }), name.contains("v2"))
    };
    // The first one of several that are as good.
    loras.iter().rev().filter(|l| edits_with(l).is_some()).max_by_key(|l| worth(l))
}

/// Whether this is Z-Image itself, by its name, and not its Turbo or a model made from that.
fn is_first_zimage(file: &Path) -> bool {
    let name: String = name(file).to_lowercase().chars().filter(|c| c.is_ascii_alphanumeric()).collect();
    let rest = name.strip_prefix("zimage");
    name.contains("base") || rest.is_some_and(|r| ["", "bf16", "fp16", "fp8", "fp8scaled", "int8", "int8convrot"].contains(&r))
}

/// How these files of Qwen Image 2.1 go through their steps.
pub fn pace<'a>(files: impl Iterator<Item = &'a Path>) -> Pace {
    // Made by others, and some of them with "turbo" in the name too.
    let others = ["viggle", "pruna", "p_q_image", "lightning"];
    let paces = files.filter(|f| quick(f).is_some()).map(|f| {
        let name = name(f).to_lowercase();
        if name.contains("turbo") && !others.iter().any(|o| name.contains(o)) { Pace::Turbo } else { Pace::Quick }
    });
    // A LoRA for few steps has the last word over the model.
    paces.last().unwrap_or(Pace::Usual)
}

/// The steps of a file that says in its name that it is made for few of them.
pub fn quick(file: &Path) -> Option<usize> {
    let name = name(file).to_lowercase();
    let before = name.match_indices("step").find_map(|(i, _)| {
        let start = name[..i].trim_end_matches(['-', '_', ' ']);
        let digits = start.len() - start.trim_end_matches(|c: char| c.is_ascii_digit()).len();
        // Others count their training this way, in the thousands.
        start[start.len() - digits..].parse().ok().filter(|n| (1..=16).contains(n))
    });
    before.or_else(|| ["turbo", "lightning", "distill", "dmd", "lcm"].iter().any(|w| name.contains(w)).then_some(8))
}

/// Each kind, what to call it, and which file is meant.
pub const KINDS: [(Part, &str, &str); 33] = [
    (Part::ImageModel, "Krea 2 model", "Krea 2 Turbo"),
    (Part::TextEncoder, "Krea 2 text encoder", "Qwen3-VL 4B"),
    (Part::Decoder, "Krea 2 VAE", "Qwen Image VAE"),
    (Part::Lora, "Krea 2 LoRA", "LoRAs for Krea 2"),
    (Part::Upscaler, "Upscaler", "SeedVR2 7B"),
    (Part::UpscalerVae, "Upscaler's VAE", "ema_vae"),
    (Part::Kandinsky, "Kandinsky upscaler", "Kandinsky ImageSR 2.0"),
    (Part::Writer, "Prompt writer", "Qwen3.5, for Enhance prompt"),
    (Part::Moss, "MOSS-Image model", "MOSS-Image SFT"),
    (Part::MossText, "MOSS-Image text encoder", "Qwen3.5 9B"),
    (Part::MossDecoder, "FLUX.2 VAE", "For MOSS-Image and FLUX.2 Klein"),
    (Part::MossLora, "MOSS-Image LoRA", "LoRAs for MOSS-Image"),
    (Part::Qwen21, "Qwen Image 2.1 model", "Qwen Image 2.1 Turbo"),
    (Part::Qwen21Text, "Qwen Image 2.1 text encoder", "Qwen3-VL 8B"),
    (Part::Qwen21Decoder, "Qwen Image 2.1 VAE", "Qwen Image 2.1 VAE"),
    (Part::Qwen21Lora, "Qwen Image 2.1 LoRA", "LoRAs for Qwen Image 2.1"),
    (Part::ZImage, "Z-Image model", "Z-Image Turbo"),
    (Part::ZImageText, "Plain Qwen3 4B", "Text encoder for Z-Image and FLUX.2 Klein 4B"),
    (Part::ZImageDecoder, "FLUX.1 VAE", "For Z-Image and the Kandinsky upscaler, often called ae"),
    (Part::ZImageLora, "Z-Image LoRA", "LoRAs for Z-Image"),
    (Part::Klein4, "FLUX.2 Klein 4B model", "FLUX.2 Klein 4B"),
    (Part::Klein4Lora, "FLUX.2 Klein 4B LoRA", "LoRAs for FLUX.2 Klein 4B"),
    (Part::Klein9, "FLUX.2 Klein 9B model", "FLUX.2 Klein 9B"),
    (Part::Klein9Text, "FLUX.2 Klein 9B text encoder", "Plain Qwen3 8B"),
    (Part::Klein9Lora, "FLUX.2 Klein 9B LoRA", "LoRAs for FLUX.2 Klein 9B"),
    (Part::QwenEdit2511, "Qwen Image Edit 2511 model", "Qwen Image Edit 2511"),
    (Part::QwenEdit2511Text, "Qwen Image Edit 2511 text encoder", "Qwen2.5-VL 7B"),
    (Part::QwenEdit2511Lora, "Qwen Image Edit 2511 LoRA", "LoRAs for Qwen Image Edit 2511"),
    (Part::H3, "MiniMax H3 model", "MiniMax H3 DiT"),
    (Part::H3Text, "MiniMax H3 text encoder", "Qwen3-VL 32B"),
    (Part::H3Vae, "MiniMax H3 video VAE", "For MiniMax H3"),
    (Part::H3AudioVae, "MiniMax H3 audio VAE", "For the sound of MiniMax H3"),
    (Part::H3Lora, "MiniMax H3 LoRA", "LoRAs for MiniMax H3"),
];

/// Whether this SeedVR2 is the sharp one, which is made for drawings with clear lines.
pub fn is_sharp(path: &Path) -> bool {
    name(path).to_lowercase().contains("sharp")
}

/// What each file turned out to be, by its size and time of change. Reading
/// hundreds of large files again at every start would take minutes.
#[derive(Serialize, Deserialize)]
pub struct Known {
    /// Counts up when the app learns new kinds, because files it had no use for may
    /// be one of them.
    kinds: u32,
    files: HashMap<PathBuf, (u64, u64, Option<Part>)>,
}

const KNOWN_KINDS: u32 = 13;

impl Default for Known {
    fn default() -> Self {
        Self { kinds: KNOWN_KINDS, files: HashMap::new() }
    }
}

impl Known {
    /// Empty when it comes from a version that knew fewer kinds.
    pub fn read(text: &str) -> Self {
        serde_json::from_str(text).ok().filter(|k: &Self| k.kinds == KNOWN_KINDS).unwrap_or_default()
    }

    fn kind(&mut self, file: &Path, about: &Metadata) -> Option<Part> {
        let time = about.modified().ok().and_then(|t| t.duration_since(UNIX_EPOCH).ok()).map_or(0, |d| d.as_secs());
        if let Some((size, then, kind)) = self.files.get(file) {
            if (*size, *then) == (about.len(), time) {
                return *kind;
            }
        }
        // Broken and unrelated files are simply not offered. One that could not
        // be read may be on its way, so it is tried again next time.
        let kind = if file.extension().is_some_and(|e| e.eq_ignore_ascii_case("gguf")) {
            recognise_gguf(file)
        } else {
            recognise(file).ok()?
        };
        self.files.insert(file.to_path_buf(), (about.len(), time, kind));
        kind
    }
}

/// Looks in the app's folder, and for each kind in the folder picked for it. A
/// kind without one is looked for in all the others, so one pick is often enough.
///
/// `tell` hears of every model file, with all that was found so far when this one
/// is of use, and stops the search by returning false. Then the result is `None`.
pub fn look(own: &Path, picked: &BTreeMap<Part, PathBuf>, known: &mut Known, mut tell: impl FnMut(Option<Found>) -> bool) -> Option<Found> {
    // Each folder once, with the kinds wanted from it.
    let mut folders = vec![(own.to_path_buf(), KINDS.map(|k| k.0).to_vec())];
    for (part, ..) in KINDS {
        let from = match picked.get(&part) {
            Some(f) => vec![f.clone()],
            None => picked.values().flat_map(|f| with_neighbours(f)).collect(),
        };
        for f in from {
            match folders.iter_mut().find(|(known, _)| *known == f) {
                Some((_, parts)) if parts.contains(&part) => {}
                Some((_, parts)) => parts.push(part),
                None => folders.push((f, vec![part])),
            }
        }
    }
    // Sorted by rank, then by folder, then by name.
    let mut lists: BTreeMap<Part, BTreeSet<(bool, usize, PathBuf)>> = BTreeMap::new();
    let so_far = |lists: &BTreeMap<Part, BTreeSet<(bool, usize, PathBuf)>>| {
        Found(lists.iter().map(|(p, l)| (*p, l.iter().map(|(_, _, f)| f.clone()).collect())).collect())
    };
    let mut seen = HashSet::new();
    for (n, (folder, parts)) in folders.iter().enumerate() {
        let whole = walk(folder, 0, &mut |file, about| {
            let kind = known.kind(&file, about).filter(|k| parts.contains(k));
            // The same file can be reached from two of the folders.
            let Some(kind) = kind.filter(|_| seen.insert(file.canonicalize().unwrap_or_else(|_| file.clone()))) else { return tell(None) };
            let has = |word| name(&file).to_lowercase().contains(word);
            let later = match kind {
                // Raw needs far more steps than the eight this app takes.
                Part::ImageModel | Part::Qwen21 | Part::ZImage => !has("turbo"),
                Part::Klein4 | Part::Klein9 => has("base"),
                // The base model is meant for training.
                Part::Moss => !has("sft"),
                // The VAE of Wan 2.1 has the same shape, but was not made for this model.
                Part::Decoder => !has("qwen"),
                _ => false,
            };
            lists.entry(kind).or_default().insert((later, n, file));
            tell(Some(so_far(&lists)))
        });
        if !whole {
            return None;
        }
    }
    Some(so_far(&lists))
}

const DEEPEST: usize = 6;

/// Folders full of small files, and never of models.
fn skipped(name: &OsStr) -> bool {
    let name = name.to_string_lossy().to_lowercase();
    name.starts_with(['.', '$']) || ["venv", "python_embeded", "python_embedded", "site-packages", "node_modules", "__pycache__", "windows"].contains(&&*name)
}

/// Shows every safetensors or supported GGUF file to `visit`, until it returns false.
fn walk(folder: &Path, depth: usize, visit: &mut dyn FnMut(PathBuf, &Metadata) -> bool) -> bool {
    let Ok(list) = std::fs::read_dir(folder) else { return true };
    for entry in list.flatten() {
        // Only links need another look at the disk to know what they are.
        let Ok(kind) = entry.file_type() else { continue };
        let path = entry.path();
        let model = path.extension().is_some_and(|e| e.eq_ignore_ascii_case("safetensors") || e.eq_ignore_ascii_case("gguf"));
        if kind.is_dir() || (kind.is_symlink() && path.is_dir()) {
            if depth < DEEPEST && !skipped(&entry.file_name()) && !walk(&path, depth + 1, visit) {
                return false;
            }
        } else if model {
            let about = if kind.is_symlink() { std::fs::metadata(&path) } else { entry.metadata() };
            if about.is_ok_and(|a| !visit(path, &a)) {
                return false;
            }
        }
    }
    true
}

/// Recognizes Qwen3 4B GGUF text encoders used by Z-Image on Vulkan.
fn recognise_gguf(path: &Path) -> Option<Part> {
    let lower = name(path).to_lowercase();
    (lower.contains("qwen") && lower.contains('3') && lower.contains("4b")).then_some(Part::ZImageText)
}

/// A file name to show, without its ending.
pub fn name(path: &Path) -> String {
    path.file_stem().unwrap_or_default().to_string_lossy().into_owned()
}

/// Whether every typed word is in the name of the file or of its folder.
pub fn matches(path: &Path, typed: &str) -> bool {
    let folder = path.parent().and_then(Path::file_name).unwrap_or_default().to_string_lossy();
    let all = format!("{folder} {}", name(path)).to_lowercase();
    typed.to_lowercase().split_whitespace().all(|word| all.contains(word))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A safetensors file with names and shapes, and no numbers.
    fn write(path: &Path, tensors: &[(&str, &[usize])]) {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let entries: Vec<String> =
            tensors.iter().map(|(n, s)| format!("\"{n}\":{{\"dtype\":\"F32\",\"shape\":{s:?},\"data_offsets\":[0,0]}}")).collect();
        let header = format!("{{{}}}", entries.join(","));
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header.as_bytes());
        std::fs::write(path, bytes).unwrap();
    }

    #[test]
    fn searches_names_and_folders() {
        let file = Path::new("loras/Krea 2/Ink_Wash_v2.safetensors");
        for typed in ["", "ink", "WASH krea", " v2 ink "] {
            assert!(matches(file, typed), "{typed}");
        }
        assert!(!matches(file, "ink flux"));
        assert!(!matches(file, "safetensors"));
    }

    #[test]
    fn quick_files_need_few_steps() {
        let usual = |names: &[&str]| Family::Moss.usual(names.iter().map(Path::new));
        assert_eq!(usual(&["moss_image_sft_int8_convrot.safetensors", "my-style-step2000.safetensors"]), (50, 3.0));
        assert_eq!(usual(&["moss_image_sft_bf16.safetensors", "MOSS-Image-SFT-4step-rank64.safetensors"]), (4, 1.0));
        assert_eq!(usual(&["moss-8-steps.safetensors"]), (8, 1.0));
        assert_eq!(usual(&["MOSS_Turbo_v2.safetensors"]), (8, 1.0));
        assert_eq!(usual(&["ink_000004000_steps.safetensors"]), (50, 3.0));
        let qwen = |names: &[&str]| (Family::Qwen21.usual(names.iter().map(Path::new)).0, pace(names.iter().map(Path::new)));
        assert_eq!(qwen(&["qwen_image_2.1_int8_convrot.safetensors"]), (40, Pace::Usual));
        assert_eq!(qwen(&["qwen_image_2.1_turbo_int8_convrot.safetensors", "ink.safetensors"]), (8, Pace::Turbo));
        assert_eq!(qwen(&["qwen_image_2.1_bf16.safetensors", "qwen_image_2.1_turbo_lora_avg_rank_178_bf16.safetensors"]), (8, Pace::Turbo));
        assert_eq!(qwen(&["qwen_image_2.1_bf16.safetensors", "p_q_image_2.1_6_steps_v0.2_comfyui_bf16.safetensors"]), (6, Pace::Quick));
        let zimage = |names: &[&str]| Family::ZImage.usual(names.iter().map(Path::new));
        assert_eq!(zimage(&["z_image_turbo_int8_convrot.safetensors"]), (8, 1.0));
        assert_eq!(zimage(&["moodyWild_v3.safetensors", "ink.safetensors"]), (8, 1.0));
        assert_eq!(zimage(&["z_image_bf16.safetensors", "ink.safetensors"]), (30, 4.0));
        assert_eq!(zimage(&["Z-Image-Base-int8.safetensors", "z-image-distill-4step.safetensors"]), (4, 1.0));
        let klein = |names: &[&str]| Family::Klein4.usual(names.iter().map(Path::new));
        assert_eq!(klein(&["flux-2-klein-4b-fp8.safetensors", "ink.safetensors"]), (4, 1.0));
        assert_eq!(klein(&["flux-2-klein-base-4b.safetensors", "ink.safetensors"]), (50, 4.0));
        assert_eq!(klein(&["flux-2-klein-base-4b.safetensors", "klein-6step.safetensors"]), (6, 1.0));
        assert_eq!(Family::Krea2.usual(["krea2_turbo.safetensors"].map(Path::new).into_iter()), (8, 1.0));
    }

    #[test]
    fn sorts_a_comfyui_folder() {
        let dir = std::env::temp_dir().join(format!("artmancer-models-{}", std::process::id()));
        let krea: &[(&str, &[usize])] = &[("txtfusion.projector.weight", &[1, 12]), ("first.weight", &[6144, 64])];
        write(&dir.join("diffusion_models/a_raw.safetensors"), krea);
        write(&dir.join("diffusion_models/krea2_Turbo_fp8.safetensors"), krea);
        write(&dir.join("diffusion_models/other.safetensors"), &[("double_blocks.0.weight", &[8, 8])]);
        let qwen: &[(&str, &[usize])] = &[("model.embed_tokens.weight", &[151936, 2560]), ("model.layers.0.self_attn.q_norm.weight", &[128])];
        write(&dir.join("text_encoders/a_qwen3_4b.safetensors"), qwen);
        write(&dir.join("text_encoders/qwen3vl_4b.safetensors"), &[qwen, &[("model.visual.merger.norm.weight", &[1024])]].concat());
        let vae: &[(&str, &[usize])] = &[("decoder.conv1.weight", &[384, 16, 3, 3, 3]), ("conv2.weight", &[16, 16, 1, 1, 1])];
        let table: &[(&str, &[usize])] = &[("model.language_model.layers.0.linear_attn.A_log", &[32]), ("model.language_model.layers.0.mlp.gate_proj.weight", &[12288, 4096])];
        write(&dir.join("text_encoders/qwen3.5_9b.safetensors"), &[table, &[("model.language_model.embed_tokens.weight", &[248320, 4096])]].concat());
        let small: &[(&str, &[usize])] = &[("model.language_model.layers.0.linear_attn.A_log", &[32]), ("model.language_model.layers.0.mlp.gate_proj.weight", &[9216, 2560])];
        write(&dir.join("text_encoders/qwen3.5_4b.safetensors"), small);
        let moss: &[(&str, &[usize])] = &[("model.diffusion_model.video_embedder.weight", &[3072, 128]), ("model.diffusion_model.shared_block_modulation.weight", &[18432, 3072])];
        write(&dir.join("diffusion_models/moss_image_base.safetensors"), moss);
        write(&dir.join("diffusion_models/moss_image_sft.safetensors"), moss);
        write(&dir.join("vae/flux2-vae.safetensors"), &[("bn.running_mean", &[128]), ("decoder.conv_in.weight", &[512, 32, 3, 3])]);
        write(&dir.join("loras/moss_4step.safetensors"), &[("diffusion_model.layers.0.proj.q.lora_A.weight", &[64, 3072])]);
        let qwen21: &[(&str, &[usize])] = &[("model.diffusion_model.txt_in.text_norm.weight", &[4096]), ("model.diffusion_model.img_in.weight", &[4096, 64])];
        write(&dir.join("diffusion_models/qwen_image_2.1_bf16.safetensors"), qwen21);
        write(&dir.join("diffusion_models/qwen_image_2.1_turbo.safetensors"), qwen21);
        let eight: &[(&str, &[usize])] = &[("model.embed_tokens.weight", &[151936, 4096]), ("model.layers.0.self_attn.q_norm.weight", &[128])];
        write(&dir.join("text_encoders/qwen3vl_8b.safetensors"), eight);
        write(&dir.join("vae/qwen_image_2.1_vae.safetensors"), &[("decoder.conv1.weight", &[1152, 64, 1, 3, 3])]);
        write(&dir.join("loras/for_qwen_2.1.safetensors"), &[("transformer_blocks.0.attn.to_q.lora_A.weight", &[16, 4096])]);
        write(&dir.join("loras/for_qwen_1.safetensors"), &[("transformer_blocks.0.attn.to_q.lora_A.weight", &[16, 3072])]);
        let zimage: &[(&str, &[usize])] = &[("model.diffusion_model.cap_pad_token", &[1, 3840]), ("model.diffusion_model.cap_embedder.1.weight", &[3840, 2560])];
        write(&dir.join("diffusion_models/z_image_bf16.safetensors"), zimage);
        write(&dir.join("diffusion_models/z_image_turbo.safetensors"), zimage);
        write(&dir.join("vae/ae.safetensors"), &[("decoder.conv_in.weight", &[512, 16, 3, 3])]);
        write(&dir.join("vae/sd3_vae.safetensors"), &[("decoder.conv_in.weight", &[512, 16, 3, 3])]);
        write(&dir.join("loras/for_z.safetensors"), &[("diffusion_model.layers.3.attention.to_q.lora_A.weight", &[16, 3840])]);
        write(&dir.join("loras/for_lumina.safetensors"), &[("diffusion_model.layers.3.attention.to_q.lora_A.weight", &[16, 2304])]);
        for (name, w, text) in [("4b", 3072, 7680), ("base-4b", 3072, 7680), ("9b", 4096, 12288)] {
            let klein: &[(&str, &[usize])] = &[("double_stream_modulation_img.lin.weight", &[6 * w, w]), ("img_in.weight", &[w, 128]), ("txt_in.weight", &[w, text])];
            write(&dir.join(format!("diffusion_models/flux-2-klein-{name}.safetensors")), klein);
        }
        let dev: &[(&str, &[usize])] = &[("double_stream_modulation_img.lin.weight", &[36864, 6144]), ("guidance_in.in_layer.weight", &[6144, 256])];
        write(&dir.join("diffusion_models/flux2_dev.safetensors"), dev);
        write(&dir.join("text_encoders/qwen_3_8b.safetensors"), eight);
        let klein = |w: usize| [("diffusion_model.single_blocks.0.linear1.lora_A.weight", [16, w]), ("diffusion_model.single_blocks.0.linear1.lora_B.weight", [9 * w, 16])];
        for (name, w) in [("four", 3072), ("nine", 4096)] {
            write(&dir.join(format!("loras/klein_{name}.safetensors")), &klein(w).each_ref().map(|(n, s)| (*n, &s[..])));
        }
        write(&dir.join("vae/a_wan_2.1_vae.safetensors"), vae);
        write(&dir.join("vae/qwen_image_vae.safetensors"), vae);
        write(&dir.join("loras/watercolour.safetensors"), &[("lora_unet_blocks_0_attn_wq.lora_down.weight", &[16, 6144])]);
        write(&dir.join("loras/for_flux.safetensors"), &[("lora_unet_double_blocks_0_img_attn_qkv.lora_down.weight", &[16, 3072])]);
        std::fs::write(dir.join("vae/broken.safetensors"), "not a model").unwrap();

        let upscaler: &[(&str, &[usize])] = &[("blocks.0.attn.proj_qkv.vid.weight", &[9216, 3072]), ("vid_in.proj.weight", &[3072, 132])];
        write(&dir.join("SEEDVR2/seedvr2_ema_7b_sharp_fp16.safetensors"), upscaler);
        write(&dir.join("SEEDVR2/kandinsky.safetensors"), &[("visual_transformer_blocks.0.xattn_bias_table", &[26, 2560]), ("visual_transformer_blocks.49.feed_forward.in_layer.weight", &[10240, 2560])]);
        write(&dir.join("SEEDVR2/kandinsky_pruned.safetensors"), &[("visual_transformer_blocks.0.xattn_bias_table", &[26, 2560]), ("visual_transformer_blocks.49.feed_forward.in_layer.weight", &[5120, 2560])]);
        write(&dir.join("SEEDVR2/ema_vae_fp16.safetensors"), &[("decoder.up_blocks.0.upsamplers.0.upscale_conv.weight", &[4096, 512, 1, 1, 1])]);

        write(&dir.join("elsewhere/another_vl_encoder.safetensors"), qwen);

        let all = |own: &Path, picked: &BTreeMap<Part, PathBuf>| look(own, picked, &mut Known::default(), |_| true).unwrap();
        let names = |found: &Found, part| found.all(part).iter().map(|f| name(f)).collect::<Vec<_>>();
        let none = dir.join("nothing here");
        // Picking one of ComfyUI's folders, or one inside it, finds the rest.
        std::fs::create_dir_all(dir.join("diffusion_models/krea")).unwrap();
        for folder in ["", "diffusion_models"] {
            let found = all(&none, &BTreeMap::from([(Part::ImageModel, dir.join(folder))]));
            assert_eq!(names(&found, Part::ImageModel), ["krea2_Turbo_fp8", "a_raw"]);
            assert_eq!(names(&found, Part::TextEncoder).last().unwrap(), "qwen3vl_4b");
            assert_eq!(names(&found, Part::Decoder), ["qwen_image_vae", "a_wan_2.1_vae"]);
            assert_eq!(names(&found, Part::Lora), ["watercolour"]);
            assert_eq!(names(&found, Part::Writer), ["qwen3.5_4b"]);
            assert_eq!(names(&found, Part::MossText), ["qwen3.5_9b"]);
            assert_eq!(names(&found, Part::Moss), ["moss_image_sft", "moss_image_base"]);
            assert_eq!(names(&found, Part::MossDecoder), ["flux2-vae"]);
            assert_eq!(names(&found, Part::MossLora), ["moss_4step"]);
            assert_eq!(names(&found, Part::Qwen21), ["qwen_image_2.1_turbo", "qwen_image_2.1_bf16"]);
            assert_eq!(names(&found, Part::Qwen21Text), ["qwen3vl_8b"]);
            assert_eq!(names(&found, Part::Qwen21Decoder), ["qwen_image_2.1_vae"]);
            assert_eq!(names(&found, Part::Qwen21Lora), ["for_qwen_2.1"]);
            assert_eq!(names(&found, Part::ZImage), ["z_image_turbo", "z_image_bf16"]);
            assert_eq!(names(&found, Part::ZImageText), ["a_qwen3_4b"]);
            assert_eq!(names(&found, Part::ZImageDecoder), ["ae"]);
            assert_eq!(names(&found, Part::ZImageLora), ["for_z"]);
            assert_eq!(names(&found, Part::Klein4), ["flux-2-klein-4b", "flux-2-klein-base-4b"]);
            assert_eq!(names(&found, Part::Klein9), ["flux-2-klein-9b"]);
            assert_eq!(names(&found, Part::Klein9Text), ["qwen_3_8b"]);
            assert_eq!(names(&found, Part::Klein4Lora), ["klein_four"]);
            assert_eq!(names(&found, Part::Klein9Lora), ["klein_nine"]);
            assert!(is_sharp(&found.all(Part::Upscaler)[0]));
            assert_eq!(names(&found, Part::UpscalerVae), ["ema_vae_fp16"]);
            assert_eq!(names(&found, Part::Kandinsky), ["kandinsky"]);
        }
        // A folder picked for one kind fills only that list, and nothing else does.
        let picked = BTreeMap::from([(Part::ImageModel, dir.join("diffusion_models/krea")), (Part::TextEncoder, dir.join("elsewhere"))]);
        let found = all(&none, &picked);
        assert_eq!(names(&found, Part::TextEncoder), ["another_vl_encoder"]);
        assert!(names(&found, Part::ImageModel).is_empty());
        assert_eq!(names(&found, Part::Decoder).len(), 2);
        // The app's own folder always counts.
        assert_eq!(names(&all(&dir, &picked), Part::TextEncoder).len(), 2);
        assert!(all(&none, &BTreeMap::new()).all(Part::ImageModel).is_empty());

        // Each file is told about as it is found, and read only once.
        write(&dir.join("venv/lib/hidden.safetensors"), krea);
        let picked = BTreeMap::from([(Part::ImageModel, dir.clone())]);
        let (mut known, mut told, mut last) = (Known::default(), 0, Found::default());
        let first = look(&none, &picked, &mut known, |f| {
            told += 1;
            last = f.unwrap_or(std::mem::take(&mut last));
            true
        });
        assert_eq!(told, 40);
        assert_eq!(first.as_ref().unwrap().0, last.0);
        assert_eq!(names(&last, Part::ImageModel), ["krea2_Turbo_fp8", "a_raw"]);
        assert_eq!(known.files.len(), 39, "all but the broken one");
        for (_, _, kind) in known.files.values_mut() {
            *kind = None;
        }
        known = Known::read(&serde_json::to_string(&known).unwrap());
        assert!(look(&none, &picked, &mut known, |_| true).unwrap().0.is_empty(), "nothing is read again");
        assert!(Known::read("{\"a.safetensors\":[1,2,null]}").files.is_empty(), "from an older version");
        write(&dir.join("vae/qwen_image_vae.safetensors"), krea);
        assert_eq!(look(&none, &picked, &mut known, |_| true).unwrap().all(Part::ImageModel).len(), 1, "only what changed");
        assert!(look(&none, &picked, &mut known, |_| false).is_none());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn gguf_zimage_text_recognition() {
        let dir = std::env::temp_dir().join(format!("artmancer-gguf-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let qwen = dir.join("Qwen3-4B-Instruct-2507-Q4_K_M.gguf");
        let other = dir.join("unrelated-model.gguf");
        std::fs::write(&qwen, b"GGUF").unwrap();
        std::fs::write(&other, b"GGUF").unwrap();

        let mut known = Known::default();
        let found = look(&dir, &BTreeMap::new(), &mut known, |_| true).unwrap();
        assert_eq!(found.all(Part::ZImageText), &[qwen]);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn knows_loras_that_edit() {
        let pull = |name: &str| edits_with(Path::new(name));
        assert_eq!(pull("krea2_identity_edit_v1_2.safetensors"), Some(1));
        let files = ["ink", "krea2_general_edit_v2_r64", "krea2_identity_edit_v1_2", "krea2_identity_edit_v2_r128", "krea2_identity_edit_v2_r64"].map(PathBuf::from);
        assert_eq!(best_editor(&files, true), Some(&files[3]));
        assert_eq!(best_editor(&files, false), Some(&files[1]));
        assert_eq!(best_editor(&files[2..3], false), Some(&files[2]));
        assert_eq!(best_editor(&files[..1], true), None);
        assert_eq!(pull("krea2_identity_edit_v2_r128.safetensors"), Some(2));
        assert_eq!(pull("krea2-general-edit-v2.safetensors"), Some(4));
        assert_eq!(pull("krea2_style_reference.safetensors"), None);
        assert_eq!(pull("krea2_ostris_edit.safetensors"), None);
    }
}
