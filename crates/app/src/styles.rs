//! Looks to pick from, each with an example. The app's own are the Prompt Presets of
//! ComfyUI-Pixaroma (MIT), written by `tools/styles.py`. Krea's public moodboards can come
//! from a folder of the user: the app must not hand out their images.

use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::LazyLock;
use std::time::{Duration, Instant};

use eframe::egui::{ColorImage, Context, TextureHandle, TextureOptions};
use serde::Deserialize;

static PICTURES: &[u8] = include_bytes!("../assets/styles.bin");
static OWN: LazyLock<Own> = LazyLock::new(|| serde_json::from_str(include_str!("../assets/styles.json")).expect("checked by a test"));

/// Where the moodboards can be had.
pub const MOODBOARDS_PAGE: &str = "https://github.com/ANe5s/ComfyUI-Krea-Moodboards-Local";
const MOODBOARDS_FILE: &str = "krea_moodboards_slim.json";

#[derive(Deserialize)]
struct Own {
    groups: Vec<String>,
    styles: Vec<Style>,
}

#[derive(Deserialize)]
pub struct Style {
    pub id: String,
    pub name: String,
    /// Its place in `Library::groups`.
    group: usize,
    /// One of Pixaroma's own favourites.
    pick: bool,
    /// The prompt, with `{subject}` where the user's words go.
    text: String,
    picture: Example,
    /// More to find it by.
    #[serde(default)]
    words: String,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Example {
    /// Where it starts in `PICTURES`, and how long it is.
    Own(usize, usize),
    File(PathBuf),
}

impl Style {
    /// The whole prompt for a subject in the user's words.
    pub fn prompt(&self, words: &str) -> String {
        let words = words.trim().trim_end_matches(['.', ',', ';', ' ', '\n']);
        // Without any, a reference picture says what to show.
        self.text.replacen("{subject}", if words.is_empty() { "the same subject" } else { words }, 1)
    }

    /// The words that make the look: what comes before the subject, or after it if it is
    /// first, as with the moodboards.
    pub fn look(&self) -> &str {
        let (before, after) = self.text.split_once("{subject}").unwrap_or_default();
        let before = before.trim_end();
        if before.is_empty() {
            return after.trim_start_matches(['.', ' ']);
        }
        before.strip_suffix("showing").unwrap_or(before).trim_end_matches([',', ' ', ':'])
    }

    fn picture(&self) -> Option<ColorImage> {
        let read = |bytes: &[u8]| image::load_from_memory_with_format(bytes, image::ImageFormat::WebP);
        let img = match &self.picture {
            Example::Own(at, long) => read(&PICTURES[*at..at + long]),
            Example::File(f) => read(&std::fs::read(f).ok()?),
        };
        let img = img.ok()?.into_rgb8();
        Some(ColorImage::from_rgb([img.width() as usize, img.height() as usize], img.as_raw()))
    }

    /// Grey when its file is gone.
    pub fn texture(&self, ctx: &Context) -> TextureHandle {
        let picture = self.picture().unwrap_or_else(|| ColorImage::filled([1, 1], crate::theme::RAISED));
        ctx.load_texture(&self.id, picture, TextureOptions::LINEAR)
    }
}

/// The kinds of moodboards, with words that tell them. The first that fits counts.
const KINDS: [(&str, &[&str]); 7] = [
    ("anime", &["anime", "manga", "kawaii", "chibi"]),
    ("3D", &["3d", "voxel", "isometric", "clay", "cgi", "render"]),
    ("photo", &["photo", "documentary", "35mm", "snapshot", "camera"]),
    ("cinema", &["cinematic", "film", "noir"]),
    ("illustration", &["illustrat", "watercolor", "drawing", "sketch", "storybook", "ink", "painting", "painterly"]),
    ("graphic design", &["graphic", "poster", "typograph", "halftone", "comic", "vector"]),
    ("other", &[""]),
];

#[derive(Deserialize)]
struct Moodboards {
    moodboards: Vec<Moodboard>,
}

#[derive(Deserialize)]
struct Moodboard {
    uuid: String,
    title: String,
    #[serde(default)]
    keywords: Vec<String>,
    qwen_guidance: Guidance,
}

#[derive(Deserialize)]
struct Guidance {
    prompt_guidance: String,
}

/// The folder itself, or the right one inside it: whoever unpacks a zip gets some more
/// folders around it.
fn moodboards_in(folder: &Path) -> Option<PathBuf> {
    let inside = |f: &Path| std::fs::read_dir(f).into_iter().flatten().flatten().map(|f| f.path()).filter(|f| f.is_dir()).collect::<Vec<_>>();
    let mut level = vec![folder.to_path_buf()];
    for _ in 0..4 {
        if let Some(f) = level.iter().find(|f| f.join(MOODBOARDS_FILE).is_file()) {
            return Some(f.clone());
        }
        level = level.iter().flat_map(|f| inside(f)).take(2000).collect();
    }
    None
}

/// Every style there is.
pub struct Library {
    pub groups: Vec<String>,
    /// They stay for as long as the program runs.
    pub styles: Vec<&'static Style>,
    pub moodboards: usize,
}

impl Library {
    /// The app's own, and the moodboards in this folder.
    pub fn new(folder: Option<&Path>) -> (Self, Result<(), String>) {
        let mut all = Self { groups: OWN.groups.clone(), styles: OWN.styles.iter().collect(), moodboards: 0 };
        let done = folder.map_or(Ok(()), |f| all.add_moodboards(f));
        (all, done)
    }

    fn add_moodboards(&mut self, folder: &Path) -> Result<(), String> {
        let home = moodboards_in(folder).ok_or("There are no Krea moodboards in this folder.")?;
        let text = std::fs::read(home.join(MOODBOARDS_FILE)).map_err(|e| format!("The moodboards could not be read: {e}"))?;
        let mut boards = serde_json::from_slice::<Moodboards>(&text).map_err(|e| format!("The moodboards could not be read: {e}"))?.moodboards;
        boards.sort_by_cached_key(|b| b.title.to_lowercase());
        let first = self.groups.len();
        self.groups.extend(KINDS.map(|(name, _)| format!("Moodboards: {name}")));
        self.moodboards = boards.len();
        let new: Vec<Style> = boards
            .into_iter()
            .map(|b| {
                let words = b.keywords.join(" ");
                let about = format!("{} {words}", b.title).to_lowercase();
                let kind = KINDS.iter().position(|(_, signs)| signs.iter().any(|s| about.contains(s))).unwrap_or(KINDS.len() - 1);
                Style {
                    picture: Example::File(home.join("thumb_cache").join(format!("{}-256.webp", b.uuid))),
                    id: format!("moodboard-{}", b.uuid),
                    group: first + kind,
                    pick: false,
                    text: format!("{{subject}}. Visual style, {}: {}", b.title, b.qwen_guidance.prompt_guidance.trim()),
                    name: b.title,
                    words,
                }
            })
            .collect();
        self.styles.extend(new.leak().iter());
        Ok(())
    }

    pub fn called(&self, id: &str) -> Option<&'static Style> {
        self.styles.iter().find(|s| s.id == id).copied()
    }

    pub fn shelves(&self) -> Vec<Shelf> {
        let own = OWN.groups.len();
        let mut all = vec![Shelf::All, Shelf::Favourites, Shelf::Picks];
        if self.moodboards > 0 {
            all.push(Shelf::Moodboards);
            all.extend((own..self.groups.len()).map(Shelf::Group));
        }
        all.extend((0..own).map(Shelf::Group));
        all
    }

    pub fn name(&self, shelf: Shelf) -> &str {
        match shelf {
            Shelf::All => "All",
            Shelf::Favourites => "Your favourites",
            Shelf::Picks => "Pixaroma's picks",
            Shelf::Moodboards => "Krea moodboards",
            Shelf::Group(i) => &self.groups[i],
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
pub enum Shelf {
    All,
    Favourites,
    Picks,
    Moodboards,
    Group(usize),
}

/// The open panel, with the examples that are on the screen.
pub struct Picker {
    pub shelf: Shelf,
    pub search: String,
    pictures: HashMap<&'static str, TextureHandle>,
    /// The time spent on reading them during this frame.
    spent: Duration,
}

impl Picker {
    pub fn new(shelf: Shelf) -> Self {
        Self { shelf, search: String::new(), pictures: HashMap::new(), spent: Duration::ZERO }
    }

    /// The ones to show. A search goes through all of them, names first.
    pub fn matching(&self, library: &Library, favourites: &BTreeSet<String>) -> Vec<&'static Style> {
        let words: Vec<_> = self.search.split_whitespace().map(str::to_lowercase).collect();
        let all = library.styles.iter().copied();
        if words.is_empty() {
            let on = |s: &Style| match self.shelf {
                Shelf::All => true,
                Shelf::Favourites => favourites.contains(&s.id),
                Shelf::Picks => s.pick,
                Shelf::Moodboards => s.group >= OWN.groups.len(),
                Shelf::Group(g) => s.group == g,
            };
            return all.filter(|s| on(s)).collect();
        }
        let has = |text: &str| {
            let text = text.to_lowercase();
            words.iter().all(|w| text.contains(w))
        };
        let (mut first, mut later) = (Vec::new(), Vec::new());
        for s in all {
            if has(&s.name) {
                first.push(s);
            } else if has(&format!("{} {} {} {}", s.name, library.groups[s.group], s.words, s.text)) {
                later.push(s);
            }
        }
        first.extend(later);
        first
    }

    /// `None` until a later frame when many are new, so that scrolling stays smooth.
    pub fn picture(&mut self, ctx: &Context, style: &'static Style) -> Option<&TextureHandle> {
        const MOST: Duration = Duration::from_millis(10);
        if !self.pictures.contains_key(style.id.as_str()) {
            if self.spent >= MOST {
                ctx.request_repaint();
                return None;
            }
            let start = Instant::now();
            self.pictures.insert(&style.id, style.texture(ctx));
            self.spent += start.elapsed();
        }
        self.pictures.get(style.id.as_str())
    }

    /// The panel is closed. It opens at the same place again, but the models need the
    /// graphics card, so the examples go.
    pub fn rest(&mut self) {
        self.pictures.clear();
    }

    /// Forgets the ones that are far away, for the same reason.
    pub fn tidy(&mut self, shown: &[&'static Style]) {
        const MOST: usize = 150;
        self.spent = Duration::ZERO;
        if self.pictures.len() > MOST {
            self.pictures.retain(|id, _| shown.iter().any(|s| s.id == **id));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_style_is_whole() {
        let mut ids = BTreeSet::new();
        for s in &OWN.styles {
            assert!(ids.insert(&s.id), "{} is there twice", s.id);
            assert_eq!(s.text.matches("{subject}").count(), 1, "{}", s.id);
            assert!(s.group < OWN.groups.len());
            // Reading all of the pixels takes long without optimisation: only the headers.
            let Example::Own(at, long) = s.picture else { panic!("{} has no picture", s.id) };
            let size = image::ImageReader::with_format(std::io::Cursor::new(&PICTURES[at..at + long]), image::ImageFormat::WebP).into_dimensions();
            assert_eq!(size.unwrap(), (256, 256), "{}", s.id);
        }
        assert!(ids.len() > 1000);
        assert_eq!(OWN.styles[0].picture().unwrap().resolution(), [256, 256]);
    }

    #[test]
    fn a_style_takes_the_users_words() {
        let (all, _) = Library::new(None);
        let s = all.called("watercolor").unwrap();
        let text = s.prompt(" a cat on a roof. ");
        assert!(text.starts_with("A loose watercolor painting, "), "{text}");
        assert!(text.contains(", showing a cat on a roof. The "), "{text}");
        assert_eq!(s.look(), "A loose watercolor painting, soft bleeding edges, visible paper texture, paint splashes");
        assert!(OWN.styles.iter().all(|s| s.look().len() > 10 && s.prompt("x").contains(s.look())));
        assert!(s.prompt("").contains("showing the same subject."));
        assert!(all.called("no such style").is_none());
    }

    #[test]
    fn finds_by_name_first() {
        let (all, _) = Library::new(None);
        let none = BTreeSet::new();
        let mut p = Picker::new(Shelf::All);
        assert_eq!(p.matching(&all, &none).len(), OWN.styles.len());
        p.search = "WaterColor".into();
        let found = p.matching(&all, &none);
        assert!(found[0].name.contains("Watercolor") && found.len() > 3);
        p = Picker::new(Shelf::Favourites);
        assert_eq!(p.matching(&all, &BTreeSet::from(["watercolor".to_string()])).len(), 1);
        assert!(all.shelves().into_iter().filter(|s| *s != Shelf::Favourites).all(|s| !Picker::new(s).matching(&all, &none).is_empty()));
    }

    #[test]
    fn reads_moodboards_from_a_folder() {
        let dir = std::env::temp_dir().join(format!("moodboards-{}", std::process::id()));
        let data = dir.join("Moodboards-main/data");
        std::fs::create_dir_all(data.join("thumb_cache")).unwrap();
        assert!(Library::new(Some(&dir)).1.is_err());
        let board = |id: &str, title: &str, word: &str| format!(r#"{{"uuid": "{id}", "title": "{title}", "url": "x", "keywords": ["{word}"], "qwen_guidance": {{"prompt_guidance": "Palette: grey.", "other": 1}}}}"#);
        let text = format!(r#"{{"version": 1, "moodboards": [{}, {}]}}"#, board("b", "Worn Lace", "bone"), board("a", "Ink Moths", "sketch"));
        std::fs::write(data.join(MOODBOARDS_FILE), text).unwrap();
        let (all, done) = Library::new(Some(&dir));
        done.unwrap();
        assert_eq!((all.moodboards, all.styles.len()), (2, OWN.styles.len() + 2));
        let found = Picker::new(Shelf::Moodboards).matching(&all, &BTreeSet::new());
        assert_eq!(found.iter().map(|s| (s.name.as_str(), all.groups[s.group].as_str())).collect::<Vec<_>>(), [("Ink Moths", "Moodboards: illustration"), ("Worn Lace", "Moodboards: other")]);
        assert_eq!(all.called("moodboard-b").unwrap().look(), "Visual style, Worn Lace: Palette: grey.");
        assert_eq!(all.called("moodboard-b").unwrap().prompt("a {subject} cat."), "a {subject} cat. Visual style, Worn Lace: Palette: grey.");
        let mut p = Picker::new(Shelf::All);
        p.search = "bone lace".into();
        assert_eq!(p.matching(&all, &BTreeSet::new())[0].id, "moodboard-b");
        assert!(all.called("moodboard-a").unwrap().picture().is_none());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
