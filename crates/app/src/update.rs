//! A newer version from inside the app. Nothing here happens by itself: the app asks GitHub
//! only when somebody presses the button, and changes its files only after a second press.
//!
//! The zip arrives in `user/update`, is checked and unpacked there, and then takes the places
//! of the old files. Windows lets a running program be renamed, though not overwritten, so
//! the old files move to `user/update/before`, from where they can be taken back.

use std::fs::{self, File};
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{channel, Receiver, TryRecvError};
use std::time::Duration;

use download::{size_text, time_text, Download, Model, Phase, Release, RemoteFile};
use eframe::egui::{self, RichText};

use crate::app::App;
use crate::{downloads, store, theme};

const REPO: &str = "0velia/artmancer";
const PROGRAM: &str = "Artmancer.exe";

#[derive(Default)]
pub enum Update {
    /// Nobody has asked.
    #[default]
    Idle,
    Asking(Receiver<Result<Release, String>>),
    Newest,
    Offer(Release),
    Fetching(Release, Download),
    Installing(Release, Receiver<Result<(), String>>),
    /// Its files are in place, and run from the next start on.
    Ready(Release),
    Failed(String),
}

/// `0.27.1 test 2` as its numbers, and whether it is only a test version.
fn numbers(version: &str) -> Option<([u32; 3], bool)> {
    let (first, rest) = version.split_once([' ', '-']).unwrap_or((version, ""));
    let mut parts = first.split('.').map(|n| n.parse().ok());
    let all = [parts.next()??, parts.next()??, parts.next()??];
    parts.next().is_none().then_some((all, !rest.is_empty()))
}

/// A finished version is also newer than the test versions that led to it.
fn newer(theirs: &str, ours: &str) -> bool {
    match (numbers(theirs), numbers(ours)) {
        (Some((t, _)), Some((o, test))) => t > o || (t == o && test),
        _ => false,
    }
}

fn folder() -> PathBuf {
    store::home().join("user/update")
}

/// Whether the program lies in the folder that the app may write to. Otherwise, for example
/// under Program Files, people replace it themselves.
fn can_install() -> bool {
    let beside = std::env::current_exe().ok().and_then(|e| Some(e.parent()?.to_path_buf()));
    // The zip is for NVIDIA cards.
    cfg!(all(windows, feature = "cuda")) && beside.is_some_and(|b| b == store::home())
}

/// Takes the small zip where NVIDIA's libraries are already the right ones. `tools/pack.ps1`
/// writes their mark into this file.
fn smaller(mut r: Release, home: &Path) -> Release {
    const LIBRARIES: [&str; 4] = ["cudart64_12.dll", "curand64_10.dll", "cublas64_12.dll", "cublasLt64_12.dll"];
    let ours = fs::read_to_string(home.join("libraries.txt")).unwrap_or_default();
    let there = LIBRARIES.iter().all(|l| home.join(l).is_file());
    if let Some((mark, zip)) = r.small.take().filter(|s| there && ours.lines().next().map(str::trim) == Some(&s.0)) {
        store::log(&format!("update: the libraries stay ({mark})"));
        r.zip = Some(zip);
    }
    r
}

fn package(zip: &RemoteFile) -> Model {
    Model { repo: REPO.into(), commit: String::new(), files: vec![zip.clone()] }
}

/// Runs `work` on a thread of its own.
fn aside<T: Send + 'static>(ctx: &egui::Context, work: impl FnOnce() -> T + Send + 'static) -> Receiver<T> {
    let (tell, hear) = channel();
    let ctx = ctx.clone();
    std::thread::spawn(move || {
        let _ = tell.send(work());
        ctx.request_repaint();
    });
    hear
}

/// Where a file of the zip belongs in the app's folder. The zip holds one folder with everything
/// in it. What people keep in theirs is never touched, whatever a zip says.
fn place(name: &Path) -> Option<PathBuf> {
    let mut parts = name.components();
    parts.next()?;
    let rest = parts.as_path();
    let first = rest.components().next()?.as_os_str().to_string_lossy().to_lowercase();
    (!["user", "output", "models"].contains(&first.as_str())).then(|| rest.to_path_buf())
}

/// Unpacks the zip into `to`, and says which files it held.
fn unpack(zip: &Path, to: &Path) -> Result<Vec<PathBuf>, String> {
    let bad = |e: String| format!("The new version can't be unpacked: {e}");
    let mut zip = zip::ZipArchive::new(File::open(zip).map_err(|e| bad(e.to_string()))?).map_err(|e| bad(e.to_string()))?;
    let mut files = Vec::new();
    for i in 0..zip.len() {
        let mut f = zip.by_index(i).map_err(|e| bad(e.to_string()))?;
        // `enclosed_name` refuses names that lead out of the folder.
        let name = f.enclosed_name().ok_or_else(|| bad("it holds a file with a strange name".into()))?;
        let Some(place) = place(&name).filter(|_| f.is_file()) else { continue };
        let new = to.join(&place);
        fs::create_dir_all(new.parent().expect("inside a folder")).map_err(|e| bad(e.to_string()))?;
        let mut out = File::create(&new).map_err(|e| bad(e.to_string()))?;
        io::copy(&mut f, &mut out).and_then(|_| out.sync_all()).map_err(|e| bad(e.to_string()))?;
        files.push(place);
    }
    if !files.iter().any(|f| f == Path::new(PROGRAM)) {
        return Err(bad(format!("there is no {PROGRAM} in it")));
    }
    Ok(files)
}

fn same(a: &Path, b: &Path) -> io::Result<bool> {
    if fs::metadata(a)?.len() != fs::metadata(b)?.len() {
        return Ok(false);
    }
    let (mut a, mut b) = (io::BufReader::with_capacity(1 << 20, File::open(a)?), io::BufReader::with_capacity(1 << 20, File::open(b)?));
    let (mut x, mut y) = (vec![0; 1 << 16], vec![0; 1 << 16]);
    loop {
        let n = a.read(&mut x)?;
        if n == 0 {
            return Ok(true);
        }
        b.read_exact(&mut y[..n])?;
        if x[..n] != y[..n] {
            return Ok(false);
        }
    }
}

/// Moves the new files into the app's folder and the old ones into `before`. All of them or
/// none: when one can't be moved, the others go back.
fn swap(files: &[PathBuf], new: &Path, home: &Path, before: &Path) -> io::Result<()> {
    let mut moved: Vec<(&PathBuf, bool)> = Vec::new();
    let mut one = |f| -> io::Result<()> {
        let (from, to, old) = (new.join(f), home.join(f), before.join(f));
        let there = to.exists();
        // NVIDIA's libraries, mostly: large, and the same for years.
        if there && same(&from, &to)? {
            return Ok(());
        }
        for path in [&to, &old] {
            fs::create_dir_all(path.parent().expect("inside a folder"))?;
        }
        if there {
            fs::rename(&to, &old)?;
        }
        if let Err(e) = fs::rename(&from, &to) {
            if there {
                fs::rename(&old, &to)?;
            }
            return Err(e);
        }
        moved.push((f, there));
        Ok(())
    };
    let end = files.iter().try_for_each(&mut one);
    if end.is_err() {
        for (f, there) in moved.into_iter().rev() {
            let _ = fs::rename(home.join(f), new.join(f));
            if there {
                let _ = fs::rename(before.join(f), home.join(f));
            }
        }
    }
    end
}

/// Everything after the download. `dir` is the update's own folder.
fn install(zip: &Path, home: &Path, dir: &Path) -> Result<(), String> {
    let (new, before) = (dir.join("new"), dir.join("before"));
    for old in [&new, &before] {
        if old.exists() {
            fs::remove_dir_all(old).map_err(|e| format!("{} can't be cleared: {e}", old.display()))?;
        }
    }
    let files = unpack(zip, &new)?;
    swap(&files, &new, home, &before).map_err(|e| format!("The new files can't take their places: {e}. The old version is still there."))?;
    let _ = fs::remove_dir_all(&new);
    let _ = fs::remove_file(zip);
    Ok(())
}

impl Update {
    #[cfg(debug_assertions)]
    pub fn demo(&mut self, mode: &str) {
        let zip = RemoteFile { path: "artmancer-0.99.0-windows.zip".into(), size: 681_551_797, sha256: "0".repeat(64), elsewhere: None, url: None };
        let r = Release { version: "0.99.0".into(), page: format!("https://github.com/{REPO}/releases"), zip: Some(zip), small: None };
        *self = match mode {
            "updated" => Self::Ready(r),
            "updating" => Self::Installing(r, channel().1),
            _ => Self::Offer(r),
        };
    }
}

impl App {
    /// Call it in every frame: takes the next step when one has ended.
    pub fn tend_update(&mut self, ctx: &egui::Context) {
        let next = match &self.update {
            Update::Asking(answer) => match answer.try_recv() {
                Ok(Ok(r)) if newer(&r.version, store::VERSION) => Update::Offer(smaller(r, store::home())),
                Ok(Ok(_)) => Update::Newest,
                Ok(Err(e)) => Update::Failed(e),
                Err(_) => return,
            },
            Update::Fetching(r, d) => match d.progress().phase {
                Phase::Done => {
                    let zip = folder().join(&r.zip.as_ref().expect("it was fetched").path);
                    Update::Installing(r.clone(), aside(ctx, move || install(&zip, store::home(), &folder())))
                }
                // What has arrived stays, and the next press goes on from there.
                Phase::Paused | Phase::Cancelled => Update::Offer(r.clone()),
                Phase::Failed(e) => Update::Failed(e),
                _ => return ctx.request_repaint_after(Duration::from_millis(250)),
            },
            Update::Installing(r, end) => match end.try_recv() {
                Ok(Ok(())) => Update::Ready(r.clone()),
                Ok(Err(e)) => Update::Failed(e),
                Err(TryRecvError::Disconnected) if !cfg!(debug_assertions) => Update::Failed("The update stopped halfway.".into()),
                Err(_) => return,
            },
            _ => return,
        };
        match &next {
            Update::Failed(e) => store::log(&format!("update: {e}")),
            Update::Ready(r) => store::log(&format!("update: {} is in place", r.version)),
            _ => {}
        }
        self.update = next;
    }

    /// Beside the version in Settings.
    pub fn update_button(&mut self, ui: &mut egui::Ui) {
        let idle = matches!(self.update, Update::Idle | Update::Newest | Update::Failed(_));
        if idle && ui.button("Check for updates").on_hover_text("Asks GitHub. The app never does that by itself").clicked() {
            self.update = Update::Asking(aside(ui.ctx(), || download::latest_release(REPO)));
        }
    }

    /// Below it, what came of that.
    pub fn update_line(&mut self, ui: &mut egui::Ui, working: bool) {
        let yellow = |text: &str| egui::Button::new(RichText::new(text).color(theme::INK)).fill(theme::YELLOW);
        let mut next = None;
        let mut begin = false;
        match &self.update {
            Update::Idle => return,
            Update::Asking(_) => drop(ui.label(theme::muted("Asking GitHub…"))),
            Update::Newest => drop(ui.label("You have the newest version.")),
            Update::Failed(e) => drop(ui.label(RichText::new(e).color(theme::WARN))),
            Update::Offer(r) => {
                ui.horizontal(|ui| {
                    ui.label(format!("Artmancer {} is out.", r.version));
                    ui.hyperlink_to(RichText::new("What's new").color(theme::YELLOW), &r.page);
                    match &r.zip {
                        Some(zip) if can_install() || cfg!(debug_assertions) => {
                            let left = package(zip).status(&folder()).to_fetch;
                            let name = if left < zip.size { "Continue".into() } else { format!("Update, {}", size_text(zip.size)) };
                            if ui.add(yellow(&name)).clicked() {
                                store::log(&format!("update: fetching {}", r.version));
                                next = Some(Update::Fetching(r.clone(), Download::start(&package(zip), folder())));
                            }
                        }
                        _ => drop(ui.label(theme::muted("Get it from there, and unzip it over this one."))),
                    }
                });
                ui.label(theme::muted("Your images, models and settings stay as they are."));
            }
            Update::Fetching(r, d) => {
                let p = d.progress();
                ui.horizontal(|ui| {
                    let left = p.seconds_left().map_or(String::new(), |s| format!(", {}", time_text(s)));
                    ui.label(format!("Fetching {}: {} of {}{left}", r.version, size_text(p.done), size_text(p.total)));
                    if ui.add_enabled(!d.stopping(), egui::Button::new("Pause")).on_hover_text("Keeps what has arrived").clicked() {
                        d.pause();
                    }
                });
                downloads::bar(ui, p.done as f32 / p.total.max(1) as f32);
            }
            Update::Installing(r, _) => drop(ui.label(format!("Putting {} in place…", r.version))),
            Update::Ready(r) => {
                ui.horizontal(|ui| {
                    ui.label(format!("Artmancer {} is in place.", r.version));
                    begin = ui.add_enabled(!working, yellow("Start it now")).on_disabled_hover_text("After this image").clicked();
                });
                ui.label(theme::muted("The old one is kept in user\\update\\before, in case you want it back."));
            }
        }
        if begin {
            self.save_settings();
            match std::process::Command::new(store::home().join(PROGRAM)).current_dir(store::home()).spawn() {
                Ok(_) => ui.ctx().send_viewport_cmd(egui::ViewportCommand::Close),
                Err(e) => next = Some(Update::Failed(format!("It can't be started: {e}. Close Artmancer and start it again."))),
            }
        }
        if let Some(next) = next {
            self.update = next;
        }
        ui.add_space(6.0);
    }
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use super::*;

    #[test]
    fn knows_what_is_newer() {
        assert!(newer("0.28.0", "0.27.9") && newer("0.27.10", "0.27.9") && newer("1.0.0", "0.99.0"));
        assert!(newer("0.27.1", "0.27.1 test 2"));
        assert!(!newer("0.27.1", "0.27.1") && !newer("0.27.0", "0.27.1 test 1") && !newer("next", "0.27.1"));
    }

    #[test]
    fn takes_the_small_zip_only_with_the_right_libraries() {
        let (home, _) = old_home("small");
        let file = |name: &str| RemoteFile { path: name.into(), size: 1, sha256: String::new(), elsewhere: None, url: None };
        let r = Release { version: "1.0.0".into(), page: String::new(), zip: Some(file("large")), small: Some(("1a2b".into(), file("small"))) };
        let taken = || smaller(r.clone(), &home).zip.unwrap().path;
        fs::write(home.join("libraries.txt"), "1a2b\r\nmore").unwrap();
        assert_eq!(taken(), "large");
        for l in ["cudart64_12.dll", "curand64_10.dll", "cublas64_12.dll", "cublasLt64_12.dll"] {
            fs::write(home.join(l), "x").unwrap();
        }
        assert_eq!(taken(), "small");
        fs::write(home.join("libraries.txt"), "ffff").unwrap();
        assert_eq!(taken(), "large");
        fs::remove_dir_all(home).unwrap();
    }

    fn zip_with(path: &Path, files: &[(&str, &str)]) {
        let mut z = zip::ZipWriter::new(File::create(path).unwrap());
        for (name, text) in files {
            z.start_file(*name, zip::write::SimpleFileOptions::default()).unwrap();
            z.write_all(text.as_bytes()).unwrap();
        }
        z.finish().unwrap();
    }

    /// A folder as people have it, with version "old" in it, and the update's folder.
    fn old_home(name: &str) -> (PathBuf, PathBuf) {
        let home = std::env::temp_dir().join(format!("artmancer-update-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&home);
        for (f, text) in [("Artmancer.exe", "old"), ("cublas.dll", "same"), ("models/mine.txt", "mine"), ("user/settings/settings.json", "mine")] {
            fs::create_dir_all(home.join(f).parent().unwrap()).unwrap();
            fs::write(home.join(f), text).unwrap();
        }
        let dir = home.join("user/update");
        fs::create_dir_all(&dir).unwrap();
        (home, dir)
    }

    #[test]
    fn puts_the_new_files_in_place_and_leaves_the_rest() {
        let (home, dir) = old_home("good");
        let read = |f: &str| fs::read_to_string(home.join(f)).ok();
        let zip = dir.join("a.zip");
        zip_with(&zip, &[("A/Artmancer.exe", "new"), ("A/cublas.dll", "same"), ("A/licences/x.txt", "x"), ("A/models/mine.txt", "theirs"), ("A/User/settings/settings.json", "theirs")]);
        install(&zip, &home, &dir).unwrap();
        assert_eq!(read("Artmancer.exe").as_deref(), Some("new"));
        assert_eq!(read("licences/x.txt").as_deref(), Some("x"));
        assert_eq!((read("models/mine.txt").as_deref(), read("user/settings/settings.json").as_deref()), (Some("mine"), Some("mine")));
        // Only what changed is kept.
        assert_eq!(read("user/update/before/Artmancer.exe").as_deref(), Some("old"));
        assert_eq!(read("user/update/before/cublas.dll"), None);
        assert!(!zip.exists() && !dir.join("new").exists());
        fs::remove_dir_all(home).unwrap();
    }

    #[test]
    fn a_bad_zip_changes_nothing() {
        let (home, dir) = old_home("bad");
        let zip = dir.join("a.zip");
        for files in [&[("A/readme.txt", "no program")][..], &[("A/Artmancer.exe", "new"), ("../../out.txt", "out")][..]] {
            zip_with(&zip, files);
            assert!(install(&zip, &home, &dir).is_err());
            assert_eq!(fs::read_to_string(home.join("Artmancer.exe")).unwrap(), "old");
        }
        fs::remove_dir_all(home).unwrap();
    }

    #[test]
    fn goes_back_when_a_file_cannot_be_moved() {
        let (home, dir) = old_home("back");
        let zip = dir.join("a.zip");
        // The second file belongs in a folder, but there is a file with the folder's name.
        fs::write(home.join("notes"), "mine").unwrap();
        zip_with(&zip, &[("A/Artmancer.exe", "new"), ("A/notes/x.txt", "x")]);
        assert!(install(&zip, &home, &dir).is_err());
        assert_eq!(fs::read_to_string(home.join("Artmancer.exe")).unwrap(), "old");
        assert_eq!(fs::read_to_string(home.join("notes")).unwrap(), "mine");
        fs::remove_dir_all(home).unwrap();
    }
}
