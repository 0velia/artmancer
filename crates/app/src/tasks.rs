//! What the model is told when it writes a prompt: the app's own texts, and the user's,
//! each in a text file of its own.

use std::path::{Path, PathBuf};

/// Those that come with the app, beside its usual one. The line is for the list.
pub const BUILT_IN: [(&str, &str, &str); 2] = [
    ("Only the pose", "from the reference image", krea2::write::TASK_POSE),
    ("Only the background", "from the reference image", krea2::write::TASK_PLACE),
];

pub struct Own {
    pub name: String,
    pub text: String,
    /// Under which name it is on the disk.
    saved: Option<String>,
    changed: bool,
}

#[derive(Default)]
pub struct Tasks {
    folder: PathBuf,
    pub own: Vec<Own>,
}

impl Tasks {
    pub fn load(folder: PathBuf) -> Self {
        let files = std::fs::read_dir(&folder).into_iter().flatten().flatten().map(|f| f.path());
        let mut own: Vec<Own> = files
            .filter(|f| f.extension().is_some_and(|e| e.eq_ignore_ascii_case("txt")))
            .filter_map(|f| {
                let name = f.file_stem()?.to_str()?.to_string();
                Some(Own { text: std::fs::read_to_string(&f).ok()?, saved: Some(name.clone()), name, changed: false })
            })
            .collect();
        own.sort_by_key(|o| o.name.to_lowercase());
        Tasks { folder, own }
    }

    /// `None` for the usual one, also when the file is gone.
    pub fn text(&self, name: &str) -> Option<&str> {
        let built_in = BUILT_IN.iter().find(|b| b.0 == name).map(|b| b.2);
        built_in.or_else(|| self.own.iter().find(|o| o.name == name).map(|o| o.text.as_str())).filter(|t| !t.trim().is_empty())
    }

    /// A new one with this text. Returns its name.
    pub fn add(&mut self, name: &str, text: &str) -> String {
        let name = self.free(name, None);
        self.own.push(Own { name: name.clone(), text: text.into(), saved: None, changed: true });
        name
    }

    pub fn write(&mut self, i: usize, text: String) {
        (self.own[i].text, self.own[i].changed) = (text, true);
    }

    /// Returns the name it really got.
    pub fn rename(&mut self, i: usize, name: &str) -> String {
        let name = self.free(name, Some(i));
        self.own[i].changed |= name != self.own[i].name;
        self.own[i].name = name.clone();
        name
    }

    /// Writes what has changed.
    pub fn save(&mut self) -> Result<(), String> {
        for o in self.own.iter_mut().filter(|o| o.changed) {
            let file = |name: &str| self.folder.join(format!("{name}.txt"));
            let saved = std::fs::create_dir_all(&self.folder).and_then(|_| match &o.saved {
                Some(old) if *old != o.name => std::fs::rename(file(old), file(&o.name)),
                _ => Ok(()),
            });
            saved.and_then(|_| std::fs::write(file(&o.name), &o.text)).map_err(|e| format!("\"{}\" could not be saved: {e}", o.name))?;
            (o.saved, o.changed) = (Some(o.name.clone()), false);
        }
        Ok(())
    }

    /// To the recycle bin.
    pub fn throw_away(&mut self, i: usize) -> Result<(), String> {
        if let Some(name) = &self.own[i].saved {
            trash::delete(self.folder.join(format!("{name}.txt"))).map_err(|e| format!("\"{name}\" could not be moved to the Recycle Bin: {e}"))?;
        }
        self.own.remove(i);
        Ok(())
    }

    /// The name as a file can have it, with a number if there is one already.
    fn free(&self, name: &str, but: Option<usize>) -> String {
        let kept: String = name.chars().filter(|c| !c.is_control() && !r#"<>:"/\|?*"#.contains(*c)).take(60).collect();
        let kept = match kept.trim().trim_end_matches('.').trim() {
            "" => "My instructions",
            k => k,
        };
        // Windows takes "Pose" and "pose" for the same file.
        let same = |a: &str, b: &str| a.to_lowercase() == b.to_lowercase();
        let taken = |n: &str| BUILT_IN.iter().any(|b| same(b.0, n)) || self.own.iter().enumerate().any(|(i, o)| Some(i) != but && same(&o.name, n));
        std::iter::once(kept.to_string()).chain((2..).map(|n| format!("{kept} {n}"))).find(|n| !taken(n)).expect("numbers do not end")
    }
}

/// Up to 0.15.0 there was one text, in the settings.
pub fn from_before(tasks: &mut Tasks, text: &str) -> Option<String> {
    (!text.trim().is_empty()).then(|| tasks.add("My instructions", text))
}

pub fn folder(home: &Path) -> PathBuf {
    home.join("user/prompts")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_each_in_a_file() {
        let dir = std::env::temp_dir().join(format!("artmancer-tasks-{}", std::process::id()));
        let mut t = Tasks::load(dir.clone());
        assert!(t.own.is_empty() && t.text("Only the pose").is_some());
        assert_eq!(from_before(&mut t, " "), None);
        assert_eq!(from_before(&mut t, "Mine.").unwrap(), "My instructions");
        assert_eq!(t.add("only the POSE", "Pose."), "only the POSE 2");
        assert_eq!(t.rename(1, "a/b: c?."), "ab c");
        assert_eq!(t.rename(1, "my instructions"), "my instructions 2");
        t.save().unwrap();
        assert_eq!(t.rename(1, "Hands"), "Hands");
        t.write(1, "Hands only.".into());
        t.save().unwrap();
        let again = Tasks::load(dir.clone());
        assert_eq!(again.own.iter().map(|o| o.name.as_str()).collect::<Vec<_>>(), ["Hands", "My instructions"]);
        assert_eq!((again.text("Hands"), again.text("gone")), (Some("Hands only."), None));
        std::fs::remove_dir_all(dir).unwrap();
    }
}
