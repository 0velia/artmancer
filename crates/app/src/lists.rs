//! Lists of words, from which a prompt takes another one for each image: `{red|blue}` picks
//! one of these, and `__animals__` a line of that list. Some come with the app, the others
//! are text files of the user with one entry in a line, as people have them for ComfyUI.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::LazyLock;

/// Lists may name other lists, but not for ever.
const DEEPEST: usize = 8;

static BUILT_IN: LazyLock<Vec<(&str, Vec<&str>)>> = LazyLock::new(|| {
    let mut all: Vec<(&str, Vec<&str>)> = Vec::new();
    for line in include_str!("../assets/lists.txt").lines().map(str::trim).filter(|l| !l.is_empty()) {
        match line.strip_prefix('[').and_then(|l| l.strip_suffix(']')) {
            Some(name) => all.push((name, Vec::new())),
            None => all.last_mut().expect("starts with a name").1.push(line),
        }
    }
    all
});

/// One of the user's own.
#[derive(Clone, PartialEq)]
pub struct Own {
    /// Below the folder, with `/` between.
    pub name: String,
    pub text: String,
}

#[derive(Default)]
pub struct Lists {
    pub folder: PathBuf,
    pub own: Vec<Own>,
    /// What was picked from a list since all its entries had their turn.
    used: HashMap<String, Vec<String>>,
}

/// A prompt with its words picked.
#[derive(Clone, Default)]
pub struct Drawn {
    pub from: String,
    pub text: String,
    /// In the order of the prompt.
    pub picked: Vec<String>,
}

enum Part<'a> {
    Text(&'a str),
    /// The choices, and how many of them.
    Choice(&'a str, (usize, usize)),
    List(&'a str, (usize, usize)),
}

impl Lists {
    pub fn load(folder: PathBuf) -> Self {
        let mut lists = Self { folder, ..Self::default() };
        lists.read();
        lists
    }

    /// Looks at the files again: they may be changed elsewhere.
    pub fn read(&mut self) {
        self.own.clear();
        let mut folders = vec![(self.folder.clone(), String::new(), 0)];
        while let Some((folder, before, deep)) = folders.pop() {
            for file in std::fs::read_dir(&folder).into_iter().flatten().flatten().map(|f| f.path()) {
                let Some(stem) = file.file_stem().and_then(|s| s.to_str()) else { continue };
                if file.is_dir() && deep < DEEPEST {
                    folders.push((file.clone(), format!("{before}{stem}/"), deep + 1));
                } else if file.extension().is_some_and(|e| e.eq_ignore_ascii_case("txt")) {
                    // Old files are often not in UTF-8.
                    let Ok(bytes) = std::fs::read(&file) else { continue };
                    let text = String::from_utf8_lossy(&bytes).trim_start_matches('\u{feff}').to_string();
                    self.own.push(Own { name: format!("{before}{stem}"), text });
                }
            }
        }
        self.own.sort_by_key(|o| o.name.to_lowercase());
    }

    /// Every name with an example of what is in it, the user's own first.
    pub fn all(&self) -> Vec<(&str, String)> {
        let some = |lines: &[&str]| lines.iter().take(3).copied().collect::<Vec<_>>().join(", ");
        let own = self.own.iter().map(|o| (o.name.as_str(), some(&entries(&o.text))));
        let theirs = BUILT_IN.iter().filter(|b| !self.own.iter().any(|o| same(&o.name, b.0))).map(|b| (b.0, some(&b.1)));
        own.chain(theirs).collect()
    }

    /// The text of a list, also of one of the app's.
    pub fn text(&self, name: &str) -> Option<String> {
        self.own.iter().find(|o| same(&o.name, name)).map(|o| o.text.clone()).or_else(|| built_in(name).map(|l| l.join("\n")))
    }

    /// Keeps one, under a name that works for a file and in a prompt. Returns that name.
    pub fn save(&mut self, old: Option<&str>, name: &str, text: &str) -> Result<String, String> {
        let name = proper(name);
        if name.is_empty() {
            return Err("The list needs a name.".into());
        }
        if self.own.iter().any(|o| same(&o.name, &name) && !old.is_some_and(|old| same(old, &name))) {
            return Err(format!("There is a list called \"{name}\" already."));
        }
        let file = self.folder.join(format!("{name}.txt"));
        let write = || {
            std::fs::create_dir_all(file.parent().expect("is in the folder"))?;
            std::fs::write(&file, text)
        };
        write().map_err(|e| format!("\"{name}\" could not be saved: {e}"))?;
        if let Some(old) = old.filter(|o| !same(o, &name)) {
            self.delete(old)?;
        }
        self.read();
        Ok(name)
    }

    /// To the Recycle Bin.
    pub fn delete(&mut self, name: &str) -> Result<(), String> {
        let file = self.folder.join(format!("{name}.txt"));
        if file.exists() {
            trash::delete(&file).map_err(|e| format!("\"{name}\" could not be deleted: {e}"))?;
        }
        self.read();
        Ok(())
    }

    /// Fills a line in without remembering what was picked. A list that is not there leaves
    /// it as it is.
    pub fn filled(&self, line: &str, seed: u32) -> String {
        let mut fresh = Lists { own: self.own.clone(), ..Lists::default() };
        fresh.draw(line, seed).map_or_else(|_| line.into(), |d| d.text)
    }

    /// Fills a prompt in. None comes twice before all of its list had their turn. An error
    /// is the name of a list that is not there.
    pub fn draw(&mut self, prompt: &str, seed: u32) -> Result<Drawn, String> {
        let mut dice = u64::from(seed);
        let mut picked = Vec::new();
        let text = self.fill(prompt, &mut dice, &mut picked, 0)?;
        Ok(Drawn { from: prompt.into(), text, picked })
    }

    fn fill(&mut self, text: &str, dice: &mut u64, picked: &mut Vec<String>, deep: usize) -> Result<String, String> {
        if deep > DEEPEST {
            return Ok(text.into());
        }
        let mut new = String::with_capacity(text.len());
        for part in parts(text) {
            let (choices, key, count) = match part {
                Part::Text(t) => {
                    new += t;
                    continue;
                }
                Part::Choice(inside, count) => (choices(inside).into_iter().map(|c| weightless(c).to_string()).collect(), inside.to_string(), count),
                Part::List(name, count) => {
                    let own = self.own.iter().find(|o| same(&o.name, name)).map(|o| entries(&o.text));
                    let lines = own.or_else(|| built_in(name).map(<[&str]>::to_vec)).filter(|l| !l.is_empty()).ok_or(name)?;
                    (lines.into_iter().map(|l| weightless(l).to_string()).collect::<Vec<_>>(), name.to_lowercase(), count)
                }
            };
            let count = count.0 + roll(dice) % (count.1 - count.0 + 1);
            let mut some = Vec::new();
            for _ in 0..count.min(choices.len()) {
                let choice = self.pick(&key, &choices, &some, dice);
                some.push(choice);
            }
            for (i, choice) in some.iter().enumerate() {
                if i > 0 {
                    new += ", ";
                }
                let before = picked.len();
                let filled = self.fill(choice, dice, picked, deep + 1)?;
                if let Some(kept) = without_article(&new).filter(|_| article(filled.split(' ').next().unwrap_or_default())) {
                    new.truncate(kept);
                }
                new += &filled;
                // What was picked inside of it is part of it.
                picked.truncate(before);
                if !filled.trim().is_empty() {
                    picked.push(filled.trim().into());
                }
            }
        }
        Ok(new)
    }

    fn pick(&mut self, key: &str, choices: &[String], not: &[String], dice: &mut u64) -> String {
        let used = self.used.entry(key.into()).or_default();
        let mut left: Vec<&String> = choices.iter().filter(|c| !used.contains(c) && !not.contains(c)).collect();
        if left.is_empty() {
            used.clear();
            left = choices.iter().filter(|c| !not.contains(c)).collect();
        }
        // The same entry can be there more than once.
        let choice = left.get(roll(dice) % left.len().max(1)).map_or_else(|| choices[0].clone(), |c| (*c).clone());
        used.push(choice.clone());
        choice
    }
}

/// Whether there is something to pick in this prompt.
pub fn has(prompt: &str) -> bool {
    parts(prompt).iter().any(|p| !matches!(p, Part::Text(_)))
}

/// Where in the prompt something is picked, for colouring it.
pub fn places(prompt: &str) -> Vec<std::ops::Range<usize>> {
    let mut places = Vec::new();
    let mut at = 0;
    for part in parts(prompt) {
        if let Part::Text(t) = part {
            // All between the texts is one or more places.
            let start = t.as_ptr() as usize - prompt.as_ptr() as usize;
            if start > at {
                places.push(at..start);
            }
            at = start + t.len();
        }
    }
    if at < prompt.len() {
        places.push(at..prompt.len());
    }
    places
}

/// What is typed of a name after `__`, before this place in the prompt.
pub fn typed(before: &str) -> Option<&str> {
    let mut rest = before;
    // Those that are complete come in pairs.
    while let Some(start) = rest.find("__") {
        let after = &rest[start + 2..];
        match after.find("__").filter(|end| *end > 0 && after[..*end].chars().all(in_name)) {
            Some(end) => rest = &after[end + 2..],
            None if after.chars().all(in_name) => return Some(after),
            None => rest = after,
        }
    }
    None
}

fn built_in(name: &str) -> Option<&'static [&'static str]> {
    BUILT_IN.iter().find(|b| same(b.0, name)).map(|b| b.1.as_slice())
}

fn same(a: &str, b: &str) -> bool {
    a.to_lowercase() == b.to_lowercase()
}

/// Lines with a `#` in front are remarks.
pub fn entries(text: &str) -> Vec<&str> {
    text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')).collect()
}

fn article(word: &str) -> bool {
    ["a", "an", "the"].iter().any(|a| word.eq_ignore_ascii_case(a))
}

/// How much of a text is left without the article it ends with: "on a " before "the old roof".
fn without_article(text: &str) -> Option<usize> {
    let words = text.strip_suffix(' ')?;
    let start = words.rfind([' ', '\n']).map_or(0, |i| i + 1);
    article(&words[start..]).then_some(start)
}

fn in_name(c: char) -> bool {
    c.is_alphanumeric() || matches!(c, '_' | '-' | ' ' | '/' | '.')
}

/// Fits between two pairs of underscores.
fn proper(name: &str) -> String {
    let name: String = name.trim().chars().map(|c| if in_name(c) && c != '.' { c } else { '-' }).collect();
    let parts: Vec<&str> = name.split('/').map(|p| p.trim_matches(['_', ' '])).filter(|p| !p.is_empty()).collect();
    let mut name = parts.join("/");
    while name.contains("__") {
        name = name.replace("__", "_");
    }
    name
}

/// Some lists say how often a line should come, such as `0.5::apple`. Here all are equal.
fn weightless(choice: &str) -> &str {
    match choice.split_once("::") {
        Some((n, rest)) if n.trim().parse::<f32>().is_ok() => rest,
        _ => choice,
    }
}

/// Numbers below what is asked for, the same for the same seed.
pub fn dice(seed: u32) -> impl FnMut(usize) -> usize {
    let mut dice = u64::from(seed);
    move |below| roll(&mut dice) % below.max(1)
}

/// SplitMix64.
fn roll(dice: &mut u64) -> usize {
    *dice = dice.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *dice;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    (z ^ (z >> 31)) as usize >> 1
}

/// `2$$` or `1-3$$`, which many write to get several, and what comes after it.
fn count(text: &str) -> Option<((usize, usize), &str)> {
    let (n, rest) = text.split_once("$$")?;
    let (from, to) = n.split_once('-').unwrap_or((n, n));
    let (from, to) = (from.trim().parse().ok()?, to.trim().parse().ok()?);
    (from <= to).then_some(((from, to), rest))
}

/// The choices between `|`, not those of braces inside.
fn choices(inside: &str) -> Vec<&str> {
    let mut depth = 0;
    let split = inside.split(|c| {
        depth += i32::from(c == '{') - i32::from(c == '}');
        c == '|' && depth == 0
    });
    split.map(str::trim).collect()
}

/// The end of what the brace at the start opens.
fn closing(text: &str) -> Option<usize> {
    let mut depth = 0;
    text.char_indices().find_map(|(i, c)| {
        depth += i32::from(c == '{') - i32::from(c == '}');
        (depth == 0).then_some(i)
    })
}

/// Braces without `|` stay as they are: prompts can hold others.
fn parts(prompt: &str) -> Vec<Part<'_>> {
    let mut parts = Vec::new();
    let (mut from, mut at) = (0, 0);
    while let Some(c) = prompt[at..].chars().next() {
        let rest = &prompt[at..];
        // A number in front of it belongs to it.
        let begins = c.is_ascii_digit() && !prompt[..at].ends_with(|c: char| c.is_ascii_digit() || c == '-');
        let ((many, some), here) = match count(rest).filter(|(_, r)| begins && (r.starts_with('{') || r.starts_with("__"))) {
            Some((n, r)) => ((Some(n), n), r),
            None => ((None, (1, 1)), rest),
        };
        let found = if here.starts_with('{') {
            closing(here).and_then(|end| {
                let inside = &here[1..end];
                let (n, inside) = count(inside).filter(|(_, r)| !r.is_empty()).map_or((some, inside), |(n, r)| (many.unwrap_or(n), r));
                (choices(inside).len() > 1).then_some((Part::Choice(inside, n), end + 1))
            })
        } else if let Some(after) = here.strip_prefix("__") {
            let end = after.find("__").filter(|e| *e > 0 && after[..*e].chars().all(in_name) && !after[..*e].trim().is_empty());
            end.map(|e| (Part::List(after[..e].trim(), some), e + 4))
        } else {
            None
        };
        match found {
            Some((part, long)) => {
                parts.push(Part::Text(&prompt[from..at]));
                parts.push(part);
                at += rest.len() - here.len() + long;
                from = at;
            }
            None => at += c.len_utf8(),
        }
    }
    parts.push(Part::Text(&prompt[from..]));
    parts
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lists(own: &[(&str, &str)]) -> Lists {
        Lists { own: own.iter().map(|(n, t)| Own { name: (*n).into(), text: (*t).into() }).collect(), ..Lists::default() }
    }

    #[test]
    fn picks_each_before_one_comes_again() {
        let mut l = lists(&[("Hats", "top hat\n# not this\n\nbeanie\r\n0.5::fez")]);
        let mut seen: Vec<String> = (0..3).map(|i| l.draw("a cat with a __hats__", i).unwrap().text).collect();
        seen.sort();
        assert_eq!(seen, ["a cat with a beanie", "a cat with a fez", "a cat with a top hat"]);
        let mut seen: Vec<String> = (0..2).map(|i| l.draw("{red|blue}!", i).unwrap().text).collect();
        seen.sort();
        assert_eq!(seen, ["blue!", "red!"]);
        assert_eq!(l.draw("a __scarf__", 1).err().unwrap(), "scarf");
    }

    #[test]
    fn says_an_article_once() {
        let mut l = lists(&[("roofs", "the old roof"), ("hats", "amber hat")]);
        assert_eq!(l.draw("runs across a __roofs__", 1).unwrap().text, "runs across the old roof");
        assert_eq!(l.draw("A __roofs__, a __hats__", 1).unwrap().text, "the old roof, a amber hat");
        assert_eq!(l.draw("é pasta __roofs__", 1).unwrap().text, "é pasta the old roof");
    }

    #[test]
    fn leaves_other_prompts_alone() {
        for p in ["", "a cat", "{\"scene\": {\"a\": 1}}", "a_b __ c", "____", "snake__case", "costs $$ 2", "{one}", "ünï {", "} x"] {
            assert!(!has(p), "{p}");
            assert_eq!(lists(&[]).draw(p, 5).unwrap().text, p);
            assert!(places(p).is_empty(), "{p}");
        }
    }

    #[test]
    fn takes_several_and_goes_inside() {
        let mut l = lists(&[("pets", "{big|small} cat"), ("a/b", "x")]);
        for (seed, p) in ["2$${a|b|c}", "{2$$a|b|c}"].iter().enumerate() {
            let d = l.draw(p, seed as u32).unwrap();
            assert_eq!(d.picked.len(), 2, "{p}: {}", d.text);
            assert_ne!(d.picked[0], d.picked[1]);
            assert_eq!(d.text, d.picked.join(", "));
        }
        let d = l.draw("a __pets__ and {an {old|new} hat|__a/b__}", 3).unwrap();
        assert!(d.text.starts_with("a big cat and ") || d.text.starts_with("a small cat and "), "{}", d.text);
        assert_eq!(d.picked.len(), 2, "{:?}", d.picked);
        assert!(!has(&d.text));
        // One that names itself ends, too.
        assert!(lists(&[("x", "a __x__")]).draw("__x__", 1).is_ok());
    }

    #[test]
    fn finds_what_is_typed() {
        assert_eq!(typed("a __ani"), Some("ani"));
        assert_eq!(typed("a __"), Some(""));
        assert_eq!(typed("a __animals__"), None);
        assert_eq!(typed("a __animals__ in __pl"), Some("pl"));
        assert_eq!(typed("a cat"), None);
        assert_eq!(places("é __animals__ {a|b}"), [3..14, 15..20]);
    }

    #[test]
    fn those_of_the_app_are_whole() {
        let l = lists(&[]);
        assert!(l.all().len() > 10);
        for (name, lines) in BUILT_IN.iter() {
            assert!(lines.len() > 5 && proper(name) == *name, "{name}");
        }
        assert_eq!(proper(" __my: hats__ "), "my- hats");
        assert_eq!(proper("../../x"), "--/--/x");
    }

    #[test]
    fn keeps_the_users_own() {
        let dir = std::env::temp_dir().join(format!("artmancer-lists-{}", std::process::id()));
        let mut l = Lists::load(dir.clone());
        assert_eq!(l.save(None, "clothes/hats", "fez\ncap").unwrap(), "clothes/hats");
        std::fs::write(dir.join("old.TXT"), b"\xef\xbb\xbfcaf\xe9").unwrap();
        l.read();
        assert_eq!(l.own.iter().map(|o| o.name.as_str()).collect::<Vec<_>>(), ["clothes/hats", "old"]);
        assert!(["fez", "cap"].contains(&l.draw("__Clothes/Hats__", 1).unwrap().text.as_str()));
        std::fs::remove_dir_all(dir).unwrap();
    }
}
