//! What whoever is in the picture wears: an archetype such as a pirate, or the costume of a
//! known character. The descriptions are those of Identity Forge by EnragedAntelope (MIT),
//! written by `tools/costumes.py`.

use std::collections::HashMap;
use std::sync::LazyLock;

use serde::{Deserialize, Serialize};

static ALL: LazyLock<All> = LazyLock::new(|| serde_json::from_str(include_str!("../assets/costumes.json")).expect("checked by a test"));

#[derive(Deserialize)]
struct All {
    /// Words for the `{colour}` and the like in a costume.
    slots: HashMap<String, Vec<String>>,
    groups: Vec<String>,
    archetypes: Vec<Costume>,
    cosplay: Vec<Costume>,
}

#[derive(Deserialize)]
#[serde(default)]
#[derive(Default)]
pub struct Costume {
    pub name: String,
    /// The same in a sentence: `a swashbuckling pirate`. Names of people need nothing else.
    said: String,
    /// The story it is from, for cosplay.
    pub from: String,
    group: usize,
    /// `f`, `m`, or empty if it suits everyone.
    who: String,
    wears: Vec<String>,
    /// The same for each of `wears`, where they differ.
    whose: Vec<String>,
    mask: String,
    hair: String,
    holds: String,
    place: Vec<String>,
    light: Vec<String>,
    mood: Vec<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Kind {
    Archetype,
    Cosplay,
}

impl Kind {
    pub fn all(self) -> &'static [Costume] {
        match self {
            Kind::Archetype => &ALL.archetypes,
            Kind::Cosplay => &ALL.cosplay,
        }
    }

    pub fn groups(self) -> &'static [String] {
        match self {
            Kind::Archetype => &[],
            Kind::Cosplay => &ALL.groups,
        }
    }
}

/// What the user chose.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Wish {
    /// By its name, which can also be one that is in no list.
    This(String),
    /// Another one for every image, from all or from one group.
    Any(Option<String>),
}

/// One of them, with everything decided that is left to chance.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Worn {
    pub name: String,
    said: String,
    who: String,
    wears: String,
    mask: String,
    hair: String,
    holds: String,
    scene: String,
}

impl Costume {
    pub fn group(&self) -> &'static str {
        ALL.groups.get(self.group).map_or("", |g| g)
    }

    fn worn(&self, dice: &mut impl FnMut(usize) -> usize) -> Worn {
        let which = dice(self.wears.len());
        let mut one = |of: &[String]| if of.is_empty() { String::new() } else { of[dice(of.len())].clone() };
        let mut wears = self.wears.get(which).cloned().unwrap_or_default();
        while let Some((start, end)) = wears.find('{').and_then(|s| Some((s, s + wears[s..].find('}')?))) {
            let word = ALL.slots.get(&wears[start + 1..end]).map(|of| one(of)).unwrap_or_default();
            wears.replace_range(start..=end, &word);
        }
        let scene = [one(&self.place), one(&self.light), one(&self.mood)];
        let [place, light, mood] = &scene;
        let scene = [("", place, ""), ("", light, ""), ("", mood, " mood")];
        let scene = scene.iter().filter(|s| !s.1.is_empty()).map(|(a, s, b)| format!("{a}{s}{b}")).collect::<Vec<_>>().join(", ");
        let said = match (self.said.as_str(), self.from.as_str()) {
            ("", from) if from != self.name => format!("{} from {from}", self.name),
            ("", _) => self.name.clone(),
            (said, _) => said.into(),
        };
        Worn { name: self.name.clone(), said, who: self.whose.get(which).unwrap_or(&self.who).clone(), wears, mask: self.mask.clone(), hair: self.hair.clone(), holds: self.holds.clone(), scene }
    }
}

impl Worn {
    /// `not` are the names that had their turn. They are forgotten when all had.
    pub fn new(kind: Kind, wish: &Wish, seed: u32, not: &mut Vec<String>) -> Self {
        let mut dice = crate::lists::dice(seed);
        match wish {
            Wish::This(name) => match kind.all().iter().find(|c| c.name == *name) {
                Some(c) => c.worn(&mut dice),
                None => Worn { name: name.trim().into(), said: name.trim().into(), ..Worn::default() },
            },
            Wish::Any(group) => {
                let fits = |c: &&Costume| group.as_ref().is_none_or(|g| c.group() == g);
                let mut left: Vec<_> = kind.all().iter().filter(fits).filter(|c| !not.contains(&c.name)).collect();
                if left.is_empty() {
                    not.clear();
                    left = kind.all().iter().filter(fits).collect();
                }
                if left.is_empty() {
                    left = kind.all().iter().collect();
                }
                let c = left[dice(left.len())];
                not.push(c.name.clone());
                c.worn(&mut dice)
            }
        }
    }

    /// `dressed as …` for whoever is in the prompt, be it a person, two robots or a duck:
    /// their faces and hair stay their own.
    pub fn on(&self, words: &str) -> String {
        let words = words.trim().trim_end_matches(['.', ',']);
        let mut text = if words.is_empty() { String::new() } else { format!("{words}, ") };
        text += &format!("dressed as {}", self.said);
        if !self.wears.is_empty() {
            text += &format!(": {}", self.wears);
        }
        self.end(text)
    }

    /// Only what is worn, without naming whose it is: a name brings a face of its own. One
    /// that the user typed has nothing but its name.
    pub fn costume(&self, words: &str) -> String {
        let words = words.trim().trim_end_matches(['.', ',']);
        let words = if words.is_empty() { "someone" } else { words };
        let words = &listed(words);
        if self.wears.is_empty() {
            return format!("{words}, {}wearing the costume of {}", each(words), self.said);
        }
        let ours = Worn { mask: if is_worn(&self.mask) { self.mask.clone() } else { String::new() }, ..self.clone() };
        ours.end(format!("{words}, {}wearing {}", each(words), clothes(&self.wears))).replacen("someone, ", "someone ", 1)
    }

    /// The whole picture, for an empty prompt.
    pub fn alone(&self) -> String {
        let who = match self.who.as_str() {
            "f" => "a woman",
            "m" => "a man",
            _ => "an adult",
        };
        let mut text = format!("{who} dressed as {}", self.said);
        if !self.hair.is_empty() {
            text += &format!(", with {}", self.hair);
        }
        if !self.wears.is_empty() {
            text += &format!(", wearing {}", self.wears);
        }
        text = self.end(text);
        if !self.scene.is_empty() {
            text += &format!(", {}", self.scene);
        }
        text
    }

    fn end(&self, mut text: String) -> String {
        if !self.mask.is_empty() {
            text += &format!(", with {}", self.mask);
        }
        if !self.holds.is_empty() {
            text += &format!(", holding {}", self.holds);
        }
        text
    }
}

/// For more than one, or they all melt into a single one who wears it.
fn each(words: &str) -> &'static str {
    const MORE: [&str; 4] = ["and", "some", "several", "many"];
    let several = words.split(|c: char| !c.is_alphanumeric()).any(|w| MORE.contains(&w.to_lowercase().as_str()) || is_number(w));
    if several || words.split(',').skip(1).any(is_someone) { "each of them " } else { "" }
}

/// More than one, in figures or in words.
fn is_number(word: &str) -> bool {
    const NUMBERS: [&str; 9] = ["two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"];
    NUMBERS.contains(&word.to_lowercase().as_str()) || word.parse::<u32>().is_ok_and(|n| (2..100).contains(&n))
}

/// Whether a part of the prompt, such as `a duck`, brings somebody else. `middle of a highway`
/// and `a rainy night` only say where and when.
fn is_someone(part: &str) -> bool {
    const SCENE: [&str; 48] = [
        "alley", "background", "bar", "beach", "bridge", "castle", "cave", "city", "cliff", "day", "desert", "field", "fog", "forest", "garden", "highway",
        "hill", "house", "island", "jungle", "kitchen", "lake", "light", "lighting", "market", "moon", "morning", "mountain", "night", "ocean", "park",
        "photo", "photograph", "rain", "river", "road", "roof", "room", "scene", "sea", "sky", "station", "storm", "street", "sunset", "town", "village", "world",
    ];
    let words: Vec<String> = part.split_whitespace().map(str::to_lowercase).collect();
    words.first().is_some_and(|w| ["a", "an", "one"].contains(&w.as_str()) || is_number(w)) && !words.iter().any(|w| SCENE.contains(&w.as_str()))
}

/// `2 robots, a duck` as `2 robots and a duck`, which models are more likely to count.
fn listed(words: &str) -> String {
    let short = words.split(',').all(|w| w.split_whitespace().count() <= 4);
    match words.rsplit_once(',') {
        Some((first, last)) if short && words.split(',').skip(1).all(is_someone) && !words.contains(" and ") => format!("{} and {}", first.trim(), last.trim()),
        _ => words.into(),
    }
}

/// Whether it is on the head, such as `a tight red cowl`, and not a head of its own, such as
/// `a grey rabbit head with goggles`, which would take the place of anybody's.
fn is_worn(mask: &str) -> bool {
    const WORN: [&str; 17] = [
        "mask", "masked", "helmet", "helm", "cowl", "hood", "balaclava", "faceplate", "visor", "veil", "goggles", "headpiece", "hat", "cap", "respirator", "bandages",
        "makeup",
    ];
    let first = mask.split(" with ").next().unwrap_or_default().split(',').next().unwrap_or_default();
    first.split(|c: char| !c.is_alphabetic()).any(|w| WORN.contains(&w))
}

/// Without the parts of a description that are about the body below.
fn clothes(wears: &str) -> String {
    const BODY: [&str; 16] =
        ["hair", "skin", "beard", "mustache", "ears", "eyebrows", "waves", "curls", "frame", "figure", "teeth", "fangs", "bald", "fingers", "nails", "complexion"];
    // These are worn there.
    const WORN: [&str; 24] = [
        "ribbon", "ribbons", "band", "clip", "clips", "pin", "pins", "tied", "headphones", "earrings", "cat", "paint", "painted", "leaves", "gloves", "gauntlets", "mask",
        "muzzle", "hood", "cowl", "helmet", "necklace", "belt", "rings",
    ];
    let is_body = |part: &str| {
        let has = |words: &[&str]| part.split(|c: char| !c.is_alphabetic()).any(|w| words.contains(&w));
        has(&BODY) && !has(&WORN)
    };
    let wears = wears.replace("smooth, flawless", "flawless").replace("an even, all-over", "an all-over").replace("uniform, all-over", "all-over");
    let mut parts = Vec::new();
    for (i, part) in wears.split(", ").enumerate() {
        let part = match part.split_once(" over ") {
            Some((above, below)) if is_body(below) || below.contains("all-over") => above,
            _ => part,
        };
        // Whatever comes first is the costume itself.
        if i == 0 || !is_body(part) {
            parts.push(part);
        }
    }
    parts.join(", ")
}

/// A choice, and what came out of it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Outfit {
    pub kind: Kind,
    pub wish: Wish,
    /// The one that is worn now.
    pub name: String,
    seed: u32,
}

impl Outfit {
    /// `not` are the names that had their turn.
    pub fn new(kind: Kind, wish: Wish, seed: u32, not: &mut Vec<String>) -> Self {
        let name = Worn::new(kind, &wish, seed, not).name;
        Outfit { kind, wish, name, seed }
    }

    /// The next one, if chance decides.
    pub fn roll(&mut self, seed: u32, not: &mut Vec<String>) {
        *self = Self::new(self.kind, self.wish.clone(), seed, not);
    }

    /// Stays as it is now.
    pub fn kept(&self) -> Self {
        Outfit { wish: Wish::This(self.name.clone()), ..self.clone() }
    }

    pub fn is_any(&self) -> bool {
        matches!(self.wish, Wish::Any(_))
    }

    pub fn worn(&self) -> Worn {
        Worn::new(self.kind, &Wish::This(self.name.clone()), self.seed, &mut Vec::new())
    }
}

/// What an image was put together from.
#[derive(Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Recipe {
    /// The user's own words.
    pub words: String,
    /// A line from one of the user's lists, dealt as a card.
    pub idea: Option<String>,
    pub outfit: Option<Outfit>,
    /// The person from the Character panel.
    pub person: Option<character::Order>,
    /// The id of the style.
    pub style: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_one_can_be_worn() {
        let mut not = Vec::new();
        for kind in [Kind::Archetype, Kind::Cosplay] {
            assert!(kind.all().len() > 250);
            for (i, c) in kind.all().iter().enumerate() {
                let w = Worn::new(kind, &Wish::This(c.name.clone()), i as u32, &mut not);
                for text in [w.on("two robots and a duck."), w.alone()] {
                    assert!(!text.contains(['{', '}']) && !text.contains(", ,") && !text.contains("  "), "{text}");
                }
                assert!(!c.wears.is_empty() && (kind == Kind::Archetype || !c.group().is_empty()));
            }
        }
        assert!(not.is_empty());
    }

    #[test]
    fn dresses_whoever_is_there() {
        let mut not = Vec::new();
        let w = Worn::new(Kind::Archetype, &Wish::This("Swashbuckling Pirate".into()), 1, &mut not);
        assert!(w.on("two robots and a duck.").starts_with("two robots and a duck, dressed as a swashbuckling pirate: "), "{}", w.on("x"));
        assert!(w.alone().starts_with("an adult dressed as a swashbuckling pirate, wearing "));
        let w = Worn::new(Kind::Cosplay, &Wish::This("my own hero".into()), 1, &mut not);
        assert_eq!(w.on("a duck"), "a duck, dressed as my own hero");
        assert_eq!(w.costume("a duck"), "a duck, wearing the costume of my own hero");
        let w = Worn::new(Kind::Cosplay, &Wish::This("Chun-Li".into()), 1, &mut not);
        assert!(w.costume("a duck.").starts_with("a duck, wearing ") && !w.costume("a duck").contains("Chun"));
        assert!(w.costume("2 robots, a duck").starts_with("2 robots and a duck, each of them wearing "));
        // A place isn't somebody else.
        assert!(w.costume("crash test dummy, middle of a highway").starts_with("crash test dummy, middle of a highway, wearing "));
        assert!(w.costume("a robot, a rainy night").starts_with("a robot, a rainy night, wearing "));
        assert!(w.costume("2 robots, a duck, middle of a highway").starts_with("2 robots, a duck, middle of a highway, each of them wearing "));
        assert_eq!(listed("a cat on a roof at night, in the rain, with a hat"), "a cat on a roof at night, in the rain, with a hat");
        assert!(w.costume("").starts_with("someone wearing "));
        assert!(w.costume("crash test dummy,  jumping in the middle of the highway").contains("highway, wearing "));
        // A head of its own would take the dummy's place. A mask doesn't.
        let mut worn = |name: &str| Worn::new(Kind::Cosplay, &Wish::This(name.into()), 1, &mut not).costume("a dummy");
        let robes = worn("Bib Fortuna");
        assert!(robes.contains("robes") && !["head", "skin", "teeth", "nails"].iter().any(|w| robes.contains(w)), "{robes}");
        assert!(worn("Wolverine").contains("cowl"));
        assert_eq!(clothes("a crisp robe over smooth, flawless blue skin, a belt, with long dark hair, and a ribbon in the hair"), "a crisp robe, a belt, and a ribbon in the hair");
    }

    #[test]
    fn a_recipe_comes_back() {
        let outfit = Outfit::new(Kind::Archetype, Wish::Any(None), 3, &mut Vec::new());
        let recipe = Recipe { words: "a duck, \"happy\" 🦆".into(), outfit: Some(outfit), person: Some(Default::default()), style: Some("watercolor".into()), ..Recipe::default() };
        let file = std::env::temp_dir().join(format!("recipe-{}.png", std::process::id()));
        crate::store::write_png(&file, &[0; 12], 2, 2, "p", "s", &serde_json::to_string(&recipe).unwrap()).unwrap();
        let text = crate::gallery::text_in(&file, "recipe").unwrap();
        std::fs::remove_file(&file).unwrap();
        let back: Recipe = serde_json::from_str(&text).unwrap();
        assert_eq!(back, recipe);
        assert_eq!(back.outfit.unwrap().worn(), recipe.outfit.unwrap().worn());
    }

    #[test]
    fn none_comes_twice() {
        let mut not = Vec::new();
        let group = Some("Star Wars".to_string());
        let count = Kind::Cosplay.all().iter().filter(|c| c.group() == "Star Wars").count();
        for i in 0..count {
            Worn::new(Kind::Cosplay, &Wish::Any(group.clone()), i as u32, &mut not);
        }
        let mut names = not.clone();
        names.sort();
        names.dedup();
        assert_eq!(names.len(), count);
        Worn::new(Kind::Cosplay, &Wish::Any(group), 1, &mut not);
        assert_eq!(not.len(), 1);
    }
}
