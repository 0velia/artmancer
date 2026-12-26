//! What whoever is in the picture wears: an archetype such as a pirate, or the costume of a
//! known character. The descriptions are those of Identity Forge by EnragedAntelope (MIT),
//! written by `tools/costumes.py`.

use std::collections::HashMap;
use std::sync::LazyLock;

use serde::{Deserialize, Serialize};

use crate::app::new_seed;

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

/// Whom a costume is made for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Whom {
    Woman,
    Man,
}

impl Whom {
    /// Those in the prompt. Nobody in particular when it names both or neither.
    pub fn in_words(text: &str) -> Option<Self> {
        const WOMAN: [&str; 38] = [
            "woman", "women", "girl", "girls", "lady", "ladies", "female", "she", "her", "hers", "herself", "queen", "princess", "empress", "duchess", "goddess", "heroine",
            "actress", "waitress", "mermaid", "nun", "mother", "mom", "grandmother", "grandma", "sister", "daughter", "aunt", "wife", "bride", "girlfriend", "businesswoman",
            "wanita", "perempuan", "cewek", "gadis", "ibu", "nenek",
        ];
        const MAN: [&str; 38] = [
            "man", "men", "boy", "boys", "gentleman", "gentlemen", "male", "guy", "guys", "he", "him", "his", "himself", "king", "prince", "emperor", "duke", "waiter",
            "father", "dad", "grandfather", "grandpa", "brother", "son", "uncle", "husband", "groom", "boyfriend", "businessman", "fisherman", "bloke", "dude",
            "pria", "lelaki", "laki", "cowok", "bapak", "kakek",
        ];
        const USUAL: [&str; 7] = ["Black", "White", "Red", "Silver", "Big", "Dark", "Ice"];
        let words: Vec<&str> = text.split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).collect();
        let small: Vec<String> = words.iter().map(|w| w.to_lowercase()).collect();
        let has = |list: &[&str]| small.iter().any(|w| list.contains(&w.as_str()));
        let (mut woman, mut man) = (has(&WOMAN), has(&MAN));
        // Known characters. A name of one word can be a usual word too, such as King or Fire.
        for c in &ALL.cosplay {
            let name: Vec<&str> = c.name.split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).collect();
            let there = match name.as_slice() {
                [] => false,
                [one] => words.contains(one) && (one.len() > 4 || one.contains(|c: char| c.is_ascii_digit())),
                // A train is not A-Train, and a black cat not Black Cat.
                several if several.iter().any(|w| w.len() == 1) || USUAL.contains(&several[0]) => words.windows(several.len()).any(|w| w == several),
                several => small.windows(several.len()).any(|w| w.iter().zip(several).all(|(a, b)| *a == b.to_lowercase())),
            };
            if there {
                woman |= c.who == "f";
                man |= c.who == "m";
            }
        }
        match (woman, man) {
            (true, false) => Some(Whom::Woman),
            (false, true) => Some(Whom::Man),
            _ => None,
        }
    }

    /// The described person's.
    pub fn called(gender: &str) -> Option<Self> {
        let is = |what: &str| gender.split(' ').any(|w| w == what);
        if is("woman") || is("female") {
            Some(Whom::Woman)
        } else if is("man") || is("male") {
            Some(Whom::Man)
        } else {
            None
        }
    }

    fn mark(self) -> &'static str {
        match self {
            Whom::Woman => "f",
            Whom::Man => "m",
        }
    }
}

/// Whether the words name a child. Rather once too often: all that happens is that a costume
/// showing a lot of skin stays off.
pub fn names_a_child(text: &str) -> bool {
    const YOUNG: [&str; 40] = [
        "child", "children", "childs", "kid", "kids", "girl", "girls", "boy", "boys", "baby", "babies", "toddler", "toddlers", "infant", "infants", "teen", "teens", "teenage",
        "teenager", "teenagers", "preteen", "tween", "underage", "minor", "minors", "schoolgirl", "schoolgirls", "schoolboy", "schoolboys", "loli", "shota", "daughter",
        "son", "kindergartner", "anak", "bocah", "bayi", "balita", "remaja", "gadis",
    ];
    const NUMBERS: [&str; 18] = [
        "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
    ];
    let text = text.to_lowercase();
    // `12yo` is a number and a word.
    let mut apart = String::new();
    for c in text.chars() {
        if apart.chars().last().is_some_and(|l| l.is_ascii_digit()) && c.is_alphabetic() {
            apart.push(' ');
        }
        apart.push(c);
    }
    let words: Vec<&str> = apart.split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).collect();
    let young = |w: &str| w.parse::<u32>().is_ok_and(|n| n < 18) || NUMBERS.contains(&w);
    words.iter().any(|w| YOUNG.contains(w))
        || words.windows(2).any(|w| young(w[0]) && ["yo", "yr", "yrs", "tahun"].contains(&w[1]) || ["age", "aged"].contains(&w[0]) && young(w[1]))
        || words.windows(3).any(|w| young(w[0]) && ["year", "years", "y"].contains(&w[1]) && ["old", "o"].contains(&w[2]))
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
    pub scene: String,
    /// Nothing may hide the face.
    free: bool,
}

impl Costume {
    pub fn group(&self) -> &'static str {
        ALL.groups.get(self.group).map_or("", |g| g)
    }

    /// Whether one of its versions is for them.
    fn has_for(&self, whom: Whom) -> bool {
        let fits = |who: &String| who.is_empty() || who == whom.mark();
        if self.whose.is_empty() { fits(&self.who) } else { self.whose.iter().any(fits) }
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
        Worn { name: self.name.clone(), said, who: self.whose.get(which).unwrap_or(&self.who).clone(), wears, mask: self.mask.clone(), hair: self.hair.clone(), holds: self.holds.clone(), scene, free: false }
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

    /// Without anything that hides the face, such as a mask, a helmet or the head of an animal.
    /// Where there was one, the name goes too, because it would bring it back.
    pub fn with_free_face(mut self) -> Self {
        // What comes after one that is gone can still be about it: `mouth and jaw`.
        const ITS: [&str; 11] = ["head", "face", "mouth", "jaw", "nose", "chin", "eyes", "brow", "mandibles", "vents", "helmet"];
        let mut gone = false;
        let of_it = |part: &str| !["a ", "an ", "and "].iter().any(|a| part.starts_with(a)) && part.split(|c: char| !c.is_alphabetic()).any(|w| ITS.contains(&w));
        let kept = self.wears.split(", ").filter_map(|p| {
            let left = uncovered(p);
            gone = left.is_empty() || gone && of_it(p);
            (!gone).then_some(left)
        });
        let wears = kept.collect::<Vec<_>>().join(", ");
        // Of some, nothing would be left.
        if !wears.is_empty() && (wears != self.wears || !self.mask.is_empty()) {
            self.wears = wears;
            self.said.clear();
        }
        self.mask.clear();
        self.free = true;
        self
    }

    /// Whether it shows a lot of skin. `tools/costumes.py` has the same words.
    pub fn shows_skin(&self) -> bool {
        const SKIN: [&str; 44] = [
            "bikini", "swimsuit", "swimwear", "lingerie", "cleavage", "midriff", "thigh", "thighs", "navel", "bare", "bared", "baring", "barefoot", "shirtless", "topless",
            "naked", "nude", "leotard", "bodysuit", "corset", "miniskirt", "cropped", "crop", "sheer", "translucent", "strapless", "bodice", "bustier", "loincloth", "skintight",
            "skimpy", "revealing", "plunging", "bra", "bralette", "briefs", "underwear", "thong", "speedo", "trunks", "bondage", "fishnet", "succubus", "bunny",
        ];
        let text = format!("{} {}", self.said, self.wears).to_lowercase();
        ["skin-tight", "low-cut", "high-cut", "short skirt", "short dress", "open at the chest", "open over the chest", "open-chested", "mawashi", "dhoti"].iter().any(|w| text.contains(w))
            || text.split(|c: char| !c.is_alphabetic()).any(|w| SKIN.contains(&w))
    }

    /// `dressed as …` for whoever is in the prompt, be it a person, two robots or a duck:
    /// their faces and hair stay their own.
    pub fn on(&self, words: &str) -> String {
        if self.said.is_empty() {
            return self.costume(words);
        }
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
        let mut text = if self.said.is_empty() { who.to_string() } else { format!("{who} dressed as {}", self.said) };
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
        if self.free {
            text += ", the whole face in plain view";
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

/// A part of a description without a mask or a helmet: `a red suit with a black mask` leaves the
/// suit. One that hangs at the neck or is carried stays.
fn uncovered(part: &str) -> String {
    const COVERS: [&str; 13] =
        ["mask", "masks", "masked", "helmet", "helmets", "helmeted", "helm", "visor", "visored", "cowl", "balaclava", "faceplate", "respirator"];
    const AWAY: [&str; 14] = ["held", "pushed", "hung", "hanging", "slung", "tucked", "flipped", "lifted", "thrown", "neck", "throat", "hip", "arm", "chest"];
    const NEXT: [&str; 10] = ["and", "with", "under", "beneath", "over", "topped", "worn", "flowing", "falling", "spilling"];
    let hides = |clause: &[&str]| {
        let text = clause.join(" ").to_lowercase();
        let words: Vec<&str> = text.split(|c: char| !c.is_alphabetic()).filter(|w| !w.is_empty()).collect();
        let has = |of: &[&str]| words.iter().any(|w| of.contains(w));
        let covers = has(&COVERS) && !text.contains("helm armor") && !text.contains("cowl-like");
        let veil = has(&["veil", "veils", "bandage", "bandages"]) && has(&["face", "mouth", "nose", "eyes"]) && !has(&["framing"]);
        (covers || veil || has(&["hood"]) && has(&["shadowing"])) && !has(&AWAY)
    };
    let mut clauses: Vec<Vec<&str>> = vec![Vec::new()];
    for word in part.split(' ') {
        let last = clauses.last_mut().expect("there is one");
        if !last.is_empty() && (NEXT.contains(&word) || last.last().is_some_and(|w| w.ends_with(':'))) {
            clauses.push(vec![word]);
        } else {
            last.push(word);
        }
    }
    if !clauses.iter().any(|c| hides(c)) {
        return part.into();
    }
    let (mut kept, mut gone): (Vec<&str>, bool) = (Vec::new(), false);
    for c in &clauses {
        // What follows it, such as `over the eyes`, is about it.
        gone = hides(c) || gone && !(matches!(c[..], ["and", "a" | "an", ..]) || c.contains(&"hair"));
        if !gone {
            kept.extend(c);
        }
    }
    kept.join(" ").trim_end_matches(" from").trim_end_matches(" flowing").trim_end_matches(':').into()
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

    /// Any from all or from one group that is made for them, or for everyone. A group without
    /// one gives whatever it has.
    pub fn any_for(kind: Kind, group: Option<String>, whom: Option<Whom>, not: &mut Vec<String>) -> Self {
        let any = |not: &mut Vec<String>| Self::new(kind, Wish::Any(group.clone()), new_seed(), not);
        let Some(whom) = whom else { return any(not) };
        let all: Vec<_> = kind.all().iter().filter(|c| group.as_ref().is_none_or(|g| c.group() == g) && c.has_for(whom)).collect();
        let mut left: Vec<_> = all.iter().filter(|c| !not.contains(&c.name)).collect();
        if left.is_empty() {
            not.retain(|n| all.iter().all(|c| c.name != *n));
            left = all.iter().collect();
        }
        let Some(c) = left.get(crate::lists::dice(new_seed())(left.len())) else { return any(not) };
        not.push(c.name.clone());
        // The seed decides which version it is, and some have one for each.
        let one = || Outfit { kind, wish: Wish::Any(group.clone()), name: c.name.clone(), seed: new_seed() };
        (0..200).map(|_| one()).find(|o| o.suits(Some(whom))).unwrap_or_else(one)
    }

    /// Whether it is for them, or for everyone.
    pub fn suits(&self, whom: Option<Whom>) -> bool {
        let who = self.worn().who;
        who.is_empty() || whom.is_none_or(|w| who == w.mark())
    }

    /// The next one for them, if chance decides.
    pub fn roll(&mut self, whom: Option<Whom>, not: &mut Vec<String>) {
        if let Wish::Any(group) = &self.wish {
            *self = Self::any_for(self.kind, group.clone(), whom, not);
        }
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
    fn knows_whom_a_costume_is_for() {
        for (words, whom) in [
            ("a woman on a train", Some(Whom::Woman)), ("a train at night", None), ("a black cat", None), ("Black Cat", Some(Whom::Woman)), ("She laughs", Some(Whom::Woman)), ("ada wong from resident evil, reclining", Some(Whom::Woman)),
            ("2B in a dining car", Some(Whom::Woman)), ("an old man with a manga", Some(Whom::Man)), ("seorang pria di kereta", Some(Whom::Man)),
            ("2 robots, a duck", None), ("a man and a woman", None), ("crash test dummy, human size, fire", None), ("", None),
        ] {
            assert_eq!(Whom::in_words(words), whom, "{words}");
        }
        assert_eq!((Whom::called("transgender woman"), Whom::called("man"), Whom::called("androgynous person")), (Some(Whom::Woman), Some(Whom::Man), None));
        for kind in [Kind::Archetype, Kind::Cosplay] {
            for (whom, other) in [(Whom::Woman, "m"), (Whom::Man, "f")] {
                let mut not = Vec::new();
                for _ in 0..300 {
                    let o = Outfit::any_for(kind, None, Some(whom), &mut not);
                    assert!(o.worn().who != other, "{}", o.name);
                }
                // The same within a group, for as long as the group is still the wish.
                for group in kind.groups().iter().filter(|g| kind.all().iter().any(|c| c.group() == *g && c.has_for(whom))) {
                    let mut o = Outfit::any_for(kind, Some(group.clone()), Some(whom), &mut not);
                    for _ in 0..40 {
                        o.roll(Some(whom), &mut not);
                        assert!(o.worn().who != other && o.wish == Wish::Any(Some(group.clone())), "{}", o.name);
                    }
                }
            }
        }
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
    fn masks_and_helmets_stay_off() {
        for (part, left) in [
            ("a red suit with a black mask over the eyes and a long cape", "a red suit and a long cape"),
            ("a black cloth mask across the nose and mouth leaving the eyes bare", ""),
            ("and very long blonde hair flowing from beneath the helmet in one thick ponytail", "and very long blonde hair"),
            ("gleaming white and silver-blue Pegasus armor: a winged helmet with a horse-head crest", "gleaming white and silver-blue Pegasus armor"),
            ("a dive mask hanging at the neck", "a dive mask hanging at the neck"),
            ("{metal} winged-helm armor over a {color} tunic", "{metal} winged-helm armor over a {color} tunic"),
            ("a white wimple and veil framing the face", "a white wimple and veil framing the face"),
        ] {
            assert_eq!(uncovered(part), left, "{part}");
        }
        for kind in [Kind::Archetype, Kind::Cosplay] {
            for c in kind.all() {
                let w = Worn::new(kind, &Wish::This(c.name.clone()), 1, &mut Vec::new()).with_free_face();
                assert!(!w.wears.is_empty() && w.mask.is_empty());
                if std::env::var("SHOW").is_ok() && w.said.is_empty() {
                    println!("{} | {}", c.name, w.on("Br4m"));
                }
            }
        }
        let spider = Worn::new(Kind::Cosplay, &Wish::This("Spider-Man".into()), 1, &mut Vec::new());
        assert!(spider.costume("a man").contains("mask"));
        let free = spider.with_free_face();
        for text in [free.on("a man"), free.costume("a man"), free.alone()] {
            assert!(!text.contains("mask") && !text.contains("Spider") && text.ends_with("the whole face in plain view"), "{text}");
        }
    }

    #[test]
    fn a_child_never_shows_skin() {
        for child in ["a little girl", "two kids, a duck", "a 12-year-old wizard", "a 9yo pirate", "a boy aged seven", "Schoolgirl"] {
            assert!(names_a_child(child), "{child}");
        }
        for not in ["a woman", "2 robots, a duck", "a 25-year-old man", "a 12 storey house", "", "a photographer aged 60"] {
            assert!(!names_a_child(not), "{not}");
        }
        let mut not = Vec::new();
        let mut skin = |kind, name: &str| Worn::new(kind, &Wish::This(name.into()), 1, &mut not).shows_skin();
        assert!(skin(Kind::Cosplay, "Sagat") && skin(Kind::Cosplay, "Tarzan") && skin(Kind::Archetype, "Sumo Wrestler") && skin(Kind::Cosplay, "a red Bikini"));
        assert!(!skin(Kind::Cosplay, "Ron Weasley") && !skin(Kind::Archetype, "Swashbuckling Pirate"));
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
