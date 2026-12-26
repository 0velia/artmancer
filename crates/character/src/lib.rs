//! A person, described from choices and dice, as Krea 2 likes to read it. The words, the
//! rules that keep random choices from clashing and the grammar are those of Character
//! Architect by InspectaGadget (MIT), and for the same seed the text is the same.
//! What is left out: its creatures, wildcards and content rating, and everyone who is
//! not an adult.

mod choose;
mod tables;
mod write;

use std::collections::{BTreeMap, HashMap};

use serde::{Deserialize, Serialize};

/// What there is to pick for a field.
pub fn choices(key: &str) -> Vec<&'static str> {
    match key {
        EYES => tables::list("eye_focus"),
        MOUTH => tables::list("mouth"),
        // Two words for the same.
        "gender" => tables::values(key).into_iter().filter(|v| !["female", "male"].contains(v)).collect(),
        _ => tables::values(key),
    }
}

/// Whom a value is made for: `f`, `m`, or `u` for everyone.
pub fn made_for(key: &str, value: &str) -> char {
    tables::field(key).map_or('u', |f| f.tag(value))
}

/// The keys of all fields.
pub fn keys() -> impl Iterator<Item = &'static str> {
    tables::tables().fields.iter().map(|f| f.key.as_str()).chain([EYES, MOUTH])
}

/// Where the eyes look, and what the mouth does. The original has these beside its lists.
pub const EYES: &str = "eye_focus";
pub const MOUTH: &str = "mouth_expression";

/// What someone wants for a field. Fields that are not mentioned are left out.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Pick {
    Random,
    Fixed(String),
}

impl Pick {
    fn is_random(pick: Option<&Pick>) -> bool {
        matches!(pick, Some(Pick::Random))
    }
}

pub type Picks = BTreeMap<String, Pick>;

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Order {
    pub picks: Picks,
    pub seed: u64,
    /// Describe the face that goes with the ethnicity, and not only name it.
    pub guided: bool,
    /// End with a sentence that asks for a believable photograph.
    pub real: bool,
}

/// What came out for each field that is not left out.
pub type Person = HashMap<&'static str, String>;

impl Order {
    /// Throws the dice.
    pub fn person(&self) -> Person {
        choose::person(self)
    }

    /// The whole prompt. `text` is the user's own, and goes in after the introduction.
    pub fn prompt(&self, text: &str) -> String {
        write::prompt(&self.person(), text.trim().trim_matches(','), self.guided, self.real)
    }

    /// The same as the subject of a look that has its own words for the medium.
    pub fn subject(&self, text: &str) -> String {
        let mut person = self.person();
        for key in ["media_type", "optical_effect", "lens_style"] {
            person.remove(key);
        }
        let whole = write::prompt(&person, text.trim().trim_matches(','), self.guided, false);
        whole.strip_prefix("An image, ").map(str::to_string).unwrap_or(whole)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_subject_has_no_medium_of_its_own() {
        let picks = [("gender", "woman"), ("media_type", "photograph"), ("hair_color", "black")];
        let picks = picks.map(|(k, v)| (k.to_string(), Pick::Fixed(v.into()))).into();
        let order = Order { picks, real: true, ..Order::default() };
        assert_eq!(order.subject("she laughs"), "portrait of a woman, she laughs. The subject has black hair.");
        assert!(order.prompt("she laughs").starts_with("A photograph, portrait of a woman, she laughs."));
    }

    #[test]
    fn everyone_is_an_adult() {
        let all: Vec<_> = keys().flat_map(choices).map(str::to_lowercase).collect();
        assert!(!all.iter().any(|v| ["teen", "school", "child", "boyish", "girlish"].iter().any(|w| v.replace("old-school", "").contains(w))));
        assert_eq!(choices("origin_age")[0], "18-20");
    }
}
