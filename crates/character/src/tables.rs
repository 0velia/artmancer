//! Reads tables.json, which tools/character.py writes.

use std::collections::HashMap;
use std::sync::OnceLock;

use blake2::digest::consts::U16;
use blake2::{Blake2b, Digest};
use serde::Deserialize;

type Lists = HashMap<String, Vec<Option<String>>>;

#[derive(Deserialize)]
pub struct Field {
    pub key: String,
    pub values: Vec<String>,
    /// f, u or m for each value, or nothing if it is the same for everyone.
    tags: String,
}

impl Field {
    /// Whom a value is made for: f, m, or u for everyone.
    pub fn tag(&self, value: &str) -> char {
        self.values.iter().position(|v| v == value).and_then(|i| self.tags.chars().nth(i)).unwrap_or('u')
    }
}

#[derive(Deserialize)]
pub struct Tables {
    pub fields: Vec<Field>,
    lists: Lists,
    by: HashMap<String, Lists>,
    word: HashMap<String, HashMap<String, String>>,
    pub shoes: HashMap<String, usize>,
    pub shoes_usual: usize,
    pub body: HashMap<String, Lists>,
    pub clothes: HashMap<String, Lists>,
    pub composition: HashMap<String, Lists>,
    pub ethnicity: HashMap<String, Lists>,
}

pub fn tables() -> &'static Tables {
    static TABLES: OnceLock<Tables> = OnceLock::new();
    TABLES.get_or_init(|| serde_json::from_str(include_str!("tables.json")).expect("made by tools/character.py"))
}

pub fn field(key: &str) -> Option<&'static Field> {
    static PLACES: OnceLock<HashMap<&'static str, &'static Field>> = OnceLock::new();
    PLACES.get_or_init(|| tables().fields.iter().map(|f| (f.key.as_str(), f)).collect()).get(key).copied()
}

pub fn values(key: &str) -> Vec<&'static str> {
    field(key).map(|f| f.values.iter().map(String::as_str).collect()).unwrap_or_default()
}

/// Some entries mean "nothing".
pub type Pool = Vec<Option<&'static str>>;

fn borrow(list: &'static [Option<String>]) -> Pool {
    list.iter().map(Option::as_deref).collect()
}

pub fn pool(name: &str) -> Pool {
    borrow(tables().lists.get(name).unwrap_or_else(|| panic!("tables.json has no {name}")))
}

/// Without the entries that mean nothing.
pub fn list(name: &str) -> Vec<&'static str> {
    pool(name).into_iter().flatten().collect()
}

pub fn is_in(value: Option<&str>, name: &str) -> bool {
    value.is_some_and(|v| pool(name).contains(&Some(v)))
}

/// The list for a value of something.
pub fn by(what: &str, value: Option<&str>) -> Option<Vec<&'static str>> {
    of(&tables().by[what], value?)
}

pub fn of(lists: &'static Lists, key: &str) -> Option<Vec<&'static str>> {
    Some(borrow(lists.get(key)?).into_iter().flatten().collect())
}

pub fn pool_of(lists: &'static Lists, key: &str) -> Option<Pool> {
    lists.get(key).map(|l| borrow(l))
}

pub fn word(what: &str, value: &str) -> Option<&'static str> {
    tables().word[what].get(value).map(String::as_str)
}

/// A place in a list of `len`, always the same for a seed and a name.
pub fn throw(seed: u64, name: &str, len: usize) -> usize {
    let hash = Blake2b::<U16>::digest(format!("{seed}:{name}"));
    (u128::from_be_bytes(hash.into()) % len as u128) as usize
}

pub fn choose<T: Copy>(seed: u64, name: &str, from: &[T]) -> Option<T> {
    if from.is_empty() { None } else { Some(from[throw(seed, name, from.len())]) }
}
