//! Decides every field: what was picked stays, and what is random follows the rules.
//! The names of the dice are those of the original, so that the same seed gives the
//! same person.

use std::collections::{HashMap, HashSet};

use crate::tables::{by, choose, field, is_in, list, of, pool, pool_of, tables, throw, values, word, Pool};
use crate::{Order, Person, Pick, EYES, MOUTH};

const DETAILS: [&str; 3] = ["body_detail_1", "body_detail_2", "body_detail_3"];

const SEPARATES: &str = "separates";
const COSPLAYS: [&str; 3] = ["cosplay_type", "cosplay_franchise_western", "cosplay_franchise_asian"];

/// The kinds of a main garment, with the fields that decide on one and those that go
/// along. Only one kind can win.
const KINDS: [(&str, &[&str], &[&str]); 5] = [
    (SEPARATES, &["top_type", "bottom_type"], &["sleeve_length", "top_color", "bottom_length", "bottom_color"]),
    ("dress", &["dress_type"], &["dress_color"]),
    ("lingerie", &["lingerie_type"], &["lingerie_color"]),
    ("sleepwear", &["sleepwear_type"], &["sleepwear_color"]),
    ("cosplay", &COSPLAYS, &["cosplay_color"]),
];
/// Which kind counts if there are several.
const FIRST: [&str; 5] = ["cosplay", "dress", SEPARATES, "lingerie", "sleepwear"];

const REAR: &str = "rear three-quarter view";
const FRONT: &str = "front-facing view";
const LOOK_BACK: &str = "looking back over one shoulder";
const LEVEL: &str = "head held level";
const AT_CAMERA: &str = "eyes focused directly on the camera";
const PAST_CAMERA: &str = "eyes focused just past the camera";
const HIGH_IN_FRAME: &str = "subject placed high in frame";
const LOW_IN_FRAME: &str = "subject placed low in frame";

const TWO_LONG: [&str; 2] = ["three-quarter portrait", "full-body portrait"];
const THREE_SHORT: [&str; 3] = ["bust portrait", "half-body portrait", "three-quarter portrait"];
const THREE_LONG: [&str; 3] = ["half-body portrait", "three-quarter portrait", "full-body portrait"];
const FULL_FRAMINGS: [&str; 3] = ["three-quarter portrait", "full-body portrait", "full-body portrait"];
const CLOSE: [&str; 2] = ["close-up portrait", "headshot portrait"];

struct Work<'a> {
    seed: u64,
    /// What was asked for. The rules take some of the random ones away.
    raw: HashMap<&'static str, &'a Pick>,
    out: HashMap<&'static str, Option<&'a str>>,
}

pub fn person(order: &Order) -> Person {
    let keys = tables().fields.iter().map(|f| f.key.as_str()).chain([EYES, MOUTH]);
    let raw = keys.filter_map(|k| Some((k, order.picks.get(k)?))).collect();
    let mut w = Work { seed: order.seed, raw, out: HashMap::new() };
    w.decide(order.guided);
    w.out.into_iter().filter_map(|(k, v)| Some((k, v?.to_string()))).collect()
}

/// Leaves out what is made for the other gender.
fn profiled(key: &str, from: Vec<&'static str>, profile: &str) -> Vec<&'static str> {
    let (Some(field), true) = (field(key), profile != "mixed") else { return from };
    let other = if profile == "feminine" { 'm' } else { 'f' };
    from.into_iter().filter(|v| field.tag(v) != other).collect()
}

fn family(place: Option<&str>) -> &'static str {
    place.and_then(|p| word("place", p)).unwrap_or("unknown")
}

fn light_fits(family: &str, light: &str) -> bool {
    let (outside, window) = (is_in(Some(light), "outside_light"), is_in(Some(light), "window_light"));
    match family {
        "enclosed_interior" => !outside && !window,
        "outdoor" => !window,
        _ => true,
    }
}

/// Only letters and digits, with a space around every word.
fn plain(text: &str) -> String {
    let words: Vec<_> = text.split(|c: char| !c.is_ascii_lowercase() && !c.is_ascii_digit()).filter(|w| !w.is_empty()).collect();
    format!(" {} ", words.join(" "))
}

impl<'a> Work<'a> {
    fn random(&self, key: &str) -> bool {
        Pick::is_random(self.raw.get(key).copied())
    }

    fn fixed(&self, key: &str) -> Option<&'a str> {
        match self.raw.get(key) {
            Some(Pick::Fixed(v)) => Some(v),
            _ => None,
        }
    }

    /// Takes the dice away from a field, but not a choice.
    fn drop_random(&mut self, key: &str) {
        if self.random(key) {
            self.raw.remove(key);
        }
    }

    fn get(&self, key: &str) -> Option<&'a str> {
        self.out.get(key).copied().flatten()
    }

    fn choose(&self, name: &str, from: &[&'static str]) -> Option<&'a str> {
        choose(self.seed, name, from)
    }

    fn choose_or_none(&self, name: &str, from: &Pool) -> Option<&'a str> {
        choose(self.seed, name, from).flatten()
    }

    /// True for the last `yes` of `of` places.
    fn last(&self, name: &str, yes: usize, of: usize) -> bool {
        throw(self.seed, name, of) >= of - yes
    }

    /// True for the first `yes` of `of` places.
    fn first(&self, name: &str, yes: usize, of: usize) -> bool {
        throw(self.seed, name, of) < yes
    }

    /// A field that needs no more than its own list.
    fn simple(&self, key: &str, from: impl FnOnce() -> Vec<&'static str>) -> Option<&'a str> {
        if self.random(key) { self.choose(key, &from()) } else { self.fixed(key) }
    }

    fn decide(&mut self, guided: bool) {
        // A whole scenario stands back for a pose, a place or a composition of one's own.
        if ["pose", "setting", "composition_archetype"].iter().any(|k| self.fixed(k).is_some()) {
            self.drop_random("scene_scenario");
        }
        let gender = self.simple("gender", || values("gender").into_iter().filter(|v| !["female", "male"].contains(v)).collect());
        let profile = |what| gender.and_then(|g| word(what, g)).unwrap_or("mixed");
        let (anatomy, mut wardrobe) = (profile("anatomy"), profile("wardrobe"));
        let ethnicity = self.simple("origin_ethnicity", || values("origin_ethnicity"));
        let body = self.simple("body_archetype", || match anatomy {
            "feminine" => list("body_feminine"),
            "masculine" => list("body_masculine"),
            _ => values("body_archetype"),
        });
        let composition = self.simple("composition_archetype", || values("composition_archetype"));
        let clothes = self.simple("clothing_archetype", || match wardrobe {
            "feminine" => values("clothing_archetype").into_iter().filter(|v| !is_in(Some(v), "clothes_masculine")).collect(),
            "masculine" => list("clothes_masculine"),
            _ => values("clothing_archetype"),
        });
        wardrobe = clothing_profile(clothes).unwrap_or(wardrobe);

        self.one_main_garment(clothes, wardrobe);
        self.around_costumes();
        let underneath = self.random("lingerie_type")
            && KINDS.iter().filter(|(kind, ..)| *kind != "lingerie").any(|(_, keys, _)| keys.iter().any(|k| self.raw.contains_key(k)));

        for f in &tables().fields {
            let key = f.key.as_str();
            let value = match key {
                "gender" => gender,
                "origin_ethnicity" => ethnicity,
                "body_archetype" => body,
                "composition_archetype" => composition,
                "clothing_archetype" => clothes,
                _ if DETAILS.contains(&key) => None,
                _ => self.one(key, f.values.iter().map(String::as_str).collect(), Guides { guided, ethnicity, body, clothes, anatomy, wardrobe, underneath }),
            };
            self.out.insert(key, value);
        }
        self.body_details(body, anatomy);

        // A scenario brings its own pose and place.
        if self.get("scene_scenario").is_some() {
            self.out.insert("pose", None);
            self.out.insert("setting", None);
        }
        if is_in(self.get("bottom_type"), "one_piece") && self.random("top_type") {
            self.out.insert("top_type", None);
            if self.random("top_color") {
                self.out.insert("top_color", None);
            }
        }
        self.bottoms(clothes, gender);
        self.hair();
        self.light_and_lens();
        self.costume_details();
        self.geometry();
        if self.get("scene_scenario").is_some() {
            self.out.insert("composition_archetype", None);
        } else if let Some(name) = composition {
            self.compose(name);
        }

        if self.random("nail_style") && self.hands_covered() {
            self.out.insert("nail_style", None);
        }
        if self.random("footwear") {
            let percent = self.shoes_seen();
            if percent == 0 || !self.last("footwear__visibility_presence", percent, 100) {
                self.out.insert("footwear", None);
                if self.random("footwear_color") {
                    self.out.insert("footwear_color", None);
                }
            }
        }
        if self.random("neckline") && self.neckline_is_in_the_name() {
            self.out.insert("neckline", None);
        }
        self.light_and_place();
        self.eyes_and_mouth();
    }

    /// Leaves dice only on the fields of one kind of garment, and sometimes on underwear
    /// below it.
    fn one_main_garment(&mut self, clothes: Option<&str>, wardrobe: &str) {
        let kinds = |test: &dyn Fn(&str) -> bool| -> Vec<&'static str> { KINDS.iter().filter(|(_, keys, _)| keys.iter().any(|k| test(k))).map(|k| k.0).collect() };
        let concrete = kinds(&|k| self.fixed(k).is_some());
        let random = kinds(&|k| self.random(k));
        let first = FIRST.into_iter().find(|k| concrete.contains(k));
        let lingerie = random.contains(&"lingerie");
        // What keeps its dice.
        let mut keep: Vec<&str> = Vec::new();
        let mut keep_lingerie = false;
        if let Some(name) = clothes {
            let config = &tables().clothes.get(name);
            let mut allowed = config.and_then(|c| of(c, "main_modes")).unwrap_or(vec![SEPARATES, "dress"]);
            if wardrobe != "mixed" {
                let fits = |kind: &&str| {
                    let keys = KINDS.iter().find(|k| k.0 == *kind).map_or(&[][..], |k| k.1);
                    keys.iter().any(|key| {
                        let from = config.and_then(|c| of(c, key)).unwrap_or_else(|| values(key));
                        !profiled(key, from, wardrobe).is_empty()
                    })
                };
                let compatible: Vec<_> = allowed.iter().copied().filter(|k| fits(k)).collect();
                if !compatible.is_empty() {
                    allowed = compatible;
                }
            }
            let candidates: Vec<_> = allowed.into_iter().filter(|k| random.contains(k)).collect();
            let chosen = if concrete.is_empty() { choose(self.seed, "__clothing_mode__", &candidates) } else { None };
            let main = first.or(chosen);
            let shows = matches!(main, Some(SEPARATES | "dress")) || (main == Some("cosplay") && ["Casual Everyday", "Emo / Scene / Alt"].contains(&name));
            if lingerie && shows {
                let (yes, of) = if name == "Emo / Scene / Alt" { (1, 2) } else { (10, 100) };
                keep_lingerie = self.last(&format!("__archetype_lingerie_layer__{name}__{}", main.unwrap_or("None")), yes, of);
            }
            for key in COSPLAYS.iter().chain(&["cosplay_color"]) {
                self.drop_random(key);
            }
            match chosen {
                Some(kind) => keep.push(kind),
                None if !concrete.is_empty() => keep = concrete,
                None => return,
            }
        } else if !concrete.is_empty() || random.len() > 1 {
            let main = first.or_else(|| {
                let weight = |kind: &str| if ["lingerie", "cosplay"].contains(&kind) { 5 } else { 4 };
                let from: Vec<_> = random.iter().flat_map(|k| std::iter::repeat_n(*k, weight(k))).collect();
                choose(self.seed, "__clothing_mode__", &from)
            });
            let main = main.unwrap_or(SEPARATES);
            keep_lingerie = lingerie && [SEPARATES, "dress"].contains(&main) && self.last(&format!("__default_lingerie_layer__{main}"), 10, 100);
            keep = if concrete.is_empty() { vec![main] } else { concrete };
        } else {
            return;
        }
        for (kind, keys, more) in KINDS {
            if !keep.contains(&kind) && !(kind == "lingerie" && keep_lingerie) {
                for key in keys.iter().chain(more) {
                    self.drop_random(key);
                }
            }
        }
    }

    /// One costume, and nothing random over it that it may have already.
    fn around_costumes(&mut self) {
        let random: Vec<_> = COSPLAYS.into_iter().filter(|k| self.random(k)).collect();
        if COSPLAYS.iter().any(|k| self.fixed(k).is_some()) {
            random.iter().for_each(|k| self.drop_random(k));
        } else if random.len() > 1 {
            // Every costume has the same chance, however long its list is.
            let from: Vec<_> = random.iter().flat_map(|k| std::iter::repeat_n(*k, values(k).len().max(1))).collect();
            let chosen = choose(self.seed, "__cosplay_source__", &from);
            random.iter().filter(|k| Some(**k) != chosen).for_each(|k| self.drop_random(k));
        }
        let there = |w: &Self, k: &str| w.raw.contains_key(k);
        let (generic, franchise) = (there(self, COSPLAYS[0]), COSPLAYS[1..].iter().any(|k| there(self, k)));
        if generic || franchise {
            for key in ["hosiery", "outerwear", "outerwear_color", "belt", "belt_color", "footwear", "footwear_color", "hosiery_color"] {
                self.drop_random(key);
            }
        }
        if franchise {
            for part in ["scarf", "jewelry", "necklace", "earrings", "bracelet", "rings", "glasses", "bag"] {
                self.drop_random(&format!("accessories_{part}"));
            }
            self.drop_random("head_accessory");
            self.drop_random("armwear");
        }
    }

    fn one(&self, key: &str, all: Vec<&'static str>, g: Guides) -> Option<&'a str> {
        let (random, fixed) = (self.random(key), self.fixed(key));
        let looks = g.ethnicity.filter(|_| g.guided).and_then(|e| tables().ethnicity.get(e));
        if key == "scene_scenario" && random {
            return if self.last("scene_scenario__branch__", 1, 10) { self.choose(key, &all) } else { None };
        }
        if key == "eye_color" && g.guided && g.ethnicity.is_some() && fixed.is_none() {
            return self.choose(key, &looks.and_then(|l| of(l, key)).unwrap_or(all));
        }
        if fixed.is_none() && is_in(Some(key), "body_controls") {
            if let Some(from) = g.body.and_then(|b| tables().body.get(b)).and_then(|b| pool_of(b, key)) {
                return self.choose_or_none(key, &from);
            }
        }
        if !random {
            return fixed;
        }
        let config = g.clothes.and_then(|c| tables().clothes.get(c));
        let preferred = || config.and_then(|c| of(c, key));
        // Something that is there only now and then, and has a word for not being there.
        let sometimes = |yes: usize, absent: &'static str| {
            let there: Vec<_> = preferred().unwrap_or_else(|| all.clone()).into_iter().filter(|v| *v != absent).collect();
            if self.last(&format!("{key}__presence__"), yes, 100) && !there.is_empty() { self.choose(key, &there) } else { Some(absent) }
        };
        match key {
            "optical_effect" => self.choose_or_none(key, &pool("effects")),
            "body_type" => self.choose_or_none(key, &pool("heights")),
            "body_physique" => {
                let kind = self.choose("body_physique__family__", &list("physiques"));
                self.choose(key, &by("physique", kind).unwrap_or_default())
            }
            "neckline" => self.choose(key, &if g.wardrobe == "masculine" { list("necklines_masculine") } else { all }),
            "sleeve_length" => {
                let top = self.get("top_type").unwrap_or("");
                self.choose(key, &by("sleeves", Some(top)).unwrap_or(all))
            }
            _ if is_in(Some(key), "body_profile_fields") => self.choose(key, &profiled(key, all, g.anatomy)),
            "outerwear_wearing_style" => {
                let cape = self.get("outerwear") == Some("cape");
                let from: Vec<_> = list("outerwear_styles").into_iter().filter(|v| !cape || *v != "Off shoulders at elbows").collect();
                self.choose(key, &from)
            }
            "accessories_glasses" => sometimes(33, "no glasses"),
            "accessories_bag" => sometimes(40, "no bag"),
            "accessories_scarf" => sometimes(30, "no scarf"),
            "lingerie_type" if g.underneath => self.choose(key, &profiled(key, preferred().unwrap_or(all), g.wardrobe)),
            _ if g.clothes.is_some() && (COSPLAYS.contains(&key) || key == "cosplay_color") => None,
            _ if preferred().is_some() => {
                let from = preferred().unwrap_or_default();
                self.choose(key, &if is_in(Some(key), "clothes_profile_fields") { profiled(key, from, g.wardrobe) } else { from })
            }
            _ if g.guided && g.ethnicity.is_some() && is_in(Some(key), "guided_silent") => None,
            "skin_finish" if g.guided && g.ethnicity.is_some() => self.choose(key, &list("skin_neutral")),
            _ if looks.is_some_and(|l| l.contains_key(key)) => self.choose(key, &looks.and_then(|l| of(l, key)).unwrap_or_default()),
            _ if is_in(Some(key), "clothes_profile_fields") => self.choose(key, &profiled(key, all, g.wardrobe)),
            _ => self.choose(key, &all),
        }
    }

    /// Up to three, which must not be about the same thing.
    fn body_details(&mut self, body: Option<&str>, anatomy: &str) {
        let axis = |v: &str| word("body_axis", v);
        let (mut used, mut axes) = (HashSet::new(), HashSet::new());
        let mut note = |v: &'a str| {
            used.insert(v);
            axes.extend(axis(v));
        };
        for key in DETAILS {
            if let Some(v) = self.fixed(key) {
                self.out.insert(key, Some(v));
                note(v);
            }
        }
        let preferred = body.and_then(|b| tables().body.get(b)).and_then(|b| of(b, "body_details")).unwrap_or_default();
        for key in DETAILS.into_iter().filter(|k| self.fixed(k).is_none()).collect::<Vec<_>>() {
            let free = |v: &&'static str| !used.contains(*v) && axis(v).is_none_or(|a| !axes.contains(a));
            let mut from: Vec<_> = preferred.iter().copied().filter(free).collect();
            if from.is_empty() && self.random(key) {
                from = profiled(key, values(key), anatomy).into_iter().filter(free).collect();
            }
            let value = self.choose(&format!("{key}__coherent"), &from);
            self.out.insert(key, value);
            if let Some(v) = value {
                used.insert(v);
                axes.extend(axis(v));
            }
        }
    }

    /// Keeps most shorts short and most trousers long.
    fn bottoms(&mut self, clothes: Option<&str>, gender: Option<&str>) {
        if !self.first("__bottom_compatibility__", 85, 100) {
            return;
        }
        let (kind, length) = (self.get("bottom_type"), self.get("bottom_length"));
        let lengths = by("bottom_length", kind);
        if let (true, Some(from)) = (self.random("bottom_length"), &lengths) {
            let value = self.choose("bottom_length__compatible", from);
            self.out.insert("bottom_length", value);
        } else if let (true, Some(length)) = (self.random("bottom_type"), length) {
            if lengths.is_some_and(|l| l.contains(&length)) {
                return;
            }
            let wardrobe = clothing_profile(clothes).or_else(|| gender.and_then(|g| word("wardrobe", g))).unwrap_or("mixed");
            let from = values("bottom_type").into_iter().filter(|v| by("bottom_length", Some(v)).is_some_and(|l| l.contains(&length)));
            if let Some(v) = self.choose("bottom_type__compatible", &profiled("bottom_type", from.collect(), wardrobe)) {
                self.out.insert("bottom_type", Some(v));
            }
        }
    }

    fn hair(&mut self) {
        if !self.first("__hair_compatibility__", 75, 100) {
            return;
        }
        const TIED: [&str; 9] = ["braided hair", "dreadlocks", "twin braids", "French braid", "high ponytail", "low ponytail", "high bun", "low bun", "space buns"];
        const SHORT: [&str; 3] = ["cropped hair", "short hair", "chin-length hair"];
        const LONG: [&str; 4] = ["medium-long hair", "long hair", "very long hair", "waist-length hair"];
        const COMPACT: [&str; 4] = ["pixie cut", "fade haircut", "buzz cut", "crew cut"];
        let has = |list: &[&str], v: Option<&str>| v.is_some_and(|v| list.contains(&v));
        let (mut style, mut length) = (self.get("hair_style"), self.get("hair_length"));
        let without = |key: &str, gone: &[&str]| -> Vec<_> { values(key).into_iter().filter(|v| !gone.contains(v)).collect() };
        if has(&TIED, style) && has(&SHORT, length) {
            if self.random("hair_length") {
                length = self.choose("hair_length__style_compatible", &["shoulder-length hair", "medium-long hair", "long hair", "very long hair"]);
                self.out.insert("hair_length", length);
            } else if self.random("hair_style") {
                style = self.choose("hair_style__length_compatible", &without("hair_style", &TIED));
                self.out.insert("hair_style", style);
            }
        }
        if has(&COMPACT, self.get("hair_cut")) && has(&LONG, length) {
            if self.random("hair_length") {
                length = self.choose("hair_length__cut_compatible", &SHORT);
                self.out.insert("hair_length", length);
            } else if self.random("hair_cut") {
                let cut = self.choose("hair_cut__length_compatible", &without("hair_cut", &COMPACT));
                self.out.insert("hair_cut", cut);
            }
        }
        if has(&["curly", "tightly curled", "coily"], self.get("hair_texture")) && style == Some("sleek straight styling") {
            if self.random("hair_style") {
                const CURLY: [&str; 9] =
                    ["loose hair", "defined curls", "messy textured styling", "braided hair", "dreadlocks", "high ponytail", "low ponytail", "high bun", "low bun"];
                let style = self.choose("hair_style__texture_compatible", &CURLY);
                self.out.insert("hair_style", style);
            } else if self.random("hair_texture") {
                let texture = self.choose("hair_texture__style_compatible", &["straight", "silky straight", "slightly wavy"]);
                self.out.insert("hair_texture", texture);
            }
        }
        if self.get("bangs_style") == Some("long face-framing bangs") && length == Some("cropped hair") && self.random("bangs_style") {
            let bangs = self.choose("bangs_style__length_compatible", &["no bangs", "micro bangs", "straight bangs", "side-swept bangs", "wispy bangs", "choppy bangs"]);
            self.out.insert("bangs_style", bangs);
        }
        if self.random("head_accessory") && has(&TIED[..4], self.get("hair_style")) && self.first("head_accessory__loc_cuff_boost", 20, 100) {
            self.out.insert("head_accessory", Some("decorative metal braid and loc cuffs"));
        }
    }

    fn light_and_lens(&mut self) {
        if !self.random("lighting_style") || !self.first("__photo_compatibility__", 80, 100) {
            return;
        }
        const CHIAROSCURO: &str = "dramatic chiaroscuro lighting with sculpted highlights and deep shadows";
        let light = self.get("lighting_style").unwrap_or("");
        let clash = match self.get("optical_effect") {
            Some("high-contrast duotone") => ["hard flash", "split lighting", "neon lighting", "colored gel lighting", CHIAROSCURO].contains(&light),
            Some("infrared false-color") => ["neon lighting", "colored gel lighting"].contains(&light),
            _ => false,
        } || (matches!(self.get("lens_style"), Some("disposable camera look" | "cheap digital camera aesthetic"))
            && ["dramatic studio lighting", "split lighting", CHIAROSCURO, "colored gel lighting"].contains(&light));
        if clash {
            let light = self.choose("lighting_style__photo_compatible", &list("simple_light"));
            self.out.insert("lighting_style", light);
        }
    }

    /// No random hat on a costume with a hat, and no neckline on one with a jacket.
    fn costume_details(&mut self) {
        let costume = plain(&COSPLAYS.map(|k| self.get(k).unwrap_or("")).join(" ").to_lowercase());
        let has = |words: &[&str]| words.iter().any(|w| costume.contains(&format!(" {w} ")));
        const HATS: [&str; 20] = [
            "cap", "caps", "hat", "hats", "helmet", "helmets", "hood", "hoods", "crown", "crowns", "tiara", "veil", "bonnet", "headpiece", "headdress", "halo", "horns",
            "cat ears", "bunny ears", "animal ears",
        ];
        const JACKETS: [&str; 12] =
            ["jacket", "jackets", "coat", "coats", "blazer", "blazers", "uniform", "uniforms", "robe", "robes", "long sleeved", "sleeves"];
        if self.random("head_accessory") && has(&HATS) {
            self.out.insert("head_accessory", None);
        }
        if self.random("neckline") && has(&JACKETS) {
            self.out.insert("neckline", None);
        }
    }

    /// Framing, pose, camera and head, so that they can all be true in one picture.
    fn geometry(&mut self) {
        let (capture, scenario) = (self.get("capture_style"), self.get("scene_scenario"));
        let ride = is_in(scenario, "rides");
        let (random_frame, random_pose) = (self.random("portrait_style"), self.random("pose"));
        if random_frame {
            let usual = by("capture_framing", capture).unwrap_or_else(|| list("framing"));
            let pose = self.get("pose");
            let (allowed, otherwise): (&[&str], Vec<&'static str>) = if ride {
                (&TWO_LONG, list("framing_ride"))
            } else if is_in(pose, "poses_full") {
                (&TWO_LONG, FULL_FRAMINGS.to_vec())
            } else if is_in(pose, "poses_upper") {
                (&THREE_SHORT, THREE_SHORT.to_vec())
            } else if is_in(pose, "poses_mid") {
                (&THREE_LONG, THREE_LONG.to_vec())
            } else {
                (&usual, Vec::new())
            };
            let from: Vec<_> = usual.iter().copied().filter(|v| allowed.contains(v)).collect();
            let frame = self.choose("portrait_style__pose_compatible", if from.is_empty() { &otherwise } else { &from });
            self.out.insert("portrait_style", frame);
        }
        let frame = self.get("portrait_style");
        let close = frame.is_some_and(|f| CLOSE.contains(&f));
        let upper = || -> Vec<_> { values("pose").into_iter().filter(|v| is_in(Some(v), "poses_upper")).collect() };
        if random_pose {
            if close {
                self.out.insert("pose", None);
            } else if frame == Some("bust portrait") && !(random_frame && is_in(self.get("pose"), "poses_upper")) {
                let pose = self.choose(if random_frame { "pose__random_bust_compatible" } else { "pose__bust_compatible" }, &upper());
                self.out.insert("pose", pose);
            }
            let side = is_in(self.get("pose"), "poses_side");
            if side && !self.random("camera_direction") && matches!(self.get("camera_direction"), Some(FRONT | "back view")) {
                let from: Vec<_> = values("pose").into_iter().filter(|v| !is_in(Some(v), "poses_side")).collect();
                let pose = self.choose("pose__horizontal_compatible", &from);
                self.out.insert("pose", pose);
            }
        }

        let compositions = by("capture_composition", capture);
        if let (true, Some(from)) = (self.random("shot_composition"), &compositions) {
            let value = self.choose("shot_composition__capture_compatible", from);
            self.out.insert("shot_composition", value);
        }
        if let (true, Some(from)) = (self.random("lens_style"), by("capture_lens", capture)) {
            let value = self.choose("lens_style__capture_compatible", &from);
            self.out.insert("lens_style", value);
        }
        if self.random("lighting_style") && is_in(capture, "natural_captures") {
            let value = self.choose("lighting_style__capture_compatible", &list("natural_light"));
            self.out.insert("lighting_style", value);
        }
        if self.random("camera_direction") {
            let pose = self.get("pose");
            let from = if is_in(scenario, "car") {
                "directions_car"
            } else if ride {
                "directions_moving"
            } else if is_in(pose, "poses_side") {
                "directions_side"
            } else if is_in(pose, "poses_front") {
                "directions_front"
            } else if is_in(pose, "poses_moving") {
                "directions_moving"
            } else {
                "directions"
            };
            let value = self.choose("camera_direction__pose_compatible", &list(from));
            self.out.insert("camera_direction", value);
        }
        if self.random("camera_angle") {
            let from = if ride {
                "angles_ride"
            } else if close || frame == Some("bust portrait") {
                "angles_close"
            } else {
                "angles"
            };
            let place = self.get("shot_composition");
            let from: Vec<_> = list(from).into_iter().filter(|a| !pulls(Some(a), place)).collect();
            let value = self.choose("camera_angle__framing_compatible", &from);
            self.out.insert("camera_angle", value);
        }
        let angle = self.get("camera_angle");
        if self.random("shot_composition") && pulls(angle, self.get("shot_composition")) {
            let from = compositions.unwrap_or_else(|| values("shot_composition")).into_iter().filter(|c| !pulls(angle, Some(c))).collect::<Vec<_>>();
            if let Some(v) = self.choose("shot_composition__vertical_compatible", &from) {
                self.out.insert("shot_composition", Some(v));
            }
        }
        if self.random("head_direction") {
            const ASIDE: &str = "glancing slightly to one side";
            match self.get("camera_direction") {
                Some("back view") => {
                    self.out.insert("head_direction", None);
                }
                Some(REAR) => {
                    let value = self.choose("head_direction__rear_compatible", &[LOOK_BACK, LOOK_BACK, LOOK_BACK, LEVEL, ASIDE]);
                    self.out.insert("head_direction", value);
                }
                _ if self.get("head_direction") == Some(LOOK_BACK) => {
                    let value = self.choose("head_direction__forward_compatible", &[LEVEL, "head tilted slightly", "looking upward", "looking downward", ASIDE]);
                    self.out.insert("head_direction", value);
                }
                _ => {}
            }
        }
    }

    /// A composition fills what was not picked, around what was.
    fn compose(&mut self, name: &str) {
        let Some(config) = tables().composition.get(name) else { return };
        let mine = |w: &Self, key: &str| w.fixed(key).is_none();
        let dice = |what: &str| format!("composition_archetype__{name}__{what}");
        let from = |key: &str| of(config, key).unwrap_or_default();
        if let Some(v) = self.fixed(EYES) {
            self.out.insert(EYES, Some(v));
        }
        for key in ["pose", "portrait_style", "camera_direction", "camera_angle", "shot_composition", "head_direction", EYES] {
            if mine(self, key) {
                let value = self.choose_or_none(&dice(key), &pool_of(config, key).unwrap_or_default());
                self.out.insert(key, value);
            }
        }

        let pose = self.get("pose");
        if mine(self, "portrait_style") {
            let fit = if is_in(pose, "poses_full") {
                Some(("pose_visible_framing", &TWO_LONG[..], &FULL_FRAMINGS))
            } else if is_in(pose, "poses_upper") {
                Some(("upper_body_framing", &THREE_SHORT[..], &THREE_SHORT))
            } else if is_in(pose, "poses_mid") {
                Some(("mid_body_framing", &THREE_LONG[..], &THREE_LONG))
            } else {
                None
            };
            if let Some((what, allowed, otherwise)) = fit {
                let fitting: Vec<_> = from("portrait_style").into_iter().filter(|v| allowed.contains(v)).collect();
                let value = self.choose(&dice(what), if fitting.is_empty() { otherwise } else { &fitting });
                self.out.insert("portrait_style", value);
            }
        }
        let poses = |what: &str, side: &str, want: bool, w: &Self| {
            let fitting: Vec<_> = from("pose").into_iter().filter(|v| is_in(Some(v), side) == want).collect();
            w.choose(&dice(what), &fitting)
        };
        let frame = self.get("portrait_style");
        if mine(self, "pose") && !mine(self, "portrait_style") {
            if frame.is_some_and(|f| CLOSE.contains(&f)) {
                self.out.insert("pose", None);
            } else if frame == Some("bust portrait") && !is_in(self.get("pose"), "poses_upper") {
                let value = poses("bust_pose", "poses_upper", true, self);
                self.out.insert("pose", value);
            }
        }
        if mine(self, "pose") && !mine(self, "camera_direction") && self.get("camera_direction") == Some(FRONT) && is_in(self.get("pose"), "poses_side") {
            let value = poses("front_readable_pose", "poses_side", false, self);
            self.out.insert("pose", value);
        }

        let (angle, place) = (self.get("camera_angle"), self.get("shot_composition"));
        if pulls(angle, place) {
            if mine(self, "shot_composition") {
                let fitting: Vec<_> = from("shot_composition").into_iter().filter(|c| !pulls(angle, Some(c))).collect();
                let value = self.choose(&dice("vertical_placement"), &fitting);
                self.out.insert("shot_composition", value);
            } else if mine(self, "camera_angle") {
                let fitting: Vec<_> = from("camera_angle").into_iter().filter(|a| !pulls(Some(a), place)).collect();
                let value = self.choose(&dice("vertical_angle"), &fitting).or(Some("at eye level"));
                self.out.insert("camera_angle", value);
            }
        }

        // From behind, the head has to turn before the eyes can meet the camera.
        let rear = self.get("camera_direction") == Some(REAR);
        let my_head = mine(self, "head_direction");
        if rear && matches!(self.get(EYES), Some(AT_CAMERA | PAST_CAMERA)) {
            if my_head {
                self.out.insert("head_direction", Some(LOOK_BACK));
            } else if self.get("head_direction") != Some(LOOK_BACK) && mine(self, EYES) {
                const AWAY: [&str; 3] = ["eyes focused into the distance", "eyes focused toward the subject's left", "eyes focused toward the subject's right"];
                let value = self.choose(&dice("rear_away_focus"), &AWAY);
                self.out.insert(EYES, value);
            }
        } else if !rear && my_head && self.get("head_direction") == Some(LOOK_BACK) {
            let fitting: Vec<_> = from("head_direction").into_iter().filter(|v| *v != LOOK_BACK).collect();
            let value = self.choose(&dice("forward_head"), &fitting).or(Some(LEVEL));
            self.out.insert("head_direction", value);
        }
        if !rear && my_head && self.get(EYES) == Some(AT_CAMERA) {
            let angle = self.get("camera_angle");
            if is_in(angle, "angles_high") {
                self.out.insert("head_direction", Some("looking upward"));
            } else if is_in(angle, "angles_low") {
                self.out.insert("head_direction", Some("looking downward"));
            }
        }
    }

    fn hands_covered(&self) -> bool {
        ["armwear", COSPLAYS[0], COSPLAYS[1], COSPLAYS[2]].iter().filter_map(|k| self.get(k)).any(|v| {
            let mut v = v.to_lowercase();
            for free in list("hands_free") {
                v = v.replace(free, "");
            }
            list("hands_covered").iter().any(|c| v.contains(c))
        })
    }

    /// How likely random shoes are, in percent.
    fn shoes_seen(&self) -> usize {
        let frame = self.get("portrait_style");
        if frame.is_some_and(|f| CLOSE.contains(&f)) {
            return 0;
        }
        let mut percent = frame.and_then(|f| tables().shoes.get(f).copied()).unwrap_or(tables().shoes_usual);
        let pose = self.get("pose");
        if is_in(pose, "shoes_seen") {
            percent = percent.max(90);
        } else if is_in(pose, "shoes_half_seen") {
            percent = percent.max(70);
        }
        if self.get("hosiery").is_some_and(|h| h != "bare legs") {
            percent = (percent + 5).min(98);
        }
        match self.get("camera_angle") {
            Some("from a pronounced low angle, with the camera positioned below the subject") => percent.min(8),
            Some("from an extreme worm's-eye angle at ground level, with the camera looking sharply upward") => percent.max(90),
            Some("from a pronounced high angle, with the camera positioned above the subject") => (percent + 20).min(98),
            Some("from an overhead bird's-eye angle, with the camera looking straight down") => percent.max(90),
            _ => percent.min(100),
        }
    }

    fn neckline_is_in_the_name(&self) -> bool {
        let garments = [COSPLAYS[1], COSPLAYS[2], COSPLAYS[0], "dress_type", "sleepwear_type", "lingerie_type", "top_type"];
        let text = garments.map(|k| self.get(k).unwrap_or("")).join(" ").to_lowercase();
        const NAMES: [&str; 11] =
            ["neckline", "crew-neck", "v-neck", "turtleneck", "collar", "halter", "off-shoulder", "strapless", "bandeau", "corset", "one-shoulder"];
        NAMES.iter().any(|n| text.contains(n))
    }

    fn light_and_place(&mut self) {
        let (light, scenario, setting) = (self.get("lighting_style"), self.get("scene_scenario"), self.get("setting"));
        let Some(light) = light else { return };
        if self.random("lighting_style") {
            let family = family(scenario.or(setting));
            if !light_fits(family, light) {
                let from: Vec<_> = values("lighting_style").into_iter().filter(|l| light_fits(family, l)).collect();
                if let Some(v) = self.choose(&format!("lighting_style__environment__{family}"), &from) {
                    self.out.insert("lighting_style", Some(v));
                }
            }
            return;
        }
        let key = if scenario.is_some() { "scene_scenario" } else { "setting" };
        if self.random(key) {
            let from: Vec<_> = values(key).into_iter().filter(|v| light_fits(family(Some(v)), light)).collect();
            if let Some(v) = self.choose(&format!("{key}__lighting_compatible"), &from) {
                self.out.insert(key, Some(v));
            }
        }
    }

    fn eyes_and_mouth(&mut self) {
        let mut eyes = self.fixed(EYES).or(self.get(EYES));
        if eyes.is_none() && self.random(EYES) {
            eyes = self.choose(EYES, &self.looks_at());
        }
        self.out.insert(EYES, eyes);
        let mouth = self.simple(MOUTH, || by("mouth", self.get("expression")).unwrap_or_else(|| list("mouth")));
        self.out.insert(MOUTH, mouth);
    }

    fn looks_at(&self) -> Vec<&'static str> {
        let action = ["scene_scenario", "pose"].map(|k| self.get(k).unwrap_or("")).join(" ").to_lowercase();
        let has = |words: &[&str]| words.iter().any(|w| action.contains(w));
        const HELD: &str = "eyes focused on the object held in the hands";
        const PERSON: &str = "eyes focused on a nearby person";
        const OBJECT: &str = "eyes focused on a nearby object";
        const FAR: &str = "eyes focused into the distance";
        if has(&["reading", "newspaper", "book", "phone", "smartphone", "clipboard", "camera", "letter", "menu", "map", "object held", "holding"]) {
            vec![HELD, HELD, HELD, OBJECT]
        } else if has(&["conversation", "companions", "speaking", "talking", "greeting", "handshake", "interview", "small group", "another person"]) {
            vec![PERSON, PERSON, PAST_CAMERA]
        } else if has(&["driving", "bicycle", "cycling", "skateboard", "horse", "walking", "running", "moving through", "crossing"]) {
            vec![FAR, FAR, OBJECT]
        } else {
            vec![AT_CAMERA, AT_CAMERA, PAST_CAMERA, PERSON, OBJECT, FAR, "eyes focused toward the subject's left", "eyes focused toward the subject's right"]
        }
    }
}

/// A look that is made for one gender keeps to its own wardrobe.
fn clothing_profile(clothes: Option<&str>) -> Option<&'static str> {
    match field("clothing_archetype")?.tag(clothes?) {
        'm' => Some("masculine"),
        'f' => Some("feminine"),
        _ => None,
    }
}

/// Whether the camera's height and the place in the frame pull the same way.
fn pulls(angle: Option<&str>, place: Option<&str>) -> bool {
    (place == Some(HIGH_IN_FRAME) && is_in(angle, "angles_high")) || (place == Some(LOW_IN_FRAME) && is_in(angle, "angles_low"))
}

#[derive(Clone, Copy)]
struct Guides<'g> {
    guided: bool,
    ethnicity: Option<&'g str>,
    body: Option<&'g str>,
    clothes: Option<&'g str>,
    anatomy: &'g str,
    wardrobe: &'g str,
    /// Random underwear goes below something else.
    underneath: bool,
}
