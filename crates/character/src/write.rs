//! Turns the decided fields into sentences. The order matters to Krea 2: who it is, what
//! happens and how the camera sees it come first, clothes and details later.

use crate::tables::{by, field, is_in, word};
use crate::{Person, EYES, MOUTH};

fn article(phrase: &str) -> &'static str {
    match phrase.trim().chars().next() {
        Some(c) if "aeiou".contains(c.to_ascii_lowercase()) => "an",
        _ => "a",
    }
}

/// "a red coat", "an apron".
fn one(phrase: &str) -> String {
    format!("{} {phrase}", article(phrase))
}

fn join(items: &[String]) -> String {
    match items {
        [] => String::new(),
        [one] => one.clone(),
        [one, two] => format!("{one} and {two}"),
        [most @ .., last] => format!("{}, and {last}", most.join(", ")),
    }
}

fn stop(text: &str) -> String {
    let text = text.trim();
    if text.is_empty() || text.ends_with(['.', '!', '?']) { text.to_string() } else { format!("{text}.") }
}

struct Writer<'p>(&'p Person);

impl<'p> Writer<'p> {
    fn get(&self, key: &str) -> Option<&'p str> {
        self.0.get(key).map(String::as_str).filter(|v| !v.is_empty())
    }

    /// The values of these fields, as they are.
    fn all(&self, keys: &[&str]) -> Vec<String> {
        keys.iter().filter_map(|k| self.get(k)).map(str::to_string).collect()
    }

    fn coloured(&self, item: &str, color: &str) -> Option<String> {
        let item = self.get(item)?;
        if ["bare feet", "bare legs", "no visible belt"].contains(&item) || is_in(Some(item), "fixed_color") {
            return Some(item.to_string());
        }
        // Said twice, or the shorts become long.
        let whole = word("garment", item).unwrap_or(item).replace("pajama short set", "pajama set with short pajama shorts");
        Some(self.get(color).map_or(whole.clone(), |c| format!("{c} {whole}")))
    }

    fn bottom(&self) -> Option<String> {
        let mut kind = self.get("bottom_type")?;
        let length = self.get("bottom_length").filter(|_| !is_in(Some(kind), "one_piece"));
        if length.is_some() && ["mini skirt", "long skirt"].contains(&kind) {
            kind = "skirt";
        }
        Some([length, self.get("bottom_color"), Some(kind)].into_iter().flatten().collect::<Vec<_>>().join(" "))
    }

    fn introduction(&self, text: &str, guided: bool) -> String {
        let media = self.get("media_type").unwrap_or("image");
        let intro = word("media", media).unwrap_or(media);
        let (phrase, first) = match self.get("optical_effect") {
            Some("selective-color monochrome") => (format!("selectively colorized monochrome {intro}"), "selectively"),
            Some(effect) => (format!("\"{effect}\" {intro}"), effect),
            None => (intro.to_string(), intro),
        };
        let first = if article(first) == "an" { "An" } else { "A" };
        let framing = self.get("portrait_style").unwrap_or("portrait");
        let portrait = match self.get("capture_style") {
            None => framing.to_string(),
            Some(capture) if framing == "portrait" => format!("{capture} portrait"),
            Some(capture) => format!("{} {capture} portrait", framing.strip_suffix(" portrait").unwrap_or(framing)),
        };
        let gender = self.get("gender").unwrap_or("person");
        let gender = word("subject", gender).unwrap_or(gender);
        let subject = self.get("origin_age").map_or(gender.to_string(), |age| format!("{age} {gender}"));

        let mut parts = vec![format!("{first} {phrase}, {portrait} of {}", one(&subject))];
        parts.extend(by("media_style", Some(media)).unwrap_or_default().into_iter().map(str::to_string));
        parts.push(text.to_string());
        if let Some(from) = self.get("origin_ethnicity") {
            parts.push(match word("ethnicity", from).filter(|_| guided) {
                Some(face) => face.replace("{eye_color}", self.get("eye_color").unwrap_or("brown")),
                None => from.to_string(),
            });
        }
        let parts: Vec<_> = parts.iter().map(|p| p.trim().trim_matches(',')).filter(|p| !p.is_empty()).collect();
        stop(&parts.join(", "))
    }

    fn scene(&self) -> Vec<String> {
        let (scenario, pose, mood) = (self.get("scene_scenario"), self.get("pose"), self.get("pose_mood"));
        let (setting, head, eyes) = (self.get("setting"), self.get("head_direction"), self.get(EYES));
        let mut out = Vec::new();
        if [scenario, pose, mood, setting, head, eyes].iter().any(Option::is_some) {
            let mut s = format!("The subject is {}", scenario.or(pose).unwrap_or("shown"));
            if let Some(mood) = mood {
                let bare = mood.ends_with("energy") || mood.ends_with("composure");
                s += &format!(", with {}", if bare { mood.to_string() } else { one(mood) });
            }
            if let (Some(setting), None) = (setting, scenario) {
                s += &format!(", {setting}");
            }
            if let Some(head) = head {
                s += &if head.starts_with("head ") { format!(", with the subject's {head}") } else { format!(", while {head}") };
            }
            if let Some(eyes) = eyes {
                s += &format!(", with their {eyes}");
            }
            out.push(stop(&s));
        }
        let camera: Vec<_> = [
            self.get("camera_direction").map(one),
            self.get("camera_angle").map(|v| format!("photographed {v}")),
            self.get("shot_composition").map(|v| format!("framed with {v}")),
            self.get("lens_style").map(|v| format!("with {}", one(v))),
            self.light(),
        ]
        .into_iter()
        .flatten()
        .collect();
        if !camera.is_empty() {
            out.push(stop(&format!("The image uses {}", camera.join(", "))));
        }
        out
    }

    fn light(&self) -> Option<String> {
        let light = self.get("lighting_style")?;
        let place = self.get("scene_scenario").or(self.get("setting")).and_then(|p| word("place", p));
        Some(match (place, light) {
            (Some("daylit_interior" | "enclosed_interior"), "overcast daylight") => "lit by soft diffuse overcast daylight".into(),
            (Some("daylit_interior" | "enclosed_interior"), "golden-hour light") => "lit by warm golden-hour daylight".into(),
            (Some("daylit_interior" | "enclosed_interior"), _) => format!("lit by {light}"),
            _ => format!("under {light}"),
        })
    }

    fn body(&self, guided: bool) -> Vec<String> {
        let mut out = Vec::new();
        let body = self.all(&[
            "body_physique", "body_feminine_curves", "body_hair", "bust", "butt_shape", "thigh_shape", "body_detail_1", "body_detail_2", "body_detail_3",
        ]);
        let height = self.get("body_type").map(|h| match h {
            "person with dwarfism" => "The subject is a person with dwarfism".to_string(),
            "average height" => "The subject is of average height".to_string(),
            _ => format!("The subject is {h}"),
        });
        match (height, body.is_empty()) {
            (Some(height), true) => out.push(stop(&height)),
            (Some(height), false) => out.push(stop(&format!("{height}, with {}", join(&body)))),
            (None, false) => out.push(stop(&format!("The subject has {}", join(&body)))),
            (None, true) => {}
        }

        let guided = guided && self.get("origin_ethnicity").is_some();
        let face: Vec<_> = [
            ("skin_finish", ""),
            ("expression", ""),
            (MOUTH, ""),
            ("eye_expression", " gaze"),
            ("face_shape", " face"),
            ("jawline", ""),
            ("chin_shape", ""),
            ("eye_shape", " eyes"),
            ("eye_color", " eyes"),
            ("eyelashes", ""),
            ("eyebrows", ""),
            ("nose_shape", ""),
            ("lip_shape", ""),
            ("facial_hair", ""),
        ]
        .into_iter()
        .filter(|(key, _)| !(guided && *key == "eye_color"))
        .filter_map(|(key, noun)| Some(format!("{}{noun}", self.get(key)?)))
        .collect();
        if !face.is_empty() {
            out.push(stop(&format!("Facial features include {}", join(&face))));
        }
        let hair = self.hair();
        if !hair.is_empty() {
            out.push(stop(&format!("The subject has {}", join(&hair))));
        }
        out
    }

    /// Without saying the same thing twice, as in "straight hair, straight".
    fn hair(&self) -> Vec<String> {
        let mut all = Vec::new();
        let look = self.all(&["hair_texture", "hair_color"]);
        if !look.is_empty() {
            all.push(format!("{} hair", look.join(" ")));
        }
        all.extend(self.all(&["hair_style", "hair_cut", "hair_length", "bangs_style"]));
        let words = |v: &str| -> Vec<String> {
            v.to_lowercase().split(|c: char| !c.is_ascii_lowercase() && !c.is_ascii_digit()).filter(|w| !w.is_empty()).map(str::to_string).collect()
        };
        let mut out: Vec<(Vec<String>, String)> = Vec::new();
        for value in all {
            let mut said = words(&value);
            let with_hair = said.iter().any(|w| w == "hair");
            said.retain(|w| w != "hair");
            match out.iter_mut().find(|(s, _)| *s == said) {
                Some((_, old)) if with_hair && !words(old).iter().any(|w| w == "hair") => *old = value,
                Some(_) => {}
                None => out.push((said, value)),
            }
        }
        out.into_iter().map(|(_, value)| value).collect()
    }

    fn clothes(&self) -> Vec<String> {
        let franchise = self.get("cosplay_franchise_western").or(self.get("cosplay_franchise_asian"));
        let mut cosplay = self.coloured("cosplay_type", "cosplay_color");
        let mut dress = self.coloured("dress_type", "dress_color");
        let mut lingerie = self.coloured("lingerie_type", "lingerie_color");
        let mut sleepwear = self.coloured("sleepwear_type", "sleepwear_color");
        let mut top = self.coloured("top_type", "top_color");
        let mut bottom = self.bottom();
        let footwear = self.coloured("footwear", "footwear_color");
        let hosiery = self.coloured("hosiery", "hosiery_color");

        let neck = self.all(&["neckline", "sleeve_length"]);
        if let (Some(top), false) = (&mut top, neck.is_empty()) {
            *top += &format!(" with {}", join(&neck));
        } else if let Some(neckline) = self.get("neckline") {
            if let Some(garment) = [&mut dress, &mut sleepwear, &mut lingerie, &mut cosplay].into_iter().find_map(|g| g.as_mut()) {
                *garment += &format!(" with {neckline}");
            }
        }

        // What is cut for a bust must not make the model invent one.
        let chest = self.get("bust").unwrap_or("");
        if matches!(self.get("gender"), Some("man" | "male" | "transgender man" | "androgynous femboy"))
            && (chest.contains("male") || chest.contains("masculine") || chest == "flat chest")
        {
            let garments = [
                ("top_type", &mut top), ("dress_type", &mut dress), ("sleepwear_type", &mut sleepwear), ("lingerie_type", &mut lingerie), ("cosplay_type", &mut cosplay),
            ];
            let feminine = |key: &str| field(key).zip(self.get(key)).is_some_and(|(f, v)| f.tag(v) == 'f');
            if let Some(garment) = garments.into_iter().find_map(|(key, g)| g.as_mut().filter(|_| feminine(key))) {
                *garment += ", tailored over the flat masculine pectoral chest with a straight unshaped bodice";
            }
        }

        let costume = franchise.is_some() || cosplay.is_some();
        let (mut hosiery_said, mut footwear_said) = (false, false);
        if let Some(hosiery) = hosiery.as_deref().filter(|h| *h != "bare legs" && !costume) {
            let kind = self.get("bottom_type");
            let trousers = is_in(kind, "trousers");
            let length = self.get("bottom_length").unwrap_or(if matches!(kind, Some("culottes" | "capri pants")) { "mid-length" } else { "long" });
            // Under long legs there is only a narrow gap to see them in.
            let (garment, legs, ends) = if dress.is_some() {
                (dress.as_mut().filter(|_| is_in(self.get("dress_type"), "outfit_with_legs")), "its trouser legs", "cuffs")
            } else if trousers {
                (bottom.as_mut().filter(|_| ["mid-length", "long"].contains(&length)), "the trousers", "trouser hems")
            } else {
                (bottom.as_mut().filter(|_| is_in(kind, "one_piece")), "its trouser legs", "cuffs")
            };
            if let Some(garment) = garment {
                hosiery_said = true;
                *garment += &if legs == "the trousers" && length == "mid-length" {
                    format!(", with {hosiery} worn underneath and visible below the trouser hems")
                } else if let Some(shoes) = &footwear {
                    footwear_said = true;
                    format!(", with {hosiery} worn fully underneath {legs} and visible only in the narrow gap between the {ends} and {shoes}")
                } else {
                    format!(", with {hosiery} worn fully underneath {legs} and visible only in a narrow band below the {ends} at the ankles")
                };
            }
        }

        // Only one main garment counts.
        let below = lingerie.clone();
        let mut only_lingerie = false;
        let mut items = Vec::new();
        if let Some(costume) = franchise {
            let start = if costume.starts_with("A ") || costume.starts_with("An ") { 1 } else { 0 };
            items.push(costume[..start].to_lowercase() + &costume[start..]);
        } else if let Some(garment) = cosplay.or(dress) {
            items.push(garment);
        } else if top.is_some() || bottom.is_some() {
            match (top, bottom) {
                (Some(top), Some(bottom)) if is_in(self.get("bottom_type"), "one_piece") => {
                    items.extend([bottom, format!("{top} worn over the one-piece outfit")]);
                }
                (top, bottom) => items.extend(top.into_iter().chain(bottom)),
            }
        } else if let Some(garment) = lingerie {
            only_lingerie = true;
            items.push(garment);
        } else {
            items.extend(sleepwear);
        }
        let dressed = !items.is_empty();
        items.extend(self.coloured("belt", "belt_color").filter(|v| v != "no visible belt"));
        items.extend(footwear.filter(|_| !footwear_said));
        items.extend(hosiery.filter(|_| !hosiery_said));
        items.extend(self.get("accessories_scarf").filter(|v| *v != "no scarf").map(str::to_string));
        items.extend(self.get("neckwear").filter(|v| *v != "no neckwear").map(str::to_string));

        let mut clauses = Vec::new();
        let mut glimpse = None;
        if !items.is_empty() {
            clauses.push(format!("wearing {}", join(&items)));
        }
        if let Some(below) = below.filter(|_| dressed && !only_lingerie) {
            match self.get("clothing_archetype") {
                Some("Emo / Scene / Alt") => clauses.push(format!("with {below} visibly layered beneath the clothes")),
                Some("Casual Everyday") => clauses.push(format!("with {below} subtly peeking from beneath the clothes")),
                _ => {
                    let below = if below.contains("bra straps") { below } else { one(&below) };
                    glimpse = Some(format!("Through the small parts that protrude from the clothing, one can guess {below} beneath the clothes"));
                }
            }
        }
        let outfit = clauses.join(", ");

        let mut out = Vec::new();
        let coat = self.coloured("outerwear", "outerwear_color").map(|c| one(&c.replace(" layer", "")));
        let kind = self.get("outerwear").unwrap_or("");
        let style = self.get("outerwear_wearing_style").unwrap_or("Properly worn");
        let carried = style == "Carried over one shoulder";
        let coat = coat.map(|coat| {
            let over = if dressed { " over the outfit" } else { "" };
            match (kind, style) {
                ("cape", "Properly worn") => {
                    let fall = if dressed { "over the outfit" } else { "down the back" };
                    format!("The subject wears {coat}{over}. The cape is fastened securely around both shoulders and hangs evenly {fall}")
                }
                ("cape", "Draped over shoulders") => format!("The subject has {coat} draped evenly over both shoulders and hanging freely down the back"),
                ("cape", "Off shoulders at elbows") => {
                    format!("The subject wears {coat} deliberately slipped low from both shoulders and gathered symmetrically around the upper arms")
                }
                (_, "Draped over shoulders") => {
                    format!("The subject has {coat} draped evenly over both shoulders like a cape, with both arms outside its sleeves")
                }
                (_, "Off shoulders at elbows") => {
                    format!("The subject wears {coat} deliberately slipped off both shoulders, with its sleeves gathered symmetrically around the elbows")
                }
                _ if carried => format!("The subject carries {coat} casually over one shoulder instead of wearing it"),
                _ => format!(
                    "The subject wears {coat}{over}. The {kind} is worn conventionally, fully covering both shoulders, with both arms completely inside its sleeves"
                ),
            }
        });
        match coat {
            Some(coat) if !carried => {
                out.push(coat);
                if !outfit.is_empty() {
                    out.push(match style {
                        "Draped over shoulders" => {
                            format!("Beneath the draped {kind}, the subject is {outfit}, visible through the open front and wherever naturally uncovered")
                        }
                        "Off shoulders at elbows" => format!("Beneath the lowered {kind}, the subject is {outfit}"),
                        _ => format!("Beneath the {kind}, the subject is {outfit}, visible only where naturally exposed"),
                    });
                }
                out.extend(glimpse);
            }
            coat => {
                if !outfit.is_empty() {
                    out.push(format!("This subject is {outfit}"));
                }
                out.extend(glimpse);
                out.extend(coat);
            }
        }
        out
    }

    fn jewelry(&self) -> Option<String> {
        let general = self.get("accessories_jewelry");
        let tone = general.filter(|g| ["gold-toned jewelry", "silver-toned jewelry"].contains(g)).and_then(|g| g.strip_suffix(" jewelry"));
        let toned = |v: &str| match tone {
            Some(tone) if !["gold", "silver", "pearl", "ribbon", "lace", "leather", "kandi"].iter().any(|m| v.to_lowercase().contains(m)) => format!("{tone} {v}"),
            _ => v.to_string(),
        };
        let piece = |key: &str, none: &str| self.get(key).filter(|v| *v != none);
        let mut out = Vec::new();
        out.extend(piece("accessories_necklace", "no necklace").map(|v| match v {
            "soft ribbon choker" | "lace choker" => format!("a plain pendant-free {v} around the neck"),
            "layered necklaces" => format!("{} around the neck", toned(v)),
            _ => format!("{} around the neck", one(&toned(v))),
        }));
        out.extend(piece("accessories_earrings", "no earrings").map(|v| match v {
            "cross earrings" => format!("small {} on the ears", toned("cross-shaped earrings")),
            _ => format!("{} on the ears", toned(v)),
        }));
        out.extend(piece("accessories_bracelet", "no bracelet").map(|v| format!("{} at the wrists", toned(v))));
        out.extend(piece("accessories_rings", "no rings").map(|v| format!("{} on the fingers", toned(v))));
        if out.is_empty() { general.map(str::to_string) } else { Some(join(&out)) }
    }

    fn accessories(&self) -> Vec<String> {
        let mut worn: Vec<_> = self.all(&["head_accessory", "accessories_glasses", "armwear"]);
        worn.retain(|v| !["no head accessory", "no glasses", "no armwear"].contains(&v.as_str()));
        worn.extend(self.jewelry());
        let mut out = Vec::new();
        if !worn.is_empty() {
            out.push(format!("This subject is wearing {}", join(&worn)));
        }
        out.extend(self.get("accessories_bag").filter(|v| *v != "no bag").map(|v| format!("This subject is carrying {v}")));
        out
    }
}

pub fn prompt(person: &Person, text: &str, guided: bool, real: bool) -> String {
    let w = Writer(person);
    let mut out = vec![w.introduction(text, guided)];
    out.extend(w.scene());
    out.extend(w.body(guided));
    out.extend(w.clothes().iter().chain(&w.accessories()).map(|s| stop(s)));
    let styling = w.all(&["makeup_eye", "makeup_lips", "makeup_complexion", "nail_style", "tattoo_style"]);
    if !styling.is_empty() {
        out.push(stop(&format!("Styling details include {}", join(&styling))));
    }
    if real {
        let directed = matches!(w.get("capture_style"), Some("glamour" | "editorial" | "cinematic" | "fashion" | "beauty" | "dramatic"));
        out.extend(word("realism", if directed { "directed" } else { "natural" }).map(stop));
    }
    out.join(" ")
}
