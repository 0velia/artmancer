//! The panel that describes a person: what is picked stays, the dice decide the rest.
//! The words and rules are those of Character Architect, in the crate `character`.

use character::{choices, Order, Person, Pick, EYES, MOUTH};
use eframe::egui::{self, Align, FontId, Layout, Margin, Rect, RichText, Sense, Vec2};
use serde::{Deserialize, Serialize};

use crate::app::{action, choice_row, dropdown, icon_button, line, new_seed, switch};
use crate::costume::{names_a_child, Kind, Outfit, Whom, Wish};
use crate::{icons, theme};

/// Every field, with a name that fits in front of its choice.
type Section = (&'static str, &'static [(&'static str, &'static str)]);
const SECTIONS: [Section; 11] = [
    ("Person", &[("gender", "Gender"), ("origin_age", "Age"), ("origin_ethnicity", "Ethnicity")]),
    (
        "Face",
        &[
            ("expression", "Expression"),
            (MOUTH, "Mouth"),
            ("eye_expression", "Gaze"),
            (EYES, "Looks at"),
            ("eye_color", "Eye colour"),
            ("eye_shape", "Eye shape"),
            ("eyebrows", "Eyebrows"),
            ("eyelashes", "Eyelashes"),
            ("face_shape", "Face shape"),
            ("nose_shape", "Nose"),
            ("lip_shape", "Lips"),
            ("jawline", "Jawline"),
            ("chin_shape", "Chin"),
            ("skin_finish", "Skin"),
            ("facial_hair", "Facial hair"),
        ],
    ),
    (
        "Hair",
        &[
            ("hair_color", "Colour"),
            ("hair_length", "Length"),
            ("hair_style", "Style"),
            ("hair_texture", "Texture"),
            ("hair_cut", "Cut"),
            ("bangs_style", "Bangs"),
        ],
    ),
    (
        "Body",
        &[
            ("body_archetype", "Type"),
            ("body_type", "Height"),
            ("body_physique", "Build"),
            ("body_feminine_curves", "Shape"),
            ("bust", "Chest"),
            ("butt_shape", "Glutes"),
            ("thigh_shape", "Thighs"),
            ("body_hair", "Body hair"),
            ("body_detail_1", "Detail 1"),
            ("body_detail_2", "Detail 2"),
            ("body_detail_3", "Detail 3"),
        ],
    ),
    (
        "Make-up",
        &[("makeup_eye", "Eyes"), ("makeup_lips", "Lips"), ("makeup_complexion", "Complexion"), ("nail_style", "Nails"), ("tattoo_style", "Tattoo")],
    ),
    (
        "Clothes",
        &[
            ("clothing_archetype", "Look"),
            ("top_type", "Top"),
            ("top_color", "Top colour"),
            ("sleeve_length", "Sleeves"),
            ("neckline", "Neckline"),
            ("bottom_type", "Bottom"),
            ("bottom_length", "Length"),
            ("bottom_color", "Bottom colour"),
            ("dress_type", "Dress, outfit"),
            ("dress_color", "Its colour"),
            ("outerwear", "Coat, jacket"),
            ("outerwear_color", "Its colour"),
            ("outerwear_wearing_style", "How it is worn"),
            ("footwear", "Shoes"),
            ("footwear_color", "Shoe colour"),
            ("hosiery", "Hosiery"),
            ("hosiery_color", "Its colour"),
            ("belt", "Belt"),
            ("belt_color", "Belt colour"),
            ("neckwear", "Neckwear"),
            ("lingerie_type", "Underwear"),
            ("lingerie_color", "Its colour"),
            ("sleepwear_type", "Sleepwear"),
            ("sleepwear_color", "Its colour"),
        ],
    ),
    (
        "Costume",
        &[("cosplay_type", "Costume"), ("cosplay_franchise_western", "Western"), ("cosplay_franchise_asian", "Asian"), ("cosplay_color", "Colour")],
    ),
    (
        "Accessories",
        &[
            ("head_accessory", "Head"),
            ("accessories_glasses", "Glasses"),
            ("accessories_jewelry", "Jewellery"),
            ("accessories_necklace", "Necklace"),
            ("accessories_earrings", "Earrings"),
            ("accessories_bracelet", "Bracelet"),
            ("accessories_rings", "Rings"),
            ("accessories_scarf", "Scarf"),
            ("armwear", "Gloves"),
            ("accessories_bag", "Bag"),
        ],
    ),
    ("Pose", &[("pose", "Pose"), ("head_direction", "Head"), ("pose_mood", "Attitude")]),
    ("Place", &[("setting", "Place"), ("scene_scenario", "Whole scene"), ("lighting_style", "Light")]),
    (
        "Camera",
        &[
            ("composition_archetype", "Ready-made"),
            ("portrait_style", "Framing"),
            ("capture_style", "Kind"),
            ("camera_direction", "Seen from"),
            ("camera_angle", "Angle"),
            ("shot_composition", "In the frame"),
            ("lens_style", "Lens"),
            ("optical_effect", "Effect"),
            ("media_type", "Medium"),
        ],
    ),
];

/// Enough for a whole person at the first throw, and not so much that Krea 2 loses track.
const FIRST: [&str; 26] = [
    "gender", "origin_age", "origin_ethnicity", "expression", MOUTH, EYES, "eye_color", "face_shape", "hair_color", "hair_length", "hair_style",
    "clothing_archetype", "top_type", "top_color", "bottom_type", "bottom_color", "dress_type", "dress_color", "footwear", "footwear_color",
    "pose", "setting", "lighting_style", "portrait_style", "camera_direction", "camera_angle",
];

#[derive(Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Character {
    /// Whether the images are of this person.
    pub on: bool,
    /// Someone new for every image.
    pub every: bool,
    pub order: Order,
    /// Worn by this person, or by whoever is in the prompt.
    pub outfit: Option<Outfit>,
    /// Without naming who it is from, as long as there is somebody to wear it.
    pub only_costume: bool,
    /// Whether chance may bring outfits for the other gender, here and on Gambit's cards.
    pub mixed: bool,
    /// No masks and helmets, so that the face can be seen. Here and on Gambit's cards.
    pub free_face: bool,
    /// Names that the user typed, because they are in no list.
    pub own: Vec<(Kind, String)>,
}

impl Default for Character {
    fn default() -> Self {
        let picks = FIRST.map(|k| (k.to_string(), Pick::Random)).into();
        Character { on: false, every: false, order: Order { picks, seed: new_seed().into(), ..Order::default() }, outfit: None, only_costume: true, mixed: false, free_face: false, own: Vec::new() }
    }
}

/// The switch for it, here and in the menu of Gambit's decks.
pub fn no_masks(ui: &mut egui::Ui, on: &mut bool) -> egui::Response {
    let hint = "Costumes leave out masks, helmets and heads of animals, so that the face can be seen. For your RefMod, for example. Where one is left out, the character's name goes too, because it would bring the mask back.";
    switch(ui, on, true, "No masks or helmets", "No masks or helmets").on_hover_text(hint)
}

/// The sections that an outfit takes the place of.
const WORN: [&str; 3] = ["Clothes", "Costume", "Accessories"];

/// The sections that say what happens, where, and how it is seen.
const SCENE: [&str; 3] = ["Pose", "Place", "Camera"];

/// What makes a face that of one person. With a RefMod on, words for it only spoil the likeness.
const FACE: [&str; 12] = [
    "origin_age", "origin_ethnicity", "eye_color", "eye_shape", "eyebrows", "eyelashes", "face_shape", "nose_shape", "lip_shape", "jawline", "chin_shape", "skin_finish",
];

impl Character {
    /// For somebody whose face is known from pictures.
    pub fn without_face(mut self) -> Self {
        self.order.picks.retain(|key, _| !FACE.contains(&key.as_str()));
        self
    }

    /// Another gender was picked: what was made for the other one goes. A body with any of that
    /// goes as a whole, because its waist and hips belong together.
    fn fit_gender(&mut self) {
        let Some(Pick::Fixed(gender)) = self.order.picks.get("gender") else { return };
        let Some(whom) = Whom::called(gender) else { return };
        let other = if whom == Whom::Woman { 'm' } else { 'f' };
        let is_other = |key: &str, pick: &Pick| matches!(pick, Pick::Fixed(v) if character::made_for(key, v) == other);
        let body = SECTIONS.iter().find(|s| s.0 == "Body").expect("it is there").1;
        let whole = body.iter().any(|(key, _)| self.order.picks.get(*key).is_some_and(|p| is_other(key, p)));
        self.order.picks.retain(|key, pick| !(is_other(key, pick) || whole && matches!(pick, Pick::Fixed(_)) && body.iter().any(|b| b.0 == key)));
    }

    /// Whether it adds anything to the user's words.
    pub fn counts(&self) -> bool {
        self.on || self.outfit.is_some()
    }

    /// Whether the next image needs other words.
    pub fn changes(&self) -> bool {
        self.on && self.every || self.outfit.as_ref().is_some_and(Outfit::is_any)
    }

    /// The user's words with everything about the character. `styled` when a style has its
    /// own words for the medium, `nobody` when no picture shows who it is.
    pub fn words(&self, words: &str, styled: bool, outfit: Option<&Outfit>, nobody: bool) -> String {
        let words = words.trim();
        let worn = outfit.map(Outfit::worn).map(|w| if self.free_face { w.with_free_face() } else { w });
        let Some(worn) = worn.filter(|w| !(w.shows_skin() && names_a_child(words))) else {
            return match (self.on, styled) {
                (false, _) => words.to_string(),
                (true, false) => self.order.prompt(words),
                (true, true) => self.order.subject(words),
            };
        };
        if !self.on {
            return match (words.is_empty(), self.only_costume) {
                (true, only) if nobody || !only => worn.alone(),
                (_, true) => worn.costume(words),
                (_, false) => worn.on(words),
            };
        }
        let mut order = self.order.clone();
        for (key, _) in SECTIONS.iter().filter(|s| WORN.contains(&s.0)).flat_map(|s| s.1) {
            order.picks.remove(*key);
        }
        let words = match (self.only_costume, words.is_empty()) {
            (false, _) => worn.on(words),
            (true, false) => worn.costume(words),
            // The person is described around it.
            (true, true) => worn.costume("").trim_start_matches("someone").trim_start_matches([',', ' ']).to_string(),
        };
        if styled { order.subject(&words) } else { order.prompt(&words) }
    }

    /// Only who it is and what they wear, for a mannequin: that has its pose and its place.
    pub fn person_only(&self) -> Self {
        let mut who = self.clone();
        for (key, _) in SECTIONS.iter().filter(|s| SCENE.contains(&s.0)).flat_map(|s| s.1) {
            who.order.picks.remove(*key);
        }
        // Where the eyes go turns the head.
        who.order.picks.retain(|key, _| ![EYES, "eye_expression"].contains(&key.as_str()));
        who
    }

    /// Whether the user chose what is worn. Leaving everything to chance is no choice.
    fn has_own_outfit(&self) -> bool {
        self.outfit.as_ref().is_some_and(|o| o.wish != Wish::Any(None))
    }

    /// Whether the person was described with clothes.
    fn has_clothes(&self) -> bool {
        self.on && SECTIONS.iter().filter(|s| WORN.contains(&s.0)).flat_map(|s| s.1).any(|(key, _)| self.order.picks.contains_key(*key))
    }

    /// Whether the person was described with something to do.
    pub fn is_posed(&self) -> bool {
        self.on && ["pose", "scene_scenario", "composition_archetype"].iter().any(|k| self.order.picks.contains_key(*k))
    }

    /// Whether the person was described in a place.
    pub fn is_somewhere(&self) -> bool {
        self.on && ["setting", "scene_scenario"].iter().any(|k| self.order.picks.contains_key(*k))
    }

    /// Whether there is anything of the user's own for Gambit's cards.
    pub fn for_cards(&self) -> bool {
        self.on || self.has_own_outfit()
    }

    /// Whom the cards should bring costumes for: the described person, or whoever is in the
    /// prompt.
    pub fn whom(&self, words: &str) -> Option<Whom> {
        // Another one for each image.
        let open = self.on && self.every && self.order.picks.get("gender") == Some(&Pick::Random);
        if open { None } else { self.whom_now(words) }
    }

    /// The same for the next image alone, once it is known who is in it.
    pub fn whom_now(&self, words: &str) -> Option<Whom> {
        match self.order.picks.get("gender").filter(|_| self.on) {
            None => Whom::in_words(words),
            Some(Pick::Fixed(gender)) => Whom::called(gender),
            Some(Pick::Random) => Whom::called(self.order.person().get("gender")?),
        }
    }

    /// What is worn on a card with this costume: the user's own choice comes first.
    pub fn on_card<'a>(&'a self, costume: Option<&'a Outfit>) -> Option<&'a Outfit> {
        if self.has_own_outfit() { self.outfit.as_ref() } else { costume.filter(|_| !self.has_clothes()) }
    }

    /// The name for cards whose costume isn't used.
    pub fn card_name(&self) -> Option<String> {
        if self.has_own_outfit() { Some(self.outfit_name()) } else { self.has_clothes().then(|| self.person()) }
    }

    /// What was chosen to be worn, in a few words.
    pub fn outfit_name(&self) -> String {
        self.outfit.as_ref().map_or_else(String::new, |o| match &o.wish {
            Wish::This(name) => name.clone(),
            Wish::Any(group) => match (o.kind, group) {
                (Kind::Archetype, _) => "Random archetype".into(),
                (_, None) => "Random cosplay".into(),
                (_, Some(g)) => format!("Random cosplay, {g}"),
            },
        })
    }

    /// Who it is, in a few words.
    pub fn name(&self) -> String {
        match self.outfit.as_ref().map(|_| self.outfit_name()) {
            Some(outfit) if self.on => format!("{outfit}, {}", self.person()),
            Some(outfit) => outfit,
            None => self.person(),
        }
    }

    fn person(&self) -> String {
        if self.every {
            return "someone new for every image".into();
        }
        let person = self.order.person();
        let words: Vec<_> = ["hair_color", "origin_age", "gender"].iter().filter_map(|k| Some((*k, person.get(k)?.as_str()))).collect();
        let hair = words.iter().find(|w| w.0 == "hair_color").map(|w| format!(", {} hair", w.1)).unwrap_or_default();
        let who: Vec<_> = words.iter().filter(|w| w.0 != "hair_color").map(|w| w.1).collect();
        if who.is_empty() { format!("Someone{hair}") } else { who.join(" ") + &hair }
    }
}

#[derive(Default)]
pub struct Panel {
    /// The seeds of those who were there before, with everything else if all choices were changed at once.
    before: Vec<(u64, Option<Character>)>,
    /// What is typed above the open list, and the button it belongs to.
    search: Option<(egui::Id, String)>,
    open: Option<usize>,
    /// The outfits that had their turn.
    worn: Vec<String>,
    /// A RefMod brings the face.
    pub known: bool,
    /// Whom a random outfit is for.
    pub whom: Option<Whom>,
}

impl Panel {
    #[cfg(debug_assertions)]
    pub fn demo(open: usize) -> Self {
        Panel { before: vec![(1, None)], open: Some(open), ..Panel::default() }
    }

    /// Someone else, from the same choices.
    pub fn roll(&mut self, who: &mut Character) {
        self.before.push((who.order.seed, None));
        who.order.seed = new_seed().into();
    }

    /// Someone from an older image, for a new scene: only who it is and what is worn.
    pub fn bring_back(&mut self, who: &mut Character, mut order: Order, outfit: Option<Outfit>) {
        let scene: Vec<&str> = SECTIONS.iter().filter(|s| SCENE.contains(&s.0)).flat_map(|s| s.1).map(|r| r.0).collect();
        order.picks.retain(|key, _| !scene.contains(&key.as_str()) && ![EYES, "eye_expression"].contains(&key.as_str()));
        self.before.push((who.order.seed, Some(who.clone())));
        *who = Character { on: true, every: false, order, outfit, ..who.clone() };
    }

    /// Another outfit, if chance decides.
    pub fn roll_outfit(&mut self, who: &mut Character) {
        if let Some(o) = &mut who.outfit {
            o.roll(self.whom, &mut self.worn);
        }
    }

    fn back(&mut self, who: &mut Character) {
        match self.before.pop() {
            Some((_, Some(old))) => *who = old,
            Some((seed, None)) => who.order.seed = seed,
            None => {}
        }
    }

    /// Every line at random and someone new, or every line left out and nobody.
    fn all(&mut self, who: &mut Character, random: bool) {
        self.before.push((who.order.seed, Some(who.clone())));
        who.on = random;
        who.order.picks.clear();
        if random {
            who.order.seed = new_seed().into();
            who.order.picks.extend(character::keys().map(|k| (k.to_string(), Pick::Random)));
        }
    }

    /// Changes `who`. `text` is what the image will be made from.
    pub fn show(&mut self, ui: &mut egui::Ui, who: &mut Character, text: &str) {
        const TEXT: f32 = 128.0;
        self.controls(ui, who, true);
        ui.add_space(8.0);
        let lists = Vec2::new(ui.available_width(), (ui.available_height() - TEXT - 8.0).max(60.0));
        ui.allocate_ui(lists, |ui| self.sections(ui, who, true));
        ui.add_space(8.0);
        egui::ScrollArea::vertical().id_salt("the text").auto_shrink(false).show(ui, |ui| {
            ui.set_max_width(ui.available_width() - 14.0);
            let text = RichText::new(text).size(13.5).color(if who.counts() { theme::TEXT } else { theme::MUTED });
            ui.add(egui::Label::new(text).wrap().selectable(true));
        });
    }

    /// The same side by side, for a drawer that is wide and low. There is one image at a time.
    pub fn show_low(&mut self, ui: &mut egui::Ui, who: &mut Character) {
        let all = ui.available_rect_before_wrap();
        let line = all.left() + (all.width() * 0.5).min(420.0);
        ui.scope_builder(egui::UiBuilder::new().id_salt("controls").max_rect(all.with_max_x(line)), |ui| {
            egui::ScrollArea::vertical().id_salt("controls").auto_shrink(false).show(ui, |ui| {
                ui.set_max_width(ui.available_width() - 14.0);
                self.controls(ui, who, false);
            });
        });
        ui.scope_builder(egui::UiBuilder::new().id_salt("lists").max_rect(all.with_min_x(line + 16.0)), |ui| self.sections(ui, who, false));
    }

    /// `scene`: also the pose, the place and the camera.
    fn sections(&mut self, ui: &mut egui::Ui, who: &mut Character, scene: bool) {
        let person = who.order.person();
        egui::ScrollArea::vertical().auto_shrink(false).show(ui, |ui| {
            ui.set_max_width(ui.available_width() - 14.0);
            ui.spacing_mut().item_spacing.y = 2.0;
            for (i, section) in SECTIONS.iter().enumerate().filter(|(_, s)| scene || !SCENE.contains(&s.0)) {
                self.section(ui, i, section, who, &person);
            }
        });
    }

    fn controls(&mut self, ui: &mut egui::Ui, who: &mut Character, many: bool) {
        self.outfits(ui, who);
        if who.outfit.as_ref().is_some_and(Outfit::is_any) {
            ui.horizontal(|ui| {
                let hint = "Chance only brings outfits for a man when a man is in the image, or for everyone. The same goes for women. It goes by your RefMod, then the gender below, then your prompt. Off, anybody wears anything. Also for the cards of Gambit.";
                let mut fitting = !who.mixed;
                switch(ui, &mut fitting, true, "Match outfits to gender", "Match outfits to gender").on_hover_text(hint);
                who.mixed = !fitting;
            });
        }
        ui.horizontal(|ui| drop(no_masks(ui, &mut who.free_face)));
        ui.horizontal(|ui| {
            let hint = "Takes the clothes and leaves out who they belong to, so that whoever is in your prompt, your RefMod or your loaded image keeps their own look. Off: they turn into that character. Also for the cards of Gambit. With nobody to dress, you always get the whole character.";
            switch(ui, &mut who.only_costume, true, "Only the costume", "Only the costume").on_hover_text(hint);
        });
        ui.add_space(10.0);
        ui.horizontal(|ui| {
            switch(ui, &mut who.on, true, "Use this character", "Use this character").on_hover_text("Your words go in too. They can say what the lists don't.");
        });
        ui.horizontal(|ui| {
            if action(ui, &icons::SHUFFLE, "New character", true).on_hover_text("Throws the dice again for everything that is random").clicked() {
                self.roll(who);
                who.on = true;
            }
            if !self.before.is_empty() && icon_button(ui, "Back to the one before", &icons::UNDO).clicked() {
                self.back(who);
            }
        });
        if many {
            ui.horizontal(|ui| {
                let hint = "Off: the same person in all your images, until you ask for a new one";
                switch(ui, &mut who.every, true, "A new one for every image", "A new one for every image").on_hover_text(hint);
            });
        }
        ui.horizontal(|ui| {
            if action(ui, &icons::SHUFFLE, "All random", true).on_hover_text("Someone new with every line at random, also what you picked").clicked() {
                self.all(who, true);
            }
            ui.add_space(12.0);
            let some = !who.order.picks.is_empty();
            if action(ui, &icons::CLOSE, "All none", some).on_hover_text("Leaves every line out and turns the character off").clicked() {
                self.all(who, false);
            }
        });
    }

    /// Two lists for those who don't want to think of a character.
    fn outfits(&mut self, ui: &mut egui::Ui, who: &mut Character) {
        let rows = [
            (Kind::Archetype, "Archetype", "A whole character with the right clothes and props. Whoever is in your prompt gets dressed like that, even two robots and a duck. With an empty prompt, you get the character."),
            (Kind::Cosplay, "Cosplay", "The costume of a known character from a game, a film, an anime or a comic. Your own people keep their faces. If yours isn't in the list, type its name."),
        ];
        for (kind, name, hint) in rows {
            line(ui, name, |ui| {
                let now = who.outfit.clone().filter(|o| o.kind == kind);
                ui.with_layout(Layout::right_to_left(Align::TOP), |ui| {
                    match &now {
                        Some(o) if o.is_any() => {
                            if icon_button(ui, "Another one now", &icons::DICE).clicked() {
                                self.roll_outfit(who);
                            }
                            if lock(ui, false, "Another one for every image. Click to keep this one.").clicked() {
                                who.outfit = Some(o.kept());
                            }
                        }
                        Some(_) => {
                            if icon_button(ui, "Leave it out", &icons::CLOSE).clicked() {
                                who.outfit = None;
                            }
                        }
                        None => {
                            if icon_button(ui, "Another one for every image", &icons::DICE).clicked() {
                                who.outfit = Some(Outfit::any_for(kind, None, self.whom, &mut self.worn));
                            }
                        }
                    }
                    ui.with_layout(Layout::left_to_right(Align::TOP), |ui| {
                        let (text, ink) = now.as_ref().map_or(("None", theme::MUTED), |o| (o.name.as_str(), theme::TEXT));
                        let button = dropdown(ui, text, ink);
                        if let Some(wish) = self.outfit_list(&button, kind, now.as_ref(), &mut who.own) {
                            who.outfit = wish.map(|w| match w {
                                Wish::Any(group) => Outfit::any_for(kind, group, self.whom, &mut self.worn),
                                this => Outfit::new(kind, this, new_seed(), &mut self.worn),
                            });
                        }
                        button.on_hover_text(hint);
                    });
                });
            });
        }
    }

    /// Returns what was clicked: none, or a wish.
    fn outfit_list(&mut self, button: &egui::Response, kind: Kind, now: Option<&Outfit>, own: &mut Vec<(Kind, String)>) -> Option<Option<Wish>> {
        const ROW: f32 = 30.0;
        let mut picked = None;
        let popup = egui::Popup::menu(button).close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside).align(egui::RectAlign::BOTTOM_START).gap(6.0);
        let shown = popup.show(|ui| {
            ui.set_width(420.0);
            let new = self.search.as_ref().is_none_or(|(id, _)| *id != button.id);
            if new {
                self.search = Some((button.id, String::new()));
            }
            let search = &mut self.search.as_mut().expect("set above").1;
            let hint = if kind == Kind::Cosplay { "Search, also by game or series, or type your own" } else { "Search, or type your own" };
            let edit = egui::TextEdit::singleline(search).hint_text(hint).desired_width(f32::INFINITY).margin(Margin::symmetric(10, 8));
            let edit = ui.add(edit.background_color(theme::RAISED));
            if new {
                edit.request_focus();
            }
            let typed = search.trim().to_string();
            let words = typed.to_lowercase();
            let fits = |v: &str| words.split_whitespace().all(|w| v.to_lowercase().contains(w));
            let wish = now.map(|o| &o.wish);
            // Name, what is beside it, and what it stands for.
            let mut rows: Vec<(String, &str, Option<Wish>)> = Vec::new();
            if words.is_empty() {
                rows.push(("None".into(), "", None));
                rows.push(("Random".into(), "", Some(Wish::Any(None))));
                rows.extend(kind.groups().iter().map(|g| (format!("Random: {g}"), "", Some(Wish::Any(Some(g.clone()))))));
            }
            let mine = own.iter().filter(|o| o.0 == kind && fits(&o.1));
            rows.extend(mine.map(|o| (o.1.clone(), "yours", Some(Wish::This(o.1.clone())))));
            let all = kind.all().iter().filter(|c| fits(&format!("{} {} {}", c.name, c.from, c.group())));
            rows.extend(all.map(|c| (c.name.clone(), c.from.as_str(), Some(Wish::This(c.name.clone())))));
            let known = |rows: &[(String, &str, Option<Wish>)]| rows.iter().any(|r| r.0.to_lowercase() == words);
            let is_new = !words.is_empty() && !known(&rows);
            if is_new {
                rows.push((format!("Use \"{typed}\""), "", Some(Wish::This(typed.clone()))));
            }
            let first = edit.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) && !words.is_empty();
            ui.spacing_mut().item_spacing.y = 0.0;
            egui::ScrollArea::vertical().max_height(360.0).show_rows(ui, ROW, rows.len(), |ui, shown| {
                for (name, end, w) in &rows[shown] {
                    if choice_row(ui, name, end, wish == w.as_ref()).clicked() {
                        picked = Some(w.clone());
                    }
                }
            });
            if first {
                picked = rows.first().map(|r| r.2.clone());
            }
            if let (true, Some(Some(Wish::This(name)))) = (is_new, &picked) {
                if *name == typed {
                    own.push((kind, typed));
                }
            }
            if picked.is_some() {
                ui.close();
            }
        });
        if shown.is_none() && self.search.as_ref().is_some_and(|(id, _)| *id == button.id) {
            self.search = None;
        }
        picked
    }

    fn section(&mut self, ui: &mut egui::Ui, i: usize, (name, rows): &Section, who: &mut Character, person: &Person) {
        let open = self.open == Some(i);
        let used = rows.iter().filter(|r| who.order.picks.contains_key(r.0)).count();
        let (rect, r) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 34.0), Sense::click());
        r.widget_info(|| egui::WidgetInfo::selected(egui::Role::Button, true, open, *name));
        let bright = r.hovered() || r.has_focus();
        let p = ui.painter();
        p.hline(rect.x_range(), rect.top(), egui::Stroke::new(1.0, theme::LINE));
        let title = p.text(rect.left_center(), egui::Align2::LEFT_CENTER, *name, FontId::proportional(16.0), if bright || open { theme::YELLOW } else { theme::TEXT });
        if used > 0 {
            p.text(title.right_center() + Vec2::new(10.0, 1.0), egui::Align2::LEFT_CENTER, used.to_string(), FontId::proportional(13.5), theme::MUTED);
        }
        let arrow = if open { &icons::MENU_OPEN } else { &icons::MENU };
        theme::icon(p, arrow, rect.right_center() - Vec2::new(13.0, 0.0), theme::ICON, if bright { theme::TEXT } else { theme::YELLOW });
        if open {
            // In front of the arrow.
            let buttons = Rect::from_min_max(rect.min + Vec2::new(rect.width() - 100.0, 2.0), rect.max - Vec2::new(34.0, 2.0));
            ui.scope_builder(egui::UiBuilder::new().max_rect(buttons).layout(Layout::right_to_left(Align::Center)), |ui| {
                ui.spacing_mut().item_spacing.x = 2.0;
                if used > 0 && icon_button(ui, "Leave all of these out", &icons::CLOSE).clicked() {
                    rows.iter().for_each(|r| drop(who.order.picks.remove(r.0)));
                }
                if icon_button(ui, "All of these at random, except what you picked", &icons::SHUFFLE).clicked() {
                    for (key, _) in *rows {
                        who.order.picks.entry((*key).into()).or_insert(Pick::Random);
                    }
                }
            });
        }
        if r.clicked() {
            self.open = (!open).then_some(i);
        }
        if !open {
            return;
        }
        for (key, name) in *rows {
            if self.known && FACE.contains(key) {
                line(ui, name, |ui| {
                    ui.horizontal(|ui| {
                        ui.set_min_height(30.0);
                        ui.label(theme::muted("From the RefMod"));
                    });
                });
            } else {
                line(ui, name, |ui| self.field(ui, key, who, person));
            }
        }
        match *name {
            "Person" if !self.known => {
                let hint = "Describes the face that goes with the ethnicity in detail, instead of only naming it";
                switch(ui, &mut who.order.guided, true, "Detailed ethnic features", "Detailed ethnic features").on_hover_text(hint);
            }
            "Camera" => {
                let hint = "Adds a sentence about natural light, skin and small flaws. Not used with a style.";
                switch(ui, &mut who.order.real, true, "Like a real photo", "Like a real photo").on_hover_text(hint);
            }
            _ => {}
        }
        ui.add_space(12.0);
    }

    fn field(&mut self, ui: &mut egui::Ui, key: &'static str, who: &mut Character, person: &Person) {
        let old = (key == "gender").then(|| who.clone());
        let picks = &mut who.order.picks;
        let now = picks.get(key).cloned();
        let drawn = person.get(key);
        let (text, ink) = match &now {
            None => ("Left out", theme::MUTED),
            Some(Pick::Fixed(v)) => (v.as_str(), theme::TEXT),
            // The rules leave out what does not go with the rest.
            Some(Pick::Random) => drawn.map_or(("Not this time", theme::MUTED), |v| (v.as_str(), theme::TEXT)),
        };
        ui.with_layout(Layout::right_to_left(Align::TOP), |ui| {
            match &now {
                Some(Pick::Fixed(_)) => {
                    if lock(ui, true, "Picked, and stays. Click for random.").clicked() {
                        picks.insert(key.into(), Pick::Random);
                    }
                }
                Some(Pick::Random) => {
                    if let (Some(v), true) = (drawn, lock(ui, false, "Random. Click to keep it like this.").clicked()) {
                        picks.insert(key.into(), Pick::Fixed(v.clone()));
                    }
                }
                None => {
                    if icon_button(ui, "Random", &icons::SHUFFLE).clicked() {
                        picks.insert(key.into(), Pick::Random);
                    }
                }
            }
            ui.with_layout(Layout::left_to_right(Align::TOP), |ui| {
                let button = dropdown(ui, text, ink);
                if let Some(pick) = self.list(&button, key, now.as_ref()) {
                    match pick {
                        Some(p) => drop(picks.insert(key.into(), p)),
                        None => drop(picks.remove(key)),
                    }
                }
                if now.is_some() && drawn.is_some() {
                    button.on_hover_text(text);
                }
            });
        });
        if let Some(old) = old.filter(|o| *o != *who) {
            let picked = who.order.picks.len();
            who.fit_gender();
            // With a way back.
            if who.order.picks.len() < picked {
                self.before.push((old.order.seed, Some(old)));
            }
        }
    }

    /// The values of a field. Returns what was clicked: nothing, random or a value.
    fn list(&mut self, button: &egui::Response, key: &str, now: Option<&Pick>) -> Option<Option<Pick>> {
        let mut picked = None;
        let popup = egui::Popup::menu(button).close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside).align(egui::RectAlign::BOTTOM_START).gap(6.0);
        let shown = popup.show(|ui| {
            ui.set_width(420.0);
            let new = self.search.as_ref().is_none_or(|(id, _)| *id != button.id);
            if new {
                self.search = Some((button.id, String::new()));
            }
            let search = &mut self.search.as_mut().expect("set above").1;
            let all = choices(key);
            if all.len() > 12 {
                let edit = egui::TextEdit::singleline(search).hint_text("Search").desired_width(f32::INFINITY).margin(Margin::symmetric(10, 8));
                let edit = ui.add(edit.background_color(theme::RAISED));
                if new {
                    edit.request_focus();
                }
            }
            let words = search.to_lowercase();
            let fits = |v: &str| words.split_whitespace().all(|w| v.to_lowercase().contains(w));
            egui::ScrollArea::vertical().max_height(360.0).show(ui, |ui| {
                ui.spacing_mut().item_spacing.y = 0.0;
                if words.trim().is_empty() {
                    if choice_row(ui, "Leave it out", "", now.is_none()).clicked() {
                        picked = Some(None);
                    }
                    if choice_row(ui, "Random", "", now == Some(&Pick::Random)).clicked() {
                        picked = Some(Some(Pick::Random));
                    }
                    ui.separator();
                }
                for v in all.into_iter().filter(|v| fits(v)) {
                    let on = matches!(now, Some(Pick::Fixed(old)) if old == v);
                    if choice_row(ui, v, "", on).on_hover_text(v).clicked() {
                        picked = Some(Some(Pick::Fixed(v.into())));
                    }
                }
            });
            if picked.is_some() {
                ui.close();
            }
        });
        if shown.is_none() && self.search.as_ref().is_some_and(|(id, _)| *id == button.id) {
            self.search = None;
        }
        picked
    }
}

/// Yellow while closed, so that it is easy to see what stays.
fn lock(ui: &mut egui::Ui, closed: bool, hint: &str) -> egui::Response {
    let (rect, r) = ui.allocate_exact_size(Vec2::splat(30.0), Sense::click());
    r.widget_info(|| egui::WidgetInfo::selected(egui::Role::CheckBox, ui.is_enabled(), closed, hint));
    let ink = if r.hovered() || r.has_focus() { theme::TEXT } else if closed { theme::YELLOW } else { theme::MUTED };
    theme::icon(ui.painter(), if closed { &icons::LOCK } else { &icons::UNLOCK }, rect.center(), theme::ICON, ink);
    r.on_hover_text(hint)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_field_has_one_place() {
        let mut shown: Vec<_> = SECTIONS.iter().flat_map(|s| s.1.iter().map(|r| r.0)).collect();
        let mut all: Vec<_> = character::keys().collect();
        shown.sort_unstable();
        all.sort_unstable();
        assert_eq!(shown, all);
        assert!(FIRST.iter().all(|k| all.contains(k)));
    }

    #[test]
    fn a_mannequin_has_its_own_pose_and_place() {
        let (mut panel, mut who) = (Panel::default(), Character::default());
        panel.all(&mut who, true);
        let only = who.person_only();
        assert!(only.order.picks.contains_key("hair_color") && only.order.picks.contains_key("top_type"));
        assert!(["pose", "setting", "camera_angle", "lighting_style", EYES].iter().all(|k| !only.order.picks.contains_key(*k) && who.order.picks.contains_key(*k)));
    }

    #[test]
    fn all_at_once_and_back() {
        let (mut panel, mut who) = (Panel::default(), Character::default());
        who.order.picks.insert("hair_color".into(), Pick::Fixed("black".into()));
        let first = who.clone();
        panel.all(&mut who, true);
        assert_eq!(who.order.picks.len(), character::keys().count());
        assert!(who.on && who.order.picks.values().all(|p| *p == Pick::Random));
        panel.all(&mut who, false);
        assert!(!who.on && who.order.picks.is_empty());
        panel.back(&mut who);
        panel.back(&mut who);
        assert!(who == first);
    }

    #[test]
    fn outfits_replace_the_clothes() {
        let mut who = Character { outfit: Some(Outfit::new(Kind::Archetype, Wish::This("Geisha".into()), 1, &mut Vec::new())), only_costume: false, ..Character::default() };
        who.order.picks = [("gender", "woman"), ("top_type", "polo shirt")].map(|(k, v)| (k.to_string(), Pick::Fixed(v.into()))).into();
        let outfit = who.outfit.clone();
        let words = |who: &Character, text| who.words(text, true, outfit.as_ref(), true);
        assert!(words(&who, "").starts_with("a woman dressed as a geisha, "), "{}", words(&who, ""));
        assert!(words(&who, "a duck").starts_with("a duck, dressed as a geisha: "));
        who.only_costume = true;
        assert!(words(&who, "a duck").starts_with("a duck, wearing ") && !words(&who, "a duck").contains("dressed as"));
        assert!(words(&who, "").starts_with("a woman dressed as a geisha, "));
        assert!(who.words("", true, outfit.as_ref(), false).starts_with("someone wearing "));
        let mut old = who.clone();
        old.order.picks.insert("origin_age".into(), Pick::Fixed("early sixties".into()));
        old.order.picks.insert("hair_color".into(), Pick::Fixed("copper".into()));
        old.on = true;
        assert!(words(&old, "").contains("sixties"));
        let known = words(&old.without_face(), "");
        assert!(!known.contains("sixties") && known.contains("copper"), "{known}");
        who.on = true;
        assert!(words(&who, "").contains("wearing ") && !words(&who, "").contains("someone"), "{}", words(&who, ""));
        who.only_costume = false;
        let all = words(&who, "she laughs");
        assert!(all.contains("she laughs, dressed as a geisha: ") && !all.contains("polo"), "{all}");
    }

    #[test]
    fn own_choice_comes_before_the_card() {
        let new = |name: &str| Outfit::new(Kind::Archetype, Wish::This(name.into()), 1, &mut Vec::new());
        let (card, own) = (new("Swashbuckling Pirate"), new("Geisha"));
        let mut who = Character::default();
        assert!(!who.for_cards() && who.on_card(Some(&card)) == Some(&card) && who.card_name().is_none());
        // Someone in clothes of their own, then without any.
        who.on = true;
        assert!(who.for_cards() && who.on_card(Some(&card)).is_none() && who.card_name().is_some());
        who.order.picks = [("gender".to_string(), Pick::Random)].into();
        assert!(who.on_card(Some(&card)) == Some(&card) && who.card_name().is_none());
        who.outfit = Some(own.clone());
        assert!(who.on_card(Some(&card)) == Some(&own) && who.on_card(None) == Some(&own));
        assert_eq!(who.card_name().as_deref(), Some("Geisha"));
        // A random gender is only known once it is clear who comes next. Without one, the
        // prompt says it.
        who.every = true;
        assert!(who.whom("a man").is_none() && who.whom_now("a man") == Whom::called(&who.order.person()["gender"]));
        who.order.picks.clear();
        assert_eq!((who.whom("a man"), who.whom_now("a man")), (Some(Whom::Man), Some(Whom::Man)));
        // Any at all is what the cards are for.
        who.outfit = Some(Outfit::new(Kind::Archetype, Wish::Any(None), 1, &mut Vec::new()));
        assert!(who.on_card(Some(&card)) == Some(&card));
    }

    #[test]
    fn a_body_goes_with_its_gender() {
        let fixed = |k: &str, v: &str| (k.to_string(), Pick::Fixed(v.into()));
        let mut who = Character::default();
        let slim = fixed("body_physique", "slim physique");
        who.order.picks = [fixed("gender", "man"), slim.clone(), fixed("bust", "medium bust"), fixed("hair_color", "black")].into();
        who.fit_gender();
        assert!(who.order.picks.keys().eq(["gender", "hair_color"]));
        // Nothing here is only for women.
        who.order.picks.extend([slim]);
        who.fit_gender();
        assert_eq!(who.order.picks.len(), 3);
    }

    #[test]
    fn comes_back_without_the_scene() {
        let fixed = |k: &str, v: &str| (k.to_string(), Pick::Fixed(v.into()));
        let order = Order { picks: [fixed("gender", "man"), fixed("setting", "a night train"), fixed("pose", "sitting"), fixed(EYES, "down"), fixed("camera_angle", "low")].into(), ..Order::default() };
        let mut who = Character::default();
        Panel::default().bring_back(&mut who, order, None);
        assert!(who.on && who.order.picks.keys().eq(["gender"]) && !who.is_posed() && !who.is_somewhere());
    }

    #[test]
    fn is_remembered() {
        let mut who = Character { on: true, ..Character::default() };
        who.order.picks.insert("hair_color".into(), Pick::Fixed("black".into()));
        let text = serde_json::to_string(&who).unwrap();
        assert!(serde_json::from_str::<Character>(&text).unwrap() == who);
        assert!(who.name().ends_with("black hair"));
    }
}
