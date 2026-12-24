//! The panel that describes a person: what is picked stays, the dice decide the rest.
//! The words and rules are those of Character Architect, in the crate `character`.

use character::{choices, Order, Person, Pick, EYES, MOUTH};
use eframe::egui::{self, Align, FontId, Layout, Margin, Rect, RichText, Sense, Vec2};
use serde::{Deserialize, Serialize};

use crate::app::{action, choice_row, dropdown, icon_button, line, new_seed, switch};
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
}

impl Default for Character {
    fn default() -> Self {
        let picks = FIRST.map(|k| (k.to_string(), Pick::Random)).into();
        Character { on: false, every: false, order: Order { picks, seed: new_seed().into(), ..Order::default() } }
    }
}

impl Character {
    /// Who it is, in a few words.
    pub fn name(&self) -> String {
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
        ui.horizontal(|ui| {
            let hint = "Off: the same person in all your images, until you ask for a new one";
            switch(ui, &mut who.every, true, "A new one for every image", "A new one for every image").on_hover_text(hint);
        });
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
        ui.add_space(8.0);
        let person = who.order.person();
        let lists = Vec2::new(ui.available_width(), ui.available_height() - TEXT - 8.0);
        ui.allocate_ui(lists, |ui| {
            egui::ScrollArea::vertical().auto_shrink(false).show(ui, |ui| {
                ui.set_max_width(ui.available_width() - 14.0);
                ui.spacing_mut().item_spacing.y = 2.0;
                for (i, section) in SECTIONS.iter().enumerate() {
                    self.section(ui, i, section, who, &person);
                }
            });
        });
        ui.add_space(8.0);
        egui::ScrollArea::vertical().id_salt("the text").auto_shrink(false).show(ui, |ui| {
            ui.set_max_width(ui.available_width() - 14.0);
            let text = RichText::new(text).size(13.5).color(if who.on { theme::TEXT } else { theme::MUTED });
            ui.add(egui::Label::new(text).wrap().selectable(true));
        });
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
            line(ui, name, |ui| self.field(ui, key, who, person));
        }
        match *name {
            "Person" => {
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
    fn is_remembered() {
        let mut who = Character { on: true, ..Character::default() };
        who.order.picks.insert("hair_color".into(), Pick::Fixed("black".into()));
        let text = serde_json::to_string(&who).unwrap();
        assert!(serde_json::from_str::<Character>(&text).unwrap() == who);
        assert!(who.name().ends_with("black hair"));
    }
}
