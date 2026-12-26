//! The page of Settings where the user's own lists of words are written, and the menu that
//! puts one into the prompt.

use eframe::egui::{self, Align, FontId, Layout, Margin, RichText, Vec2};

use crate::app::{action, choice_row, dropdown, icon_button};
use crate::lists::Lists;
use crate::{icons, theme};

/// What is being written. It is only on the disk after Save.
#[derive(Default)]
pub struct Editor {
    /// The one that is open, unless it is new.
    old: Option<String>,
    name: String,
    text: String,
    changed: bool,
    begun: bool,
    problem: Option<String>,
}

impl Editor {
    fn open(&mut self, lists: &Lists, name: &str) {
        *self = Self { old: Some(name.into()), name: name.into(), text: lists.text(name).unwrap_or_default(), begun: true, ..Self::default() };
    }

    fn new_one(&mut self, text: String, name: String) {
        *self = Self { text, name, changed: true, begun: true, ..Self::default() };
    }

    /// Text files that were dropped here, or chosen.
    pub fn take(&mut self, lists: &mut Lists, files: &[std::path::PathBuf]) {
        for file in files {
            let name = file.file_stem().and_then(|s| s.to_str()).unwrap_or("list");
            let text = std::fs::read(file).map(|b| String::from_utf8_lossy(&b).trim_start_matches('\u{feff}').to_string());
            let saved = text.map_err(|e| format!("\"{name}\" could not be read: {e}")).and_then(|t| lists.save(None, name, &t));
            match saved {
                Ok(name) => self.open(lists, &name),
                Err(e) => return self.problem = Some(e),
            }
        }
    }

    pub fn show(&mut self, ui: &mut egui::Ui, lists: &mut Lists) {
        if !self.begun {
            lists.read();
            if let Some(name) = lists.all().first().map(|a| a.0.to_string()) {
                self.open(lists, &name);
            }
        }
        ui.label("Lists of words. Write one's name in your prompt, and each image gets another word from it.");
        ui.label(theme::muted("Such as: a __animals__ in __places__. For a few words, {red|blue|green} does the same without a list."));
        let own = self.old.as_ref().is_some_and(|o| lists.own.iter().any(|l| l.name == *o));
        ui.horizontal(|ui| {
            let shown = self.old.clone();
            let button = ui.scope(|ui| {
                ui.set_max_width(260.0);
                dropdown(ui, shown.as_deref().unwrap_or("A new list"), theme::TEXT)
            });
            let mut open = None;
            egui::Popup::menu(&button.inner).align(egui::RectAlign::BOTTOM_START).gap(6.0).show(|ui| open = menu(ui, lists, "", shown.as_deref(), 420.0));
            if let Some(name) = open {
                self.open(lists, &name);
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if own && icon_button(ui, "Delete: moves the file to the Recycle Bin", &icons::TRASH).clicked() {
                    self.problem = lists.delete(self.old.as_deref().unwrap_or_default()).err();
                    if self.problem.is_none() {
                        self.begun = false;
                    }
                    return;
                }
                if action(ui, &icons::FOLDER, "Add files", true).on_hover_text("Text files with one entry in a line, such as wildcards made for ComfyUI").clicked() {
                    if let Some(files) = rfd::FileDialog::new().set_title("Lists of words").add_filter("Text", &["txt"]).pick_files() {
                        self.take(lists, &files);
                    }
                }
                if action(ui, &icons::WORDS, "New", true).on_hover_text("An empty list of your own").clicked() {
                    self.new_one(String::new(), String::new());
                }
            });
        });
        if !self.begun {
            return;
        }
        ui.horizontal(|ui| {
            ui.label(theme::muted("Name"));
            let r = ui.add(egui::TextEdit::singleline(&mut self.name).hint_text("hats").desired_width(260.0).margin(Margin::symmetric(10, 6)).background_color(theme::CANVAS));
            self.changed |= r.changed();
            if !own && self.old.is_some() {
                ui.label(theme::muted("Comes with the app. Your changes are kept as your own."));
            }
        });
        egui::ScrollArea::vertical().id_salt("list").min_scrolled_height(300.0).max_height(300.0).show(ui, |ui| {
            let edit = egui::TextEdit::multiline(&mut self.text).hint_text("One entry in each line").desired_rows(15).desired_width(f32::INFINITY).margin(Margin::same(10)).background_color(theme::CANVAS);
            self.changed |= ui.add(edit).changed();
        });
        ui.horizontal(|ui| {
            ui.set_min_height(30.0);
            if ui.add_enabled(self.changed && !self.name.trim().is_empty(), egui::Button::new("Save")).clicked() {
                match lists.save(self.old.as_deref().filter(|_| own), &self.name, &self.text) {
                    Ok(name) => self.open(lists, &name),
                    Err(e) => self.problem = Some(e),
                }
            }
            match &self.problem {
                Some(p) => drop(ui.label(RichText::new(p).color(theme::WARN))),
                None => drop(ui.label(theme::muted(format!("{} entries", self.text.lines().filter(|l| !l.trim().is_empty() && !l.trim().starts_with('#')).count())))),
            }
        });
    }
}

/// The lists whose name or first words hold this, to pick one.
pub fn menu(ui: &mut egui::Ui, lists: &Lists, part: &str, now: Option<&str>, width: f32) -> Option<String> {
    let part = part.trim().to_lowercase();
    let mut all: Vec<_> = lists.all().into_iter().filter(|(name, some)| name.to_lowercase().contains(&part) || some.to_lowercase().contains(&part)).collect();
    // Those that begin like it come first.
    all.sort_by_key(|(name, _)| !name.to_lowercase().starts_with(&part));
    ui.set_width(width);
    ui.spacing_mut().item_spacing.y = 0.0;
    let mut picked = None;
    egui::ScrollArea::vertical().max_height(270.0).show(ui, |ui| {
        for (name, some) in &all {
            let most = (width / 9.5) as usize;
            let some = if some.chars().count() > most { some.chars().take(most).collect::<String>() + "…" } else { some.clone() };
            if choice_row(ui, name, &some, now == Some(name)).clicked() {
                picked = Some(name.to_string());
            }
        }
        if all.is_empty() {
            ui.allocate_ui(Vec2::new(width, 30.0), |ui| ui.label(RichText::new("No list with this name").font(FontId::proportional(14.5)).color(theme::MUTED)));
        }
    });
    picked
}
