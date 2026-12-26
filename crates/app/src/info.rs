//! What an image was made with, from the notes in its file.

use std::path::Path;

use eframe::egui::{self, Align, Align2, Layout, RichText, ScrollArea, Stroke, Vec2};

use crate::app::{copy_button, icon_button, line};
use crate::gallery::{prompt_in, text_in};
use crate::sizes::Size;
use crate::{icons, theme};

pub struct Info {
    prompt: String,
    rows: Vec<(String, String)>,
}

impl Info {
    pub fn new(file: &Path, size: Option<Size>) -> Self {
        let mut rows = rows(&text_in(file, "settings").unwrap_or_default());
        if let Some(s) = size {
            let now = format!("{} × {}", s.w, s.h);
            // Only where it was made larger afterwards.
            rows.retain(|(name, value)| name != "Made at" || *value != now);
            rows.insert(0, ("Size".into(), now));
        }
        rows.push(("File".into(), file.file_name().unwrap_or_default().to_string_lossy().into_owned()));
        Info { prompt: prompt_in(file).unwrap_or_default(), rows }
    }

    /// False once it is closed: with its button, Esc, or a click beside it.
    pub fn show(&self, ctx: &egui::Context) -> bool {
        let look = egui::Frame::new().fill(theme::PANEL).stroke(Stroke::new(1.0, theme::LINE)).inner_margin(20);
        let id = egui::Id::unique("info");
        let area = egui::Modal::default_area(id).anchor(Align2::CENTER_CENTER, Vec2::ZERO);
        let modal = egui::Modal::new(id).area(area).frame(look).show(ctx, |ui| {
            ui.set_width(520.0);
            let mut open = true;
            ui.horizontal(|ui| {
                ui.label(RichText::new("IMAGE INFO").font(theme::black(18.0)));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| open = !icon_button(ui, "Close (Esc)", &icons::CLOSE).clicked());
            });
            ui.add_space(8.0);
            for (name, value) in &self.rows {
                line(ui, name, |ui| {
                    ui.add_space(6.0);
                    ui.add(egui::Label::new(value).wrap().selectable(true));
                });
            }
            if !self.prompt.is_empty() {
                line(ui, "Prompt", |ui| copy_button(ui, "Copy the prompt", &self.prompt));
                ScrollArea::vertical().max_height(240.0).min_scrolled_height(240.0).show(ui, |ui| {
                    ui.set_max_width(ui.available_width() - 14.0);
                    ui.add(egui::Label::new(RichText::new(&self.prompt).size(13.5)).wrap().selectable(true));
                });
            }
            open
        });
        modal.inner && !modal.should_close()
    }
}

/// The notes are written by `worker::make`, for people as well.
fn rows(settings: &str) -> Vec<(String, String)> {
    const NAMES: [(&str, &str); 11] = [
        ("seed ", "Seed"),
        ("model ", "Model"),
        ("LoRA ", "LoRA"),
        ("guidance ", "Guidance"),
        ("VSF ", "VSF"),
        ("negative prompt ", "Negative prompt"),
        ("edited from ", "Edited from"),
        ("prompt boost ", "Prompt boost"),
        ("style ", "Style"),
        ("character ", "Character"),
        ("variety ", "Variety"),
    ];
    let mut rows: Vec<(String, String)> = Vec::new();
    for part in settings.split(", ").filter(|p| !p.is_empty()) {
        let named = NAMES.iter().find_map(|(start, name)| Some((*name, part.strip_prefix(start)?)));
        let (name, value) = match (named, part.strip_suffix(" steps"), part.strip_prefix("upscaled ")) {
            (Some(n), ..) => n,
            (_, Some(n), _) => ("Steps", n),
            (.., Some(how)) => ("Upscaled", how),
            _ if part.split(" x ").all(|n| n.parse::<u32>().is_ok()) => ("Made at", part),
            // A comma in the name of a file or a style.
            _ => {
                if let Some(last) = rows.last_mut() {
                    last.1 += &format!(", {part}");
                }
                continue;
            }
        };
        rows.push((name.into(), value.replace(" x ", " × ")));
    }
    rows
}

#[cfg(test)]
mod tests {
    use super::rows;

    #[test]
    fn reads_the_notes() {
        let text = "seed 7, 1664 x 2496, 8 steps, model Krea, LoRA red, blue at 0.9, prompt boost 1.00, upscaled 2 times with SeedVR2";
        let found = rows(text);
        let found: Vec<_> = found.iter().map(|(a, b)| (a.as_str(), b.as_str())).collect();
        let right = [("Seed", "7"), ("Made at", "1664 × 2496"), ("Steps", "8"), ("Model", "Krea"), ("LoRA", "red, blue at 0.9"), ("Prompt boost", "1.00"), ("Upscaled", "2 times with SeedVR2")];
        assert_eq!(found, right);
        assert!(rows("").is_empty());
    }
}
