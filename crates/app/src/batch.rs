//! The images of one press of Generate, side by side below the large one: they come in one
//! after another, so that a batch that goes wrong can be stopped, and the best one picked.

use std::path::PathBuf;

use eframe::egui::{self, Align, Color32, Layout, Pos2, Rect, Sense, Stroke, StrokeKind, UiBuilder, Vec2};

use crate::app::{icon_button, square};
use crate::gallery::Gallery;
use crate::{icons, theme};

const SIDE: f32 = 56.0;
const GAP: f32 = 6.0;
/// What the strip needs, with the room above it.
pub const HEIGHT: f32 = SIDE + 22.0;

struct Made {
    file: PathBuf,
    seed: Option<u32>,
    /// The name of its style, which differs with the dice.
    style: Option<&'static str>,
    /// The words from the lists.
    picked: String,
}

#[derive(Default)]
pub struct Batch {
    made: Vec<Made>,
    /// How many there will be. The strip is there from two on.
    of: usize,
    running: bool,
    /// The finished one that is looked at while others are made. None comes in its place.
    held: Option<PathBuf>,
    /// The second click deletes.
    sure: bool,
}

pub enum Act {
    /// The one that is being made.
    Watch,
    /// This one, by its place in the gallery.
    Show(usize),
    /// Only this one of the batch stays.
    Keep(usize),
}

impl Batch {
    pub fn begin(&mut self, of: u32) {
        *self = Self { of: of as usize, running: of > 1, ..Self::default() };
    }

    pub fn add(&mut self, file: Option<PathBuf>, seed: Option<u32>, style: Option<&'static str>, picked: String) {
        if let (true, Some(file)) = (self.running, file) {
            self.made.push(Made { file, seed, style, picked });
        }
    }

    /// All were made, or it was stopped. Nothing more comes into the empty places.
    pub fn end(&mut self) {
        if self.running {
            (self.running, self.held, self.of) = (false, None, self.made.len());
        }
    }

    pub fn is_there(&self) -> bool {
        self.of > 1
    }

    /// The place in the gallery of the finished one to show while others are made.
    pub fn held(&self, gallery: &Gallery) -> Option<usize> {
        gallery.place_of(self.held.as_ref()?)
    }

    /// What is written below it.
    pub fn about_held(&self) -> String {
        let at = self.made.iter().position(|m| Some(&m.file) == self.held.as_ref());
        at.map_or(String::new(), |i| self.about(i))
    }

    fn about(&self, i: usize) -> String {
        let m = &self.made[i];
        let mut text = format!("Image {} of {}", i + 1, self.of);
        if let Some(seed) = m.seed {
            text += &format!(", seed {seed}");
        }
        if let Some(style) = m.style {
            text += &format!(", {style}");
        }
        if !m.picked.is_empty() {
            text += &format!(": {}", m.picked);
        }
        text
    }

    /// Every other image of the batch, by its file.
    pub fn others(&self, kept: &std::path::Path) -> Vec<PathBuf> {
        self.made.iter().map(|m| m.file.clone()).filter(|f| f != kept).collect()
    }

    /// `part` is how far the one is that is being made.
    pub fn show(&mut self, ui: &mut egui::Ui, area: Rect, gallery: &mut Gallery, part: f32) -> Option<Act> {
        // Those that were deleted elsewhere leave the strip as well.
        self.made.retain(|m| gallery.place_of(&m.file).is_some());
        if !self.running {
            self.of = self.made.len();
        }
        let mut act = None;
        let shown = gallery.shown.and_then(|i| gallery.pictures[i].file.clone());
        let on = if self.running { self.held.clone() } else { shown.clone().filter(|s| self.made.iter().any(|m| m.file == *s)) };
        let picks = !self.running && on.is_some() && self.made.len() > 1;
        let room = if !picks { 0.0 } else if self.sure { 190.0 } else { 160.0 };
        let strip = Rect::from_min_max(Pos2::new(area.left(), area.bottom() - SIDE - 8.0), Pos2::new(area.right() - room, area.bottom()));
        ui.scope_builder(UiBuilder::new().max_rect(strip), |ui| {
            // The wheel is enough, without Shift.
            ui.style_mut().always_scroll_the_only_direction = true;
            // The newest stays in view, unless someone scrolls back.
            egui::ScrollArea::horizontal().id_salt("batch").stick_to_right(self.running).auto_shrink([true, true]).show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = GAP;
                    // Only the next one is empty in a long batch: a row of a hundred says nothing.
                    let empty = if self.running { (self.of - self.made.len().min(self.of)).min(if self.of > 20 { 1 } else { 20 }) } else { 0 };
                    for i in 0..self.made.len() + empty {
                        let (rect, r) = ui.allocate_exact_size(Vec2::splat(SIDE), Sense::click());
                        if !ui.is_rect_visible(rect) {
                            continue;
                        }
                        let p = ui.painter();
                        let now = i == self.made.len();
                        if i >= self.made.len() {
                            p.rect_filled(rect, 0.0, Color32::from_black_alpha(150));
                            if now {
                                let done = rect.with_min_y(rect.bottom() - rect.height() * part.clamp(0.12, 1.0));
                                theme::stripes(p, done, theme::YELLOW, true);
                            }
                            let ink = if now && self.held.is_none() { theme::YELLOW } else { theme::RAIL };
                            p.rect_stroke(rect, 0.0, Stroke::new(if now { 2.0 } else { 1.0 }, ink), StrokeKind::Inside);
                            r.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, now, "The image being made"));
                            if now && r.on_hover_text("The one being made").clicked() {
                                self.held = None;
                                act = Some(Act::Watch);
                            }
                            continue;
                        }
                        let file = self.made[i].file.clone();
                        let Some(place) = gallery.place_of(&file) else { continue };
                        gallery.want_small(place);
                        let picture = &gallery.pictures[place];
                        match picture.small.as_ref().or(picture.full.as_ref()) {
                            Some(t) => square(ui, t, rect),
                            None => drop(ui.painter().rect_filled(rect, 0.0, theme::RAISED)),
                        }
                        let chosen = on.as_ref() == Some(&file);
                        if chosen || r.hovered() || r.has_focus() {
                            ui.painter().rect_stroke(rect, 0.0, Stroke::new(2.0, if chosen { theme::YELLOW } else { theme::TEXT }), StrokeKind::Inside);
                        }
                        let about = self.about(i);
                        r.widget_info(|| egui::WidgetInfo::selected(egui::Role::RadioButton, true, chosen, about.clone()));
                        if r.on_hover_text(about).clicked() {
                            self.held = self.running.then_some(file);
                            self.sure = false;
                            act = Some(Act::Show(place));
                        }
                    }
                });
            });
        });
        let Some(kept) = gallery.shown.filter(|_| picks) else {
            self.sure = false;
            return act;
        };
        let end = Rect::from_min_max(Pos2::new(area.right() - room, area.bottom() - SIDE - 8.0), Pos2::new(area.right(), area.bottom() - 8.0));
        ui.scope_builder(UiBuilder::new().max_rect(end).layout(Layout::right_to_left(Align::Center)), |ui| {
            if !self.sure {
                self.sure = ui.button("Keep only this one").on_hover_text("Moves the others of this batch to the Recycle Bin. It asks once more").clicked();
                return;
            }
            if icon_button(ui, "Keep them all", &icons::CLOSE).clicked() {
                self.sure = false;
            }
            let many = self.made.len() - 1;
            if ui.button(format!("Delete {many} other{}", if many == 1 { "" } else { "s" })).on_hover_text("They go to the Recycle Bin, and this one stays").clicked() {
                self.sure = false;
                act = Some(Act::Keep(kept));
            }
        });
        act
    }
}
