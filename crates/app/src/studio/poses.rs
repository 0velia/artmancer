//! Pose cards: a small picture of a mannequin with a name. A click puts its pose on another one.
//! The user's own are files in the folder `user/poses`, so they can be kept and given away.

use std::path::{Path, PathBuf};

use eframe::egui::{self, Align2, Color32, ColorImage, Context, FontId, Key, Popup, Pos2, Rect, Sense, Stroke, TextureHandle, TextureOptions, Vec2};
use figure::{Figure, Pose};
use serde::{Deserialize, Serialize};

use crate::app::{action, icon_button};
use crate::{icons, store, theme};

const CARD: Vec2 = Vec2::new(88.0, 118.0);
const COLUMNS: usize = 4;
const GAP: f32 = 8.0;
const NAME: f32 = 22.0;
/// The longer side of its picture, for screens with two pixels per point.
const DRAWN: u32 = 200;

/// How a mannequin stands, and from where it is seen. Not who it is.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Kept {
    pose: Pose,
    around: f32,
    above: f32,
}

impl Kept {
    pub fn of(f: &Figure) -> Self {
        Self { pose: f.pose, around: f.around, above: f.above }
    }

    pub fn on(self, f: Figure) -> Figure {
        Figure { pose: self.pose, around: self.around, above: self.above, ..f }
    }

    fn is_fine(&self) -> bool {
        serde_json::to_string(self).is_ok_and(|t| !t.contains("null"))
    }
}

struct Card {
    name: String,
    /// Only the user's own have one.
    file: Option<PathBuf>,
    kept: Kept,
    look: Option<TextureHandle>,
}

#[derive(Default)]
pub struct Cards {
    all: Option<Vec<Card>>,
    /// The name of the new one, while it is typed.
    naming: Option<String>,
    /// Shows them without a click.
    pub open: bool,
}

fn folder() -> PathBuf {
    store::home().join("user/poses")
}

fn read(folder: &Path) -> Vec<Card> {
    let mut own: Vec<Card> = std::fs::read_dir(folder)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|f| f.extension().is_some_and(|e| e.eq_ignore_ascii_case("json")))
        .filter_map(|f| {
            let kept: Kept = serde_json::from_slice(&std::fs::read(&f).ok()?).ok()?;
            Some(Card { name: f.file_stem()?.to_string_lossy().into_owned(), file: Some(f), kept, look: None }).filter(|c| c.kept.is_fine())
        })
        .collect();
    own.sort_by_key(|c| c.name.to_lowercase());
    own
}

/// Never over another one.
fn write(folder: &Path, name: &str, kept: Kept) -> Result<(), String> {
    std::fs::create_dir_all(folder).map_err(|e| e.to_string())?;
    let name = super::file_name(name);
    let names = std::iter::once(name.clone()).chain((2..).map(|n| format!("{name} {n}")));
    let file = names.map(|n| folder.join(format!("{n}.json"))).find(|f| !f.exists()).expect("there is no end of numbers");
    std::fs::write(file, serde_json::to_vec_pretty(&kept).map_err(|e| e.to_string())?).map_err(|e| e.to_string())
}

fn drawn(ctx: &Context, kept: Kept) -> TextureHandle {
    let img = kept.on(Figure::new(kept.pose)).draw(false);
    // Only the figure, without the room around it.
    let (mut l, mut t, mut r, mut b) = (img.width(), img.height(), 1, 1);
    for (x, y, _) in img.enumerate_pixels().filter(|p| p.2 .0[3] > 8) {
        (l, t, r, b) = (l.min(x), t.min(y), r.max(x + 1), b.max(y + 1));
    }
    let part = image::imageops::crop_imm(&img, l.min(r - 1), t.min(b - 1), r.saturating_sub(l).max(1), b.saturating_sub(t).max(1)).to_image();
    let small = image::DynamicImage::ImageRgba8(part).thumbnail(DRAWN, DRAWN).into_rgba8();
    let color = ColorImage::from_rgba_unmultiplied([small.width() as usize, small.height() as usize], &small);
    ctx.load_texture("pose card", color, TextureOptions::LINEAR)
}

impl Cards {
    /// What a mannequin's pose is called, if there is a card for it.
    pub fn called(&mut self, f: &Figure) -> Option<&str> {
        let kept = Kept::of(f);
        self.all().iter().find(|c| c.kept.pose == kept.pose).map(|c| c.name.as_str())
    }

    fn all(&mut self) -> &mut Vec<Card> {
        self.all.get_or_insert_with(|| {
            let ready = figure::poses().into_iter().enumerate().map(|(n, name)| {
                let (pose, around) = figure::pose(n);
                Card { name: name.into(), file: None, kept: Kept { pose, around, above: 0.0 }, look: None }
            });
            read(&folder()).into_iter().chain(ready).collect()
        })
    }

    /// The cards below their button. Gives the one that was clicked, and whether a photo was
    /// asked for.
    pub fn show(&mut self, ui: &egui::Ui, button: &egui::Response, now: &Figure) -> (Option<Kept>, bool, Option<String>) {
        let (mut new, mut photo, mut problem) = (None, false, None);
        if button.clicked() {
            // Files may have come since.
            (self.all, self.naming) = (None, None);
        }
        if std::mem::take(&mut self.open) {
            Popup::open_id(ui.ctx(), Popup::default_response_id(button));
        }
        let own = Kept::of(now);
        let shown = Popup::menu(button).align(egui::RectAlign::LEFT_START).gap(10.0).close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside).show(|ui| {
            ui.set_width(COLUMNS as f32 * (CARD.x + GAP) + 8.0);
            ui.horizontal(|ui| {
                if let Some(name) = &mut self.naming {
                    let edit = ui.add(egui::TextEdit::singleline(name).hint_text("A name for it").desired_width(190.0).margin(egui::Margin::symmetric(8, 6)));
                    edit.request_focus();
                    let enter = ui.input(|i| i.key_pressed(Key::Enter));
                    if (action(ui, &icons::CHECK, "Save", !name.trim().is_empty()).clicked() || enter) && !name.trim().is_empty() {
                        problem = write(&folder(), name, own).err().map(|e| format!("The pose could not be saved: {e}"));
                        (self.all, self.naming) = (None, None);
                    }
                } else if action(ui, &icons::PLUS, "Save this pose", true).on_hover_text("As a card of your own, for every scene").clicked() {
                    self.naming = Some(String::new());
                }
                photo = action(ui, &icons::LOAD, "From a photo", true).on_hover_text("Finds the person in a photo and takes over the pose").clicked();
                if photo {
                    ui.close();
                }
            });
            ui.add_space(6.0);
            let mut gone = None;
            egui::ScrollArea::vertical().max_height(3.6 * (CARD.y + GAP)).auto_shrink([false, true]).show(ui, |ui| {
                ui.spacing_mut().item_spacing = Vec2::splat(GAP);
                let ctx = ui.ctx().clone();
                let all = self.all();
                // One in each frame, so that nothing halts.
                if let Some(c) = all.iter_mut().find(|c| c.look.is_none()) {
                    c.look = Some(drawn(&ctx, c.kept));
                    ctx.request_repaint();
                }
                for (row, cards) in all.chunks(COLUMNS).enumerate() {
                    ui.horizontal(|ui| {
                        for (i, c) in cards.iter().enumerate() {
                            let (clicked, bin) = card(ui, c, c.kept == own);
                            if clicked {
                                new = Some(c.kept);
                            }
                            if bin {
                                gone = Some(row * COLUMNS + i);
                            }
                        }
                    });
                }
            });
            if new.is_some() {
                ui.close();
            }
            gone
        });
        if let Some(card) = shown.and_then(|s| s.inner).and_then(|i| self.all.as_mut().map(|a| a.remove(i))) {
            if let Some(Err(e)) = card.file.map(std::fs::remove_file) {
                problem = Some(format!("The card could not be deleted: {e}"));
            }
        }
        (new, photo, problem)
    }
}

/// Whether it was clicked, and whether it should go.
fn card(ui: &mut egui::Ui, c: &Card, on: bool) -> (bool, bool) {
    let (rect, r) = ui.allocate_exact_size(CARD, Sense::click());
    r.widget_info(|| egui::WidgetInfo::selected(egui::Role::Button, true, on, &c.name));
    let p = ui.painter();
    p.rect_filled(rect, 0.0, if r.hovered() { theme::HOVER } else { theme::RAISED });
    if let Some(look) = &c.look {
        let place = rect.with_max_y(rect.bottom() - NAME).shrink(6.0);
        egui::Image::from_texture(look).paint_at(ui, crate::app::fit(look.resolution_vec2(), place));
    }
    if on {
        p.rect_stroke(rect, 0.0, Stroke::new(2.0, theme::YELLOW), egui::StrokeKind::Inside);
    }
    let text = p.layout(c.name.clone(), FontId::proportional(13.0), if on { theme::YELLOW } else { theme::TEXT }, f32::INFINITY);
    let foot = rect.with_min_y(rect.bottom() - NAME).shrink2(Vec2::new(6.0, 0.0));
    // Too long a name begins at the left.
    let left = if text.size().x > foot.width() { foot.left() } else { foot.center().x - text.size().x / 2.0 };
    p.with_clip_rect(foot.intersect(ui.clip_rect())).galley(Pos2::new(left, foot.center().y - text.size().y / 2.0 - 1.0), text, Color32::WHITE);
    let mut bin = false;
    if c.file.is_some() && ui.rect_contains_pointer(rect) {
        let corner = Rect::from_min_size(Align2::RIGHT_TOP.align_size_within_rect(Vec2::splat(26.0), rect).min, Vec2::splat(26.0));
        bin = ui.scope_builder(egui::UiBuilder::new().id_salt(&c.name).max_rect(corner), |ui| icon_button(ui, "Delete this card", &icons::TRASH).clicked()).inner;
    }
    let clicked = r.clicked() && !bin;
    r.on_hover_text(&c.name);
    (clicked, bin)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_card_brings_the_pose_back() {
        let folder = std::env::temp_dir().join(format!("artmancer-poses-{}", std::process::id()));
        let (pose, _) = figure::pose(3);
        let kept = Kept { pose, around: 30.0, above: -10.0 };
        write(&folder, "On the run?", kept).unwrap();
        write(&folder, "On the run?", kept).unwrap();
        std::fs::write(folder.join("other.json"), "{}").unwrap();
        let all = read(&folder);
        std::fs::remove_dir_all(&folder).unwrap();
        assert_eq!(all.len(), 2);
        assert_ne!(all[0].name, all[1].name);
        // Who the other one is stays.
        let child = Figure { age: 0.1, ..Figure::new(figure::pose(0).0) };
        let new = all[0].kept.on(child);
        assert_eq!((new.pose, new.around, new.above, new.age), (pose, 30.0, -10.0, 0.1));
    }
}
