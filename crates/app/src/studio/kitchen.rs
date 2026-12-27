//! The user's own recipes as cards. One brings back a whole scene, with its styles,
//! light and model, or the face of somebody new. Each is a file in the folder `user/recipes`.

use std::path::{Path, PathBuf};

use eframe::egui::{self, Align2, Color32, FontId, Pos2, Rect, Sense, Stroke, StrokeKind, TextureHandle, TextureOptions, UiBuilder, Vec2};
use serde::{Deserialize, Serialize};

use super::{faces, scene, Light};
use crate::app::icon_button;
use crate::models::Family;
use crate::{gallery, icons, store, theme};

/// What a recipe has besides its scene.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Flavour {
    /// Each style with its strength.
    pub styles: Vec<(String, f64)>,
    /// All of them in one image.
    pub mix: bool,
    pub light: Light,
    /// What the image is made with.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub medium: Option<String>,
    pub model: Option<Family>,
    /// The layers only say who and what is in it.
    pub new_scene: bool,
}

struct Card {
    name: String,
    about: String,
    file: PathBuf,
    look: Option<TextureHandle>,
}

#[derive(Default)]
pub struct Drawer {
    pub open: bool,
    /// Read when the drawer opens.
    all: Option<Vec<Card>>,
}

pub enum Act {
    /// Begin with a new face, or go on with the one on the table.
    Face,
    Open(PathBuf),
    /// Keep the scene as a recipe.
    Save,
    Problem(String),
}

fn folder() -> PathBuf {
    store::home().join("user/recipes")
}

/// A file of this name that is not there yet.
pub fn free(name: &str, ending: &str) -> PathBuf {
    let name = super::file_name(name);
    let names = std::iter::once(name.clone()).chain((2..).map(|n| format!("{name} {n}")));
    names.map(|n| folder().join(format!("{n}.{ending}"))).find(|f| !f.exists()).expect("there is no end of numbers")
}

pub fn is_face(file: &Path) -> bool {
    file.extension().is_some_and(|e| e.eq_ignore_ascii_case(faces::ENDING))
}

fn read(folder: &Path) -> Vec<Card> {
    let mut files: Vec<_> = std::fs::read_dir(folder).into_iter().flatten().flatten().map(|f| f.path()).filter(|f| is_face(f) || super::is_scene(f) && !scene::is_json(f)).collect();
    files.sort_by_key(|f| std::cmp::Reverse(f.metadata().and_then(|m| m.modified()).ok()));
    let card = |f: PathBuf| {
        let (name, about) = if is_face(&f) { faces::about(&f)? } else { scene::about(&f)? };
        Some(Card { name, about, file: f, look: None })
    };
    files.into_iter().filter_map(card).collect()
}

impl Drawer {
    /// There may be another one now.
    pub fn forget(&mut self) {
        self.all = None;
    }

    /// `face`: a face is on the table. `can`: there is a scene to keep.
    pub fn show(&mut self, ui: &mut egui::Ui, now: Option<&Path>, face: Option<(&str, Option<&TextureHandle>)>, can: bool) -> Option<Act> {
        const GAP: f32 = 10.0;
        let ctx = ui.ctx().clone();
        let all = self.all.get_or_insert_with(|| read(&folder()));
        // One in each frame, so that nothing halts.
        if let Some(c) = all.iter_mut().find(|c| c.look.is_none()) {
            let img = scene::small_picture(&c.file).unwrap_or_else(|| image::RgbImage::new(1, 1));
            c.look = Some(ctx.load_texture("recipe", gallery::at_most(img, 400), TextureOptions::LINEAR));
            ctx.request_repaint();
        }
        let (mut act, mut gone) = (None, None);
        ui.add_enabled_ui(can, |ui| {
            if ui.add(egui::Button::new("Save this scene as a recipe").min_size(Vec2::new(ui.available_width(), 34.0))).on_hover_text("Its layers, poses, characters, words, styles, light and model. The card shows the last image you made of it.").clicked() {
                act = Some(Act::Save);
            }
        });
        ui.add_space(8.0);
        egui::ScrollArea::vertical().id_salt("recipes").auto_shrink([false, false]).show(ui, |ui| {
            ui.spacing_mut().item_spacing = Vec2::splat(GAP);
            let wide = ((ui.available_width() - GAP) / 2.0).floor();
            let size = Vec2::new(wide, wide + 48.0);
            // The first one is for somebody new.
            for row in 0..(all.len() + 1).div_ceil(2) {
                ui.horizontal(|ui| {
                    for n in row * 2..(row * 2 + 2).min(all.len() + 1) {
                        if n == 0 {
                            let (name, look) = face.unwrap_or(("Splicer", None));
                            let about = if face.is_some() { "On the table" } else { "Beta. A face from parts" };
                            if card(ui, size, name, about, look, true, false).0 {
                                act = Some(Act::Face);
                            }
                            continue;
                        }
                        let c = &all[n - 1];
                        let (clicked, bin) = card(ui, size, &c.name, &c.about, c.look.as_ref(), false, now == Some(&c.file));
                        if clicked {
                            act = Some(Act::Open(c.file.clone()));
                        }
                        if bin {
                            gone = Some(n - 1);
                        }
                    }
                });
            }
            let hint = if all.is_empty() { "Your recipes are kept here. Click one and everything in it comes back." } else { "Click a recipe and everything in it comes back. Undo brings back what you had before." };
            ui.label(theme::muted(hint));
        });
        if let Some(i) = gone {
            match trash::delete(&all[i].file) {
                Ok(()) => drop(all.remove(i)),
                Err(e) => act = Some(Act::Problem(format!("This recipe could not be deleted: {e}"))),
            }
        }
        act
    }
}

/// Whether it was clicked, and whether it should go.
fn card(ui: &mut egui::Ui, size: Vec2, name: &str, about: &str, look: Option<&TextureHandle>, new: bool, on: bool) -> (bool, bool) {
    let (rect, r) = ui.allocate_exact_size(size, Sense::click());
    r.widget_info(|| egui::WidgetInfo::selected(egui::Role::Button, true, on, format!("{name}, {about}")));
    let p = ui.painter();
    p.rect_filled(rect, 0.0, if r.hovered() { theme::HOVER } else { theme::RAISED });
    let place = Rect::from_min_size(rect.min, Vec2::splat(size.x)).shrink(2.0);
    match look {
        Some(t) => {
            // The middle of it fills the card, of a tall one the upper part: there is the face.
            let [w, h] = t.resolution().map(|v| v as f32);
            let (x, y) = ((h / w).min(1.0), (w / h).min(1.0));
            let from = Pos2::new((1.0 - x) / 2.0, (1.0 - y) * 0.3);
            p.image(t.id(), place, Rect::from_min_size(from, Vec2::new(x, y)), Color32::WHITE);
        }
        None => {
            p.rect_filled(place, 0.0, theme::PANEL);
            if new {
                theme::icon(p, &icons::HUMAN, place.center(), 48.0, theme::YELLOW);
            }
        }
    }
    let inside = p.with_clip_rect(rect.shrink2(Vec2::new(8.0, 0.0)).intersect(ui.clip_rect()));
    inside.text(Pos2::new(rect.left() + 10.0, rect.bottom() - 31.0), Align2::LEFT_CENTER, name, FontId::proportional(14.5), theme::TEXT);
    inside.text(Pos2::new(rect.left() + 10.0, rect.bottom() - 13.0), Align2::LEFT_CENTER, about, FontId::proportional(12.5), theme::MUTED);
    if on || r.has_focus() {
        p.rect_stroke(rect, 0.0, Stroke::new(2.0, theme::YELLOW), StrokeKind::Inside);
    }
    let mut bin = false;
    if !new && ui.rect_contains_pointer(rect) {
        let corner = Rect::from_min_size(Pos2::new(rect.right() - 34.0, rect.top() + 4.0), Vec2::splat(30.0));
        p.rect_filled(corner, 0.0, theme::PANEL);
        bin = ui.scope_builder(UiBuilder::new().id_salt(("delete", name)).max_rect(corner), |ui| icon_button(ui, "Move this recipe to the recycle bin", &icons::TRASH).clicked()).inner;
    }
    (r.clicked() && !bin, bin)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;

    #[test]
    fn recipes_are_cards_and_come_back() {
        let folder = std::env::var_os("KITCHEN").map_or_else(|| std::env::temp_dir().join(format!("artmancer-kitchen-{}", std::process::id())), PathBuf::from);
        let flavour = Flavour { styles: vec![("a".into(), 2.0), ("b".into(), 1.0)], mix: true, light: Light::Strong, medium: Some("Clay".into()), model: Some(Family::Qwen21), new_scene: true };
        let mut s = scene::Scene::default();
        (s.name, s.words, s.flavour) = ("Night chase".into(), "a street".into(), Some(flavour.clone()));
        s.add_figure("Runner".into(), figure::Figure::new(figure::pose(3).0));
        s.cover = Some(Arc::new(image::RgbImage::from_pixel(40, 30, image::Rgb([200, 40, 40]))));
        let file = folder.join("Night chase.scene");
        s.save(&file).unwrap();
        std::fs::write(folder.join("broken.face"), "no").unwrap();
        std::fs::write(folder.join("other.txt"), "no").unwrap();
        let cards = read(&folder);
        assert_eq!(cards.iter().map(|c| (c.name.as_str(), c.about.as_str())).collect::<Vec<_>>(), [("Night chase", "1 person, 2 styles")]);
        // Its card shows the image, not the scene.
        assert_eq!(scene::small_picture(&file).unwrap().get_pixel(5, 5).0, [200, 40, 40]);
        let back = scene::Scene::open(&file).unwrap();
        assert_eq!((back.flavour, back.words.as_str(), back.layers.len()), (Some(flavour), "a street", 1));
        if std::env::var_os("KITCHEN").is_none() {
            std::fs::remove_dir_all(&folder).unwrap();
        }
    }
}
