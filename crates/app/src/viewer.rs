//! One picture in a large window of its own, to look at its details.

use std::path::PathBuf;
use std::sync::mpsc::{channel, Receiver};
use std::sync::Arc;

use eframe::egui::{self, Align, Align2, ColorImage, CursorIcon, FontId, Layout, Rect, Sense, Stroke, TextureHandle, TextureOptions, Vec2};

use crate::gallery::{self, LARGEST};
use crate::sizes::Size;
use crate::theme;

/// Pixels of the screen for one of the picture.
pub const MOST: f32 = 8.0;
/// The line between before and after can be taken from this far away.
const REACH: f32 = 14.0;

pub struct Viewer {
    size: Size,
    texture: TextureHandle,
    /// The same with all its pixels, when the usual one was shrunk. Freed with the viewer,
    /// because the models need the graphics card.
    sharp: Option<Receiver<TextureHandle>>,
    /// The picture before it was upscaled.
    before: Option<TextureHandle>,
    compare: bool,
    /// Where the line between the two is, from 0 to 1 of the picture's width.
    line: f32,
    /// `None` fits it to the window.
    zoom: Option<f32>,
    /// From the middle of the window to the middle of the picture.
    offset: Vec2,
}

impl Viewer {
    pub fn new(ctx: &egui::Context, size: Size, texture: TextureHandle, file: Option<PathBuf>, before: Option<Arc<ColorImage>>) -> Self {
        let sharp = file.filter(|_| size.w.max(size.h) > LARGEST).map(|file| {
            let (out, sharp) = channel();
            let ctx = ctx.clone();
            std::thread::spawn(move || {
                let most = ctx.input(|i| i.max_texture_side) as u32;
                if let Ok(img) = image::open(file) {
                    let texture = ctx.load_texture("whole picture", gallery::at_most(img.into_rgb8(), most), TextureOptions::LINEAR);
                    let _ = out.send(texture);
                    ctx.request_repaint();
                }
            });
            sharp
        });
        let before = before.map(|b| ctx.load_texture("before", b, TextureOptions::LINEAR));
        Viewer { size, texture, sharp, compare: before.is_some(), before, line: 0.5, zoom: None, offset: Vec2::ZERO }
    }

    /// False once it is closed: with its button, Esc, or a click beside the picture.
    pub fn show(&mut self, ctx: &egui::Context) -> bool {
        let look = egui::Frame::new().fill(theme::CANVAS).stroke(Stroke::new(1.0, theme::LINE));
        let id = egui::Id::unique("viewer");
        // Lower than the middle, to leave the window's buttons free.
        let area = egui::Modal::default_area(id).anchor(Align2::CENTER_CENTER, Vec2::new(0.0, 14.0));
        let modal = egui::Modal::new(id).area(area).frame(look).show(ctx, |ui| {
            ui.set_min_size(ctx.content_rect().size() - Vec2::new(56.0, 84.0));
            self.inside(ui)
        });
        modal.inner && !modal.should_close()
    }

    fn inside(&mut self, ui: &mut egui::Ui) -> bool {
        if let Some(texture) = self.sharp.as_ref().and_then(|s| s.try_recv().ok()) {
            (self.texture, self.sharp) = (texture, None);
        }
        let (bar, area) = ui.max_rect().shrink(12.0).split_top_bottom_at_y(ui.max_rect().top() + 42.0);
        let area = area.with_min_y(area.top() + 8.0);
        let mut open = true;
        let dots = ui.ctx().pixels_per_point();
        let whole = Vec2::new(self.size.w as f32, self.size.h as f32) / dots;
        let fit = (area.size() / whole).min_elem();
        let before = self.zoom.unwrap_or(fit);
        let r = ui.interact(area, ui.scope_id().with("viewer"), Sense::click_and_drag());
        let compare = self.compare && self.before.is_some();
        let line = compare.then(|| {
            let on_it = Rect::from_center_size(area.center() + self.offset, whole * before);
            let x = self.line_at(on_it, area);
            let strip = Rect::from_x_y_ranges(x - REACH..=x + REACH, area.intersect(on_it).y_range());
            let h = ui.interact(strip, ui.scope_id().with("line"), Sense::drag()).on_hover_and_drag_cursor(CursorIcon::ResizeHorizontal);
            if let (true, Some(p)) = (h.dragged(), h.interact_pointer_pos()) {
                self.line = ((p.x - on_it.left()) / on_it.width()).clamp(0.0, 1.0);
            }
            h
        });
        let on_line = line.as_ref().is_some_and(|h| h.hovered() || h.dragged());

        let mut zoom = self.zoom;
        let turn = ui.input(|i| (i.smooth_scroll_delta().y / 240.0).exp() * i.zoom_delta());
        if (r.hovered() || on_line) && turn != 1.0 {
            let new = (before * turn).clamp(fit.min(1.0), MOST.max(fit));
            zoom = (new > fit).then_some(new);
        }
        let on_it = Rect::from_center_size(area.center() + self.offset, whole * before);
        if r.clicked() && !r.interact_pointer_pos().is_some_and(|p| on_it.contains(p)) {
            open = false;
        } else if r.clicked() {
            zoom = if self.zoom.is_some() { None } else { Some((fit * 1.5).max(1.0)) };
        }
        if zoom != self.zoom {
            let at = r.hover_pos().or(line.as_ref().and_then(|h| h.hover_pos())).map_or(Vec2::ZERO, |p| p - area.center());
            self.offset = kept_under(at, self.offset, before, zoom.unwrap_or(fit));
            self.zoom = zoom;
        }
        self.offset += r.drag_delta();
        let shown = whole * self.zoom.unwrap_or(fit);
        // No further than its edges.
        let room = ((shown - area.size()) / 2.0).max(Vec2::ZERO);
        self.offset = self.offset.clamp(-room, room);

        let rect = Rect::from_center_size(area.center() + self.offset, shown);
        let mut inner = ui.new_child(egui::UiBuilder::new().max_rect(area));
        inner.set_clip_rect(area);
        egui::Image::from_texture(&self.texture).paint_at(&inner, rect);
        if let (true, Some(old)) = (compare, &self.before) {
            let (x, seen) = (self.line_at(rect, area), area.intersect(rect));
            inner.set_clip_rect(area.with_max_x(x));
            egui::Image::from_texture(old).paint_at(&inner, rect);
            inner.set_clip_rect(area);
            let p = inner.painter();
            p.vline(x, seen.y_range(), Stroke::new(2.0, theme::YELLOW));
            let knob = Rect::from_center_size(egui::pos2(x, seen.center().y), Vec2::new(10.0, 44.0));
            p.rect_filled(knob, 0.0, if on_line { theme::TEXT } else { theme::YELLOW });
            for (word, side, align) in [("Before", -1.0, Align2::RIGHT_TOP), ("After", 1.0, Align2::LEFT_TOP)] {
                let words = p.layout_no_wrap(word.into(), FontId::proportional(13.5), theme::TEXT);
                let at = align.anchor_size(egui::pos2(x + side * 8.0, seen.top() + 8.0), words.size() + Vec2::new(12.0, 6.0));
                p.rect_filled(at, 0.0, theme::CANVAS);
                p.galley(at.min + Vec2::new(6.0, 3.0), words, theme::TEXT);
            }
        }

        ui.scope_builder(egui::UiBuilder::new().max_rect(bar).layout(Layout::right_to_left(Align::Center)), |ui| {
            open &= !crate::app::icon_button(ui, "Close (Esc)", &crate::icons::CLOSE).clicked();
            if self.before.is_some() {
                let hint = "Before and after upscaling, with a line you can drag";
                if ui.add(egui::Button::new("Compare").selected(self.compare)).on_hover_text(hint).clicked() {
                    self.compare = !self.compare;
                }
            }
            for (name, to, hint) in [("100%", Some(1.0), "Every pixel as it is"), ("Fit", None, "The whole image")] {
                if ui.add(egui::Button::new(name).selected(self.zoom == to)).on_hover_text(hint).clicked() {
                    (self.zoom, self.offset) = (to, Vec2::ZERO);
                }
            }
        });
        let words = format!("{} × {}   {:.0}%   Scroll to zoom, drag to move", self.size.w, self.size.h, self.zoom.unwrap_or(fit) * 100.0);
        ui.painter().text(bar.left_center(), Align2::LEFT_CENTER, words, FontId::proportional(13.5), theme::MUTED);
        open
    }

    /// Never out of sight, or nobody could take it.
    fn line_at(&self, picture: Rect, area: Rect) -> f32 {
        let seen = area.intersect(picture);
        (picture.left() + picture.width() * self.line).min(seen.right()).max(seen.left())
    }
}

/// The new offset, so that what is under the pointer stays there.
pub fn kept_under(pointer: Vec2, offset: Vec2, before: f32, after: f32) -> Vec2 {
    pointer - (pointer - offset) * (after / before)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zooms_where_the_pointer_is() {
        let (pointer, offset) = (Vec2::new(120.0, -40.0), Vec2::new(10.0, 6.0));
        let new = kept_under(pointer, offset, 0.5, 2.0);
        // The spot of the picture under the pointer, before and after.
        assert!(((pointer - offset) / 0.5 - (pointer - new) / 2.0).length() < 1e-4);
        assert_eq!(kept_under(pointer, offset, 1.0, 1.0), offset);
    }
}
