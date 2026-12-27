//! A large window to paint over the part of a picture that is made new.

use std::path::PathBuf;
use std::sync::mpsc::{channel, Receiver};
use std::sync::Arc;

use eframe::egui::{self, Align, Align2, Color32, ColorImage, CursorIcon, FontId, Key, Layout, Modifiers, PointerButton, Pos2, Rect, Sense, Stroke, TextureHandle, TextureOptions, Vec2};

use image::{GrayImage, RgbImage};

use crate::app::{action, icon_button, rail, switch};
use crate::finder::{self, Clicks};
use crate::gallery;
use crate::icons::{self, Icon};
use crate::mask::{Mask, Painted};
use crate::sizes::Size;
use crate::theme;
use crate::viewer::{kept_under, MOST};

/// How many times one can go back.
const BACK: usize = 20;
/// The width of the brush, in hundredths of the picture's longer side.
const WIDTHS: std::ops::RangeInclusive<f32> = 0.3..=30.0;
/// One press of [ or ].
const STEP: f32 = 1.2;
const SOFT: f32 = 6.0;

#[derive(Clone, Copy, PartialEq)]
enum Tool {
    Brush,
    Eraser,
    Lasso,
    /// Paints the whole thing under the pointer.
    Click,
}

const TOOLS: [(Tool, &str, &Icon, Key, &str); 4] = [
    (Tool::Brush, "Brush", &icons::BRUSH, Key::B, "Paint over what should change (B). The right mouse button erases."),
    (Tool::Eraser, "Eraser", &icons::ERASER, Key::E, "Take paint away (E)"),
    (Tool::Lasso, "Lasso", &icons::LASSO, Key::L, "Draw a line around something to fill it (L). With the right mouse button it erases."),
    (Tool::Click, "Click", &icons::POINTER, Key::C, "Click on a person or a thing, and all of it is painted (C). With the right mouse button its paint goes away."),
];

/// A stroke that is not finished.
struct Unfinished {
    erase: bool,
    /// On the grid of the mask. The brush only needs the last one.
    points: Vec<Pos2>,
}

pub struct Painter {
    file: PathBuf,
    size: Size,
    texture: TextureHandle,
    /// The same with more pixels, once it is read.
    sharp: Option<Receiver<TextureHandle>>,
    work: Painted,
    paint: TextureHandle,
    before: Vec<Mask>,
    after: Vec<Mask>,
    tool: Tool,
    width: f32,
    stroke: Option<Unfinished>,
    /// `None` fits it to the window.
    zoom: Option<f32>,
    offset: Vec2,
    /// For a mask: what to paint. There is nothing to choose for the edges then.
    task: Option<&'static str>,
    /// The picture, if it isn't a file.
    picture: Option<Arc<RgbImage>>,
    clicks: Option<Clicks>,
    problem: Option<String>,
}

/// Stripes, because one colour alone is hard to see on a picture that has it, too. `corner`
/// is where this part begins on the whole grid.
fn stripes(mask: &GrayImage, corner: [u32; 2], whole: u32) -> ColorImage {
    let (w, h) = mask.dimensions();
    let wide = (whole / 100).max(2);
    let [r, g, b, _] = theme::YELLOW.to_array();
    let pixels = mask.enumerate_pixels().map(|(x, y, v)| {
        let v = v.0[0] as f32;
        match (x + corner[0] + y + corner[1]) / wide % 2 {
            0 => Color32::from_rgba_unmultiplied(r, g, b, (v * 0.6) as u8),
            _ => Color32::from_black_alpha((v * 0.45) as u8),
        }
    });
    ColorImage::new([w as usize, h as usize], pixels.collect())
}

fn painted(mask: &Mask) -> ColorImage {
    stripes(&mask.0, [0, 0], mask.0.width().max(mask.0.height()))
}

/// What is painted, to lay over the picture.
pub fn overlay(ctx: &egui::Context, mask: &Mask) -> TextureHandle {
    ctx.load_texture("painted", painted(mask), TextureOptions::LINEAR)
}

impl Painter {
    /// `texture` stands in until the picture is read. `old` is what was painted before.
    pub fn new(ctx: &egui::Context, file: PathBuf, size: Size, texture: TextureHandle, old: Option<Painted>) -> Self {
        // No key should end up in the prompt.
        ctx.memory_mut(|m| m.stop_text_input());
        let (out, sharp) = channel();
        let (ctx2, file2) = (ctx.clone(), file.clone());
        std::thread::spawn(move || {
            let most = ctx2.input(|i| i.max_texture_side) as u32;
            if let Ok(img) = gallery::open(&file2) {
                let _ = out.send(ctx2.load_texture("picture to paint on", gallery::at_most(img.into_rgb8(), most), TextureOptions::LINEAR));
                ctx2.request_repaint();
            }
        });
        let work = old.unwrap_or_else(|| Painted { mask: Mask::new(size), soft: SOFT, close: true, alone: false, stand: None });
        let paint = overlay(ctx, &work.mask);
        Painter { file, size, texture, sharp: Some(sharp), work, paint, before: Vec::new(), after: Vec::new(), tool: Tool::Brush, width: 5.0, stroke: None, zoom: None, offset: Vec2::ZERO, task: None, picture: None, clicks: None, problem: None }
    }

    /// To choose a part of a picture that is not a file: `task` says which.
    pub fn choosing(ctx: &egui::Context, picture: RgbImage, old: Option<GrayImage>, task: &'static str) -> Self {
        ctx.memory_mut(|m| m.stop_text_input());
        let size = Size { w: picture.width(), h: picture.height() };
        let picture = Arc::new(picture);
        let texture = ctx.load_texture("picture to choose from", gallery::at_most(RgbImage::clone(&picture), ctx.input(|i| i.max_texture_side) as u32), TextureOptions::LINEAR);
        let work = Painted { mask: old.map_or_else(|| Mask::new(size), Mask), soft: 0.0, close: false, alone: false, stand: None };
        let paint = overlay(ctx, &work.mask);
        Painter { file: PathBuf::new(), size, texture, sharp: None, work, paint, before: Vec::new(), after: Vec::new(), tool: Tool::Brush, width: 12.0, stroke: None, zoom: None, offset: Vec2::ZERO, task: Some(task), picture: Some(picture), clicks: None, problem: None }
    }

    /// The picture it is for, and what is painted on it, if anything is.
    pub fn done(self) -> (PathBuf, Option<Painted>) {
        (self.file, Some(self.work).filter(|w| !w.mask.is_empty()))
    }

    #[cfg(debug_assertions)]
    pub fn demo(&mut self) {
        let (w, h) = self.work.mask.0.dimensions();
        let at = |x: f32, y: f32| Pos2::new(x * w as f32, y * h as f32);
        self.work.mask.line(at(0.35, 0.4), at(0.6, 0.45), 0.06 * w as f32, false);
        self.redraw();
    }

    #[cfg(debug_assertions)]
    pub fn demo_click(&mut self, ctx: &egui::Context, at: [f32; 2]) {
        self.tend_clicks(ctx);
        if let Some(c) = &mut self.clicks {
            c.ask(at, false);
        }
    }

    fn redraw(&mut self) {
        self.paint.set(painted(&self.work.mask), TextureOptions::LINEAR);
    }

    fn redraw_part(&mut self, [left, top, right, bottom]: [u32; 4]) {
        if right > left && bottom > top {
            let part = image::imageops::crop_imm(&self.work.mask.0, left, top, right - left, bottom - top).to_image();
            self.paint.set_partial([left as usize, top as usize], stripes(&part, [left, top], self.work.mask.0.width().max(self.work.mask.0.height())), TextureOptions::LINEAR);
        }
    }

    fn remember(&mut self) {
        self.after.clear();
        self.before.push(self.work.mask.clone());
        if self.before.len() > BACK {
            self.before.remove(0);
        }
    }

    fn back(&mut self) {
        if let Some(mask) = self.before.pop() {
            self.after.push(std::mem::replace(&mut self.work.mask, mask));
            self.redraw();
        }
    }

    fn forth(&mut self) {
        if let Some(mask) = self.after.pop() {
            self.before.push(std::mem::replace(&mut self.work.mask, mask));
            self.redraw();
        }
    }

    /// False once it is closed. What is painted is never lost by that.
    pub fn show(&mut self, ctx: &egui::Context) -> bool {
        let look = egui::Frame::new().fill(theme::CANVAS).stroke(Stroke::new(1.0, theme::LINE));
        let id = egui::Id::unique("painter");
        // Lower than the middle, to leave the window's buttons free.
        let area = egui::Modal::default_area(id).anchor(Align2::CENTER_CENTER, Vec2::new(0.0, 14.0));
        let modal = egui::Modal::new(id).area(area).frame(look).show(ctx, |ui| {
            ui.set_min_size(ctx.content_rect().size() - Vec2::new(56.0, 84.0));
            self.inside(ui)
        });
        // A click beside it is easily made by accident here.
        modal.inner && !ctx.input(|i| i.key_pressed(Key::Escape))
    }

    fn keys(&mut self, ui: &egui::Ui) {
        let pressed = |m, k| ui.input_mut(|i| i.consume_key(m, k));
        if pressed(Modifiers::COMMAND | Modifiers::SHIFT, Key::Z) || pressed(Modifiers::COMMAND, Key::Y) {
            self.forth();
        } else if pressed(Modifiers::COMMAND, Key::Z) {
            self.back();
        }
        for (tool, _, _, key, _) in TOOLS {
            if pressed(Modifiers::NONE, key) {
                self.tool = tool;
            }
        }
        for (key, by) in [(Key::OpenBracket, 1.0 / STEP), (Key::CloseBracket, STEP)] {
            if pressed(Modifiers::NONE, key) {
                self.resize(by);
            }
        }
    }

    /// Begins with clicking, for choosing whole things.
    pub fn clicking(mut self) -> Self {
        self.tool = Tool::Click;
        self
    }

    /// The model looks at the picture once somebody wants to click, and paints what it finds.
    fn tend_clicks(&mut self, ctx: &egui::Context) {
        if self.tool == Tool::Click && self.clicks.is_none() && self.problem.is_none() {
            let (w, h) = self.work.mask.0.dimensions();
            let (file, picture) = (self.file.clone(), self.picture.clone());
            self.clicks = Some(Clicks::new(
                ctx,
                Box::new(move || {
                    let whole = match picture {
                        Some(p) => RgbImage::clone(&p),
                        None => gallery::open(&file).map_err(|e| e.to_string())?.into_rgb8(),
                    };
                    Ok(if whole.dimensions() == (w, h) { whole } else { image::imageops::resize(&whole, w, h, image::imageops::FilterType::Triangle) })
                }),
            ));
        }
        let Some(clicks) = &mut self.clicks else { return };
        match clicks.tend(ctx) {
            Ok(found) => {
                for (thing, erase) in found {
                    self.remember();
                    for (old, new) in self.work.mask.0.iter_mut().zip(thing.iter()) {
                        *old = if erase { (*old).min(255 - new) } else { (*old).max(*new) };
                    }
                    self.redraw();
                }
            }
            Err(e) => (self.clicks, self.problem) = (None, Some(e)),
        }
    }

    fn resize(&mut self, by: f32) {
        self.width = (self.width * by).clamp(*WIDTHS.start(), *WIDTHS.end());
    }

    fn inside(&mut self, ui: &mut egui::Ui) -> bool {
        if let Some(texture) = self.sharp.as_ref().and_then(|s| s.try_recv().ok()) {
            (self.texture, self.sharp) = (texture, None);
        }
        if self.stroke.is_none() {
            self.keys(ui);
        }
        self.tend_clicks(ui.ctx());
        let whole = ui.max_rect().shrink(12.0);
        let (bar, rest) = whole.split_top_bottom_at_y(whole.top() + 34.0);
        let (area, foot) = rest.split_top_bottom_at_y(rest.bottom() - 34.0);
        self.canvas(ui, area.shrink2(Vec2::new(0.0, 8.0)));
        let mut open = true;
        ui.scope_builder(egui::UiBuilder::new().max_rect(bar).layout(Layout::left_to_right(Align::Center)), |ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            for (tool, name, icon, _, hint) in TOOLS {
                let mut hint = hint.to_string();
                if tool == Tool::Click && !finder::clicks_ready() {
                    hint += " The first time, it fetches a small model (MobileSAM, 41 MB), free for any use.";
                }
                if tool_button(ui, icon, name, self.tool == tool).on_hover_text(hint).clicked() {
                    (self.tool, self.problem) = (tool, None);
                }
            }
            ui.add_space(8.0);
            ui.add_enabled_ui(matches!(self.tool, Tool::Brush | Tool::Eraser), |ui| {
                ui.label("Size").on_hover_text("[ and ] change it, too, and so does scrolling with Shift");
                ui.spacing_mut().slider_width = 110.0;
                rail(ui, egui::Slider::new(&mut self.width, WIDTHS).logarithmic(true).show_value(false));
            });
            ui.add_space(8.0);
            ui.spacing_mut().item_spacing.x = 2.0;
            for (name, icon, there, back) in [("Undo (Ctrl+Z)", &icons::UNDO, !self.before.is_empty(), true), ("Redo (Ctrl+Y)", &icons::REDO, !self.after.is_empty(), false)] {
                if ui.add_enabled_ui(there, |ui| icon_button(ui, name, icon)).inner.clicked() {
                    if back { self.back() } else { self.forth() }
                }
            }
            if icon_button(ui, if self.task.is_some() { "Invert: everything but the painted part" } else { "Invert: what is painted stays, and the rest changes" }, &icons::INVERT).clicked() {
                self.remember();
                self.work.mask.invert();
                self.redraw();
            }
            if icon_button(ui, "Remove all paint", &icons::TRASH).clicked() {
                self.remember();
                self.work.mask.clear();
                self.redraw();
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                open &= !action(ui, &icons::CHECK, "Done", true).on_hover_text("Keeps what is painted (Esc)").clicked();
                ui.add_space(8.0);
                if ui.add(egui::Button::new("Fit").selected(self.zoom.is_none())).on_hover_text("The whole image").clicked() {
                    (self.zoom, self.offset) = (None, Vec2::ZERO);
                }
            });
        });
        ui.scope_builder(egui::UiBuilder::new().max_rect(foot).layout(Layout::left_to_right(Align::Center)), |ui| {
            if let Some(e) = &self.problem {
                ui.add(egui::Label::new(egui::RichText::new(e).color(theme::WARN)).truncate());
                return;
            }
            if let Some(words) = self.clicks.as_ref().filter(|_| self.tool == Tool::Click).and_then(Clicks::words) {
                ui.add(egui::Label::new(theme::muted(words)).truncate());
                return;
            }
            if let Some(task) = self.task {
                ui.add(egui::Label::new(theme::muted(task)).truncate());
                return;
            }
            let hint = "On: the model looks at the painted part and what is around it, so small things like text, hands and faces get more detail. Off: it always sees the whole image, for changes that depend on something far away.";
            switch(ui, &mut self.work.close, true, "Close-up", "Close-up").on_hover_text(hint);
            ui.add_space(14.0);
            ui.label("Soft edge").on_hover_text("How far the new part fades into the old one, outside of what you paint");
            ui.spacing_mut().slider_width = 110.0;
            rail(ui, egui::Slider::new(&mut self.work.soft, 0.0..=30.0).step_by(1.0).fixed_decimals(0));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.add(egui::Label::new(theme::muted("Scroll to zoom, hold Space to move. Everything without paint stays as it is.")).truncate());
            });
        });
        open
    }

    fn canvas(&mut self, ui: &mut egui::Ui, area: Rect) {
        let whole = Vec2::new(self.size.w as f32, self.size.h as f32) / ui.pixels_per_point();
        let fit = (area.size() / whole).min_elem();
        let scale = self.zoom.unwrap_or(fit);
        let r = ui.interact(area, ui.scope_id().with("canvas"), Sense::click_and_drag());
        r.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Image, true, "The image to paint on"));
        let (scroll, shift, pinch, space) = ui.input(|i| (i.smooth_scroll_delta(), i.modifiers.shift, i.zoom_delta(), i.key_down(Key::Space)));
        if r.hovered() && shift {
            // With Shift, some systems scroll sideways.
            self.resize(((scroll.x + scroll.y) / 240.0).exp());
        } else if r.hovered() && self.stroke.is_none() {
            let turn = (scroll.y / 240.0).exp() * pinch;
            if turn != 1.0 {
                let new = (scale * turn).clamp(fit.min(1.0), MOST.max(fit));
                self.zoom = (new > fit).then_some(new);
                let at = r.hover_pos().map_or(Vec2::ZERO, |p| p - area.center());
                self.offset = kept_under(at, self.offset, scale, self.zoom.unwrap_or(fit));
            }
        }
        let moves = self.stroke.is_none() && (space || r.dragged_by(PointerButton::Middle));
        if moves {
            self.offset += r.drag_delta();
        }
        let shown = whole * self.zoom.unwrap_or(fit);
        // No further than its edges.
        let room = ((shown - area.size()) / 2.0).max(Vec2::ZERO);
        self.offset = self.offset.clamp(-room, room);
        let rect = Rect::from_center_size(area.center() + self.offset, shown);

        // From points of the window to pixels of the mask.
        let (w, h) = self.work.mask.0.dimensions();
        let dense = Vec2::new(w as f32, h as f32) / rect.size();
        let radius = self.width / 200.0 * w.max(h) as f32;
        let pointer = r.interact_pointer_pos().or(r.hover_pos());
        let down = ui.input(|i| (i.pointer.primary_down(), i.pointer.secondary_down()));
        if self.tool == Tool::Click {
            let on = r.interact_pointer_pos().map(|p| (p - rect.min) / rect.size()).filter(|p| p.min_elem() >= 0.0 && p.max_elem() < 1.0);
            if let (Some(at), Some(clicks), false) = (on, &mut self.clicks, space) {
                if r.clicked() || r.secondary_clicked() {
                    clicks.ask([at.x, at.y], r.secondary_clicked());
                }
            }
        }
        match pointer.map(|p| ((p - rect.min) * dense).to_pos2()) {
            Some(at) if self.tool != Tool::Click && r.is_pointer_button_down_on() && !moves && (down.0 || down.1) => {
                if self.stroke.is_none() {
                    self.remember();
                    self.stroke = Some(Unfinished { erase: self.tool == Tool::Eraser || !down.0, points: Vec::new() });
                }
                let stroke = self.stroke.as_mut().expect("just begun");
                let last = stroke.points.last().copied();
                if self.tool == Tool::Lasso {
                    if last.is_none_or(|l| l.distance(at) >= 1.0) {
                        stroke.points.push(at);
                    }
                } else if last != Some(at) {
                    stroke.points = vec![at];
                    let area = self.work.mask.line(last.unwrap_or(at), at, radius, stroke.erase);
                    self.redraw_part(area);
                }
            }
            _ => {
                if let Some(stroke) = self.stroke.take().filter(|s| self.tool == Tool::Lasso && s.points.len() > 2) {
                    let area = self.work.mask.fill(&stroke.points, stroke.erase);
                    self.redraw_part(area);
                }
            }
        }

        let mut inner = ui.new_child(egui::UiBuilder::new().max_rect(area));
        inner.set_clip_rect(area);
        egui::Image::from_texture(&self.texture).paint_at(&inner, rect);
        egui::Image::from_texture(&self.paint).paint_at(&inner, rect);
        let p = inner.painter();
        // Seen on anything.
        let line = |points: Vec<Pos2>| {
            p.line(points.clone(), Stroke::new(3.0, Color32::BLACK));
            p.line(points, Stroke::new(1.5, Color32::WHITE));
        };
        if let Some(s) = self.stroke.as_ref().filter(|s| self.tool == Tool::Lasso && s.points.len() > 1) {
            line(s.points.iter().map(|q| rect.min + q.to_vec2() / dense).collect());
        }
        let Some(at) = r.hover_pos().or(pointer.filter(|_| self.stroke.is_some())) else { return };
        if moves {
            ui.ctx().set_cursor_icon(if r.dragged() { CursorIcon::Grabbing } else { CursorIcon::Grab });
        } else if matches!(self.tool, Tool::Lasso | Tool::Click) {
            ui.ctx().set_cursor_icon(CursorIcon::Crosshair);
        } else {
            ui.ctx().set_cursor_icon(CursorIcon::None);
            let radius = (radius / dense.x).max(1.5);
            p.circle_stroke(at, radius + 1.0, Stroke::new(1.0, Color32::BLACK));
            p.circle_stroke(at, radius, Stroke::new(1.5, Color32::WHITE));
        }
    }
}

fn tool_button(ui: &mut egui::Ui, icon: &Icon, name: &str, on: bool) -> egui::Response {
    let text = ui.painter().layout_no_wrap(name.into(), FontId::proportional(14.5), Color32::PLACEHOLDER);
    let (rect, r) = ui.allocate_exact_size(Vec2::new(44.0 + text.size().x, 30.0), Sense::click());
    r.widget_info(|| egui::WidgetInfo::selected(egui::Role::RadioButton, true, on, name));
    if on || r.hovered() || r.has_focus() {
        ui.painter().rect_filled(rect, 0.0, if on { theme::YELLOW } else { theme::HOVER });
    }
    let (ink, sign) = if on { (theme::INK, theme::INK) } else { (theme::TEXT, theme::YELLOW) };
    theme::icon(ui.painter(), icon, rect.left_center() + Vec2::new(18.0, 0.0), theme::ICON, sign);
    ui.painter().galley(rect.left_center() + Vec2::new(34.0, -text.size().y / 2.0), text, ink);
    r
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::Event;

    #[test]
    fn paints_where_the_pointer_is() {
        let ctx = egui::Context::default();
        theme::install(&ctx);
        let size = Size { w: 800, h: 800 };
        let picture = ctx.load_texture("test", ColorImage::filled([8, 8], Color32::GRAY), TextureOptions::LINEAR);
        let mut p = Painter::new(&ctx, "none.png".into(), size, picture, None);
        let window = Rect::from_min_size(Pos2::ZERO, Vec2::new(1000.0, 900.0));
        let mut open = true;
        let mut frame = |p: &mut Painter, events: Vec<Event>| {
            let input = egui::RawInput { screen_rect: Some(window), events, ..Default::default() };
            ctx.run_ui(input, |ui| open = p.show(ui.ctx())).textures_delta.clear();
            open
        };
        let press = |pos, button, pressed| Event::PointerButton { pos, button, pressed, modifiers: Modifiers::NONE };
        let key = |key, modifiers| Event::Key { key, physical_key: None, pressed: true, repeat: false, modifiers };
        // The middle of the picture is a bit below that of the window.
        let (a, b) = (Pos2::new(500.0, 464.0), Pos2::new(700.0, 464.0));
        let full = |p: &Painter, x| p.work.mask.0.get_pixel(x, 400).0[0] == 255;
        for _ in 0..3 {
            frame(&mut p, vec![Event::PointerMoved(a)]);
        }
        let mut drag = |p: &mut Painter, from, to, button| {
            frame(p, vec![Event::PointerMoved(from)]);
            frame(p, vec![press(from, button, true)]);
            frame(p, vec![Event::PointerMoved(to)]);
            frame(p, vec![press(to, button, false)]);
            frame(p, vec![])
        };
        drag(&mut p, a, b, PointerButton::Primary);
        assert!(full(&p, 400) && full(&p, 500) && !full(&p, 300) && !full(&p, 750));
        drag(&mut p, a, a, PointerButton::Secondary);
        assert!(!full(&p, 400) && full(&p, 500));
        frame(&mut p, vec![key(Key::Z, Modifiers::COMMAND)]);
        assert!(full(&p, 400));
        frame(&mut p, vec![key(Key::Z, Modifiers::COMMAND)]);
        assert!(p.work.mask.is_empty());
        frame(&mut p, vec![key(Key::Y, Modifiers::COMMAND)]);
        assert!(full(&p, 400));
        // With Space it moves the picture, which fits here and so stays, and paints nothing.
        let before = p.work.mask.clone();
        frame(&mut p, vec![key(Key::Space, Modifiers::NONE), Event::PointerMoved(Pos2::new(300.0, 300.0))]);
        frame(&mut p, vec![press(Pos2::new(300.0, 300.0), PointerButton::Primary, true)]);
        frame(&mut p, vec![press(Pos2::new(300.0, 300.0), PointerButton::Primary, false)]);
        assert!(p.work.mask == before);
        assert!(!frame(&mut p, vec![key(Key::Escape, Modifiers::NONE)]));
        assert!(p.done().1.is_some_and(|w| w.mask == before));
    }
}
