//! The window without the frame of Windows: our own buttons, and the edges and the top
//! bar to size and move it. A Mac keeps its own frame.

use eframe::egui::{self, Color32, CursorIcon, Order, Pos2, Rect, Sense, Stroke, StrokeKind, Vec2, ViewportCommand, viewport::ResizeDirection};

use crate::{icons, icons::Icon, theme};

pub const OWN: bool = !cfg!(target_os = "macos");
/// What Windows needs for its taskbar, and a little air above the window.
const TASKBAR: f32 = 64.0;

/// The size of the window, unless it fills the screen. At the start it is made to fit:
/// what is taller than the screen would hide the prompt behind the taskbar.
pub fn size(ctx: &egui::Context) -> Option<[f32; 2]> {
    let (screen, outer, inner, full) = ctx.input(|i| {
        let v = i.viewport();
        (v.monitor_size, v.outer_rect, v.inner_rect, v.maximized == Some(true) || v.fullscreen == Some(true) || v.minimized == Some(true))
    });
    let (screen, inner) = (screen.filter(|s| s.y > 0.0)?, inner.filter(|_| !full)?);
    let id = egui::Id::unique("window fits");
    if ctx.data_mut(|d| !std::mem::replace(d.get_temp_mut_or_default::<bool>(id), true)) && inner.height() > screen.y - TASKBAR {
        ctx.send_viewport_cmd(ViewportCommand::InnerSize(Vec2::new(inner.width(), screen.y - TASKBAR - 8.0)));
        if let Some(outer) = outer {
            // It opened in the middle of its screen.
            let top = outer.center().y - screen.y / 2.0;
            ctx.send_viewport_cmd(ViewportCommand::OuterPosition(Pos2::new(outer.left(), top + 8.0)));
        }
        return None;
    }
    Some([inner.width(), inner.height()])
}

/// How much of the top bar's right end the buttons take.
pub const WIDE: f32 = if OWN { 4.0 * BUTTON + 26.0 } else { 0.0 };
const BUTTON: f32 = 34.0;
/// The top bar's middle.
const MIDDLE: f32 = 32.0;
const EDGE: f32 = 6.0;

/// Call it first, so that whatever is in the top bar wins over moving the window.
/// `covered` is for when a window of the app lies over everything else.
pub fn show(ui: &mut egui::Ui, high: f32, covered: bool) {
    let ctx = ui.ctx().clone();
    let (full, maximised) = ctx.input(|i| (i.viewport().fullscreen.unwrap_or(false), i.viewport().maximized.unwrap_or(false)));
    if ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::F11)) {
        ctx.send_viewport_cmd(ViewportCommand::Fullscreen(!full));
    }
    if !OWN {
        return;
    }
    let window = ctx.content_rect();
    let free = !full && !maximised;
    let bar = window.with_max_y(window.top() + high);
    if !covered {
        move_by(ui, bar, full, maximised);
    }
    // Above everything, so that the program can always be moved and closed.
    egui::Area::new(egui::Id::unique("window")).order(Order::Tooltip).fixed_pos(window.min).constrain(false).show(&ctx, |ui| {
        if covered {
            // Beside the windows of the app, which start lower.
            move_by(ui, bar.with_max_y(bar.top() + 24.0), full, maximised);
        }
        let mut right = window.right() - 14.0;
        let mut button = |hint: &str, icon: &Icon| {
            // They reach the top of the screen, where the pointer cannot miss them.
            let area = Rect::from_min_max(Pos2::new(right - BUTTON, window.top()), Pos2::new(right, window.top() + MIDDLE + 16.0));
            right -= BUTTON;
            let r = ui.interact(area, egui::Id::unique(hint), Sense::click());
            r.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, hint));
            let ink = if r.hovered() || r.has_focus() { theme::YELLOW } else { theme::MUTED };
            theme::icon(ui.painter(), icon, Pos2::new(area.center().x, window.top() + MIDDLE), theme::ICON, ink);
            r.on_hover_text(hint).clicked()
        };
        if button("Close", &icons::CLOSE) {
            ctx.send_viewport_cmd(ViewportCommand::Close);
        }
        if button(if full { "Leave full screen (F11)" } else { "Full screen (F11)" }, &icons::FULL) {
            ctx.send_viewport_cmd(ViewportCommand::Fullscreen(!full));
        }
        if !full && button(if maximised { "Make smaller" } else { "Maximise" }, &icons::MAXIMISE) {
            ctx.send_viewport_cmd(ViewportCommand::Maximized(!maximised));
        }
        if button("Minimise", &icons::MINIMISE) {
            ctx.send_viewport_cmd(ViewportCommand::Minimized(true));
        }
        if free {
            // On a dark desktop, the window would have no visible end.
            ui.painter().rect_stroke(window, 0.0, Stroke::new(1.0, Color32::from_gray(0x2c)), StrokeKind::Inside);
        }
    });
    if free {
        size_by_edges(&ctx, window);
    }
}

fn move_by(ui: &egui::Ui, bar: Rect, full: bool, maximised: bool) {
    let r = ui.interact(bar, egui::Id::unique("move the window"), Sense::click_and_drag());
    if full {
        return;
    }
    if r.double_clicked() {
        ui.ctx().send_viewport_cmd(ViewportCommand::Maximized(!maximised));
    } else if r.drag_started_by(egui::PointerButton::Primary) {
        ui.ctx().send_viewport_cmd(ViewportCommand::StartDrag);
    }
}

fn size_by_edges(ctx: &egui::Context, window: Rect) {
    let Some(at) = ctx.input(|i| i.pointer.hover_pos()) else { return };
    let Some(way) = edge_at(window, at) else { return };
    use ResizeDirection as To;
    ctx.set_cursor_icon(match way {
        To::North | To::South => CursorIcon::ResizeVertical,
        To::East | To::West => CursorIcon::ResizeHorizontal,
        To::NorthWest | To::SouthEast => CursorIcon::ResizeNwSe,
        To::NorthEast | To::SouthWest => CursorIcon::ResizeNeSw,
    });
    if ctx.input(|i| i.pointer.primary_pressed()) {
        ctx.send_viewport_cmd(ViewportCommand::BeginResize(way));
    }
}

/// Which edge or corner of the window is here. Corners are easier to hit than edges.
fn edge_at(window: Rect, at: Pos2) -> Option<ResizeDirection> {
    use ResizeDirection as To;
    let (from, to) = (at - window.min, window.max - at);
    if Vec2::new(from.x.min(to.x), from.y.min(to.y)).min_elem() > EDGE {
        return None;
    }
    let near = |far: f32| far <= 2.0 * EDGE;
    Some(match (near(from.x), near(to.x), near(from.y), near(to.y)) {
        (true, _, true, _) => To::NorthWest,
        (_, true, true, _) => To::NorthEast,
        (true, _, _, true) => To::SouthWest,
        (_, true, _, true) => To::SouthEast,
        (true, ..) => To::West,
        (_, true, ..) => To::East,
        (_, _, true, _) => To::North,
        _ => To::South,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edges_and_corners() {
        let window = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 800.0));
        let at = |x, y| edge_at(window, Pos2::new(x, y));
        assert_eq!(at(640.0, 400.0), None);
        assert_eq!(at(10.0, 400.0), None);
        assert_eq!(at(2.0, 400.0), Some(ResizeDirection::West));
        assert_eq!(at(1278.0, 400.0), Some(ResizeDirection::East));
        assert_eq!(at(640.0, 1.0), Some(ResizeDirection::North));
        assert_eq!(at(640.0, 799.0), Some(ResizeDirection::South));
        assert_eq!(at(10.0, 3.0), Some(ResizeDirection::NorthWest));
        assert_eq!(at(1277.0, 790.0), Some(ResizeDirection::SouthEast));
    }
}
