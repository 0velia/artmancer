//! Black, with yellow for what matters: the size, Generate, and whatever is on.
//! Sharp corners everywhere.

use std::sync::Arc;

use eframe::egui::{
    self, Color32, CornerRadius, FontData, FontDefinitions, FontFamily, FontId, Margin, Painter, Pos2, Rect, RichText, Shadow, Stroke, TextStyle, Vec2,
};

use crate::icons::Icon;

pub const CANVAS: Color32 = Color32::BLACK;
/// Menus and windows.
pub const PANEL: Color32 = Color32::from_rgb(0x14, 0x14, 0x14);
pub const RAISED: Color32 = Color32::from_rgb(0x26, 0x26, 0x26);
pub const HOVER: Color32 = Color32::from_rgb(0x38, 0x38, 0x38);
pub const LINE: Color32 = Color32::from_rgb(0x3c, 0x3c, 0x3c);
/// What a slider moves along.
pub const RAIL: Color32 = Color32::from_rgb(0x60, 0x60, 0x60);
pub const TEXT: Color32 = Color32::WHITE;
pub const MUTED: Color32 = Color32::from_rgb(0xa8, 0xa8, 0xa8);
pub const YELLOW: Color32 = Color32::from_rgb(0xff, 0xc4, 0x0c);
/// On yellow.
pub const INK: Color32 = Color32::BLACK;
/// Something is missing. Not yellow, which says that all is well.
pub const WARN: Color32 = Color32::from_rgb(0xff, 0x8a, 0x5c);

/// Our own heavy version of Michroma, only for the few large words.
const BLACK: &str = "artmancer-black";
/// Our own squared digits, for the large counts.
const NUMBERS: &str = "artmancer-numbers";
/// For headings. Everything small is in Barlow.
const MICHROMA: &str = "michroma";

pub fn install(ctx: &egui::Context) {
    // While the models use all of the graphics card, the window has few frames a second,
    // and a normal click can seem to last longer than the usual 0.8 seconds.
    ctx.options_mut(|o| o.input_options.max_click_duration = 5.0);
    let mut fonts = FontDefinitions::default();
    let mut add = |name: &str, file: &'static [u8]| drop(fonts.font_data.insert(name.into(), Arc::new(FontData::from_static(file))));
    add(MICHROMA, include_bytes!("../assets/Michroma-Regular.ttf"));
    add(BLACK, include_bytes!("../assets/Artmancer-Black.ttf"));
    add("barlow", include_bytes!("../assets/Barlow-Medium.ttf"));
    add(NUMBERS, include_bytes!("../assets/Artmancer-Numbers.ttf"));
    // Has letters that the others lack, such as Greek and Cyrillic.
    add("inter", include_bytes!("../assets/Inter-Regular.ttf"));
    let usual = fonts.families.entry(FontFamily::Proportional).or_default();
    usual.splice(0..0, ["barlow".to_string(), "inter".into()]);
    let usual = usual.clone();
    for name in [BLACK, MICHROMA, NUMBERS] {
        let all = std::iter::once(name.to_string()).chain(usual.iter().cloned()).collect();
        fonts.families.insert(FontFamily::Name(name.into()), all);
    }
    ctx.set_fonts(fonts);

    ctx.all_styles_mut(|style| {
        style.text_styles = [
            (TextStyle::Small, FontId::proportional(12.5)),
            (TextStyle::Body, FontId::proportional(14.5)),
            (TextStyle::Button, FontId::proportional(14.5)),
            (TextStyle::Heading, black(20.0)),
            (TextStyle::Monospace, FontId::monospace(12.0)),
        ]
        .into();
        style.spacing.item_spacing = Vec2::new(8.0, 8.0);
        style.spacing.button_padding = Vec2::new(12.0, 6.0);
        style.spacing.interact_size = Vec2::new(36.0, 30.0);
        style.spacing.menu_margin = Margin::same(12);

        let v = &mut style.visuals;
        v.dark_mode = true;
        v.panel_fill = CANVAS;
        v.window_fill = PANEL;
        v.window_stroke = Stroke::new(1.0, LINE);
        v.window_corner_radius = CornerRadius::ZERO;
        v.menu_corner_radius = CornerRadius::ZERO;
        v.popup_shadow = Shadow { offset: [0, 8], blur: 28, spread: 0, color: Color32::from_black_alpha(150) };
        v.selection.bg_fill = YELLOW;
        v.selection.stroke = Stroke::new(1.0, INK);
        v.text_cursor.stroke = Stroke::new(2.0, YELLOW);
        let w = &mut v.widgets;
        for (state, fill) in [
            (&mut w.noninteractive, PANEL),
            (&mut w.inactive, RAISED),
            (&mut w.hovered, HOVER),
            (&mut w.active, HOVER),
            (&mut w.open, HOVER),
        ] {
            state.bg_fill = fill;
            state.weak_bg_fill = fill;
            state.bg_stroke = Stroke::NONE;
            state.fg_stroke = Stroke::new(1.0, TEXT);
            state.corner_radius = CornerRadius::ZERO;
            state.expansion = 0.0;
        }
        w.noninteractive.bg_stroke = Stroke::new(1.0, LINE);
        // Keyboard focus must be visible.
        w.active.bg_stroke = Stroke::new(1.5, YELLOW);
    });
}

pub fn black(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name(BLACK.into()))
}

/// Has only digits and the percent sign, which are as high as the size.
pub fn numbers(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name(NUMBERS.into()))
}

pub fn michroma(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name(MICHROMA.into()))
}

pub fn muted(text: impl Into<String>) -> RichText {
    RichText::new(text.into()).color(MUTED).size(13.5)
}

/// Text in the heavy font, set as tight as in the drawings.
pub fn heavy(p: &Painter, text: &str, size: f32, ink: Color32) -> Arc<egui::Galley> {
    p.layout_job(egui::text::LayoutJob::single_section(text.into(), tight(size, ink)))
}

fn tight(size: f32, ink: Color32) -> egui::TextFormat {
    egui::TextFormat { font_id: black(size), color: ink, extra_letter_spacing: -0.04 * size, ..Default::default() }
}

/// The app's name, in the two words that it is made of.
pub fn name(p: &Painter, size: f32) -> Arc<egui::Galley> {
    let mut job = egui::text::LayoutJob::default();
    job.append("ART", 0.0, tight(size, MUTED));
    job.append("MANCER", 0.07 * size, tight(size, YELLOW));
    p.layout_job(job)
}

/// How large icons are, at most by a little: their pixels stay whole.
pub const ICON: f32 = 24.0;

pub fn icon(p: &Painter, icon: &Icon, middle: Pos2, size: f32, ink: Color32) {
    let dots = p.pixels_per_point();
    // Lines are two spots wide, and get a whole number of pixels.
    let spot = (size / 12.0 * dots).round().max(1.0) / 2.0;
    let corner = middle * dots - Vec2::splat(12.0 * spot);
    let at = |x: usize, y: usize| Pos2::new((corner.x.round() + x as f32 * spot).round(), (corner.y.round() + y as f32 * spot).round()) / dots;
    let mut mesh = egui::Mesh::default();
    for (y, row) in icon.iter().enumerate() {
        let mut x = 0;
        while x < 24 {
            let run = (row >> x).trailing_ones() as usize;
            if run > 0 {
                mesh.add_colored_rect(Rect::from_min_max(at(x, y), at(x + run, y + 1)), ink);
            }
            x += run.max(1);
        }
    }
    p.add(mesh);
}

/// The sign of a seed: 7 by 7 spots, the same on the left and the right.
pub fn seed_sign(seed: u64) -> [u8; 7] {
    // SplitMix64, so that seeds next to each other look nothing alike.
    let mut z = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^= z >> 31;
    std::array::from_fn(|y| {
        let half = (z >> (4 * y)) as u8 & 0xf;
        half | (0..3).filter(|x| half >> x & 1 == 1).map(|x| 1 << (6 - x)).sum::<u8>()
    })
}

pub fn paint_seed(p: &Painter, seed: u64, middle: Pos2, size: f32, ink: Color32) {
    let dots = p.pixels_per_point();
    let spot = (size / 7.0 * dots).round().max(1.0) / dots;
    let corner = ((middle - Vec2::splat(3.5 * spot)) * dots).round() / dots;
    let mut mesh = egui::Mesh::default();
    for (y, row) in seed_sign(seed).into_iter().enumerate() {
        for x in (0..7).filter(|x| row >> x & 1 == 1) {
            mesh.add_colored_rect(Rect::from_min_size(corner + spot * Vec2::new(x as f32, y as f32), Vec2::splat(spot)), ink);
        }
    }
    p.add(mesh);
}

/// The app's logo: a frame that fills up with stripes. The same as in tools/logo.py.
pub fn logo(p: &Painter, corner: Pos2, size: f32) {
    let dots = p.pixels_per_point();
    let n = (size * dots).round();
    let corner = (corner * dots).round();
    let at = |x: f32, y: f32| (corner + Vec2::new(x, y)) / dots;
    let (edge, thick, cut, top) = ((n * 0.135).round(), (n * 0.104).round().max(2.0), (n * 0.229).round(), (n * 0.46).round());
    let inside = edge + thick;
    let wide = (n - 2.0 * inside) / 4.0;
    let (low, high) = (n - inside, n - inside - top);
    let tile = vec![at(0.0, 0.0), at(n, 0.0), at(n, n - cut), at(n - cut, n), at(0.0, n)];
    p.add(egui::Shape::convex_polygon(tile, YELLOW, Stroke::NONE));
    p.rect_filled(Rect::from_min_max(at(edge, edge), at(n - edge, n - edge)), 0.0, INK);
    p.rect_filled(Rect::from_min_max(at(inside, inside), at(low, low)), 0.0, YELLOW);
    let window = p.with_clip_rect(Rect::from_min_max(at(inside, top), at(low, low)).intersect(p.clip_rect()));
    for i in [-4.0, -2.0, 0.0, 2.0] {
        let x = inside + i * wide;
        let stripe = vec![at(x, low), at(x + high, top), at(x + wide + high, top), at(x + wide, low)];
        window.add(egui::Shape::convex_polygon(stripe, INK, Stroke::NONE));
    }
}

/// Warning stripes: how far the work is. They move slowly to the right, so that work
/// is seen to go on.
pub fn stripes(p: &Painter, area: Rect, ink: Color32, working: bool) {
    const WIDE: f32 = 15.0;
    let p = p.with_clip_rect(area.intersect(p.clip_rect()));
    let high = area.height();
    // Points a second. Thirty pictures a second are enough for this.
    const SPEED: f64 = 14.0;
    let moved = (p.ctx().input(|i| i.time) * SPEED).rem_euclid(2.0 * WIDE as f64) as f32;
    // Without work, they rest while another window is in front.
    if working || p.ctx().input(|i| i.focused || i.pointer.has_pointer()) {
        p.ctx().request_repaint_after(std::time::Duration::from_millis(33));
    }
    let mut x = area.left() + moved - ((high / (2.0 * WIDE)).ceil() + 1.0) * 2.0 * WIDE;
    while x < area.right() {
        let corners = [(x, 0.0), (x + WIDE, 0.0), (x + WIDE + high, high), (x + high, high)];
        p.add(egui::Shape::convex_polygon(corners.map(|(x, up)| Pos2::new(x, area.bottom() - up)).to_vec(), ink, Stroke::NONE));
        x += 2.0 * WIDE;
    }
}

/// The corners of a frame, where an image will be.
pub fn brackets(p: &Painter, area: Rect, ink: Color32) {
    const LONG: f32 = 22.0;
    let line = Stroke::new(2.0, ink);
    for (corner, x, y) in [(area.left_top(), 1.0, 1.0), (area.right_top(), -1.0, 1.0), (area.left_bottom(), 1.0, -1.0), (area.right_bottom(), -1.0, -1.0)] {
        p.add(egui::Shape::line(vec![corner + Vec2::new(0.0, y * LONG), corner, corner + Vec2::new(x * LONG, 0.0)], line));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_seed_has_its_own_sign() {
        let signs: std::collections::HashSet<_> = (0..2000).map(seed_sign).collect();
        assert!(signs.len() > 1995);
        for row in seed_sign(48210377) {
            assert_eq!(row, row.reverse_bits() >> 1);
        }
        // Must never change: people will know their images by it.
        assert_eq!(seed_sign(7), [119, 93, 93, 0, 34, 99, 73]);
    }
}
