//! The drawer with the user's RefMods: a wall of cards, and the form for one of them.

use std::path::PathBuf;
use std::sync::mpsc::{channel, Receiver};

use cutout::Wanted;
use eframe::egui::{self, Align, Align2, Color32, Context, FontId, Layout, Margin, Pos2, Rect, Sense, Stroke, StrokeKind, UiBuilder, Vec2};

use crate::app::{action, choices, icon_button, square};
use crate::costume::Whom;
use crate::finder::{self, Masks};
use crate::gallery;
use crate::icons;
use crate::painter::Painter;
use image::imageops::{resize, FilterType};

use crate::refmods::{self, Album, Kind, Page, RefMod, Shelf, MOST};
use crate::theme;

/// More pictures than this don't help.
const ENOUGH: usize = 7;
const ONLY_PEOPLE: &str = " It only knows people: put the picture first and paint it by hand, or leave it.";
const GAP: f32 = 12.0;
/// Below the picture of a card: its name and what is in it.
const WORDS: f32 = 48.0;
const KINDS: [&str; 5] = ["png", "jpg", "jpeg", "webp", "safetensors"];

/// What the user wants to happen outside of the drawer.
pub enum Act {
    Use(Option<String>),
    Tell(String),
}

pub struct RefModPanel {
    pub shelf: Shelf,
    /// In Studio: the mannequin that gets the next card.
    pub whom: Option<String>,
    form: Option<Form>,
}

/// A picture that was read, and whether it is small.
type Opened = Result<(Page, bool), String>;

/// A new RefMod, or one that is changed.
struct Form {
    /// Its file, unless it is new.
    old: Option<PathBuf>,
    name: String,
    kind: Kind,
    whom: Option<Whom>,
    pages: Vec<(Page, bool, egui::TextureHandle)>,
    /// Pictures on their way, and how many are still to come.
    coming: Option<(Receiver<Opened>, usize)>,
    problem: Option<String>,
    /// The cursor goes to the name once.
    start: bool,
    /// Open while the user draws a frame in the first picture.
    frame: Option<Frame>,
    /// Open while the user paints what counts in the first picture.
    painter: Option<Painter>,
    /// Looks for what counts in the pictures.
    finder: Option<Masks>,
}

/// The part of the first picture that is wanted.
struct Frame {
    picture: egui::TextureHandle,
    /// In shares of its sides.
    area: Rect,
    /// Where the pointer went down.
    from: Pos2,
}

impl Frame {
    /// Anything smaller is a click.
    const LEAST: f32 = 0.05;

    fn new(ctx: &Context, page: &Page) -> Self {
        let picture = ctx.load_texture("refmod frame", gallery::at_most(page.shown(), 900), egui::TextureOptions::LINEAR);
        Self { picture, area: Rect::from_min_max(Pos2::new(0.25, 0.05), Pos2::new(0.75, 0.5)), from: Pos2::ZERO }
    }

    fn drawn(&self) -> bool {
        self.area.width() > Self::LEAST && self.area.height() > Self::LEAST
    }

    fn show(&mut self, ui: &mut egui::Ui) {
        let size = self.picture.resolution_vec2();
        let size = size * (ui.available_width() / size.x).min(420.0 / size.y);
        let (all, r) = ui.allocate_exact_size(size, Sense::drag());
        let share = |p: Pos2| ((p - all.min) / size).to_pos2().clamp(Pos2::ZERO, Pos2::new(1.0, 1.0));
        if let (true, Some(p)) = (r.drag_started(), ui.input(|i| i.pointer.press_origin())) {
            self.from = share(p);
        }
        if let (true, Some(p)) = (r.dragged(), r.interact_pointer_pos()) {
            self.area = Rect::from_two_pos(self.from, share(p));
        }
        egui::Image::from_texture(&self.picture).paint_at(ui, all);
        let on = |p: Pos2| all.min + p.to_vec2() * size;
        let kept = Rect::from_min_max(on(self.area.min), on(self.area.max));
        let dark = Color32::from_black_alpha(170);
        for part in [
            Rect::from_min_max(all.min, Pos2::new(all.right(), kept.top())),
            Rect::from_min_max(Pos2::new(all.left(), kept.bottom()), all.max),
            Rect::from_min_max(Pos2::new(all.left(), kept.top()), kept.left_bottom()),
            Rect::from_min_max(kept.right_top(), Pos2::new(all.right(), kept.bottom())),
        ] {
            ui.painter().rect_filled(part, 0.0, dark);
        }
        ui.painter().rect_stroke(kept, 0.0, Stroke::new(2.0, theme::YELLOW), StrokeKind::Inside);
        r.on_hover_cursor(egui::CursorIcon::Crosshair);
    }
}

impl Form {
    fn new() -> Self {
        Self { old: None, name: String::new(), kind: Kind::Character, whom: None, pages: Vec::new(), coming: None, problem: None, start: true, frame: None, painter: None, finder: None }
    }

    fn of(ctx: &Context, r: &RefMod) -> Result<Self, String> {
        let album = Album::open(&r.file)?;
        let mut form = Self { old: Some(r.file.clone()), name: album.name, kind: album.kind, whom: album.whom, start: false, ..Self::new() };
        for page in album.pages {
            form.push(ctx, page, false);
        }
        Ok(form)
    }

    fn push(&mut self, ctx: &Context, page: Page, small: bool) {
        let texture = thumbnail(ctx, &page);
        self.pages.push((page, small, texture));
    }

    /// Reads them on a thread of its own: large photos take a while.
    fn add(&mut self, ctx: &Context, mut files: Vec<PathBuf>) {
        self.problem = None;
        if self.coming.is_some() {
            self.problem = Some("Wait for the other pictures first.".into());
            return;
        }
        let room = MOST - self.pages.len();
        if files.len() > room {
            files.truncate(room);
            self.problem = Some(format!("{MOST} pictures are the most. The others were left out."));
        }
        if files.is_empty() {
            return;
        }
        let (out, inbox) = channel();
        self.coming = Some((inbox, files.len()));
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            for f in files {
                let sent = out.send(Page::open(&f));
                ctx.request_repaint();
                if sent.is_err() {
                    return;
                }
            }
        });
    }

    fn listen(&mut self, ctx: &Context) {
        let Some((inbox, mut left)) = self.coming.take() else { return };
        while left > 0 {
            match inbox.try_recv() {
                Ok(Ok((page, small))) => self.push(ctx, page, small),
                Ok(Err(e)) => self.problem = Some(e),
                Err(std::sync::mpsc::TryRecvError::Empty) => {
                    self.coming = Some((inbox, left));
                    return;
                }
                Err(_) => return,
            }
            left -= 1;
        }
    }

    /// What is in the frame becomes the first picture. The whole one stays behind it, for the
    /// models that look at all of them.
    fn keep_frame(&mut self, ctx: &Context) {
        let (Some(frame), Some(first)) = (self.frame.take(), self.pages.first()) else { return };
        let a = frame.area;
        let (page, small) = first.0.part([a.left(), a.top(), a.right(), a.bottom()]);
        if self.pages.len() == MOST {
            drop(self.pages.remove(0));
        }
        self.push(ctx, page, small);
        self.pages.rotate_right(1);
    }

    fn paint(&mut self, ctx: &Context) {
        if let (Some(task), Some((page, ..))) = (task(self.kind), self.pages.first()) {
            self.painter = Some(Painter::choosing(ctx, page.picture.clone(), page.mask.clone(), task));
        }
    }

    /// In every picture. The masks that the user made stay.
    fn find(&mut self, ctx: &Context, wanted: Wanted) {
        self.problem = None;
        let pictures = self.pages.iter().filter(|p| !p.0.by_hand).map(|p| p.0.picture.clone()).collect();
        self.finder = Some(Masks::start(ctx, pictures, wanted, false));
    }

    fn tend_finder(&mut self, ctx: &Context) {
        let Some(finder) = &mut self.finder else { return };
        let (found, done) = match finder.tend(ctx) {
            Ok(f) => f,
            Err(e) => {
                self.finder = None;
                self.problem = Some(e);
                return;
            }
        };
        if done {
            self.finder = None;
        }
        for (picture, mask) in found {
            // It may have moved, be painted by now, or be gone. The same one can be there twice.
            let places: Vec<_> = (0..self.pages.len()).filter(|i| !self.pages[*i].0.by_hand && self.pages[*i].0.picture == picture).collect();
            let Some(&at) = places.first() else { continue };
            if let Some(mask) = mask.ok().flatten().and_then(refmods::worth_it) {
                for i in places {
                    let (page, _, texture) = &mut self.pages[i];
                    page.mask = Some(mask.clone());
                    *texture = thumbnail(ctx, page);
                }
                continue;
            }
            let words = format!("Found nobody in picture {}.", at + 1);
            let before = self.problem.take().map(|p| p.replace(ONLY_PEOPLE, "")).unwrap_or_default();
            self.problem = Some(format!("{before}{}{words}{ONLY_PEOPLE}", if before.is_empty() { "" } else { " " }));
        }
    }

    fn tend_painter(&mut self, ctx: &Context) {
        let Some(mut painter) = self.painter.take() else { return };
        if painter.show(ctx) {
            self.painter = Some(painter);
            return;
        }
        let Some((page, _, texture)) = self.pages.first_mut() else { return };
        let (w, h) = page.picture.dimensions();
        let mask = painter.done().1.map(|p| p.mask.0);
        let mask = mask.map(|m| if m.dimensions() == (w, h) { m } else { resize(&m, w, h, FilterType::Triangle) });
        page.mask = mask.and_then(refmods::worth_it);
        page.by_hand = page.mask.is_some();
        *texture = thumbnail(ctx, page);
    }

    fn album(&self) -> Album {
        Album { name: self.name.trim().into(), kind: self.kind, whom: self.whom, pages: self.pages.iter().map(|p| p.0.clone()).collect() }
    }
}

/// What a click in the form means.
fn thumbnail(ctx: &Context, page: &Page) -> egui::TextureHandle {
    ctx.load_texture("refmod page", gallery::at_most(page.shown(), 256), egui::TextureOptions::LINEAR)
}

/// What the painter asks for.
fn task(kind: Kind) -> Option<&'static str> {
    match kind {
        Kind::Character => Some("Paint over the face and hair, not the clothes. Only what you paint is taken."),
        Kind::Hairstyle => Some("Paint over the hair. Only what you paint is taken."),
        Kind::Clothing => Some("Paint over the clothes. Only what you paint is taken."),
        Kind::Light | Kind::Style => None,
    }
}

enum Done {
    Save,
    Cancel,
    Delete,
}

impl RefModPanel {
    pub fn new(folder: PathBuf) -> Self {
        Self { shelf: Shelf::new(folder), whom: None, form: None }
    }

    /// Files that were picked or dropped: pictures go into the open form or a new one, and
    /// RefMods into the collection.
    pub fn take(&mut self, ctx: &Context, files: Vec<PathBuf>) -> Vec<Act> {
        let (ready, pictures): (Vec<_>, Vec<_>) = files.into_iter().partition(|f| refmods::is_refmod_file(f));
        // A mask comes along with its picture.
        let (masks, pictures): (Vec<_>, Vec<_>) = pictures.into_iter().partition(|f| refmods::is_mask_file(f));
        let (mut acts, mut problems) = (Vec::new(), Vec::new());
        if !masks.is_empty() && pictures.is_empty() {
            problems.push("That is only a mask. Add its picture, and the mask beside it comes along.".into());
        }
        for f in &ready {
            match self.shelf.add(f) {
                // The only one that was added is most likely wanted now.
                Ok(name) if ready.len() == 1 => acts.push(Act::Use(Some(name))),
                Ok(_) => {}
                Err(e) => problems.push(e),
            }
        }
        if !problems.is_empty() {
            acts.push(Act::Tell(problems.join(" ")));
        }
        if !pictures.is_empty() {
            self.form.get_or_insert_with(Form::new).add(ctx, pictures);
        }
        acts
    }

    fn pick(&mut self, ctx: &Context, title: &str, kinds: &[&str]) -> Vec<Act> {
        let files = rfd::FileDialog::new().set_title(title).add_filter("Pictures or RefMods", kinds).pick_files();
        self.take(ctx, files.unwrap_or_default())
    }

    pub fn show(&mut self, ui: &mut egui::Ui, used: Option<&str>, open: bool) -> Vec<Act> {
        if self.form.is_some() { self.show_form(ui) } else { self.show_cards(ui, used, open) }
    }

    fn show_cards(&mut self, ui: &mut egui::Ui, used: Option<&str>, open: bool) -> Vec<Act> {
        let hint = match self.shelf.all.len() {
            0 | 1 => "Search your RefMods".into(),
            n => format!("Search your {n} RefMods"),
        };
        let edit = egui::TextEdit::singleline(&mut self.shelf.search).hint_text(hint).desired_width(f32::INFINITY).margin(Margin::symmetric(10, 8)).background_color(theme::RAISED);
        ui.add(edit);
        let matching = self.shelf.matching();
        ui.add_space(4.0);
        ui.spacing_mut().button_padding.x = 8.0;
        let all = [(None, "All", "Everything you have"), (Some(Kind::Character), "Character", "Someone or something that stays the same"), (Some(Kind::Hairstyle), "Hair", "Only the hair is taken from these"), (Some(Kind::Clothing), "Clothes", "Only the clothes are taken from these"), (Some(Kind::Light), "Light", "Only the light"), (Some(Kind::Style), "Style", "Only the look is taken from these")];
        if let Some(only) = choices(ui, self.shelf.only, &all) {
            self.shelf.only = only;
        }
        ui.add_space(6.0);
        if matching.is_empty() && !self.shelf.all.is_empty() {
            ui.label(theme::muted("No RefMod like that"));
        } else if !matching.is_empty() {
            ui.label(match used.and_then(|u| self.shelf.called(u)) {
                now if self.whom.is_some() => {
                    let whom = self.whom.as_deref().unwrap_or_default();
                    theme::muted(now.map_or(format!("Click a card for {whom}"), |r| format!("{whom} has {}. A second click takes it off.", r.name))).color(theme::YELLOW)
                }
                Some(r) => theme::muted(format!("{} is in use. Its slider is on the left", r.name)),
                None => theme::muted("Click a card to use it").color(theme::YELLOW),
            });
        }
        ui.spacing_mut().item_spacing = Vec2::splat(GAP);
        let width = ui.available_width() - 14.0;
        let columns = ((width + GAP) / (150.0 + GAP)).floor().max(2.0);
        let side = ((width + GAP) / columns - GAP).floor();
        let (columns, high) = (columns as usize, (side * 1.27).round());
        let (mut acts, mut new, mut change) = (Vec::new(), false, None);
        let scroll = egui::ScrollArea::vertical().id_salt("refmods").auto_shrink(false);
        scroll.show_rows(ui, high + WORDS, (matching.len() + 1).div_ceil(columns), |ui, rows| {
            // The first place is for a new one.
            let seen = (rows.start * columns).max(1)..(rows.end * columns).min(matching.len() + 1);
            self.shelf.tidy(&matching[seen.start - 1..seen.end.max(seen.start) - 1], None);
            for row in rows {
                ui.horizontal(|ui| {
                    for place in row * columns..((row + 1) * columns).min(matching.len() + 1) {
                        let Some(r) = place.checked_sub(1).map(|i| &matching[i]) else {
                            new = new_card(ui, Vec2::new(side, high), open);
                            continue;
                        };
                        let file = r.file.file_name().unwrap_or_default().to_string_lossy().into_owned();
                        let on = used == Some(&file);
                        let (rect, card) = ui.allocate_exact_size(Vec2::new(side, high + WORDS), if open { Sense::click() } else { Sense::hover() });
                        card.widget_info(|| egui::WidgetInfo::selected(egui::Role::RadioButton, open, on, &r.name));
                        let picture = Rect::from_min_size(rect.min, Vec2::new(side, high));
                        match self.shelf.card(ui.ctx(), &r.file) {
                            Some(t) => filled(ui, t, picture),
                            None => drop(ui.painter().rect_filled(picture, 0.0, theme::RAISED)),
                        }
                        let over = open && ui.rect_contains_pointer(rect);
                        if on || over || card.has_focus() {
                            ui.painter().rect_stroke(picture, 0.0, Stroke::new(3.0, theme::YELLOW), StrokeKind::Inside);
                        }
                        let ink = if on { theme::YELLOW } else { theme::TEXT };
                        cut(ui, picture.left_bottom() + Vec2::new(0.0, 6.0), &r.name, 15.0, ink, side);
                        cut(ui, picture.left_bottom() + Vec2::new(0.0, 25.0), &r.about(), 13.0, theme::MUTED, side);
                        if card.on_hover_text(if on { "Click to stop using it" } else { "Click to use it" }).clicked() {
                            acts.push(Act::Use((!on).then_some(file)));
                        }
                        if over {
                            let corner = Rect::from_min_size(picture.right_top() - Vec2::new(30.0, 0.0), Vec2::splat(30.0));
                            ui.painter().rect_filled(corner, 0.0, theme::PANEL);
                            if ui.scope_builder(UiBuilder::new().max_rect(corner), |ui| icon_button(ui, "Change or delete it", &icons::PENCIL)).inner.clicked() {
                                change = Some(r.clone());
                            }
                        }
                    }
                });
            }
        });
        if new {
            acts.extend(self.pick(ui.ctx(), "Pictures for a new RefMod, or RefMod files", &KINDS));
        }
        if let Some(r) = change {
            match Form::of(ui.ctx(), &r) {
                Ok(form) => self.form = Some(form),
                Err(e) => acts.push(Act::Tell(e)),
            }
        }
        acts
    }

    fn show_form(&mut self, ui: &mut egui::Ui) -> Vec<Act> {
        let Some(form) = &mut self.form else { return Vec::new() };
        form.listen(ui.ctx());
        form.tend_painter(ui.ctx());
        form.tend_finder(ui.ctx());
        let (mut done, mut more) = (None, false);
        egui::ScrollArea::vertical().id_salt("refmod form").auto_shrink(false).show(ui, |ui| {
            ui.set_max_width(ui.available_width() - 14.0);
            ui.label(egui::RichText::new(if form.old.is_some() { "CHANGE REFMOD" } else { "NEW REFMOD" }).font(theme::black(18.0)));
            ui.add_space(8.0);
            ui.label(theme::muted("Name"));
            let name = egui::TextEdit::singleline(&mut form.name).hint_text("Old Knight").char_limit(60).desired_width(f32::INFINITY).margin(Margin::symmetric(10, 8)).background_color(theme::RAISED);
            let name = ui.add(name);
            if std::mem::take(&mut form.start) {
                name.request_focus();
            }
            ui.add_space(8.0);
            let kinds = [(Kind::Character, "Character", "A person, an animal or a thing that stays the same"), (Kind::Hairstyle, "Hairstyle", "Only the hair is taken"), (Kind::Clothing, "Clothing", "Only the clothes are taken"), (Kind::Light, "Light", "Only the light is taken"), (Kind::Style, "Style", "Only the look is taken: technique, colours and light")];
            if let Some(kind) = choices(ui, form.kind, &kinds) {
                form.kind = kind;
            }
            ui.label(theme::muted(match form.kind {
                Kind::Character => "For someone or something that stays the same. Best from three angles: the front, the profile and a close-up of the face. Give it a name nobody else has, such as Br4m in place of Bram, and use that name in your prompt.",
                Kind::Hairstyle => "For hair that anyone can wear. Show it from the front, the side and the back. Your prompt says who has it.",
                Kind::Clothing => "For a way of dressing. Take 4 or 5 different clothes in the same style, not the same ones 5 times. Your prompt says who wears them.",
                Kind::Light => "For light alone. Take 4 or 5 different pictures with the same strong light, such as overexposed ones. The slider on the left is then your light slider.",
                Kind::Style => "For a look. Only technique, colours and light are taken.",
            }));
            if form.kind == Kind::Character {
                ui.add_space(8.0);
                ui.label(theme::muted("Outfits from Gambit's cards"));
                let whom = [(None, "Any", "Whatever the cards bring, or what fits your prompt"), (Some(Whom::Woman), "Woman's", "Only outfits for a woman, or for anyone"), (Some(Whom::Man), "Man's", "Only outfits for a man, or for anyone")];
                if let Some(whom) = choices(ui, form.whom, &whom) {
                    form.whom = whom;
                }
            }
            ui.add_space(10.0);
            if form.frame.is_some() {
                framing(ui, form);
                return;
            }
            more = pages(ui, form);
            ui.add_space(4.0);
            if let (Some(_), Some((first, ..))) = (task(form.kind), form.pages.first()) {
                let masked = first.mask.is_some();
                ui.label(theme::muted(if masked {
                    "Only the bright part of a picture counts. The rest stays out of your images."
                } else {
                    "Old clothes or signs from your pictures can show up in your images. Mask what counts, and the rest stays out."
                }));
                let (mut find, mut paint, mut frame, mut clear) = (None, false, false, false);
                ui.horizontal_wrapped(|ui| {
                    let open = form.pages.iter().any(|p| !p.0.by_hand);
                    if let Some(finder) = &form.finder {
                        ui.label(theme::muted(finder.words()));
                    } else if open {
                        let (size, more) = if finder::ready() { ("", "") } else { (" (16 MB)", " The first time, it fetches a small model by Google, free for any use.") };
                        let hint = format!("Makes a mask for every picture with people in it. Change it with the brush if something is missing. What you painted stays.{more}");
                        for (i, (wanted, what)) in finder::wanted(form.kind).iter().enumerate() {
                            let r = ui.button(format!("{what}{}", if i == 0 { size } else { "" }));
                            let r = if *wanted == Wanted::Face { r.on_hover_text(format!("Leaves the hair to your prompt or the Character panel. {hint}")) } else { r.on_hover_text(&hint) };
                            if r.clicked() {
                                find = Some(*wanted);
                            }
                        }
                    }
                    paint = ui.button(if masked { "Change the mask" } else { "Paint what to take" }).on_hover_text("If a mask such as photo-masklabel.png lies beside your photo, it comes along by itself").clicked();
                    let masks = form.pages.iter().filter(|p| p.0.mask.is_some()).count();
                    if masks > 0 && form.finder.is_none() {
                        clear = ui.button(if masks == 1 { "No mask" } else { "No masks" }).on_hover_text("Takes the masks of all pictures away").clicked();
                    }
                    if form.kind == Kind::Character {
                        frame = ui.button("Frame the face").on_hover_text("Cuts the picture. Good when the face is small in it").clicked();
                    }
                });
                if let Some(wanted) = find {
                    form.find(ui.ctx(), wanted);
                } else if paint {
                    form.paint(ui.ctx());
                } else if frame {
                    form.frame = Some(Frame::new(ui.ctx(), &form.pages[0].0));
                } else if clear {
                    for (page, _, texture) in form.pages.iter_mut().filter(|p| p.0.mask.is_some()) {
                        (page.mask, page.by_hand) = (None, false);
                        *texture = thumbnail(ui.ctx(), page);
                    }
                }
                ui.add_space(4.0);
            }
            let small = form.pages.iter().filter(|p| p.1).count();
            if small > 0 {
                let which = if small == 1 { "One picture is small and will look soft.".into() } else { format!("{small} pictures are small and will look soft.") };
                ui.label(theme::muted(format!("{which} Pictures of about 1000 × 1000 or more work best.")).color(theme::WARN));
            }
            ui.label(theme::muted(if form.pages.len() > ENOUGH {
                "More than 7 don't make it better, only slower."
            } else {
                "Take 4 or 5 sharp ones: 5 good pictures are better than 10 bad ones."
            }));
            if let Some(p) = &form.problem {
                ui.label(theme::muted(p.as_str()).color(theme::WARN));
            }
            ui.add_space(14.0);
            ui.horizontal(|ui| {
                let ready = !form.pages.is_empty() && form.coming.is_none() && !form.name.trim().is_empty();
                let save = ui.add_enabled(ready, egui::Button::new("Save").min_size(Vec2::new(84.0, 32.0)).selected(ready));
                if save.on_disabled_hover_text("It needs a name and at least one picture").clicked() {
                    done = Some(Done::Save);
                }
                if ui.add(egui::Button::new("Cancel").min_size(Vec2::new(84.0, 32.0))).clicked() {
                    done = Some(Done::Cancel);
                }
                if form.old.is_some() {
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if action(ui, &icons::TRASH, "Delete", true).on_hover_text("Moves its file to the Recycle Bin").clicked() {
                            done = Some(Done::Delete);
                        }
                    });
                }
            });
        });
        if more {
            return self.pick(ui.ctx(), "Pictures for the RefMod", &KINDS[..4]);
        }
        match done {
            None => return Vec::new(),
            Some(Done::Cancel) => {}
            Some(Done::Save) => match self.shelf.save(&form.album(), form.old.as_deref()) {
                // A new one is for the next image.
                Ok(file) if form.old.is_none() => {
                    self.form = None;
                    return vec![Act::Use(Some(file))];
                }
                Ok(_) => {}
                Err(e) => {
                    form.problem = Some(e);
                    return Vec::new();
                }
            },
            Some(Done::Delete) => {
                if let Err(e) = form.old.as_ref().map_or(Ok(()), |f| self.shelf.delete(f)) {
                    form.problem = Some(e);
                    return Vec::new();
                }
            }
        }
        self.form = None;
        Vec::new()
    }

    #[cfg(debug_assertions)]
    pub fn demo(&mut self, ctx: &Context, files: &[PathBuf]) {
        let mut form = Form { name: "Old Knight".into(), start: false, ..Form::new() };
        for f in files {
            let (page, small) = Page::open(f).expect("a picture");
            form.push(ctx, page, small);
        }
        match std::env::var("APP_FRAME").as_deref() {
            Ok("open") => form.frame = Some(Frame::new(ctx, &form.pages[0].0)),
            Ok("kept") => {
                form.frame = Some(Frame::new(ctx, &form.pages[0].0));
                form.keep_frame(ctx);
            }
            Ok("find") => form.find(ctx, Wanted::Head),
            Ok("face") => form.find(ctx, Wanted::Face),
            Ok("paint") => {
                form.paint(ctx);
                form.painter.iter_mut().for_each(Painter::demo);
            }
            _ => {}
        }
        self.form = Some(form);
    }
}

/// The first picture, large, with the frame that the user draws.
fn framing(ui: &mut egui::Ui, form: &mut Form) {
    let Some(frame) = &mut form.frame else { return };
    ui.label("Draw a frame around the face and hair, down to just below the chin.");
    ui.add_space(4.0);
    frame.show(ui);
    ui.add_space(8.0);
    let (mut keep, mut cancel) = (false, false);
    ui.horizontal(|ui| {
        let ready = frame.drawn();
        keep = ui.add_enabled(ready, egui::Button::new("Use this part").min_size(Vec2::new(84.0, 32.0)).selected(ready)).clicked();
        cancel = ui.add(egui::Button::new("Back").min_size(Vec2::new(84.0, 32.0))).clicked();
    });
    if keep {
        form.keep_frame(ui.ctx());
    } else if cancel {
        form.frame = None;
    }
}

/// The pictures in the form. Returns whether more are wanted.
fn pages(ui: &mut egui::Ui, form: &mut Form) -> bool {
    const SIDE: f32 = 96.0;
    let (mut gone, mut first, mut more) = (None, None, false);
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = Vec2::splat(6.0);
        for (i, (_, small, texture)) in form.pages.iter().enumerate() {
            let (area, r) = ui.allocate_exact_size(Vec2::splat(SIDE), Sense::hover());
            square(ui, texture, area);
            if *small {
                ui.painter().rect_stroke(area, 0.0, Stroke::new(2.0, theme::WARN), StrokeKind::Inside);
            }
            r.on_hover_ui(|ui| drop(ui.add(egui::Image::from_texture(texture).max_size(Vec2::splat(256.0)))));
            // The first one is on the card.
            let foot = Rect::from_min_max(area.left_bottom() - Vec2::new(0.0, 22.0), area.right_bottom());
            let front = ui.interact(foot, ui.scope_id().with(("first", i)), if i > 0 { Sense::click() } else { Sense::hover() });
            if form.pages.len() > 1 && (i == 0 || ui.rect_contains_pointer(area) || front.has_focus()) {
                let lit = i > 0 && (front.hovered() || front.has_focus());
                let (words, ink) = if i == 0 { ("First", theme::YELLOW) } else { ("Put first", if lit { theme::TEXT } else { theme::YELLOW }) };
                ui.painter().rect_filled(foot, 0.0, Color32::from_black_alpha(200));
                ui.painter().text(foot.center(), Align2::CENTER_CENTER, words, FontId::proportional(13.0), ink);
            }
            if i > 0 {
                front.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, format!("Put picture {} first", i + 1)));
            }
            if front.on_hover_text("The first picture is the one on the card").clicked() {
                first = Some(i);
            }
            let corner = Rect::from_min_size(area.right_top() - Vec2::new(24.0, 0.0), Vec2::splat(24.0));
            let close = ui.interact(corner, ui.scope_id().with(("page", i)), Sense::click());
            close.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, format!("Take picture {} out", i + 1)));
            ui.painter().rect_filled(corner, 0.0, Color32::from_black_alpha(200));
            theme::icon(ui.painter(), &icons::CLOSE, corner.center(), 18.0, if close.hovered() || close.has_focus() { theme::TEXT } else { theme::YELLOW });
            if close.on_hover_text("Take this picture out").clicked() {
                gone = Some(i);
            }
        }
        if let Some((_, left)) = &form.coming {
            let (area, _) = ui.allocate_exact_size(Vec2::splat(SIDE), Sense::hover());
            ui.painter().rect_filled(area, 0.0, theme::RAISED);
            ui.painter().text(area.center(), Align2::CENTER_CENTER, format!("{left} more…"), FontId::proportional(13.0), theme::MUTED);
        } else if form.pages.len() < MOST {
            let (area, r) = ui.allocate_exact_size(Vec2::splat(SIDE), Sense::click());
            r.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, "Add pictures"));
            let ink = if r.hovered() || r.has_focus() { theme::TEXT } else { theme::YELLOW };
            dashed(ui, area);
            plus(ui, area.center(), 22.0, ink);
            more = r.on_hover_text("Add pictures. You can also drop them on the window.").clicked();
        }
    });
    if let Some(i) = gone {
        drop(form.pages.remove(i));
        form.problem = None;
    } else if let Some(i) = first {
        form.pages[..=i].rotate_right(1);
    }
    more
}

/// The place for a new one. Returns whether it was clicked.
fn new_card(ui: &mut egui::Ui, size: Vec2, open: bool) -> bool {
    let (rect, r) = ui.allocate_exact_size(size + Vec2::new(0.0, WORDS), if open { Sense::click() } else { Sense::hover() });
    r.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, open, "New RefMod"));
    let area = Rect::from_min_size(rect.min, size);
    let ink = if open && (r.hovered() || r.has_focus()) { theme::TEXT } else { theme::YELLOW };
    dashed(ui, area);
    let middle = area.center();
    plus(ui, middle - Vec2::new(0.0, 38.0), 26.0, ink);
    ui.painter().text(middle, Align2::CENTER_CENTER, "New RefMod", FontId::proportional(15.0), theme::TEXT);
    let words = ui.painter().layout(format!("Choose 1 to {MOST} pictures, or drop a RefMod file here"), FontId::proportional(13.0), theme::MUTED, size.x - 24.0);
    // Each line in the middle.
    let mut top = middle.y + 16.0;
    for row in &words.rows {
        ui.painter().text(Pos2::new(middle.x, top), Align2::CENTER_TOP, row.text().trim(), FontId::proportional(13.0), theme::MUTED);
        top += row.height();
    }
    r.clicked()
}

fn dashed(ui: &egui::Ui, area: Rect) {
    let a = area.shrink(1.0);
    let around = [a.left_top(), a.right_top(), a.right_bottom(), a.left_bottom(), a.left_top()];
    ui.painter().extend(egui::Shape::dashed_line(&around, Stroke::new(1.5, theme::MUTED), 6.0, 4.0));
}

fn plus(ui: &egui::Ui, middle: Pos2, size: f32, ink: Color32) {
    for bar in [Vec2::new(size, 4.0), Vec2::new(4.0, size)] {
        ui.painter().rect_filled(Rect::from_center_size(middle, bar), 0.0, ink);
    }
}

/// One line that ends with dots where the room does.
fn cut(ui: &egui::Ui, at: Pos2, text: &str, size: f32, ink: Color32, width: f32) {
    let mut line = egui::text::LayoutJob::simple_singleline(text.into(), FontId::proportional(size), ink);
    line.wrap = egui::text::TextWrapping::truncate_at_width(width);
    let line = ui.painter().layout_job(line);
    ui.painter().galley(at, line, ink);
}

/// As much of the picture as has the shape of `area`, from its upper part: faces are there.
fn filled(ui: &egui::Ui, texture: &egui::TextureHandle, area: Rect) {
    let part = area.size() / texture.resolution_vec2();
    let part = part / part.max_elem();
    let corner = Pos2::new((1.0 - part.x) / 2.0, (1.0 - part.y) * 0.2);
    egui::Image::from_texture(texture).uv(Rect::from_min_size(corner, part)).paint_at(ui, area);
}
