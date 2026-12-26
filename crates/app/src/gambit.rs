//! Gambit: cards for those who don't know what to make. Each is a character with a style,
//! or a line from one of the user's own lists with a style. Every picked card makes one image.

use std::time::Instant;

use eframe::egui::{self, Align, Color32, FontId, Layout, Pos2, Rect, Sense, TextureHandle, Vec2};

use crate::app::{choice_row, dropdown, new_seed, switch};
use crate::costume::{Kind, Outfit, Recipe, Whom};
use crate::lists::Lists;
use crate::person::Character;
use crate::styles::Style;
use crate::{icons, theme};

const IN_ROW: usize = 4;
const CARDS: usize = 8;

/// Who or what a card is about.
#[derive(PartialEq)]
enum Who {
    Outfit(Outfit),
    Idea(String),
    /// The user's own character, from an image without a costume.
    Own,
}

pub struct Card {
    who: Who,
    pub style: &'static Style,
    picked: bool,
    /// The picture of its style, or what was made with it.
    picture: Option<TextureHandle>,
}

impl Card {
    /// The card that made an image, or would have made it from the same choices.
    pub fn of(recipe: &Recipe, style: impl FnOnce(&str) -> Option<&'static Style>) -> Option<Self> {
        let who = match (&recipe.idea, &recipe.outfit) {
            (Some(idea), _) => Who::Idea(idea.clone()),
            (None, Some(outfit)) => Who::Outfit(outfit.kept()),
            (None, None) => recipe.person.as_ref().map(|_| Who::Own)?,
        };
        Some(Card { who, style: style(recipe.style.as_ref()?)?, picked: true, picture: None })
    }

    /// Shows this image, from now on.
    pub fn with(self, picture: Option<TextureHandle>) -> Self {
        Card { picture, ..self }
    }

    pub fn outfit(&self) -> Option<&Outfit> {
        match &self.who {
            Who::Outfit(o) => Some(o),
            _ => None,
        }
    }

    pub fn words(&self) -> Option<&str> {
        match &self.who {
            Who::Idea(i) => Some(i),
            _ => None,
        }
    }

    fn name(&self) -> &str {
        match &self.who {
            Who::Outfit(o) => &o.name,
            Who::Idea(i) => i,
            Who::Own => "Your character",
        }
    }
}

/// Where the cards come from.
#[derive(Clone, Default, PartialEq)]
enum Deck {
    #[default]
    All,
    Only(Kind),
    Own(String),
}

impl Deck {
    fn name(&self) -> &str {
        match self {
            Deck::All => "Everything",
            Deck::Only(Kind::Archetype) => "Archetypes",
            Deck::Only(Kind::Cosplay) => "Cosplay",
            Deck::Own(name) => name,
        }
    }
}

#[derive(Default)]
pub struct Gambit {
    cards: Vec<Card>,
    deck: Deck,
    /// The card whose image is being made.
    played: Option<usize>,
    /// What had its turn, so that nothing comes twice before all did.
    used: Vec<String>,
    used_styles: Vec<&'static str>,
    dealt: Option<Instant>,
    /// The user's own character and outfit are not for the cards.
    aside: bool,
    /// Whom the costumes are for, and what that was read from.
    whom: Option<Whom>,
    read: Option<(String, Character, Option<Whom>)>,
    /// Any costume for anybody.
    mixed: bool,
    /// A card came back, so the table should be in sight.
    look: bool,
}

impl Gambit {
    pub fn picked(&self) -> usize {
        self.cards.iter().filter(|c| c.picked).count()
    }

    /// Whether the card being played takes the place of the user's own character.
    pub fn alone(&self) -> bool {
        self.aside && self.played.is_some()
    }

    pub fn set_aside(&mut self, aside: bool) {
        self.aside = aside;
    }

    pub fn played(&self) -> Option<&Card> {
        self.cards.get(self.played?)
    }

    /// Takes the nth of the picked cards.
    pub fn play(&mut self, nth: usize) {
        self.played = self.cards.iter().enumerate().filter(|c| c.1.picked).map(|c| c.0).nth(nth);
    }

    pub fn end(&mut self) {
        self.played = None;
    }

    /// The image of the card that was played becomes its picture.
    pub fn made(&mut self, ctx: &egui::Context, image: &egui::ColorImage) {
        const SIDE: usize = 256;
        let Some(card) = self.played.and_then(|i| self.cards.get_mut(i)) else { return };
        let [w, h] = image.resolution();
        let short = w.min(h).max(1);
        let (left, top) = ((w - short) / 2, (h - short) / 2);
        let pixels = (0..SIDE * SIDE).map(|i| {
            let (x, y) = (left + (i % SIDE) * short / SIDE, top + (i / SIDE) * short / SIDE);
            image.pixels()[y * w + x]
        });
        let small = egui::ColorImage::new([SIDE, SIDE], pixels.collect());
        card.picture = Some(ctx.load_texture("card", small, egui::TextureOptions::LINEAR));
    }

    /// Puts a card back on the table, as the only one that is picked. The last one makes
    /// room for it. Not while cards are being used.
    pub fn bring_back(&mut self, card: Card, styles: &[&'static Style], lists: &Lists) {
        if self.played.is_some() {
            return;
        }
        if self.cards.is_empty() {
            self.deal(styles, lists);
        }
        (self.dealt, self.look) = (None, true);
        self.cards.retain(|c| c.who != card.who || c.style.id != card.style.id);
        self.cards.iter_mut().for_each(|c| c.picked = false);
        self.cards.insert(0, card);
        self.cards.truncate(CARDS);
    }

    fn deal(&mut self, styles: &[&'static Style], lists: &Lists) {
        self.played = None;
        self.dealt = Some(Instant::now());
        let mut dice = crate::lists::dice(new_seed());
        // Those of the user's lists that hold anything.
        let own: Vec<&str> = lists.own.iter().map(|o| o.name.as_str()).collect();
        self.cards.clear();
        for _ in 0..CARDS {
            let mut left: Vec<_> = styles.iter().filter(|s| !self.used_styles.contains(&s.id.as_str())).collect();
            if left.is_empty() {
                self.used_styles.clear();
                left = styles.iter().collect();
            }
            let Some(style) = left.get(dice(left.len())) else { return };
            self.used_styles.push(&style.id);
            let deck = match &self.deck {
                Deck::All if !own.is_empty() && dice(4) == 0 => Deck::Own(own[dice(own.len())].into()),
                Deck::All => Deck::Only(if dice(5) < 3 { Kind::Archetype } else { Kind::Cosplay }),
                deck => deck.clone(),
            };
            let idea = match &deck {
                Deck::Own(name) => self.idea(lists, name, &mut dice),
                _ => None,
            };
            let who = match (idea, deck) {
                (Some(idea), _) => Who::Idea(idea),
                (None, Deck::Only(kind)) => Who::Outfit(Outfit::any_for(kind, self.whom, &mut self.used)),
                (None, _) => Who::Outfit(Outfit::any_for(Kind::Archetype, self.whom, &mut self.used)),
            };
            self.cards.push(Card { who, style, picked: false, picture: None });
        }
    }

    /// A line from a list, with the lists that it names filled in.
    fn idea(&mut self, lists: &Lists, name: &str, dice: &mut impl FnMut(usize) -> usize) -> Option<String> {
        let text = lists.text(name)?;
        let all = crate::lists::entries(&text);
        let left: Vec<_> = all.iter().filter(|e| !self.used.iter().any(|u| u == *e)).collect();
        let from = if left.is_empty() {
            self.used.retain(|u| !all.contains(&u.as_str()));
            all.iter().collect()
        } else {
            left
        };
        let line = from.get(dice(from.len()))?.to_string();
        let filled = lists.filled(&line, new_seed());
        self.used.push(line);
        Some(filled)
    }

    #[cfg(debug_assertions)]
    pub fn demo(&mut self, styles: &[&'static Style], lists: &Lists) {
        self.deal(styles, lists);
        self.dealt = None;
        for i in [0, 6] {
            self.cards[i].picked = true;
        }
    }

    /// Other costumes for the cards that nobody picked, once it is clear whom they are for.
    /// `shown` is what the RefMod in use says about its character, which comes first.
    fn look_whom(&mut self, words: &str, who: &Character, shown: Option<Whom>) {
        let who = Character { on: who.on && !self.aside, ..who.clone() };
        if self.read.as_ref().is_some_and(|(w, c, s)| w == words && *c == who && *s == shown) {
            return;
        }
        self.whom = shown.or_else(|| who.whom(words)).filter(|_| !self.mixed);
        self.read = Some((words.into(), who, shown));
        for card in self.cards.iter_mut().filter(|c| !c.picked) {
            if let Who::Outfit(o) = &mut card.who {
                if !o.suits(self.whom) {
                    *o = Outfit::any_for(o.kind, self.whom, &mut self.used);
                    // It may show what was made with the one before.
                    card.picture = None;
                }
            }
        }
    }

    /// `words` are the user's own.
    pub fn show(&mut self, ui: &mut egui::Ui, styles: &[&'static Style], lists: &Lists, who: &Character, words: &str, shown: Option<Whom>) {
        const HEAD: f32 = 36.0;
        const GAP: f32 = 6.0;
        // Not while they are being used.
        let idle = self.played.is_none();
        if idle {
            self.look_whom(words, who, shown);
        }
        if self.cards.is_empty() {
            self.deal(styles, lists);
        }
        let wide = ui.available_width();
        ui.allocate_ui_with_layout(Vec2::new(wide, HEAD), Layout::right_to_left(Align::Center), |ui| {
            if deal_button(ui, idle) {
                self.deal(styles, lists);
            }
            ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                let title = theme::heavy(ui.painter(), "GAMBIT", 19.0, theme::YELLOW);
                let (at, title_place) = ui.allocate_exact_size(title.size(), Sense::hover());
                ui.painter().galley(at.min, title, theme::YELLOW);
                title_place.on_hover_text("Just for giggles and awe. Type only what you want to see, such as \"2 robots, a duck\", or nothing at all, and pick cards. Each makes one image: its character's clothes on whoever is in your prompt, in its style.");
                ui.add_space(6.0);
                ui.label(theme::muted("Pick one or more from"));
                self.decks(ui, idle, styles, lists);
            });
        });
        if who.for_cards() {
            let mut on = !self.aside;
            let what = if who.on { "Use my character" } else { "Use my outfit" };
            ui.add_enabled_ui(idle, |ui| {
                switch(ui, &mut on, idle, what, what).on_hover_text("On, every card uses what you chose in the Character panel, and brings what you left open: the style, and a costume if you chose no clothes. Off, the cards decide everything.");
            });
            self.aside = !on;
        } else {
            self.aside = false;
        }
        let own = who.card_name().filter(|_| !self.aside);
        ui.add_space(4.0);
        let side = (wide - GAP * (IN_ROW - 1) as f32) / IN_ROW as f32;
        let room = ui.clip_rect().bottom() - ui.cursor().top();
        // A little lower in a low window, so that their names stay in sight.
        let tall = (side * 0.86).min(room - 2.0).max(74.0);
        let rows = if room < tall * 2.0 + GAP { 1 } else { CARDS / IN_ROW };
        let (area, _) = ui.allocate_exact_size(Vec2::new(wide, rows as f32 * (tall + GAP) - GAP), Sense::hover());
        if std::mem::take(&mut self.look) {
            ui.scroll_to_rect(area, None);
        }
        for (i, card) in self.cards.iter_mut().enumerate() {
            // Those that are picked stay in sight, or nobody would know why there are more images.
            if i >= rows * IN_ROW {
                card.picked &= !idle;
                continue;
            }
            let corner = area.min + Vec2::new((i % IN_ROW) as f32 * (side + GAP), (i / IN_ROW) as f32 * (tall + GAP));
            let mut place = Rect::from_min_size(corner, Vec2::new(side, tall));
            // They come flying from the button, one after another.
            let since = self.dealt.map_or(1.0, |d| (d.elapsed().as_secs_f32() - i as f32 * 0.04) / 0.22);
            if since < 1.0 {
                ui.ctx().request_repaint();
                let left = (1.0 - since.clamp(0.0, 1.0)).powi(3);
                place = place.translate((area.right_top() - Vec2::new(side, tall) - corner) * left);
                if since <= 0.0 {
                    continue;
                }
            }
            one(ui, i, card, own.as_deref(), place, self.played == Some(i), idle);
        }
    }

    fn decks(&mut self, ui: &mut egui::Ui, idle: bool, styles: &[&'static Style], lists: &Lists) {
        let mut new = None;
        ui.add_enabled_ui(idle, |ui| {
            let button = dropdown(ui, self.deck.name(), theme::TEXT);
            egui::Popup::menu(&button).align(egui::RectAlign::BOTTOM_START).gap(6.0).show(|ui| {
                ui.set_width(300.0);
                ui.spacing_mut().item_spacing.y = 2.0;
                let mut fitting = !self.mixed;
                let hint = "With a woman in your prompt, or as your character, the cards only bring costumes for women and for everyone. The same goes for men. Off, anybody wears anything.";
                if switch(ui, &mut fitting, true, "Match outfits to gender", "Match outfits to gender").on_hover_text(hint).changed() {
                    // Read again, with the next look.
                    (self.mixed, self.read) = (!fitting, None);
                }
                egui::ScrollArea::vertical().max_height(360.0).show(ui, |ui| {
                    let decks = [Deck::All, Deck::Only(Kind::Archetype), Deck::Only(Kind::Cosplay)];
                    let own = lists.own.iter().map(|o| Deck::Own(o.name.clone()));
                    for deck in decks.into_iter().chain(own) {
                        let end = if matches!(deck, Deck::Own(_)) { "your list" } else { "" };
                        if choice_row(ui, deck.name(), end, deck == self.deck).clicked() {
                            new = Some(deck);
                            ui.close();
                        }
                    }
                });
            });
            button.on_hover_text("Your own lists are decks, too. Make them in Settings, Lists.");
        });
        if let Some(deck) = new {
            self.deck = deck;
            self.deal(styles, lists);
        }
    }
}

fn deal_button(ui: &mut egui::Ui, idle: bool) -> bool {
    let (rect, r) = ui.allocate_exact_size(Vec2::new(86.0, 32.0), if idle { Sense::click() } else { Sense::hover() });
    r.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, idle, "Deal"));
    let fill = if !idle { theme::MUTED } else if r.hovered() || r.has_focus() { theme::TEXT } else { theme::YELLOW };
    let p = ui.painter();
    p.rect_filled(rect, 0.0, fill);
    theme::icon(p, &icons::DICE, rect.left_center() + Vec2::new(22.0, 0.0), theme::ICON, theme::INK);
    p.text(rect.left_center() + Vec2::new(40.0, 0.0), egui::Align2::LEFT_CENTER, "Deal", FontId::proportional(15.0), theme::INK);
    r.on_hover_text("Eight new cards").clicked()
}

fn one(ui: &mut egui::Ui, i: usize, card: &mut Card, own: Option<&str>, area: Rect, played: bool, idle: bool) {
    const FOOT: f32 = 42.0;
    let r = ui.interact(area, ui.scope_id().with(("card", i)), if idle { Sense::click() } else { Sense::hover() });
    let name = own.filter(|_| card.words().is_none()).unwrap_or(card.name()).to_string();
    let title = format!("{name}, {}", card.style.name);
    r.widget_info(|| egui::WidgetInfo::selected(egui::Role::CheckBox, idle, card.picked, &title));
    if r.clicked() {
        card.picked = !card.picked;
    }
    let picture = card.picture.get_or_insert_with(|| card.style.texture(ui.ctx()));
    let p = ui.painter().with_clip_rect(area.intersect(ui.clip_rect()));
    let bright = r.hovered() || r.has_focus();
    // As wide as the card, and cut above and below.
    let part = area.height() / area.width() / 2.0;
    let uv = Rect::from_min_max(Pos2::new(0.0, 0.5 - part), Pos2::new(1.0, 0.5 + part));
    p.image(picture.id(), area, uv, Color32::WHITE);
    let foot = Rect::from_min_max(Pos2::new(area.left(), area.bottom() - FOOT), area.max);
    let (fill, ink, small) = if card.picked { (theme::YELLOW, theme::INK, theme::INK) } else { (Color32::from_black_alpha(205), theme::TEXT, theme::MUTED) };
    p.rect_filled(foot, 0.0, fill);
    for (text, size, ink, y) in [(name.as_str(), 14.5, ink, 13.0), (card.style.name.as_str(), 12.5, small, 30.0)] {
        let mut job = egui::text::LayoutJob::simple_singleline(text.into(), FontId::proportional(size), ink);
        job.wrap = egui::text::TextWrapping::truncate_at_width(foot.width() - 14.0);
        let text = p.layout_job(job);
        p.galley(Pos2::new(foot.left() + 7.0, foot.top() + y - text.size().y / 2.0), text, ink);
    }
    if card.picked || bright {
        let ink = if bright && !card.picked { theme::TEXT } else { theme::YELLOW };
        p.rect_stroke(area, 0.0, egui::Stroke::new(3.0, ink), egui::StrokeKind::Inside);
    }
    if played {
        theme::stripes(&p, Rect::from_min_size(area.min, Vec2::new(area.width(), 10.0)), theme::YELLOW, true);
    }
    r.on_hover_text(title);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::costume::Wish;
    use crate::lists::Own;
    use crate::styles::Library;

    #[test]
    fn deals_and_plays() {
        let styles = Library::new(None).0.styles;
        let mut lists = Lists::default();
        lists.own.push(Own { name: "my dragons".into(), text: "a {red|blue} dragon\na tiny dragon".into() });
        let mut g = Gambit::default();
        g.deal(&styles, &lists);
        assert_eq!((g.cards.len(), g.picked()), (CARDS, 0));
        (g.cards[2].picked, g.cards[5].picked) = (true, true);
        g.play(1);
        assert_eq!(g.played, Some(5));
        g.play(2);
        assert!(g.played().is_none());
        g.end();
        // Those that were picked stay, the others change for whoever is in the prompt.
        let kept = g.cards[2].name().to_string();
        g.look_whom("a woman", &Character::default(), None);
        assert!(g.cards[2].name() == kept && g.cards.iter().filter(|c| !c.picked).all(|c| c.outfit().is_none_or(|o| o.suits(Some(Whom::Woman)))));
        g.look_whom("a duck", &Character::default(), Some(Whom::Man));
        assert!(g.cards.iter().filter(|c| !c.picked).all(|c| c.outfit().is_none_or(|o| o.suits(Some(Whom::Man)))));
        g.look_whom("a duck", &Character::default(), None);
        assert!(g.whom.is_none());
        // The card of an image comes back once, in the same clothes, and alone.
        let outfit = Outfit::new(Kind::Archetype, Wish::Any(None), 7, &mut Vec::new());
        let mut recipe = Recipe { outfit: Some(outfit.clone()), style: Some(styles[3].id.clone()), ..Recipe::default() };
        let card = |r: &Recipe| Card::of(r, |id| styles.iter().copied().find(|s| s.id == id));
        for _ in 0..2 {
            g.bring_back(card(&recipe).unwrap(), &styles, &lists);
            assert_eq!((g.cards.len(), g.picked()), (CARDS, 1));
        }
        g.play(0);
        let back = g.played().unwrap();
        assert_eq!((back.outfit().unwrap().worn(), &back.style.id), (outfit.worn(), &styles[3].id));
        assert!(!back.outfit().unwrap().is_any() && g.cards[1..].iter().all(|c| c.outfit() != back.outfit()));
        g.end();
        recipe.idea = Some("a tiny dragon".into());
        assert_eq!(card(&recipe).unwrap().words(), Some("a tiny dragon"));
        recipe.style = Some("not there".into());
        assert!(card(&recipe).is_none() && card(&Recipe::default()).is_none());
        let mine = Recipe { person: Some(Default::default()), style: Some(styles[3].id.clone()), ..Recipe::default() };
        assert!(card(&mine).is_some_and(|c| c.outfit().is_none() && c.words().is_none()));
        g.deck = Deck::Own("my dragons".into());
        g.deal(&styles, &lists);
        assert!(g.cards.iter().all(|c| c.words().is_some_and(|w| w.contains("dragon") && !w.contains('{'))));
    }
}
