//! What the app is doing right now, how far it is, and how busy the computer is.
//! The panel is below the picture; F12 or the top bar opens a larger window.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{LazyLock, Mutex, Once};
use std::time::{Duration, Instant};

use eframe::egui::{self, Color32, FontId, Pos2, Rect, RichText, UiBuilder, Vec2};

use crate::theme;

const KEPT: usize = 2000;
/// How many seconds the graphs go back.
const PAST: usize = 90;
const OPEN_HEIGHT: f32 = 240.0;
const CLOSED_HEIGHT: f32 = 34.0;
const GREEN: Color32 = Color32::from_rgb(70, 200, 100);
const RED: Color32 = Color32::from_rgb(230, 70, 60);

/// One moment of the computer: each part from 0 to 1, and in words.
#[derive(Clone, Default)]
struct Sample {
    load: Option<(f32, String)>,
    vram: Option<(f32, String)>,
    ram: Option<(f32, String)>,
}

/// Work that can be counted.
#[derive(Clone)]
struct Task {
    what: String,
    done: usize,
    total: usize,
    since: Instant,
}

struct State {
    lines: Vec<String>,
    /// What happens now, and since when.
    now: (String, Instant),
    task: Option<Task>,
    samples: VecDeque<Sample>,
    /// When the graphs were last drawn: nothing is measured for nobody.
    seen: Instant,
}

static START: LazyLock<Instant> = LazyLock::new(Instant::now);
static STATE: LazyLock<Mutex<State>> = LazyLock::new(|| {
    Mutex::new(State { lines: Vec::new(), now: ("Idle".into(), Instant::now()), task: None, samples: VecDeque::new(), seen: Instant::now() })
});
static OPEN: AtomicBool = AtomicBool::new(false);
static EMBEDDED_OPEN: AtomicBool = AtomicBool::new(true);

fn state() -> std::sync::MutexGuard<'static, State> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

pub fn push(line: &str) {
    let at = START.elapsed().as_secs_f32();
    let mut s = state();
    s.lines.push(format!("{at:8.1} s  {}", line.trim_start_matches('\n')));
    let over = s.lines.len().saturating_sub(KEPT);
    s.lines.drain(..over);
}

/// `done` of `total` parts of `what`. The first call has `done` 0.
pub fn progress(what: &str, done: usize, total: usize) {
    let line = {
        let mut s = state();
        if done == 0 || s.task.as_ref().is_none_or(|t| t.what != what) {
            s.task = Some(Task { what: what.into(), done, total, since: Instant::now() });
            Some(format!("{what}: started, {total} parts"))
        } else if done >= total {
            s.task.take().map(|t| format!("{what}: 100%, took {:.1} s", t.since.elapsed().as_secs_f32()))
        } else {
            if let Some(t) = &mut s.task {
                t.done = done;
            }
            None
        }
    };
    if let Some(line) = line {
        push(&line);
    }
}

/// Call it every frame: it notes each change, and how long the last part took.
pub fn stage(name: String) {
    let (before, took) = {
        let mut s = state();
        if s.now.0 == name {
            return;
        }
        if name == "Idle" {
            s.task = None;
        }
        let before = std::mem::replace(&mut s.now, (name.clone(), Instant::now()));
        (before.0, before.1.elapsed().as_secs_f32())
    };
    if before != "Idle" {
        push(&format!("{before}: took {took:.1} s"));
    }
    if name != "Idle" {
        push(&format!("{name}…"));
    }
}

pub fn is_open() -> bool {
    OPEN.load(Ordering::Relaxed)
}

pub fn toggle() {
    OPEN.fetch_xor(true, Ordering::Relaxed);
}

fn ask_gpu() -> Option<((f32, String), (f32, String))> {
    let mut command = std::process::Command::new("nvidia-smi");
    command.args(["--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu", "--format=csv,noheader,nounits"]);
    // No console window flashing up.
    #[cfg(windows)]
    std::os::windows::process::CommandExt::creation_flags(&mut command, 0x0800_0000);
    let out = command.output().ok().filter(|o| o.status.success())?;
    let text = String::from_utf8_lossy(&out.stdout);
    let v: Vec<f32> = text.lines().next()?.split(',').map(|n| n.trim().parse().ok()).collect::<Option<_>>()?;
    let [busy, used, total, heat] = v[..] else { return None };
    Some(((busy / 100.0, format!("GPU {busy:.0}%  {heat:.0} °C")), (used / total.max(1.0), format!("VRAM {:.1} / {:.1} GB", used / 1024.0, total / 1024.0))))
}

#[cfg(windows)]
fn ask_ram() -> Option<(f32, String)> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: a struct of plain numbers, with its size set as Windows asks.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    if unsafe { GlobalMemoryStatusEx(&mut m) } == 0 {
        return None;
    }
    let (used, total) = ((m.ullTotalPhys - m.ullAvailPhys) as f32, m.ullTotalPhys as f32);
    let gb = (1u64 << 30) as f32;
    Some((used / total.max(1.0), format!("RAM {:.1} / {:.1} GB", used / gb, total / gb)))
}

#[cfg(not(windows))]
fn ask_ram() -> Option<(f32, String)> {
    None
}

/// Measures once a second, while the graphs are on the screen.
fn watch() {
    static WATCH: Once = Once::new();
    state().seen = Instant::now();
    WATCH.call_once(|| {
        std::thread::spawn(|| loop {
            if state().seen.elapsed() < Duration::from_secs(3) {
                let (load, vram) = ask_gpu().unzip();
                let sample = Sample { load, vram, ram: ask_ram() };
                let mut s = state();
                s.samples.push_back(sample);
                if s.samples.len() > PAST {
                    s.samples.pop_front();
                }
            }
            std::thread::sleep(Duration::from_secs(1));
        });
    });
}

/// Height reserved below the preview for the embedded activity feed.
pub fn embedded_height() -> f32 {
    if EMBEDDED_OPEN.load(Ordering::Relaxed) { OPEN_HEIGHT } else { CLOSED_HEIGHT }
}

fn headline() -> String {
    let s = state();
    match s.now.0.as_str() {
        "Idle" => "Idle".into(),
        now => format!("{now}  ({:.0} s)", s.now.1.elapsed().as_secs_f32()),
    }
}

/// Green, or red when a memory is nearly full, which is when things get slow.
fn graph(ui: &egui::Ui, area: Rect, values: &[Option<(f32, String)>], full_is_bad: bool) {
    let p = ui.painter_at(area);
    p.rect_filled(area, 0.0, Color32::from_black_alpha(160));
    let step = area.width() / PAST as f32;
    let ink = |v: f32| if full_is_bad && v >= 0.9 { RED } else { GREEN };
    for (n, value) in values.iter().rev().enumerate() {
        let Some((v, _)) = value else { continue };
        let right = area.right() - n as f32 * step;
        let top = area.bottom() - area.height() * v.clamp(0.0, 1.0);
        p.rect_filled(Rect::from_min_max(Pos2::new(right - step, top), Pos2::new(right, area.bottom())), 0.0, ink(*v).gamma_multiply(0.55));
    }
    let words = values.last().and_then(|v| v.as_ref()).map_or("not available", |v| v.1.as_str());
    p.text(area.left_top() + Vec2::new(5.0, 3.0), egui::Align2::LEFT_TOP, words, FontId::proportional(11.5), Color32::WHITE);
}

/// The graphs, how far the work is, and the log.
fn body(ui: &mut egui::Ui) {
    watch();
    let (lines, task, samples) = {
        let s = state();
        (s.lines.clone(), s.task.clone(), s.samples.iter().cloned().collect::<Vec<_>>())
    };
    let (row, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 48.0), egui::Sense::hover());
    let wide = (row.width() - 12.0) / 3.0;
    let parts: [(Vec<_>, bool); 3] = [
        (samples.iter().map(|s| s.load.clone()).collect(), false),
        (samples.iter().map(|s| s.vram.clone()).collect(), true),
        (samples.iter().map(|s| s.ram.clone()).collect(), true),
    ];
    for (n, (values, bad)) in parts.iter().enumerate() {
        let area = Rect::from_min_size(row.min + Vec2::new(n as f32 * (wide + 6.0), 0.0), Vec2::new(wide, row.height()));
        graph(ui, area, values, *bad);
    }
    if let Some(t) = task {
        let part = t.done as f32 / t.total.max(1) as f32;
        let words = format!("{}: {:.0}%  ({:.0} s)", t.what, part * 100.0, t.since.elapsed().as_secs_f32());
        ui.add(egui::ProgressBar::new(part).text(RichText::new(words).size(11.5)));
    }
    let row = ui.text_style_height(&egui::TextStyle::Monospace);
    egui::ScrollArea::vertical().auto_shrink(false).stick_to_bottom(true).show_rows(ui, row, lines.len(), |ui, seen| {
        for line in &lines[seen] {
            ui.add(egui::Label::new(RichText::new(line).font(FontId::monospace(11.5))).truncate()).on_hover_text(line);
        }
    });
}

fn buttons(ui: &mut egui::Ui) {
    if ui.small_button("Copy").clicked() {
        ui.ctx().copy_text(state().lines.join("\n"));
    }
    if ui.small_button("Clear").clicked() {
        state().lines.clear();
    }
}

/// Draw the compact activity feed in the rectangle allocated below the preview.
pub fn embedded(ui: &mut egui::Ui) {
    let rect = ui.max_rect();
    ui.painter().rect_filled(rect, 6.0, theme::PANEL.gamma_multiply(0.96));
    ui.painter().rect_stroke(rect, 6.0, egui::Stroke::new(1.0, theme::LINE), egui::StrokeKind::Inside);
    let expanded = EMBEDDED_OPEN.load(Ordering::Relaxed);
    let inner = rect.shrink2(Vec2::new(10.0, 2.0));
    let header = Rect::from_min_size(inner.min, Vec2::new(inner.width(), CLOSED_HEIGHT - 4.0));
    ui.scope_builder(UiBuilder::new().max_rect(header), |ui| {
        ui.horizontal_centered(|ui| {
            if ui.small_button(if expanded { "▼" } else { "▶" }).clicked() {
                EMBEDDED_OPEN.store(!expanded, Ordering::Relaxed);
            }
            ui.label(RichText::new("Activity").strong());
            ui.label(RichText::new(headline()).color(theme::YELLOW).size(11.5));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), buttons);
        });
    });
    // The clock and the graphs move by themselves.
    let busy = state().now.0 != "Idle";
    if expanded || busy {
        ui.ctx().request_repaint_after(Duration::from_millis(if busy { 250 } else { 1000 }));
    }
    let content = Rect::from_min_max(Pos2::new(inner.left(), header.bottom() + 3.0), inner.max);
    if expanded && content.height() > 4.0 {
        ui.scope_builder(UiBuilder::new().max_rect(content), body);
    }
}

/// Show the detailed, floating activity window when requested with F12.
pub fn show(ctx: &egui::Context) {
    if !is_open() {
        return;
    }
    ctx.request_repaint_after(Duration::from_millis(250));
    let mut open = true;
    egui::Window::new("Activity").open(&mut open).default_size([680.0, 420.0]).show(ctx, |ui| {
        ui.horizontal(|ui| {
            ui.label(RichText::new(headline()).color(theme::YELLOW));
            buttons(ui);
        });
        body(ui);
    });
    if !open {
        toggle();
    }
}
