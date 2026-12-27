//! What the app is doing right now, how long each part takes, and how busy the
//! graphics card is. The activity feed is embedded below the generation preview;
//! F12 or the top-bar button also opens the larger floating window.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{LazyLock, Mutex, Once};
use std::time::{Duration, Instant};

use eframe::egui::{self, FontId, RichText, UiBuilder};

use crate::theme;

const KEPT: usize = 2000;
const EMBEDDED_OPEN_HEIGHT: f32 = 184.0;
const EMBEDDED_CLOSED_HEIGHT: f32 = 34.0;

struct State {
    lines: Vec<String>,
    /// What happens now, and since when.
    now: (String, Instant),
    gpu: String,
}

static START: LazyLock<Instant> = LazyLock::new(Instant::now);
static STATE: LazyLock<Mutex<State>> = LazyLock::new(|| {
    Mutex::new(State {
        lines: Vec::new(),
        now: ("Idle".into(), Instant::now()),
        gpu: "Asking the graphics card…".into(),
    })
});
static OPEN: AtomicBool = AtomicBool::new(false);
static EMBEDDED_OPEN: AtomicBool = AtomicBool::new(true);
static WATCH: Once = Once::new();

fn state() -> std::sync::MutexGuard<'static, State> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

fn ensure_gpu_watch() {
    WATCH.call_once(|| {
        std::thread::spawn(|| loop {
            let gpu = ask_gpu().unwrap_or_else(|| "No answer from nvidia-smi".into());
            state().gpu = gpu;
            std::thread::sleep(Duration::from_secs(1));
        });
    });
}

fn snapshot() -> (Vec<String>, String, f32, String) {
    let s = state();
    (
        s.lines.clone(),
        s.now.0.clone(),
        s.now.1.elapsed().as_secs_f32(),
        s.gpu.clone(),
    )
}

pub fn push(line: &str) {
    let at = START.elapsed().as_secs_f32();
    let mut s = state();
    s.lines
        .push(format!("{at:8.1} s  {}", line.trim_start_matches('\n')));
    let over = s.lines.len().saturating_sub(KEPT);
    s.lines.drain(..over);
}

/// Call it every frame: it notes each change, and how long the last part takes.
pub fn stage(name: String) {
    let (before, took) = {
        let mut s = state();
        if s.now.0 == name {
            return;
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

/// Height reserved below the preview for the embedded activity feed.
pub fn embedded_height() -> f32 {
    if EMBEDDED_OPEN.load(Ordering::Relaxed) {
        EMBEDDED_OPEN_HEIGHT
    } else {
        EMBEDDED_CLOSED_HEIGHT
    }
}

/// Draw the compact activity feed in the rectangle allocated below the preview.
pub fn embedded(ui: &mut egui::Ui) {
    ensure_gpu_watch();
    let rect = ui.max_rect();
    ui.painter()
        .rect_filled(rect, 6.0, theme::PANEL.gamma_multiply(0.96));
    ui.painter().rect_stroke(
        rect,
        6.0,
        egui::Stroke::new(1.0, theme::LINE),
        egui::StrokeKind::Inside,
    );

    let (lines, now, since, gpu) = snapshot();
    let expanded = EMBEDDED_OPEN.load(Ordering::Relaxed);
    let inner = rect.shrink2(egui::vec2(10.0, 2.0));
    let header = egui::Rect::from_min_size(
        inner.min,
        egui::vec2(inner.width(), EMBEDDED_CLOSED_HEIGHT - 4.0),
    );
    ui.scope_builder(UiBuilder::new().max_rect(header), |ui| {
        ui.horizontal_centered(|ui| {
            let arrow = if expanded { "▼" } else { "▶" };
            if ui.small_button(arrow).clicked() {
                EMBEDDED_OPEN.store(!expanded, Ordering::Relaxed);
            }
            ui.label(RichText::new("Activity").strong());
            ui.label(theme::muted(format!("{} events", lines.len())).size(11.5));
            ui.separator();
            ui.label(
                RichText::new(if now == "Idle" {
                    now
                } else {
                    format!("{now}  ({since:.0} s)")
                })
                .color(theme::YELLOW)
                .size(11.5),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.small_button("Copy").clicked() {
                    ui.ctx().copy_text(lines.join("\n"));
                }
                if ui.small_button("Clear").clicked() {
                    state().lines.clear();
                }
            });
        });
    });

    if !expanded {
        return;
    }

    let content_top = header.bottom() + 3.0;
    let content = egui::Rect::from_min_max(
        egui::pos2(inner.left(), content_top),
        egui::pos2(inner.right(), inner.bottom()),
    );
    if content.height() <= 4.0 {
        return;
    }
    ui.scope_builder(UiBuilder::new().max_rect(content), |ui| {
        ui.horizontal(|ui| {
            ui.label(RichText::new(gpu).size(11.0).color(theme::TEXT));
        });
        ui.separator();
        let row_height = ui.text_style_height(&egui::TextStyle::Monospace);
        egui::ScrollArea::vertical()
            .auto_shrink([false, false])
            .stick_to_bottom(true)
            .show_rows(ui, row_height, lines.len(), |ui, visible| {
                for line in &lines[visible] {
                    ui.add(
                        egui::Label::new(
                            RichText::new(line).font(FontId::monospace(11.5)),
                        )
                        .truncate(),
                    );
                }
            });
    });
}

fn ask_gpu() -> Option<String> {
    let mut command = std::process::Command::new("nvidia-smi");
    command.args([
        "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
        "--format=csv,noheader,nounits",
    ]);
    // No console window flashing up.
    #[cfg(windows)]
    std::os::windows::process::CommandExt::creation_flags(&mut command, 0x0800_0000);
    let out = command.output().ok().filter(|o| o.status.success())?;
    let text = String::from_utf8_lossy(&out.stdout);
    let v: Vec<&str> = text.lines().next()?.split(',').map(str::trim).collect();
    let [busy, used, total, heat, power] = v[..] else {
        return None;
    };
    Some(format!(
        "GPU {busy}%   memory {used} / {total} MB   {heat} °C   {power} W"
    ))
}

/// Show the detailed, floating activity window when requested with F12.
pub fn show(ctx: &egui::Context) {
    if !is_open() {
        return;
    }
    ensure_gpu_watch();
    ctx.request_repaint_after(Duration::from_millis(500));
    let mut open = true;
    egui::Window::new("Activity")
        .open(&mut open)
        .default_size([620.0, 320.0])
        .show(ctx, |ui| {
            let (lines, now, since, gpu) = snapshot();
            ui.label(
                RichText::new(if now == "Idle" {
                    now
                } else {
                    format!("{now}  ({since:.0} s)")
                })
                .color(theme::YELLOW),
            );
            ui.label(gpu);
            if ui.button("Copy log").clicked() {
                ui.ctx().copy_text(lines.join("\n"));
            }
            ui.separator();
            let row = ui.text_style_height(&egui::TextStyle::Monospace);
            egui::ScrollArea::both()
                .auto_shrink(false)
                .stick_to_bottom(true)
                .show_rows(ui, row, lines.len(), |ui, seen| {
                    for line in &lines[seen] {
                        ui.add(
                            egui::Label::new(
                                RichText::new(line).font(FontId::monospace(12.0)),
                            )
                            .extend(),
                        );
                    }
                });
        });
    if !open {
        toggle();
    }
}
