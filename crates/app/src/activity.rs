//! What the app is doing right now, how long each part takes, and how busy the
//! graphics card is. F12 or the button in the top bar opens it.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{LazyLock, Mutex, Once};
use std::time::{Duration, Instant};

use eframe::egui::{self, FontId};

use crate::theme;

const KEPT: usize = 2000;

struct State {
    lines: Vec<String>,
    /// What happens now, and since when.
    now: (String, Instant),
    gpu: String,
}

static START: LazyLock<Instant> = LazyLock::new(Instant::now);
static STATE: LazyLock<Mutex<State>> = LazyLock::new(|| Mutex::new(State { lines: Vec::new(), now: ("Idle".into(), Instant::now()), gpu: "Asking the graphics card…".into() }));
static OPEN: AtomicBool = AtomicBool::new(false);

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

/// Call it every frame: it notes each change, and how long the last part took.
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

fn ask_gpu() -> Option<String> {
    let mut command = std::process::Command::new("nvidia-smi");
    command.args(["--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw", "--format=csv,noheader,nounits"]);
    // No console window flashing up.
    #[cfg(windows)]
    std::os::windows::process::CommandExt::creation_flags(&mut command, 0x0800_0000);
    let out = command.output().ok().filter(|o| o.status.success())?;
    let text = String::from_utf8_lossy(&out.stdout);
    let v: Vec<&str> = text.lines().next()?.split(',').map(str::trim).collect();
    let [busy, used, total, heat, power] = v[..] else { return None };
    Some(format!("GPU {busy}%   memory {used} / {total} MB   {heat} °C   {power} W"))
}

pub fn show(ctx: &egui::Context) {
    if !is_open() {
        return;
    }
    static WATCH: Once = Once::new();
    WATCH.call_once(|| {
        std::thread::spawn(|| loop {
            if is_open() {
                let gpu = ask_gpu().unwrap_or_else(|| "No answer from nvidia-smi".into());
                state().gpu = gpu;
            }
            std::thread::sleep(Duration::from_secs(1));
        });
    });
    ctx.request_repaint_after(Duration::from_millis(500));
    let mut open = true;
    egui::Window::new("Activity").open(&mut open).default_size([620.0, 320.0]).show(ctx, |ui| {
        let (lines, now, since, gpu) = {
            let s = state();
            (s.lines.clone(), s.now.0.clone(), s.now.1.elapsed().as_secs_f32(), s.gpu.clone())
        };
        ui.label(egui::RichText::new(if now == "Idle" { now } else { format!("{now}  ({since:.0} s)") }).color(theme::YELLOW));
        ui.label(gpu);
        if ui.button("Copy log").clicked() {
            ui.ctx().copy_text(lines.join("\n"));
        }
        ui.separator();
        let row = ui.text_style_height(&egui::TextStyle::Monospace);
        egui::ScrollArea::both().auto_shrink(false).stick_to_bottom(true).show_rows(ui, row, lines.len(), |ui, seen| {
            for line in &lines[seen] {
                ui.add(egui::Label::new(egui::RichText::new(line).font(FontId::monospace(12.0))).extend());
            }
        });
    });
    if !open {
        toggle();
    }
}
