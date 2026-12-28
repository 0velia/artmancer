//! Type a prompt, press Generate, get a picture.
#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

mod activity;
mod app;
mod batch;
mod costume;
mod credits;
mod downloads;
mod frame;
mod finder;
mod gallery;
mod gambit;
mod glass;
mod icons;
mod info;
mod list_panel;
mod lists;
mod mask;
mod models;
mod painter;
mod person;
#[cfg(feature = "vulkan")]
mod sd_ffi;
mod quips;
mod refmod_panel;
mod refmods;
mod sizes;
mod store;
mod studio;
mod styles;
mod tasks;
mod theme;
mod update;
mod viewer;
mod words;
mod worker;

/// Also in the window title, the log and the names of files.
pub const NAME: &str = "Artmancer";

fn main() -> eframe::Result {
    let _ = krea2::laps::LIVE.set(activity::push);
    let _ = krea2::laps::PROGRESS.set(activity::progress);
    if std::env::args().any(|a| a == "--check") {
        return check();
    }
    // As the user left it, or tall enough for most of what the sidebar can hold.
    #[allow(unused_mut)]
    let mut size = store::Settings::load().window.unwrap_or([1360.0, 1000.0]);
    // `APP_SIZE=900x700`, for looking at the design.
    #[cfg(debug_assertions)]
    if let Some((w, h)) = std::env::var("APP_SIZE").ok().as_deref().and_then(|s| s.split_once('x')) {
        size = [w.parse().expect("a number"), h.parse().expect("a number")];
    }
    let options = || eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default()
            .with_title(format!("{NAME} {}", store::VERSION))
            .with_icon(eframe::icon_data::from_png_bytes(include_bytes!("../assets/logo.png")).expect("our own file"))
            .with_decorations(!frame::OWN)
            .with_inner_size(size)
            .with_min_inner_size([900.0, 700.0]),
        centered: true,
        ..Default::default()
    };
    if glass::can() && !store::Settings::load().solid {
        let mut options = options();
        glass::prepare(&mut options);
        match eframe::run_native(NAME, options, Box::new(|cc| Ok(Box::new(app::App::new(cc, glass::ask(cc)))))) {
            Ok(()) => return Ok(()),
            Err(e) => store::log(&format!("no glass on this computer: {e}")),
        }
    }
    eframe::run_native(NAME, options(), Box::new(|cc| Ok(Box::new(app::App::new(cc, false)))))
}

/// Says what the app sees on this computer, without opening its window.
fn check() -> eframe::Result {
    use std::io::Write;
    // Each line at once: a crash later on must not swallow the earlier ones.
    let say = |line: String| {
        let mut out = std::io::stdout();
        let _ = writeln!(out, "{line}").and_then(|()| out.flush());
    };
    say(format!("{NAME} {}", store::VERSION));
    say(format!("folder: {}", store::home().display()));
    let settings = store::Settings::load();
    say(format!("models: {:?}", models::look(&store::models(), &settings.folders, &mut store::known_models(), |_| true)));
    let status = worker::probe_backend_status(settings.backend);
    match (status.active, status.device_label, status.error) {
        (Some(kind), Some(device), _) => {
            let name = worker::backend_capabilities(kind).name;
            say(format!("backend: {name} ({device})"));
            if kind == worker::BackendKind::Cuda {
                if let Ok(d) = krea2::gpu::open() {
                    say(format!("GPU: ready, {:?} bytes free and whole", krea2::gpu::memory(&d)));
                }
            } else {
                say(format!("GPU: {device}"));
            }
            if kind == worker::BackendKind::Vulkan {
                say(format!(
                    "attention mode: {} ({})",
                    settings.attention_mode.label(),
                    settings.attention_mode.native_attn_type()
                ));
            }
        }
        (_, _, Some(err)) => say(format!("GPU: {err}")),
        _ => say("GPU: unavailable".to_string()),
    }
    #[cfg(all(windows, feature = "cuda"))]
    for library in krea2::gpu::libraries() {
        say(library);
    }
    Ok(())
}

/// Windows asks here when one of NVIDIA's libraries (see build.rs) is not on the
/// PATH. The compressed-weight code from candle calls one of them before `main`
/// runs, which would end the program on a computer without it.
#[cfg(all(windows, feature = "cuda"))]
mod missing_library {
    use std::ffi::{c_char, c_void, CStr};

    #[repr(C)]
    pub struct Info {
        size: u32,
        descriptor: *const c_void,
        slot: *const c_void,
        dll: *const c_char,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetModuleHandleW(name: *const u16) -> *mut c_void;
    }

    const NO_LIBRARY: u32 = 3;
    const NO_FUNCTION: u32 = 4;

    /// Stands in for every function of a library that is not there. Nothing asks
    /// for a result: `krea2::gpu::open` refuses the GPU before any real work.
    extern "system" fn nothing() -> usize {
        0
    }

    unsafe extern "system" fn hook(what: u32, info: *const Info) -> *const c_void {
        match what {
            NO_LIBRARY => {
                // Safety: Windows passes a filled structure with a zero-terminated name.
                let dll = unsafe { CStr::from_ptr((*info).dll) }.to_string_lossy();
                // This program itself has none of the functions, so each of them comes back below.
                krea2::gpu::library(&dll).unwrap_or_else(|| unsafe { GetModuleHandleW(std::ptr::null()) }.cast_const())
            }
            NO_FUNCTION => nothing as *const c_void,
            _ => std::ptr::null(),
        }
    }

    #[no_mangle]
    #[used]
    #[allow(non_upper_case_globals)]
    pub static __pfnDliFailureHook2: unsafe extern "system" fn(u32, *const Info) -> *const c_void = hook;
}
