//! The window as dark glass: Windows 11 blurs what is behind it, and the app paints its own
//! black over that, not quite solid. Whatever fills the screen stays solid.

use eframe::{egui, wgpu};

/// How much of what is behind stays hidden, on top of what Windows darkens.
pub const DARK: u8 = 110;
/// The blurred picture behind everything, of which less is seen then.
pub const PICTURE: u8 = 48;

/// Windows blurs behind a window since version 22H2 of Windows 11.
pub fn can() -> bool {
    #[cfg(windows)]
    {
        build().is_some_and(|b| b >= 22621)
    }
    #[cfg(not(windows))]
    // For looking at the design.
    {
        cfg!(debug_assertions) && std::env::var_os("APP_GLASS").is_some()
    }
}

#[cfg(windows)]
fn build() -> Option<u32> {
    use windows_sys::Wdk::System::SystemServices::RtlGetVersion;
    use windows_sys::Win32::System::SystemInformation::OSVERSIONINFOW;
    let mut v = OSVERSIONINFOW { dwOSVersionInfoSize: size_of::<OSVERSIONINFOW>() as u32, ..Default::default() };
    // SAFETY: the structure is ours and says how large it is.
    (unsafe { RtlGetVersion(&mut v) } == 0).then_some(v.dwBuildNumber)
}

/// Only DX12 can show a window that isn't solid, and only by way of DirectComposition.
pub fn prepare(options: &mut eframe::NativeOptions) {
    options.viewport = std::mem::take(&mut options.viewport).with_transparent(true);
    if let (true, eframe::egui_wgpu::WgpuSetup::CreateNew(setup)) = (cfg!(windows), &mut options.wgpu_options.wgpu_setup) {
        setup.instance_descriptor.backends = wgpu::Backends::DX12;
        setup.instance_descriptor.backend_options.dx12.presentation_system = wgpu::Dx12SwapchainKind::DxgiFromVisual;
    }
}

/// Asks Windows for the blur. False when it says no.
#[cfg(windows)]
pub fn ask(cc: &eframe::CreationContext<'_>) -> bool {
    use wgpu::rwh::{HasWindowHandle, RawWindowHandle};
    use windows_sys::Win32::Graphics::Dwm::{
        DwmExtendFrameIntoClientArea, DwmSetWindowAttribute, DWMSBT_TRANSIENTWINDOW, DWMWA_SYSTEMBACKDROP_TYPE, DWMWA_USE_IMMERSIVE_DARK_MODE,
    };
    use windows_sys::Win32::UI::Controls::MARGINS;
    let Ok(RawWindowHandle::Win32(window)) = cc.window_handle().map(|h| h.as_raw()) else { return false };
    let window = window.hwnd.get() as *mut std::ffi::c_void;
    let set = |what: i32, value: i32| {
        // SAFETY: both attributes are four bytes, and the window is there.
        unsafe { DwmSetWindowAttribute(window, what as u32, (&raw const value).cast(), size_of::<i32>() as u32) >= 0 }
    };
    let all = MARGINS { cxLeftWidth: -1, cxRightWidth: -1, cyTopHeight: -1, cyBottomHeight: -1 };
    // SAFETY: as above.
    let whole = unsafe { DwmExtendFrameIntoClientArea(window, &all) >= 0 };
    let (dark, blur) = (set(DWMWA_USE_IMMERSIVE_DARK_MODE, 1), set(DWMWA_SYSTEMBACKDROP_TYPE, DWMSBT_TRANSIENTWINDOW));
    crate::store::log(&format!("glass: whole window {whole}, dark {dark}, blur {blur}"));
    whole && blur
}

#[cfg(not(windows))]
pub fn ask(_: &eframe::CreationContext<'_>) -> bool {
    can()
}

/// Not when the window fills the screen: there is nothing behind it to look at.
pub fn shows(ctx: &egui::Context) -> bool {
    ctx.input(|i| i.viewport().fullscreen != Some(true) && i.viewport().maximized != Some(true))
}
