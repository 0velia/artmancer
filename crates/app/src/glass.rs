//! The window as dark glass: Windows 11 blurs what is behind it, and the app paints its own
//! black over that, not quite solid. Whatever fills the screen stays solid.

use eframe::{egui, wgpu};

/// How much of what is behind stays hidden, on top of `TINT`. White text must be readable
/// with a white window behind.
pub const DARK: u8 = 140;
/// The blurred picture behind everything, of which less is seen then.
pub const PICTURE: u8 = 48;

/// What Windows itself lays over the blur: how solid, then blue, green and red.
#[cfg(windows)]
const TINT: u32 = 0x5514_1414;

/// From Windows 11 on. Windows 10 could do it too, but windows with it drag behind the mouse.
pub fn can() -> bool {
    #[cfg(windows)]
    {
        build().is_some_and(|b| b >= 22000)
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
///
/// This is the older way, which has no documentation but which many programs use. The newer
/// one, `DWMWA_SYSTEMBACKDROP_TYPE`, turns solid grey as soon as another window has the
/// focus, and draws the title bar that we don't want.
#[cfg(windows)]
pub fn ask(cc: &eframe::CreationContext<'_>) -> bool {
    use std::ffi::c_void;
    use wgpu::rwh::{HasWindowHandle, RawWindowHandle};
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
    /// What goes behind the window: 4 is a blur with a tint.
    #[repr(C)]
    struct Accent {
        state: i32,
        flags: i32,
        colour: u32,
        animation: i32,
    }
    #[repr(C)]
    struct Attribute {
        what: u32,
        data: *mut c_void,
        size: usize,
    }
    const ACCENT: u32 = 19;
    type Any = unsafe extern "system" fn() -> isize;
    type Set = unsafe extern "system" fn(*mut c_void, *mut Attribute) -> i32;
    let Ok(RawWindowHandle::Win32(window)) = cc.window_handle().map(|h| h.as_raw()) else { return false };
    let mut accent = Accent { state: 4, flags: 0, colour: TINT, animation: 0 };
    let mut attribute = Attribute { what: ACCENT, data: (&raw mut accent).cast(), size: size_of::<Accent>() };
    // SAFETY: the function has had this shape since Windows 10, the window is there, and both
    // structures outlive the call.
    let blur = unsafe {
        let set = GetProcAddress(GetModuleHandleA(c"user32.dll".as_ptr().cast()), c"SetWindowCompositionAttribute".as_ptr().cast());
        set.is_some_and(|f| std::mem::transmute::<Any, Set>(f)(window.hwnd.get() as *mut c_void, &mut attribute) != 0)
    };
    crate::store::log(&format!("glass: blur {blur}"));
    blur
}

#[cfg(not(windows))]
pub fn ask(_: &eframe::CreationContext<'_>) -> bool {
    can()
}

/// Not when the window fills the screen: there is nothing behind it to look at.
pub fn shows(ctx: &egui::Context) -> bool {
    ctx.input(|i| i.viewport().fullscreen != Some(true) && i.viewport().maximized != Some(true))
}
