//! NVIDIA RTX Video Super Resolution, through NVIDIA's Video Effects (VFX) SDK.
//!
//! The SDK is not shipped with the app. Settings downloads the `nvidia-vfx` wheel from
//! NVIDIA's Python index, and [`install_wheel`] unpacks the few libraries the effect needs
//! into the app's `models/nvidia_vfx` folder. The effect is NVIDIA's own, and works only on
//! RTX graphics cards. The calls here follow NVIDIA's public `nvVideoEffects.h` and
//! `nvCVImage.h`; nothing comes from ComfyUI.

use std::path::Path;

/// The folder inside the app's `models` folder that holds the downloaded runtime.
pub const DIR: &str = "nvidia_vfx";

/// The libraries the effect needs, out of NVIDIA's wheel, in the order they are loaded.
/// The rest of the wheel (frame generation, HDR, NPP) is not needed to upscale.
pub const DLLS: [&str; 6] = [
    "cudart64_12.dll",
    "NVCVImage.dll",
    "nvngxruntime.dll",
    "NVVideoEffects.dll",
    "nvVFXVideoSuperRes.dll",
    "nvngx_vsr.dll",
];

/// Whether the runtime is in `dir`: every library the effect needs.
pub fn installed(dir: &Path) -> bool {
    DLLS.iter().all(|dll| dir.join(dll).is_file())
}

/// Unpacks the libraries and the licence papers they came with from NVIDIA's `nvidia-vfx`
/// wheel into `dir`. The wheel stays where it is.
pub fn install_wheel(wheel: &Path, dir: &Path) -> Result<(), String> {
    let file = std::fs::File::open(wheel).map_err(|e| format!("{}: {e}", wheel.display()))?;
    let mut zip = zip::ZipArchive::new(file).map_err(|e| format!("{}: {e}", wheel.display()))?;
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    for dll in DLLS {
        let name = format!("nvvfx/libs/{dll}");
        let mut entry = zip.by_name(&name).map_err(|_| format!("{name} is not in {}", wheel.display()))?;
        let part = dir.join(format!("{dll}.part"));
        let mut out = std::fs::File::create(&part).map_err(|e| format!("{}: {e}", part.display()))?;
        std::io::copy(&mut entry, &mut out).map_err(|e| format!("{}: {e}", part.display()))?;
        drop(out);
        let to = dir.join(dll);
        std::fs::rename(&part, &to).map_err(|e| format!("{}: {e}", to.display()))?;
    }
    // The licence papers that came with the wheel, beside the libraries for whoever looks.
    for i in 0..zip.len() {
        let Ok(mut entry) = zip.by_index(i) else { continue };
        let Ok(name) = entry.name() else { continue };
        let Some((_, rest)) = name.as_ref().split_once("/licenses/") else { continue };
        if rest.is_empty() || rest.split(['/', '\\']).any(|c| c.is_empty() || c == "." || c == ".." || c.contains(':')) {
            continue;
        }
        let to = dir.join("licences").join(rest);
        if let Some(parent) = to.parent() {
            std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
        }
        if let Ok(mut out) = std::fs::File::create(&to) {
            let _ = std::io::copy(&mut entry, &mut out);
        }
    }
    Ok(())
}

/// The quality levels of Video Super Resolution: faster to better. The same numbers as
/// NVIDIA's `NVVFX_QUALITY_LEVEL` selector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Quality {
    Bicubic = 0,
    Low = 1,
    Medium = 2,
    High = 3,
    Ultra = 4,
}

#[cfg(windows)]
mod native {
    use std::ffi::{c_void, CString};
    use std::os::windows::ffi::OsStrExt;
    use std::path::Path;

    use super::{Quality, DLLS};

    type Status = i32;
    type Handle = *mut c_void;

    /// `NvCVImage` from `nvCVImage.h`, in the same order as the C structure.
    #[repr(C)]
    struct Image {
        width: u32,
        height: u32,
        pitch: i32,
        pixel_format: i32,
        component_type: i32,
        pixel_bytes: u8,
        component_bytes: u8,
        num_components: u8,
        planar: u8,
        gpu_mem: u8,
        colorspace: u8,
        reserved: [u8; 2],
        pixels: *mut c_void,
        delete_ptr: *mut c_void,
        delete_proc: Option<unsafe extern "C" fn(*mut c_void)>,
        buffer_bytes: u64,
    }

    impl Image {
        fn empty() -> Self {
            // All zeroes is what the C++ default constructor leaves in it.
            unsafe { std::mem::zeroed() }
        }
    }

    const NVCV_RGBA: i32 = 6;
    const NVCV_U8: i32 = 1;
    const NVCV_CHUNKY: u32 = 0;
    const NVCV_CPU: u32 = 0;
    const NVCV_CUDA: u32 = 1;

    // LoadLibraryExW: find the dependencies of a library in the folder it came from.
    const LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR: u32 = 0x0000_0100;
    const LOAD_LIBRARY_SEARCH_DEFAULT_DIRS: u32 = 0x0000_1000;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryExW(name: *const u16, file: *mut c_void, flags: u32) -> *mut c_void;
        fn GetModuleHandleW(name: *const u16) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, name: *const u8) -> *mut c_void;
        fn FreeLibrary(module: *mut c_void) -> i32;
    }

    type Create = unsafe extern "C" fn(*const u8, *mut Handle) -> Status;
    type Destroy = unsafe extern "C" fn(Handle);
    type SetU32 = unsafe extern "C" fn(Handle, *const u8, u32) -> Status;
    type SetF32 = unsafe extern "C" fn(Handle, *const u8, f32) -> Status;
    type SetImage = unsafe extern "C" fn(Handle, *const u8, *mut Image) -> Status;
    type SetStream = unsafe extern "C" fn(Handle, *const u8, *mut c_void) -> Status;
    type Load = unsafe extern "C" fn(Handle) -> Status;
    type Run = unsafe extern "C" fn(Handle, i32) -> Status;
    type StreamCreate = unsafe extern "C" fn(*mut *mut c_void) -> Status;
    type StreamDestroy = unsafe extern "C" fn(*mut c_void) -> Status;
    type Sync = unsafe extern "C" fn(*mut c_void) -> i32;
    type Alloc = unsafe extern "C" fn(*mut Image, u32, u32, i32, i32, u32, u32, u32) -> Status;
    type Dealloc = unsafe extern "C" fn(*mut Image);
    type Init = unsafe extern "C" fn(*mut Image, u32, u32, i32, *mut c_void, i32, i32, u32, u32) -> Status;
    type Transfer = unsafe extern "C" fn(*const Image, *mut Image, f32, *mut c_void, *mut Image) -> Status;

    struct Api {
        create: Create,
        destroy: Destroy,
        set_u32: SetU32,
        set_f32: SetF32,
        set_image: SetImage,
        set_stream: SetStream,
        load: Load,
        run: Run,
        stream_create: StreamCreate,
        stream_destroy: StreamDestroy,
        sync: Sync,
        alloc: Alloc,
        dealloc: Dealloc,
        init: Init,
        transfer: Transfer,
    }

    /// The loaded NVIDIA libraries and the functions taken from them. Unloading happens
    /// when this is dropped, after every effect made from it is gone. A library that was
    /// already in the program is not unloaded.
    struct Runtime {
        modules: Vec<(*mut c_void, bool)>,
        api: Api,
    }

    impl Drop for Runtime {
        fn drop(&mut self) {
            for &(module, owned) in self.modules.iter().rev() {
                if owned {
                    unsafe {
                        FreeLibrary(module);
                    }
                }
            }
        }
    }

    unsafe fn symbol<T: Copy>(module: *mut c_void, name: &str) -> Result<T, String> {
        let c = CString::new(name).expect("a name without zeroes");
        let address = GetProcAddress(module, c.as_ptr() as *const u8);
        if address.is_null() {
            return Err(format!("{name} was not found in NVIDIA's VFX libraries"));
        }
        debug_assert_eq!(std::mem::size_of::<T>(), std::mem::size_of::<*mut c_void>());
        Ok(std::mem::transmute_copy(&address))
    }

    impl Runtime {
        fn open(dir: &Path) -> Result<Self, String> {
            if !super::installed(dir) {
                return Err(format!("The RTX Video Super Resolution files are not in {}", dir.display()));
            }
            let mut modules: Vec<(*mut c_void, bool)> = Vec::with_capacity(DLLS.len());
            for dll in DLLS {
                // A program that already runs CUDA (the app's own CUDA build) has this one.
                // Two copies of the CUDA runtime in one program do not share streams or
                // contexts, so the one that is here is used for everything.
                let base: Vec<u16> = dll.encode_utf16().chain(std::iter::once(0)).collect();
                let here = unsafe { GetModuleHandleW(base.as_ptr()) };
                if !here.is_null() && dll.starts_with("cudart") {
                    modules.push((here, false));
                    continue;
                }
                let path = dir.join(dll);
                let wide: Vec<u16> = path.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
                let flags = LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS;
                let module = unsafe { LoadLibraryExW(wide.as_ptr(), std::ptr::null_mut(), flags) };
                if module.is_null() {
                    return Err(format!("{} could not be loaded ({})", path.display(), std::io::Error::last_os_error()));
                }
                modules.push((module, true));
            }
            let module = |dll: &str| -> Result<*mut c_void, String> {
                DLLS.iter().position(|d| *d == dll).map(|i| modules[i].0).ok_or_else(|| format!("{dll} is not loaded"))
            };
            let (vfx, image, cudart) = (module("NVVideoEffects.dll")?, module("NVCVImage.dll")?, module("cudart64_12.dll")?);
            unsafe {
                Ok(Self {
                    modules,
                    api: Api {
                        create: symbol(vfx, "NvVFX_CreateEffect")?,
                        destroy: symbol(vfx, "NvVFX_DestroyEffect")?,
                        set_u32: symbol(vfx, "NvVFX_SetU32")?,
                        set_f32: symbol(vfx, "NvVFX_SetF32")?,
                        set_image: symbol(vfx, "NvVFX_SetImage")?,
                        set_stream: symbol(vfx, "NvVFX_SetCudaStream")?,
                        load: symbol(vfx, "NvVFX_Load")?,
                        run: symbol(vfx, "NvVFX_Run")?,
                        stream_create: symbol(vfx, "NvVFX_CudaStreamCreate")?,
                        stream_destroy: symbol(vfx, "NvVFX_CudaStreamDestroy")?,
                        sync: symbol(cudart, "cudaStreamSynchronize")?,
                        alloc: symbol(image, "NvCVImage_Alloc")?,
                        dealloc: symbol(image, "NvCVImage_Dealloc")?,
                        init: symbol(image, "NvCVImage_Init")?,
                        transfer: symbol(image, "NvCVImage_Transfer")?,
                    },
                })
            }
        }
    }

    fn status_name(status: Status) -> &'static str {
        match status {
            -1 => "an unspecified error",
            -2 => "not implemented",
            -3 => "not enough memory",
            -4 => "invalid effect",
            -5 => "invalid selector",
            -6 => "no image buffer",
            -7 => "invalid parameter",
            -8 => "parameters do not match",
            -9 => "pixel format not accommodated",
            -10 => "model could not be loaded",
            -11 => "library could not be loaded",
            -12 => "effect not initialized",
            -16 => "resolution not supported",
            -17 => "graphics card not supported",
            -19 => "graphics driver not supported",
            _ => "error",
        }
    }

    fn check(what: &str, status: Status) -> Result<(), String> {
        if status == 0 {
            Ok(())
        } else {
            Err(format!("NVIDIA's {what} failed: {} (code {status})", status_name(status)))
        }
    }

    /// One frame at a time through NVIDIA's Video Super Resolution, from `width` x `height`
    /// to `out_width` x `out_height`. Made for one clip at a time on one thread.
    pub struct Vsr {
        rt: Runtime,
        handle: Handle,
        stream: *mut c_void,
        // Boxed: the effect keeps a pointer to these descriptors, so they must stay put
        // when the `Vsr` itself is moved.
        in_cpu: Box<Image>,
        out_cpu: Box<Image>,
        in_gpu: Box<Image>,
        out_gpu: Box<Image>,
        tmp: Box<Image>,
        rgba_in: Vec<u8>,
        rgba_out: Vec<u8>,
        rgb_out: Vec<u8>,
        width: usize,
        height: usize,
        out_width: usize,
        out_height: usize,
    }

    impl Vsr {
        /// Loads the effect and NVIDIA's model into the graphics card. The first one takes a
        /// few seconds while NVIDIA builds its engine.
        pub fn new(dir: &Path, width: usize, height: usize, out_width: usize, out_height: usize, quality: Quality) -> Result<Self, String> {
            if width == 0 || height == 0 || !width.is_multiple_of(2) || !height.is_multiple_of(2) {
                return Err(format!("The RTX upscaler needs even sides, not {width} x {height}"));
            }
            if out_width < width || out_height < height || out_width > width * 4 || out_height > height * 4 {
                return Err(format!("The RTX upscaler makes a clip 2 to 4 times as large, not {out_width} x {out_height} from {width} x {height}"));
            }
            let rt = Runtime::open(dir)?;
            let (w, h, ow, oh) = (width as u32, height as u32, out_width as u32, out_height as u32);
            let mut vsr = Self {
                rt,
                handle: std::ptr::null_mut(),
                stream: std::ptr::null_mut(),
                in_cpu: Box::new(Image::empty()),
                out_cpu: Box::new(Image::empty()),
                in_gpu: Box::new(Image::empty()),
                out_gpu: Box::new(Image::empty()),
                tmp: Box::new(Image::empty()),
                rgba_in: vec![0; width * height * 4],
                rgba_out: vec![0; out_width * out_height * 4],
                rgb_out: vec![0; out_width * out_height * 3],
                width,
                height,
                out_width,
                out_height,
            };
            let api = &vsr.rt.api;
            let mut handle = std::ptr::null_mut();
            check("effect", unsafe { (api.create)(c"VideoSuperRes".as_ptr() as *const u8, &mut handle) })?;
            vsr.handle = handle;
            check("quality level", unsafe { (api.set_u32)(handle, c"QualityLevel".as_ptr() as *const u8, quality as u32) })?;
            check("strength", unsafe { (api.set_f32)(handle, c"Strength".as_ptr() as *const u8, 1.0) })?;
            let mut stream = std::ptr::null_mut();
            check("CUDA stream", unsafe { (api.stream_create)(&mut stream) })?;
            vsr.stream = stream;
            check("CUDA stream", unsafe { (api.set_stream)(handle, c"CudaStream".as_ptr() as *const u8, stream) })?;
            for (image, iw, ih, gpu) in [
                (&mut *vsr.in_gpu, w, h, NVCV_CUDA),
                (&mut *vsr.out_gpu, ow, oh, NVCV_CUDA),
            ] {
                check("image memory", unsafe { (api.alloc)(image, iw, ih, NVCV_RGBA, NVCV_U8, NVCV_CHUNKY, gpu, 0) })?;
            }
            for (image, iw, ih, pixels, pitch) in [
                (&mut *vsr.in_cpu, w, h, vsr.rgba_in.as_mut_ptr() as *mut c_void, (w * 4) as i32),
                (&mut *vsr.out_cpu, ow, oh, vsr.rgba_out.as_mut_ptr() as *mut c_void, (ow * 4) as i32),
            ] {
                check("image", unsafe { (api.init)(image, iw, ih, pitch, pixels, NVCV_RGBA, NVCV_U8, NVCV_CHUNKY, NVCV_CPU) })?;
            }
            check("input image", unsafe { (api.set_image)(handle, c"SrcImage0".as_ptr() as *const u8, &mut *vsr.in_gpu) })?;
            check("output image", unsafe { (api.set_image)(handle, c"DstImage0".as_ptr() as *const u8, &mut *vsr.out_gpu) })?;
            check("model", unsafe { (api.load)(handle) })?;
            Ok(vsr)
        }

        /// Upscales one frame, RGB with 3 bytes a pixel, and returns the larger one in the
        /// same layout. The bytes returned are reused for the next frame.
        pub fn frame(&mut self, rgb: &[u8]) -> Result<&[u8], String> {
            if rgb.len() != self.width * self.height * 3 {
                return Err(format!("a frame of {} x {} is not {} bytes", self.width, self.height, rgb.len()));
            }
            for (px, src) in self.rgba_in.chunks_exact_mut(4).zip(rgb.chunks_exact(3)) {
                px[..3].copy_from_slice(src);
                px[3] = 255;
            }
            let api = &self.rt.api;
            let stream = self.stream;
            unsafe {
                check("transfer to the graphics card", (api.transfer)(&*self.in_cpu, &mut *self.in_gpu, 1.0, stream, &mut *self.tmp))?;
                check("Video Super Resolution", (api.run)(self.handle, 0))?;
                check("transfer from the graphics card", (api.transfer)(&*self.out_gpu, &mut *self.out_cpu, 1.0, stream, &mut *self.tmp))?;
                let code = (api.sync)(stream);
                if code != 0 {
                    return Err(format!("NVIDIA's upscaler could not finish (CUDA error {code})"));
                }
            }
            let (pitch, pixels) = (self.out_cpu.pitch.max(0) as usize, self.out_cpu.pixels as *const u8);
            if pixels.is_null() || pitch < self.out_width * 4 {
                return Err("NVIDIA's upscaler left its output empty".into());
            }
            let row_bytes = self.out_width * 4;
            for y in 0..self.out_height {
                // Safety: the output image is `out_height` rows of `pitch` bytes in GPU memory
                // copied to `rgba_out` by NVIDIA's transfer above, and the rows lie inside it.
                let row = unsafe { std::slice::from_raw_parts(pixels.add(y * pitch), row_bytes) };
                let to = &mut self.rgb_out[y * self.out_width * 3..(y + 1) * self.out_width * 3];
                for (dst, px) in to.chunks_exact_mut(3).zip(row.chunks_exact(4)) {
                    dst.copy_from_slice(&px[..3]);
                }
            }
            Ok(&self.rgb_out)
        }
    }

    impl Drop for Vsr {
        fn drop(&mut self) {
            let api = &self.rt.api;
            unsafe {
                if !self.handle.is_null() {
                    (api.destroy)(self.handle);
                }
                if !self.stream.is_null() {
                    (api.stream_destroy)(self.stream);
                }
                for image in [&mut *self.in_gpu, &mut *self.out_gpu, &mut *self.tmp] {
                    if !image.pixels.is_null() || !image.delete_ptr.is_null() {
                        (api.dealloc)(image);
                    }
                }
            }
        }
    }
}

#[cfg(not(windows))]
mod native {
    use std::path::Path;

    use super::Quality;

    /// RTX Video Super Resolution is only for Windows, and there is nothing to load elsewhere.
    pub struct Vsr;

    impl Vsr {
        pub fn new(_dir: &Path, _width: usize, _height: usize, _out_width: usize, _out_height: usize, _quality: Quality) -> Result<Self, String> {
            Err("RTX Video Super Resolution only works on Windows with an NVIDIA RTX graphics card".into())
        }

        pub fn frame(&mut self, _rgb: &[u8]) -> Result<&[u8], String> {
            Err("RTX Video Super Resolution only works on Windows with an NVIDIA RTX graphics card".into())
        }
    }
}

pub use native::Vsr;

/// The folder inside `models` where the runtime lives.
pub fn runtime_dir(models: &Path) -> std::path::PathBuf {
    models.join(DIR)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn install_unpacks_only_the_needed_files() {
        let dir = std::env::temp_dir().join(format!("nvvfx-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let wheel = dir.join("fake.whl");
        {
            let file = std::fs::File::create(&wheel).unwrap();
            let mut zip = zip::ZipWriter::new(file);
            let options = zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
            for dll in DLLS {
                zip.start_file(format!("nvvfx/libs/{dll}"), options).unwrap();
                std::io::Write::write_all(&mut zip, format!("library {dll}").as_bytes()).unwrap();
            }
            zip.start_file("nvvfx/libs/nppif64_12.dll", options).unwrap();
            std::io::Write::write_all(&mut zip, b"not needed").unwrap();
            zip.start_file("nvidia_vfx-0.2.1.0.dist-info/licenses/packaging/THIRD_PARTY.md", options).unwrap();
            std::io::Write::write_all(&mut zip, b"third party").unwrap();
            zip.finish().unwrap();
        }
        let out = dir.join("nvidia_vfx");
        assert!(!installed(&out));
        install_wheel(&wheel, &out).unwrap();
        assert!(installed(&out));
        for dll in DLLS {
            assert_eq!(std::fs::read_to_string(out.join(dll)).unwrap(), format!("library {dll}"));
        }
        assert!(!out.join("nppif64_12.dll").exists());
        assert_eq!(std::fs::read_to_string(out.join("licences/packaging/THIRD_PARTY.md")).unwrap(), "third party");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    #[ignore = "needs an RTX card and the downloaded runtime in models/nvidia_vfx"]
    fn upscales_a_frame_on_the_rtx_card() {
        let models = std::env::var_os("ARTMANCER_MODELS").map(std::path::PathBuf::from).unwrap_or_else(|| {
            std::path::PathBuf::from(r"E:\artmancer\target\release\models")
        });
        let dir = runtime_dir(&models);
        let (w, h) = (832usize, 480usize);
        let mut vsr = Vsr::new(&dir, w, h, w * 2, h * 2, Quality::Ultra).unwrap();
        // Something with edges and colour: a checker of gradients.
        let rgb: Vec<u8> = (0..w * h * 3).map(|i| (((i / 3) % w) * 255 / w) as u8).collect();
        let first = vsr.frame(&rgb).unwrap().to_vec();
        assert_eq!(first.len(), w * 2 * h * 2 * 3);
        let mut sum = 0u64;
        for &b in &first {
            sum += b as u64;
        }
        assert!(sum > 0, "the upscaled frame is blank");
        // Two runs of the same frame agree: the effect is deterministic.
        let second = vsr.frame(&rgb).unwrap().to_vec();
        assert_eq!(first, second);
    }
}
