//! Finds the GPU, and says how much room it has.

use candle_core::{Device, Result};

/// The NVIDIA card, or why it cannot be used.
pub fn open() -> Result<Device> {
    if !cfg!(feature = "cuda") {
        candle_core::bail!("this version of the app was built without NVIDIA support")
    }
    #[cfg(all(windows, feature = "cuda"))]
    dll::load()?;
    let device = Device::new_cuda(0)?;
    // candle-kernels' fast quantized matmuls (fast_mmvq/fast_mmq) are statically compiled for
    // sm_80 only, and RTX 50 cards (sm_120) cannot run that code: the launches fail with no
    // kernel image and their output stays zero, so Q8 layers return zeros. Its older PTX
    // kernels are JIT-compiled by the driver for any card, so use those on newer cards.
    #[cfg(feature = "cuda")]
    if let Device::Cuda(cuda) = &device {
        if let Ok((major, _)) = cuda.cuda_stream().context().compute_capability() {
            if major > 8 {
                candle_core::quantized::cuda::set_force_dmmv(true);
            }
        }
    }
    Ok(device)
}

/// The name and the memory of the card, in bytes. Takes nothing of it, unlike `open`.
pub fn card() -> std::result::Result<(String, usize), String> {
    #[cfg(feature = "cuda")]
    {
        use candle_core::cuda_backend::cudarc::driver::{result::{device, init}, DriverError};
        #[cfg(windows)]
        dll::load().map_err(|e| e.to_string())?;
        let ask = || -> std::result::Result<(String, usize), DriverError> {
            init()?;
            let card = device::get(0)?;
            // Safety: the card was just found.
            Ok((device::get_name(card)?, unsafe { device::total_mem(card)? }))
        };
        ask().map_err(|e| format!("NVIDIA's driver found no card it can use ({e:?})"))
    }
    #[cfg(not(feature = "cuda"))]
    Err("this version of the app was built without NVIDIA support".into())
}

/// Free and whole memory in bytes, where the device can tell.
pub fn memory(device: &Device) -> Option<(usize, usize)> {
    match device {
        #[cfg(feature = "cuda")]
        Device::Cuda(d) => d.cuda_stream().context().mem_get_info().ok(),
        _ => None,
    }
}

/// Loads one of NVIDIA's libraries from wherever it is.
#[cfg(all(windows, feature = "cuda"))]
pub fn library(dll: &str) -> Option<*const std::ffi::c_void> {
    dll::find(dll).map(|l| l as *const _)
}

/// Which of NVIDIA's libraries are in use, for `--check`.
#[cfg(all(windows, feature = "cuda"))]
pub fn libraries() -> Vec<String> {
    dll::DLLS.iter().map(|d| dll::find(d).and_then(dll::place).unwrap_or_else(|| format!("{d}: not found"))).collect()
}

/// The app opens without NVIDIA's libraries (crates/app/build.rs), so make sure
/// they are there before the first call into them, which would end the program
/// otherwise. Looks beside the app, on the PATH and in the CUDA toolkit.
#[cfg(all(windows, feature = "cuda"))]
mod dll {
    use std::os::windows::ffi::OsStrExt;
    use std::path::{Path, PathBuf};

    #[link(name = "kernel32")]
    extern "system" {
        fn GetModuleFileNameW(module: *mut std::ffi::c_void, name: *mut u16, room: u32) -> u32;
        fn LoadLibraryExW(name: *const u16, file: *mut std::ffi::c_void, flags: u32) -> *mut std::ffi::c_void;
    }
    const LOAD_WITH_ALTERED_SEARCH_PATH: u32 = 8;

    /// Each one before the libraries that need it.
    /// Not nvrtc, which compiles for the GPU while a program runs: nothing here does.
    pub const DLLS: [&str; 5] = ["nvcuda.dll", "cudart64_12.dll", "curand64_10.dll", "cublasLt64_12.dll", "cublas64_12.dll"];

    fn open(dll: &Path) -> Option<*mut std::ffi::c_void> {
        let name: Vec<u16> = dll.as_os_str().encode_wide().chain([0]).collect();
        let flags = if dll.is_absolute() { LOAD_WITH_ALTERED_SEARCH_PATH } else { 0 };
        // Safety: a zero-terminated name; the library stays loaded for good.
        let library = unsafe { LoadLibraryExW(name.as_ptr(), std::ptr::null_mut(), flags) };
        (!library.is_null()).then_some(library)
    }

    fn toolkits() -> Vec<PathBuf> {
        let mut dirs: Vec<PathBuf> = std::env::var_os("CUDA_PATH").map(PathBuf::from).into_iter().collect();
        if let Some(p) = std::env::var_os("ProgramFiles") {
            let all = std::fs::read_dir(PathBuf::from(p).join("NVIDIA GPU Computing Toolkit").join("CUDA"));
            let mut found: Vec<PathBuf> = all.into_iter().flatten().flatten().map(|e| e.path()).collect();
            found.sort();
            dirs.extend(found.into_iter().rev());
        }
        dirs.into_iter().map(|d| d.join("bin")).collect()
    }

    pub fn find(dll: &str) -> Option<*mut std::ffi::c_void> {
        open(Path::new(dll)).or_else(|| toolkits().into_iter().map(|d| d.join(dll)).filter(|p| p.is_file()).find_map(|p| open(&p)))
    }

    /// The file that a library came from.
    pub fn place(library: *mut std::ffi::c_void) -> Option<String> {
        let mut name = [0u16; 1024];
        // Safety: a library that stays loaded, and a buffer with its true size.
        let length = unsafe { GetModuleFileNameW(library, name.as_mut_ptr(), name.len() as u32) } as usize;
        (length > 0).then(|| String::from_utf16_lossy(&name[..length]))
    }

    pub fn load() -> candle_core::Result<()> {
        for dll in DLLS {
            if find(dll).is_none() {
                candle_core::bail!("{dll} was not found (nvcuda.dll comes with NVIDIA's driver, the others belong beside the app: unzip all of its files into one folder)")
            }
        }
        Ok(())
    }
}
