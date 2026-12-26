//! Compiles the kernels with NVIDIA's compiler. Follows candle-flash-attn, which
//! compiles 53 of them for every size and type.

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=kernels");
    #[cfg(feature = "cuda")]
    cuda();
}

#[cfg(feature = "cuda")]
fn cuda() {
    let msvc = std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc");
    let flash = ["-DFLASHATTENTION_DISABLE_ALIBI", "-DFLASHATTENTION_DISABLE_SOFTCAP", "-DFLASHATTENTION_DISABLE_LOCAL"];
    let blackwell = blackwell();
    let blackwell = blackwell.as_deref();
    library("artmancer_flash", "7d49e6c7e2f8896c47f586706e67e1fb215529dc", &["kernels/flash.cu", "kernels/unpack.cu", "kernels/conv.cu", "kernels/fused.cu"], &flash, msvc, blackwell);
    // The CUTLASS that Comfy Kitchen, where the product comes from, is made with.
    // Without the second one, Microsoft's compiler says that it is from 1997, and CUDA's
    // headers leave out what CUTLASS needs.
    let strict: &[&str] = if msvc { &["-Xcompiler", "/Zc:preprocessor", "-Xcompiler", "/Zc:__cplusplus"] } else { &[] };
    library("artmancer_int8", "d4b4b494c3c51bf6507e7ab09fbafd1e9fa94f39", &["kernels/int8.cu"], strict, msvc, blackwell);
    println!("cargo:rustc-link-lib=dylib=cudart");
    if !msvc {
        println!("cargo:rustc-link-lib=dylib=stdc++");
    }
}

/// A second `-gencode` for RTX 50 cards (Blackwell, sm_120), if the toolkit can make one.
///
/// By default the kernels are built for sm_80, which RTX 30 and 40 cards run, but
/// RTX 50 cards cannot load: each launch fails with NVIDIA's error 209, "no kernel
/// image is available for execution on the device". CUDA 12.8 is the first toolkit
/// that compiles for sm_120, so with it (or newer) the kernels are put into the same
/// library for both. Older toolkits build exactly as before.
#[cfg(feature = "cuda")]
fn blackwell() -> Option<String> {
    let toolkit = cudaforge::CudaToolkit::detect().ok()?;
    let mut version = toolkit.version.as_deref()?.split('.');
    let major: u32 = version.next()?.parse().ok()?;
    let minor: u32 = version.next()?.parse().ok()?;
    if (major, minor) < (12, 8) {
        return None;
    }
    // Nothing to add when cudaforge already builds for Blackwell, as it does on an RTX 50.
    if cudaforge::detect_compute_cap().ok()?.base() >= 120 {
        return None;
    }
    Some("-gencode=arch=compute_120a,code=sm_120a".to_string())
}

#[cfg(feature = "cuda")]
fn library(name: &str, cutlass: &str, sources: &[&str], more: &[&str], msvc: bool, blackwell: Option<&str>) {
    let out = std::path::PathBuf::from(std::env::var("OUT_DIR").expect("set by cargo")).join(name);
    std::fs::create_dir_all(&out).expect("the build folder should be writable");
    let mut builder = cudaforge::KernelBuilder::new()
        .source_files(sources.to_vec())
        .out_dir(&out)
        .with_cutlass(Some(cutlass))
        .arg("-std=c++17")
        .arg("-O3")
        .arg("-U__CUDA_NO_HALF_OPERATORS__")
        .arg("-U__CUDA_NO_HALF_CONVERSIONS__")
        .arg("-U__CUDA_NO_HALF2_OPERATORS__")
        .arg("-U__CUDA_NO_BFLOAT16_CONVERSIONS__")
        .arg("--expt-relaxed-constexpr")
        .arg("--expt-extended-lambda")
        .arg("--use_fast_math");
    if let Some(blackwell) = blackwell {
        builder = builder.arg(blackwell);
    }
    for arg in more {
        builder = builder.arg(arg);
    }
    builder = if msvc { builder.arg("-D_USE_MATH_DEFINES") } else { builder.arg("-Xcompiler").arg("-fPIC") };
    // The linker looks for the first name on Windows, and for the other elsewhere.
    let file = if msvc { format!("{name}.lib") } else { format!("lib{name}.a") };
    builder.build_lib(out.join(file)).expect("the kernels should compile");
    println!("cargo:rustc-link-search={}", out.display());
    println!("cargo:rustc-link-lib=static={name}");
}
