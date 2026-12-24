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
    library("artmancer_flash", "7d49e6c7e2f8896c47f586706e67e1fb215529dc", &["kernels/flash.cu", "kernels/unpack.cu", "kernels/conv.cu", "kernels/fused.cu"], &flash, msvc);
    // The CUTLASS that Comfy Kitchen, where the product comes from, is made with.
    // Without the second one, Microsoft's compiler says that it is from 1997, and CUDA's
    // headers leave out what CUTLASS needs.
    let strict: &[&str] = if msvc { &["-Xcompiler", "/Zc:preprocessor", "-Xcompiler", "/Zc:__cplusplus"] } else { &[] };
    library("artmancer_int8", "d4b4b494c3c51bf6507e7ab09fbafd1e9fa94f39", &["kernels/int8.cu"], strict, msvc);
    println!("cargo:rustc-link-lib=dylib=cudart");
    if !msvc {
        println!("cargo:rustc-link-lib=dylib=stdc++");
    }
}

#[cfg(feature = "cuda")]
fn library(name: &str, cutlass: &str, sources: &[&str], more: &[&str], msvc: bool) {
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
