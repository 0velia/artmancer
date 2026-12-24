//! Windows only: the program's icon, and starting without NVIDIA's libraries.

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    let windows = std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows");
    println!("cargo:rerun-if-changed=assets/logo.res");
    if windows {
        // Made by tools/logo.py.
        println!("cargo:rustc-link-arg-bins={}/assets/logo.res", env!("CARGO_MANIFEST_DIR"));
    }
    if windows && std::env::var_os("CARGO_FEATURE_CUDA").is_some() {
        // Look these up when they are first used, not when the program starts, so
        // it also opens without them (krea2::gpu checks before using the GPU).
        for dll in ["nvcuda", "cudart64_12", "cublas64_12", "cublasLt64_12", "curand64_10", "nvrtc64_120_0"] {
            println!("cargo:rustc-link-arg-bins=/DELAYLOAD:{dll}.dll");
        }
        println!("cargo:rustc-link-arg-bins=delayimp.lib");
        println!("cargo:rustc-link-arg-bins=/IGNORE:4199"); // a listed library that ended up unused
    }
}
