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
    if windows && std::env::var_os("CARGO_FEATURE_VULKAN").is_some() {
        println!("cargo:rerun-if-env-changed=SD_CPP_BUILD_DIR");
        let build_dir = std::env::var_os("SD_CPP_BUILD_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| {
                std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                    .join("..")
                    .join("..")
                    .join("..")
                    .join("..")
                    .join("deps")
                    .join("stable-diffusion.cpp")
                    .join("build-vulkan")
            });
        let lib_path = build_dir.join("stable-diffusion.lib");
        let dll_path = build_dir.join("bin").join("stable-diffusion.dll");
        println!("cargo:rerun-if-changed={}", lib_path.display());
        println!("cargo:rerun-if-changed={}", dll_path.display());
        if !lib_path.exists() {
            panic!("stable-diffusion.lib not found at {} (set SD_CPP_BUILD_DIR)", lib_path.display());
        }
        println!("cargo:rustc-link-search=native={}", build_dir.display());
        println!("cargo:rustc-link-search=native={}", build_dir.join("bin").display());
        println!("cargo:rustc-link-lib=dylib=stable-diffusion");

        if dll_path.exists() {
            if let Ok(out_dir) = std::env::var("OUT_DIR") {
                let out_path = std::path::Path::new(&out_dir);
                let mut dst_dirs = vec![out_path.to_path_buf()];
                // OUT_DIR can be <target>/<profile>/build/<pkg>-<hash>/out or <target>/<profile>/build/<pkg>/<hash>/out
                for anc in out_path.ancestors().take(5) {
                    if anc.file_name().and_then(|n| n.to_str()).is_some_and(|n| n == "debug" || n == "release") {
                        dst_dirs.push(anc.to_path_buf());
                        dst_dirs.push(anc.join("deps"));
                        break;
                    }
                }
                for dst_dir in dst_dirs {
                    if dst_dir.exists() {
                        let dst = dst_dir.join("stable-diffusion.dll");
                        let needs_copy = match (std::fs::metadata(&dll_path), std::fs::metadata(&dst)) {
                            (Ok(src_m), Ok(dst_m)) => src_m.len() != dst_m.len(),
                            (Ok(_), Err(_)) => true,
                            _ => false,
                        };
                        if needs_copy {
                            let _ = std::fs::copy(&dll_path, &dst);
                        }
                    }
                }
            }
        }
    }
}
