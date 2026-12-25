//! Minimal, safe Rust FFI wrapper around `stable-diffusion.h` (`stable-diffusion.cpp` @ `e41fd98b` + `ggml` @ `26f3353c` + K01/K03/K04/DGL).

#![allow(non_camel_case_types, dead_code)]

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::{Path, PathBuf};
use std::ptr::{self, NonNull};

use krea2::pipeline::{Files, Picture, Progress};
use seedvr2::upscale;

use crate::store::AttentionMode;

#[repr(C)]
pub struct sd_ctx_t {
    _private: [u8; 0],
}

#[repr(C)]
pub struct sd_result_t {
    _private: [u8; 0],
}

#[repr(C)]
pub struct sd_opt_t {
    _private: [u8; 0],
}

#[repr(C)]
pub struct sd_tensor_t {
    _private: [u8; 0],
}

#[repr(C)]
pub struct sd_dgl_ctx_t {
    _private: [u8; 0],
}

#[repr(C)]
pub struct sd_dgl_result_t {
    _private: [u8; 0],
}

pub type sd_dgl_input_kind_t = c_int;
pub const SD_DGL_INPUT_TENSOR: sd_dgl_input_kind_t = 0;
pub const SD_DGL_INPUT_STRING: sd_dgl_input_kind_t = 2;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct sd_dgl_input_bytes_t {
    pub data: *const c_void,
    pub size: usize,
}

#[repr(C)]
pub union sd_dgl_input_value_t {
    pub tensor: *const sd_tensor_t,
    pub bytes: sd_dgl_input_bytes_t,
    pub string: *const c_char,
}

#[repr(C)]
pub struct sd_dgl_input_t {
    pub name: *const c_char,
    pub kind: sd_dgl_input_kind_t,
    pub value: sd_dgl_input_value_t,
}

pub type sd_status_t = c_int;
pub const SD_STATUS_OK: sd_status_t = 0;
pub const SD_STATUS_CANCELLED: sd_status_t = 10;

pub type sd_tensor_type_t = i32;
pub const SD_TENSOR_U8: sd_tensor_type_t = 1;

pub type sd_result_kind_t = c_int;
pub const SD_RESULT_IMAGE: sd_result_kind_t = 1;

pub type sd_cancel_mode_t = c_int;
pub const SD_CANCEL_ALL: sd_cancel_mode_t = 0;
pub const SD_CANCEL_RESET: sd_cancel_mode_t = 2;

#[repr(C)]
pub struct sd_progress_frames_t {
    pub frame_count: c_int,
    pub frames: *const *const sd_tensor_t,
}

#[repr(C)]
pub struct sd_sampling_progress_t {
    pub sample_pass: c_int,
    pub step_seconds: f32,
    pub denoised: sd_progress_frames_t,
    pub noisy: sd_progress_frames_t,
}

#[repr(C)]
pub struct sd_loading_progress_t {
    pub bytes_processed: u64,
    pub elapsed_seconds: f32,
}

#[repr(C)]
pub struct sd_generation_progress_t {
    pub stage: *const c_char,
    pub detail: *const c_char,
    pub unit: *const c_char,
    pub completed: i64,
    pub total: i64,
    pub stage_data: *const c_void,
}

pub type sd_generation_progress_cb_t =
    Option<unsafe extern "C" fn(progress: *const sd_generation_progress_t, data: *mut c_void)>;

#[repr(C)]
pub struct sd_preview_options_t {
    pub mode: *const c_char,
    pub interval: c_int,
    pub denoised: bool,
    pub noisy: bool,
}

#[repr(C)]
pub struct sd_lora_t {
    pub is_high_noise: bool,
    pub multiplier: f32,
    pub path: *const c_char,
}

#[repr(C)]
pub struct sd_progress_options_t {
    pub console_progress: bool,
    pub preview: sd_preview_options_t,
}

unsafe extern "C" {
    fn sd_get_last_error() -> *const c_char;

    fn sd_ctx_opt_create() -> *mut sd_opt_t;
    fn sd_img_gen_opt_create() -> *mut sd_opt_t;
    fn sd_opt_free(params: *mut sd_opt_t);

    fn sd_opt_set_int(params: *mut sd_opt_t, key: *const c_char, value: i64) -> sd_status_t;
    fn sd_opt_set_float(params: *mut sd_opt_t, key: *const c_char, value: f64) -> sd_status_t;
    fn sd_opt_set_string(params: *mut sd_opt_t, key: *const c_char, value: *const c_char) -> sd_status_t;
    fn sd_opt_set_loras(params: *mut sd_opt_t, key: *const c_char, values: *const sd_lora_t, count: usize) -> sd_status_t;
    fn sd_opt_set_tensors(
        params: *mut sd_opt_t,
        key: *const c_char,
        tensors: *const *const sd_tensor_t,
        count: usize,
    ) -> sd_status_t;

    fn sd_ctx_create(params: *const sd_opt_t, ctx_out: *mut *mut sd_ctx_t) -> sd_status_t;
    fn sd_ctx_free(ctx: *mut sd_ctx_t);
    fn sd_ctx_preload_models(ctx: *mut sd_ctx_t) -> sd_status_t;
    fn sd_ctx_get_dgl_ctx(ctx: *mut sd_ctx_t) -> *mut sd_dgl_ctx_t;
    fn sd_dgl_ctx_unload_models(ctx: *mut sd_dgl_ctx_t) -> sd_status_t;
    fn sd_ctx_supports_image_generation(sd_ctx: *const sd_ctx_t) -> bool;

    fn sd_ctx_set_progress_callback(
        ctx: *mut sd_ctx_t,
        callback: sd_generation_progress_cb_t,
        userdata: *mut c_void,
        options: *const sd_progress_options_t,
    ) -> sd_status_t;

    fn sd_generate_image(
        ctx: *mut sd_ctx_t,
        params: *const sd_opt_t,
        result_out: *mut *mut sd_result_t,
    ) -> sd_status_t;
    fn sd_cancel_generation(sd_ctx: *mut sd_ctx_t, mode: sd_cancel_mode_t);

    fn sd_result_get_kind(result: *const sd_result_t) -> sd_result_kind_t;
    fn sd_result_get_image_count(result: *const sd_result_t) -> usize;
    fn sd_result_get_image(result: *const sd_result_t, index: usize) -> *const sd_tensor_t;
    fn sd_result_free(result: *mut sd_result_t);

    fn sd_tensor_create(
        t: sd_tensor_type_t,
        rank: usize,
        shape: *const i64,
        data: *const c_void,
        data_size: usize,
    ) -> *mut sd_tensor_t;
    fn sd_tensor_free(tensor: *mut sd_tensor_t);
    fn sd_tensor_type(tensor: *const sd_tensor_t) -> sd_tensor_type_t;
    fn sd_tensor_rank(tensor: *const sd_tensor_t) -> usize;
    fn sd_tensor_dim(tensor: *const sd_tensor_t, axis: usize) -> i64;
    fn sd_tensor_byte_size(tensor: *const sd_tensor_t) -> usize;
    fn sd_tensor_data(tensor: *const sd_tensor_t) -> *const c_void;

    fn sd_dgl_ctx_create() -> *mut sd_dgl_ctx_t;
    fn sd_dgl_ctx_free(ctx: *mut sd_dgl_ctx_t);
    fn sd_dgl_ctx_set_progress_callback(
        ctx: *mut sd_dgl_ctx_t,
        callback: sd_generation_progress_cb_t,
        userdata: *mut c_void,
        options: *const sd_progress_options_t,
    ) -> sd_status_t;
    fn sd_dgl_run(
        ctx: *mut sd_dgl_ctx_t,
        source: *const c_char,
        inputs: *const sd_dgl_input_t,
        input_count: usize,
        result_out: *mut *mut sd_dgl_result_t,
    ) -> sd_status_t;
    fn sd_dgl_ctx_cancel(ctx: *mut sd_dgl_ctx_t) -> sd_status_t;
    fn sd_dgl_error() -> *const c_char;
    fn sd_dgl_result_free(result: *mut sd_dgl_result_t);
    fn sd_dgl_result_tensor(result: *const sd_dgl_result_t, name: *const c_char) -> *const sd_tensor_t;

    fn sd_list_devices(buffer: *mut c_char, buffer_size: usize) -> usize;
    fn sd_device_memory(device: *const c_char, free_bytes: *mut usize, total_bytes: *mut usize) -> bool;
    fn sd_attn_type_supported(
        backend_name: *const c_char,
        attn_type: *const c_char,
        reason_buf: *mut c_char,
        reason_buf_size: usize,
    ) -> bool;
    fn sd_commit() -> *const c_char;
}

fn last_error_message(status: sd_status_t, context: &str) -> String {
    let ptr = unsafe { sd_get_last_error() };
    let detail = if ptr.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(ptr) }.to_string_lossy().trim().to_string()
    };
    if detail.is_empty() {
        format!("{context} (status {status})")
    } else {
        format!("{context}: {detail} (status {status})")
    }
}

fn check_status(status: sd_status_t, context: &str) -> Result<(), String> {
    if status == SD_STATUS_OK {
        Ok(())
    } else {
        Err(last_error_message(status, context))
    }
}

fn to_cstring(s: &str, label: &str) -> Result<CString, String> {
    CString::new(s).map_err(|_| format!("{label} contains an interior NUL byte"))
}

fn path_to_cstring(p: &Path, label: &str) -> Result<CString, String> {
    let s = p.to_str().ok_or_else(|| format!("{label} is not valid UTF-8: {}", p.display()))?;
    to_cstring(s, label)
}

struct SdOpt(NonNull<sd_opt_t>);

impl SdOpt {
    fn new_ctx() -> Result<Self, String> {
        NonNull::new(unsafe { sd_ctx_opt_create() })
            .map(Self)
            .ok_or_else(|| "sd_ctx_opt_create returned NULL".to_string())
    }

    fn new_img_gen() -> Result<Self, String> {
        NonNull::new(unsafe { sd_img_gen_opt_create() })
            .map(Self)
            .ok_or_else(|| "sd_img_gen_opt_create returned NULL".to_string())
    }

    fn set_string(&mut self, key: &str, value: &str) -> Result<(), String> {
        let k = to_cstring(key, "option key")?;
        let v = to_cstring(value, key)?;
        let st = unsafe { sd_opt_set_string(self.0.as_ptr(), k.as_ptr(), v.as_ptr()) };
        check_status(st, &format!("sd_opt_set_string({key})"))
    }

    fn set_path(&mut self, key: &str, path: &Path) -> Result<(), String> {
        let k = to_cstring(key, "option key")?;
        let v = path_to_cstring(path, key)?;
        let st = unsafe { sd_opt_set_string(self.0.as_ptr(), k.as_ptr(), v.as_ptr()) };
        check_status(st, &format!("sd_opt_set_string({key})"))
    }

    fn set_int(&mut self, key: &str, value: i64) -> Result<(), String> {
        let k = to_cstring(key, "option key")?;
        let st = unsafe { sd_opt_set_int(self.0.as_ptr(), k.as_ptr(), value) };
        check_status(st, &format!("sd_opt_set_int({key})"))
    }

    fn set_float(&mut self, key: &str, value: f64) -> Result<(), String> {
        let k = to_cstring(key, "option key")?;
        let st = unsafe { sd_opt_set_float(self.0.as_ptr(), k.as_ptr(), value) };
        check_status(st, &format!("sd_opt_set_float({key})"))
    }

    fn set_loras(&mut self, key: &str, loras: &[(PathBuf, f64)]) -> Result<(), String> {
        let k = to_cstring(key, "option key")?;
        let mut c_paths = Vec::with_capacity(loras.len());
        for (path, _) in loras {
            c_paths.push(path_to_cstring(path, "lora path")?);
        }
        let c_loras: Vec<sd_lora_t> = c_paths
            .iter()
            .zip(loras.iter())
            .map(|(c_path, (_, strength))| sd_lora_t {
                is_high_noise: false,
                multiplier: *strength as f32,
                path: c_path.as_ptr(),
            })
            .collect();
        let st = unsafe { sd_opt_set_loras(self.0.as_ptr(), k.as_ptr(), c_loras.as_ptr(), c_loras.len()) };
        check_status(st, &format!("sd_opt_set_loras({key})"))
    }

    fn set_ref_images(&mut self, key: &str, images: &[(usize, usize, &[u8])]) -> Result<(), String> {
        let k = to_cstring(key, "option key")?;
        let mut owned = Vec::with_capacity(images.len());
        for &(w, h, rgb) in images {
            let expected = w.checked_mul(h).and_then(|n| n.checked_mul(3)).ok_or_else(|| "ref image dims overflow".to_string())?;
            if rgb.len() != expected {
                return Err(format!("ref image buffer mismatch: got {} bytes, expected {expected} for {w}x{h}", rgb.len()));
            }
            let shape = [3i64, w as i64, h as i64];
            let ptr = unsafe { sd_tensor_create(SD_TENSOR_U8, 3, shape.as_ptr(), rgb.as_ptr().cast::<c_void>(), rgb.len()) };
            let tensor = NonNull::new(ptr).ok_or_else(|| "sd_tensor_create returned NULL".to_string())?;
            owned.push(SdTensor(tensor));
        }
        let ptrs: Vec<*const sd_tensor_t> = owned.iter().map(|t| t.0.as_ptr() as *const sd_tensor_t).collect();
        let st = unsafe { sd_opt_set_tensors(self.0.as_ptr(), k.as_ptr(), ptrs.as_ptr(), ptrs.len()) };
        check_status(st, &format!("sd_opt_set_tensors({key})"))
    }
}

struct SdTensor(NonNull<sd_tensor_t>);

impl Drop for SdTensor {
    fn drop(&mut self) {
        unsafe { sd_tensor_free(self.0.as_ptr()) };
    }
}

impl Drop for SdOpt {
    fn drop(&mut self) {
        unsafe { sd_opt_free(self.0.as_ptr()) };
    }
}

struct SdResult(NonNull<sd_result_t>);

impl Drop for SdResult {
    fn drop(&mut self) {
        unsafe { sd_result_free(self.0.as_ptr()) };
    }
}

pub fn sd_commit_hash() -> String {
    let ptr = unsafe { sd_commit() };
    if ptr.is_null() {
        return String::new();
    }
    unsafe { CStr::from_ptr(ptr) }.to_string_lossy().into_owned()
}

/// Lists available ggml backend devices as `(name, description)` pairs.
pub fn list_devices() -> Vec<(String, String)> {
    let needed = unsafe { sd_list_devices(ptr::null_mut(), 0) };
    if needed == 0 {
        return Vec::new();
    }
    let mut buf = vec![0u8; needed + 1];
    let written = unsafe { sd_list_devices(buf.as_mut_ptr().cast::<c_char>(), buf.len()) };
    let len = written.min(needed);
    let text = String::from_utf8_lossy(&buf[..len]);
    text.lines()
        .filter_map(|line| {
            let (name, desc) = line.split_once('\t')?;
            Some((name.trim().to_string(), desc.trim().to_string()))
        })
        .collect()
}

pub fn find_vulkan_device() -> Option<(String, String)> {
    list_devices()
        .into_iter()
        .find(|(name, _)| name.starts_with("Vulkan"))
}

pub fn device_memory(device: &str) -> Option<(usize, usize)> {
    let c_dev = CString::new(device).ok()?;
    let (mut free, mut total) = (0usize, 0usize);
    let ok = unsafe { sd_device_memory(c_dev.as_ptr(), &mut free, &mut total) };
    ok.then_some((free, total))
}

pub fn attn_type_supported(backend_name: &str, attn_type: &str) -> Result<(), String> {
    let c_backend = CString::new(backend_name).map_err(|_| "invalid backend name".to_string())?;
    let c_attn = CString::new(attn_type).map_err(|_| "invalid attention mode".to_string())?;
    let mut buf = vec![0u8; 512];
    let ok = unsafe {
        sd_attn_type_supported(
            c_backend.as_ptr(),
            c_attn.as_ptr(),
            buf.as_mut_ptr().cast::<c_char>(),
            buf.len(),
        )
    };
    if ok {
        Ok(())
    } else {
        let len = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
        let reason = String::from_utf8_lossy(&buf[..len]).trim().to_string();
        Err(if reason.is_empty() {
            format!("attention mode '{attn_type}' is not supported on '{backend_name}'")
        } else {
            reason
        })
    }
}

struct ProgressState<'a> {
    ctx: *mut sd_ctx_t,
    report: &'a mut dyn FnMut(Progress) -> bool,
    cancelled: bool,
    last_stage: &'static str,
}

unsafe extern "C" fn progress_trampoline(progress: *const sd_generation_progress_t, data: *mut c_void) {
    if progress.is_null() || data.is_null() {
        return;
    }
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let state = unsafe { &mut *(data as *mut ProgressState<'_>) };
        let ev = unsafe { &*progress };
        let stage = if ev.stage.is_null() {
            ""
        } else {
            unsafe { CStr::from_ptr(ev.stage) }.to_str().unwrap_or("")
        };
        let mapped = match stage {
            "loading" => (state.last_stage != "loading").then(|| {
                state.last_stage = "loading";
                Progress::Reading
            }),
            "sampling" if ev.completed > 0 => {
                state.last_stage = "sampling";
                Some(Progress::Step(ev.completed as usize))
            }
            "vae_decode" | "decoding" => (state.last_stage != "decoding").then(|| {
                state.last_stage = "decoding";
                Progress::Decoding
            }),
            _ => None,
        };
        if let Some(p) = mapped {
            if !(state.report)(p) && !state.cancelled {
                state.cancelled = true;
                unsafe { sd_cancel_generation(state.ctx, SD_CANCEL_ALL) };
            }
        }
    }));
}

struct ProgressGuard {
    ctx: *mut sd_ctx_t,
}

impl Drop for ProgressGuard {
    fn drop(&mut self) {
        unsafe {
            sd_ctx_set_progress_callback(self.ctx, None, ptr::null_mut(), ptr::null());
        }
    }
}

pub struct SdVulkanModel {
    ctx: NonNull<sd_ctx_t>,
    files: Files,
    mode: AttentionMode,
}

// `SdVulkanModel` is moved to and owned by the single worker thread; never shared across threads.
unsafe impl Send for SdVulkanModel {}

impl Drop for SdVulkanModel {
    fn drop(&mut self) {
        unsafe { sd_ctx_free(self.ctx.as_ptr()) };
    }
}

impl SdVulkanModel {
    pub fn load(files: Files, backend_device: &str, mode: AttentionMode, tokenizer: Option<&Path>) -> Result<Self, String> {
        attn_type_supported(backend_device, mode.native_attn_type())?;

        let text_encoder = files
            .text_encoder
            .first()
            .ok_or_else(|| "selected model requires a text encoder (LLM) path".to_string())?;

        let mut opt = SdOpt::new_ctx()?;
        opt.set_path("diffusion_model_path", &files.image_model)?;
        opt.set_path("vae_path", &files.decoder)?;
        opt.set_path("llm_path", text_encoder)?;
        if let Some(tok) = tokenizer {
            opt.set_path("tokenizer", tok)?;
        }
        opt.set_string("backend", &backend_device.to_ascii_lowercase())?;
        opt.set_string("attn_type", mode.native_attn_type())?;

        let mut raw_ctx: *mut sd_ctx_t = ptr::null_mut();
        let st = unsafe { sd_ctx_create(opt.0.as_ptr(), &mut raw_ctx) };
        if st != SD_STATUS_OK {
            return Err(last_error_message(st, "sd_ctx_create"));
        }
        let ctx = NonNull::new(raw_ctx).ok_or_else(|| "sd_ctx_create returned NULL context".to_string())?;
        let model = Self { ctx, files, mode };

        let preload = unsafe { sd_ctx_preload_models(model.ctx.as_ptr()) };
        check_status(preload, "sd_ctx_preload_models")?;

        if !unsafe { sd_ctx_supports_image_generation(model.ctx.as_ptr()) } {
            return Err("loaded model does not support image generation".to_string());
        }

        Ok(model)
    }

    pub fn files(&self) -> &Files {
        &self.files
    }

    pub fn mode(&self) -> AttentionMode {
        self.mode
    }

    pub fn unload(&mut self) -> Result<(), String> {
        let dgl = unsafe { sd_ctx_get_dgl_ctx(self.ctx.as_ptr()) };
        if dgl.is_null() {
            return Err("sd_ctx_get_dgl_ctx returned NULL".to_string());
        }
        let st = unsafe { sd_dgl_ctx_unload_models(dgl) };
        check_status(st, "sd_dgl_ctx_unload_models")
    }

    pub fn generate(
        &mut self,
        prompt: &str,
        loras: &[(PathBuf, f64)],
        ref_images: &[(usize, usize, &[u8])],
        batch_count: usize,
        width: usize,
        height: usize,
        steps: usize,
        guidance: f64,
        seed: u64,
        mut report: impl FnMut(Progress) -> bool,
    ) -> Result<Option<Vec<Picture>>, String> {
        let batch_count = batch_count.max(1);
        let mut opt = SdOpt::new_img_gen()?;
        opt.set_string("prompt", prompt)?;
        opt.set_int("width", width as i64)?;
        opt.set_int("height", height as i64)?;
        opt.set_int("seed", seed as i64)?;
        if batch_count > 1 {
            opt.set_int("batch_count", batch_count as i64)?;
        }
        opt.set_int("sample.steps", steps as i64)?;
        opt.set_float("sample.guidance.txt_cfg", guidance)?;
        opt.set_string("sample.method", "euler")?;
        if !loras.is_empty() {
            opt.set_loras("loras", loras)?;
        }
        if !ref_images.is_empty() {
            opt.set_ref_images("ref_images", ref_images)?;
        }

        unsafe { sd_cancel_generation(self.ctx.as_ptr(), SD_CANCEL_RESET) };

        let mut state = ProgressState {
            ctx: self.ctx.as_ptr(),
            report: &mut report,
            cancelled: false,
            last_stage: "",
        };
        let progress_opts = sd_progress_options_t {
            console_progress: false,
            preview: sd_preview_options_t {
                mode: ptr::null(),
                interval: 0,
                denoised: false,
                noisy: false,
            },
        };
        let cb_status = unsafe {
            sd_ctx_set_progress_callback(
                self.ctx.as_ptr(),
                Some(progress_trampoline),
                (&mut state as *mut ProgressState<'_>).cast::<c_void>(),
                &progress_opts,
            )
        };
        check_status(cb_status, "sd_ctx_set_progress_callback")?;
        let _guard = ProgressGuard { ctx: self.ctx.as_ptr() };

        let mut raw_result: *mut sd_result_t = ptr::null_mut();
        let gen_status = unsafe { sd_generate_image(self.ctx.as_ptr(), opt.0.as_ptr(), &mut raw_result) };
        if gen_status == SD_STATUS_CANCELLED {
            return Ok(None);
        }
        check_status(gen_status, "sd_generate_image")?;

        let result = SdResult(
            NonNull::new(raw_result).ok_or_else(|| "sd_generate_image returned NULL result".to_string())?,
        );
        if unsafe { sd_result_get_kind(result.0.as_ptr()) } != SD_RESULT_IMAGE {
            return Err("sd_generate_image did not return an image result".to_string());
        }
        let count = unsafe { sd_result_get_image_count(result.0.as_ptr()) };
        if count == 0 {
            return Err("sd_generate_image returned 0 images".to_string());
        }
        let mut pictures = Vec::with_capacity(count);
        for index in 0..count {
            let tensor = unsafe { sd_result_get_image(result.0.as_ptr(), index) };
            if tensor.is_null() {
                return Err(format!("sd_result_get_image({index}) returned NULL"));
            }
            let t_type = unsafe { sd_tensor_type(tensor) };
            let rank = unsafe { sd_tensor_rank(tensor) };
            if t_type != SD_TENSOR_U8 || rank != 3 {
                return Err(format!("unexpected output tensor format at {index}: type={t_type}, rank={rank}"));
            }
            let c = unsafe { sd_tensor_dim(tensor, 0) };
            let out_w = unsafe { sd_tensor_dim(tensor, 1) };
            let out_h = unsafe { sd_tensor_dim(tensor, 2) };
            if (c != 3 && c != 4) || out_w <= 0 || out_h <= 0 {
                return Err(format!("unexpected output tensor dims at {index}: [{c}, {out_w}, {out_h}]"));
            }
            let expected_bytes = (c as usize) * (out_w as usize) * (out_h as usize);
            let byte_size = unsafe { sd_tensor_byte_size(tensor) };
            let data_ptr = unsafe { sd_tensor_data(tensor) };
            if data_ptr.is_null() || byte_size != expected_bytes {
                return Err(format!(
                    "invalid output tensor buffer at {index}: ptr_null={}, bytes={byte_size}, expected={expected_bytes}",
                    data_ptr.is_null()
                ));
            }
            let raw = unsafe { std::slice::from_raw_parts(data_ptr.cast::<u8>(), byte_size) };
            let rgb = if c == 4 {
                let mut out = Vec::with_capacity((out_w as usize) * (out_h as usize) * 3);
                for px in raw.chunks_exact(4) {
                    out.extend_from_slice(&px[..3]);
                }
                out
            } else {
                raw.to_vec()
            };
            pictures.push(Picture {
                width: out_w as usize,
                height: out_h as usize,
                rgb,
                prompt_was_cut: false,
            });
        }

        Ok(Some(pictures))
    }
}

struct DglResult(NonNull<sd_dgl_result_t>);

impl Drop for DglResult {
    fn drop(&mut self) {
        unsafe { sd_dgl_result_free(self.0.as_ptr()) };
    }
}

struct DglProgressState<'a> {
    ctx: *mut sd_dgl_ctx_t,
    report: &'a mut dyn FnMut(f32) -> bool,
    cancelled: bool,
}

unsafe extern "C" fn dgl_progress_trampoline(progress: *const sd_generation_progress_t, data: *mut c_void) {
    if progress.is_null() || data.is_null() {
        return;
    }
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let state = unsafe { &mut *(data as *mut DglProgressState<'_>) };
        let ev = unsafe { &*progress };
        let stage = if ev.stage.is_null() {
            ""
        } else {
            unsafe { CStr::from_ptr(ev.stage) }.to_str().unwrap_or("")
        };
        let frac = match stage {
            "loading" => 0.1,
            "vae_encode" => 0.25,
            "sampling" => {
                if ev.total > 0 {
                    0.3 + 0.45 * (ev.completed as f32 / ev.total as f32).clamp(0.0, 1.0)
                } else {
                    0.5
                }
            }
            "vae_decode" | "decoding" => 0.85,
            _ => return,
        };
        if !(state.report)(frac) && !state.cancelled {
            state.cancelled = true;
            unsafe { sd_dgl_ctx_cancel(state.ctx) };
        }
    }));
}

struct DglProgressGuard {
    ctx: *mut sd_dgl_ctx_t,
}

impl Drop for DglProgressGuard {
    fn drop(&mut self) {
        unsafe {
            sd_dgl_ctx_set_progress_callback(self.ctx, None, ptr::null_mut(), ptr::null());
        }
    }
}

fn dgl_last_error_message(status: sd_status_t, context: &str) -> String {
    let ptr = unsafe { sd_dgl_error() };
    let detail = if ptr.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(ptr) }.to_string_lossy().trim().to_string()
    };
    if detail.is_empty() {
        format!("{context} (status {status})")
    } else {
        format!("{context}: {detail} (status {status})")
    }
}

pub struct SdVulkanUpscaler {
    ctx: NonNull<sd_dgl_ctx_t>,
    files: upscale::Files,
    backend_device: String,
    mode: AttentionMode,
}

// `SdVulkanUpscaler` is owned exclusively by the single worker thread.
unsafe impl Send for SdVulkanUpscaler {}

impl Drop for SdVulkanUpscaler {
    fn drop(&mut self) {
        unsafe { sd_dgl_ctx_free(self.ctx.as_ptr()) };
    }
}

impl SdVulkanUpscaler {
    pub fn new(files: upscale::Files, backend_device: &str, mode: AttentionMode) -> Result<Self, String> {
        attn_type_supported(backend_device, mode.native_attn_type())?;
        if !files.model.is_file() {
            return Err(format!("SeedVR2 model not found: {}", files.model.display()));
        }
        if !files.vae.is_file() {
            return Err(format!("SeedVR2 VAE not found: {}", files.vae.display()));
        }
        let ctx = NonNull::new(unsafe { sd_dgl_ctx_create() })
            .ok_or_else(|| "sd_dgl_ctx_create returned NULL".to_string())?;
        Ok(Self {
            ctx,
            files,
            backend_device: backend_device.to_ascii_lowercase(),
            mode,
        })
    }

    pub fn files(&self) -> &upscale::Files {
        &self.files
    }

    pub fn mode(&self) -> AttentionMode {
        self.mode
    }

    pub fn unload(&mut self) -> Result<(), String> {
        let st = unsafe { sd_dgl_ctx_unload_models(self.ctx.as_ptr()) };
        check_status(st, "sd_dgl_ctx_unload_models")
    }

    pub fn upscale(
        &mut self,
        rgb: &[u8],
        width: usize,
        height: usize,
        factor: usize,
        seed: u64,
        mut report: impl FnMut(f32) -> bool,
    ) -> Result<Option<upscale::Picture>, String> {
        let expected = width
            .checked_mul(height)
            .and_then(|n| n.checked_mul(3))
            .ok_or_else(|| "upscale input dims overflow".to_string())?;
        if rgb.len() != expected {
            return Err(format!(
                "upscale input buffer mismatch: got {} bytes, expected {expected} for {width}x{height}",
                rgb.len()
            ));
        }

        let shape = [3i64, width as i64, height as i64];
        let raw_in = unsafe {
            sd_tensor_create(SD_TENSOR_U8, 3, shape.as_ptr(), rgb.as_ptr().cast::<c_void>(), rgb.len())
        };
        let in_tensor = SdTensor(
            NonNull::new(raw_in).ok_or_else(|| "sd_tensor_create returned NULL for upscale input".to_string())?,
        );

        let dit_str = self
            .files
            .model
            .to_str()
            .ok_or_else(|| format!("non-UTF-8 SeedVR2 model path: {}", self.files.model.display()))?
            .replace('\\', "/");
        let vae_str = self
            .files
            .vae
            .to_str()
            .ok_or_else(|| format!("non-UTF-8 SeedVR2 VAE path: {}", self.files.vae.display()))?
            .replace('\\', "/");
        let attn_str = self.mode.native_attn_type();
        let backend_str = &self.backend_device;
        let esc = |s: &str| s.replace('\\', "\\\\").replace('"', "\\\"");

        let script = format!(
            r#"# version: 0.0.0
var {{
    dit_path = "{dit}"
    vae_path = "{vae}"
    attn_type = "{attn}"
    backend = "{backend}"
    seed = {seed}
    window_size = 5
    factor = {factor}
}}

fn prepare_seedvr2_frames(frames, width, height, count) {{
    aligned_width = math::ceil_div(width, 16) * 16
    aligned_height = math::ceil_div(height, 16) * 16
    padded_count = math::ceil_div(count - 1, 4) * 4 + 1
    planar = tensor::permute(tensor::cast(frames, "f32"), axes = [1, 2, 3, 0])
    pixels = tensor::div(planar, 255.0)
    scaled = tensor::clamp(tensor::interpolate(pixels, [width, height], mode = "bicubic"), min = 0, max = 1)
    padded = tensor::pad(scaled, [0, aligned_width - width, 0, aligned_height - height])
    tail = tensor::full([padded_count - count], count - 1, dtype = "i64")
    indices = tensor::concat([tensor::arange(0, count), tail], axis = 0)
    extended = tensor::index_select(padded, axis = 2, indices = indices)
    return tensor::reshape(extended, [aligned_width, aligned_height, padded_count, 3, 1])
}}

fn upscale_window(frames, dit, vae, embedding, factor, rng) {{
    shape = tensor::shape(frames)
    width = shape[1] * factor
    height = shape[2] * factor
    count = shape[3]
    pixels = prepare_seedvr2_frames(frames, width, height, count)
    encoded = vae_encode(vae, pixels, rng = rng, posterior = "mode")
    condition_latent = vae_to_dit_latents(vae, encoded)
    encoded_shape = tensor::shape(encoded)
    mask_shape = [encoded_shape[0], encoded_shape[1], encoded_shape[2], 1, encoded_shape[4]]
    mask = tensor::full(mask_shape, 1)
    condition = {{ crossattn = embedding, concat = tensor::concat([condition_latent, mask], axis = 3) }}
    noise = tensor::randn_like(condition_latent, rng = rng)
    sigmas = tensor::vector([1.0, 0.0])
    sampling_predictor = predictor(dit, condition)
    latent = sample(noise, sigmas, predict = sampling_predictor, method = "euler", rng = rng)
    decoded = vae_decode(vae, dit_to_vae_latents(vae, latent), dtype = "f32")
    cropped = tensor::crop(decoded, axes = [0, 1, 2], start = [0, 0, 0], size = [width, height, count])
    planar = tensor::reshape(cropped, [width, height, count, 3])
    output = tensor::cast(tensor::mul(tensor::permute(planar, axes = [3, 0, 1, 2]), 255.0), "u8")
    return output
}}

fn main(input_image) {{
    dit = load_dit(dit_path, attn_type = attn_type, backend = backend)
    vae = load_vae(vae_path, attn_type = attn_type, backend = backend)
    source_frames = tensor::unsqueeze(input_image, axis = 3)
    rng = make_rng("std_default", seed = seed)
    embedding = seedvr2::positive_embedding(dit)
    windows = video::split_windows(source_frames, size = window_size)
    upscaled = map(windows, process = upscale_window, dit = dit, vae = vae, embedding = embedding, factor = factor, rng = rng)
    output = video::join_windows(upscaled)
    return {{ output = output[:, :, :, 0] }}
}}
"#,
            dit = esc(&dit_str),
            vae = esc(&vae_str),
            attn = esc(attn_str),
            backend = esc(backend_str),
        );

        let c_script = to_cstring(&script, "seedvr2 dgl script")?;
        let k_img = to_cstring("input_image", "input name")?;
        let inputs = [sd_dgl_input_t {
            name: k_img.as_ptr(),
            kind: SD_DGL_INPUT_TENSOR,
            value: sd_dgl_input_value_t { tensor: in_tensor.0.as_ptr() },
        }];

        let mut state = DglProgressState {
            ctx: self.ctx.as_ptr(),
            report: &mut report,
            cancelled: false,
        };
        let progress_opts = sd_progress_options_t {
            console_progress: false,
            preview: sd_preview_options_t {
                mode: ptr::null(),
                interval: 0,
                denoised: false,
                noisy: false,
            },
        };
        let cb_status = unsafe {
            sd_dgl_ctx_set_progress_callback(
                self.ctx.as_ptr(),
                Some(dgl_progress_trampoline),
                (&mut state as *mut DglProgressState<'_>).cast::<c_void>(),
                &progress_opts,
            )
        };
        if cb_status != SD_STATUS_OK {
            return Err(dgl_last_error_message(cb_status, "sd_dgl_ctx_set_progress_callback"));
        }
        let _guard = DglProgressGuard { ctx: self.ctx.as_ptr() };

        let mut raw_result: *mut sd_dgl_result_t = ptr::null_mut();
        let run_status = unsafe {
            sd_dgl_run(
                self.ctx.as_ptr(),
                c_script.as_ptr(),
                inputs.as_ptr(),
                inputs.len(),
                &mut raw_result,
            )
        };
        if run_status == SD_STATUS_CANCELLED {
            return Ok(None);
        }
        if run_status != SD_STATUS_OK {
            return Err(dgl_last_error_message(run_status, "sd_dgl_run(seedvr2)"));
        }

        let result = DglResult(
            NonNull::new(raw_result).ok_or_else(|| "sd_dgl_run returned NULL result".to_string())?,
        );
        let k_out = to_cstring("output", "result name")?;
        let tensor = unsafe { sd_dgl_result_tensor(result.0.as_ptr(), k_out.as_ptr()) };
        if tensor.is_null() {
            return Err("sd_dgl_result_tensor(output) returned NULL".to_string());
        }
        let t_type = unsafe { sd_tensor_type(tensor) };
        let rank = unsafe { sd_tensor_rank(tensor) };
        if t_type != SD_TENSOR_U8 || rank != 3 {
            return Err(format!("unexpected SeedVR2 output tensor format: type={t_type}, rank={rank}"));
        }
        let c = unsafe { sd_tensor_dim(tensor, 0) };
        let out_w = unsafe { sd_tensor_dim(tensor, 1) };
        let out_h = unsafe { sd_tensor_dim(tensor, 2) };
        if c != 3 || out_w <= 0 || out_h <= 0 {
            return Err(format!("unexpected SeedVR2 output dims: [{c}, {out_w}, {out_h}]"));
        }
        let expected_bytes = (c as usize) * (out_w as usize) * (out_h as usize);
        let byte_size = unsafe { sd_tensor_byte_size(tensor) };
        let data_ptr = unsafe { sd_tensor_data(tensor) };
        if data_ptr.is_null() || byte_size != expected_bytes {
            return Err(format!(
                "invalid SeedVR2 output tensor buffer: ptr_null={}, bytes={byte_size}, expected={expected_bytes}",
                data_ptr.is_null()
            ));
        }
        let out_rgb = unsafe { std::slice::from_raw_parts(data_ptr.cast::<u8>(), byte_size) }.to_vec();
        Ok(Some(upscale::Picture {
            width: out_w as usize,
            height: out_h as usize,
            rgb: out_rgb,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn abi_layout_matches_c_header() {
        assert_eq!(std::mem::size_of::<sd_loading_progress_t>(), 16);
        assert_eq!(std::mem::align_of::<sd_loading_progress_t>(), 8);
        assert_eq!(std::mem::size_of::<sd_progress_frames_t>(), 16);
        assert_eq!(std::mem::size_of::<sd_sampling_progress_t>(), 40);
        assert_eq!(std::mem::size_of::<sd_generation_progress_t>(), 48);
        assert_eq!(std::mem::size_of::<sd_preview_options_t>(), 16);
        assert_eq!(std::mem::size_of::<sd_progress_options_t>(), 24);
        assert_eq!(std::mem::size_of::<sd_dgl_input_t>(), 32);
        assert_eq!(std::mem::align_of::<sd_dgl_input_t>(), 8);
    }

    #[test]
    fn seedvr2_upscaler_rejects_missing_files_cleanly() {
        let missing = upscale::Files {
            model: PathBuf::from("nonexistent_seedvr2.safetensors"),
            vae: PathBuf::from("nonexistent_ema_vae.safetensors"),
        };
        let err = match SdVulkanUpscaler::new(missing, "Vulkan0", AttentionMode::Precise) {
            Ok(_) => panic!("missing SeedVR2 files must fail"),
            Err(e) => e,
        };
        assert!(err.contains("not found"), "unexpected error: {err}");
    }

    #[test]
    fn sd_commit_and_device_listing_work() {
        let commit = sd_commit_hash();
        assert!(
            commit.starts_with("e41fd98") || commit.starts_with("43c763e"),
            "unexpected sd.cpp commit: {commit}"
        );
        let devices = list_devices();
        assert!(!devices.is_empty(), "expected at least one ggml backend device");
    }

    #[test]
    fn option_rejects_wrong_purpose_and_unknown_key() {
        let mut ctx_opt = SdOpt::new_ctx().expect("create ctx opt");
        let err = ctx_opt.set_string("prompt", "hello").expect_err("ctx opt must reject prompt");
        assert!(err.contains("status"), "unexpected error: {err}");

        let mut img_opt = SdOpt::new_img_gen().expect("create img opt");
        let err = img_opt
            .set_string("nonexistent_key", "x")
            .expect_err("img opt must reject unknown key");
        assert!(err.contains("status"), "unexpected error: {err}");
    }

    #[test]
    fn invalid_model_path_reports_error_cleanly() {
        let model_dir = std::env::var("ARTMANCER_VULKAN_MODEL_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|_| std::env::temp_dir().join("artmancer-missing-models"));
        let files = Files {
            image_model: model_dir.join("NONEXISTENT.safetensors"),
            text_encoder: vec![model_dir.join("Qwen3-4B-Instruct-2507-Q4_K_M.gguf")],
            decoder: model_dir.join("ae.safetensors"),
        };
        let err = match SdVulkanModel::load(files, "Vulkan0", AttentionMode::Precise, None) {
            Ok(_) => panic!("missing diffusion model must fail"),
            Err(e) => e,
        };
        assert!(
            err.contains("sd_ctx_preload_models") || err.contains("sd_ctx_create"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn attn_type_capability_query_works() {
        if let Some((dev, _)) = find_vulkan_device() {
            for mode in AttentionMode::ALL {
                attn_type_supported(&dev, mode.native_attn_type())
                    .unwrap_or_else(|e| panic!("{mode:?} should be supported on {dev}: {e}"));
            }
        }
        let cpu_err = attn_type_supported("CPU", "fp16").expect_err("CPU must reject fp16");
        assert!(!cpu_err.is_empty());
        let bogus_err = attn_type_supported("Vulkan0", "invalid_mode").expect_err("invalid mode must fail");
        assert!(!bogus_err.is_empty());
    }
}
