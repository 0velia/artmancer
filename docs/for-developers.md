# How Artmancer is built

Type a prompt, press Generate, get a picture. Pure Rust, without Python or ComfyUI, for Windows with an NVIDIA card first.

- `crates/flash`: for NVIDIA cards: flash attention, compiled for the one size the model needs, unpacking compressed weights, and fast 3x3 convolutions (Winograd) and norms for the autoencoders. Each is tried against the plain way before it is used. With CUDA 12.8 or newer its libraries carry kernels for both RTX 30/40 (sm_80) and RTX 50 (sm_120a); the kernels are statically compiled, so a build without the card's architecture fails on it with error 209.
- `crates/character`: describes a person from choices and dice, after Character Architect (MIT). `tools/character.py` writes its lists, and the cases that its text is compared with.
- `crates/download`: fetches models from Hugging Face, and new versions of the app from GitHub; can pause, go on and check them.
- `crates/app`: the window (egui). Models run on their own thread. Everything is kept beside the program: `models`, `output` (every picture), and `user` with `settings` (also what each model file is, so it is read only once) and `logs`.
- `crates/krea2`: Krea 2 Turbo, and MOSS-Image (`moss.rs`, `moss_pipeline.rs`, `flux2_vae.rs`, `qwen35.rs`), and Qwen Image 2.1 (`qwen21.rs`, `qwen21_pipeline.rs`, `qwen21_vae.rs`). Every part matches the official code at tiny size: tokens, text encoder, image model, sampler, LoRA maths, seed noise, decoder. Reads ComfyUI's fp8 and int8 files.
- `crates/seedvr2`: the SeedVR2 7B upscaler for single pictures (Apache-2.0, ByteDance), also equal to the official code at tiny size. The network takes the whole picture where the memory allows it, the autoencoder works in tiles.
- `crates/kandinsky`: the Kandinsky ImageSR 2.0 upscaler (4B, not the smaller Flash), equal to the official code at tiny size. It works on tiles of 1024 x 1024 from start to end, with the FLUX.1 VAE of `krea2`.
- `crates/nvvfx`: NVIDIA RTX Video Super Resolution for videos, called through NVIDIA's Video Effects SDK. The app does not ship it: Settings downloads NVIDIA's `nvidia-vfx` wheel into `models/nvidia_vfx` and unpacks the six libraries the effect needs. It runs only on RTX cards, and only for MiniMax H3 clips, after H3 lets go of the card.
- Models are not included, but Settings can download them (the list is in `crates/app/src/downloads.rs`). The app looks in its own `models` folder and in the folders picked in Settings, one for each kind, which it only reads. It recognises files by what is inside them, and lists them in the menus on the main screen.
- Not done: GGUF files. Krea's licence notice is in Settings, About; there is no content filter.

Run the checks with `cargo test`. The scripts in `tools` make the test data, and `tools/licences.py` the list of licences of all Rust packages (run it after `Cargo.lock` changes). The Windows version is built by `.github/workflows/windows.yml`; `artmancer.exe --check` says what it finds on a computer.

## Build it yourself

You need Visual Studio 2022's C++ tools, Rust and the CUDA 12 toolkit (12.6 and 12.8 are known to work; use 12.8 or newer so the build also runs on RTX 50 cards). In a developer shell (x64), with `CUDA_PATH` set to the toolkit:

```
powershell -ExecutionPolicy Bypass -File tools\build.ps1 -Cuda $env:CUDA_PATH
powershell -ExecutionPolicy Bypass -File tools\pack.ps1 -Cuda $env:CUDA_PATH
```

The first one keeps your own folders, and with them your user name, out of the program. While you work on the code, `cargo build --release --locked -p app --features cuda` is enough, with `CUDA_COMPUTE_CAP` set to `80` and the toolkit's `bin` folder first in `Path`; with CUDA 12.8 or newer, that build also includes RTX 50 kernels. The last line puts the program, NVIDIA's libraries and all licences into `out\Artmancer`, and makes two zips: one with everything, and a small one without NVIDIA's libraries for the update button. A release needs both.

## Adding another engine, for example for AMD cards

The window never touches a model. It sends a `Job` to `crates/app/src/worker.rs` and hears `News` back, so another engine only has to fit in there.

- **What goes in**: `Job::Picture` holds an `Order`: the three model files, LoRAs with their strength, prompt, size, steps, guidance, seed, and images to edit. Boost, variety, a stressed look and painted parts change how our own models calculate. An engine that cannot do them can leave them out, but then hide their controls too.
- **What comes back**: a `Picture`, which is width, height and RGB bytes. On the way, `report(Progress::Step(n))` after each step, which returns false when the user pressed Stop, and `show(Preview { .. })` for an early look if there is one.
- **Where to plug it in**: `enum Model` with `load`, and the `match model` inside `make`. Around that, `make` already saves the image, writes the log, puts painted parts back and runs the upscaler.
- **What else uses the card**: `krea2::gpu::open` at the start of `make` refuses to work without CUDA, so it has to go or learn about the other card. Enhance prompt (`enhance`) and Upscale (`crates/seedvr2`) also run on candle, and need an engine of their own, or a switch that hides them.
- **Finding files**: `krea2::recognise` tells what a safetensors file holds. It uses no graphics card and can stay. It does not know GGUF. If your engine reads GGUF, teach `recognise` that format and let `models::look` see those files, both only in builds with your engine: our own models cannot read them, so other builds should not offer them.
- **Controls to hide**: `enhances`, `upscales`, `enhance_row`, `upscale_menu` and `advanced` in `crates/app/src/app.rs` are where Enhance prompt, Upscale, Prompt boost and Variety come from.
- **`--check`**: `check` in `crates/app/src/main.rs` says which card the app sees. Bug reports ask for it, so it should name yours too.
- **Cargo features**: `cuda` passes through `app`, `krea2`, `seedvr2` and `kandinsky`. Give the new engine a feature of its own beside it. A build without any feature must keep working, because our tests run that way.

Start with one model, text to image, without LoRAs. A small pull request early is better than a large one later: we can check that the NVIDIA side still works, but have no other card to test with. When that works, open an issue and show it.
