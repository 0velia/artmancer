# Licences

Artmancer's own code is under the [Apache License 2.0](../LICENSE). These parts come from others and keep their licences. In the source, each licence is next to the code or file it belongs to. In the Windows download, all of them are together in the folder `licences`.

| Part | Used for | Licence |
|---|---|---|
| FlashAttention, by Tri Dao and contributors | Fast attention | [BSD 3-Clause](../crates/flash/LICENSE) |
| Comfy Kitchen, by Comfy Org | Fast int8 layers | [Apache 2.0](../crates/flash/comfy-kitchen-LICENSE.txt) |
| CUTLASS, by NVIDIA | Fast matrix products | [BSD 3-Clause](../crates/flash/cutlass-LICENSE.txt) |
| SeedVR2, by ByteDance Seed | Upscale | [Apache 2.0](../crates/seedvr2/LICENSE) |
| Kandinsky ImageSR 2.0, by Kandinsky Lab | Upscale | [MIT](../crates/kandinsky/LICENSE) |
| NVIDIA Video Effects SDK, by NVIDIA | Upscaling videos on RTX cards. Downloaded by Settings from NVIDIA, not in the source | [NVIDIA's own licence](https://docs.nvidia.com/maxine/vfx/latest/index.html), [third-party notices](../crates/nvvfx/assets/vfx-sdk-THIRD_PARTY.txt) |
| Diffusers, by Hugging Face | The code that ours for Qwen Image 2.1, Z-Image, FLUX.2 Klein and MiniMax H3 follows | [Apache 2.0](../crates/krea2/assets/diffusers-LICENSE.txt) |
| MiniMax H3 tokenizer, from MiniMaxAI/MiniMax-H3 (`FL2VA/tokenizer/tokenizer.json`) | Reading prompts for MiniMax H3 | [MiniMax H3 Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE) |
| fdk-aac, by Hailey Somerville | Rust bindings for the AAC encoder | [MIT](../crates/minimax_h3/assets/fdk-aac-rs-LICENSE.txt) |
| Fraunhofer FDK AAC Codec Library | Encoding the sound track of MiniMax H3 videos | [Fraunhofer FDK AAC license](../crates/minimax_h3/assets/fdk-aac-NOTICE.txt) |
| OpenH264, by Cisco | Writing and reading the pictures of MiniMax H3 videos | [BSD 2-Clause](../crates/minimax_h3/assets/openh264-LICENSE.txt) |
| ComfyUI-Pixaroma, by pixaroma | Styles, instructions for Enhance prompt, Prompt boost, image sizes | [MIT](../crates/krea2/assets/pixaroma-LICENSE.txt) |
| ComfyUI-Krea2T-Enhancer, by capitan01R | The method behind Prompt boost | [MIT](../crates/krea2/assets/krea2t-enhancer-LICENSE.txt) |
| ComfyUI-CharacterArchitect, by InspectaGadget | The lists and rules of Character | [MIT](../crates/character/character-architect-LICENSE.txt) |
| comfyui-identity-forge, by EnragedAntelope | The archetypes and costumes of Character and Gambit | [MIT](../crates/app/assets/identity-forge-LICENSE.txt) |
| Pixelarticons, by Gerrit Halfmann | Icons | [MIT](../crates/app/assets/pixelarticons-LICENSE.txt) |
| Michroma | Headlines, also in a heavier version of our own | [SIL Open Font License](../crates/app/assets/Michroma-LICENSE.txt) |
| Barlow | Text | [SIL Open Font License](../crates/app/assets/Barlow-LICENSE.txt) |
| Inter | Letters that Barlow lacks | [SIL Open Font License](../crates/app/assets/Inter-LICENSE.txt) |
| 300 Rust packages, among them candle and egui | Everything below the models and the window | [All of them, with their texts](../docs/rust-packages-licences.txt) |
| stable-diffusion.cpp, by leejet, and ggml, by its authors | Running on AMD cards. Only in the version for them | [MIT](../THIRD_PARTY_NOTICES.md) |
| CUDA libraries, by NVIDIA | Running on the graphics card. Only in the Windows download, not in the source | [NVIDIA's own licence](https://docs.nvidia.com/cuda/eula/index.html) |

No models are included. Their licences are in the [table of models](../README.md), and on the page of each model.
