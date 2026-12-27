[![Artmancer. Type a prompt. Get an image. On your own PC. No Python. No setup.](docs/pictures/banner.jpg)](https://artmancer.app)

# Artmancer

**Unzip, start, type a prompt, get an image. No Python. No setup.**

[artmancer.app](https://artmancer.app) · [Download](https://github.com/0velia/artmancer/releases) · [Help](docs/manual.md)

Artmancer makes and edits images on your own Windows PC. It's a native program written in Rust, down to the code that runs the models: no Python, no ComfyUI running behind it, no nodes, no terminal, no CUDA toolkit to install. Everything it needs is in the zip, and the models are a click away inside the app. No account, no cloud: once you have your models it works offline, and nothing you type or make leaves your PC.

![Artmancer's main screen, with five friends telling stories around a campfire](docs/pictures/main.png)

*Made from the prompt at the lower left with a MOSS-Image model, in 8 steps, then upscaled to twice the size*

## Why it's different

| | |
|---|---|
| **No Python** | No environments, no pip, no version conflicts |
| **Zero setup** | Unzip and start. The first time, pick a model and the app downloads it. All you need besides it is a normal NVIDIA driver |
| **Still works tomorrow** | It never updates by itself. When a new version is out it tells you, and you choose now or later. And it touches nothing else on your PC. Everything it needs is in its own folder. No nights spent finding out why yesterday's setup broke |
| **Built in Rust** | The code that runs the image models, the upscaler and the window are one program, not a shell around another tool. It stands on candle and egui, with some CUDA code for speed |
| **Made for normal graphics cards** | Large models run on 12 GB, because parts of them wait in main memory until they are needed |

## What it does

- **Images from words** with Krea 2, FLUX.2 Klein, Z-Image, Qwen Image 2.1 and MOSS-Image, up to 4 megapixels, also with your own LoRAs and their trigger words
- **Edits images**: say what should change, combine several images, or paint over the part to change (Qwen Image 2.1, FLUX.2 Klein, and Krea 2 with an editing LoRA)
- **Reference images, one at a time**: right-click one to replace it from a file or the clipboard, move it or leave it out. Drop a file on it to replace it, or drag it onto another to swap them. Right-click **Load image** or the plus to paste a copied image
- **Studio**: put a scene together from pictures, 3D mannequins you can pose, walls and objects, and blend it into one image. Render each part on its own until it's right, and keep the whole scene as a recipe (FLUX.2 Klein and Qwen Image 2.1)
- **Splicer** (beta): the eyes of one, the jaw of another, and you have a new face for your RefMods
- **Upscales** to 2 or more times the size, with SeedVR2 or Kandinsky ImageSR 2.0
- **Writes better prompts** from a few words or from a picture, with a language model that also runs on your PC
- **Batches**: up to 100 images with one press, each with its own seed, and with a dice for another style each time. A strip shows them as they come in
- **Keeps things out**: VSF, a negative prompt that also works with turbo models and costs no extra time (Qwen Image 2.1, Krea 2, Z-Image, MOSS-Image)
- **Zen or Advanced**: only what an image needs, or every setting there is
- **Remixes images**: image to image with a denoise slider, and painting over a part, with every model
- **RefMods**: keep a character, clothes, a light or a look across your images, from a few pictures and without training (Qwen Image 2.1 and FLUX.2 Klein). One click finds the face and hair, so the rest of your pictures stays out
- **Gambit**: eight cards, each a character with a style. Type "a duck", or nothing at all, pick a card and see what happens
- **Words by chance**: `{red|blue|golden}` picks another one for each image, and so do your own lists
- **Over 1,100 styles** to pick from by their pictures, and a Character tab that describes a person for you, dresses them from more than 2,000 costumes, or rolls the dice
- **Keeps everything**: each image is in the gallery with its prompt, seed, model and LoRAs

It uses the model files you already have, such as the ones for ComfyUI. Point it to your folders; it finds out by itself what each file is, and never moves or changes them.

![A lone figure in a neon city at night, with a huge glowing face on a billboard and flying vehicles between the towers](docs/pictures/city.jpg)

*A neon city at night. Krea 2 Turbo with the LoRA `vibrant_slider_v1_krea2`, in 8 steps, then upscaled*

![A barbarian chieftain on a woolly mammoth breaks through the wooden wall of a snowy fort, and the soldiers run away](docs/pictures/mammoth.jpg)

*A war party on a mammoth, from a prompt of almost 500 words. Qwen Image 2.1 Turbo with the LoRA `analogcore_qwen21`, in about 17 seconds on an RTX 4070 Super with the model already loaded, and 15 more to upscale it*

| ![A rusty car, half under water at night, with lights on the horizon](docs/pictures/car.jpg) | ![A wounded knight in armour leans against an old tree in a field of flowers and looks up at the stars](docs/pictures/knight.jpg) |
|---|---|
| *A lonely abandoned sedan, late at night. A MOSS-Image model* | *A dying knight, admiring the stars. A Qwen Image 2.1 model* |

<p align="center"><img src="docs/pictures/water.jpg" width="480" alt="A woman in a flowing sea-green gown floats under water, with sunlight dancing on her arms and on the silk"></p>

<p align="center"><em>Sunlight under water. The Krea 2 model <code>kroma-v0.3.1-turbo</code> with the LoRA <code>vibrant_slider_v1_krea2</code>, in 8 steps, then upscaled</em></p>

![The same street in a city of the future, at night on the left and on a sunny morning on the right](docs/pictures/edit.jpg)

*Edited with a sentence. Left: made with a Qwen Image 2.1 model. Right: "Change the night into a bright, sunny morning after the rain", and to keep everything else*

## What you need

- Windows 10 or 11, 64-bit
- An NVIDIA graphics card, RTX 30 series or newer, with a recent driver. Tested on an RTX 4070 Super with 12 GB and an RTX 5070 Ti with 16 GB. Reports from other cards are very welcome
- AMD cards are on their way: alesys76 made a version for them, which is still being tested and has no download yet. [README_AMD.md](README_AMD.md) says how to build it
- 6 to 19 GB of free space for each model

## Install

1. Get the zip from the [Releases page](../../releases) and unzip all of it into one folder.
2. Start `Artmancer.exe`. Windows may warn about an unknown publisher: choose **More info**, then **Run anyway**.
3. No models yet? Open Settings at the top right, then **Downloads**, and take one. If you have some, pick their folders in Settings, **Folders**.
4. Type what you want to see and press **Generate**.

**[How to use Artmancer](docs/manual.md)** explains everything else with pictures: editing, painting over a part, styles, characters, LoRAs, upscaling, and what to do when something goes wrong.

## Models

Artmancer comes without any models. Settings, Downloads gets them from their pages on Hugging Face and checks that they arrived whole.

| Model | Good for | Download | Licence |
|---|---|---|---|
| Krea 2 Turbo | Most things | 18.6 GB | Krea 2 Community License, commercial use below $1 million a year |
| FLUX.2 Klein 4B | Weaker graphics cards, simple edits | 10.0 GB | Apache 2.0 |
| FLUX.2 Klein 9B | Quick images, simple edits | Get it from its page | Not for commercial use |
| Z-Image Turbo | Quick, natural photos | 12.2 GB | Apache 2.0 |
| Qwen Image 2.1 Turbo | Editing, posters, writing in images | 17.3 GB | Not for commercial use |
| MOSS-Image | Photos that look like snapshots | 15.5 GB | Apache 2.0 |
| SeedVR2 7B | Upscaling | 8.8 GB | Apache 2.0 |
| Kandinsky ImageSR 2.0 | Upscaling, with a slider for new details | 4.3 GB | MIT |

Models that share files download them only once. Each model's licence and rules apply to you and to what you make with it. Krea 2 is licensed under the Krea 2 Community License Agreement. For more information, visit https://krea.ai/krea-2-licensing. What it must not be used for is in [Krea's use policy](https://krea.ai/krea-2-use-policy).

## If something goes wrong

The [help page](docs/manual.md#if-something-goes-wrong) has answers to the usual problems. For anything else, [tell me about it](../../issues/new/choose). The app keeps a log, `user\logs\log.txt` beside it. Please add it to your report, together with your graphics card. It holds the names of your model folders and files, so read it before you post it.

## Helping

Reports from other graphics cards, wishes and code are all welcome. [Helping with Artmancer](CONTRIBUTING.md) says how.

## Thanks

Artmancer stands on the work of many people, from the makers of the models to the ComfyUI community. All of them are in Settings, About. **[Licences of everything in it](licences/README.md)** lists every part that comes from others, with its licence. In the Windows download, the texts are in the `licences` folder.

Artmancer is written in Rust. [How it is built](docs/for-developers.md) says more. Its own code is under the [Apache License 2.0](LICENSE); the parts taken from others keep their licences.

## Also by the same maker

[**voxatelier**](https://github.com/0velia/voxatelier) narrates books in your own voice, and makes sound effects and music to go with them. It's also written in Rust, without Python, runs on Windows and Mac, and works offline once you have its models.
