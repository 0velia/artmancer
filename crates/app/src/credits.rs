//! Whose work is in the app. The full licences are beside the program, in `licences`.

use eframe::egui::{self, Align, FontId, Layout, RichText, Sense, Vec2};

use crate::app::{list_height, switch};
use crate::downloads::KREA_NOTICE;
use crate::theme;

/// Name, by whom, what for, licence, page.
type Credit = (&'static str, &'static str, &'static str, &'static str, &'static str);

const CREDITS: [(&str, &[Credit]); 5] = [
    (
        "Models the app can run. It brings none of them along",
        &[
            ("Krea 2", "Krea", KREA_NOTICE, "Code: Apache 2.0", "https://github.com/krea-ai/krea-2"),
            ("MOSS-Image", "OpenMOSS", "Images", "Apache 2.0", "https://github.com/OpenMOSS/MOSS-Image"),
            ("Qwen Image 2.1", "Qwen", "Images. The model is not for commercial use", "Qwen Research License", "https://huggingface.co/Qwen/Qwen-Image-2.1"),
            ("Z-Image", "Tongyi-MAI", "Images", "Apache 2.0", "https://github.com/Tongyi-MAI/Z-Image"),
            ("FLUX.2 Klein", "Black Forest Labs", "Images. The 9B is not for commercial use", "4B: Apache 2.0", "https://github.com/black-forest-labs/flux2"),
            ("SeedVR2", "ByteDance Seed", "Upscale", "Apache 2.0", "https://github.com/ByteDance-Seed/SeedVR"),
            ("Kandinsky ImageSR 2.0", "Kandinsky Lab", "Upscale", "MIT", "https://github.com/kandinskylab/kandinsky-image-sr"),
            ("RTX Video Super Resolution", "NVIDIA", "Upscale for videos, on RTX cards. Part of NVIDIA's Video Effects SDK", "NVIDIA's own licence", "https://docs.nvidia.com/maxine/vfx/latest/index.html"),
            ("MediaPipe Selfie Multiclass", "Google", "Finds people, faces, hair and clothes", "Apache 2.0", "https://ai.google.dev/edge/mediapipe/solutions/vision/image_segmenter"),
            ("MediaPipe Pose Landmarker", "Google", "Finds how people stand, for mannequins", "Apache 2.0", "https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker"),
            ("MediaPipe Hand Landmarker", "Google", "Finds how hands and fingers are held, for mannequins", "Apache 2.0", "https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker"),
            ("MediaPipe Face Landmarker", "Google", "Finds eyes, nose, lips and jaw, for a new face in the Splicer", "Apache 2.0", "https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker"),
            ("BiRefNet", "Peng Zheng and others", "Takes the background away", "MIT", "https://github.com/ZhengPeng7/BiRefNet"),
            ("LaMa", "Roman Suvorov and others", "Paints what was behind something that is taken out", "Apache 2.0", "https://github.com/advimman/lama"),
            ("MobileSAM", "Chaoning Zhang and others, after Meta's Segment Anything", "Finds what you click on", "Apache 2.0", "https://github.com/ChaoningZhang/MobileSAM"),
            ("Qwen3, Qwen3-VL and Qwen3.5", "Qwen", "Reading and writing prompts", "Apache 2.0", "https://github.com/QwenLM"),
            ("MiniMax H3", "MiniMax", "Videos from words. Its own licence applies", "MiniMax H3 Community License", "https://huggingface.co/MiniMaxAI/MiniMax-H3"),
        ],
    ),
    (
        "People who helped to build Artmancer",
        &[
            ("RTX 50 cards", "faiezyacob", "Found out why they gave black images, and made them work", "Apache 2.0", "https://github.com/0velia/artmancer/pull/5"),
            ("AMD cards", "alesys76", "Brought Artmancer to AMD, with stable-diffusion.cpp on Vulkan", "Apache 2.0", "https://github.com/0velia/artmancer/pull/6"),
        ],
    ),
    (
        "Ideas and texts from the ComfyUI community",
        &[
            ("ComfyUI-Pixaroma", "pixaroma", "Styles, instructions for Enhance prompt, Prompt boost, image sizes, the idea to compose a scene", "MIT", "https://github.com/pixaroma/ComfyUI-Pixaroma"),
            ("ComfyUI-Krea2T-Enhancer", "capitan01R", "The method behind Prompt boost", "MIT", "https://github.com/capitan01R/ComfyUI-Krea2T-Enhancer"),
            ("Krea 2 Identity Edit", "conradlocke", "How Krea 2 edits images. Its LoRAs are not part of the app", "See its page", "https://huggingface.co/conradlocke/krea2-identity-edit"),
            ("comfyui-krea2edit", "lbouaraba", "The method behind editing with Krea 2", "Apache 2.0", "https://github.com/lbouaraba/comfyui-krea2edit"),
            ("ComfyUI_VNCCS_Utils", "AHEKOT", "The idea of Studio: layers, cutting out, blending", "MIT", "https://github.com/AHEKOT/ComfyUI_VNCCS_Utils"),
            ("Nougan_Nodes", "Winnougan", "RefMods: the idea and the file format", "MIT", "https://github.com/Winnougan/Nougan_Nodes"),
            ("ComfyUI-CharacterArchitect", "InspectaGadget", "The lists and rules of Character", "MIT", "https://github.com/InspectaGadget/ComfyUI-CharacterArchitect"),
            ("comfyui-identity-forge", "EnragedAntelope", "The archetypes and costumes of Character and Gambit", "MIT", "https://github.com/EnragedAntelope/comfyui-identity-forge"),
            ("SeedVarianceEnhancer", "ChangeTheConstants", "Variety, for Z-Image", "MIT-0", "https://github.com/ChangeTheConstants/SeedVarianceEnhancer"),
            ("KreaSeedVarianceEnhancer", "HARUKI", "Variety for Krea 2", "MIT-0", "https://github.com/harukimix/KreaSeedVarianceEnhancer"),
            ("ComfyUI-Krea-Moodboards-Local", "ANe5s", "Moodboards by Krea, read from your own copy", "Not part of the app", "https://github.com/ANe5s/ComfyUI-Krea-Moodboards-Local"),
        ],
    ),
    (
        "Speed and foundations",
        &[
            ("Comfy Kitchen", "Comfy Org", "Fast int8 layers", "Apache 2.0", "https://github.com/Comfy-Org/comfy-kitchen"),
            ("FlashAttention", "Tri Dao and contributors", "Fast attention", "BSD 3-Clause", "https://github.com/Dao-AILab/flash-attention"),
            ("CUDA libraries", "NVIDIA", "Running on the graphics card", "NVIDIA's own licence", "https://docs.nvidia.com/cuda/eula/index.html"),
            ("CUTLASS", "NVIDIA", "Fast matrix products", "BSD 3-Clause", "https://github.com/NVIDIA/cutlass"),
            ("Candle", "Hugging Face", "Runs the models in Rust", "MIT or Apache 2.0", "https://github.com/huggingface/candle"),
            ("OpenH264", "Cisco", "Writes and reads the video pictures of MiniMax H3 clips", "BSD 2-Clause", "https://github.com/cisco/openh264"),
            ("Diffusers", "Hugging Face", "The code that ours for Qwen Image 2.1, Z-Image, FLUX.2 Klein and MiniMax H3 follows", "Apache 2.0", "https://github.com/huggingface/diffusers"),
            ("MakeHuman", "The MakeHuman team: Data Collection AB, Joel Palmius, Jonas Hauquier", "The body of the mannequin", "CC0 1.0", "https://github.com/makehumancommunity/makehuman"),
            ("Many Rust packages", "their authors", "Everything below the models and the window", "See the licences folder", "https://crates.io"),
            ("egui", "Emil Ernerfeldt and contributors", "The window and everything in it", "MIT or Apache 2.0", "https://github.com/emilk/egui"),
        ],
    ),
    (
        "Look",
        &[
            ("Pixelarticons", "Gerrit Halfmann", "Icons", "MIT", "https://github.com/halfmage/pixelarticons"),
            ("Michroma", "The Michroma Project Authors", "Headlines, also in a heavier version of our own", "SIL Open Font License", "https://github.com/googlefonts/Michroma-font"),
            ("Barlow", "The Barlow Project Authors", "Text", "SIL Open Font License", "https://github.com/jpt/barlow"),
            ("Inter", "The Inter Project Authors", "Letters that Barlow lacks", "SIL Open Font License", "https://github.com/rsms/inter"),
        ],
    ),
];

/// Returns whether one of the switches was pressed. No glass, no switch for it.
pub fn show(ui: &mut egui::Ui, quips: &mut bool, news: &mut bool, glass: Option<&mut bool>) -> bool {
    ui.add_space(6.0);
    ui.label(RichText::new("Artmancer was born from wishes.").font(theme::michroma(18.0)).color(theme::YELLOW));
    ui.label("Its logo is a glass half full.");
    ui.label(theme::muted("Ovelia"));
    ui.add_space(14.0);
    ui.label("This app stands on the work of these people. Thank you.");
    ui.label(theme::muted("Click a name to open its page. The full licences are in the licences folder beside the app."));
    let height = list_height(ui) - 106.0 - if glass.is_some() { 38.0 } else { 0.0 }; // for the lines above and below
    egui::ScrollArea::vertical().id_salt("credits").auto_shrink([false, true]).max_height(height).show(ui, |ui| {
        // Room for the scroll bar, which lies over the list.
        let wide = ui.available_width() - 20.0;
        ui.spacing_mut().item_spacing.y = 2.0;
        for (title, credits) in CREDITS {
            ui.add_space(18.0);
            ui.label(RichText::new(title).font(FontId::proportional(16.0)).color(theme::YELLOW));
            for (name, by, what, licence, page) in credits {
                ui.add_space(10.0);
                ui.allocate_ui_with_layout(Vec2::new(wide, 18.0), Layout::left_to_right(Align::Center), |ui| {
                    let r = ui.add(egui::Label::new(*name).sense(Sense::click()).selectable(false));
                    if r.on_hover_cursor(egui::CursorIcon::PointingHand).on_hover_text(*page).clicked() {
                        ui.ctx().open_url(egui::OpenUrl::new_tab(*page));
                    }
                    ui.label(theme::muted(format!("by {by}")));
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| ui.label(theme::muted(*licence)));
                });
                ui.label(theme::muted(*what));
            }
        }
    });
    ui.add_space(8.0);
    let mut pressed = false;
    ui.horizontal(|ui| {
        pressed = switch(ui, quips, true, "Jokes", "Jokes while a model loads").changed();
        ui.add_space(18.0);
        let r = switch(ui, news, true, "Look for new versions", "Look for a new version at the start");
        pressed |= r.on_hover_text("Asks GitHub for the newest number. Nothing about you or your images is sent, and nothing changes until you say so").changed();
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            if ui.button("Done").clicked() {
                ui.close();
            }
        });
    });
    if let Some(glass) = glass {
        pressed |= switch(ui, glass, true, "Glass", "Your desktop shines through the window, except on full screen. May need a restart").changed();
    }
    pressed
}
