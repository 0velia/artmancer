//! The page of the settings that fetches models, for those who have none yet. The app
//! brings no files of its own: they come from their pages, into its `models` folder.

use std::time::Duration;

use download::{size_text, time_text, Download, Model, Phase, RemoteFile};
use eframe::egui::{self, Align, FontId, Layout, Rect, RichText, Sense, Stroke, Vec2};

use crate::app::{action, list_height, App};
use crate::models::{self, Family, Part};
use crate::{icons, store, theme};

/// Files that belong together, and are useful only together.
struct Set {
    name: &'static str,
    what: &'static str,
    /// The licence in a few words, and where all of it is.
    licence: (&'static str, &'static str),
    repo: &'static str,
    commit: &'static str,
    files: &'static [(Part, &'static str, u64, &'static str)],
}

const UPSCALER_VAE: (Part, &str, u64, &str) = (Part::UpscalerVae, "vae/ema_vae_fp16.safetensors", 501_324_814, "20678548f420d98d26f11442d3528f8b8c94e57ee046ef93dbb7633da8612ca1");
/// Krea's licence asks for these words, and for a filter against what its rules forbid.
pub const KREA_NOTICE: &str = "Krea 2 is licensed under the Krea 2 Community License Agreement. For more information, visit https://krea.ai/krea-2-licensing.";
const KREA_RULES: &str = "https://krea.ai/krea-2-use-policy";
const APACHE: (&str, &str) = ("Apache 2.0, free for any use", "https://www.apache.org/licenses/LICENSE-2.0");
const SEEDVR2: (&str, &str) = ("Comfy-Org/SeedVR2", "df48879708206a403d2a61acd55578c2e80fd233");

const MOSS: (&str, &str) = ("Comfy-Org/MOSS-Image", "6c170adf6af419f9877872ae9c7d397fcb341b99");
const QWEN: (Part, &str, u64, &str) = (Part::MossText, "text_encoders/qwen3.5_9b_int8_convrot.safetensors", 9_748_121_532, "32e3787472f708fa5f83624acbf5ef23f7fc89c439e05065ea57cfe5a97f025a");

const FLUX2_VAE: (Part, &str, u64, &str) = (Part::MossDecoder, "vae/flux2-vae.safetensors", 336_211_292, "868fe7b343cc8f3a19dbcfcafbc3d5f888802be3f89bd81b65b3621a066ce8f3");

const Z_IMAGE: (&str, &str) = ("Comfy-Org/z_image_turbo", "6fc90a3b1b653e935a0d175e260736de25b84df5");
const H3: (&str, &str) = ("Comfy-Org/MiniMax-H3", "7361244d1a5a44bb6d1b3e72b9b2fe3d7bba968e");
const QWEN3: (Part, &str, u64, &str) = (Part::ZImageText, "split_files/text_encoders/qwen_3_4b_fp8_mixed.safetensors", 5_631_994_051, "72450b19758172c5a7273cf7de729d1c17e7f434a104a00167624cba94f68f15");

const FLUX1_VAE: (Part, &str, u64, &str) = (Part::ZImageDecoder, "split_files/vae/ae.safetensors", 335_304_388, "afc8e28272cd15db3919bacdb6918ce9c1ed22e96cb12c4d5ed0fba823529e38");

/// NVIDIA's Video Effects SDK, from NVIDIA's own wheel. Its libraries are unpacked into
/// `models/nvidia_vfx` when it arrives, and the wheel is removed. `Part::Decoder` only
/// tags the file: it is not a model that Settings looks for.
const NVIDIA_VFX_REPO: &str = "nvidia-vfx";
const NVIDIA_VFX_PAGE: &str = "https://pypi.org/project/nvidia-vfx/";
const NVIDIA_VFX_WHEEL: &str = "https://pypi.nvidia.com/nvidia-vfx/nvidia_vfx-0.2.1.0-cp312-abi3-win_amd64.whl";
const NVIDIA_VFX_FILE: (Part, &str, u64, &str) = (
    Part::Decoder,
    "nvidia_vfx/nvidia_vfx-0.2.1.0-cp312-abi3-win_amd64.whl",
    436_607_092,
    "2170cb0ae71e6bfe8524b7945dd21c6a81dbb3cb9292daa803cda2cb38b2f69d",
);

/// Files that some of the sets take from the page of another one.
fn page_of(part: Part) -> Option<(&'static str, &'static str)> {
    match part {
        Part::MossDecoder => Some(MOSS),
        Part::ZImageText => Some(Z_IMAGE),
        _ => None,
    }
}

fn remote(&(part, path, size, sha256): &(Part, &str, u64, &str)) -> RemoteFile {
    RemoteFile {
        path: path.into(),
        size,
        sha256: sha256.into(),
        elsewhere: page_of(part).map(|(r, c)| (r.into(), c.into())),
        url: path.ends_with(".whl").then(|| NVIDIA_VFX_WHEEL.into()),
    }
}

const SETS: [Set; 11] = [
    Set {
        name: "Krea 2 Turbo",
        what: "Everything to make images: model, text encoder and VAE",
        licence: ("Krea 2 Community License. Commercial use below $1 million a year", "https://krea.ai/krea-2-licensing"),
        repo: "Comfy-Org/Krea-2",
        commit: "588feaf955b08b9ac4723eeb751752ab045dba71",
        files: &[
            (Part::Decoder, "vae/qwen_image_vae.safetensors", 253_806_246, "a70580f0213e67967ee9c95f05bb400e8fb08307e017a924bf3441223e023d1f"),
            (Part::TextEncoder, "text_encoders/qwen3vl_4b_int8_convrot.safetensors", 4_858_559_240, "32de113cbf8282b02cbff0794b637b9d6676da09314a1db5a30bcea9bf4ee01c"),
            (Part::ImageModel, "diffusion_models/krea2_turbo_int8_convrot.safetensors", 13_492_686_496, "8e4eeda70dd5037ab1ba2bef6b417f9f901e26093117cf397f741fc1fdaaf3f1"),
        ],
    },
    Set {
        name: "MOSS-Image",
        what: "Another model, for natural photos. Slower than Krea 2. Its text encoder is also a good writer for Enhance prompt",
        licence: APACHE,
        repo: MOSS.0,
        commit: MOSS.1,
        files: &[
            FLUX2_VAE,
            (Part::Moss, "diffusion_models/moss_image_sft_int8_convrot.safetensors", 5_413_698_958, "b4d1475bc7eeffd7b809e82ea13a1fba1fb85c4e18365af3813722faa5c0fe4f"),
            QWEN,
        ],
    },
    Set {
        name: "Z-Image Turbo",
        what: "A small and quick one, for natural photos",
        licence: APACHE,
        repo: Z_IMAGE.0,
        commit: Z_IMAGE.1,
        files: &[
            FLUX1_VAE,
            QWEN3,
            (Part::ZImage, "split_files/diffusion_models/z_image_turbo_int8_convrot.safetensors", 6_201_001_296, "be517ebd47c912a5626a588e1aeea43e6be4a43c0cdcd2b48a2a780d9f358635"),
        ],
    },
    Set {
        name: "FLUX.2 Klein 4B",
        what: "The smallest one, for weaker graphics cards. It takes only 4 steps, and does simple edits too",
        licence: APACHE,
        repo: "black-forest-labs/FLUX.2-klein-4b-fp8",
        commit: "5b4408e59397a4a37ccb46afe426d8ed86379441",
        files: &[
            FLUX2_VAE,
            QWEN3,
            (Part::Klein4, "flux-2-klein-4b-fp8.safetensors", 4_070_624_520, "97ed34fe0567e436200f2faee3939b88f2b5d99f8af2a4dc16532c4245c0ccb6"),
        ],
    },
    Set {
        name: "Qwen Image 2.1 Turbo",
        what: "The best one here for editing images, and for posters and writing in them. Its images differ a lot from seed to seed, so try a few",
        licence: ("Qwen Research License. Not for commercial use", "https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/LICENSE"),
        repo: "Comfy-Org/Qwen-Image-2.1",
        commit: "aacf31a6d48e707f352ecba714cee0680da3479b",
        files: &[
            (Part::Qwen21Decoder, "vae/qwen_image_2.1_vae_bf16.safetensors", 675_509_688, "bb21f7473051e1ac368515dd3f2e15cd44d7a11748ee8823e1ddca3e4876b7c9"),
            (Part::Qwen21, "diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors", 7_256_787_829, "8144a0182964aa8403ad6dbc011db837304167d235161b9aabaa8532e967314c"),
            (Part::Qwen21Text, "text_encoders/qwen3vl_8b_int8_convrot.safetensors", 9_350_798_360, "8bfd0f6e12abf2d2d697ecc888e5e90b0d6741d6708f05799f53afa560452e8f"),
        ],
    },
    Set {
        name: "Qwen3.5 9B",
        what: "Only for Enhance prompt. A larger writer than the text encoder that comes with Krea 2, and it sees reference images too",
        licence: APACHE,
        repo: MOSS.0,
        commit: MOSS.1,
        files: &[QWEN],
    },
    Set {
        name: "SeedVR2 7B",
        what: "For Upscale. Good for most images",
        licence: APACHE,
        repo: SEEDVR2.0,
        commit: SEEDVR2.1,
        files: &[
            UPSCALER_VAE,
            (Part::Upscaler, "diffusion_models/seedvr2_7b_int8_convrot.safetensors", 8_334_897_976, "5aa0d25fc9d35e449b659d0c9a5dcb22e2a4fa04032101b95a39da42b32c1be6"),
        ],
    },
    Set {
        name: "SeedVR2 7B sharp",
        what: "For Upscale. For drawings and clear lines",
        licence: APACHE,
        repo: SEEDVR2.0,
        commit: SEEDVR2.1,
        files: &[
            UPSCALER_VAE,
            (Part::Upscaler, "diffusion_models/seedvr2_7b_sharp_int8_convrot.safetensors", 8_334_897_976, "db48be2f1cc7e36b01a2aa529810f5d9c6a971edd29be225cf1b0eb18d51c366"),
        ],
    },
    Set {
        name: "MiniMax H3",
        what: "Makes short videos from words. Slow, and needs a strong graphics card",
        licence: ("MiniMax H3 Community License", "https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE"),
        repo: H3.0,
        commit: H3.1,
        files: &[
            (Part::H3Vae, "vae/minimax_h3_video_vae_fp16.safetensors", 5_207_808_496, "7c1f131492e7eddacaac9069a61b81bdd39de5cc96561e677c5eab1cdce5e522"),
            (Part::H3AudioVae, "vae/minimax_h3_audio_vae_fp32.safetensors", 605_254_808, "8e505d95dd1561d47abd43d4238fd40d9bb1ae9e147ed0a4cba778d76ae4db48"),
            (Part::H3Text, "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors", 27_141_342_152, "bc2ced0fbea64757fa9acddccfc0b3f4819d1dcf1da6c124d690d368be283923"),
            (Part::H3, "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors", 20_970_379_616, "e889202c41dafb67b10d67b97f0d8541508036a6090af23425a5c2615d03c47a"),
        ],
    },
    Set {
        name: "Kandinsky ImageSR 2.0",
        what: "For Upscale, 2 or 4 times. You choose how much detail it may invent",
        licence: ("MIT, free for any use", "https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0"),
        repo: "kandinskylab/Kandinsky-ImageSR-2.0-INT8-ConvRot",
        commit: "5e70a96166b13154cad9f773d1fc3d66a27f3946",
        files: &[
            FLUX1_VAE,
            (Part::Kandinsky, "Kandinsky-ImageSR-2.0-INT8-ConvRot.safetensors", 4_002_479_920, "0235bdb16fa3c6c1169975b247f70f52127ceecae76b58399955a2172ddaf084"),
        ],
    },
    Set {
        name: "RTX Video Super Resolution",
        what: "For Upscale of videos. Very fast, and only on NVIDIA RTX cards",
        licence: (
            "NVIDIA Software License Agreement. RTX cards only",
            "https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-software-license-agreement/",
        ),
        repo: NVIDIA_VFX_REPO,
        commit: "0.2.1.0",
        files: &[NVIDIA_VFX_FILE],
    },
];

/// The one that is running, or ended without being finished. One at a time is as
/// fast as several, and two of the sets share a file.
#[derive(Default)]
pub struct Downloads {
    now: Option<(usize, Download)>,
}

impl App {
    /// What a set still lacks. Files the user has elsewhere are not fetched again.
    fn lacking(&self, set: &Set) -> Model {
        let has = |part: Part, path: &str| {
            if path.ends_with(".whl") {
                // Once unpacked, its libraries are there and the wheel is gone.
                return nvvfx::installed(&store::models().join(nvvfx::DIR));
            }
            match part {
                Part::Upscaler => self.found.all(part).iter().any(|f| models::is_sharp(f) == path.contains("sharp")),
                _ => !self.found.all(part).is_empty(),
            }
        };
        let files = set.files.iter().filter(|(part, path, ..)| !has(*part, path));
        Model {
            repo: set.repo.into(),
            commit: set.commit.into(),
            files: files.map(remote).collect(),
        }
    }

    /// Call it in every frame: notices when a download has ended.
    pub fn tend_downloads(&mut self, ctx: &egui::Context) {
        let Some((i, d)) = &self.downloads.now else { return };
        if d.running() {
            return ctx.request_repaint_after(Duration::from_millis(250));
        }
        let mut unpack_error = None;
        match d.progress().phase {
            Phase::Done => {
                store::log(&format!("downloaded {}", SETS[*i].name));
                if let Some((_, path, ..)) = SETS[*i].files.iter().find(|f| f.1.ends_with(".whl")) {
                    let models = store::models();
                    let wheel = models.join(path);
                    let dir = models.join(nvvfx::DIR);
                    match nvvfx::install_wheel(&wheel, &dir) {
                        Ok(()) => {
                            store::log(&format!("unpacked the NVIDIA VFX libraries into {}", dir.display()));
                            let _ = std::fs::remove_file(&wheel);
                            self.settings.h3_upscale = true;
                        }
                        Err(e) => {
                            store::log(&format!("the NVIDIA VFX libraries could not be unpacked: {e}"));
                            unpack_error = Some(format!("The RTX upscaler arrived, but could not be unpacked: {e}"));
                        }
                    }
                }
                // Whoever fetches a writer wants it to write, and a model, to use it.
                match SETS[*i].files {
                    [(Part::MossText, path, ..)] => self.settings.writer = Some(store::models().join(path)),
                    files => {
                        let of = Family::ALL.into_iter().find(|k| files.iter().any(|f| f.0 == k.parts()[0]));
                        self.settings.family = of.unwrap_or(self.settings.family);
                    }
                }
                if SETS[*i].files.iter().any(|f| f.0 == Part::Kandinsky) {
                    self.settings.kandinsky = true;
                }
                self.save_settings();
                self.downloads.now = None;
                if let Some(e) = unpack_error {
                    self.notify(e);
                }
                self.look();
            }
            Phase::Paused | Phase::Cancelled => self.downloads.now = None,
            _ => {}
        }
    }

    /// For the main screen, while something is on its way.
    pub fn download_words(&self) -> Option<(String, bool)> {
        #[cfg(debug_assertions)]
        if std::env::var("APP_DEMO").is_ok_and(|m| m == "download") {
            return Some(("42%, about 12 min left".into(), false));
        }
        let (_, d) = self.downloads.now.as_ref()?;
        let p = d.progress();
        let part = (100.0 * p.done as f64 / p.total.max(1) as f64) as u32;
        Some(match (&p.phase, p.seconds_left()) {
            (Phase::Failed(_), _) => (format!("Stopped at {part}%"), true),
            (_, Some(left)) => (format!("{part}%, {}", time_text(left)), false),
            _ => (format!("{part}%"), false),
        })
    }

    pub fn download_settings(&mut self, ui: &mut egui::Ui) {
        ui.label("No models yet? The app can fetch them from their pages on Hugging Face, and the RTX video upscaler from NVIDIA.");
        ui.label(theme::muted("They go into the app's models folder. What you have already is not fetched again."));
        egui::ScrollArea::vertical().id_salt("downloads").max_height(list_height(ui)).show(ui, |ui| {
            for (i, set) in SETS.iter().enumerate() {
                ui.add_space(12.0);
                let (line, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 1.0), Sense::hover());
                ui.painter().hline(line.x_range(), line.center().y, Stroke::new(1.0, theme::LINE));
                ui.add_space(6.0);
                self.download_row(ui, i, set);
            }
        });
        ui.add_space(12.0);
        ui.horizontal(|ui| {
            if action(ui, &icons::FOLDER, "Open the app's models folder", true).clicked() {
                self.open_models_folder();
            }
            if let Some(free) = download::free_space(&store::models()) {
                ui.label(theme::muted(format!("{} free there", size_text(free))));
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if ui.button("Done").clicked() {
                    ui.close();
                }
            });
        });
    }

    fn download_row(&mut self, ui: &mut egui::Ui, i: usize, set: &Set) {
        let lacking = self.lacking(set);
        let status = lacking.status(&store::models());
        let mine = self.downloads.now.as_ref().filter(|(n, _)| *n == i).map(|(_, d)| (d.progress(), d.stopping()));
        let busy = self.downloads.now.as_ref().is_some_and(|(n, d)| *n != i && d.running());
        ui.horizontal(|ui| {
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let button = |ui: &mut egui::Ui, text: String| {
                    let r = ui.add_enabled(!busy, egui::Button::new(RichText::new(text).color(theme::INK)).fill(theme::YELLOW));
                    r.on_disabled_hover_text("One download at a time").clicked()
                };
                match &mine {
                    Some((p, stopping)) if !matches!(p.phase, Phase::Failed(_)) => {
                        let pause = ui.add_enabled(!stopping, egui::Button::new(if *stopping { "Pausing…" } else { "Pause" }));
                        if pause.on_hover_text("Keeps what has arrived").clicked() {
                            if let Some((_, d)) = &self.downloads.now {
                                d.pause();
                            }
                        }
                    }
                    _ if self.looking.is_some() => {
                        ui.label(theme::muted("Looking…"));
                    }
                    _ if status.to_fetch == 0 => {
                        ui.label(RichText::new("You have it").color(theme::YELLOW));
                    }
                    _ => {
                        let text = if status.partial > 0 { "Continue".into() } else { format!("Download {}", size_text(status.to_fetch)) };
                        if button(ui, text) {
                            store::log(&format!("downloading {}, {}", set.name, size_text(status.to_fetch)));
                            self.downloads.now = Some((i, Download::start(&lacking, store::models())));
                        }
                        if status.partial > 0 && ui.add_enabled(!busy, egui::Button::new("Delete")).on_hover_text("Deletes the unfinished file").clicked() {
                            self.downloads.now = None;
                            download::remove_partial(&lacking, &store::models());
                        }
                    }
                }
                ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                    ui.label(RichText::new(set.name).font(FontId::proportional(17.0)));
                });
            });
        });
        ui.label(set.what);
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 14.0;
            ui.label(theme::muted(set.licence.0));
            ui.hyperlink_to(RichText::new("Licence").color(theme::YELLOW), set.licence.1);
            if set.repo == "Comfy-Org/Krea-2" {
                ui.hyperlink_to(RichText::new("Rules").color(theme::YELLOW), KREA_RULES);
            }
            let page = if set.repo == NVIDIA_VFX_REPO { NVIDIA_VFX_PAGE.to_string() } else { lacking.page() };
            ui.hyperlink_to(RichText::new("Model page").color(theme::YELLOW), page.as_str());
        });
        match &mine {
            Some((p, _)) => {
                bar(ui, p.done as f32 / p.total.max(1) as f32);
                let amount = format!("{} of {}", size_text(p.done), size_text(p.total));
                match &p.phase {
                    Phase::Failed(e) => ui.label(RichText::new(e).color(theme::WARN)),
                    Phase::Checking => ui.label(theme::muted("Checking what has arrived…")),
                    Phase::Waiting => ui.label(theme::muted(format!("{amount}. The connection dropped, trying again…"))),
                    _ => {
                        let speed = if p.speed > 0.0 { format!(", {} a second", size_text(p.speed as u64)) } else { String::new() };
                        let left = p.seconds_left().map_or(String::new(), |s| format!(", {}", time_text(s)));
                        ui.label(theme::muted(format!("{amount}{speed}{left}")))
                    }
                };
            }
            None if status.partial > 0 => {
                let all = status.partial + status.to_fetch;
                bar(ui, status.partial as f32 / all as f32);
                ui.label(theme::muted(format!("{} of {} are here", size_text(status.partial), size_text(all))));
            }
            None => {}
        }
    }
}

pub fn bar(ui: &mut egui::Ui, part: f32) {
    ui.add_space(4.0);
    let (rect, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 6.0), Sense::hover());
    ui.painter().rect_filled(rect, 0.0, theme::RAISED);
    ui.painter().rect_filled(Rect::from_min_size(rect.min, Vec2::new(rect.width() * part.clamp(0.0, 1.0), 6.0)), 0.0, theme::YELLOW);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_list_is_sound() {
        for set in SETS {
            let wheel = set.repo == NVIDIA_VFX_REPO;
            if !wheel {
                assert_eq!(set.commit.len(), 40, "{}", set.name);
            }
            for (_, path, size, sha256) in set.files {
                assert!(*size > 100_000_000 && sha256.len() == 64 && sha256.bytes().all(|b| b.is_ascii_hexdigit()), "{path}");
                let ending = if wheel { ".whl" } else { ".safetensors" };
                assert!(path.ends_with(ending) && !path.starts_with('/') && !path.contains(".."), "{path}");
            }
        }
    }

    /// From the real pages: the smallest file whole, and the start of all others.
    /// `cargo test -p app -- --ignored`
    #[test]
    #[ignore = "needs the internet"]
    fn the_pages_have_these_files() {
        let dir = std::env::temp_dir().join(format!("artmancer-pages-{}", std::process::id()));
        for set in SETS {
            for file in set.files {
                let ((_, path, size, _), files) = (file, vec![remote(file)]);
                let d = Download::start(&Model { repo: set.repo.into(), commit: set.commit.into(), files }, dir.clone());
                while d.running() {
                    if *size > 300_000_000 && d.progress().done > 5_000_000 {
                        d.cancel();
                    }
                    std::thread::sleep(Duration::from_millis(50));
                }
                let end = d.progress().phase;
                println!("{path}: {end:?}");
                assert!(matches!(end, Phase::Done | Phase::Cancelled), "{path}: {end:?}");
            }
        }
        std::fs::remove_dir_all(dir).unwrap();
    }
}
