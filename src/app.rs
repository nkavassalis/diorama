//! The window: drop a photo, look around the scene, a few settings.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::Instant;

use eframe::egui_wgpu;

use crate::camera::{self, Direction, Limits, Motion, OrbitCamera};
use crate::gaussians::{Scene, srgb_to_linear};
use crate::infer::{self, Accelerator, Predictor};
use crate::render::{DrawOptions, SplatRenderer};
use crate::sort::{self, Sorter};
use crate::export::{self, Info};
use crate::{is_ply, make_scene, model};

const RESEARCH_NOTICE: &str = "A fun research project, not a product. For non-commercial research use only: the SHARP model is Apple's, under the Apple Machine Learning Research Model License.";

/// What's remembered between runs.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct Settings {
    /// Keep the camera near where the photo was taken.
    pub limit_tilt: bool,
    pub max_tilt_deg: f32,
    /// Hide what the photo didn't see (the smeared edges past its frame).
    pub crop: bool,
    /// sRGB.
    pub background: [u8; 3],
    pub motion: Motion,
    /// Which way Side to side and Swing go.
    pub motion_direction: Direction,
    /// Cycles a second.
    pub motion_speed: f32,
    /// 0..1 of the motion's full range.
    pub motion_amount: f32,
    pub show_settings: bool,
    /// The model license version accepted (0: none).
    pub license_accepted: u32,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            limit_tilt: true,
            max_tilt_deg: 20.0,
            crop: true,
            background: [10, 10, 12],
            motion: Motion::Off,
            motion_direction: Direction::Auto,
            motion_speed: 0.2,
            motion_amount: 0.5,
            show_settings: true,
            license_accepted: 0,
        }
    }
}

impl Settings {
    fn limits(&self) -> Option<Limits> {
        self.limit_tilt.then(|| Limits { max_tilt: self.max_tilt_deg.to_radians() })
    }
}

enum Job {
    /// A photo (with a lens override, 35 mm-equivalent) or a .ply.
    Open(PathBuf, Option<f32>),
    Download,
    Export { input: PathBuf, output: PathBuf, opts: export::Options, cancel: Arc<AtomicBool> },
}

enum Done {
    Scene(PathBuf, anyhow::Result<Scene>),
    Status(String),
    Progress(u64, u64),
    Downloaded(anyhow::Result<()>),
    /// Frames done, total, and now and then a look at the latest one.
    ExportProgress(usize, usize, Option<egui::ColorImage>),
    Exported(PathBuf, anyhow::Result<()>),
}

/// Makes scenes (and downloads the model) on a background thread, keeping the model loaded.
fn spawn_worker(model: Option<PathBuf>, accel: Option<Accelerator>, ctx: egui::Context) -> (Sender<Job>, Receiver<Done>) {
    let (jobs, job_rx) = channel::<Job>();
    let (done_tx, done) = channel();
    std::thread::Builder::new()
        .name("model".into())
        .spawn(move || {
            let mut predictor: Option<Predictor> = None;
            while let Ok(job) = job_rx.recv() {
                let msg = match job {
                    Job::Download => {
                        let tx = done_tx.clone();
                        let c = ctx.clone();
                        let last = std::cell::Cell::new(0u64);
                        let r = model::download(&infer::data_dir(), &|got, total| {
                            // About 500 updates over the whole download.
                            if got - last.get() > total / 500 || got == total {
                                last.set(got);
                                let _ = tx.send(Done::Progress(got, total));
                                c.request_repaint();
                            }
                        });
                        Done::Downloaded(r)
                    }
                    Job::Export { input, output, opts, cancel } => {
                        let tx = done_tx.clone();
                        let c = ctx.clone();
                        let last = std::cell::Cell::new(None::<Instant>);
                        let r = export::run(&input, &output, &opts, &mut predictor, model.as_deref(), accel, &|p| {
                            // Show the newest frame, a few times a second at most.
                            let show = last.get().is_none_or(|t| t.elapsed().as_secs_f32() > 0.25) || p.done == p.total;
                            let img = show.then(|| {
                                last.set(Some(Instant::now()));
                                small_frame(p.frame, p.size)
                            });
                            let _ = tx.send(Done::ExportProgress(p.done, p.total, img.flatten()));
                            c.request_repaint();
                        }, &cancel);
                        Done::Exported(output, r)
                    }
                    Job::Open(path, lens) => {
                        let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                        let msg = if predictor.is_none() && !is_ply(&path) {
                            format!("Loading the model, then {name}…")
                        } else {
                            format!("Making {name} 3D…")
                        };
                        let _ = done_tx.send(Done::Status(msg));
                        ctx.request_repaint();
                        let r = make_scene(&path, lens, &mut predictor, model.as_deref(), accel);
                        let status = match (&predictor, &r) {
                            (Some(p), Ok(_)) if !is_ply(&path) => format!("{name} — {}", p.accelerator),
                            (_, Ok(_)) => name,
                            (_, Err(_)) => String::new(),
                        };
                        let _ = done_tx.send(Done::Status(status));
                        Done::Scene(path, r)
                    }
                };
                if done_tx.send(msg).is_err() {
                    break;
                }
                ctx.request_repaint();
            }
        })
        .expect("spawning model thread");
    (jobs, done)
}

struct Loaded {
    path: PathBuf,
    scene: Arc<Scene>,
    sorter: Sorter,
    camera: OrbitCamera,
    last_sorted: Option<(glam::Vec3, glam::Vec3)>,
    /// The lens slider's value (35 mm-equivalent).
    lens_edit: f32,
}

/// Asking to download the model (and accept its license).
struct ModelDialog {
    /// The file to open once it's there, and whether in the video window.
    pending: Option<(PathBuf, bool)>,
    accept: bool,
}

pub struct App {
    jobs: Sender<Job>,
    done: Receiver<Done>,
    loaded: Option<Loaded>,
    status: String,
    busy: bool,
    settings: Settings,
    model_override: Option<PathBuf>,
    zoom: f32,
    phase: f32,
    last_frame: Instant,
    model_dialog: Option<ModelDialog>,
    download: Option<(u64, u64)>,
    show_about: bool,
    show_license: bool,
    export: Option<ExportDialog>,
    /// The video window is put away while the camera is set up in the main view.
    export_hidden: bool,
    /// Arrow-key photo browsing: the last folder listing (folder, the folder's mtime
    /// when it was scanned, its photos in order), and a step waiting on a listing in
    /// flight (folder, the step asked for). Listings run on a background thread: probing
    /// webps for animation touches every such file, and a cold disk or virus scan can
    /// sit on that for seconds. A cached listing is trusted only while the folder's
    /// mtime is unchanged — it moves when entries are added, removed or renamed, on
    /// Windows, macOS and Linux alike — so an unchanged folder costs one stat per
    /// keypress, and a changed one gets re-listed. (Network and cloud-synced mounts can
    /// lag the mtime; worst case a stale strip until the folder is reopened.)
    strip_cache: Option<(PathBuf, std::time::SystemTime, Vec<PathBuf>)>,
    strip_want: Option<(PathBuf, isize)>,
    strip_tx: Sender<(PathBuf, Option<std::time::SystemTime>, Vec<PathBuf>)>,
    strip_rx: Receiver<(PathBuf, Option<std::time::SystemTime>, Vec<PathBuf>)>,
    ctx: egui::Context,
}

impl App {
    pub fn new(cc: &eframe::CreationContext, file: Option<PathBuf>, model: Option<PathBuf>, accel: Option<Accelerator>, motion: Option<Motion>, export: Option<PathBuf>) -> App {
        let rs = cc.wgpu_render_state.as_ref().expect("wgpu backend");
        let renderer = SplatRenderer::new(&rs.device, rs.target_format);
        rs.renderer.write().callback_resources.insert(renderer);
        log::info!("display on {} ({:?})", rs.adapter.get_info().name, rs.adapter.get_info().backend);
        let mut settings: Settings = cc.storage.and_then(|s| eframe::get_value(s, eframe::APP_KEY)).unwrap_or_default();
        if let Some(m) = motion {
            settings.motion = m;
        }
        let (jobs, done) = spawn_worker(model.clone(), accel, cc.egui_ctx.clone());
        let (strip_tx, strip_rx) = channel();
        let mut app = App {
            jobs,
            done,
            loaded: None,
            status: String::new(),
            busy: false,
            settings,
            model_override: model,
            zoom: 1.0,
            phase: 0.0,
            last_frame: Instant::now(),
            model_dialog: None,
            download: None,
            show_about: false,
            show_license: false,
            export: None,
            export_hidden: false,
            strip_cache: None,
            strip_want: None,
            strip_tx,
            strip_rx,
            ctx: cc.egui_ctx.clone(),
        };
        if let Some(f) = file {
            app.open(f, None);
        }
        if let Some(f) = export {
            app.start_export(Some(f));
        }
        app
    }

    fn have_model(&self) -> bool {
        infer::find_model(self.model_override.as_deref()).is_some_and(|p| p.exists())
    }

    /// Opens a photo or .ply as a scene; a video or animated GIF goes to the video window.
    fn open(&mut self, path: PathBuf, lens: Option<f32>) {
        if export::is_clip_file(&path) {
            self.start_export(Some(path));
            return;
        }
        if !is_ply(&path) && !self.have_model() {
            self.ask_for_model(Some((path, false)));
            return;
        }
        self.busy = true;
        let _ = self.jobs.send(Job::Open(path, lens));
    }

    fn ask_for_model(&mut self, pending: Option<(PathBuf, bool)>) {
        let accept = self.settings.license_accepted >= model::LICENSE_VERSION;
        self.model_dialog = Some(ModelDialog { pending, accept });
    }

    /// Takes one arrow-key step through the still photos in `dir`, in alphabetical order.
    /// Navigates straight away from the cached listing; if this folder hasn't been listed
    /// yet, lists it on a background thread and takes the step when the listing lands —
    /// never a filesystem call on the UI thread. Only non-empty listings are cached: an
    /// empty one means the *current file* isn't a still photo (an animated webp), which
    /// says nothing about the folder, so the next photo opened there gets listed afresh.
    fn strip_step(&mut self, dir: &Path, step: isize) {
        if self.busy {
            return;
        }
        let Some(l) = &self.loaded else { return };
        if l.path.parent() != Some(dir) {
            return;
        }
        // Cheap extension check first: a .ply showing gets no strip, and we shouldn't
        // spawn a thread per keypress to find that out.
        if !l.path.extension().is_some_and(|e| PHOTO_EXTS.contains(&e.to_string_lossy().to_ascii_lowercase().as_str())) {
            return;
        }
        let (current, here) = (l.path.clone(), l.path.file_name().map(|n| n.to_os_string()));
        let Some(here) = here else { return };
        // The cache is only good while the folder's mtime says nothing moved.
        let mtime = dir_mtime(dir);
        let fresh = self.strip_cache.as_ref().filter(|(c, m, _)| c == dir && Some(*m) == mtime);
        let next = fresh.and_then(|(_, _, photos)| {
            let i = photos.iter().position(|p| p.file_name() == Some(here.as_os_str()))?;
            photos.get(i.checked_add_signed(step)?).cloned()
        });
        let checked = fresh.is_some() || self.strip_want.as_ref().is_some_and(|(w, _)| w == dir);
        if let Some(next) = next {
            self.open(next, None);
            return;
        }
        if checked {
            return; // Checked this folder already, or a listing of it is in flight.
        }
        self.strip_want = Some((dir.to_path_buf(), step));
        let (tx, egui_ctx) = (self.strip_tx.clone(), self.ctx.clone());
        let dir = dir.to_path_buf();
        std::thread::Builder::new()
            .name("folder-list".into())
            .spawn(move || {
                // The mtime before the scan: if something changes mid-scan, the cached
                // mtime is the older one and the next keypress re-lists, self-healing.
                let mtime = dir_mtime(&dir);
                let photos = photo_strip(&dir, &current).map(|(p, _)| p).unwrap_or_default();
                let _ = tx.send((dir, mtime, photos));
                egui_ctx.request_repaint();
            })
            .expect("spawning folder-list thread");
    }

    fn show_scene(&mut self, frame: &eframe::Frame, path: PathBuf, scene: Scene) {
        let rs = frame.wgpu_render_state().expect("wgpu backend");
        let camera = OrbitCamera::new(scene.focus_depth(), self.settings.limits());
        let positions: Arc<Vec<[f32; 3]>> = Arc::new(scene.splats.iter().map(|s| s.pos).collect());
        let v = camera.view((1, 1), scene.image_size, scene.focal_px, 1.0);
        let order = sort::sort(&positions, v.position, v.forward);
        {
            let mut r = rs.renderer.write();
            let sr: &mut SplatRenderer = r.callback_resources.get_mut().unwrap();
            // Free the old scene first: big scenes take a lot of GPU memory.
            sr.clear_scene();
            sr.set_scene(&rs.device, &scene.splats, &order);
        }
        self.zoom = 1.0;
        let lens_edit = scene.lens.map_or(30.0, |l| l.0);
        self.loaded = Some(Loaded { path, scene: Arc::new(scene), sorter: Sorter::new(positions), camera, last_sorted: None, lens_edit });
    }

    fn save_ply(&mut self) {
        let Some(l) = &self.loaded else { return };
        let name = l.path.file_stem().map(|s| format!("{}.ply", s.to_string_lossy())).unwrap_or_else(|| "scene.ply".into());
        if let Some(path) = rfd::FileDialog::new().add_filter("Gaussian splats", &["ply"]).set_file_name(name).save_file() {
            self.status = match l.scene.save_ply(&path) {
                Ok(()) => format!("Saved {}", path.display()),
                Err(e) => format!("Couldn't save: {e:#}"),
            };
        }
    }

    fn poll_worker(&mut self, frame: &eframe::Frame) {
        while let Ok(d) = self.done.try_recv() {
            match d {
                Done::Status(s) => self.status = s,
                Done::Progress(got, total) => self.download = Some((got, total)),
                Done::ExportProgress(d, t, img) => {
                    if let Some(e) = &mut self.export {
                        e.progress = (d, t);
                        if let Some(img) = img {
                            match &mut e.rendered {
                                Some(tex) => tex.set(img, egui::TextureOptions::LINEAR),
                                None => e.rendered = Some(self.ctx.load_texture("export-rendered", img, egui::TextureOptions::LINEAR)),
                            }
                        }
                    }
                }
                Done::Exported(path, r) => {
                    self.busy = false;
                    if let Some(e) = &mut self.export {
                        e.running = None;
                        e.result = Some(r.map(|()| path.clone()).map_err(|e| format!("{e:#}")));
                    }
                }
                Done::Downloaded(r) => {
                    self.download = None;
                    self.busy = false;
                    match r {
                        Ok(()) => {
                            self.status = "Model downloaded".into();
                            match self.model_dialog.take().and_then(|d| d.pending) {
                                Some((p, true)) => self.start_export(Some(p)),
                                Some((p, false)) => self.open(p, None),
                                None => {}
                            }
                        }
                        Err(e) => {
                            log::error!("{e:#}");
                            self.status = format!("Couldn't download the model: {e:#}");
                            self.model_dialog = None;
                        }
                    }
                }
                Done::Scene(path, r) => {
                    self.busy = false;
                    match r {
                        Ok(scene) => self.show_scene(frame, path, scene),
                        Err(e) => {
                            log::error!("{}: {e:#}", path.display());
                            self.status = format!("Couldn't open {}: {e:#}", path.display());
                        }
                    }
                }
            }
        }
    }

    fn top_bar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            if ui.button("📂 Open…").on_hover_text("A photo becomes a 3D scene; a video or animated GIF opens in Make a video").clicked()
                && let Some(p) = pick_any()
            {
                self.open(p, None);
            }
            if self.export.is_some() && self.export_hidden {
                let back = egui::Button::new(egui::RichText::new("🎬 Back to Make a video").color(egui::Color32::WHITE)).fill(egui::Color32::from_rgb(40, 110, 200));
                if ui.add(back).on_hover_text("Set the camera up here (drag, pan, zoom), then go back: the video starts from this view").clicked() {
                    self.export_hidden = false;
                }
                ui.label(egui::RichText::new("Set up the camera, then go back").weak());
            } else if ui
                .button("🎬 Make a video…")
                .on_hover_text("Render the camera moving through a photo, or through every frame of a video or GIF, to an MP4 or GIF. With a photo open, it starts from the view you've set up here.")
                .clicked()
            {
                self.start_export(None);
            }
            ui.separator();
            ui.add_enabled_ui(self.loaded.is_some(), |ui| {
                if ui.button("💾 Save .ply…").on_hover_text("Save the 3D Gaussians for other splat viewers").clicked() {
                    self.save_ply();
                }
                if ui.button("↺ Reset view").on_hover_text("Or double-click the scene").clicked()
                    && let Some(l) = &mut self.loaded
                {
                    l.camera.reset();
                    self.zoom = 1.0;
                }
            });
            ui.separator();
            egui::ComboBox::from_id_salt("motion").selected_text(format!("Motion: {}", self.settings.motion.label())).show_ui(ui, |ui| {
                for m in Motion::ALL {
                    ui.selectable_value(&mut self.settings.motion, m, m.label());
                }
            });
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.toggle_value(&mut self.settings.show_settings, "⚙ Settings").on_hover_text("Show or hide the settings panel");
                if ui.button("About").clicked() {
                    self.show_about = true;
                }
                ui.separator();
                if let Some((got, total)) = self.download {
                    ui.add(
                        egui::ProgressBar::new(got as f32 / total.max(1) as f32)
                            .desired_width(240.0)
                            .text(format!("Downloading the model: {:.0} / {:.0} MB", got as f64 / 1e6, total as f64 / 1e6)),
                    );
                } else {
                    ui.add(egui::Label::new(&self.status).truncate());
                    if self.busy || self.strip_want.is_some() {
                        ui.spinner();
                    }
                }
            });
        });
    }

    fn settings_panel(&mut self, ui: &mut egui::Ui) {
        let s = &mut self.settings;
        ui.add_space(4.0);
        ui.heading("View");
        let mut limits_changed = ui
            .checkbox(&mut s.limit_tilt, "Stay near the photo's viewpoint")
            .on_hover_text("SHARP only sees what the photo shows; far from where it was taken, the scene falls apart.")
            .changed();
        ui.add_enabled_ui(s.limit_tilt, |ui| {
            limits_changed |= ui.add(egui::Slider::new(&mut s.max_tilt_deg, 5.0..=45.0).suffix("°").text("max tilt")).changed();
        });
        ui.checkbox(&mut s.crop, "Hide what the photo didn't see")
            .on_hover_text("Leaves out the smeared splats past the photo's edges.");
        ui.horizontal(|ui| {
            ui.color_edit_button_srgb(&mut s.background);
            ui.label("Background");
        });

        ui.add_space(8.0);
        ui.heading("Motion");
        egui::ComboBox::from_id_salt("motion-panel").selected_text(s.motion.label()).show_ui(ui, |ui| {
            for m in Motion::ALL {
                ui.selectable_value(&mut s.motion, m, m.label());
            }
        });
        direction_combo(ui, "direction-panel", s.motion, &mut s.motion_direction, self.loaded.as_ref().map(|l| l.scene.image_size));
        ui.add_enabled_ui(s.motion != Motion::Off, |ui| {
            ui.add(egui::Slider::new(&mut s.motion_speed, 0.02..=1.0).logarithmic(true).text("speed").custom_formatter(|v, _| format!("{:.1} s a cycle", 1.0 / v)));
            ui.add(egui::Slider::new(&mut s.motion_amount, 0.05..=1.0).text("amount").fixed_decimals(2));
        });

        if let Some(l) = &mut self.loaded {
            if limits_changed {
                l.camera.set_limits(s.limits());
            }
            if let Some((mm, from_exif)) = l.scene.lens {
                ui.add_space(8.0);
                ui.heading("Lens");
                ui.label(if from_exif { format!("The photo says {mm:.0} mm (35 mm-equivalent).") } else { format!("{mm:.0} mm (35 mm-equivalent): a guess, the photo doesn't say.") })
                    .on_hover_text("SHARP needs the lens to get depth right: a wrong one stretches or squashes the scene.");
                ui.add(egui::Slider::new(&mut l.lens_edit, 12.0..=200.0).logarithmic(true).suffix(" mm"));
                let path = l.path.clone();
                let lens = l.lens_edit;
                let changed = (lens - mm).abs() > 0.5;
                if ui.add_enabled(changed && !self.busy, egui::Button::new("Remake with this lens")).clicked() {
                    self.busy = true;
                    let _ = self.jobs.send(Job::Open(path, Some(lens)));
                }
            }
        }
    }

    fn model_dialog(&mut self, ctx: &egui::Context) {
        let Some(d) = &mut self.model_dialog else { return };
        let downloading = self.download.is_some();
        let mut close = false;
        let mut start = false;
        egui::Window::new("Get the SHARP model")
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .default_width(560.0)
            .show(ctx, |ui| {
                ui.label(format!(
                    "Diorama makes the 3D scene with Apple's SHARP model. It isn't included; it's a {:.1} GB download (an ONNX conversion of Apple's weights, from Hugging Face).",
                    model::total_size() as f64 / 1e9
                ));
                ui.add_space(6.0);
                ui.label(egui::RichText::new("The model is licensed for non-commercial research use only.").strong());
                ui.add_space(4.0);
                egui::ScrollArea::vertical().max_height(260.0).show(ui, |ui| {
                    ui.add(egui::Label::new(egui::RichText::new(model::license_reflowed()).small()).wrap());
                });
                ui.add_space(6.0);
                ui.add_enabled(!downloading, egui::Checkbox::new(&mut d.accept, "I accept the Apple Machine Learning Research Model License Agreement and will use the model for research purposes only."));
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    if downloading {
                        ui.spinner();
                        ui.label("Downloading…");
                    } else {
                        if ui.add_enabled(d.accept, egui::Button::new("Download")).clicked() {
                            start = true;
                        }
                        if ui.button("Cancel").clicked() {
                            close = true;
                        }
                    }
                });
            });
        if start {
            self.settings.license_accepted = model::LICENSE_VERSION;
            self.busy = true;
            self.download = Some((0, model::total_size()));
            let _ = self.jobs.send(Job::Download);
        }
        if close {
            self.model_dialog = None;
        }
    }

    fn about(&mut self, ctx: &egui::Context) {
        let mut open = self.show_about;
        egui::Window::new("About Diorama").open(&mut open).collapsible(false).resizable(false).default_width(480.0).show(ctx, |ui| {
            ui.label(format!("Diorama {}", env!("CARGO_PKG_VERSION")));
            ui.label("Drop in a photo, get a 3D scene you can tilt and move. Drop in a video, get it back with the camera moving through it.");
            ui.add_space(6.0);
            ui.label(egui::RichText::new("A fun research project").strong());
            ui.label("Diorama is an experiment in running a research model natively on a home GPU, made for fun and curiosity. It isn't a product: no support, no guarantees, rough edges included.");
            ui.add_space(6.0);
            ui.label(egui::RichText::new("Research use only").strong());
            ui.label(
                "The 3D scenes come from SHARP, Apple's research model (github.com/apple-aiml-research/ml-sharp). \
                 Its license allows non-commercial scientific research use only: not commercial use, products or services. \
                 Diorama itself is open source (MIT or Apache-2.0), but using it means using the model under that license.",
            );
            ui.add_space(4.0);
            ui.label(egui::RichText::new(model::ATTRIBUTION).italics());
            ui.label("Diorama runs an ONNX conversion of the model in float16; it computes the same thing, at lower precision. Apple doesn't endorse Diorama.");
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                if ui.button("Model license…").clicked() {
                    self.show_license = true;
                }
                ui.hyperlink_to("Diorama on GitHub", env!("CARGO_PKG_REPOSITORY"));
                ui.hyperlink_to("SHARP", "https://github.com/apple-aiml-research/ml-sharp");
            });
            ui.add_space(4.0);
            ui.label(egui::RichText::new("Also built on ONNX Runtime, DirectML, wgpu and egui; see licenses\\THIRD-PARTY.txt.").small());
        });
        self.show_about = open;
        let mut open = self.show_license;
        egui::Window::new("Apple Machine Learning Research Model License").open(&mut open).default_size([620.0, 480.0]).show(ctx, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| {
                ui.add(egui::Label::new(egui::RichText::new(model::license_reflowed()).small()).wrap());
            });
        });
        self.show_license = open;
    }
}

impl eframe::App for App {
    fn save(&mut self, storage: &mut dyn eframe::Storage) {
        eframe::set_value(storage, eframe::APP_KEY, &self.settings);
    }

    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        let ctx = &ui.ctx().clone();
        self.poll_worker(frame);
        let dropped: Vec<PathBuf> = ctx.input(|i| i.raw.dropped_files.iter().map(|f| f.path().to_path_buf()).filter(|p| !p.as_os_str().is_empty()).collect());
        if let Some(p) = dropped.into_iter().next() {
            self.open(p, None);
        }
        // A folder listing from the background thread: cache it (only a non-empty one —
        // see strip_step), and take the step the arrow key asked for while it was in
        // flight. A listing for a folder the user has left doesn't touch the pending
        // step, which belongs to the folder they're in now.
        while let Ok((dir, mtime, photos)) = self.strip_rx.try_recv() {
            let wanted = self.strip_want.as_ref().filter(|(w, _)| *w == dir).map(|(_, step)| *step);
            let listed = !photos.is_empty() && mtime.is_some();
            if listed {
                self.strip_cache = Some((dir.clone(), mtime.unwrap(), photos));
            }
            if let Some(step) = wanted {
                self.strip_want = None;
                if listed {
                    self.strip_step(&dir, step);
                }
            }
        }
        // Arrow keys walk through the photos in the current photo's folder, in
        // alphabetical order. Not while busy, while the video window is around, while a
        // text field or drag value has the keyboard, or on a .ply or a clip's setup frame.
        if !self.busy && self.export.is_none() && self.model_dialog.is_none() && ctx.memory(|m| m.focused().is_none()) {
            let step = ctx.input(|i| {
                if i.key_pressed(egui::Key::ArrowLeft) {
                    Some(-1isize)
                } else if i.key_pressed(egui::Key::ArrowRight) {
                    Some(1isize)
                } else {
                    None
                }
            });
            if let Some(step) = step
                && let Some(dir) = self.loaded.as_ref().and_then(|l| l.path.parent()).map(|d| d.to_path_buf())
            {
                self.strip_step(&dir, step);
            }
        }
        let now = Instant::now();
        let dt = (now - self.last_frame).as_secs_f32().min(0.1);
        self.last_frame = now;

        egui::Panel::top("bar").show(ui, |ui| self.top_bar(ui));
        egui::Panel::bottom("notice").show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new(RESEARCH_NOTICE).small().weak());
                if ui.small_button("Details").clicked() {
                    self.show_about = true;
                }
            });
        });
        let mut show = self.settings.show_settings;
        let mut hide = false;
        egui::Panel::right("settings").resizable(true).default_size(270.0).size_range(220.0..=440.0).show_collapsible(ui, &mut show, |ui| {
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("Settings").strong());
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    hide = ui.small_button("»").on_hover_text("Hide the panel (⚙ Settings brings it back)").clicked();
                });
            });
            ui.separator();
            egui::ScrollArea::vertical().show(ui, |ui| self.settings_panel(ui));
        });
        self.settings.show_settings = show && !hide;
        self.model_dialog(ctx);
        self.about(ctx);
        self.export_dialog(ctx);

        let settings = self.settings.clone();
        egui::CentralPanel::default().frame(egui::Frame::NONE).show(ui, |ui| {
            let rect = ui.max_rect();
            let response = ui.allocate_rect(rect, egui::Sense::click_and_drag());
            let Some(l) = &mut self.loaded else {
                let mut pick = false;
                let mut video = false;
                let have_model = self.have_model();
                let busy = self.busy;
                ui.scope_builder(egui::UiBuilder::new().max_rect(egui::Rect::from_center_size(rect.center(), egui::vec2(560.0, 260.0))), |ui| {
                    ui.vertical_centered(|ui| {
                        if busy {
                            ui.spinner();
                            ui.label(egui::RichText::new("Working…").size(22.0).color(egui::Color32::GRAY));
                            return;
                        }
                        ui.label(egui::RichText::new("Drop a photo or a video here").size(26.0).color(egui::Color32::GRAY));
                        ui.add_space(8.0);
                        ui.label(egui::RichText::new("A photo becomes a 3D scene you can tilt and move.\nA video or GIF becomes a new video, with the camera moving through every frame.").weak());
                        ui.add_space(14.0);
                        let w = 330.0;
                        ui.horizontal(|ui| {
                            ui.add_space(((ui.available_width() - w) / 2.0).max(0.0));
                            pick = ui.add(egui::Button::new(egui::RichText::new("📂 Open a photo…").size(16.0)).min_size(egui::vec2(160.0, 34.0))).clicked();
                            video = ui.add(egui::Button::new(egui::RichText::new("🎬 Make a video…").size(16.0)).min_size(egui::vec2(160.0, 34.0))).clicked();
                        });
                        ui.add_space(14.0);
                        if !have_model {
                            ui.label(egui::RichText::new(format!("The first time, Diorama downloads Apple's SHARP model ({:.1} GB).", model::total_size() as f64 / 1e9)).small().weak());
                        }
                        ui.label(egui::RichText::new("A fun research project: not a product, and the model is for non-commercial research only.").small().weak());
                    });
                });
                if pick && let Some(p) = pick_any() {
                    self.open(p, None);
                }
                if video {
                    self.start_export(None);
                }
                return;
            };
            let ppp = ctx.pixels_per_point();
            let size = ((rect.width() * ppp).round() as u32, (rect.height() * ppp).round() as u32);
            if size.0 == 0 || size.1 == 0 {
                return;
            }
            // Drag to orbit, right/middle drag to pan, scroll to move in, ctrl+scroll to zoom.
            let d = response.drag_delta();
            let scale = 2.0 / rect.height();
            if response.dragged_by(egui::PointerButton::Primary) {
                l.camera.orbit(-d.x * scale, d.y * scale);
            }
            if response.dragged_by(egui::PointerButton::Secondary) || response.dragged_by(egui::PointerButton::Middle) {
                l.camera.pan(-d.x * scale * 0.5 / self.zoom, -d.y * scale * 0.5 / self.zoom);
            }
            if response.double_clicked() {
                l.camera.reset();
                self.zoom = 1.0;
            }
            if response.hovered() {
                let (scroll, zoom_key) = ctx.input(|i| (i.smooth_scroll_delta.y, i.modifiers.command));
                if scroll != 0.0 {
                    if zoom_key {
                        self.zoom = (self.zoom * (scroll * 0.002).exp()).clamp(0.5, 4.0);
                    } else {
                        l.camera.dolly(scroll * 0.002);
                    }
                }
            }
            let mut cam = l.camera;
            if settings.motion != Motion::Off {
                self.phase = (self.phase + dt * settings.motion_speed * std::f32::consts::TAU) % (std::f32::consts::TAU * 1000.0);
                cam = cam.animated(settings.motion, self.phase, settings.motion_amount, settings.motion_direction.angle(l.scene.image_size));
                ctx.request_repaint();
            }
            let scene = &l.scene;
            let view = cam.view(size, scene.image_size, scene.focal_px, self.zoom);

            // Re-sort when the view moves; draw with the newest order meanwhile.
            let key = (view.position, view.forward);
            if l.last_sorted.is_none_or(|(p, f)| p.distance(key.0) > 1e-4 || f.dot(key.1) < 0.999_999) {
                l.sorter.request(key.0, key.1);
                l.last_sorted = Some(key);
            }
            if let Some(order) = l.sorter.latest() {
                let rs = frame.wgpu_render_state().unwrap();
                let r = rs.renderer.read();
                let sr: &SplatRenderer = r.callback_resources.get().unwrap();
                sr.set_order(&rs.queue, &order);
                ctx.request_repaint();
            }
            let opts = DrawOptions {
                background: settings.background.map(|c| srgb_to_linear(c as f32 / 255.0)),
                crop: settings.crop.then(|| {
                    let (w, h) = scene.image_size;
                    [w as f32 / (2.0 * scene.focal_px), h as f32 / (2.0 * scene.focal_px)]
                }),
            };
            ui.painter().add(egui_wgpu::Callback::new_paint_callback(rect, SplatCallback { view, opts }));
        });
    }
}

struct SplatCallback {
    view: camera::View,
    opts: DrawOptions,
}

impl egui_wgpu::CallbackTrait for SplatCallback {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen: &egui_wgpu::ScreenDescriptor,
        encoder: &mut wgpu::CommandEncoder,
        resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        let r: &mut SplatRenderer = resources.get_mut().unwrap();
        r.draw(device, queue, encoder, &self.view, &self.opts);
        Vec::new()
    }

    fn paint(&self, _info: egui::PaintCallbackInfo, pass: &mut wgpu::RenderPass<'static>, resources: &egui_wgpu::CallbackResources) {
        let r: &SplatRenderer = resources.get().unwrap();
        r.composite(pass);
    }
}

// ---------------------------------------------------------------- export

const OUTPUT_WIDTHS: [u32; 6] = [0, 480, 720, 1080, 1280, 1920];

/// The "Export video" window.
struct ExportDialog {
    input: PathBuf,
    info: Result<Info, String>,
    /// For clips: the part to use (seconds).
    start: f32,
    end: f32,
    /// For photos: length (seconds) and frames a second.
    seconds: f32,
    fps: f32,
    /// For clips: at most this many frames a second (0: as the clip).
    max_fps: f32,
    gif: bool,
    /// 0: the source's (up to 1280).
    width: u32,
    lens: Option<f32>,
    /// Previews of the start and end frames.
    thumbs: [Option<egui::TextureHandle>; 2],
    thumb_tx: Sender<(usize, egui::ColorImage)>,
    thumb_rx: Receiver<(usize, egui::ColorImage)>,
    /// The trimmed part, playing on a loop: frames so far, their rate, which request.
    loop_frames: Vec<egui::TextureHandle>,
    loop_fps: f32,
    loop_gen: u64,
    loop_cancel: Option<Arc<AtomicBool>>,
    loop_tx: Sender<(u64, egui::ColorImage)>,
    loop_rx: Receiver<(u64, egui::ColorImage)>,
    loop_started: Instant,
    /// Start from the main view's camera (else straight on).
    use_view: bool,
    /// For a clip: its first frame, saved to set the camera up on in the main view.
    setup_frame: Option<PathBuf>,
    running: Option<Arc<AtomicBool>>,
    /// The latest frame made, while exporting.
    rendered: Option<egui::TextureHandle>,
    progress: (usize, usize),
    started: Instant,
    result: Option<Result<PathBuf, String>>,
}

impl ExportDialog {
    fn new(input: PathBuf, lens: Option<f32>, ctx: &egui::Context) -> ExportDialog {
        let info = export::probe(&input).map_err(|e| format!("{e:#}"));
        let (thumb_tx, thumb_rx) = channel();
        let (loop_tx, loop_rx) = channel();
        let end = info.as_ref().map_or(0.0, |i| i.duration);
        let gif = input.extension().is_some_and(|e| e.eq_ignore_ascii_case("gif"));
        let mut d = ExportDialog {
            input,
            info,
            start: 0.0,
            end,
            seconds: 5.0,
            fps: 30.0,
            max_fps: 0.0,
            gif,
            width: 0,
            lens,
            thumbs: [None, None],
            thumb_tx,
            thumb_rx,
            loop_frames: Vec::new(),
            loop_fps: 12.0,
            loop_gen: 0,
            loop_cancel: None,
            loop_tx,
            loop_rx,
            loop_started: Instant::now(),
            use_view: true,
            setup_frame: None,
            running: None,
            rendered: None,
            progress: (0, 0),
            started: Instant::now(),
            result: None,
        };
        d.request_thumb(0, ctx);
        if d.is_clip() {
            d.request_thumb(1, ctx);
            d.request_loop(ctx);
        }
        d
    }

    /// (Re)starts loading the looping preview of start..end.
    fn request_loop(&mut self, ctx: &egui::Context) {
        let Ok(info) = self.info.clone() else { return };
        if let Some(c) = self.loop_cancel.take() {
            c.store(true, Ordering::Relaxed);
        }
        self.loop_gen += 1;
        self.loop_frames.clear();
        self.loop_started = Instant::now();
        let span = (self.end - self.start).max(0.05);
        // Up to 15 frames a second, and at most about 240 frames.
        self.loop_fps = info.fps.min(15.0).min(240.0 / span).max(1.0);
        let cancel = Arc::new(AtomicBool::new(false));
        self.loop_cancel = Some(cancel.clone());
        let (path, tx, ctx, generation, start, end, fps) = (self.input.clone(), self.loop_tx.clone(), ctx.clone(), self.loop_gen, self.start, self.end, self.loop_fps);
        std::thread::spawn(move || {
            let r = export::preview(&path, &info, start, end, (PREVIEW_W as u32 * 3 / 2, PREVIEW_H as u32 * 3 / 2), fps, &cancel, &mut |img| {
                let ci = egui::ColorImage::from_rgb([img.width() as usize, img.height() as usize], img.as_raw());
                ctx.request_repaint();
                tx.send((generation, ci)).is_ok()
            });
            if let Err(e) = r {
                log::warn!("preview: {e:#}");
            }
        });
    }

    fn stop_preview(&self) {
        if let Some(c) = &self.loop_cancel {
            c.store(true, Ordering::Relaxed);
        }
    }

    fn is_clip(&self) -> bool {
        self.info.as_ref().is_ok_and(|i| i.is_clip())
    }

    /// Fetches the preview for the start (0) or end (1) frame in the background.
    fn request_thumb(&self, which: usize, ctx: &egui::Context) {
        let Ok(info) = self.info.clone() else { return };
        if info.kind == export::Kind::Ply {
            return;
        }
        // The last frame is just before the end.
        let t = if which == 0 { self.start } else { (self.end - 0.05).max(self.start) };
        let (path, tx, ctx) = (self.input.clone(), self.thumb_tx.clone(), ctx.clone());
        std::thread::spawn(move || {
            if let Ok(img) = export::thumbnail(&path, &info, t, if info.is_clip() { (240, 160) } else { (PREVIEW_W as u32 * 2, PREVIEW_H as u32 * 2) }) {
                let ci = egui::ColorImage::from_rgb([img.width() as usize, img.height() as usize], img.as_raw());
                let _ = tx.send((which, ci));
                ctx.request_repaint();
            }
        });
    }

    /// How many frames, and roughly how long it'll take.
    fn estimate(&self, speed: f32) -> (usize, f32) {
        let Ok(info) = &self.info else { return (0, 0.0) };
        if info.is_clip() {
            let fps = export::clip_fps(info, (self.max_fps > 0.0).then_some(self.max_fps));
            let n = ((self.end - self.start).max(0.0) * fps).round() as usize;
            (n, n as f32 * 0.7)
        } else {
            let cycles = (self.seconds * speed).round().max(1.0);
            let n = (cycles / speed * self.fps).round() as usize;
            (n, 2.0 + n as f32 * 0.03)
        }
    }
}

const PREVIEW_W: f32 = 520.0;
const PREVIEW_H: f32 = 300.0;
const VIDEO_EXTS: &[&str] = &["mp4", "mov", "m4v", "mkv", "webm", "avi", "wmv", "mpg", "mpeg", "ts", "mts", "3gp"];
const PHOTO_EXTS: &[&str] = &["jpg", "jpeg", "png", "webp", "bmp", "tif", "tiff"];

/// A folder's modification time: it moves when entries are added, removed or renamed.
/// None if the folder can't be stat'd (gone, or a filesystem that won't say).
fn dir_mtime(dir: &Path) -> Option<std::time::SystemTime> {
    std::fs::metadata(dir).ok().and_then(|md| md.modified().ok())
}

/// The still photos in `dir` in alphabetical order (case-insensitive), and where
/// `current` sits in that list. None if `current` isn't itself a still photo — videos,
/// animated GIFs/WebPs and .plys have their own flow and don't get arrow-key browsing.
fn photo_strip(dir: &Path, current: &Path) -> Option<(Vec<PathBuf>, usize)> {
    let is_photo = |p: &Path| match p.extension().map(|e| e.to_string_lossy().to_ascii_lowercase()) {
        Some(e) => PHOTO_EXTS.contains(&e.as_str()) && !export::is_clip_file(p),
        None => false,
    };
    if !is_photo(current) {
        return None;
    }
    let mut photos: Vec<PathBuf> = std::fs::read_dir(dir).ok()?.flatten().map(|e| e.path()).filter(|p| p.is_file() && is_photo(p)).collect();
    photos.sort_by(|a, b| {
        let name = |p: &Path| p.file_name().map(|n| n.to_string_lossy().to_lowercase()).unwrap_or_default();
        name(a).cmp(&name(b))
    });
    let here = current.file_name()?;
    let i = photos.iter().position(|p| p.file_name() == Some(here))?;
    Some((photos, i))
}

/// Picks a photo, video, animated GIF or .ply.
fn pick_any() -> Option<PathBuf> {
    let all: Vec<&str> = PHOTO_EXTS.iter().chain(VIDEO_EXTS).chain(&["gif", "ply"]).copied().collect();
    rfd::FileDialog::new()
        .add_filter("Photos, videos and scenes", &all)
        .add_filter("Photos", PHOTO_EXTS)
        .add_filter("Videos and GIFs", &[VIDEO_EXTS, &["gif", "webp"]].concat())
        .add_filter("3DGS scenes", &["ply"])
        .pick_file()
}

/// Picks something to make a video from: videos first.
fn pick_for_video() -> Option<PathBuf> {
    let all: Vec<&str> = VIDEO_EXTS.iter().chain(&["gif"]).chain(PHOTO_EXTS).chain(&["ply"]).copied().collect();
    rfd::FileDialog::new()
        .set_title("Make a video from a video, GIF or photo")
        .add_filter("Videos, GIFs and photos", &all)
        .add_filter("Videos and GIFs", &[VIDEO_EXTS, &["gif", "webp"]].concat())
        .add_filter("Photos and scenes", &[PHOTO_EXTS, &["ply"]].concat())
        .pick_file()
}

/// A rendered frame (RGBA), shrunk for showing in the video window.
fn small_frame(rgba: &[u8], size: (u32, u32)) -> Option<egui::ColorImage> {
    let img = image::RgbaImage::from_raw(size.0, size.1, rgba.to_vec())?;
    let s = (PREVIEW_W * 1.5 / size.0 as f32).min(PREVIEW_H * 1.5 / size.1 as f32).min(1.0);
    let img = image::imageops::resize(&img, ((size.0 as f32 * s) as u32).max(1), ((size.1 as f32 * s) as u32).max(1), image::imageops::FilterType::Triangle);
    Some(egui::ColorImage::from_rgba_unmultiplied([img.width() as usize, img.height() as usize], img.as_raw()))
}

fn capitalise(s: &str) -> String {
    let mut c = s.chars();
    c.next().map(|f| f.to_uppercase().chain(c).collect()).unwrap_or_default()
}

fn fmt_time(t: f32) -> String {
    format!("{}:{:05.2}", (t / 60.0) as u32, t % 60.0)
}

/// "1:02.5" or "62.5" to seconds.
fn parse_time(s: &str) -> Option<f64> {
    match s.trim().split_once(':') {
        Some((m, sec)) => Some(m.trim().parse::<f64>().ok()? * 60.0 + sec.trim().parse::<f64>().ok()?),
        None => s.trim().parse().ok(),
    }
}

/// Picks which way Side to side and Swing go; Auto says what it means for `size`.
fn direction_combo(ui: &mut egui::Ui, id: &str, motion: Motion, direction: &mut Direction, size: Option<(u32, u32)>) {
    let label = |d: Direction| match (d, size) {
        (Direction::Auto, Some(sz)) => format!("Auto: {}", d.resolve(sz).label().to_lowercase()),
        (Direction::Auto, None) => "Auto: along the longer side".to_string(),
        _ => d.label().to_string(),
    };
    ui.add_enabled_ui(motion.has_direction(), |ui| {
        egui::ComboBox::from_id_salt(id)
            .selected_text(label(*direction))
            .show_ui(ui, |ui| {
                for d in Direction::ALL {
                    ui.selectable_value(direction, d, label(d));
                }
            })
            .response
            .on_hover_text("Which way Side to side and Swing go. Auto follows the frame: left and right for landscape, up and down for portrait.");
    });
}

/// A time field: shows and takes m:ss.ss (or seconds).
fn time_value(v: &mut f32, range: std::ops::RangeInclusive<f32>, step: f32) -> egui::DragValue<'_> {
    egui::DragValue::new(v).range(range).speed(step).custom_formatter(|v, _| fmt_time(v as f32)).custom_parser(parse_time)
}

/// Draws `tex` as large as fits in `rect`, centred.
fn paint_fitted(ui: &egui::Ui, tex: &egui::TextureHandle, rect: egui::Rect) {
    let t = tex.size_vec2();
    let s = (rect.width() / t.x).min(rect.height() / t.y);
    egui::Image::new(tex).paint_at(ui, egui::Rect::from_center_size(rect.center(), t * s));
}

/// A timeline: drag the handles to set the start and end; the playhead shows where the
/// preview is. Returns (changed, let go).
fn trim_bar(ui: &mut egui::Ui, start: &mut f32, end: &mut f32, dur: f32, step: f32, playhead: Option<f32>) -> (bool, bool) {
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 34.0), egui::Sense::click_and_drag());
    let (x0, x1) = (rect.left() + 8.0, rect.right() - 8.0);
    let to_x = |t: f32| x0 + (t / dur).clamp(0.0, 1.0) * (x1 - x0);
    let to_t = |x: f32| ((((x - x0) / (x1 - x0)).clamp(0.0, 1.0) * dur / step).round() * step).min(dur);
    let id = resp.id.with("handle");
    let mut changed = false;
    if resp.is_pointer_button_down_on()
        && let Some(pos) = resp.interact_pointer_pos()
    {
        // Whichever handle is on the pointer's side of the middle of the selection.
        let which = ui.data(|d| d.get_temp::<bool>(id)).unwrap_or_else(|| pos.x > (to_x(*start) + to_x(*end)) / 2.0);
        ui.data_mut(|d| d.insert_temp(id, which));
        let t = to_t(pos.x);
        if which {
            let t = t.max(*start + step).min(dur);
            changed = t != *end;
            *end = t;
        } else {
            let t = t.min(*end - step).max(0.0);
            changed = t != *start;
            *start = t;
        }
    } else {
        ui.data_mut(|d| d.remove::<bool>(id));
    }
    let resp = resp.on_hover_cursor(egui::CursorIcon::ResizeHorizontal);

    let v = ui.visuals();
    let p = ui.painter();
    let y = rect.center().y;
    let track = egui::Rect::from_x_y_ranges(x0..=x1, (y - 4.0)..=(y + 4.0));
    p.rect_filled(track, 4.0, v.extreme_bg_color);
    p.rect_filled(egui::Rect::from_x_y_ranges(to_x(*start)..=to_x(*end), (y - 4.0)..=(y + 4.0)), 4.0, v.selection.bg_fill);
    if let Some(t) = playhead {
        p.vline(to_x(t), (y - 9.0)..=(y + 9.0), egui::Stroke::new(2.0, egui::Color32::from_rgb(255, 196, 70)));
    }
    let handle = if resp.hovered() || resp.dragged() { v.strong_text_color() } else { v.text_color() };
    for t in [*start, *end] {
        p.rect_filled(egui::Rect::from_center_size(egui::pos2(to_x(t), y), egui::vec2(7.0, 26.0)), 3.0, handle);
    }
    (changed, resp.drag_stopped() || resp.clicked())
}

impl ExportDialog {
    /// The preview area: what's being made, else the trimmed clip looping, else the photo.
    fn preview_area(&self, ui: &mut egui::Ui) {
        let (rect, _) = ui.allocate_exact_size(egui::vec2(PREVIEW_W, PREVIEW_H), egui::Sense::hover());
        ui.painter().rect_filled(rect, 6.0, egui::Color32::from_gray(8));
        let caption = |ui: &egui::Ui, text: String| {
            let galley = ui.painter().layout_no_wrap(text, egui::FontId::proportional(13.0), egui::Color32::WHITE);
            let r = egui::Rect::from_min_size(rect.left_bottom() + egui::vec2(8.0, -galley.size().y - 12.0), galley.size() + egui::vec2(10.0, 6.0));
            ui.painter().rect_filled(r, 4.0, egui::Color32::from_black_alpha(170));
            ui.painter().galley(r.min + egui::vec2(5.0, 3.0), galley, egui::Color32::WHITE);
        };
        if self.running.is_some() || (self.result.is_some() && self.rendered.is_some()) {
            if let Some(t) = &self.rendered {
                paint_fitted(ui, t, rect);
            } else {
                ui.put(egui::Rect::from_center_size(rect.center(), egui::vec2(30.0, 30.0)), egui::Spinner::new());
            }
            if self.running.is_some() {
                caption(ui, "Making it 3D…".into());
            } else {
                caption(ui, "The last frame".into());
            }
        } else if self.is_clip() {
            if self.loop_frames.is_empty() {
                ui.put(egui::Rect::from_center_size(rect.center(), egui::vec2(30.0, 30.0)), egui::Spinner::new());
            } else {
                let i = (self.loop_started.elapsed().as_secs_f32() * self.loop_fps) as usize % self.loop_frames.len();
                paint_fitted(ui, &self.loop_frames[i], rect);
                ui.ctx().request_repaint_after(std::time::Duration::from_secs_f32(1.0 / self.loop_fps));
                caption(ui, format!("{} – {} ({:.2} s), on a loop", fmt_time(self.start), fmt_time(self.end), self.end - self.start));
            }
        } else if let Some(t) = &self.thumbs[0] {
            paint_fitted(ui, t, rect);
        }
    }

    /// Where the looping preview is now, in the clip's time.
    fn playhead(&self) -> Option<f32> {
        if self.loop_frames.is_empty() || self.running.is_some() {
            return None;
        }
        let i = (self.loop_started.elapsed().as_secs_f32() * self.loop_fps) as usize % self.loop_frames.len();
        Some(self.start + i as f32 / self.loop_fps)
    }
}

impl App {
    /// Opens the export window for `input`, else the scene showing, else asks for a file.
    fn start_export(&mut self, input: Option<PathBuf>) {
        let input = input.or_else(|| self.loaded.as_ref().map(|l| l.path.clone())).or_else(pick_for_video);
        let Some(input) = input else { return };
        // The lens set for this photo, if it's the one showing.
        let lens = self.loaded.as_ref().filter(|l| l.path == input).and_then(|l| l.scene.lens.map(|_| l.lens_edit));
        if !is_ply(&input) && !self.have_model() {
            self.ask_for_model(Some((input, true)));
            return;
        }
        if let Some(d) = &self.export {
            if d.running.is_some() {
                return;
            }
            d.stop_preview();
        }
        self.export = Some(ExportDialog::new(input, lens, &self.ctx));
        self.export_hidden = false;
    }

    /// Puts the video window away and opens its photo (or a clip's first frame) in the main
    /// view, to set the camera up on.
    fn set_up_camera(&mut self) {
        let Some(d) = &mut self.export else { return };
        let Ok(info) = d.info.clone() else { return };
        d.use_view = true;
        let path = if info.is_clip() {
            let stem = d.input.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "clip".into());
            let path = std::env::temp_dir().join(format!("{stem} (first frame).png"));
            match export::thumbnail(&d.input, &info, d.start, (info.width, info.height)).map_err(anyhow::Error::from).and_then(|img| Ok(img.save(&path)?)) {
                Ok(()) => {}
                Err(e) => {
                    self.status = format!("Couldn't get the first frame: {e:#}");
                    return;
                }
            }
            d.setup_frame = Some(path.clone());
            path
        } else {
            d.input.clone()
        };
        if self.loaded.as_ref().is_none_or(|l| l.path != path) || info.is_clip() {
            let lens = if info.is_clip() { None } else { d.lens };
            self.open(path, lens);
        }
        self.export_hidden = true;
    }

    fn export_dialog(&mut self, ctx: &egui::Context) {
        if self.export_hidden {
            return;
        }
        let view_pose = self.loaded.as_ref().map(|l| l.camera.pose(self.zoom));
        let mut setup = false;
        let Some(d) = &mut self.export else { return };
        while let Ok((i, img)) = d.thumb_rx.try_recv() {
            d.thumbs[i] = Some(ctx.load_texture(format!("export-thumb-{i}"), img, egui::TextureOptions::LINEAR));
        }
        while let Ok((generation, img)) = d.loop_rx.try_recv() {
            if generation == d.loop_gen {
                let n = d.loop_frames.len();
                d.loop_frames.push(ctx.load_texture(format!("export-loop-{n}"), img, egui::TextureOptions::LINEAR));
            }
        }
        let mut open = true;
        let mut go = false;
        let mut new_input = false;
        let busy = self.busy;
        let settings = &mut self.settings;
        let running = d.running.is_some();
        if !running && ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
            open = false;
        }
        let center = ctx.content_rect().center();
        egui::Window::new("🎬 Make a video")
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .default_pos(center)
            .pivot(egui::Align2::CENTER_CENTER)
            .show(ctx, |ui| {
                // What's going in.
                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new(d.input.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()).strong());
                    match &d.info {
                        Ok(info) if info.is_clip() => {
                            ui.label(egui::RichText::new(format!("{}×{} · {} · {:.0} fps", info.width, info.height, fmt_time(info.duration), info.fps)).weak());
                        }
                        Ok(info) => {
                            let what = if info.kind == export::Kind::Ply { "scene" } else { "photo" };
                            ui.label(egui::RichText::new(format!("{}×{} {what}", info.width, info.height)).weak());
                        }
                        Err(_) => {}
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        new_input = ui.add_enabled(!running, egui::Button::new("📂 Choose another…")).clicked();
                    });
                });
                ui.separator();
                let info = match &d.info {
                    Ok(i) => i.clone(),
                    Err(e) => {
                        ui.colored_label(ui.visuals().error_fg_color, e);
                        return;
                    }
                };

                ui.horizontal_top(|ui| {
                    // Left: the picture, and the trim or length under it.
                    ui.vertical(|ui| {
                        ui.set_width(PREVIEW_W);
                        d.preview_area(ui);
                        ui.add_space(6.0);
                        ui.add_enabled_ui(!running, |ui| {
                            if info.is_clip() {
                                let dur = info.duration.max(0.01);
                                let step = 1.0 / info.fps.max(1.0);
                                let playhead = d.playhead();
                                let (_, released) = trim_bar(ui, &mut d.start, &mut d.end, dur, step, playhead);
                                let (mut done0, mut done1) = (released, released);
                                ui.horizontal(|ui| {
                                    let thumb = |ui: &mut egui::Ui, t: &Option<egui::TextureHandle>| match t {
                                        Some(t) => {
                                            ui.add(egui::Image::new(t).max_height(54.0).max_width(96.0).corner_radius(3.0));
                                        }
                                        None => {
                                            ui.add_sized([54.0, 54.0], egui::Spinner::new());
                                        }
                                    };
                                    thumb(ui, &d.thumbs[0]);
                                    ui.vertical(|ui| {
                                        ui.label(egui::RichText::new("Start").small().weak());
                                        let r = { let e = d.end; ui.add(time_value(&mut d.start, 0.0..=e, step)) };
                                        done0 |= r.drag_stopped() || r.lost_focus();
                                    });
                                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                        thumb(ui, &d.thumbs[1]);
                                        ui.vertical(|ui| {
                                            ui.label(egui::RichText::new("End").small().weak());
                                            let r = { let st = d.start; ui.add(time_value(&mut d.end, st..=dur, step)) };
                                            done1 |= r.drag_stopped() || r.lost_focus();
                                        });
                                    });
                                });
                                if done0 || done1 {
                                    d.request_thumb(0, ctx);
                                    d.request_thumb(1, ctx);
                                    d.request_loop(ctx);
                                }
                            } else {
                                ui.add(egui::Slider::new(&mut d.seconds, 1.0..=30.0).suffix(" s").text("long"));
                                ui.label(egui::RichText::new("Rounded to whole cycles of the motion, so the video loops. The camera moves as in the main window.").small().weak());
                            }
                        });
                    });
                    ui.add_space(14.0);

                    // Right: the camera and the output.
                    ui.vertical(|ui| {
                        ui.set_width(270.0);
                        ui.add_enabled_ui(!running, |ui| {
                            ui.label(egui::RichText::new("Camera").strong());
                            ui.horizontal(|ui| {
                                ui.label("Start");
                                if view_pose.is_some() {
                                    ui.selectable_value(&mut d.use_view, true, "Main window's view");
                                    ui.selectable_value(&mut d.use_view, false, "Straight on");
                                } else {
                                    ui.label(egui::RichText::new("straight on").weak());
                                }
                            });
                            if let Some(p) = view_pose.filter(|_| d.use_view) {
                                ui.label(egui::RichText::new(format!("{}; the motion goes around there.", capitalise(&p.describe()))).weak());
                            }
                            let what = if info.is_clip() { "the first frame" } else { "the photo" };
                            if ui
                                .button("🎯 Set up the camera…")
                                .on_hover_text(format!("Opens {what} in the main window: drag, pan and zoom there (the motion plays live), then click Back to Make a video."))
                                .clicked()
                            {
                                setup = true;
                            }
                            ui.add_space(4.0);
                            egui::ComboBox::from_id_salt("export-motion").width(150.0).selected_text(settings.motion.label()).show_ui(ui, |ui| {
                                for m in Motion::ALL {
                                    ui.selectable_value(&mut settings.motion, m, m.label());
                                }
                            });
                            direction_combo(ui, "direction-export", settings.motion, &mut settings.motion_direction, Some((info.width, info.height)));
                            ui.add_enabled_ui(settings.motion != Motion::Off, |ui| {
                                ui.add(egui::Slider::new(&mut settings.motion_speed, 0.02..=1.0).logarithmic(true).text("speed").custom_formatter(|v, _| format!("{:.1} s a cycle", 1.0 / v)));
                                ui.add(egui::Slider::new(&mut settings.motion_amount, 0.05..=1.0).text("amount").fixed_decimals(2));
                            });
                            if settings.motion == Motion::Off {
                                ui.label(egui::RichText::new("The camera stays still.").small().weak());
                            }
                            ui.checkbox(&mut settings.crop, "Hide what the photo didn't see");

                            ui.add_space(10.0);
                            ui.label(egui::RichText::new("Output").strong());
                            egui::Grid::new("export-output").num_columns(2).spacing([10.0, 6.0]).show(ui, |ui| {
                                ui.label("Format");
                                ui.horizontal(|ui| {
                                    ui.selectable_value(&mut d.gif, false, "MP4");
                                    ui.selectable_value(&mut d.gif, true, "GIF");
                                });
                                ui.end_row();
                                ui.label("Width");
                                egui::ComboBox::from_id_salt("width").selected_text(if d.width == 0 { format!("{} px", info.width.min(1280)) } else { format!("{} px", d.width) }).show_ui(ui, |ui| {
                                    for w in OUTPUT_WIDTHS {
                                        let label = if w == 0 { format!("as the source ({})", info.width.min(1280)) } else { format!("{w}") };
                                        ui.selectable_value(&mut d.width, w, label);
                                    }
                                });
                                ui.end_row();
                                ui.label("Frame rate");
                                if info.is_clip() {
                                    egui::ComboBox::from_id_salt("max-fps").selected_text(if d.max_fps > 0.0 { format!("{:.0} fps", d.max_fps) } else { format!("as the clip ({:.0})", info.fps) }).show_ui(ui, |ui| {
                                        ui.selectable_value(&mut d.max_fps, 0.0, format!("as the clip ({:.0})", info.fps));
                                        for f in [30.0, 24.0, 15.0, 12.0] {
                                            if f < info.fps {
                                                ui.selectable_value(&mut d.max_fps, f, format!("{f:.0} (quicker)"));
                                            }
                                        }
                                    });
                                } else {
                                    ui.horizontal(|ui| {
                                        for f in [24.0, 30.0, 60.0] {
                                            ui.selectable_value(&mut d.fps, f, format!("{f:.0}"));
                                        }
                                    });
                                }
                                ui.end_row();
                            });
                            ui.add_space(4.0);
                            let note = |ui: &mut egui::Ui, t: &str| ui.label(egui::RichText::new(t).weak());
                            if !d.gif && export::tool("ffmpeg").is_none() {
                                ui.colored_label(ui.visuals().warn_fg_color, format!("MP4 needs ffmpeg: {}. GIF works without it.", export::FFMPEG_HELP));
                            } else if d.gif {
                                note(ui, if info.width.min(1280) > 720 && (d.width == 0 || d.width > 720) { "GIFs get big: 480 or 720 wide is plenty. No sound." } else { "GIFs have no sound." });
                            } else if info.kind == export::Kind::Video {
                                note(ui, "Keeps the clip's sound, trimmed to match.");
                            }
                            if info.is_clip() {
                                note(ui, "Every frame goes through SHARP, so this isn't quick: about half a second a frame on a fast GPU.");
                            }
                        });
                    });
                });

                ui.separator();
                // The go button, progress, and how it went.
                let (frames, secs) = d.estimate(settings.motion_speed);
                let fmt_secs = |s: f32| if s < 90.0 { format!("{s:.0} s") } else { format!("{:.0} min", s / 60.0) };
                ui.horizontal(|ui| {
                    if let Some(cancel) = &d.running {
                        let (done, total) = d.progress;
                        let frac = if total > 0 { done as f32 / total as f32 } else { 0.0 };
                        let elapsed = d.started.elapsed().as_secs_f32();
                        let left = if done > 0 { elapsed / done as f32 * total.saturating_sub(done) as f32 } else { secs };
                        if ui.add(egui::Button::new("Cancel").min_size(egui::vec2(90.0, 32.0))).clicked() {
                            cancel.store(true, Ordering::Relaxed);
                        }
                        ui.add(egui::ProgressBar::new(frac).desired_height(24.0).text(format!("frame {done} of {total} · about {} left", fmt_secs(left))));
                    } else {
                        let ok = frames > 0 && !busy;
                        let button = egui::Button::new(egui::RichText::new("🎬 Save video…").size(16.0).color(egui::Color32::WHITE)).fill(egui::Color32::from_rgb(40, 110, 200)).min_size(egui::vec2(150.0, 34.0));
                        if ui.add_enabled(ok, button).on_disabled_hover_text("Busy making a scene: wait for it to finish").clicked() {
                            go = true;
                        }
                        ui.label(egui::RichText::new(format!("{frames} frames · about {}", fmt_secs(secs))).weak());
                        match &d.result {
                            Some(Ok(path)) => {
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    if ui.button("Show in folder").clicked() {
                                        show_in_folder(path);
                                    }
                                    ui.add(egui::Label::new(format!("✔ Saved {}", path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default())).truncate())
                                        .on_hover_text(path.display().to_string());
                                });
                            }
                            Some(Err(e)) if e.contains("cancelled") => {
                                ui.label("Cancelled.");
                            }
                            Some(Err(e)) => {
                                ui.add(egui::Label::new(egui::RichText::new(e).color(ui.visuals().error_fg_color)).wrap());
                            }
                            None => {}
                        }
                    }
                });
            });

        if setup {
            self.set_up_camera();
            return;
        }
        if new_input {
            if let Some(p) = pick_for_video() {
                self.start_export(Some(p));
            }
            return;
        }
        if go {
            let d = self.export.as_mut().unwrap();
            let ext = if d.gif { "gif" } else { "mp4" };
            let name = format!("{}-3d.{ext}", d.input.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "diorama".into()));
            let dir = d.input.parent().map(|p| p.to_path_buf());
            let mut dialog = rfd::FileDialog::new().add_filter(ext.to_uppercase(), &[ext]).set_file_name(name);
            if let Some(dir) = dir {
                dialog = dialog.set_directory(dir);
            }
            if let Some(output) = dialog.save_file() {
                let s = &self.settings;
                let pose = view_pose.filter(|_| d.use_view).unwrap_or_default();
                // The lens set on the clip's first frame, if that's what's showing.
                let lens = match (&self.loaded, &d.setup_frame) {
                    (Some(l), Some(f)) if &l.path == f => Some(l.lens_edit),
                    _ => d.lens,
                };
                let opts = export::Options {
                    motion: s.motion,
                    direction: s.motion_direction,
                    pose,
                    speed: s.motion_speed,
                    amount: s.motion_amount,
                    crop: s.crop,
                    background: s.background.map(|c| srgb_to_linear(c as f32 / 255.0)),
                    width: (d.width > 0).then_some(d.width),
                    fps: d.fps,
                    seconds: d.seconds,
                    lens,
                    start: d.start,
                    end: d.is_clip().then_some(d.end),
                    max_fps: (d.max_fps > 0.0).then_some(d.max_fps),
                };
                let cancel = Arc::new(AtomicBool::new(false));
                d.running = Some(cancel.clone());
                d.rendered = None;
                d.progress = (0, d.estimate(s.motion_speed).0);
                d.started = Instant::now();
                d.result = None;
                self.busy = true;
                let _ = self.jobs.send(Job::Export { input: d.input.clone(), output, opts, cancel });
            }
        }
        if !open {
            if let Some(d) = &self.export {
                for c in [&d.running, &d.loop_cancel].into_iter().flatten() {
                    c.store(true, Ordering::Relaxed);
                }
            }
            self.export = None;
        }
    }
}

fn show_in_folder(path: &std::path::Path) {
    #[cfg(windows)]
    {
        let _ = std::process::Command::new("explorer").arg(format!("/select,{}", path.display())).spawn();
    }
    #[cfg(target_os = "macos")]
    {
        let _ = std::process::Command::new("open").arg("-R").arg(path).spawn();
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    if let Some(dir) = path.parent() {
        let _ = std::process::Command::new("xdg-open").arg(dir).spawn();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn photo_strip_walks_the_folder_in_order() {
        let dir = std::env::temp_dir().join(format!("diorama-photo-strip-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        assert!(dir_mtime(&dir).is_some()); // the cache's freshness check needs this to work
        for name in ["b.jpg", "A.png", "c.PNG", "notes.txt", "clip.mp4", "scene.ply"] {
            std::fs::write(dir.join(name), b"x").unwrap();
        }
        let (photos, i) = photo_strip(&dir, &dir.join("b.jpg")).unwrap();
        let names: Vec<String> = photos.iter().map(|p| p.file_name().unwrap().to_string_lossy().into_owned()).collect();
        assert_eq!(names, ["A.png", "b.jpg", "c.PNG"]); // alphabetical, case-insensitive, photos only
        assert_eq!(i, 1);
        // The ends have nothing beyond them; the middle does.
        assert_eq!(photo_strip(&dir, &dir.join("A.png")).map(|(_, i)| i), Some(0));
        // The cache trusts the folder's mtime, so adding a file must move it. Filesystem
        // timestamps tick at the kernel clock's granularity (coarser on FAT), so give it
        // a moment rather than flake — real folders change far slower than this.
        let m1 = dir_mtime(&dir).unwrap();
        for n in 0..40 {
            // A fresh entry each time: writing an existing file doesn't touch the
            // folder's mtime, and timestamps tick at the kernel clock's granularity
            // (coarser on FAT), so one write can land in the same tick as m1.
            std::fs::write(dir.join(format!("extra{n}.jpg")), b"x").unwrap();
            if dir_mtime(&dir) != Some(m1) {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        assert_ne!(dir_mtime(&dir), Some(m1), "adding a file must move the folder's mtime");
        // Not a still photo: no strip.
        assert!(photo_strip(&dir, &dir.join("clip.mp4")).is_none());
        assert!(photo_strip(&dir, &dir.join("scene.ply")).is_none());
        assert!(photo_strip(&dir, &dir.join("notes.txt")).is_none());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
