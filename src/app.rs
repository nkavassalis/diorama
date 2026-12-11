//! The window: drop a photo, look around the scene, a few settings.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::Instant;

use eframe::egui_wgpu;

use crate::camera::{self, Limits, Motion, OrbitCamera};
use crate::gaussians::{Scene, srgb_to_linear};
use crate::infer::{self, Accelerator, Predictor};
use crate::render::{DrawOptions, SplatRenderer};
use crate::sort::{self, Sorter};
use crate::export::{self, Info};
use crate::{is_ply, make_scene, model};

const RESEARCH_NOTICE: &str = "For non-commercial research use only: the SHARP model is Apple's, under the Apple Machine Learning Research Model License.";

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
    ExportProgress(usize, usize),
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
                        let r = export::run(&input, &output, &opts, &mut predictor, model.as_deref(), accel, &|d, t| {
                            let _ = tx.send(Done::ExportProgress(d, t));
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
    /// The photo to open once it's there.
    pending: Option<PathBuf>,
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

    fn open(&mut self, path: PathBuf, lens: Option<f32>) {
        if !is_ply(&path) && !self.have_model() {
            self.ask_for_model(Some(path));
            return;
        }
        self.busy = true;
        let _ = self.jobs.send(Job::Open(path, lens));
    }

    fn ask_for_model(&mut self, pending: Option<PathBuf>) {
        let accept = self.settings.license_accepted >= model::LICENSE_VERSION;
        self.model_dialog = Some(ModelDialog { pending, accept });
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
                Done::ExportProgress(d, t) => {
                    if let Some(e) = &mut self.export {
                        e.progress = (d, t);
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
                            if let Some(p) = self.model_dialog.take().and_then(|d| d.pending) {
                                self.open(p, None);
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
            if ui.button("Open…").clicked()
                && let Some(p) = rfd::FileDialog::new()
                    .add_filter("Photos and splats", &["jpg", "jpeg", "png", "webp", "bmp", "tif", "tiff", "ply"])
                    .pick_file()
            {
                self.open(p, None);
            }
            ui.add_enabled_ui(self.loaded.is_some(), |ui| {
                if ui.button("Save .ply…").clicked() {
                    self.save_ply();
                }
                if ui.button("Reset view").clicked()
                    && let Some(l) = &mut self.loaded
                {
                    l.camera.reset();
                    self.zoom = 1.0;
                }
            });
            egui::ComboBox::from_id_salt("motion").selected_text(format!("Motion: {}", self.settings.motion.label())).show_ui(ui, |ui| {
                for m in Motion::ALL {
                    ui.selectable_value(&mut self.settings.motion, m, m.label());
                }
            });
            ui.toggle_value(&mut self.settings.show_settings, "Settings");
            if ui.button("Export video…").clicked() {
                self.start_export(None);
            }
            if ui.button("About").clicked() {
                self.show_about = true;
            }
            ui.separator();
            if let Some((got, total)) = self.download {
                ui.add(
                    egui::ProgressBar::new(got as f32 / total.max(1) as f32)
                        .desired_width(220.0)
                        .text(format!("Downloading the model: {:.0} / {:.0} MB", got as f64 / 1e6, total as f64 / 1e6)),
                );
            } else if self.busy {
                ui.spinner();
            }
            ui.label(&self.status);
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
        ui.label(egui::RichText::new("Pick a style with Motion, at the top.").small().weak());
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
            ui.label("Drop in a photo, get a 3D scene you can tilt and move.");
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
                ui.hyperlink_to("Source", "https://github.com/apple-aiml-research/ml-sharp");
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
        if self.settings.show_settings {
            egui::Panel::right("settings").resizable(false).default_size(260.0).show(ui, |ui| self.settings_panel(ui));
        }
        self.model_dialog(ctx);
        self.about(ctx);
        self.export_dialog(ctx);

        let settings = self.settings.clone();
        egui::CentralPanel::default().frame(egui::Frame::NONE).show(ui, |ui| {
            let rect = ui.max_rect();
            let response = ui.allocate_rect(rect, egui::Sense::click_and_drag());
            let Some(l) = &mut self.loaded else {
                let text = if self.busy {
                    "Working…"
                } else if self.have_model() {
                    "Drop a photo here"
                } else {
                    "Drop a photo here\n(the model is downloaded the first time)"
                };
                ui.painter().text(rect.center(), egui::Align2::CENTER_CENTER, text, egui::FontId::proportional(26.0), egui::Color32::GRAY);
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
                cam = cam.animated(settings.motion, self.phase, settings.motion_amount);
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
    running: Option<Arc<AtomicBool>>,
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
            running: None,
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
            let r = export::preview(&path, &info, start, end, (480, 300), fps, &cancel, &mut |img| {
                let ci = egui::ColorImage::from_rgb([img.width() as usize, img.height() as usize], img.as_raw());
                ctx.request_repaint();
                tx.send((generation, ci)).is_ok()
            });
            if let Err(e) = r {
                log::warn!("preview: {e:#}");
            }
        });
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
            if let Ok(img) = export::thumbnail(&path, &info, t, (240, 160)) {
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

fn fmt_time(t: f32) -> String {
    format!("{}:{:05.2}", (t / 60.0) as u32, t % 60.0)
}

impl App {
    /// Opens the export window for `input`, else the scene showing, else asks for a file.
    fn start_export(&mut self, input: Option<PathBuf>) {
        let input = input.or_else(|| self.loaded.as_ref().map(|l| l.path.clone())).or_else(|| {
            rfd::FileDialog::new()
                .add_filter("Videos, animations, photos", &["mp4", "mov", "m4v", "mkv", "webm", "avi", "gif", "webp", "jpg", "jpeg", "png", "tif", "tiff", "bmp", "ply"])
                .pick_file()
        });
        let Some(input) = input else { return };
        // The lens set for this photo, if it's the one showing.
        let lens = self.loaded.as_ref().filter(|l| l.path == input).and_then(|l| l.scene.lens.map(|_| l.lens_edit));
        if !is_ply(&input) && !self.have_model() {
            self.ask_for_model(None);
            return;
        }
        self.export = Some(ExportDialog::new(input, lens, &self.ctx));
    }

    fn export_dialog(&mut self, ctx: &egui::Context) {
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
        let mut new_input = None;
        let settings = &mut self.settings;
        egui::Window::new("Export video").open(&mut open).collapsible(false).resizable(false).default_width(560.0).show(ctx, |ui| {
            let running = d.running.is_some();
            ui.add_enabled_ui(!running, |ui| {
                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new(d.input.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()).strong());
                    if ui.small_button("Choose…").clicked() {
                        new_input = rfd::FileDialog::new()
                            .add_filter("Videos, animations, photos", &["mp4", "mov", "m4v", "mkv", "webm", "avi", "gif", "webp", "jpg", "jpeg", "png", "tif", "tiff", "bmp", "ply"])
                            .pick_file();
                    }
                });
                let info = match &d.info {
                    Ok(i) => i.clone(),
                    Err(e) => {
                        ui.colored_label(ui.visuals().error_fg_color, e);
                        return;
                    }
                };
                if info.is_clip() {
                    ui.label(format!("{}×{}, {:.2} s at {:.0} frames a second", info.width, info.height, info.duration, info.fps));
                } else {
                    ui.label(format!("{}×{} {}", info.width, info.height, if info.kind == export::Kind::Ply { "scene" } else { "photo" }));
                }
                ui.add_space(6.0);

                if info.is_clip() {
                    ui.heading("Trim");
                    let dur = info.duration.max(0.01);
                    let step = 1.0 / info.fps.max(1.0) as f64;
                    let r0 = ui.add(egui::Slider::new(&mut d.start, 0.0..=dur).step_by(step).text("start").custom_formatter(|v, _| fmt_time(v as f32)));
                    let r1 = ui.add(egui::Slider::new(&mut d.end, 0.0..=dur).step_by(step).text("end").custom_formatter(|v, _| fmt_time(v as f32)));
                    if r0.changed() && d.start > d.end {
                        d.end = d.start;
                    }
                    if r1.changed() && d.end < d.start {
                        d.start = d.end;
                    }
                    let (done0, done1) = (r0.drag_stopped() || (r0.changed() && !r0.dragged()), r1.drag_stopped() || (r1.changed() && !r1.dragged()));
                    if done0 {
                        d.request_thumb(0, ctx);
                    }
                    if done1 {
                        d.request_thumb(1, ctx);
                    }
                    if done0 || done1 {
                        d.request_loop(ctx);
                    }
                    // The trimmed part, on a loop (over what's loaded so far).
                    ui.vertical_centered(|ui| {
                        if d.loop_frames.is_empty() {
                            ui.add_space(40.0);
                            ui.spinner();
                            ui.add_space(40.0);
                        } else {
                            let i = (d.loop_started.elapsed().as_secs_f32() * d.loop_fps) as usize % d.loop_frames.len();
                            ui.add(egui::Image::new(&d.loop_frames[i]).max_height(300.0).max_width(480.0));
                            ctx.request_repaint_after(std::time::Duration::from_secs_f32(1.0 / d.loop_fps));
                        }
                    });
                    ui.horizontal(|ui| {
                        for (i, label) in ["Start", "End"].iter().enumerate() {
                            ui.vertical(|ui| {
                                ui.label(*label);
                                match &d.thumbs[i] {
                                    Some(t) => {
                                        ui.add(egui::Image::new(t).max_width(160.0).max_height(120.0));
                                    }
                                    None => {
                                        ui.spinner();
                                    }
                                }
                            });
                        }
                    });
                    ui.horizontal(|ui| {
                        ui.label("Frames a second");
                        egui::ComboBox::from_id_salt("max-fps")
                            .selected_text(if d.max_fps > 0.0 { format!("{:.0}", d.max_fps) } else { format!("as the clip ({:.0})", info.fps) })
                            .show_ui(ui, |ui| {
                                ui.selectable_value(&mut d.max_fps, 0.0, format!("as the clip ({:.0})", info.fps));
                                for f in [30.0, 24.0, 15.0, 12.0] {
                                    if f < info.fps {
                                        ui.selectable_value(&mut d.max_fps, f, format!("{f:.0}"));
                                    }
                                }
                            });
                    });
                } else {
                    if let Some(t) = &d.thumbs[0] {
                        ui.add(egui::Image::new(t).max_width(250.0));
                    }
                    ui.add(egui::Slider::new(&mut d.seconds, 1.0..=30.0).suffix(" s").text("length (whole cycles, so it loops)"));
                    ui.horizontal(|ui| {
                        ui.label("Frames a second");
                        for f in [24.0, 30.0, 60.0] {
                            ui.selectable_value(&mut d.fps, f, format!("{f:.0}"));
                        }
                    });
                }

                ui.add_space(6.0);
                ui.heading("Camera");
                ui.horizontal(|ui| {
                    egui::ComboBox::from_id_salt("export-motion").selected_text(settings.motion.label()).show_ui(ui, |ui| {
                        for m in Motion::ALL {
                            ui.selectable_value(&mut settings.motion, m, m.label());
                        }
                    });
                    if settings.motion == Motion::Off {
                        ui.label(egui::RichText::new("the camera won't move").weak());
                    }
                });
                ui.add(egui::Slider::new(&mut settings.motion_speed, 0.02..=1.0).logarithmic(true).text("speed").custom_formatter(|v, _| format!("{:.1} s a cycle", 1.0 / v)));
                ui.add(egui::Slider::new(&mut settings.motion_amount, 0.05..=1.0).text("amount").fixed_decimals(2));
                ui.checkbox(&mut settings.crop, "Hide what the photo didn't see");

                ui.add_space(6.0);
                ui.heading("Output");
                ui.horizontal(|ui| {
                    ui.selectable_value(&mut d.gif, false, "MP4");
                    ui.selectable_value(&mut d.gif, true, "GIF");
                    ui.separator();
                    egui::ComboBox::from_id_salt("width")
                        .selected_text(if d.width == 0 { format!("{} wide", info.width.min(1280)) } else { format!("{} wide", d.width) })
                        .show_ui(ui, |ui| {
                            for w in OUTPUT_WIDTHS {
                                let label = if w == 0 { format!("as the source ({})", info.width.min(1280)) } else { format!("{w}") };
                                ui.selectable_value(&mut d.width, w, label);
                            }
                        });
                });
                if !d.gif && export::tool("ffmpeg").is_none() {
                    ui.colored_label(ui.visuals().warn_fg_color, "MP4 needs ffmpeg (ffmpeg.org, or ffmpeg.exe next to diorama.exe). GIF works without it.");
                }
                if d.gif && d.width == 0 && info.width > 720 {
                    ui.label(egui::RichText::new("Tip: GIFs get big; 480 or 720 wide is plenty.").small().weak());
                }
            });

            ui.add_space(8.0);
            let (frames, secs) = d.estimate(settings.motion_speed);
            if let Some(cancel) = &d.running {
                let (done, total) = d.progress;
                let frac = if total > 0 { done as f32 / total as f32 } else { 0.0 };
                let elapsed = d.started.elapsed().as_secs_f32();
                let left = if done > 0 { elapsed / done as f32 * (total - done) as f32 } else { secs };
                ui.add(egui::ProgressBar::new(frac).text(format!("frame {done} of {total}, about {:.0} s left", left)));
                if ui.button("Cancel").clicked() {
                    cancel.store(true, Ordering::Relaxed);
                }
            } else {
                match &d.result {
                    Some(Ok(path)) => {
                        ui.horizontal(|ui| {
                            ui.label(format!("Saved {}", path.display()));
                            if ui.small_button("Show in folder").clicked() {
                                show_in_folder(path);
                            }
                        });
                    }
                    Some(Err(e)) if e.contains("cancelled") => {
                        ui.label("Cancelled.");
                    }
                    Some(Err(e)) => {
                        ui.colored_label(ui.visuals().error_fg_color, e);
                    }
                    None => {}
                }
                ui.horizontal(|ui| {
                    let ok = d.info.is_ok() && frames > 0 && !self.busy;
                    if ui.add_enabled(ok, egui::Button::new("Export…")).clicked() {
                        go = true;
                    }
                    ui.label(egui::RichText::new(format!("{frames} frames, about {}", if secs < 90.0 { format!("{secs:.0} s") } else { format!("{:.0} min", secs / 60.0) })).weak());
                });
            }
        });

        if let Some(p) = new_input {
            if let Some(c) = self.export.as_ref().and_then(|d| d.loop_cancel.as_ref()) {
                c.store(true, Ordering::Relaxed);
            }
            self.export = Some(ExportDialog::new(p, None, ctx));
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
                let opts = export::Options {
                    motion: s.motion,
                    speed: s.motion_speed,
                    amount: s.motion_amount,
                    crop: s.crop,
                    background: s.background.map(|c| srgb_to_linear(c as f32 / 255.0)),
                    width: (d.width > 0).then_some(d.width),
                    fps: d.fps,
                    seconds: d.seconds,
                    lens: d.lens,
                    start: d.start,
                    end: d.is_clip().then_some(d.end),
                    max_fps: (d.max_fps > 0.0).then_some(d.max_fps),
                };
                let cancel = Arc::new(AtomicBool::new(false));
                d.running = Some(cancel.clone());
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
