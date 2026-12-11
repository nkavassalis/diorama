//! The window: drop a photo, look around the scene, a few settings.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::Instant;

use eframe::egui_wgpu;

use crate::camera::{self, Limits, Motion, OrbitCamera};
use crate::gaussians::{Scene, srgb_to_linear};
use crate::infer::{self, Accelerator, Predictor};
use crate::render::{DrawOptions, SplatRenderer};
use crate::sort::{self, Sorter};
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
}

enum Done {
    Scene(PathBuf, anyhow::Result<Scene>),
    Status(String),
    Progress(u64, u64),
    Downloaded(anyhow::Result<()>),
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
}

impl App {
    pub fn new(cc: &eframe::CreationContext, file: Option<PathBuf>, model: Option<PathBuf>, accel: Option<Accelerator>, motion: Option<Motion>) -> App {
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
        };
        if let Some(f) = file {
            app.open(f, None);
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
