//! Diorama: drop in a photo, get a 3D scene you can tilt and move.

#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

mod camera;
mod gaussians;
mod infer;
mod render;
mod sort;

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::Instant;

use anyhow::{Context, Result};
use clap::Parser;
use eframe::egui_wgpu;

use camera::OrbitCamera;
use gaussians::Scene;
use infer::{Accelerator, Predictor};
use render::SplatRenderer;
use sort::Sorter;

const BACKGROUND: [f32; 3] = [0.004, 0.004, 0.005];

#[derive(Parser, Debug)]
#[command(version, about)]
struct Cli {
    /// A photo (or a 3DGS .ply) to open.
    file: Option<PathBuf>,
    /// The SHARP model (ONNX). Default: sharp.onnx next to the program or in the data folder.
    #[arg(long)]
    model: Option<PathBuf>,
    /// tensorrt, cuda, directml or cpu (default: the fastest that works).
    #[arg(long)]
    accel: Option<Accelerator>,
    /// Start with the view gently moving.
    #[arg(long)]
    wiggle: bool,
    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(clap::Subcommand, Debug)]
enum Command {
    /// Without a window: make the scene, render views of it to PNG, optionally save a .ply.
    Render {
        input: PathBuf,
        /// Output PNG prefix: writes <out>-<n>.png.
        #[arg(short, long, default_value = "view")]
        out: PathBuf,
        #[arg(long, default_value_t = 1280)]
        width: u32,
        /// A view as yaw,pitch in degrees (repeatable), e.g. --view 0,0 --view -10,5.
        #[arg(long = "view", default_values = ["0,0", "-12,0", "12,0", "0,8"], allow_hyphen_values = true)]
        views: Vec<String>,
        /// Also save the Gaussians as a .ply here.
        #[arg(long)]
        ply: Option<PathBuf>,
        /// Run the model this many times (to time it warm).
        #[arg(long, default_value_t = 1)]
        repeat: u32,
        /// Also time this many draws of the first view (no readback).
        #[arg(long, default_value_t = 0)]
        bench: u32,
    },
}

fn main() -> std::process::ExitCode {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info,wgpu_core=warn,wgpu_hal=warn,naga=warn")).init();
    let cli = Cli::parse();
    #[cfg(windows)]
    add_gpu_runtime_to_path();
    let result = match cli.command {
        Some(Command::Render { ref input, ref out, width, ref views, ref ply, repeat, bench }) => {
            headless(&cli, input, out, width, views, ply.as_deref(), repeat, bench)
        }
        None => gui(cli),
    };
    match result {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(e) => {
            log::error!("{e:#}");
            std::process::ExitCode::FAILURE
        }
    }
}

fn is_ply(p: &Path) -> bool {
    p.extension().is_some_and(|e| e.eq_ignore_ascii_case("ply"))
}

/// A photo through the model, or a .ply as it is.
fn make_scene(path: &Path, predictor: &mut Option<Predictor>, model: Option<&Path>, accel: Option<Accelerator>) -> Result<Scene> {
    if is_ply(path) {
        return Scene::load_ply(path);
    }
    let photo = infer::load_photo(path)?;
    if predictor.is_none() {
        let model = infer::find_model(model).context("no SHARP model found (sharp.onnx); see the README")?;
        log::info!("loading {}", model.display());
        *predictor = Some(Predictor::open(&model, accel, &infer::data_dir())?);
    }
    predictor.as_mut().unwrap().predict(&photo)
}

// ---------------------------------------------------------------- headless

#[allow(clippy::too_many_arguments)]
fn headless(cli: &Cli, input: &Path, out: &Path, width: u32, views: &[String], ply: Option<&Path>, repeat: u32, bench: u32) -> Result<()> {
    let mut predictor = None;
    let mut scene = make_scene(input, &mut predictor, cli.model.as_deref(), cli.accel)?;
    for _ in 1..repeat {
        scene = make_scene(input, &mut predictor, cli.model.as_deref(), cli.accel)?;
    }
    if let Some(p) = ply {
        scene.save_ply(p)?;
        log::info!("saved {}", p.display());
    }

    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    }))?;
    log::info!("rendering on {} ({:?})", adapter.get_info().name, adapter.get_info().backend);
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_limits: render::limits(&adapter),
        ..Default::default()
    }))?;
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let mut renderer = SplatRenderer::new(&device, format);
    let (iw, ih) = scene.image_size;
    let height = (width as f32 * ih as f32 / iw as f32).round() as u32;
    let positions: Vec<[f32; 3]> = scene.splats.iter().map(|s| s.pos).collect();
    let mut cam = OrbitCamera::new(scene.focus_depth());
    let v0 = cam.view((width, height), scene.image_size, scene.focal_px, 1.0);
    renderer.set_scene(&device, &scene.splats, &sort::sort(&positions, v0.position, v0.forward));

    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let target_view = target.create_view(&Default::default());
    let row = (width * 4).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: row as u64 * height as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    if bench > 0 {
        renderer.set_order(&queue, &sort::sort(&positions, v0.position, v0.forward));
        let mut run = |n: u32| -> Result<f64> {
            let t = Instant::now();
            for _ in 0..n {
                let mut encoder = device.create_command_encoder(&Default::default());
                renderer.draw(&device, &queue, &mut encoder, &v0, BACKGROUND);
                queue.submit([encoder.finish()]);
            }
            device.poll(wgpu::PollType::wait_indefinitely())?;
            Ok(t.elapsed().as_secs_f64() * 1e3 / n as f64)
        };
        run(3)?;
        log::info!("draw: {:.2} ms a frame at {width}x{height} (average of {bench})", run(bench)?);
    }

    for (n, v) in views.iter().enumerate() {
        let (yaw, pitch) = v.split_once(',').context("views are yaw,pitch")?;
        cam.reset();
        cam.orbit(yaw.trim().parse::<f32>()?.to_radians(), pitch.trim().parse::<f32>()?.to_radians());
        let view = cam.view((width, height), scene.image_size, scene.focal_px, 1.0);
        let t = Instant::now();
        renderer.set_order(&queue, &sort::sort(&positions, view.position, view.forward));
        let t_sort = t.elapsed();
        let mut encoder = device.create_command_encoder(&Default::default());
        renderer.draw(&device, &queue, &mut encoder, &view, BACKGROUND);
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            renderer.composite(&mut pass);
        }
        encoder.copy_texture_to_buffer(
            target.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(height) },
            },
            wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        );
        queue.submit([encoder.finish()]);
        buffer.slice(..).map_async(wgpu::MapMode::Read, |r| r.unwrap());
        device.poll(wgpu::PollType::wait_indefinitely())?;
        let t_draw = t.elapsed() - t_sort;
        let pixels: Vec<u8> = {
            let data = buffer.slice(..).get_mapped_range()?;
            (0..height as usize).flat_map(|y| data[y * row as usize..][..width as usize * 4].to_vec()).collect()
        };
        buffer.unmap();
        let path = PathBuf::from(format!("{}-{n}.png", out.display()));
        image::save_buffer(&path, &pixels, width, height, image::ExtendedColorType::Rgba8)?;
        log::info!("view {v}: sort {:.1} ms, draw {:.1} ms -> {}", t_sort.as_secs_f64() * 1e3, t_draw.as_secs_f64() * 1e3, path.display());
    }
    Ok(())
}

// ---------------------------------------------------------------- window

enum Job {
    Open(PathBuf),
}

enum Done {
    Scene(PathBuf, Result<Scene>),
    Status(String),
}

/// Makes scenes on a background thread, keeping the model loaded.
fn spawn_worker(model: Option<PathBuf>, accel: Option<Accelerator>, ctx: egui::Context) -> (Sender<Job>, Receiver<Done>) {
    let (jobs, job_rx) = channel::<Job>();
    let (done_tx, done) = channel();
    std::thread::Builder::new()
        .name("model".into())
        .spawn(move || {
            let mut predictor: Option<Predictor> = None;
            while let Ok(Job::Open(path)) = job_rx.recv() {
                let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                let msg = if predictor.is_none() && !is_ply(&path) {
                    format!("Loading the model, then {name}…")
                } else {
                    format!("Making {name} 3D…")
                };
                let _ = done_tx.send(Done::Status(msg));
                ctx.request_repaint();
                let r = make_scene(&path, &mut predictor, model.as_deref(), accel);
                if let Some(p) = &predictor
                    && r.is_ok()
                {
                    let _ = done_tx.send(Done::Status(format!("{name} — {}", p.accelerator)));
                }
                if done_tx.send(Done::Scene(path, r)).is_err() {
                    break;
                }
                ctx.request_repaint();
            }
        })
        .expect("spawning model thread");
    (jobs, done)
}

struct Loaded {
    scene: Arc<Scene>,
    sorter: Sorter,
    camera: OrbitCamera,
    last_sorted: Option<(glam::Vec3, glam::Vec3)>,
}

struct App {
    jobs: Sender<Job>,
    done: Receiver<Done>,
    loaded: Option<Loaded>,
    status: String,
    busy: bool,
    wiggle: bool,
    zoom: f32,
    started: Instant,
}

impl App {
    fn new(cc: &eframe::CreationContext, cli: Cli) -> App {
        let rs = cc.wgpu_render_state.as_ref().expect("wgpu backend");
        let renderer = SplatRenderer::new(&rs.device, rs.target_format);
        rs.renderer.write().callback_resources.insert(renderer);
        log::info!("display on {} ({:?})", rs.adapter.get_info().name, rs.adapter.get_info().backend);
        let (jobs, done) = spawn_worker(cli.model.clone(), cli.accel, cc.egui_ctx.clone());
        let mut app = App {
            jobs,
            done,
            loaded: None,
            status: "Drop a photo here".into(),
            busy: false,
            wiggle: cli.wiggle,
            zoom: 1.0,
            started: Instant::now(),
        };
        if let Some(f) = cli.file {
            app.open(f);
        }
        app
    }

    fn open(&mut self, path: PathBuf) {
        self.busy = true;
        let _ = self.jobs.send(Job::Open(path));
    }

    fn show_scene(&mut self, frame: &eframe::Frame, scene: Scene) {
        let rs = frame.wgpu_render_state().expect("wgpu backend");
        let camera = OrbitCamera::new(scene.focus_depth());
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
        self.loaded = Some(Loaded { scene: Arc::new(scene), sorter: Sorter::new(positions), camera, last_sorted: None });
    }

    fn save_ply(&mut self) {
        let Some(l) = &self.loaded else { return };
        if let Some(path) = rfd::FileDialog::new().add_filter("Gaussian splats", &["ply"]).set_file_name("scene.ply").save_file() {
            self.status = match l.scene.save_ply(&path) {
                Ok(()) => format!("Saved {}", path.display()),
                Err(e) => format!("Couldn't save: {e:#}"),
            };
        }
    }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        let ctx = &ui.ctx().clone();
        while let Ok(d) = self.done.try_recv() {
            match d {
                Done::Status(s) => self.status = s,
                Done::Scene(path, r) => {
                    self.busy = false;
                    match r {
                        Ok(scene) => self.show_scene(frame, scene),
                        Err(e) => {
                            log::error!("{}: {e:#}", path.display());
                            self.status = format!("Couldn't open {}: {e:#}", path.display());
                        }
                    }
                }
            }
        }
        let dropped: Vec<PathBuf> = ctx.input(|i| i.raw.dropped_files.iter().map(|f| f.path().to_path_buf()).filter(|p| !p.as_os_str().is_empty()).collect());
        if let Some(p) = dropped.into_iter().next() {
            self.open(p);
        }

        egui::Panel::top("bar").show(ui, |ui| {
            ui.horizontal(|ui| {
                if ui.button("Open…").clicked()
                    && let Some(p) = rfd::FileDialog::new()
                        .add_filter("Photos and splats", &["jpg", "jpeg", "png", "webp", "bmp", "tif", "tiff", "ply"])
                        .pick_file()
                {
                    self.open(p);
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
                    ui.checkbox(&mut self.wiggle, "Wiggle");
                });
                ui.separator();
                if self.busy {
                    ui.spinner();
                }
                ui.label(&self.status);
            });
        });

        egui::CentralPanel::default().frame(egui::Frame::NONE).show(ui, |ui| {
            let rect = ui.max_rect();
            let response = ui.allocate_rect(rect, egui::Sense::click_and_drag());
            let Some(l) = &mut self.loaded else {
                ui.painter().text(
                    rect.center(),
                    egui::Align2::CENTER_CENTER,
                    if self.busy { "Working…" } else { "Drop a photo here" },
                    egui::FontId::proportional(28.0),
                    egui::Color32::GRAY,
                );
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
                        self.zoom = (self.zoom * (scroll * 0.002).exp()).clamp(0.3, 8.0);
                    } else {
                        l.camera.dolly(scroll * 0.002);
                    }
                }
            }
            let mut cam = l.camera;
            if self.wiggle {
                let t = self.started.elapsed().as_secs_f32() * 1.6;
                cam.orbit(0.07 * t.cos(), 0.04 * t.sin());
                ctx.request_repaint();
            }
            let view = cam.view(size, l.scene.image_size, l.scene.focal_px, self.zoom);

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
            ui.painter().add(egui_wgpu::Callback::new_paint_callback(rect, SplatCallback { view }));
        });
    }
}

struct SplatCallback {
    view: camera::View,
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
        r.draw(device, queue, encoder, &self.view, BACKGROUND);
        Vec::new()
    }

    fn paint(&self, _info: egui::PaintCallbackInfo, pass: &mut wgpu::RenderPass<'static>, resources: &egui_wgpu::CallbackResources) {
        let r: &SplatRenderer = resources.get().unwrap();
        r.composite(pass);
    }
}

fn gui(cli: Cli) -> Result<()> {
    let mut setup = egui_wgpu::WgpuSetupCreateNew::without_display_handle();
    setup.device_descriptor = Arc::new(|adapter| wgpu::DeviceDescriptor {
        label: Some("diorama"),
        required_limits: render::limits(adapter),
        ..Default::default()
    });
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_title("Diorama").with_inner_size([1280.0, 860.0]).with_drag_and_drop(true),
        renderer: eframe::Renderer::Wgpu,
        wgpu_options: egui_wgpu::WgpuConfiguration { wgpu_setup: egui_wgpu::WgpuSetup::CreateNew(setup), ..Default::default() },
        ..Default::default()
    };
    eframe::run_native("Diorama", options, Box::new(|cc| Ok(Box::new(App::new(cc, cli)))))
        .map_err(|e| anyhow::anyhow!("{e}"))
}

// ---------------------------------------------------------------- NVIDIA runtime

/// Puts the NVIDIA DLLs that ONNX Runtime's CUDA/TensorRT providers need on PATH: from
/// `DIORAMA_GPU_RUNTIME`, or a `gpu-runtime` folder next to the program, in the current
/// folder or in the data folder (scripts/fetch-gpu-runtime.ps1 makes one).
#[cfg(windows)]
fn add_gpu_runtime_to_path() {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(d) = std::env::var_os("DIORAMA_GPU_RUNTIME") {
        candidates.push(d.into());
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        candidates.push(dir.join("gpu-runtime"));
    }
    candidates.push(PathBuf::from("gpu-runtime"));
    candidates.push(infer::data_dir().join("gpu-runtime"));
    let Some(dir) = candidates.into_iter().find(|d| d.join("cudart64_13.dll").exists()) else {
        log::debug!("no gpu-runtime folder; relying on PATH for the NVIDIA DLLs");
        return;
    };
    log::info!("using NVIDIA runtime from {}", dir.display());
    let path = std::env::var_os("PATH").unwrap_or_default();
    let joined = std::env::join_paths(std::iter::once(dir).chain(std::env::split_paths(&path))).unwrap_or(path);
    // SAFETY: called at startup, before any other threads exist.
    unsafe { std::env::set_var("PATH", joined) };
}
