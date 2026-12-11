//! Diorama: drop in a photo, get a 3D scene you can tilt and move.

#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

mod app;
mod camera;
mod gaussians;
mod infer;
mod model;
mod render;
mod sort;

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result};
use clap::Parser;
use eframe::egui_wgpu;

use camera::{Motion, OrbitCamera};
use gaussians::Scene;
use infer::{Accelerator, Predictor};
use render::{DrawOptions, SplatRenderer};

const BACKGROUND: [f32; 3] = [0.003, 0.003, 0.004];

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
    /// Start with the camera moving (side-to-side, orbit, circle, push-in, off).
    #[arg(long)]
    motion: Option<Motion>,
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
        /// Lens, in mm (35 mm-equivalent), instead of the photo's EXIF.
        #[arg(long)]
        lens: Option<f32>,
        /// Hide what the photo didn't see.
        #[arg(long)]
        crop: bool,
    },
    /// Download the SHARP model into the data folder.
    FetchModel {
        /// Accept the Apple Machine Learning Research Model License (non-commercial research
        /// use only), which comes with the model.
        #[arg(long)]
        accept_license: bool,
    },
}

fn main() -> std::process::ExitCode {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info,wgpu_core=warn,wgpu_hal=warn,naga=warn")).init();
    let cli = Cli::parse();
    #[cfg(windows)]
    add_gpu_runtime_to_path();
    let result = match cli.command {
        Some(Command::Render { ref input, ref out, width, ref views, ref ply, repeat, bench, lens, crop }) => {
            headless(&cli, input, out, width, views, ply.as_deref(), repeat, bench, lens, crop)
        }
        Some(Command::FetchModel { accept_license }) => fetch_model(accept_license),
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

/// A photo through the model (with the lens given, else its own), or a .ply as it is.
fn make_scene(path: &Path, lens: Option<f32>, predictor: &mut Option<Predictor>, model: Option<&Path>, accel: Option<Accelerator>) -> Result<Scene> {
    if is_ply(path) {
        return Scene::load_ply(path);
    }
    let photo = infer::load_photo(path, lens)?;
    if predictor.is_none() {
        let model = infer::find_model(model).context("no SHARP model found (sharp.onnx): run `diorama fetch-model`, or see the README")?;
        log::info!("loading {}", model.display());
        *predictor = Some(Predictor::open(&model, accel, &infer::data_dir())?);
    }
    let mut scene = predictor.as_mut().unwrap().predict(&photo)?;
    scene.lens = Some((photo.lens_mm, photo.lens_from_exif));
    Ok(scene)
}

fn fetch_model(accept_license: bool) -> Result<()> {
    if !accept_license {
        println!("{}\n", model::LICENSE);
        println!("The SHARP model comes under the license above: non-commercial research use only.");
        println!("Run `diorama fetch-model --accept-license` to accept it and download the model.");
        return Ok(());
    }
    let dir = infer::data_dir();
    println!("{}", model::ATTRIBUTION);
    let last = std::cell::Cell::new(0u64);
    model::download(&dir, &|got, total| {
        if got - last.get() > total / 20 || got == total {
            last.set(got);
            log::info!("{:.0} / {:.0} MB", got as f64 / 1e6, total as f64 / 1e6);
        }
    })?;
    log::info!("model is in {}", dir.display());
    Ok(())
}

// ---------------------------------------------------------------- headless

#[allow(clippy::too_many_arguments)]
fn headless(cli: &Cli, input: &Path, out: &Path, width: u32, views: &[String], ply: Option<&Path>, repeat: u32, bench: u32, lens: Option<f32>, crop: bool) -> Result<()> {
    let mut predictor = None;
    let mut scene = make_scene(input, lens, &mut predictor, cli.model.as_deref(), cli.accel)?;
    for _ in 1..repeat {
        scene = make_scene(input, lens, &mut predictor, cli.model.as_deref(), cli.accel)?;
    }
    let opts = DrawOptions {
        background: BACKGROUND,
        crop: crop.then(|| [scene.image_size.0 as f32 / (2.0 * scene.focal_px), scene.image_size.1 as f32 / (2.0 * scene.focal_px)]),
    };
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
    let mut cam = OrbitCamera::new(scene.focus_depth(), None);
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
                renderer.draw(&device, &queue, &mut encoder, &v0, &opts);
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
        renderer.draw(&device, &queue, &mut encoder, &view, &opts);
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
    eframe::run_native("Diorama", options, Box::new(|cc| Ok(Box::new(app::App::new(cc, cli.file, cli.model, cli.accel, cli.motion)))))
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
