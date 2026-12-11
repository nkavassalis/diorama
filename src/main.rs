//! Diorama: drop in a photo, get a 3D scene you can tilt and move.

#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

mod app;
mod camera;
mod export;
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

use camera::{Direction, Motion, OrbitCamera, Pose};
use gaussians::Scene;
use infer::{Accelerator, Predictor};
use render::DrawOptions;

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
    /// Open the export window for this video, animation or photo.
    #[arg(long, value_name = "FILE")]
    export: Option<PathBuf>,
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
    /// Make a video with the camera moving: from a photo or .ply (a loop), or from a video or
    /// animated GIF, every frame through SHARP. Writes .mp4 (needs ffmpeg) or .gif.
    Export {
        input: PathBuf,
        #[arg(short, long)]
        out: PathBuf,
        #[arg(long, default_value = "side-to-side")]
        motion: Motion,
        /// Which way side-to-side and swing go (auto: along the frame's longer side).
        #[arg(long, default_value = "auto")]
        direction: Direction,
        /// Start the camera turned YAW,PITCH degrees from straight on (e.g. 0,-8 looks down
        /// from a little above); the motion goes around there.
        #[arg(long, value_parser = parse_angles, allow_hyphen_values = true)]
        angle: Option<(f32, f32)>,
        /// Cycles a second.
        #[arg(long, default_value_t = 0.2)]
        speed: f32,
        /// 0..1 of the motion's range.
        #[arg(long, default_value_t = 0.5)]
        amount: f32,
        /// Output width (default: the source's, up to 1280).
        #[arg(long)]
        width: Option<u32>,
        /// For a photo: frames a second and length (rounded to whole motion cycles).
        #[arg(long, default_value_t = 30.0)]
        fps: f32,
        #[arg(long, default_value_t = 5.0)]
        seconds: f32,
        /// For a clip: use from here (seconds)…
        #[arg(long, default_value_t = 0.0)]
        start: f32,
        /// …to here (seconds).
        #[arg(long)]
        end: Option<f32>,
        /// For a clip: at most this many frames a second.
        #[arg(long)]
        max_fps: Option<f32>,
        /// Lens, in mm (35 mm-equivalent).
        #[arg(long)]
        lens: Option<f32>,
        /// Keep the smeared edges past the photo's frame.
        #[arg(long)]
        no_crop: bool,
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
        Some(Command::Export { ref input, ref out, motion, direction, angle, speed, amount, width, fps, seconds, start, end, max_fps, lens, no_crop }) => {
            let opts = export::Options {
                motion,
                direction,
                pose: angle.map_or_else(Pose::default, |(y, p)| Pose::angled(y.to_radians(), p.to_radians())),
                speed,
                amount,
                crop: !no_crop,
                width,
                fps,
                seconds,
                lens,
                start,
                end,
                max_fps,
                ..Default::default()
            };
            let mut predictor = None;
            let t = Instant::now();
            let last = std::cell::Cell::new(Instant::now());
            export::run(
                input,
                out,
                &opts,
                &mut predictor,
                cli.model.as_deref(),
                cli.accel,
                &|p| {
                    let (done, total) = (p.done, p.total);
                    if last.get().elapsed().as_secs_f32() > 2.0 || done == total {
                        last.set(Instant::now());
                        log::info!("frame {done}/{total} ({:.1}s)", t.elapsed().as_secs_f32());
                    }
                },
                &std::sync::atomic::AtomicBool::new(false),
            )
            .map(|()| log::info!("wrote {} in {:.1}s", out.display(), t.elapsed().as_secs_f32()))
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

    let (iw, ih) = scene.image_size;
    let height = (width as f32 * ih as f32 / iw as f32).round() as u32;
    let mut off = render::Offscreen::new((width, height))?;
    log::info!("rendering on {}", off.adapter);
    let positions: Vec<[f32; 3]> = scene.splats.iter().map(|s| s.pos).collect();
    let mut cam = OrbitCamera::new(scene.focus_depth(), None);
    let v0 = cam.view((width, height), scene.image_size, scene.focal_px, 1.0);
    off.renderer.set_scene(&off.device, &scene.splats, &sort::sort(&positions, v0.position, v0.forward));

    if bench > 0 {
        let mut run = |n: u32| -> Result<f64> {
            let t = Instant::now();
            for _ in 0..n {
                let mut encoder = off.device.create_command_encoder(&Default::default());
                off.renderer.draw(&off.device, &off.queue, &mut encoder, &v0, &opts);
                off.queue.submit([encoder.finish()]);
            }
            off.device.poll(wgpu::PollType::wait_indefinitely())?;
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
        off.renderer.set_order(&off.queue, &sort::sort(&positions, view.position, view.forward));
        let t_sort = t.elapsed();
        let pixels = off.render(&view, &opts)?;
        let t_draw = t.elapsed() - t_sort;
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
    eframe::run_native("Diorama", options, Box::new(|cc| Ok(Box::new(app::App::new(cc, cli.file, cli.model, cli.accel, cli.motion, cli.export)))))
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

/// "yaw,pitch" in degrees.
fn parse_angles(s: &str) -> Result<(f32, f32), String> {
    let (y, p) = s.split_once(',').ok_or("expected YAW,PITCH, e.g. 0,-8")?;
    Ok((y.trim().parse().map_err(|e| format!("yaw: {e}"))?, p.trim().parse().map_err(|e| format!("pitch: {e}"))?))
}
