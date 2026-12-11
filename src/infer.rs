//! Runs SHARP (exported to ONNX) on a photo with ONNX Runtime: DirectML, else CUDA, else
//! the CPU (TensorRT when asked for).

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, anyhow};
use ort::ep::ExecutionProviderDispatch;
use ort::session::Session;
use ort::value::{Tensor, TensorRef};
use rayon::prelude::*;

use crate::gaussians::{RawGaussians, Scene};

/// The model's fixed input size.
pub const SIZE: usize = 1536;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Accelerator {
    TensorRt,
    Cuda,
    DirectMl,
    /// WebGPU (Metal on macOS).
    WebGpu,
    Cpu,
}

impl std::fmt::Display for Accelerator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Accelerator::TensorRt => "TensorRT",
            Accelerator::Cuda => "CUDA",
            Accelerator::DirectMl => "DirectML",
            Accelerator::WebGpu => "WebGPU",
            Accelerator::Cpu => "CPU",
        })
    }
}

impl std::str::FromStr for Accelerator {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        Ok(match s.to_ascii_lowercase().as_str() {
            "tensorrt" | "trt" => Accelerator::TensorRt,
            "cuda" => Accelerator::Cuda,
            "directml" | "dml" => Accelerator::DirectMl,
            "webgpu" => Accelerator::WebGpu,
            "cpu" => Accelerator::Cpu,
            _ => anyhow::bail!("unknown accelerator {s} (tensorrt, cuda, directml, webgpu or cpu)"),
        })
    }
}

/// A photo ready for the model.
pub struct Photo {
    pub width: u32,
    pub height: u32,
    pub focal_px: f32,
    /// The lens it was taken with, 35 mm-equivalent, and whether that came from EXIF.
    pub lens_mm: f32,
    pub lens_from_exif: bool,
    /// [3, SIZE, SIZE], sRGB in 0..1.
    pub input: Vec<f32>,
}

pub struct Predictor {
    session: Session,
    pub accelerator: Accelerator,
}

fn environment() -> Result<ort::environment::Environment> {
    static ENV: std::sync::OnceLock<ort::environment::Environment> = std::sync::OnceLock::new();
    if let Some(e) = ENV.get() {
        return Ok(e.clone());
    }
    let env = ort::init().with_name("diorama").build()?;
    Ok(ENV.get_or_init(|| env).clone())
}

impl Predictor {
    /// Opens the model on `want`, or (None) on the fastest accelerator that works.
    pub fn open(model: &Path, want: Option<Accelerator>, cache: &Path) -> Result<Predictor> {
        // Linux: load the CUDA and cuDNN libraries where ONNX Runtime will find them.
        #[cfg(all(target_os = "linux", feature = "cuda"))]
        crate::gpu_runtime::setup();
        let env = environment()?;
        let tries: Vec<Accelerator> = match want {
            Some(a) => vec![a],
            None => {
                let mut t = Vec::new();
                // DirectML first: with the float16 model it's as fast as CUDA (RTX 5070 Ti:
                // 0.51 s against 0.61 s a photo), comes with Windows, and runs on any GPU.
                if cfg!(feature = "directml") {
                    t.push(Accelerator::DirectMl);
                }
                if cfg!(feature = "cuda") {
                    t.push(Accelerator::Cuda);
                }
                if cfg!(feature = "webgpu") {
                    t.push(Accelerator::WebGpu);
                }
                t.push(Accelerator::Cpu);
                t
            }
        };
        let mut last = None;
        for a in tries {
            let t = Instant::now();
            let result = (|| -> Result<Session> {
                let mut b = Session::builder(&env)?
                    .with_optimization_level(ort::session::builder::GraphOptimizationLevel::All)
                    .map_err(|e| anyhow!("{e}"))?;
                if a == Accelerator::DirectMl {
                    b = b.with_memory_pattern(false).map_err(|e| anyhow!("{e}"))?;
                    b = b.with_parallel_execution(false).map_err(|e| anyhow!("{e}"))?;
                }
                let eps = providers(a, cache);
                if !eps.is_empty() {
                    b = b.with_execution_providers(eps).map_err(|e| anyhow!("{e}"))?;
                }
                Ok(b.commit_from_file(model)?)
            })();
            match result {
                Ok(session) => {
                    log::info!("model loaded on {a} in {:.1}s", t.elapsed().as_secs_f32());
                    return Ok(Predictor { session, accelerator: a });
                }
                Err(e) => {
                    log::warn!("{a} isn't available: {e:#}");
                    last = Some(e);
                }
            }
        }
        Err(last.unwrap_or_else(|| anyhow!("no accelerator to try")))
    }

    pub fn predict(&mut self, photo: &Photo) -> Result<Scene> {
        let t = Instant::now();
        let disparity = photo.focal_px / photo.width as f32;
        // Hand the scratch memory back after the run (gigabytes): the viewer and other
        // programs need it more than the next photo does. Kept, on Windows, it pushes
        // everything else on the GPU (and later runs) out into shared memory, 50x slower.
        let mut options = ort::session::RunOptions::new()?;
        match self.accelerator {
            Accelerator::Cuda | Accelerator::TensorRt => options.set("memory.enable_memory_arena_shrinkage", "gpu:0")?,
            Accelerator::Cpu => options.set("memory.enable_memory_arena_shrinkage", "cpu:0")?,
            Accelerator::DirectMl | Accelerator::WebGpu => {}
        }
        let outputs = self.session.run_with_options(
            ort::inputs![
                "image" => TensorRef::from_array_view(([1usize, 3, SIZE, SIZE], photo.input.as_slice()))?,
                "disparity_factor" => Tensor::from_array(([1usize], vec![disparity]))?,
            ],
            &options,
        )?;
        let t_run = t.elapsed();
        let get = |name: &str| -> Result<&[f32]> { Ok(outputs[name].try_extract_tensor::<f32>().with_context(|| format!("output {name}"))?.1) };
        let raw = RawGaussians {
            means: get("means")?,
            scales: get("scales")?,
            quats: get("quats")?,
            colors: get("colors")?,
            opacities: get("opacities")?,
        };
        let scene = Scene::from_model(raw, (photo.width, photo.height), photo.focal_px);
        log::info!(
            "{} Gaussians: inference {:.2}s, unprojection {:.2}s ({})",
            scene.splats.len(),
            t_run.as_secs_f32(),
            (t.elapsed() - t_run).as_secs_f32(),
            self.accelerator
        );
        Ok(scene)
    }
}

#[allow(unused_variables, unused_mut)]
fn providers(a: Accelerator, cache: &Path) -> Vec<ExecutionProviderDispatch> {
    #[allow(unused_imports)]
    use ort::ep::*;
    let mut list: Vec<ExecutionProviderDispatch> = Vec::new();
    #[cfg(feature = "tensorrt")]
    if a == Accelerator::TensorRt {
        let dir = cache.join("trt-cache");
        let _ = std::fs::create_dir_all(&dir);
        list.push(
            TensorRT::default()
                .with_fp16(true)
                .with_engine_cache(true)
                .with_engine_cache_path(dir.display())
                .with_timing_cache(true)
                .with_timing_cache_path(dir.display())
                .build()
                .error_on_failure(),
        );
    }
    #[cfg(feature = "cuda")]
    if matches!(a, Accelerator::Cuda | Accelerator::TensorRt) {
        // Exact-size growth, so that shrinking after a run gives it all back.
        let cuda = CUDA::default().with_tf32(true).with_arena_extend_strategy(ArenaExtendStrategy::SameAsRequested);
        list.push(cuda.build().error_on_failure());
    }
    #[cfg(feature = "directml")]
    if a == Accelerator::DirectMl {
        list.push(DirectML::default().build().error_on_failure());
    }
    #[cfg(feature = "webgpu")]
    if a == Accelerator::WebGpu {
        list.push(WebGPU::default().build().error_on_failure());
    }
    list
}

/// Loads a photo: applies its EXIF orientation, reads its focal length (35 mm equivalent;
/// 30 mm if it has none, like SHARP) unless `lens_mm` is given, and resizes it for the model.
pub fn load_photo(path: &Path, lens_mm: Option<f32>) -> Result<Photo> {
    let rgb = decode_image(path)?;
    Ok(photo_from_rgb(&rgb, lens_mm, focal_35mm(path)))
}

/// An image file as RGB, turned the way its EXIF says.
pub fn decode_image(path: &Path) -> Result<image::RgbImage> {
    use image::ImageDecoder;
    let reader = image::ImageReader::open(path)
        .with_context(|| format!("opening {}", path.display()))?
        .with_guessed_format()?;
    let mut decoder = reader.into_decoder().with_context(|| format!("reading {}", path.display()))?;
    let orientation = decoder.orientation().unwrap_or(image::metadata::Orientation::NoTransforms);
    let mut img = image::DynamicImage::from_decoder(decoder).with_context(|| format!("decoding {}", path.display()))?;
    img.apply_orientation(orientation);
    Ok(img.to_rgb8())
}

/// A frame ready for the model: the lens is `lens_mm`, else `exif_mm`, else 30 mm
/// (35 mm-equivalent).
pub fn photo_from_rgb(rgb: &image::RgbImage, lens_mm: Option<f32>, exif_mm: Option<f32>) -> Photo {
    let (width, height) = rgb.dimensions();
    let f_35 = lens_mm.or(exif_mm).unwrap_or(30.0);
    let focal_px = f_35 * ((width as f32).powi(2) + (height as f32).powi(2)).sqrt() / (36.0f32.powi(2) + 24.0f32.powi(2)).sqrt();
    let input = resize_for_model(rgb.as_raw(), width as usize, height as usize);
    Photo { width, height, focal_px, lens_mm: f_35, lens_from_exif: lens_mm.is_none() && exif_mm.is_some(), input }
}

pub fn focal_35mm(path: &Path) -> Option<f32> {
    let file = std::fs::File::open(path).ok()?;
    let exif = exif::Reader::new().read_from_container(&mut std::io::BufReader::new(file)).ok()?;
    let get = |tag| -> Option<f32> {
        let f = exif.get_field(tag, exif::In::PRIMARY)?;
        match &f.value {
            exif::Value::Short(v) => v.first().map(|x| *x as f32),
            exif::Value::Rational(v) => v.first().map(|r| r.to_f32()),
            exif::Value::Long(v) => v.first().map(|x| *x as f32),
            _ => None,
        }
    };
    if let Some(f) = get(exif::Tag::FocalLengthIn35mmFilm).filter(|f| *f >= 1.0) {
        return Some(f);
    }
    let f = get(exif::Tag::FocalLength)?;
    // SHARP's crude guess for phone-sized sensors.
    Some(if f < 10.0 { f * 8.4 } else { f })
}

/// Bilinear resize to SIZE×SIZE with corners aligned (PyTorch's align_corners=True), to
/// planar 0..1 floats.
fn resize_for_model(rgb: &[u8], w: usize, h: usize) -> Vec<f32> {
    let mut out = vec![0f32; 3 * SIZE * SIZE];
    let sx = if SIZE > 1 { (w - 1) as f32 / (SIZE - 1) as f32 } else { 0.0 };
    let sy = if SIZE > 1 { (h - 1) as f32 / (SIZE - 1) as f32 } else { 0.0 };
    let (r, rest) = out.split_at_mut(SIZE * SIZE);
    let (g, b) = rest.split_at_mut(SIZE * SIZE);
    r.par_chunks_mut(SIZE).zip(g.par_chunks_mut(SIZE)).zip(b.par_chunks_mut(SIZE)).enumerate().for_each(
        |(y, ((rr, gg), bb))| {
            let fy = y as f32 * sy;
            let y0 = (fy as usize).min(h - 1);
            let y1 = (y0 + 1).min(h - 1);
            let ty = fy - y0 as f32;
            for x in 0..SIZE {
                let fx = x as f32 * sx;
                let x0 = (fx as usize).min(w - 1);
                let x1 = (x0 + 1).min(w - 1);
                let tx = fx - x0 as f32;
                let px = |xx: usize, yy: usize, c: usize| rgb[(yy * w + xx) * 3 + c] as f32;
                for (c, dst) in [&mut *rr, &mut *gg, &mut *bb].into_iter().enumerate() {
                    let top = px(x0, y0, c) * (1.0 - tx) + px(x1, y0, c) * tx;
                    let bot = px(x0, y1, c) * (1.0 - tx) + px(x1, y1, c) * tx;
                    dst[x] = (top * (1.0 - ty) + bot * ty) / 255.0;
                }
            }
        },
    );
    out
}

/// Where the model and caches live: `%LOCALAPPDATA%\Diorama` on Windows,
/// `~/.local/share/diorama` elsewhere; `DIORAMA_DATA` overrides it.
pub fn data_dir() -> PathBuf {
    if let Some(d) = std::env::var_os("DIORAMA_DATA") {
        return PathBuf::from(d);
    }
    #[cfg(windows)]
    if let Some(d) = std::env::var_os("LOCALAPPDATA") {
        return PathBuf::from(d).join("Diorama");
    }
    #[cfg(target_os = "macos")]
    if let Some(d) = std::env::var_os("HOME") {
        return PathBuf::from(d).join("Library/Application Support/Diorama");
    }
    if let Some(d) = std::env::var_os("XDG_DATA_HOME") {
        return PathBuf::from(d).join("diorama");
    }
    std::env::var_os("HOME").map(PathBuf::from).unwrap_or_default().join(".local/share/diorama")
}

/// The model file: `--model`, else `sharp.onnx` next to the executable, in the current
/// folder, or in the data folder.
pub fn find_model(explicit: Option<&Path>) -> Option<PathBuf> {
    if let Some(p) = explicit {
        return Some(p.to_path_buf());
    }
    let mut c = Vec::new();
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        c.push(dir.join("sharp.onnx"));
    }
    c.push(PathBuf::from("sharp.onnx"));
    c.push(data_dir().join("sharp.onnx"));
    // Both files: the weights come separately and are downloaded last.
    c.into_iter().find(|p| p.exists() && p.with_file_name("sharp.onnx.data").exists())
}
