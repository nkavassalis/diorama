//! Exporting a moving-camera video: from a photo or .ply (one scene, the camera loops), or
//! from a clip (a video, or an animated GIF/WebP), where every frame goes through SHARP and
//! the camera moves across the whole thing. Writes MP4 (with ffmpeg) or GIF.
//!
//! Not real time: SHARP takes about half a second a frame on a fast GPU.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{Context, Result, bail};
use image::RgbImage;

use crate::camera::{Direction, Motion, OrbitCamera, Pose};
use crate::gaussians::Scene;
use crate::infer::{self, Accelerator, Predictor};
use crate::render::{DrawOptions, Offscreen};
use crate::sort;

#[derive(Clone, Debug)]
pub struct Options {
    pub motion: Motion,
    pub direction: Direction,
    /// Where the camera starts (and moves around), relative to straight on.
    pub pose: Pose,
    /// Cycles a second.
    pub speed: f32,
    pub amount: f32,
    pub crop: bool,
    /// Linear RGB.
    pub background: [f32; 3],
    /// Output width (even); None: the source's, up to 1280.
    pub width: Option<u32>,
    /// For a photo or .ply: frames a second and length.
    pub fps: f32,
    pub seconds: f32,
    /// Lens (35 mm-equivalent); None: the photo's EXIF, else 30 mm.
    pub lens: Option<f32>,
    /// For a clip: the part to use, in seconds.
    pub start: f32,
    pub end: Option<f32>,
    /// For a clip: at most this many frames a second (fewer frames, quicker).
    pub max_fps: Option<f32>,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            motion: Motion::SideToSide,
            direction: Direction::Auto,
            pose: Pose::default(),
            speed: 0.2,
            amount: 0.5,
            crop: true,
            background: [0.003, 0.003, 0.004],
            width: None,
            fps: 30.0,
            seconds: 5.0,
            lens: None,
            start: 0.0,
            end: None,
            max_fps: None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// One image.
    Still,
    /// A 3DGS .ply.
    Ply,
    /// Frames from an animated GIF or WebP.
    Animated,
    /// A video file (through ffmpeg).
    Video,
}

/// What an input is.
#[derive(Clone, Debug)]
pub struct Info {
    pub kind: Kind,
    pub width: u32,
    pub height: u32,
    /// For clips.
    pub fps: f32,
    pub duration: f32,
}

impl Info {
    pub fn is_clip(&self) -> bool {
        matches!(self.kind, Kind::Animated | Kind::Video)
    }
}

const VIDEO_EXTS: &[&str] = &["mp4", "mov", "m4v", "mkv", "webm", "avi", "wmv", "mpg", "mpeg", "ts", "mts", "3gp"];

fn ext(path: &Path) -> String {
    path.extension().map(|e| e.to_string_lossy().to_ascii_lowercase()).unwrap_or_default()
}

pub fn is_video(path: &Path) -> bool {
    VIDEO_EXTS.contains(&ext(path).as_str())
}

/// A video or an animated GIF/WebP: something with frames, rather than one photo.
pub fn is_clip_file(path: &Path) -> bool {
    use image::AnimationDecoder;
    if is_video(path) {
        return true;
    }
    let Ok(f) = std::fs::File::open(path) else { return false };
    let r = std::io::BufReader::new(f);
    match ext(path).as_str() {
        "gif" => image::codecs::gif::GifDecoder::new(r).is_ok_and(|d| d.into_frames().take(2).count() == 2),
        "webp" => image::codecs::webp::WebPDecoder::new(r).is_ok_and(|d| d.has_animation()),
        _ => false,
    }
}

/// ffmpeg or ffprobe: next to the program (or in an `ffmpeg` folder there), else on PATH.
pub fn tool(name: &str) -> Option<PathBuf> {
    let exe = format!("{name}{}", std::env::consts::EXE_SUFFIX);
    let mut dirs: Vec<PathBuf> = Vec::new();
    if let Ok(me) = std::env::current_exe()
        && let Some(d) = me.parent()
    {
        dirs.extend([d.to_path_buf(), d.join("ffmpeg"), d.join("ffmpeg").join("bin")]);
    }
    if let Some(path) = std::env::var_os("PATH") {
        dirs.extend(std::env::split_paths(&path));
    }
    dirs.into_iter().map(|d| d.join(&exe)).find(|p| p.is_file())
}

/// How to get ffmpeg, for messages.
pub const FFMPEG_HELP: &str = if cfg!(windows) {
    "install it (ffmpeg.org), or put ffmpeg.exe and ffprobe.exe next to diorama.exe"
} else if cfg!(target_os = "macos") {
    "install it (`brew install ffmpeg`, or ffmpeg.org), or put ffmpeg and ffprobe next to diorama"
} else {
    "install it (`sudo apt install ffmpeg` or your distribution's equivalent), or put ffmpeg and ffprobe next to diorama"
};

fn need_tool(name: &str, why: &str) -> Result<PathBuf> {
    tool(name).with_context(|| format!("{why} needs ffmpeg: {}", FFMPEG_HELP))
}

/// Hides the console window ffmpeg would otherwise open from the windowed app.
fn quiet(cmd: &mut Command) -> &mut Command {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    cmd
}

/// The frames of an animated GIF/WebP with their start times, or None if it's a still.
fn animated_frames(path: &Path) -> Result<Option<Vec<(f32, RgbImage)>>> {
    use image::AnimationDecoder;
    let e = ext(path);
    let open = || -> Result<_> { Ok(std::io::BufReader::new(std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?)) };
    let frames: Vec<image::Frame> = match e.as_str() {
        "gif" => image::codecs::gif::GifDecoder::new(open()?)?.into_frames().collect::<Result<_, _>>()?,
        "webp" => {
            let d = image::codecs::webp::WebPDecoder::new(open()?)?;
            if !d.has_animation() {
                return Ok(None);
            }
            d.into_frames().collect::<Result<_, _>>()?
        }
        _ => return Ok(None),
    };
    if frames.len() < 2 {
        return Ok(None);
    }
    let mut t = 0.0;
    let mut out = Vec::with_capacity(frames.len());
    for f in frames {
        let (n, d) = f.delay().numer_denom_ms();
        let rgb = image::DynamicImage::ImageRgba8(f.into_buffer()).to_rgb8();
        out.push((t, rgb));
        t += (n as f32 / d.max(1) as f32 / 1000.0).max(0.02);
    }
    Ok(Some(out))
}

/// Looks at an input: what it is, how big, how long.
pub fn probe(path: &Path) -> Result<Info> {
    if crate::is_ply(path) {
        let s = Scene::load_ply(path)?;
        return Ok(Info { kind: Kind::Ply, width: s.image_size.0, height: s.image_size.1, fps: 0.0, duration: 0.0 });
    }
    if is_video(path) {
        let ffprobe = need_tool("ffprobe", "Reading video")?;
        let out = quiet(Command::new(ffprobe).args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,avg_frame_rate,r_frame_rate:stream_side_data=rotation:format=duration",
            "-of",
            "json",
        ]))
        .arg(path)
        .output()
        .context("running ffprobe")?;
        if !out.status.success() {
            bail!("ffprobe couldn't read {}: {}", path.display(), String::from_utf8_lossy(&out.stderr).trim());
        }
        let j: serde_json::Value = serde_json::from_slice(&out.stdout)?;
        let st = j["streams"].get(0).context("no video stream")?;
        // The size as ffmpeg delivers frames: turned the way the file says (phones store
        // portrait video as landscape plus a rotation, in more than one way).
        let (w, h) = decoded_size(path)?;
        let rate = |v: &serde_json::Value| -> Option<f32> {
            let (n, d) = v.as_str()?.split_once('/')?;
            let (n, d): (f32, f32) = (n.parse().ok()?, d.parse().ok()?);
            (d > 0.0 && n > 0.0).then_some(n / d)
        };
        // The average rate counts the frames really there; with variable frame rate the
        // nominal one can be far higher. Over 60 isn't worth making 3D frame by frame.
        let fps = rate(&st["avg_frame_rate"]).or_else(|| rate(&st["r_frame_rate"])).unwrap_or(30.0).clamp(1.0, 60.0);
        let duration = j["format"]["duration"].as_str().and_then(|d| d.parse().ok()).unwrap_or(0.0);
        if w == 0 || h == 0 {
            bail!("couldn't tell the size of {}", path.display());
        }
        return Ok(Info { kind: Kind::Video, width: w, height: h, fps, duration });
    }
    if let Some(frames) = animated_frames(path)? {
        let (w, h) = frames[0].1.dimensions();
        let duration = frames.last().map_or(0.0, |f| f.0) + frames.last().map_or(0.1, |_| 0.1);
        let fps = frames.len() as f32 / duration.max(0.01);
        return Ok(Info { kind: Kind::Animated, width: w, height: h, fps, duration });
    }
    let (w, h) = image::image_dimensions(path).with_context(|| format!("reading {}", path.display()))?;
    Ok(Info { kind: Kind::Still, width: w, height: h, fps: 0.0, duration: 0.0 })
}

/// The size of a video's frames as ffmpeg decodes them (rotation applied), from the first
/// frame's PPM header.
fn decoded_size(path: &Path) -> Result<(u32, u32)> {
    let ffmpeg = need_tool("ffmpeg", "Reading video")?;
    let out = quiet(Command::new(ffmpeg).args(["-v", "error"]))
        .arg("-i")
        .arg(path)
        .args(["-frames:v", "1", "-f", "image2pipe", "-c:v", "ppm", "-"])
        .output()
        .context("running ffmpeg")?;
    // "P6\n<w> <h>\n255\n"
    let head = String::from_utf8_lossy(&out.stdout[..out.stdout.len().min(64)]).into_owned();
    let mut it = head.split_ascii_whitespace();
    if it.next() != Some("P6") {
        bail!("ffmpeg couldn't decode {}: {}", path.display(), String::from_utf8_lossy(&out.stderr).trim());
    }
    let w: u32 = it.next().and_then(|v| v.parse().ok()).context("bad frame size")?;
    let h: u32 = it.next().and_then(|v| v.parse().ok()).context("bad frame size")?;
    Ok((w, h))
}

/// A size that fits in `max` (keeping `w`×`h`'s shape), even.
fn fit(w: u32, h: u32, max: (u32, u32)) -> (u32, u32) {
    let s = (max.0 as f32 / w as f32).min(max.1 as f32 / h as f32).min(1.0);
    (((w as f32 * s).round() as u32).max(2) & !1, ((h as f32 * s).round() as u32).max(2) & !1)
}

/// The frame rate a clip is processed at: its own, or less.
pub fn clip_fps(info: &Info, max_fps: Option<f32>) -> f32 {
    max_fps.map_or(info.fps, |m| info.fps.min(m))
}

/// A small frame of a clip at `t` seconds (or the image), `width` wide, for previews.
pub fn thumbnail(path: &Path, info: &Info, t: f32, max: (u32, u32)) -> Result<RgbImage> {
    let (width, height) = fit(info.width, info.height, max);
    let img = match info.kind {
        Kind::Video => {
            let ffmpeg = need_tool("ffmpeg", "Reading video")?;
            let out = quiet(Command::new(ffmpeg).args(["-v", "error", "-ss", &format!("{t:.3}")]))
                .arg("-i")
                .arg(path)
                .args(["-frames:v", "1", "-vf", &format!("scale={width}:{height}"), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
                .output()
                .context("running ffmpeg")?;
            let need = (width * height * 3) as usize;
            if out.stdout.len() < need {
                bail!("no frame at {t:.2}s");
            }
            return RgbImage::from_raw(width, height, out.stdout[..need].to_vec()).context("bad frame");
        }
        Kind::Animated => {
            let frames = animated_frames(path)?.context("not animated")?;
            frames.iter().rev().find(|f| f.0 <= t + 1e-3).unwrap_or(&frames[0]).1.clone()
        }
        Kind::Still => infer::decode_image(path)?,
        Kind::Ply => bail!("no preview for a .ply"),
    };
    Ok(image::imageops::resize(&img, width, height, image::imageops::FilterType::Triangle))
}

/// Low-resolution frames of a clip from `start` to `end`, fitting in `max`, at `fps`, for a
/// looping preview: `send` gets each one (and returns false to stop). Stops when `cancel` is set.
pub fn preview(path: &Path, info: &Info, start: f32, end: f32, max: (u32, u32), fps: f32, cancel: &AtomicBool, send: &mut dyn FnMut(RgbImage) -> bool) -> Result<()> {
    let (w, h) = fit(info.width, info.height, max);
    match info.kind {
        Kind::Video => {
            let ffmpeg = need_tool("ffmpeg", "Reading video")?;
            let mut cmd = Command::new(ffmpeg);
            quiet(&mut cmd).args(["-v", "error", "-ss", &format!("{start:.3}"), "-t", &format!("{:.3}", (end - start).max(0.05)), "-i"]).arg(path);
            cmd.args(["-an", "-vf", &format!("fps={fps},scale={w}:{h}"), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]);
            let child = cmd.stdout(Stdio::piped()).stderr(Stdio::null()).spawn().context("running ffmpeg")?;
            let mut src = Source::Video { child, width: w, height: h };
            while let Some(f) = src.next()? {
                if cancel.load(Ordering::Relaxed) || !send(f) {
                    break;
                }
            }
        }
        Kind::Animated => {
            let frames = animated_frames(path)?.context("not animated")?;
            let n = ((end - start) * fps).round().max(1.0) as usize;
            for i in 0..n {
                let t = start + i as f32 / fps;
                let f = &frames.iter().rev().find(|f| f.0 <= t + 1e-4).unwrap_or(&frames[0]).1;
                if cancel.load(Ordering::Relaxed) || !send(image::imageops::resize(f, w, h, image::imageops::FilterType::Triangle)) {
                    break;
                }
            }
        }
        _ => {}
    }
    Ok(())
}

/// Where frames come from.
enum Source {
    Frames(std::vec::IntoIter<(f32, RgbImage)>),
    Video { child: Child, width: u32, height: u32 },
}

impl Source {
    fn next(&mut self) -> Result<Option<RgbImage>> {
        match self {
            Source::Frames(it) => Ok(it.next().map(|f| f.1)),
            Source::Video { child, width, height } => {
                let mut buf = vec![0u8; (*width * *height * 3) as usize];
                let out = child.stdout.as_mut().context("ffmpeg output")?;
                let mut got = 0;
                while got < buf.len() {
                    let n = out.read(&mut buf[got..])?;
                    if n == 0 {
                        break;
                    }
                    got += n;
                }
                if got < buf.len() {
                    return Ok(None);
                }
                Ok(Some(RgbImage::from_raw(*width, *height, buf).unwrap()))
            }
        }
    }
}

impl Drop for Source {
    fn drop(&mut self) {
        if let Source::Video { child, .. } = self {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

/// Where frames go.
enum Sink {
    Ffmpeg { child: Child, stdin: Option<ChildStdin> },
    Gif(image::codecs::gif::GifEncoder<std::io::BufWriter<std::fs::File>>, u32),
}

impl Sink {
    fn open(output: &Path, size: (u32, u32), fps: f32, audio: Option<(&Path, f32, f32)>) -> Result<Sink> {
        match ext(output).as_str() {
            "gif" => {
                let f = std::io::BufWriter::new(std::fs::File::create(output).with_context(|| format!("creating {}", output.display()))?);
                let mut enc = image::codecs::gif::GifEncoder::new_with_speed(f, 10);
                enc.set_repeat(image::codecs::gif::Repeat::Infinite)?;
                Ok(Sink::Gif(enc, (1000.0 / fps).round() as u32))
            }
            "mp4" | "mov" | "m4v" | "mkv" => {
                let ffmpeg = need_tool("ffmpeg", "Writing MP4")?;
                let mut cmd = Command::new(ffmpeg);
                quiet(&mut cmd).args(["-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgba", "-s"]).arg(format!("{}x{}", size.0, size.1));
                cmd.args(["-r", &format!("{fps}"), "-i", "-"]);
                if let Some((src, start, len)) = audio {
                    cmd.args(["-ss", &format!("{start:.3}"), "-t", &format!("{len:.3}"), "-i"]).arg(src);
                    // The sound is cut to the same span; no -shortest, which would stop ffmpeg (and
                    // break the pipe) if rounding gives the video a last frame past the sound.
                    cmd.args(["-map", "0:v", "-map", "1:a?", "-c:a", "aac", "-b:a", "192k"]);
                }
                cmd.args(["-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart"]).arg(output);
                let mut child = cmd.stdin(Stdio::piped()).stdout(Stdio::null()).stderr(Stdio::piped()).spawn().context("running ffmpeg")?;
                let stdin = child.stdin.take();
                Ok(Sink::Ffmpeg { child, stdin })
            }
            e => bail!("can't write .{e}: use .mp4 or .gif"),
        }
    }

    fn write(&mut self, rgba: Vec<u8>, size: (u32, u32)) -> Result<()> {
        match self {
            Sink::Ffmpeg { stdin, child } => {
                if let Err(e) = stdin.as_mut().unwrap().write_all(&rgba) {
                    let mut err = String::new();
                    if let Some(mut s) = child.stderr.take() {
                        let _ = s.read_to_string(&mut err);
                    }
                    bail!("ffmpeg stopped: {e} {}", err.trim());
                }
                Ok(())
            }
            Sink::Gif(enc, delay) => {
                let img = image::RgbaImage::from_raw(size.0, size.1, rgba).unwrap();
                let frame = image::Frame::from_parts(img, 0, 0, image::Delay::from_numer_denom_ms(*delay, 1));
                Ok(enc.encode_frame(frame)?)
            }
        }
    }

    fn finish(self) -> Result<()> {
        match self {
            Sink::Ffmpeg { mut child, stdin } => {
                drop(stdin);
                let mut err = String::new();
                if let Some(mut s) = child.stderr.take() {
                    let _ = s.read_to_string(&mut err);
                }
                let status = child.wait()?;
                if !status.success() {
                    bail!("ffmpeg failed: {}", err.trim());
                }
                Ok(())
            }
            Sink::Gif(enc, _) => {
                drop(enc);
                Ok(())
            }
        }
    }
}

/// Output size: `width` (or the source's, up to 1280) with the source's shape, both even.
fn out_size(info: &Info, width: Option<u32>) -> (u32, u32) {
    let w = width.unwrap_or(info.width.min(1280)).max(16) & !1;
    let h = ((w as f32 * info.height as f32 / info.width as f32).round() as u32).max(16) & !1;
    (w, h)
}

/// What `progress` gets after each frame: how far along, and the frame (RGBA).
pub struct Progress<'a> {
    pub done: usize,
    pub total: usize,
    pub frame: &'a [u8],
    pub size: (u32, u32),
}

/// Makes the video, calling `progress` after each frame; stops (and deletes the output) if
/// `cancel` is set.
#[allow(clippy::too_many_arguments)]
pub fn run(
    input: &Path,
    output: &Path,
    opts: &Options,
    predictor: &mut Option<Predictor>,
    model: Option<&Path>,
    accel: Option<Accelerator>,
    progress: &dyn Fn(Progress),
    cancel: &AtomicBool,
) -> Result<()> {
    let r = run_inner(input, output, opts, predictor, model, accel, progress, cancel);
    if r.is_err() {
        let _ = std::fs::remove_file(output);
    }
    r
}

#[allow(clippy::too_many_arguments)]
fn run_inner(
    input: &Path,
    output: &Path,
    opts: &Options,
    predictor: &mut Option<Predictor>,
    model: Option<&Path>,
    accel: Option<Accelerator>,
    progress: &dyn Fn(Progress),
    cancel: &AtomicBool,
) -> Result<()> {
    let info = probe(input)?;
    let size = out_size(&info, opts.width);
    let mut off = Offscreen::new(size)?;
    log::info!("exporting {} -> {} at {}x{} on {}", input.display(), output.display(), size.0, size.1, off.adapter);
    let draw = |scene: &Scene| DrawOptions {
        background: opts.background,
        crop: opts.crop.then(|| [scene.image_size.0 as f32 / (2.0 * scene.focal_px), scene.image_size.1 as f32 / (2.0 * scene.focal_px)]),
    };
    let tau = std::f32::consts::TAU;

    if !info.is_clip() {
        // One scene; the camera loops. A whole number of cycles, so the video loops too.
        let scene = crate::make_scene(input, opts.lens, predictor, model, accel)?;
        let cycles = if opts.motion == Motion::Off { 0.0 } else { (opts.seconds * opts.speed).round().max(1.0) };
        let seconds = if cycles > 0.0 { cycles / opts.speed } else { opts.seconds };
        let n = (seconds * opts.fps).round().max(1.0) as usize;
        let cam = OrbitCamera::new(scene.focus_depth(), None).with_pose(&opts.pose);
        let positions: Vec<[f32; 3]> = scene.splats.iter().map(|s| s.pos).collect();
        let d = draw(&scene);
        off.renderer.set_scene(&off.device, &scene.splats, &(0..positions.len() as u32).collect::<Vec<_>>());
        let mut sink = Sink::open(output, size, opts.fps, None)?;
        for i in 0..n {
            if cancel.load(Ordering::Relaxed) {
                bail!("cancelled");
            }
            let phase = tau * cycles * i as f32 / n as f32;
            let view = cam.animated(opts.motion, phase, opts.amount, opts.direction.angle(scene.image_size)).view(size, scene.image_size, scene.focal_px, opts.pose.zoom);
            off.renderer.set_order(&off.queue, &sort::sort(&positions, view.position, view.forward));
            let frame = off.render(&view, &d)?;
            progress(Progress { done: i + 1, total: n, frame: &frame, size });
            sink.write(frame, size)?;
        }
        return sink.finish();
    }

    // A clip: every frame through SHARP.
    let start = opts.start.max(0.0);
    let end = opts.end.unwrap_or(info.duration).min(if info.duration > 0.0 { info.duration } else { f32::MAX });
    if end <= start {
        bail!("the end ({end:.2}s) must come after the start ({start:.2}s)");
    }
    let fps = clip_fps(&info, opts.max_fps);
    let total = ((end - start) * fps).round().max(1.0) as usize;
    let (mut source, audio) = match info.kind {
        Kind::Video => {
            let ffmpeg = need_tool("ffmpeg", "Reading video")?;
            let mut cmd = Command::new(ffmpeg);
            quiet(&mut cmd).args(["-v", "error", "-ss", &format!("{start:.3}"), "-t", &format!("{:.3}", end - start), "-i"]).arg(input);
            // Always resample to a fixed rate: raw output would otherwise be padded to the
            // nominal rate, which for variable-frame-rate video can be many more frames.
            cmd.args(["-an", "-vf", &format!("fps={fps},scale={}:{}", info.width, info.height), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]);
            let child = cmd.stdout(Stdio::piped()).stderr(Stdio::null()).spawn().context("running ffmpeg")?;
            (Source::Video { child, width: info.width, height: info.height }, Some((input, start, end - start)))
        }
        _ => {
            let frames = animated_frames(input)?.context("not animated")?;
            // Resample to `fps` across start..end: the frame showing at each tick.
            let mut picked = Vec::with_capacity(total);
            for i in 0..total {
                let t = start + i as f32 / fps;
                let f = frames.iter().rev().find(|f| f.0 <= t + 1e-4).unwrap_or(&frames[0]);
                picked.push((t, f.1.clone()));
            }
            (Source::Frames(picked.into_iter()), None)
        }
    };
    let audio = audio.filter(|_| !matches!(ext(output).as_str(), "gif"));
    let mut sink = Sink::open(output, size, fps, audio)?;
    let mut cam: Option<OrbitCamera> = None;
    let mut i = 0;
    while let Some(frame) = source.next()? {
        if cancel.load(Ordering::Relaxed) {
            bail!("cancelled");
        }
        let photo = infer::photo_from_rgb(&frame, opts.lens, None);
        if predictor.is_none() {
            let m = infer::find_model(model).context("no SHARP model found (sharp.onnx): run `diorama fetch-model`")?;
            *predictor = Some(Predictor::open(&m, accel, &infer::data_dir())?);
        }
        let scene = predictor.as_mut().unwrap().predict(&photo)?;
        // Keep the first frame's camera, so the motion is smooth even if depth wobbles.
        let cam = *cam.get_or_insert_with(|| OrbitCamera::new(scene.focus_depth(), None).with_pose(&opts.pose));
        let phase = tau * opts.speed * i as f32 / fps;
        let view = cam.animated(opts.motion, phase, opts.amount, opts.direction.angle(scene.image_size)).view(size, scene.image_size, scene.focal_px, opts.pose.zoom);
        let positions: Vec<[f32; 3]> = scene.splats.iter().map(|s| s.pos).collect();
        let order = sort::sort(&positions, view.position, view.forward);
        off.renderer.replace_scene(&off.device, &off.queue, &scene.splats, &order);
        let frame = off.render(&view, &draw(&scene))?;
        i += 1;
        progress(Progress { done: i, total, frame: &frame, size });
        sink.write(frame, size)?;
        if i >= total {
            // ffmpeg's resampling can add a frame or two past the end: they're past `end`.
            break;
        }
    }
    if i == 0 {
        bail!("no frames between {start:.2}s and {end:.2}s");
    }
    sink.finish()
}
