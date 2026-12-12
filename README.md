# Diorama

Drop in a photo and get a 3D scene you can tilt, orbit and move through. Or drop in a video
and get it back with the camera gliding through every frame. That second part is the
unusual one: a new camera move through ordinary footage, made on a home GPU in minutes (see
*Videos in 3D*).

> **This is a fun research project, not a product.** It's a weekend-style experiment in
> running a state-of-the-art research model natively on a home GPU: no support, no
> guarantees, rough edges included. Diorama's own code is open source (MIT or Apache-2.0),
> but the 3D comes from Apple's SHARP model, whose license allows **non-commercial
> scientific research only**: not commercial use, products or services. Using Diorama means
> using the model under that license. Diorama isn't made or endorsed by Apple.

## What it is

Apple's [SHARP](https://github.com/apple-aiml-research/ml-sharp) model turns one photo into
about 1.2 million 3D Gaussians in a single pass. Diorama is a small native Rust app around
it: ONNX Runtime runs the model (DirectML on any DirectX 12 GPU, CUDA or TensorRT on NVIDIA,
or the CPU), and a little Gaussian-splat renderer in wgpu draws the result in real time.

On an RTX 5070 Ti, a photo becomes a scene in about half a second, and a frame draws in about
2 ms at 1080p.

What it's for: poking at what single-image 3D can and can't do, learning how Gaussian
splatting works, and making fun little parallax videos of your own photos for research and
personal experiments.

What it isn't: a polished tool, or a way to use SHARP commercially. SHARP only sees what's in
the photo, so move the camera far and the scene falls apart; that's the model's limit, and
part of what's interesting about it.

## Videos in 3D

3D-photo effects, like parallax "3D photos" and spatial scenes, usually work on one still
image. Putting a new camera move into a *moving* video is normally a much bigger job.
Multi-view or dynamic reconstruction methods (4D Gaussians, dynamic NeRFs) need footage
where the camera itself moves around the scene, and hours of optimisation per clip.

Diorama takes a much simpler route. Every frame goes through SHARP on its own, in about half
a second, and becomes a full 3D scene. Then one virtual camera moves across all of them, so
the camera move is smooth even as the scene changes under it. That works on footage shot
from one spot, like a phone on a tripod, a locked-off shot or an animated GIF, which those
methods can't use at all. A 10-second clip takes a few minutes on a gaming GPU, with no
training, no camera tracking and no cloud. You can set the shot up live on the first frame,
trim the clip with a looping preview, and keep the sound in sync.

We haven't seen another tool that does this for ordinary video on a home machine. It's a
side effect of how fast SHARP is, and it's the part of Diorama most worth trying.

What it can't do: each frame is made without knowing about the others, so depth can wobble
slightly from frame to frame. And the camera can only move as far as one photo's worth of
3D allows: a gentle slide or swing, not a fly-around.

## Using it

The window starts with two choices: **Open a photo** or **Make a video**. You can also drop
a file anywhere on the window: a photo opens as a 3D scene, a video or animated GIF opens
the video maker.

### Photos

- Photos can be JPEG, PNG, WebP, TIFF or BMP. A 3DGS `.ply` opens too. The first time,
  Diorama offers to download the model (see *The model*).
- **Drag** to tilt and orbit. **Right- or middle-drag** to pan. **Scroll** to move in and
  out. **Ctrl+scroll** to zoom the lens. **Double-click** (or **Reset view**) resets.
- **← / →** open the previous or next photo (alphabetically, ignoring case) in the current
  photo's folder — photos only: videos, animated GIFs and `.ply`s keep their own flow.
- **Motion** animates the camera, on a loop:
  - *Side to side* slides left and right (the classic 3D-photo look).
  - *Swing* orbits left and right.
  - *Circle*.
  - *Push in*.

  The motion goes around wherever you've put the camera: drag it down a little, and *Side to
  side* slides along from there. **Direction** sets which way *Side to side* and *Swing*
  go: left and right, up and down, or diagonal. **Auto**, the default, follows the frame's
  longer side, so portrait photos and videos move up and down.
- **Save .ply…** writes the Gaussians as a standard 3DGS file, which other splat viewers
  open.

The **Settings** panel on the right can be hidden with its **»** button or the **⚙
Settings** toggle, or resized by dragging its edge. It has:

- **Stay near the photo's viewpoint** and **max tilt** (5–45°). By default the camera stays
  within 20° left or right (12° up or down) of where the photo was taken. Untick it to fly
  anywhere and see where the scene breaks down.
- **Hide what the photo didn't see**: leaves out the smeared splats past the photo's edges.
- **Background** colour.
- **Motion** style, direction, speed and amount.
- **Lens**: SHARP needs the photo's focal length to get depth right. Diorama reads it from
  EXIF, or guesses 30 mm-equivalent like SHARP's own tool. If a scene looks stretched or
  squashed in depth, set the lens and remake it.

Settings are remembered.

### Making a video

**Make a video…** renders the camera motion to an MP4 or GIF.

- **From a photo** (or `.ply`): one scene, with the camera looping. The length is rounded
  to whole cycles of the motion, so the video loops cleanly. This takes seconds.
- **From a video** (MP4, MOV, MKV, WebM…) or an **animated GIF/WebP**: every frame goes
  through SHARP, and the camera moves across the whole clip (see *Videos in 3D* for why
  that's unusual). It isn't real time:
  about 0.6 s a frame on an RTX 5070 Ti, so a 10-second 30 fps clip takes about 3 minutes.

**Where the camera starts**: with a photo open, the video starts from the main window's view
by default, so you can set a shot up live and then export it. That means the angle, pan,
distance and zoom you've set, plus the motion, direction, speed and amount. **Straight on**
ignores the main view. **Set up the camera…** opens the photo, or a clip's first frame, in
the main window. Drag, pan and zoom there with the motion playing live, then click **Back
to Make a video**. For a clip, the same camera position carries through every frame.

For clips, the window plays the part you've picked on a loop. To trim:

- Drag the handles on the timeline under the preview, or type times into the **Start** and
  **End** fields. The first and last frames show beside them.
- **Frame rate** can process fewer frames a second, which is quicker.

While the video is being made, the preview shows the frames as they come out.

**Sound**: MP4s made from a video keep its sound, cut to the same start and end. GIFs have
no sound.

**Phone videos** work:

- Variable frame rate: the clip is resampled to a steady rate first.
- Portrait video stored as landscape plus a rotation flag: the rotation is applied.
- Sync: each frame lands where its timestamp says. The sound stays within half a frame of
  the picture, with no drift.

GIF works on its own. MP4 output and video input need [ffmpeg](https://ffmpeg.org): on the
PATH, or `ffmpeg.exe` and `ffprobe.exe` next to `diorama.exe`. On Linux,
`sudo apt install ffmpeg` (or your distribution's equivalent) does it.

Each frame is made on its own, so depth can wobble slightly from frame to frame. The camera
keeps the first frame's distance, so the motion itself stays smooth.

### Command line

```sh
diorama photo.jpg --motion side-to-side          # open a photo with the camera moving
diorama export photo.jpg -o photo-3d.mp4 --motion side-to-side --seconds 5
diorama export clip.mp4 -o clip-3d.mp4 --start 12.5 --end 18 --motion swing --speed 0.3
diorama export clip.mp4 -o clip-3d.gif --width 480 --max-fps 12
diorama export portrait.mp4 -o p-3d.mp4 --direction vertical --angle 0,-8   # from a little above
diorama --export clip.mp4                        # open the video window for a file
diorama render photo.jpg --ply out.ply           # no window: make the scene, render views to PNG
```

`--direction` is `auto`, `horizontal`, `vertical`, `diagonal-up` or `diagonal-down`.
`--angle YAW,PITCH` starts the camera turned that many degrees from straight on. `render`
also takes `--view yaw,pitch` (repeatable), `--lens mm` and `--crop`.

## The model

The SHARP weights come under Apple's
[research license](https://github.com/apple-aiml-research/ml-sharp/blob/main/LICENSE_MODEL)
(non-commercial research use only), so they aren't in Diorama's download. The first time you
open a photo, Diorama shows that license. If you accept it, Diorama downloads the model from
[Hugging Face](https://huggingface.co/nkavassalis/sharp-onnx): an ONNX conversion of Apple's
weights in float16, 1.3 GB, checked against its SHA-256. From the command line,
`diorama fetch-model --accept-license` does the same.

It goes in `%LOCALAPPDATA%\Diorama` (`~/.local/share/diorama` on Linux). Diorama also finds
`sharp.onnx` and `sharp.onnx.data` next to `diorama.exe`, or wherever `--model` says.

To make the model yourself instead, in Python, with ml-sharp installed:

```sh
pip install torch torchvision timm onnx onnxruntime scipy pillow
pip install --no-deps -e path/to/ml-sharp
curl -LO https://ml-site.cdn-apple.com/models/sharp/sharp_2572gikvuh.pt
python tools/export_onnx.py --checkpoint sharp_2572gikvuh.pt --out fp32/sharp.onnx
python tools/to_fp16.py fp32/sharp.onnx sharp.onnx
```

This takes about 10 minutes on a CPU.

| Model | GPU memory while it runs | Speed |
| --- | --- | --- |
| float16 (`sharp.onnx`) | about 6 GB | baseline |
| float32 (`fp32/sharp.onnx`, also works) | about 11 GB | about 1.6x slower |

Their results look the same.

## GPUs

On Windows, Diorama runs the model with DirectML, which comes with Windows and works on any
DirectX 12 GPU (NVIDIA, AMD, Intel). On an RTX 5070 Ti that's as fast as CUDA: about 0.5 s
a photo, against 0.6 s with CUDA.

CUDA is there too, as a fallback or with `--accel cuda`. It needs NVIDIA's CUDA 13 and cuDNN 9
libraries. To get them (about 2.8 GB, into a `gpu-runtime` folder, nothing installed
system-wide), run:

```powershell
powershell -ExecutionPolicy Bypass -File fetch-gpu-runtime.ps1 -Dest "$env:LOCALAPPDATA\Diorama\gpu-runtime"
```

`--accel directml|cuda|tensorrt|cpu` picks one. TensorRT builds an engine on the first run,
which takes a while, and caches it.

On **Linux**, Diorama runs the model with CUDA on NVIDIA GPUs. It's been tried on a DGX
Spark (ARM); x86-64 should work the same way, but hasn't been tried yet. It needs an NVIDIA driver for CUDA 13 (580 or newer) and cuDNN 9.
The CUDA libraries come from the CUDA 13 toolkit in `/usr/local/cuda` if you have it. To
get cuDNN (about 1 GB), and the CUDA libraries too if there's no toolkit, run this. It
fetches NVIDIA's own packages from PyPI into `~/.local/share/diorama/gpu-runtime`, and
installs nothing system-wide.

```sh
./fetch-gpu-runtime.sh
```

Without them, or on other GPUs, the model runs on the CPU, which takes a few minutes a
photo. The drawing runs on any GPU through Vulkan.

On **macOS** (Apple Silicon), Diorama runs the model on the GPU with WebGPU, which works
through Metal. It needs nothing extra: Dawn, its runtime, comes in the download. Core ML
was tried too, but it didn't finish converting the model after 25 minutes, so it isn't
used. The build isn't signed, so the first time, right-click `diorama` and choose Open,
or run `xattr -dr com.apple.quarantine Diorama` on the unpacked folder. For video, install
ffmpeg (`brew install ffmpeg`).

| Machine | A photo | A clip frame |
| --- | --- | --- |
| RTX 5070 Ti, Windows (DirectML) | about 0.5 s | about 0.6 s |
| DGX Spark (GB10), Linux (CUDA) | about 1.35 s | about 1.5 s |
| M4 Pro Mac mini, 64 GB, macOS (WebGPU) | about 6.2 s | about 6.3 s |
| M4 Pro, CPU only | about 24 s | |

Times are once the model is warmed up. The first photo after starting takes a little longer.

## Building

```sh
cargo build --release                                   # CPU only (any OS)
cargo build --release --features cuda                   # Linux, with CUDA
cargo build --release --features webgpu                 # macOS, on the GPU
scripts/package-macos.sh                                # macOS .tar.gz for release
scripts/package-linux.sh                                # Linux .tar.gz for release
$env:ORT_CUDA_VERSION="13"; cargo build --release --features cuda,tensorrt,directml   # Windows
powershell -ExecutionPolicy Bypass -File scripts\package.ps1                         # Windows zip for release
```

## Contributing

It's a hobby project, so issues and pull requests are welcome, but replies may be slow and
there's no roadmap. Please keep it in the spirit of the model's license: research and
personal experiments, nothing commercial.

## License

Diorama's code is MIT or Apache-2.0, at your option. The SHARP model has its own license,
for non-commercial research only (`packaging/LICENSE_MODEL.txt`; the app shows it before
downloading the model). Third-party notices are in `packaging/THIRD-PARTY.txt`.

Apple Machine Learning Research Model is licensed under the Apple Machine Learning Research
Model License Agreement.
