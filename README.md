# Diorama

Drop in a photo and get a 3D scene you can tilt, orbit and move through.

> **For non-commercial research use only.** Diorama's own code is open source (MIT or
> Apache-2.0), but the 3D scenes come from Apple's SHARP model, whose license allows
> non-commercial scientific research only: not commercial use, products or services. Using
> Diorama means using the model under that license. Diorama isn't made or endorsed by Apple.

Diorama runs Apple's [SHARP](https://github.com/apple-aiml-research/ml-sharp) model, which
turns one photo into about 1.2 million 3D Gaussians in a single pass. It then draws them in
real time with a small Gaussian-splat renderer. It's a native Rust app: ONNX Runtime for the
model (DirectML on any DirectX 12 GPU, CUDA or TensorRT on NVIDIA, or the CPU) and wgpu for
drawing.

On an RTX 5070 Ti, a photo becomes a scene in about half a second, and a frame draws in about
2 ms at 1080p.

## Using it

- Drop a photo (JPEG, PNG, WebP, TIFF, BMP) on the window, or use **Open…**. A 3DGS `.ply`
  opens too. The first time, Diorama offers to download the model (below).
- **Drag** to tilt and orbit. **Right- or middle-drag** to pan. **Scroll** to move in and
  out. **Ctrl+scroll** to zoom the lens. **Double-click** resets the view.
- **Motion** animates the camera, on a loop: *Side to side* (slides left and right, the
  classic 3D-photo look), *Swing* (orbits left and right), *Circle*, or *Push in*. Set its
  speed and amount under **Settings**.
- **Save .ply…** writes the Gaussians as a standard 3DGS file (other splat viewers open it).
- **Export video…** makes a video with the camera moving (below).

SHARP only sees what the photo shows, so by default the camera stays near where the photo was
taken: up to 20° left or right (12° up or down), and not too far in, out or sideways.
**Settings** has:

- **Stay near the photo's viewpoint** and **max tilt** (5–45°). Untick it to fly anywhere.
- **Hide what the photo didn't see**: leaves out the smeared splats past the photo's edges.
- **Background** colour.
- **Motion** style, speed and amount.
- **Lens**: SHARP needs the photo's focal length to get depth right. Diorama reads it from
  EXIF, or guesses 30 mm-equivalent like SHARP's own tool. If a scene looks stretched or
  squashed in depth, set the lens and remake it.

Settings are remembered.

## Exporting video

**Export video…** renders the camera motion to an MP4 or GIF:

- From a **photo** (or `.ply`): one scene, with the camera looping. The length is rounded to
  whole cycles of the motion, so the video loops cleanly. This takes seconds.
- From a **video** (MP4, MOV, MKV, WebM…) or an **animated GIF/WebP**: every frame goes
  through SHARP, and the camera moves across the whole clip. This isn't real time: about
  0.6 s a frame on an RTX 5070 Ti, so a 10-second 30 fps clip takes about 3 minutes.
  **Trim** sets the start and end, with a preview of the frame at each, so only the part
  you want gets processed. You can also process at fewer frames a second. MP4 output
  keeps the clip's sound.

GIF works on its own. MP4 output and video input need [ffmpeg](https://ffmpeg.org): on the
PATH, or `ffmpeg.exe` and `ffprobe.exe` next to `diorama.exe`.

Each frame is made on its own, so depth can wobble slightly from frame to frame. The camera
keeps the first frame's distance, so the motion itself stays smooth.

From the command line:

```sh
diorama export photo.jpg -o photo-3d.mp4 --motion side-to-side --seconds 5
diorama export clip.mp4 -o clip-3d.mp4 --start 12.5 --end 18 --motion swing --speed 0.3
diorama export clip.mp4 -o clip-3d.gif --width 480 --max-fps 12
```

`diorama --export clip.mp4` opens the export window for a file.

From the command line, `diorama photo.jpg --motion side-to-side` opens a photo with the
camera moving. `diorama render photo.jpg --ply out.ply` makes the scene without a window and
renders a few views to PNG (`--view yaw,pitch`, `--lens mm`, `--crop`).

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

This takes about 10 minutes on a CPU. The float16 model uses about 6 GB of GPU memory while it
runs. The float32 one (`fp32/sharp.onnx`, which works too) needs about 11 GB and is about
1.6x slower. Their results look the same.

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
which takes a while, and caches it. Elsewhere (Linux, macOS) the model runs on the CPU for
now, which takes a few minutes a photo.

## Building

```sh
cargo build --release                                   # CPU only (any OS)
$env:ORT_CUDA_VERSION="13"; cargo build --release --features cuda,tensorrt,directml   # Windows
powershell -ExecutionPolicy Bypass -File scripts\package.ps1                         # zip for release
```

## License

Diorama's code is MIT or Apache-2.0, at your option. The SHARP model has its own license,
for non-commercial research only (`packaging/LICENSE_MODEL.txt`; the app shows it before
downloading the model). Third-party notices are in `packaging/THIRD-PARTY.txt`.

Apple Machine Learning Research Model is licensed under the Apple Machine Learning Research
Model License Agreement.
