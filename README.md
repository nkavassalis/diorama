# Diorama

Drop in a photo and get a 3D scene you can tilt, orbit and move through.

Diorama runs Apple's [SHARP](https://github.com/apple-aiml-research/ml-sharp) model, which
turns one photo into about 1.2 million 3D Gaussians in a single pass. It then draws them in
real time with a small Gaussian-splat renderer. It's a native Rust app: ONNX Runtime for the
model (DirectML on any DirectX 12 GPU, CUDA or TensorRT on NVIDIA, or the CPU) and wgpu for
drawing.

On an RTX 5070 Ti, a photo becomes a scene in about half a second, and a frame draws in about
2 ms at 1080p.

## Using it

- Drop a photo (JPEG, PNG, WebP, TIFF, BMP) on the window, or use **Open…**. A 3DGS `.ply`
  opens too.
- **Drag** to tilt and orbit. **Right- or middle-drag** to pan. **Scroll** to move in and
  out. **Ctrl+scroll** to zoom the lens. **Double-click** resets the view.
- **Wiggle** moves the view gently by itself, for a 3D-photo effect.
- **Save .ply…** writes the Gaussians as a standard 3DGS file (other splat viewers open it).

SHARP only sees what the photo shows. Views within about 20° of the original look good;
further round, you see the edges of the scene.

The photo's EXIF focal length is used when it has one (30 mm-equivalent otherwise), like
SHARP's own tool.

From the command line, `diorama photo.jpg` opens a photo. `diorama render photo.jpg --ply out.ply`
makes the scene without a window and renders a few views to PNG.

## The model

The SHARP weights come under Apple's
[research license](https://github.com/apple-aiml-research/ml-sharp/blob/main/LICENSE_MODEL),
which only allows non-commercial research use. Diorama doesn't include them. To make the
model file once, in Python, with ml-sharp installed:

```sh
pip install torch torchvision timm onnx onnxruntime scipy pillow
pip install --no-deps -e path/to/ml-sharp
curl -LO https://ml-site.cdn-apple.com/models/sharp/sharp_2572gikvuh.pt
python tools/export_onnx.py --checkpoint sharp_2572gikvuh.pt --out fp32/sharp.onnx
python tools/to_fp16.py fp32/sharp.onnx sharp.onnx
```

This takes about 10 minutes on a CPU and writes `sharp.onnx` and `sharp.onnx.data`. Put both next to `diorama.exe`, or in
`%LOCALAPPDATA%\Diorama` (`~/.local/share/diorama` on Linux). You can also pass `--model path`.

The float16 model takes 1.3 GB on disk and about 6.5 GB of GPU memory while it runs, then
gives it back. The float32 one (`fp32/sharp.onnx`, which works too) needs about 11 GB and
is about 1.6x slower. The two give results that look the same.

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

Diorama's code is MIT or Apache-2.0, at your option. The SHARP model has its own license
(above). Third-party notices are in `packaging/THIRD-PARTY.txt`.

Apple Machine Learning Research Model is licensed under the Apple Machine Learning Research
Model License Agreement.
