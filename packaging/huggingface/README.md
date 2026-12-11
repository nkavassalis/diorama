---
license: other
license_name: apple-amlr
license_link: https://huggingface.co/nkavassalis/sharp-onnx/blob/main/LICENSE
library_name: onnx
pipeline_tag: image-to-3d
tags:
  - gaussian-splatting
  - 3d-gaussian-splatting
  - view-synthesis
  - monocular
  - onnx
---

# SHARP (ONNX, float16)

An ONNX conversion of **SHARP**, Apple's model for monocular view synthesis: one photo in,
about 1.2 million 3D Gaussians out, in a single forward pass. Original code and weights:
[apple-aiml-research/ml-sharp](https://github.com/apple-aiml-research/ml-sharp).

**Apple Machine Learning Research Model is licensed under the Apple Machine Learning Research
Model License Agreement.** See [LICENSE](https://huggingface.co/nkavassalis/sharp-onnx/blob/main/LICENSE). It allows use for non-commercial scientific
research only: not commercial use, product development, or use in a commercial product or
service. These files are a Model Derivative under that license and carry the same terms.

This conversion isn't made, endorsed or supported by Apple.

It's packaged for [Diorama](https://github.com/nkavassalis/diorama), a fun open-source research
project: a native app for Windows, Linux and macOS that turns a photo (or every frame of a video)
into a 3D scene you can tilt and move. Diorama downloads these files after you accept the license.

## Changes from Apple's release (disclosure of modifications)

- Converted from the PyTorch checkpoint `sharp_2572gikvuh.pt` to ONNX (opset 18) with
  `torch.onnx.export`, using `tools/export_onnx.py`.
- Weights and activations converted to float16 with ONNX Runtime's float16 converter
  (`tools/to_fp16.py`); inputs and outputs stay float32.
- Nothing retrained, fine-tuned or otherwise changed. The fixed-size preprocessing
  (resize to 1536×1536) and the final unprojection to metric space are left to the caller,
  as below.

The float32 graph matched PyTorch to within 5e-6 mean absolute error on positions. Renders
from the float16 graph look the same as float32 (mean pixel difference about 3/255, from
sub-pixel shifts in fine texture).

## Files

| File | Size | SHA-256 |
|---|---|---|
| `sharp.onnx` | 4.5 MB | `c75eac80d91f2f0499b368dbed4881d8a0800163bf6e4564983c95cfeaa03840` |
| `sharp.onnx.data` | 1.31 GB | `107feeade4813169b0790b4195c4953523f9f7273120cd47755f6f1851a52ee2` |

## Inputs and outputs

Inputs:
- `image`: float32 `[1, 3, 1536, 1536]`, sRGB in 0..1, resized bilinearly with corners
  aligned (PyTorch `align_corners=True`).
- `disparity_factor`: float32 `[1]` = focal length in pixels / image width. The focal length
  comes from EXIF (35 mm-equivalent `f` → `f · diag_px / 43.27`), or 30 mm-equivalent without it.

Outputs (N = 1,179,648 Gaussians, in a normalised camera space):
- `means` `[1, N, 3]`: multiply x by W/(2f) and y by H/(2f) (W, H, f in the photo's
  pixels) to get metres in the camera frame (OpenCV axes: x right, y down, z forward).
- `scales` `[1, N, 3]`, `quats` `[1, N, 4]` (w, x, y, z): the covariance, which takes the
  same diagonal scaling.
- `colors` `[1, N, 3]`: linear RGB.
- `opacities` `[1, N]`: 0..1.

It needs about 6 GB of GPU memory while it runs. Times for one image with ONNX Runtime
(1.31), once warmed up:

| GPU | Execution provider | Time |
|---|---|---|
| RTX 5070 Ti (Windows) | DirectML | about 0.5 s |
| RTX 5070 Ti (Windows) | CUDA 13 | about 0.6 s |
| DGX Spark, GB10 (Linux, ARM) | CUDA 13 | about 1.35 s |
| M4 Pro, 64 GB (macOS) | WebGPU (Metal) | about 6.2 s |
| M4 Pro, 64 GB (macOS) | CPU | about 24 s |

The CUDA provider needs cuDNN 9 as well as the CUDA 13 libraries. On macOS, the Core ML
provider didn't finish converting the model after 25 minutes (ONNX Runtime 1.31, macOS 27).
