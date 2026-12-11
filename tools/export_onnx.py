"""Export Apple's SHARP predictor to ONNX and check it against PyTorch.

    python tools/export_onnx.py --checkpoint sharp_2572gikvuh.pt --out fp32/sharp.onnx [--image test.jpg]
    python tools/to_fp16.py fp32/sharp.onnx sharp.onnx    # what Diorama uses

The graph takes
    image             float32 [1, 3, 1536, 1536]  sRGB in 0..1 (resized with bilinear, align_corners)
    disparity_factor  float32 [1]                 focal_px / image_width
and returns the Gaussians in NDC space (before unprojection, which the app does):
    means [1, N, 3], scales [1, N, 3], quats [1, N, 4], colors [1, N, 3] (linear RGB), opacities [1, N]

Needs the ml-sharp package importable (pip install --no-deps -e ml-sharp) plus torch, timm, onnx,
onnxruntime. Runs on CPU, in about 10 minutes; checks the result against PyTorch at the end.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from sharp.models import PredictorParams, create_predictor

SIZE = 1536


class Wrapper(torch.nn.Module):
    def __init__(self, predictor):
        super().__init__()
        self.predictor = predictor

    def forward(self, image, disparity_factor):
        g = self.predictor(image, disparity_factor)
        return (g.mean_vectors, g.singular_values, g.quaternions, g.colors, g.opacities)


NAMES = ["means", "scales", "quats", "colors", "opacities"]


def load_image(path: Path | None):
    if path is None:
        rng = np.random.default_rng(0)
        img = rng.random((SIZE, SIZE, 3), dtype=np.float32)
        return torch.from_numpy(img).permute(2, 0, 1)[None], torch.tensor([30 / 43.27 * 1.41])
    pil = Image.open(path).convert("RGB")
    w, h = pil.size
    img = torch.from_numpy(np.asarray(pil).copy()).float().permute(2, 0, 1)[None] / 255.0
    img = F.interpolate(img, size=(SIZE, SIZE), mode="bilinear", align_corners=True)
    f_px = 30.0 * np.sqrt(w**2 + h**2) / np.sqrt(36**2 + 24**2)
    return img, torch.tensor([f_px / w], dtype=torch.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--image", type=Path)
    ap.add_argument("--opset", type=int, default=18)
    ap.add_argument("--skip-export", action="store_true")
    ap.add_argument("--reference", type=Path, help="save/load fp32 reference outputs (.npz) here")
    args = ap.parse_args()

    torch.set_grad_enabled(False)
    predictor = create_predictor(PredictorParams())
    predictor.load_state_dict(torch.load(args.checkpoint, weights_only=True, map_location="cpu"))
    predictor.eval()
    image, disp = load_image(args.image)

    if args.reference and args.reference.exists():
        ref = [torch.from_numpy(a) for a in np.load(args.reference).values()]
    else:
        t = time.time()
        ref = Wrapper(predictor).eval()(image, disp)
        print(f"torch CPU forward (fp32): {time.time() - t:.1f}s")
        if args.reference:
            np.savez(args.reference, *[r.numpy() for r in ref])
    for n, r in zip(NAMES, ref):
        print(f"  {n}: {tuple(r.shape)} min {r.min():.4g} max {r.max():.4g}")

    model = Wrapper(predictor).eval()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    if not args.skip_export:
        t = time.time()
        torch.onnx.export(
            model,
            (image, disp),
            str(args.out),
            input_names=["image", "disparity_factor"],
            output_names=NAMES,
            opset_version=args.opset,
            dynamo=False,
            do_constant_folding=True,
            external_data=True,
        )
        print(f"export: {time.time() - t:.1f}s")

    import onnxruntime as ort

    sess = ort.InferenceSession(str(args.out), providers=["CPUExecutionProvider"])
    t = time.time()
    out = sess.run(None, {"image": image.numpy(), "disparity_factor": disp.numpy()})
    print(f"onnxruntime CPU forward: {time.time() - t:.1f}s")
    for n, r, o in zip(NAMES, ref, out):
        r = r.numpy()
        err = np.abs(r - o)
        print(f"  {n}: max abs err {err.max():.3g}, mean {err.mean():.3g}, ref scale {np.abs(r).mean():.3g}")


if __name__ == "__main__":
    main()
