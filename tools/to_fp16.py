"""Convert the exported SHARP ONNX model to float16 (inputs and outputs stay float32).

    python tools/to_fp16.py fp32/sharp.onnx sharp.onnx

Uses ONNX Runtime's converter, which keeps the inputs ONNX requires in float32.
"""

import sys
from pathlib import Path

import onnx
from onnxruntime.transformers.float16 import convert_float_to_float16

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
# Types for every value first (from the file: the model is over protobuf's 2 GB limit).
inferred = src.with_name(src.stem + "-shapes.onnx")  # beside src: it points at src's weights
onnx.shape_inference.infer_shapes_path(str(src), str(inferred))
model = onnx.load(str(inferred), load_external_data=True)
inferred.unlink()
model = convert_float_to_float16(model, keep_io_types=True, disable_shape_infer=True)
onnx.save(model, str(dst), save_as_external_data=True, all_tensors_to_one_file=True,
          location=dst.name + ".data", size_threshold=1024)
# (onnx.checker objects that the input casts come last; ONNX Runtime sorts the graph itself.)
print("saved", dst)
