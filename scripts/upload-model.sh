#!/usr/bin/env bash
# Uploads the converted model to Hugging Face with its license and model card.
#   scripts/upload-model.sh <user>/<repo> <folder with sharp.onnx and sharp.onnx.data>
# Needs `hf auth login` first.
set -euo pipefail
repo=$1; models=$2
cd "$(dirname "$0")/.."
HF=${HF:-hf}
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
cp packaging/huggingface/README.md packaging/huggingface/LICENSE "$stage/"
mkdir "$stage/tools" && cp tools/export_onnx.py tools/to_fp16.py "$stage/tools/"
ln -s "$(realpath "$models/sharp.onnx")" "$stage/sharp.onnx"
ln -s "$(realpath "$models/sharp.onnx.data")" "$stage/sharp.onnx.data"
(cd "$stage" && sha256sum -c <(printf '%s  sharp.onnx\n%s  sharp.onnx.data\n' \
  c75eac80d91f2f0499b368dbed4881d8a0800163bf6e4564983c95cfeaa03840 \
  107feeade4813169b0790b4195c4953523f9f7273120cd47755f6f1851a52ee2))
$HF repos create "$repo" --repo-type model --public --exist-ok
$HF upload "$repo" "$stage" . --repo-type model --commit-message "SHARP, ONNX float16 conversion"
echo "https://huggingface.co/$repo"
