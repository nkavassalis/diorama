#!/usr/bin/env bash
# Builds the release and lays out Diorama for Linux: a folder and a .tar.gz of it, in
# target/package. The SHARP model isn't included (see README: its license is separate).
#
#   scripts/package-linux.sh [--no-build]
#
# Built with CUDA. NVIDIA's cuDNN (and, without the CUDA 13 toolkit, its runtime) isn't
# included (about 1 GB, and its license doesn't allow it): fetch-gpu-runtime.sh ships
# alongside to get it. Without it, the model runs on the CPU.
set -euo pipefail
cd "$(dirname "$0")/.."
version=$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -1)
arch=$(uname -m)
echo "Diorama $version ($arch)"

if [ "${1:-}" != "--no-build" ]; then
  cargo build --release --locked --features cuda
fi
bin=target/release
out=target/package
dir=$out/Diorama
rm -rf "$dir"
mkdir -p "$dir/licenses"

# Without the debug info: it's most of the file.
strip --strip-debug -o "$dir/diorama" "$bin/diorama"
# ONNX Runtime's CUDA provider. In the build folder these are links into ort's download
# cache: copy what they point to.
for so in libonnxruntime_providers_shared.so libonnxruntime_providers_cuda.so; do
  cp -L "$bin/$so" "$dir/$so"
done
cp scripts/fetch-gpu-runtime.sh README.md "$dir/"
cp LICENSE-MIT LICENSE-APACHE packaging/THIRD-PARTY.txt packaging/LICENSE_MODEL.txt "$dir/licenses/"

tarball=$out/Diorama-$version-linux-$arch.tar.gz
tar -czf "$tarball" -C "$out" Diorama
echo "Wrote $dir and $tarball"
du -h "$dir"/* "$dir"/licenses/* | sed "s|$dir/||"
