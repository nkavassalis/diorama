#!/usr/bin/env bash
# Builds the release and lays out Diorama for macOS (Apple Silicon): a folder and a .tar.gz
# of it, in target/package. The SHARP model isn't included (see README: its license is
# separate).
#
#   scripts/package-macos.sh [--no-build]
#
# The model runs on the GPU through WebGPU (Metal); Dawn, its runtime, ships alongside.
# The build isn't signed: the first time, open it with right-click > Open, or run
# `xattr -dr com.apple.quarantine Diorama` on the unpacked folder.
set -euo pipefail
cd "$(dirname "$0")/.."
version=$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -1)
arch=$(uname -m)
echo "Diorama $version ($arch)"

if [ "${1:-}" != "--no-build" ]; then
  cargo build --release --locked --features webgpu
fi
bin=target/release
out=target/package
dir=$out/Diorama
rm -rf "$dir"
mkdir -p "$dir/licenses"

cp "$bin/diorama" "$dir/diorama"
# Without the debug info: it's most of the file.
strip -S "$dir/diorama"
# Dawn. In the build folder this is a link into ort's download cache: copy what it points to.
cp -L "$bin/libwebgpu_dawn.dylib" "$dir/"
cp README.md "$dir/"
cp LICENSE-MIT LICENSE-APACHE packaging/THIRD-PARTY.txt packaging/LICENSE_MODEL.txt "$dir/licenses/"

tarball=$out/Diorama-$version-macos-$arch.tar.gz
tar -czf "$tarball" -C "$out" Diorama
echo "Wrote $dir and $tarball"
du -h "$dir"/* "$dir"/licenses/* | sed "s|$dir/||"
