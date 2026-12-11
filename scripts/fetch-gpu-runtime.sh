#!/usr/bin/env bash
# Fetches NVIDIA's cuDNN 9 (and, if the CUDA 13 toolkit isn't installed, its runtime
# libraries) for Diorama's CUDA support on Linux, from NVIDIA's packages on PyPI, into a
# gpu-runtime folder. Nothing is installed system-wide.
#
#   scripts/fetch-gpu-runtime.sh [DEST] [--all]
#
# DEST defaults to ~/.local/share/diorama/gpu-runtime, where Diorama looks for it. --all
# also fetches the CUDA libraries even if /usr/local/cuda has them. Needs curl and python3.
set -euo pipefail

dest=""
all=0
for a in "$@"; do
  case "$a" in
    --all) all=1 ;;
    -h|--help) sed -n '2,10p' "$0"; exit 0 ;;
    *) dest=$a ;;
  esac
done
dest=${dest:-${XDG_DATA_HOME:-$HOME/.local/share}/diorama/gpu-runtime}
arch=$(uname -m)   # x86_64 or aarch64

packages=(nvidia-cudnn-cu13)
if [ "$all" = 1 ] || [ ! -e /usr/local/cuda/lib64/libcublasLt.so.13 ]; then
  # Pinned to CUDA 13.0, which works with any driver that supports CUDA 13.
  packages+=("nvidia-cuda-runtime==13.0.*" "nvidia-cublas==13.0.*" "nvidia-cufft==12.0.*" "nvidia-curand==10.4.0.*" "nvidia-cuda-nvrtc==13.0.*")
fi

mkdir -p "$dest"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

for spec in "${packages[@]}"; do
  echo "== $spec"
  # Pick the newest release matching the spec that has a wheel for this machine.
  python3 -I - "$spec" "$arch" "$tmp" <<'PY'
import hashlib, json, sys, urllib.request, zipfile, fnmatch, os
spec, arch, tmp = sys.argv[1:]
name, _, pattern = spec.partition("==")
with urllib.request.urlopen(f"https://pypi.org/pypi/{name}/json") as r:
    releases = json.load(r)["releases"]

def key(v):
    return [int(p) if p.isdigit() else 0 for p in v.split(".")]

for version in sorted(releases, key=key, reverse=True):
    if pattern and not fnmatch.fnmatch(version, pattern):
        continue
    wheels = [f for f in releases[version] if f["filename"].endswith(f"_{arch}.whl") and "linux" in f["filename"]]
    if wheels:
        break
else:
    sys.exit(f"no {arch} Linux wheel for {spec}")
w = wheels[0]
path = os.path.join(tmp, w["filename"])
print(f"   {w['filename']} ({w['size'] / 1e6:.0f} MB)")
urllib.request.urlretrieve(w["url"], path)
digest = hashlib.sha256(open(path, "rb").read()).hexdigest()
if digest != w["digests"]["sha256"]:
    sys.exit(f"checksum mismatch for {w['filename']}")
with zipfile.ZipFile(path) as z:
    for n in z.namelist():
        base = os.path.basename(n)
        if "/lib/" in n and ".so" in base:
            z.extract(n, os.path.join(tmp, "x"))
            os.replace(os.path.join(tmp, "x", n), os.path.join(tmp, base))
os.remove(path)
PY
done

mv "$tmp"/*.so* "$dest/"
echo "Put $(ls "$dest" | wc -l) libraries in $dest"
