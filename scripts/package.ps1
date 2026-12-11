# Builds the release and lays out Diorama for Windows: a folder and a zip of it, in
# target\package. The SHARP model isn't included (see README: its license is separate).
#
#   powershell -ExecutionPolicy Bypass -File scripts\package.ps1 [-TargetDir D:\cargo-target\diorama] [-NoBuild]
#
# Diorama runs the model with DirectML (included). NVIDIA's CUDA/cuDNN DLLs, for --accel cuda,
# aren't included (about 2.8 GB, and their licenses don't allow it): fetch-gpu-runtime.ps1
# ships alongside to get them.
param(
    [string]$TargetDir = "target",
    [string]$Out = "",
    [switch]$NoBuild
)
$ErrorActionPreference = "Stop"
$root = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $root
if (-not $Out) { $Out = Join-Path $root "target\package" }

$version = (Select-String -Path Cargo.toml -Pattern '^version = "(.+)"' | Select-Object -First 1).Matches[0].Groups[1].Value
"Diorama $version"

if (-not $NoBuild) {
    $env:ORT_CUDA_VERSION = "13"
    cargo build --release --locked --features cuda,tensorrt,directml --target-dir $TargetDir
    if ($LASTEXITCODE -ne 0) { throw "build failed" }
}
$bin = Join-Path $TargetDir "release"

$dir = Join-Path $Out "Diorama"
if (Test-Path $dir) { Remove-Item -Recurse -Force $dir }
New-Item -ItemType Directory -Force "$dir\licenses" | Out-Null
Copy-Item (Join-Path $bin "diorama.exe") $dir
# ONNX Runtime's execution providers and DirectML. In the build folder these can be links
# into ort's download cache: copy what they point to.
foreach ($dll in Get-ChildItem (Join-Path $bin "*.dll")) {
    $src = $dll.FullName
    $item = Get-Item $src
    if ($item.LinkType -and $item.Target) { $src = @($item.Target)[0] }
    Copy-Item $src (Join-Path $dir $dll.Name)
}
foreach ($dll in Get-ChildItem "$dir\*.dll") {
    if ($dll.Length -eq 0) { throw "$($dll.Name) is empty: a link that wasn't followed" }
}
Copy-Item scripts\fetch-gpu-runtime.ps1 $dir
Copy-Item README.md $dir
Copy-Item LICENSE-MIT, LICENSE-APACHE "$dir\licenses\"
Copy-Item packaging\THIRD-PARTY.txt, packaging\LICENSE_MODEL.txt "$dir\licenses\"

$zip = Join-Path $Out "Diorama-$version-windows-x64.zip"
if (Test-Path $zip) { Remove-Item $zip }
Compress-Archive -Path $dir -DestinationPath $zip
"Wrote $dir and $zip"
Get-ChildItem $dir -Recurse -File | Select-Object @{n = "File"; e = { $_.FullName.Substring($dir.Length + 1) } }, @{n = "MB"; e = { [math]::Round($_.Length / 1MB, 1) } } | Format-Table -AutoSize | Out-String -Width 200
