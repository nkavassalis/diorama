//! Finding NVIDIA's CUDA and cuDNN libraries for ONNX Runtime's CUDA provider, which loads
//! them by name. They can live in a `gpu-runtime` folder (fetched by
//! `fetch-gpu-runtime.ps1` / `.sh`, nothing installed system-wide):
//!
//! - `$DIORAMA_GPU_RUNTIME`
//! - `gpu-runtime` next to the program, or in the current folder
//! - `gpu-runtime` in Diorama's data folder
//!
//! On Linux, the CUDA toolkit's own folder (`/usr/local/cuda/lib64`) is used too.

use std::path::PathBuf;

/// The `gpu-runtime` folders to look in, most specific first.
fn candidates() -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = Vec::new();
    if let Some(d) = std::env::var_os("DIORAMA_GPU_RUNTIME") {
        dirs.push(d.into());
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        dirs.push(dir.join("gpu-runtime"));
    }
    dirs.push(PathBuf::from("gpu-runtime"));
    dirs.push(crate::infer::data_dir().join("gpu-runtime"));
    dirs
}

/// Windows: puts the first `gpu-runtime` folder with the CUDA 13 DLLs at the front of PATH,
/// where Windows looks for them. Call at startup, before other threads exist.
#[cfg(windows)]
pub fn setup() {
    let Some(dir) = candidates().into_iter().find(|d| d.join("cudart64_13.dll").exists()) else {
        log::debug!("no gpu-runtime folder; relying on PATH for the NVIDIA DLLs");
        return;
    };
    log::info!("using NVIDIA runtime from {}", dir.display());
    let path = std::env::var_os("PATH").unwrap_or_default();
    let joined = std::env::join_paths(std::iter::once(dir).chain(std::env::split_paths(&path))).unwrap_or(path);
    // SAFETY: called at startup, before any other threads exist.
    unsafe { std::env::set_var("PATH", joined) };
}

/// Linux: the library search path is fixed when the program starts, so instead of changing
/// it, this loads the libraries by full path. When ONNX Runtime then asks for them by name,
/// the ones already loaded are used. Libraries not found are left to the usual search
/// (LD_LIBRARY_PATH, ldconfig).
#[cfg(target_os = "linux")]
pub fn setup() {
    use std::sync::OnceLock;
    static DONE: OnceLock<()> = OnceLock::new();
    DONE.get_or_init(|| {
        let mut dirs = candidates();
        dirs.extend(["/usr/local/cuda/lib64", "/usr/local/cuda-13/lib64", "/usr/local/cuda/targets/sbsa-linux/lib", "/usr/local/cuda/targets/x86_64-linux/lib"].map(PathBuf::from));
        let dirs: Vec<PathBuf> = dirs.into_iter().filter(|d| d.is_dir()).collect();
        // What ONNX Runtime's CUDA provider (built for CUDA 13, cuDNN 9) links to, in
        // dependency order; then all of cuDNN's parts, which it loads by name itself.
        let mut wanted: Vec<PathBuf> = Vec::new();
        for name in ["libcudart.so.13", "libcublasLt.so.13", "libcublas.so.13", "libcufft.so.12", "libcurand.so.10", "libnvrtc.so.13"] {
            if let Some(p) = dirs.iter().map(|d| d.join(name)).find(|p| p.exists()) {
                wanted.push(p);
            }
        }
        if let Some(dir) = dirs.iter().find(|d| d.join("libcudnn.so.9").exists()) {
            let mut parts: Vec<PathBuf> = std::fs::read_dir(dir)
                .into_iter()
                .flatten()
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.file_name().is_some_and(|n| n.to_string_lossy().starts_with("libcudnn") && n.to_string_lossy().ends_with(".so.9")))
                .collect();
            parts.sort();
            wanted.extend(parts);
        } else {
            log::debug!("no cuDNN 9 found in {dirs:?}; CUDA will need it on the library path");
        }
        // Each part needs its dependencies loaded first; keep going round until nothing new
        // loads (cuDNN's parts depend on each other).
        let mut loaded = 0;
        loop {
            let before = wanted.len();
            wanted.retain(|p| {
                // SAFETY: NVIDIA's libraries, loaded the way ONNX Runtime would load them.
                match unsafe { libloading::Library::new(p) } {
                    Ok(lib) => {
                        // Keep them loaded for good.
                        std::mem::forget(lib);
                        loaded += 1;
                        false
                    }
                    Err(_) => true,
                }
            });
            if wanted.is_empty() || wanted.len() == before {
                break;
            }
        }
        for p in &wanted {
            log::debug!("couldn't load {}", p.display());
        }
        if loaded > 0 {
            log::info!("loaded {loaded} NVIDIA libraries from {}", dirs.iter().map(|d| d.display().to_string()).collect::<Vec<_>>().join(", "));
        }
    });
}

#[cfg(not(any(windows, target_os = "linux")))]
pub fn setup() {}
