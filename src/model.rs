//! Getting the SHARP model: an ONNX (float16) conversion of Apple's weights, hosted on
//! Hugging Face with Apple's license. Downloaded only after the user accepts that license.

use std::io::{Read, Write};
use std::path::Path;

use anyhow::{Context, Result, bail};
use sha2::{Digest, Sha256};

/// Where the files are: `DIORAMA_MODEL_URL` overrides it (a folder URL).
pub const REPO: &str = "nkavassalis/sharp-onnx";

pub struct ModelFile {
    pub name: &'static str,
    pub size: u64,
    pub sha256: &'static str,
}

/// The data file last: the model counts as there once it is.
pub const FILES: [ModelFile; 2] = [
    ModelFile {
        name: "sharp.onnx",
        size: 4_478_157,
        sha256: "c75eac80d91f2f0499b368dbed4881d8a0800163bf6e4564983c95cfeaa03840",
    },
    ModelFile {
        name: "sharp.onnx.data",
        size: 1_307_855_232,
        sha256: "107feeade4813169b0790b4195c4953523f9f7273120cd47755f6f1851a52ee2",
    },
];

pub fn total_size() -> u64 {
    FILES.iter().map(|f| f.size).sum()
}

/// Apple's license for the model, which the user must accept before downloading it.
pub const LICENSE: &str = include_str!("../packaging/LICENSE_MODEL.txt");

/// The license with its paragraphs unwrapped, to wrap at the window's width.
pub fn license_reflowed() -> String {
    let mut out = String::new();
    for para in LICENSE.split("\n\n") {
        let words: Vec<&str> = para.split_whitespace().collect();
        if !words.is_empty() {
            out.push_str(&words.join(" "));
            out.push_str("\n\n");
        }
    }
    out.trim_end().to_string()
}

/// Bumped if the license or model changes, so acceptance is asked for again.
pub const LICENSE_VERSION: u32 = 1;

pub const ATTRIBUTION: &str =
    "Apple Machine Learning Research Model is licensed under the Apple Machine Learning Research Model License Agreement.";

fn base_url() -> String {
    std::env::var("DIORAMA_MODEL_URL")
        .map(|u| u.trim_end_matches('/').to_string())
        .unwrap_or_else(|_| format!("https://huggingface.co/{REPO}/resolve/main"))
}

/// Downloads the model into `dir`, checking each file. `progress(done, total)` is called
/// as bytes arrive. Files already there and correct aren't downloaded again.
pub fn download(dir: &Path, progress: &dyn Fn(u64, u64)) -> Result<()> {
    std::fs::create_dir_all(dir).with_context(|| format!("making {}", dir.display()))?;
    let total = total_size();
    let mut done = 0u64;
    for f in &FILES {
        let path = dir.join(f.name);
        if path.metadata().is_ok_and(|m| m.len() == f.size) && sha256_file(&path)? == f.sha256 {
            done += f.size;
            progress(done, total);
            continue;
        }
        let url = format!("{}/{}", base_url(), f.name);
        log::info!("downloading {url}");
        let mut resp = ureq::get(&url).call().with_context(|| format!("downloading {url}"))?;
        let mut reader = resp.body_mut().as_reader();
        let part = dir.join(format!("{}.part", f.name));
        let mut out = std::io::BufWriter::new(std::fs::File::create(&part).with_context(|| format!("creating {}", part.display()))?);
        let mut hash = Sha256::new();
        let mut buf = vec![0u8; 1 << 20];
        let mut got = 0u64;
        loop {
            let n = reader.read(&mut buf).with_context(|| format!("downloading {url}"))?;
            if n == 0 {
                break;
            }
            hash.update(&buf[..n]);
            out.write_all(&buf[..n])?;
            got += n as u64;
            progress(done + got, total);
        }
        out.flush()?;
        drop(out);
        let digest = hex(&hash.finalize());
        if got != f.size || digest != f.sha256 {
            let _ = std::fs::remove_file(&part);
            bail!("{} didn't download correctly ({got} bytes, sha256 {digest})", f.name);
        }
        std::fs::rename(&part, &path).with_context(|| format!("moving {} into place", path.display()))?;
        done += f.size;
    }
    Ok(())
}

fn sha256_file(path: &Path) -> Result<String> {
    let mut f = std::fs::File::open(path)?;
    let mut hash = Sha256::new();
    std::io::copy(&mut f, &mut hash)?;
    Ok(hex(&hash.finalize()))
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}
