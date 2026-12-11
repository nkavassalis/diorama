//! A scene of 3D Gaussians, in the camera frame of the photo it came from (OpenCV axes:
//! x right, y down, z forward; metres), with what's needed to view it like the photo.

use std::io::{BufRead, BufReader, Read, Write};
use std::path::Path;

use anyhow::{Context, Result, bail};
use glam::{Mat3, Quat, Vec3};
use rayon::prelude::*;

/// One Gaussian as the renderer takes it (48 bytes).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Splat {
    pub pos: [f32; 3],
    pub opacity: f32,
    /// Upper triangle of the covariance: xx, xy, xz, yy, yz, zz.
    pub cov: [f32; 6],
    /// Linear RGB as f16 pairs: (r, g), (b, 1).
    pub color: [u32; 2],
}

pub struct Scene {
    pub splats: Vec<Splat>,
    /// The photo's size and focal length in pixels: the view that matches it.
    pub image_size: (u32, u32),
    pub focal_px: f32,
    /// For scenes made from a photo: the lens used (35 mm-equivalent) and whether it was
    /// the photo's own (EXIF).
    pub lens: Option<(f32, bool)>,
}

fn pack_color(rgb: [f32; 3]) -> [u32; 2] {
    let h = |v: f32| half::f16::from_f32(v).to_bits() as u32;
    [h(rgb[0]) | (h(rgb[1]) << 16), h(rgb[2]) | (h(1.0) << 16)]
}

pub fn unpack_color(c: [u32; 2]) -> [f32; 3] {
    let f = |b: u32| half::f16::from_bits((b & 0xffff) as u16).to_f32();
    [f(c[0]), f(c[0] >> 16), f(c[1])]
}

fn covariance(rot: Mat3, scale: Vec3, d: Vec3) -> [f32; 6] {
    // D R S² Rᵀ D, with D diagonal.
    let m = Mat3::from_diagonal(d) * rot * Mat3::from_diagonal(scale);
    let c = m * m.transpose();
    [c.x_axis.x, c.y_axis.x, c.z_axis.x, c.y_axis.y, c.z_axis.y, c.z_axis.z]
}

/// The model's raw output, flattened: N Gaussians in its normalised space.
pub struct RawGaussians<'a> {
    pub means: &'a [f32],
    pub scales: &'a [f32],
    /// (w, x, y, z)
    pub quats: &'a [f32],
    pub colors: &'a [f32],
    pub opacities: &'a [f32],
}

impl Scene {
    /// Unprojects the model's output (Gaussians in NDC-like space, x and y scaled by
    /// 2f/W and 2f/H) into metric camera space. Keeps colours in linear RGB.
    pub fn from_model(raw: RawGaussians, image_size: (u32, u32), focal_px: f32) -> Scene {
        let (w, h) = (image_size.0 as f32, image_size.1 as f32);
        let d = Vec3::new(w / (2.0 * focal_px), h / (2.0 * focal_px), 1.0);
        let n = raw.opacities.len();
        let splats = (0..n)
            .into_par_iter()
            .map(|i| {
                let m = &raw.means[i * 3..i * 3 + 3];
                let s = &raw.scales[i * 3..i * 3 + 3];
                let q = &raw.quats[i * 4..i * 4 + 4];
                let c = &raw.colors[i * 3..i * 3 + 3];
                let rot = Mat3::from_quat(Quat::from_xyzw(q[1], q[2], q[3], q[0]).normalize());
                Splat {
                    pos: [m[0] * d.x, m[1] * d.y, m[2]],
                    opacity: raw.opacities[i],
                    cov: covariance(rot, Vec3::new(s[0], s[1], s[2]), d),
                    color: pack_color([c[0], c[1], c[2]]),
                }
            })
            .collect();
        Scene { splats, image_size, focal_px, lens: None }
    }

    /// Distance to look at when orbiting: a low percentile of depth, so the subject
    /// (usually nearer than the background) stays put.
    pub fn focus_depth(&self) -> f32 {
        let mut z: Vec<f32> = self.splats.iter().step_by(97).map(|s| s.pos[2]).filter(|z| *z > 0.0).collect();
        if z.is_empty() {
            return 1.0;
        }
        z.sort_by(f32::total_cmp);
        z[z.len() * 3 / 10]
    }

    /// Reads a 3DGS .ply (binary little-endian; SH degree 0 used), such as `sharp predict`
    /// writes. SHARP's files say which colour space they're in; others are taken as sRGB.
    pub fn load_ply(path: &Path) -> Result<Scene> {
        let file = std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
        let mut r = BufReader::new(file);
        let mut elements: Vec<(String, usize, Vec<(String, String)>)> = Vec::new();
        let mut line = String::new();
        r.read_line(&mut line)?;
        if line.trim() != "ply" {
            bail!("not a .ply file");
        }
        loop {
            line.clear();
            if r.read_line(&mut line)? == 0 {
                bail!("truncated .ply header");
            }
            let t: Vec<&str> = line.split_whitespace().collect();
            match t.as_slice() {
                ["format", f, ..] if *f != "binary_little_endian" => bail!("only binary little-endian .ply files are supported"),
                ["element", name, count] => elements.push((name.to_string(), count.parse()?, Vec::new())),
                ["property", "list", ..] => bail!("list properties aren't supported"),
                ["property", ty, name] => {
                    elements.last_mut().context("property before element")?.2.push((ty.to_string(), name.to_string()))
                }
                ["end_header"] => break,
                _ => {}
            }
        }
        let size_of = |ty: &str| -> Result<usize> {
            Ok(match ty {
                "char" | "uchar" | "int8" | "uint8" => 1,
                "short" | "ushort" | "int16" | "uint16" => 2,
                "int" | "uint" | "float" | "int32" | "uint32" | "float32" => 4,
                "double" | "float64" => 8,
                _ => bail!("unknown .ply type {ty}"),
            })
        };
        let read_value = |ty: &str, b: &[u8]| -> f64 {
            match ty {
                "char" | "int8" => b[0] as i8 as f64,
                "uchar" | "uint8" => b[0] as f64,
                "short" | "int16" => i16::from_le_bytes([b[0], b[1]]) as f64,
                "ushort" | "uint16" => u16::from_le_bytes([b[0], b[1]]) as f64,
                "int" | "int32" => i32::from_le_bytes(b[..4].try_into().unwrap()) as f64,
                "uint" | "uint32" => u32::from_le_bytes(b[..4].try_into().unwrap()) as f64,
                "float" | "float32" => f32::from_le_bytes(b[..4].try_into().unwrap()) as f64,
                _ => f64::from_le_bytes(b[..8].try_into().unwrap()),
            }
        };

        let mut vertex: Option<(Vec<u8>, usize, Vec<(String, usize)>, Vec<String>)> = None;
        let mut image_size = None;
        let mut focal = None;
        let mut srgb = true;
        for (name, count, props) in &elements {
            let stride: usize = props.iter().map(|(t, _)| size_of(t)).sum::<Result<_>>()?;
            let mut data = vec![0u8; stride * count];
            r.read_exact(&mut data).with_context(|| format!("reading .ply element {name}"))?;
            let mut offsets = Vec::new();
            let mut o = 0;
            for (t, n) in props {
                offsets.push((n.clone(), o));
                o += size_of(t)?;
            }
            let types: Vec<String> = props.iter().map(|(t, _)| t.clone()).collect();
            let values = |i: usize| -> Vec<f64> {
                let row = &data[i * stride..];
                offsets.iter().zip(&types).map(|((_, o), t)| read_value(t, &row[*o..])).collect()
            };
            match name.as_str() {
                "vertex" => vertex = Some((data, stride, offsets, types)),
                // SHARP's extra elements.
                "image_size" if *count >= 2 => image_size = Some((values(0)[0] as u32, values(1)[0] as u32)),
                "intrinsic" if *count >= 1 => focal = Some(values(0)[0] as f32),
                "color_space" if *count >= 1 => srgb = values(0)[0] as i64 == 0,
                _ => {}
            }
        }
        let (data, stride, offsets, types) = vertex.context("no vertex element in .ply")?;
        let col = |n: &str| offsets.iter().position(|(name, _)| name == n).with_context(|| format!(".ply has no {n}"));
        let idx = [
            col("x")?, col("y")?, col("z")?,
            col("f_dc_0")?, col("f_dc_1")?, col("f_dc_2")?,
            col("opacity")?,
            col("scale_0")?, col("scale_1")?, col("scale_2")?,
            col("rot_0")?, col("rot_1")?, col("rot_2")?, col("rot_3")?,
        ];
        let n = data.len() / stride;
        const C0: f32 = 0.282_094_8;
        let splats: Vec<Splat> = (0..n)
            .into_par_iter()
            .map(|i| {
                let row = &data[i * stride..];
                let v = |k: usize| read_value(&types[idx[k]], &row[offsets[idx[k]].1..]) as f32;
                let rot = Mat3::from_quat(Quat::from_xyzw(v(11), v(12), v(13), v(10)).normalize());
                let scale = Vec3::new(v(7).exp(), v(8).exp(), v(9).exp());
                let mut rgb = [0.5 + C0 * v(3), 0.5 + C0 * v(4), 0.5 + C0 * v(5)];
                if srgb {
                    rgb = rgb.map(srgb_to_linear);
                }
                Splat {
                    pos: [v(0), v(1), v(2)],
                    opacity: 1.0 / (1.0 + (-v(6)).exp()),
                    cov: covariance(rot, scale, Vec3::ONE),
                    color: pack_color(rgb),
                }
            })
            .collect();
        // Without SHARP's metadata, guess a view: a 30 mm-equivalent lens on a 4:3 photo.
        let image_size = image_size.unwrap_or((1600, 1200));
        let focal_px = focal.unwrap_or(30.0 * 2000.0 / 43.27);
        Ok(Scene { splats, image_size, focal_px, lens: None })
    }

    /// Writes a standard 3DGS .ply (sRGB colours in degree-0 SH, log scales, (w,x,y,z)
    /// rotations), plus SHARP's image size and focal length, which other viewers ignore.
    pub fn save_ply(&self, path: &Path) -> Result<()> {
        let mut w = std::io::BufWriter::new(std::fs::File::create(path).with_context(|| format!("creating {}", path.display()))?);
        let props = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"];
        writeln!(w, "ply\nformat binary_little_endian 1.0\nelement vertex {}", self.splats.len())?;
        for p in props {
            writeln!(w, "property float {p}")?;
        }
        writeln!(w, "element image_size 2\nproperty uint image_size")?;
        writeln!(w, "element intrinsic 9\nproperty float intrinsic")?;
        writeln!(w, "element color_space 1\nproperty uchar color_space")?;
        writeln!(w, "end_header")?;
        const C0: f32 = 0.282_094_8;
        let rows: Vec<[f32; 14]> = self
            .splats
            .par_iter()
            .map(|s| {
                let (rot, scale) = decompose(s.cov);
                let rgb = unpack_color(s.color).map(linear_to_srgb);
                let op = s.opacity.clamp(1e-6, 1.0 - 1e-6);
                [
                    s.pos[0], s.pos[1], s.pos[2],
                    (rgb[0] - 0.5) / C0, (rgb[1] - 0.5) / C0, (rgb[2] - 0.5) / C0,
                    (op / (1.0 - op)).ln(),
                    scale.x.max(1e-9).ln(), scale.y.max(1e-9).ln(), scale.z.max(1e-9).ln(),
                    rot.w, rot.x, rot.y, rot.z,
                ]
            })
            .collect();
        w.write_all(bytemuck::cast_slice(&rows))?;
        for v in [self.image_size.0, self.image_size.1] {
            w.write_all(&v.to_le_bytes())?;
        }
        let (cx, cy) = (self.image_size.0 as f32 / 2.0, self.image_size.1 as f32 / 2.0);
        for v in [self.focal_px, 0.0, cx, 0.0, self.focal_px, cy, 0.0, 0.0, 1.0] {
            w.write_all(&v.to_le_bytes())?;
        }
        w.write_all(&[0u8])?; // sRGB, in SHARP's encoding
        w.flush()?;
        Ok(())
    }
}

/// Rotation and scales of a covariance matrix (Jacobi eigenvalue iteration).
fn decompose(c: [f32; 6]) -> (Quat, Vec3) {
    let mut a = [[c[0] as f64, c[1] as f64, c[2] as f64], [c[1] as f64, c[3] as f64, c[4] as f64], [c[2] as f64, c[4] as f64, c[5] as f64]];
    let mut v = [[1.0f64, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..12 {
        let off = a[0][1].abs() + a[0][2].abs() + a[1][2].abs();
        if off < 1e-20 {
            break;
        }
        for (p, q) in [(0, 1), (0, 2), (1, 2)] {
            if a[p][q].abs() < 1e-30 {
                continue;
            }
            let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
            let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
            let cs = 1.0 / (t * t + 1.0).sqrt();
            let sn = t * cs;
            for k in 0..3 {
                let (akp, akq) = (a[k][p], a[k][q]);
                a[k][p] = cs * akp - sn * akq;
                a[k][q] = sn * akp + cs * akq;
            }
            for k in 0..3 {
                let (apk, aqk) = (a[p][k], a[q][k]);
                a[p][k] = cs * apk - sn * aqk;
                a[q][k] = sn * apk + cs * aqk;
            }
            for row in &mut v {
                let (vkp, vkq) = (row[p], row[q]);
                row[p] = cs * vkp - sn * vkq;
                row[q] = sn * vkp + cs * vkq;
            }
        }
    }
    let col = |j: usize| Vec3::new(v[0][j] as f32, v[1][j] as f32, v[2][j] as f32);
    let (x, y, mut z) = (col(0), col(1), col(2));
    if x.cross(y).dot(z) < 0.0 {
        z = -z;
    }
    let rot = Quat::from_mat3(&Mat3::from_cols(x, y, z)).normalize();
    let scale = Vec3::new(a[0][0].max(0.0).sqrt() as f32, a[1][1].max(0.0).sqrt() as f32, a[2][2].max(0.0).sqrt() as f32);
    (rot, scale)
}

pub fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

pub fn linear_to_srgb(c: f32) -> f32 {
    let c = c.max(0.0);
    if c <= 0.003_130_8 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decompose_roundtrip() {
        let rot = Quat::from_euler(glam::EulerRot::XYZ, 0.3, -0.7, 1.1);
        let scale = Vec3::new(0.5, 0.02, 0.1);
        let c = covariance(Mat3::from_quat(rot), scale, Vec3::ONE);
        let (r2, s2) = decompose(c);
        let c2 = covariance(Mat3::from_quat(r2), s2, Vec3::ONE);
        for (a, b) in c.iter().zip(c2.iter()) {
            assert!((a - b).abs() < 1e-5, "{c:?} vs {c2:?}");
        }
    }
}
