// Gaussian splats, drawn back to front as screen-space ellipses (EWA splatting), blended
// in linear light into a float target; `fs_composite` then puts that on screen.

struct Uniforms {
    view: mat4x4<f32>,      // world -> camera (OpenCV axes: x right, y down, z forward)
    focal: vec2<f32>,       // pixels
    viewport: vec2<f32>,    // pixels
    frame: vec4<f32>,       // x/z, y/z limits of the photo; z = 1: hide what's outside
};

struct Splat {
    pos: vec3<f32>,
    opacity: f32,
    cov: array<f32, 6>,     // xx xy xz yy yz zz
    color: vec2<u32>,       // f16 (r, g), (b, 1)
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> splats: array<Splat>;
@group(0) @binding(2) var<storage, read> order: array<u32>;

struct SplatOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) color: vec4<f32>,
    // Position in the ellipse, in standard deviations.
    @location(1) offset: vec2<f32>,
};

const SIGMAS: f32 = 3.0;

@vertex
fn vs_splat(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> SplatOut {
    var out: SplatOut;
    out.pos = vec4<f32>(0.0, 0.0, 2.0, 1.0); // culled unless set below
    let s = splats[order[ii]];
    if u.frame.z > 0.5 {
        // Outside what the photo saw (the scene is in the photo's camera frame).
        let q = s.pos.xy / max(s.pos.z, 1e-6);
        if s.pos.z <= 0.0 || abs(q.x) > u.frame.x || abs(q.y) > u.frame.y {
            return out;
        }
    }
    let p = (u.view * vec4<f32>(s.pos, 1.0)).xyz;
    if p.z < 0.01 {
        return out;
    }

    // Project the 3D covariance: Σ' = J W Σ Wᵀ Jᵀ.
    let w = mat3x3<f32>(u.view[0].xyz, u.view[1].xyz, u.view[2].xyz);
    let sigma = mat3x3<f32>(
        vec3<f32>(s.cov[0], s.cov[1], s.cov[2]),
        vec3<f32>(s.cov[1], s.cov[3], s.cov[4]),
        vec3<f32>(s.cov[2], s.cov[4], s.cov[5]),
    );
    // Clamp off-screen points, as 3DGS does, so the linearisation stays sane.
    let lim = 1.3 * 0.5 * u.viewport / u.focal;
    let t = vec2<f32>(clamp(p.x / p.z, -lim.x, lim.x), clamp(p.y / p.z, -lim.y, lim.y)) * p.z;
    let iz = 1.0 / p.z;
    let j = mat3x3<f32>(
        vec3<f32>(u.focal.x * iz, 0.0, 0.0),
        vec3<f32>(0.0, u.focal.y * iz, 0.0),
        vec3<f32>(-u.focal.x * t.x * iz * iz, -u.focal.y * t.y * iz * iz, 0.0),
    );
    let m = j * w;
    let c = m * sigma * transpose(m);
    // A little blur so tiny splats still cover about a pixel.
    let a = c[0][0] + 0.3;
    let b = c[0][1];
    let d = c[1][1] + 0.3;

    let mid = 0.5 * (a + d);
    let r = length(vec2<f32>(0.5 * (a - d), b));
    let l1 = mid + r;
    let l2 = max(mid - r, 0.01);
    var v1 = vec2<f32>(1.0, 0.0);
    if abs(b) > 1e-9 {
        v1 = normalize(vec2<f32>(b, l1 - a));
    } else if d > a {
        v1 = vec2<f32>(0.0, 1.0);
    }
    let v2 = vec2<f32>(-v1.y, v1.x);
    let ax1 = min(sqrt(l1), 1024.0);
    let ax2 = min(sqrt(l2), 1024.0);

    let alpha_max = s.opacity;
    if alpha_max < 1.0 / 255.0 {
        return out;
    }
    let corner = vec2<f32>(f32(vi & 1u) * 2.0 - 1.0, f32((vi >> 1u) & 1u) * 2.0 - 1.0) * SIGMAS;
    let center = vec2<f32>(u.focal.x * p.x * iz, u.focal.y * p.y * iz) + 0.5 * u.viewport;
    let px = center + corner.x * ax1 * v1 + corner.y * ax2 * v2;
    out.pos = vec4<f32>(px.x / u.viewport.x * 2.0 - 1.0, 1.0 - px.y / u.viewport.y * 2.0, 0.5, 1.0);
    let rg = unpack2x16float(s.color.x);
    let bb = unpack2x16float(s.color.y);
    out.color = vec4<f32>(rg.x, rg.y, bb.x, s.opacity);
    out.offset = corner;
    return out;
}

@fragment
fn fs_splat(in: SplatOut) -> @location(0) vec4<f32> {
    let d2 = dot(in.offset, in.offset);
    let alpha = min(0.99, in.color.a * exp(-0.5 * d2));
    if alpha < 1.0 / 255.0 {
        discard;
    }
    return vec4<f32>(max(in.color.rgb, vec3<f32>(0.0)) * alpha, alpha);
}

// ---- composite ----

@group(0) @binding(3) var src: texture_2d<f32>;
@group(0) @binding(4) var src_sampler: sampler;

struct CompositeOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_composite(@builtin(vertex_index) vi: u32) -> CompositeOut {
    let uv = vec2<f32>(f32((vi << 1u) & 2u), f32(vi & 2u));
    var out: CompositeOut;
    out.pos = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
    out.uv = uv;
    return out;
}

fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    let x = max(c, vec3<f32>(0.0));
    return select(1.055 * pow(x, vec3<f32>(1.0 / 2.4)) - 0.055, x * 12.92, x <= vec3<f32>(0.0031308));
}

// For targets that aren't sRGB formats (egui's): encode ourselves.
@fragment
fn fs_composite_encode(in: CompositeOut) -> @location(0) vec4<f32> {
    let c = textureSample(src, src_sampler, in.uv);
    return vec4<f32>(linear_to_srgb(c.rgb), 1.0);
}

@fragment
fn fs_composite_linear(in: CompositeOut) -> @location(0) vec4<f32> {
    let c = textureSample(src, src_sampler, in.uv);
    return vec4<f32>(c.rgb, 1.0);
}
