//! An orbit camera in the photo's camera frame (OpenCV axes: x right, y down, z forward).
//! At rest it sits where the photo was taken, looking at a point `distance` ahead.
//!
//! SHARP only reconstructs what the photo saw, so by default the camera is kept near the
//! original viewpoint: tilt within `max_tilt`, not too far in or out, not panned away.

use glam::{Mat3, Mat4, Vec2, Vec3};

#[derive(Clone, Copy, Debug)]
pub struct OrbitCamera {
    pub target: Vec3,
    pub distance: f32,
    pub yaw: f32,
    pub pitch: f32,
    rest_distance: f32,
    /// None: no limits.
    pub limits: Option<Limits>,
}

/// How far the camera may go from where the photo was taken.
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    /// Radians left/right; up/down gets 60% of it (photos are wider than tall).
    pub max_tilt: f32,
}

/// A camera animation, repeating.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize, clap::ValueEnum)]
pub enum Motion {
    #[default]
    Off,
    /// Slide left and right.
    SideToSide,
    /// Swing around the subject, left and right.
    #[value(name = "swing", alias = "orbit")]
    Orbit,
    /// A small loop.
    Circle,
    /// Move in and back out.
    PushIn,
}

impl Motion {
    pub const ALL: [Motion; 5] = [Motion::Off, Motion::SideToSide, Motion::Orbit, Motion::Circle, Motion::PushIn];

    pub fn label(self) -> &'static str {
        match self {
            Motion::Off => "Still",
            Motion::SideToSide => "Side to side",
            Motion::Orbit => "Swing",
            Motion::Circle => "Circle",
            Motion::PushIn => "Push in",
        }
    }
}

/// What the renderer needs for one view.
#[derive(Clone, Copy, Debug)]
pub struct View {
    /// World → camera (OpenCV axes).
    pub view: Mat4,
    pub position: Vec3,
    pub forward: Vec3,
    pub focal: f32,
    pub size: (u32, u32),
}

impl OrbitCamera {
    pub fn new(focus_depth: f32, limits: Option<Limits>) -> Self {
        OrbitCamera {
            target: Vec3::new(0.0, 0.0, focus_depth),
            distance: focus_depth,
            yaw: 0.0,
            pitch: 0.0,
            rest_distance: focus_depth,
            limits,
        }
    }

    pub fn reset(&mut self) {
        *self = OrbitCamera::new(self.rest_distance, self.limits);
    }

    /// Changes the limits, pulling the camera back inside them.
    pub fn set_limits(&mut self, limits: Option<Limits>) {
        self.limits = limits;
        self.clamp();
    }

    fn clamp(&mut self) {
        let rest = self.rest_distance;
        match self.limits {
            Some(l) => {
                self.yaw = self.yaw.clamp(-l.max_tilt, l.max_tilt);
                self.pitch = self.pitch.clamp(-0.6 * l.max_tilt, 0.6 * l.max_tilt);
                // In to a third of the way, out to twice as far.
                self.distance = self.distance.clamp(rest * 0.35, rest * 2.0);
                // Pan within about a third of the view.
                let off = Vec2::new(self.target.x, self.target.y).clamp_length_max(rest * 0.35);
                self.target = Vec3::new(off.x, off.y, self.target.z.clamp(rest * 0.5, rest * 1.5));
            }
            None => {
                self.pitch = self.pitch.clamp(-1.4, 1.4);
                self.distance = self.distance.clamp(rest * 0.05, rest * 20.0);
            }
        }
    }

    fn rotation(&self) -> Mat3 {
        Mat3::from_rotation_y(self.yaw) * Mat3::from_rotation_x(self.pitch)
    }

    pub fn position(&self) -> Vec3 {
        self.target - self.rotation() * Vec3::Z * self.distance
    }

    /// Drag by (dx, dy) radians.
    pub fn orbit(&mut self, dx: f32, dy: f32) {
        self.yaw += dx;
        self.pitch += dy;
        self.clamp();
    }

    /// Pan by a fraction of the view (screen axes).
    pub fn pan(&mut self, dx: f32, dy: f32) {
        let r = self.rotation();
        self.target += (r * Vec3::X * dx + r * Vec3::Y * dy) * self.distance;
        self.clamp();
    }

    /// Moves toward the target (positive) or away.
    pub fn dolly(&mut self, amount: f32) {
        self.distance *= (-amount).exp();
        self.clamp();
    }

    /// This camera with `motion` applied at `phase` (radians; one cycle is 2π), `amount`
    /// (0..1) of its full range. Not limited: the motion is always small.
    pub fn animated(&self, motion: Motion, phase: f32, amount: f32) -> OrbitCamera {
        let mut c = *self;
        let rest = self.rest_distance;
        match motion {
            Motion::Off => {}
            Motion::SideToSide => {
                // Move sideways, still looking ahead: parallax, like a slow dolly shot.
                let right = self.rotation() * Vec3::X;
                c.target += right * (amount * 0.12 * rest * phase.sin());
            }
            Motion::Orbit => c.yaw += amount * 0.25 * phase.sin(),
            Motion::Circle => {
                c.yaw += amount * 0.15 * phase.cos();
                c.pitch += amount * 0.09 * phase.sin();
            }
            Motion::PushIn => c.distance *= (-amount * 0.3 * (0.5 - 0.5 * phase.cos())).exp(),
        }
        c
    }

    /// The view at `size` pixels, with a lens that fits the photo (`image_size`, `focal_px`)
    /// in it, as the photo looked; `zoom` > 1 narrows it.
    pub fn view(&self, size: (u32, u32), image_size: (u32, u32), focal_px: f32, zoom: f32) -> View {
        let r = self.rotation();
        let position = self.position();
        let view = Mat4::from_mat3(r.transpose()) * Mat4::from_translation(-position);
        let fit = (size.0 as f32 / image_size.0 as f32).min(size.1 as f32 / image_size.1 as f32);
        View { view, position, forward: r * Vec3::Z, focal: focal_px * fit * zoom, size }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn limits_hold() {
        let mut c = OrbitCamera::new(2.0, Some(Limits { max_tilt: 20f32.to_radians() }));
        c.orbit(5.0, -5.0);
        assert!((c.yaw - 20f32.to_radians()).abs() < 1e-6);
        assert!((c.pitch + 12f32.to_radians()).abs() < 1e-5);
        c.dolly(-10.0);
        assert!((c.distance - 4.0).abs() < 1e-5);
        c.pan(100.0, 0.0);
        assert!(Vec2::new(c.target.x, c.target.y).length() <= 0.7 + 1e-5);
        c.set_limits(None);
        c.orbit(1.0, 0.0);
        assert!(c.yaw > 20f32.to_radians());
    }
}
