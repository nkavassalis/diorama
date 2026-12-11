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

/// Where a camera is relative to its rest position, in units of the rest distance (so it
/// carries over to a scene of another depth, like the next frame of a clip), and the zoom.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pose {
    pub target: Vec3,
    pub distance: f32,
    pub yaw: f32,
    pub pitch: f32,
    pub zoom: f32,
}

impl Default for Pose {
    fn default() -> Self {
        Pose { target: Vec3::Z, distance: 1.0, yaw: 0.0, pitch: 0.0, zoom: 1.0 }
    }
}

impl Pose {
    /// Turned `yaw`, `pitch` (radians) from straight on.
    pub fn angled(yaw: f32, pitch: f32) -> Pose {
        Pose { yaw, pitch, ..Default::default() }
    }

    pub fn is_rest(&self) -> bool {
        let r = Pose::default();
        self.target.distance(r.target) < 1e-3 && (self.distance - 1.0).abs() < 1e-3 && self.yaw.abs() < 1e-3 && self.pitch.abs() < 1e-3 && (self.zoom - 1.0).abs() < 1e-3
    }

    /// "8° left, 5° down, zoomed 1.3×" (from the camera's point of view).
    pub fn describe(&self) -> String {
        if self.is_rest() {
            return "straight on".into();
        }
        let mut parts = Vec::new();
        let (y, p) = (self.yaw.to_degrees(), self.pitch.to_degrees());
        // Positive yaw turns the view right, so the camera sits to the left; positive pitch
        // looks up from below.
        if y.abs() >= 0.5 {
            parts.push(format!("{:.0}° {}", y.abs(), if y > 0.0 { "from the left" } else { "from the right" }));
        }
        if p.abs() >= 0.5 {
            parts.push(format!("{:.0}° {}", p.abs(), if p > 0.0 { "from below" } else { "from above" }));
        }
        if (self.distance - 1.0).abs() >= 0.02 {
            parts.push(if self.distance < 1.0 { "moved in".into() } else { "moved back".into() });
        }
        if self.target.truncate().length() >= 0.01 {
            parts.push("panned".into());
        }
        if (self.zoom - 1.0).abs() >= 0.02 {
            parts.push(format!("zoomed {:.1}×", self.zoom));
        }
        if parts.is_empty() { "about straight on".into() } else { parts.join(", ") }
    }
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

/// Which way Side to side and Swing go.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize, clap::ValueEnum)]
pub enum Direction {
    /// Along the frame's longer side: left and right for landscape, up and down for portrait.
    #[default]
    Auto,
    Horizontal,
    Vertical,
    /// Up to the right and back.
    DiagonalUp,
    /// Down to the right and back.
    DiagonalDown,
}

impl Direction {
    pub const ALL: [Direction; 5] = [Direction::Auto, Direction::Horizontal, Direction::Vertical, Direction::DiagonalUp, Direction::DiagonalDown];

    pub fn label(self) -> &'static str {
        match self {
            Direction::Auto => "Auto",
            Direction::Horizontal => "Left and right",
            Direction::Vertical => "Up and down",
            Direction::DiagonalUp => "Diagonal, rising",
            Direction::DiagonalDown => "Diagonal, falling",
        }
    }

    /// What Auto means for a frame this size.
    pub fn resolve(self, image_size: (u32, u32)) -> Direction {
        match self {
            Direction::Auto if image_size.1 > image_size.0 => Direction::Vertical,
            Direction::Auto => Direction::Horizontal,
            d => d,
        }
    }

    /// The angle of the move on screen (radians, 0 = to the right, up is positive).
    pub fn angle(self, image_size: (u32, u32)) -> f32 {
        use std::f32::consts::FRAC_PI_4;
        match self.resolve(image_size) {
            Direction::Vertical => 2.0 * FRAC_PI_4,
            Direction::DiagonalUp => FRAC_PI_4,
            Direction::DiagonalDown => -FRAC_PI_4,
            _ => 0.0,
        }
    }
}

impl Motion {
    /// Whether Direction applies.
    pub fn has_direction(self) -> bool {
        matches!(self, Motion::SideToSide | Motion::Orbit)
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

    /// Where it is, relative to rest, with `zoom`.
    pub fn pose(&self, zoom: f32) -> Pose {
        let rest = self.rest_distance;
        Pose { target: self.target / rest, distance: self.distance / rest, yaw: self.yaw, pitch: self.pitch, zoom }
    }

    /// This camera moved to `pose` (not limited); the zoom is the caller's.
    pub fn with_pose(mut self, pose: &Pose) -> Self {
        let rest = self.rest_distance;
        self.target = pose.target * rest;
        self.distance = pose.distance * rest;
        self.yaw = pose.yaw;
        self.pitch = pose.pitch;
        self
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
    /// (0..1) of its full range, Side to side and Swing going at `angle` on screen (radians,
    /// 0 = left and right; see [`Direction::angle`]). Not limited: the motion is always small.
    pub fn animated(&self, motion: Motion, phase: f32, amount: f32, angle: f32) -> OrbitCamera {
        let mut c = *self;
        let rest = self.rest_distance;
        match motion {
            Motion::Off => {}
            Motion::SideToSide => {
                // Move sideways, still looking ahead: parallax, like a slow dolly shot.
                // OpenCV axes: y is down, so up is -y.
                let r = self.rotation();
                let dir = r * Vec3::X * angle.cos() - r * Vec3::Y * angle.sin();
                c.target += dir * (amount * 0.12 * rest * phase.sin());
            }
            Motion::Orbit => {
                // The camera goes the other way to the yaw and with the pitch; this keeps it
                // moving the same way as Side to side does at the same angle.
                let s = amount * 0.25 * phase.sin();
                c.yaw -= s * angle.cos();
                c.pitch -= s * angle.sin();
            }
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
    fn directions_move_the_right_way() {
        let cam = OrbitCamera::new(2.0, None);
        let start = cam.position();
        let quarter = std::f32::consts::FRAC_PI_2; // sin = 1: the furthest point
        for motion in [Motion::SideToSide, Motion::Orbit] {
            let moved = |d: Direction, size| cam.animated(motion, quarter, 1.0, d.angle(size)).position() - start;
            // Auto: left-right for landscape, up-down for portrait (up is -y).
            let land = moved(Direction::Auto, (1600, 900));
            assert!(land.x.abs() > 10.0 * land.y.abs(), "{motion:?} landscape {land}");
            let port = moved(Direction::Auto, (900, 1600));
            assert!(port.y.abs() > 10.0 * port.x.abs(), "{motion:?} portrait {port}");
            // Rising diagonal: right and up together, the same way for both motions.
            let up = moved(Direction::DiagonalUp, (1, 1));
            let down = moved(Direction::DiagonalDown, (1, 1));
            assert!(up.x * -up.y > 0.0, "{motion:?} rising {up}");
            assert!(down.x * down.y > 0.0, "{motion:?} falling {down}");
        }
        let side = cam.animated(Motion::SideToSide, quarter, 1.0, 0.0).position() - start;
        let swing = cam.animated(Motion::Orbit, quarter, 1.0, 0.0).position() - start;
        assert!(side.x * swing.x > 0.0, "side {side} swing {swing}");
    }

    #[test]
    fn poses_carry_over_to_other_depths() {
        let mut a = OrbitCamera::new(2.0, None);
        a.orbit(0.1, -0.05);
        a.pan(0.02, 0.03);
        a.dolly(0.2);
        let pose = a.pose(1.3);
        let b = OrbitCamera::new(5.0, None).with_pose(&pose);
        // Same angles; positions scale with the depth.
        assert!((b.yaw - a.yaw).abs() < 1e-6 && (b.pitch - a.pitch).abs() < 1e-6);
        assert!((b.position() / 5.0 - a.position() / 2.0).length() < 1e-5);
        assert_eq!(b.pose(1.3), OrbitCamera::new(5.0, None).with_pose(&pose).pose(1.3));
        assert!(OrbitCamera::new(3.0, None).pose(1.0).is_rest());
    }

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
