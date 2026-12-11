//! An orbit camera in the photo's camera frame (OpenCV axes: x right, y down, z forward).
//! At rest it sits where the photo was taken, looking at a point `distance` ahead.

use glam::{Mat3, Mat4, Vec3};

#[derive(Clone, Copy, Debug)]
pub struct OrbitCamera {
    pub target: Vec3,
    pub distance: f32,
    pub yaw: f32,
    pub pitch: f32,
    rest_distance: f32,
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
    pub fn new(focus_depth: f32) -> Self {
        OrbitCamera { target: Vec3::new(0.0, 0.0, focus_depth), distance: focus_depth, yaw: 0.0, pitch: 0.0, rest_distance: focus_depth }
    }

    pub fn reset(&mut self) {
        *self = OrbitCamera::new(self.rest_distance);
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
        self.pitch = (self.pitch + dy).clamp(-1.4, 1.4);
    }

    /// Pan by a fraction of the view (screen axes).
    pub fn pan(&mut self, dx: f32, dy: f32) {
        let r = self.rotation();
        self.target += (r * Vec3::X * dx + r * Vec3::Y * dy) * self.distance;
    }

    /// Moves toward the target (positive) or away.
    pub fn dolly(&mut self, amount: f32) {
        self.distance = (self.distance * (-amount).exp()).clamp(self.rest_distance * 0.05, self.rest_distance * 20.0);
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
