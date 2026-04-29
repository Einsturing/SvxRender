use glam::{Mat4, Vec3};

#[derive(Debug, Clone)]
pub struct OrbitCamera {
    target: Vec3,
    distance: f32,
    yaw: f32,
    pitch: f32,
    fov_y_radians: f32,
    near: f32,
    far: f32,
    initial_target: Vec3,
    initial_distance: f32,
    initial_yaw: f32,
    initial_pitch: f32,
}

impl OrbitCamera {
    pub fn new(target: Vec3, distance: f32) -> Self {
        Self {
            target,
            distance: distance.max(0.1),
            yaw: -0.8,
            pitch: 0.55,
            fov_y_radians: 45.0_f32.to_radians(),
            near: 0.01,
            far: 10_000.0,
            initial_target: target,
            initial_distance: distance.max(0.1),
            initial_yaw: -0.8,
            initial_pitch: 0.55,
        }
    }

    pub fn set_clip_planes(&mut self, near: f32, far: f32) {
        self.near = near.max(0.0001);
        self.far = far.max(self.near + 1.0);
    }

    pub fn set_target(&mut self, target: Vec3) {
        self.target = target;
    }

    pub fn set_distance(&mut self, distance: f32) {
        self.distance = distance.clamp(0.05, 100_000.0);
    }

    pub fn set_yaw_pitch_radians(&mut self, yaw: f32, pitch: f32) {
        self.yaw = yaw;
        self.pitch = pitch.clamp(-1.5, 1.5);
    }

    pub fn set_yaw_pitch_degrees(&mut self, yaw_deg: f32, pitch_deg: f32) {
        self.set_yaw_pitch_radians(yaw_deg.to_radians(), pitch_deg.to_radians());
    }

    pub fn set_fov_degrees(&mut self, fov_deg: f32) {
        self.fov_y_radians = fov_deg.clamp(10.0, 120.0).to_radians();
    }

    pub fn set_pose_from_eye_yaw_pitch_degrees(
        &mut self,
        eye: Vec3,
        yaw_deg: f32,
        pitch_deg: f32,
        distance: f32,
    ) {
        self.set_distance(distance);
        self.set_yaw_pitch_degrees(yaw_deg, pitch_deg);
        self.target = eye + self.forward_direction() * self.distance;
    }

    pub fn commit_current_as_initial(&mut self) {
        self.initial_target = self.target;
        self.initial_distance = self.distance;
        self.initial_yaw = self.yaw;
        self.initial_pitch = self.pitch;
    }

    pub fn orbit(&mut self, delta_x: f32, delta_y: f32) {
        let sensitivity = 0.0075;
        self.yaw += delta_x * sensitivity;
        self.pitch += delta_y * sensitivity;
        self.pitch = self.pitch.clamp(-1.5, 1.5);
    }

    pub fn zoom(&mut self, wheel_delta: f32) {
        let factor = (1.0 - wheel_delta * 0.12).clamp(0.1, 10.0);
        self.distance = (self.distance * factor).clamp(0.05, 100_000.0);
    }

    pub fn pan(&mut self, delta_x: f32, delta_y: f32) {
        let eye = self.eye_position();
        let forward = (self.target - eye).normalize_or_zero();
        let right = forward.cross(Vec3::Y).normalize_or_zero();
        let up = right.cross(forward).normalize_or_zero();
        let sensitivity = self.distance.max(1.0) * 0.0018;
        self.target += (-right * delta_x + up * delta_y) * sensitivity;
    }

    pub fn reset(&mut self) {
        self.target = self.initial_target;
        self.distance = self.initial_distance;
        self.yaw = self.initial_yaw;
        self.pitch = self.initial_pitch;
    }

    pub fn view_proj(&self, aspect_ratio: f32) -> Mat4 {
        let eye = self.eye_position();
        let view = Mat4::look_at_rh(eye, self.target, Vec3::Y);
        let proj = Mat4::perspective_rh(
            self.fov_y_radians,
            aspect_ratio.max(0.0001),
            self.near,
            self.far,
        );
        proj * view
    }

    pub fn eye_position(&self) -> Vec3 {
        self.target - self.forward_direction() * self.distance
    }

    pub fn forward_direction(&self) -> Vec3 {
        let (sin_yaw, cos_yaw) = self.yaw.sin_cos();
        let (sin_pitch, cos_pitch) = self.pitch.sin_cos();
        Vec3::new(cos_pitch * cos_yaw, sin_pitch, cos_pitch * sin_yaw).normalize()
    }

    pub fn target(&self) -> Vec3 {
        self.target
    }

    pub fn distance(&self) -> f32 {
        self.distance
    }

    pub fn yaw_degrees(&self) -> f32 {
        self.yaw.to_degrees()
    }

    pub fn pitch_degrees(&self) -> f32 {
        self.pitch.to_degrees()
    }

    pub fn fov_degrees(&self) -> f32 {
        self.fov_y_radians.to_degrees()
    }
}
