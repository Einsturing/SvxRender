use crate::camera::OrbitCamera;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::keyboard::{Key, KeyCode, PhysicalKey};

#[derive(Debug, Clone, Copy, Default)]
pub struct InputOutcome {
    pub camera_changed: bool,
    pub exit_requested: bool,
    pub screenshot_requested: bool,
}

#[derive(Debug, Default)]
pub struct InputController {
    mouse_left_down: bool,
    mouse_middle_down: bool,
    shift_down: bool,
    last_cursor_position: Option<(f64, f64)>,
}

impl InputController {
    pub fn process_window_event(
        &mut self,
        event: &WindowEvent,
        camera: &mut OrbitCamera,
    ) -> InputOutcome {
        let mut outcome = InputOutcome::default();

        match event {
            WindowEvent::MouseInput { state, button, .. } => {
                let down = *state == ElementState::Pressed;
                match button {
                    MouseButton::Left => self.mouse_left_down = down,
                    MouseButton::Middle => self.mouse_middle_down = down,
                    _ => {}
                }
                if !down {
                    self.last_cursor_position = None;
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                if let Some((last_x, last_y)) = self.last_cursor_position {
                    let delta_x = position.x - last_x;
                    let delta_y = position.y - last_y;
                    if self.mouse_middle_down || (self.mouse_left_down && self.shift_down) {
                        camera.pan(delta_x as f32, delta_y as f32);
                        outcome.camera_changed = true;
                    } else if self.mouse_left_down {
                        camera.orbit(delta_x as f32, delta_y as f32);
                        outcome.camera_changed = true;
                    }
                }
                self.last_cursor_position = Some((position.x, position.y));
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let wheel = match delta {
                    MouseScrollDelta::LineDelta(_, y) => *y,
                    MouseScrollDelta::PixelDelta(pos) => pos.y as f32 * 0.02,
                };
                camera.zoom(wheel);
                outcome.camera_changed = true;
            }
            WindowEvent::KeyboardInput { event, .. } => {
                let pressed = event.state == ElementState::Pressed;
                if pressed {
                    if let Key::Character(ch) = event.logical_key.as_ref() {
                        if ch.eq_ignore_ascii_case("p") {
                            outcome.screenshot_requested = true;
                        }
                    }
                }
                if let PhysicalKey::Code(key_code) = event.physical_key {
                    match key_code {
                        KeyCode::ShiftLeft | KeyCode::ShiftRight => {
                            self.shift_down = pressed;
                        }
                        KeyCode::KeyR if pressed => {
                            camera.reset();
                            outcome.camera_changed = true;
                        }
                        KeyCode::F12 | KeyCode::KeyP if pressed => {
                            outcome.screenshot_requested = true;
                        }
                        KeyCode::Escape if pressed => {
                            outcome.exit_requested = true;
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }

        outcome
    }
}
