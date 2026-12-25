//! Viewport lock controls for tablet styluses (Galaxy Tab S8 S Pen & iPad Apple Pencil):
//! - Lock zoom (`?lock-zoom`) to prevent accidental pinch/scroll zoom while brushing masks or retouching.
//! - Lock full frame (`?lock-view`) to freeze both zoom and pan like clamping a loupe board.

use lightcraft_ui_egui::state::{UiState, ViewMode, Zoom};

#[derive(Clone, Copy, Debug, Default)]
pub struct ViewportLock {
    pub lock_zoom: bool,
    pub locked_zoom: Option<Zoom>,
    pub lock_view: bool,
    pub locked_pan: Option<(f32, f32)>,
}

impl ViewportLock {
    /// Parses initial lock flags from URL query (`?lock-zoom`, `?lock-view`).
    pub fn from_query(query: &str) -> Self {
        let mut lock = Self::default();
        for kv in query.trim_start_matches('?').split('&') {
            if kv == "lock-zoom" || kv == "lock-zoom=1" {
                lock.lock_zoom = true;
            } else if kv == "lock-view" || kv == "lock-view=1" {
                lock.lock_view = true;
            }
        }
        lock
    }

    /// True if either zoom lock or full view lock is active.
    pub fn blocks_zoom(&self) -> bool {
        self.lock_zoom || self.lock_view
    }

    /// True when the active view mode has a zoomable/pannable photo loupe.
    pub fn is_loupe_view(mode: ViewMode) -> bool {
        matches!(mode, ViewMode::Detail | ViewMode::Compare | ViewMode::Reference)
    }

    /// Enforces active locks onto `UiState`'s loupe `zoom` and `pan`.
    pub fn enforce(&mut self, ui: &mut UiState) {
        if self.lock_view {
            let zoom = *self.locked_zoom.get_or_insert(ui.zoom);
            let pan = *self.locked_pan.get_or_insert(ui.pan);
            ui.zoom = zoom;
            ui.pan = pan;
            return;
        }
        self.locked_pan = None;
        if self.lock_zoom {
            let zoom = *self.locked_zoom.get_or_insert(ui.zoom);
            ui.zoom = zoom;
        } else {
            self.locked_zoom = None;
        }
    }

    /// Toggle zoom-only lock (releases full view lock if active).
    pub fn toggle_zoom(&mut self, current_zoom: Zoom) {
        if self.lock_view {
            self.lock_view = false;
            self.locked_pan = None;
        }
        self.lock_zoom = !self.lock_zoom;
        self.locked_zoom = self.lock_zoom.then_some(current_zoom);
    }

    /// Toggle full frame lock (zoom + pan).
    pub fn toggle_view(&mut self, current_zoom: Zoom, current_pan: (f32, f32)) {
        self.lock_view = !self.lock_view;
        if self.lock_view {
            self.lock_zoom = true;
            self.locked_zoom = Some(current_zoom);
            self.locked_pan = Some(current_pan);
        } else {
            self.locked_pan = None;
        }
    }

    #[cfg(target_arch = "wasm32")]
    pub fn draw_bar(&mut self, ctx: &egui::Context, view: ViewMode, current_zoom: Zoom, current_pan: (f32, f32)) {
        if !Self::is_loupe_view(view) && !self.blocks_zoom() {
            return;
        }
        let active_fill = egui::Color32::from_rgb(38, 92, 168);
        let idle_fill = egui::Color32::from_rgba_unmultiplied(32, 35, 42, 225);
        let text_col = egui::Color32::from_rgb(235, 240, 248);

        egui::Area::new(egui::Id::unique("lightcraft_viewport_lock_bar"))
            .anchor(egui::Align2::CENTER_BOTTOM, egui::vec2(0.0, -34.0))
            .order(egui::Order::Foreground)
            .show(ctx, |ui| {
                egui::Frame::NONE
                    .fill(egui::Color32::from_rgba_unmultiplied(18, 20, 24, 215))
                    .corner_radius(egui::CornerRadius::same(8))
                    .inner_margin(egui::Margin::same(4))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 4.0;
                            let zoom_label = if self.blocks_zoom() { "● Zoom" } else { "Zoom" };
                            let zoom_btn = egui::Button::new(egui::RichText::new(zoom_label).size(11.5).color(text_col))
                                .fill(if self.blocks_zoom() { active_fill } else { idle_fill });
                            if ui.add(zoom_btn).clicked() {
                                self.toggle_zoom(current_zoom);
                            }

                            let view_label = if self.lock_view { "● Khung" } else { "Khung" };
                            let view_btn = egui::Button::new(egui::RichText::new(view_label).size(11.5).color(text_col))
                                .fill(if self.lock_view { active_fill } else { idle_fill });
                            if ui.add(view_btn).clicked() {
                                self.toggle_view(current_zoom, current_pan);
                            }
                        });
                    });
            });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_lock_query_flags() {
        let l = ViewportLock::from_query("?scale=0.95&lock-zoom");
        assert!(l.lock_zoom);
        assert!(!l.lock_view);
        assert!(l.blocks_zoom());

        let v = ViewportLock::from_query("?lock-view=1");
        assert!(v.lock_view);
        assert!(v.blocks_zoom());
    }

    #[test]
    fn enforces_zoom_and_full_view_locks() {
        let mut ui = UiState::default();
        ui.zoom = Zoom::Percent(200.0);
        ui.pan = (0.25, -0.1);

        let mut lock = ViewportLock::from_query("?lock-zoom");
        lock.enforce(&mut ui);
        assert_eq!(ui.zoom, Zoom::Percent(200.0));

        // Accidental pinch zoom is reverted; pan stays free.
        ui.zoom = Zoom::Percent(400.0);
        ui.pan = (0.5, 0.2);
        lock.enforce(&mut ui);
        assert_eq!(ui.zoom, Zoom::Percent(200.0));
        assert_eq!(ui.pan, (0.5, 0.2));

        // Full view lock freezes both zoom and pan.
        lock.toggle_view(ui.zoom, ui.pan);
        ui.zoom = Zoom::Fit;
        ui.pan = (-0.9, 0.9);
        lock.enforce(&mut ui);
        assert_eq!(ui.zoom, Zoom::Percent(200.0));
        assert_eq!(ui.pan, (0.5, 0.2));
    }
}
