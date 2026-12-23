//! Native ARM64 Android host for LightCraft (Galaxy Tab S8: Snapdragon 8 Gen 1, Adreno 730 Vulkan,
//! 120 Hz, S Pen, Book Cover Keyboard & Samsung DeX).

#[cfg(target_os = "android")]
mod android_app {
    use std::path::{Path, PathBuf};
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use android_activity::AndroidApp;
    use lightcraft_engine::Session;
    use lightcraft_ui_egui::state::{RightPanel, UiState, ViewMode, Zoom};
    use lightcraft_ui_egui::{LightcraftApp, Services};
    use serde_json::json;

    struct StderrLogger;
    impl log::Log for StderrLogger {
        fn enabled(&self, meta: &log::Metadata<'_>) -> bool {
            meta.level() <= log::Level::Info
        }
        fn log(&self, record: &log::Record<'_>) {
            if self.enabled(record.metadata()) {
                eprintln!("[lightcraft][{}] {}", record.level(), record.args());
            }
        }
        fn flush(&self) {}
    }

    static LOGGER: StderrLogger = StderrLogger;

    #[derive(Clone, Copy, Debug, Default)]
    struct ViewportLock {
        lock_zoom: bool,
        locked_zoom: Option<Zoom>,
        lock_view: bool,
        locked_pan: Option<(f32, f32)>,
    }

    impl ViewportLock {
        fn blocks_zoom(&self) -> bool {
            self.lock_zoom || self.lock_view
        }

        fn enforce(&mut self, ui: &mut UiState) {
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

        fn toggle_zoom(&mut self, current_zoom: Zoom) {
            if self.lock_view {
                self.lock_view = false;
                self.locked_pan = None;
            }
            self.lock_zoom = !self.lock_zoom;
            self.locked_zoom = self.lock_zoom.then_some(current_zoom);
        }

        fn toggle_view(&mut self, current_zoom: Zoom, current_pan: (f32, f32)) {
            self.lock_view = !self.lock_view;
            if self.lock_view {
                self.lock_zoom = true;
                self.locked_zoom = Some(current_zoom);
                self.locked_pan = Some(current_pan);
            } else {
                self.locked_pan = None;
            }
        }
    }

    /// Separates horizontal slider drags from vertical panel scrolls on Android touchscreens.
    #[derive(Clone, Copy, Debug, Default)]
    struct RightPanelTouchFilter {
        origin: Option<(f32, f32)>,
        mode: TouchPanelMode,
    }

    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    enum TouchPanelMode {
        #[default]
        Idle,
        Pending,
        Slider,
        VerticalScroll,
    }

    impl RightPanelTouchFilter {
        fn filter(&mut self, raw: &mut egui::RawInput, right_left: Option<f32>, slider_active: bool) {
            raw.events.retain(|ev| match ev {
                egui::Event::Touch { phase, pos, .. } => {
                    let p = match phase {
                        egui::TouchPhase::Start => 0,
                        egui::TouchPhase::Move => 1,
                        egui::TouchPhase::End | egui::TouchPhase::Cancel => 2,
                    };
                    self.should_keep(p, pos.x, pos.y, right_left, slider_active)
                }
                _ => true,
            });
        }

        fn should_keep(&mut self, phase: u8, x: f32, y: f32, right_left: Option<f32>, slider_active: bool) -> bool {
            if phase == 2 {
                self.origin = None;
                self.mode = TouchPanelMode::Idle;
                return true;
            }
            let in_right = right_left.is_some_and(|left| x >= left);
            if phase == 0 {
                if slider_active {
                    self.origin = Some((x, y));
                    self.mode = TouchPanelMode::Slider;
                    return false;
                }
                if in_right {
                    self.origin = Some((x, y));
                    self.mode = TouchPanelMode::Pending;
                    return true;
                }
                self.origin = None;
                self.mode = TouchPanelMode::Idle;
                return true;
            }
            if slider_active || self.mode == TouchPanelMode::Slider {
                self.mode = TouchPanelMode::Slider;
                return false;
            }
            if self.mode == TouchPanelMode::Pending
                && let Some((x0, y0)) = self.origin
            {
                let dx = (x - x0).abs();
                let dy = (y - y0).abs();
                if dx >= 4.0 && dx >= dy {
                    self.mode = TouchPanelMode::Slider;
                    return false;
                }
                if dy >= 12.0 && dy > dx * 1.35 {
                    self.mode = TouchPanelMode::VerticalScroll;
                    return true;
                }
                return false;
            }
            true
        }
    }

    struct AndroidHost {
        app: LightcraftApp,
        data_root: PathBuf,
        inbox_dir: PathBuf,
        docs_dir: PathBuf,
        ui_prefs_path: PathBuf,
        last_inbox_poll: Instant,
        last_prefs_save: Instant,
        saved_ui_json: Vec<u8>,
        viewport_lock: ViewportLock,
        touch_filter: RightPanelTouchFilter,
        ui_scale: f32,
        show_perf: bool,
    }

    impl AndroidHost {
        fn new(cc: &eframe::CreationContext<'_>, data_root: PathBuf) -> Result<Self, String> {
            let library_dir = data_root.join("Library");
            let docs_dir = data_root.join("Documents");
            let exports_dir = data_root.join("Exports");
            let inbox_dir = data_root.join("Inbox");
            for d in [&library_dir, &docs_dir, &exports_dir, &inbox_dir] {
                let _ = std::fs::create_dir_all(d);
            }
            let ui_prefs_path = data_root.join("ui.json");

            let mut session = Session::new();
            match session.open_library(&library_dir, false) {
                Ok(_) => {
                    let purged = lightcraft_engine::demo::purge(&mut session);
                    if purged > 0 {
                        log::info!("lightcraft-android: removed {purged} demo photos");
                    }
                }
                Err(e) => {
                    log::error!("opening library at {}: {e}", library_dir.display());
                }
            }

            let trigger_open = data_root.join(".pick_open");
            let exports_for_write = exports_dir.clone();
            let exports_for_shared = exports_dir.clone();
            let docs_str = docs_dir.to_string_lossy().into_owned();
            let exports_str = exports_dir.to_string_lossy().into_owned();

            let mut services = Services {
                local_places: Some(vec![
                    ("Documents".into(), docs_str),
                    ("Exports".into(), exports_str),
                    ("DCIM Camera".into(), "/sdcard/DCIM/Camera".into()),
                ]),
                pick_files: Some(Box::new(move || {
                    let _ = std::fs::write(&trigger_open, b"image/*,*/*");
                    Vec::new()
                })),
                write: Some(Box::new(move |path: &str, bytes: &[u8]| write_export(&exports_for_write, path, bytes))),
                write_shared: Some(Arc::new(move |path: &str, bytes: &[u8]| write_export(&exports_for_shared, path, bytes))),
                png: Some(Box::new(|img: &lightcraft_raster::Rgba8| {
                    lightcraft_codecs::encode_png(&lightcraft_codecs::EncodeImage::rgba8(img), &lightcraft_codecs::EncodeMeta::default())
                        .unwrap_or_default()
                })),
                ..Services::default()
            };
            services.system_theme = None;

            let mut app = LightcraftApp::new(session, services);
            app.try_install_framework(&cc.egui_ctx)?;
            cc.egui_ctx.all_styles_mut(|s| s.animation_time = 0.14);

            let saved_ui_json = std::fs::read(&ui_prefs_path).unwrap_or_default();
            if !saved_ui_json.is_empty()
                && let Ok(mut val) = serde_json::from_slice::<serde_json::Value>(&saved_ui_json)
            {
                if let Some(fields) = val.as_object_mut() {
                    lightcraft_ui_egui::docking::drop_outdated(fields);
                    lightcraft_ui_egui::startup::migrate_legacy_seen_version(fields);
                }
                if let Ok(ui) = serde_json::from_value::<UiState>(val) {
                    app.ui = ui;
                }
            }
            app.ui = app.ui.sanitized();
            app.ui.settings.check_for_updates_at_start = false;

            let ui_scale = 0.95_f32;
            cc.egui_ctx.set_zoom_factor(ui_scale);

            Ok(Self {
                app,
                data_root,
                inbox_dir,
                docs_dir,
                ui_prefs_path,
                last_inbox_poll: Instant::now() - Duration::from_secs(2),
                last_prefs_save: Instant::now(),
                saved_ui_json,
                viewport_lock: ViewportLock::default(),
                touch_filter: RightPanelTouchFilter::default(),
                ui_scale,
                show_perf: false,
            })
        }

        fn poll_inbox(&mut self, ctx: &egui::Context) {
            if self.last_inbox_poll.elapsed() < Duration::from_millis(450) {
                return;
            }
            self.last_inbox_poll = Instant::now();
            let Ok(entries) = std::fs::read_dir(&self.inbox_dir) else { return };
            let mut imported = Vec::new();
            for entry in entries.flatten() {
                let src = entry.path();
                if !src.is_file() {
                    continue;
                }
                let Some(name) = src.file_name().map(|n| n.to_string_lossy().into_owned()) else { continue };
                if name.starts_with('.') || name.ends_with(".tmp") {
                    continue;
                }
                let dest = unique_dest(&self.docs_dir, &name);
                if std::fs::rename(&src, &dest).or_else(|_| std::fs::copy(&src, &dest).and_then(|_| std::fs::remove_file(&src))).is_ok() {
                    imported.push(dest.to_string_lossy().into_owned());
                }
            }
            if !imported.is_empty() {
                match self.app.run("library.import", json!({"paths": imported})) {
                    Ok(report) => {
                        if let Some(msg) = lightcraft_ui_egui::i18n::dropped_photos_outcome(&report) {
                            self.app.toast(ctx, msg);
                        }
                    }
                    Err(e) => self.app.toast(ctx, format!("Import failed: {e}")),
                }
            }
        }

        fn save_ui_if_needed(&mut self) {
            if self.app.session.interaction.is_some() || self.app.ui.dragging_control.is_some() {
                return;
            }
            if self.last_prefs_save.elapsed() < Duration::from_secs(3) {
                return;
            }
            self.last_prefs_save = Instant::now();
            self.app.session.save_view();
            if let Ok(bytes) = serde_json::to_vec_pretty(&self.app.ui)
                && bytes != self.saved_ui_json
            {
                if std::fs::write(&self.ui_prefs_path, &bytes).is_ok() {
                    self.saved_ui_json = bytes;
                }
            }
        }

        fn draw_tablet_bar(&mut self, ctx: &egui::Context) {
            let active_fill = egui::Color32::from_rgb(38, 92, 168);
            let idle_fill = egui::Color32::from_rgba_unmultiplied(28, 31, 38, 225);
            let text_col = egui::Color32::from_rgb(235, 240, 248);
            let in_loupe = matches!(self.app.ui.view, ViewMode::Detail | ViewMode::Compare | ViewMode::Reference);

            egui::Area::new(egui::Id::unique("lightcraft_android_bar"))
                .anchor(egui::Align2::LEFT_BOTTOM, egui::vec2(10.0, -34.0))
                .order(egui::Order::Foreground)
                .show(ctx, |ui| {
                    egui::Frame::NONE
                        .fill(egui::Color32::from_rgba_unmultiplied(16, 18, 22, 220))
                        .corner_radius(egui::CornerRadius::same(8))
                        .inner_margin(egui::Margin::same(4))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 4.0;
                                if ui.add(egui::Button::new(egui::RichText::new("Import").size(11.5).color(text_col)).fill(idle_fill)).clicked() {
                                    let _ = std::fs::write(self.data_root.join(".pick_open"), b"image/*,*/*");
                                }
                                if in_loupe || self.viewport_lock.blocks_zoom() {
                                    let zl = if self.viewport_lock.blocks_zoom() { "Lock Zoom" } else { "Zoom" };
                                    if ui
                                        .add(
                                            egui::Button::new(egui::RichText::new(zl).size(11.5).color(text_col))
                                                .fill(if self.viewport_lock.blocks_zoom() { active_fill } else { idle_fill }),
                                        )
                                        .clicked()
                                    {
                                        self.viewport_lock.toggle_zoom(self.app.ui.zoom);
                                    }
                                    let vl = if self.viewport_lock.lock_view { "Lock Frame" } else { "Frame" };
                                    if ui
                                        .add(
                                            egui::Button::new(egui::RichText::new(vl).size(11.5).color(text_col))
                                                .fill(if self.viewport_lock.lock_view { active_fill } else { idle_fill }),
                                        )
                                        .clicked()
                                    {
                                        self.viewport_lock.toggle_view(self.app.ui.zoom, self.app.ui.pan);
                                    }
                                }
                                if ui.add(egui::Button::new(egui::RichText::new("UI-").size(11.0).color(text_col)).fill(idle_fill)).clicked() {
                                    self.ui_scale = (self.ui_scale - 0.05).clamp(0.75, 1.5);
                                    ctx.set_zoom_factor(self.ui_scale);
                                }
                                if ui.add(egui::Button::new(egui::RichText::new("UI+").size(11.0).color(text_col)).fill(idle_fill)).clicked() {
                                    self.ui_scale = (self.ui_scale + 0.05).clamp(0.75, 1.5);
                                    ctx.set_zoom_factor(self.ui_scale);
                                }
                                if ui
                                    .add(
                                        egui::Button::new(egui::RichText::new("FPS").size(11.0).color(text_col))
                                            .fill(if self.show_perf { active_fill } else { idle_fill }),
                                    )
                                    .clicked()
                                {
                                    self.show_perf = !self.show_perf;
                                }
                            });
                        });
                });

            if self.show_perf {
                let p = self.app.perf;
                let text = format!(
                    "ARM64 Vulkan · {:.0} fps · {:.1} ms (ui {:.1}) · scale {:.0}%",
                    p.fps,
                    p.host_frame_ms.unwrap_or(p.update_ms),
                    p.frame_ms,
                    self.ui_scale * 100.0
                );
                egui::Area::new(egui::Id::unique("lightcraft_android_perf"))
                    .anchor(egui::Align2::LEFT_TOP, egui::vec2(10.0, 36.0))
                    .order(egui::Order::Foreground)
                    .interactable(false)
                    .show(ctx, |ui| {
                        egui::Frame::NONE
                            .fill(egui::Color32::from_rgba_unmultiplied(12, 14, 18, 215))
                            .corner_radius(egui::CornerRadius::same(6))
                            .inner_margin(egui::Margin::symmetric(8, 4))
                            .show(ui, |ui| {
                                ui.label(egui::RichText::new(text).monospace().size(11.0).color(egui::Color32::from_rgb(130, 235, 165)));
                            });
                    });
            }
        }
    }

    impl eframe::App for AndroidHost {
        fn logic(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
            self.poll_inbox(ctx);
            self.app.logic(ctx);
            self.save_ui_if_needed();
        }

        fn raw_input_hook(&mut self, ctx: &egui::Context, raw: &mut egui::RawInput) {
            if self.viewport_lock.blocks_zoom() {
                raw.events.retain(|ev| match ev {
                    egui::Event::Zoom(_) => false,
                    egui::Event::MouseWheel { modifiers, .. } if modifiers.ctrl || modifiers.command || modifiers.mac_cmd => false,
                    _ => true,
                });
            }
            let right_left = (self.app.ui.right != RightPanel::None)
                .then(|| raw.screen_rect.map(|r| r.right() - self.app.ui.right_width.max(260.0) - 44.0))
                .flatten();
            let slider_active = self.app.session.interaction.is_some() || self.app.ui.dragging_control.is_some();
            self.touch_filter.filter(raw, right_left, slider_active);
            self.app.raw_input_hook(ctx, raw);
        }

        fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
            let ctx = ui.ctx().clone();
            self.viewport_lock.enforce(&mut self.app.ui);
            self.app.ui(ui);
            self.viewport_lock.enforce(&mut self.app.ui);
            self.draw_tablet_bar(&ctx);
        }
    }

    fn write_export(exports_dir: &Path, path: &str, bytes: &[u8]) -> Result<(), String> {
        let p = Path::new(path);
        let target = if p.is_absolute() && p.parent().is_some_and(|par| par.exists()) {
            p.to_path_buf()
        } else {
            let name = p.file_name().map(|n| n.to_string_lossy().into_owned()).filter(|s| !s.is_empty()).unwrap_or_else(|| "export.jpg".into());
            unique_dest(exports_dir, &name)
        };
        if let Some(parent) = target.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        std::fs::write(&target, bytes).map_err(|e| format!("write {}: {e}", target.display()))
    }

    fn unique_dest(dir: &Path, name: &str) -> PathBuf {
        let clean = Path::new(name).file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| "file.bin".into());
        let candidate = dir.join(&clean);
        if !candidate.exists() {
            return candidate;
        }
        let stem = Path::new(&clean).file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "file".into());
        let ext = Path::new(&clean).extension().map(|e| format!(".{}", e.to_string_lossy())).unwrap_or_default();
        for i in 1..10_000 {
            let next = dir.join(format!("{stem}_{i}{ext}"));
            if !next.exists() {
                return next;
            }
        }
        dir.join(clean)
    }

    pub fn run(app: AndroidApp) {
        let _ = log::set_logger(&LOGGER);
        log::set_max_level(log::LevelFilter::Info);

        let data_root = app
            .external_data_path()
            .or_else(|| app.internal_data_path())
            .unwrap_or_else(|| PathBuf::from("/data/local/tmp/lightcraft"));

        let mut options = eframe::NativeOptions {
            android_app: Some(app),
            renderer: eframe::Renderer::Wgpu,
            hardware_acceleration: eframe::HardwareAcceleration::Required,
            vsync: true,
            ..Default::default()
        };
        if let eframe::egui_wgpu::WgpuSetup::CreateNew(create) = &mut options.wgpu_options.wgpu_setup {
            create.power_preference = eframe::wgpu::PowerPreference::HighPerformance;
            create.instance_descriptor.backends = eframe::wgpu::Backends::VULKAN | eframe::wgpu::Backends::GL;
        }

        if let Err(e) = eframe::run_native(
            "LightCraft",
            options,
            Box::new(move |cc| Ok(Box::new(AndroidHost::new(cc, data_root)?))),
        ) {
            log::error!("lightcraft-android terminated with error: {e}");
        }
    }
}

#[cfg(target_os = "android")]
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub extern "C" fn android_main(app: android_activity::AndroidApp) {
    android_app::run(app);
}
