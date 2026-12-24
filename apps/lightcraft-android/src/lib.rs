//! Native ARM64 Android host for LightCraft (Galaxy Tab S8: Snapdragon 8 Gen 1, Adreno 730 Vulkan,
//! 120 Hz, S Pen, Book Cover Keyboard & Samsung DeX).
//!
//! Performance architecture:
//! - Shares the window's Adreno 730 Vulkan device with `lightcraft_engine::gpu` on a background
//!   thread (`lc-gpu-window`) and renders drafts zero-copy straight from GPU textures
//!   (`WindowTextures` / `ScreenTextures`), eliminating per-frame GPU->CPU->GPU readbacks and
//!   UI-thread kernel compilation freezes.
//! - Stores catalog (`Library/`), imported working copies (`Documents/`), and `ui.json` on fast
//!   internal UFS 3.1 flash (`internal_data_path`) rather than Android's slow FUSE emulated
//!   storage (`/sdcard/Android/data/`), keeping only `Exports/` on external storage for easy user
//!   access.
//! - Watches `Inbox/` on a dedicated background thread (`lc-inbox-watch`), atomically moves files
//!   to `Documents/`, wakes egui immediately via `ctx.request_repaint()`, and imports through
//!   `lightcraft_ui_egui::import::start_paths` (background worker thread, zero UI-thread stalls).
//! - Persists `ui.json` off the UI thread (`lc-prefs-writer`) only when idle and dirty.

#[cfg(target_os = "android")]
mod android_app {
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, mpsc};
    use std::time::{Duration, Instant};

    use android_activity::AndroidApp;
    use lightcraft_engine::Session;
    use lightcraft_ui_egui::state::{RightPanel, UiState, ViewMode, Zoom};
    use lightcraft_ui_egui::{LightcraftApp, Services};

    /// 768 MiB process memory budget on Galaxy Tab S8 (8/12 GB RAM): generous caches and 96 MiB
    /// GPU buffer pool while staying comfortably below Android's LMK kill threshold.
    const ANDROID_MEMORY_BUDGET: usize = 768 << 20;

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

    /// Draws GPU-resident develop renders straight from the shared Vulkan device without CPU
    /// readback (identical to LightCraft Desktop's zero-copy `WindowTextures`).
    struct WindowTextures {
        device: eframe::wgpu::Device,
        queue: eframe::wgpu::Queue,
        renderer: Arc<egui::mutex::RwLock<eframe::egui_wgpu::Renderer>>,
    }

    fn view_sampler(options: egui::TextureOptions) -> eframe::wgpu::SamplerDescriptor<'static> {
        let filter = |f: egui::TextureFilter| match f {
            egui::TextureFilter::Nearest => eframe::wgpu::FilterMode::Nearest,
            egui::TextureFilter::Linear => eframe::wgpu::FilterMode::Linear,
        };
        eframe::wgpu::SamplerDescriptor {
            label: Some("lightcraft android view"),
            mag_filter: filter(options.magnification),
            min_filter: filter(options.minification),
            ..Default::default()
        }
    }

    impl lightcraft_ui_egui::render::ScreenTextures for WindowTextures {
        fn show(
            &mut self,
            frame: &lightcraft_engine::media::ScreenFrame,
            id: Option<egui::TextureId>,
            options: egui::TextureOptions,
        ) -> Option<egui::TextureId> {
            let view = frame.texture.create_view(&Default::default());
            let mut r = self.renderer.write();
            let sampler = view_sampler(options);
            Some(match id {
                Some(id) => {
                    r.update_egui_texture_from_wgpu_texture_with_sampler_options(&self.device, &view, sampler, id);
                    id
                }
                None => r.register_native_texture_with_sampler_options(&self.device, &view, sampler),
            })
        }

        fn free(&mut self, id: egui::TextureId) {
            self.renderer.write().free_texture(&id);
        }

        fn read(&self, frame: &lightcraft_engine::media::ScreenFrame) -> Option<egui::ColorImage> {
            match lightcraft_engine::gpu::read_texture(&self.device, &self.queue, &frame.texture, frame.width, frame.height) {
                Ok(img) => Some(egui::ColorImage::from_rgba_unmultiplied([img.width, img.height], img.data.as_flattened())),
                Err(e) => {
                    log::warn!("gpu: screen frame readback failed: {e}");
                    None
                }
            }
        }
    }

    /// Adopts the window's Vulkan device off the UI thread so the 53 compute kernels compile in
    /// the background instead of freezing the UI on first photo import.
    fn adopt_window_device(rs: &eframe::egui_wgpu::RenderState, ctx: &egui::Context) -> WindowTextures {
        let (device, queue, info) = (rs.device.clone(), rs.queue.clone(), rs.adapter.get_info());
        let ctx = ctx.clone();
        lightcraft_engine::gpu::set_window_device_pending(true);
        let spawned = std::thread::Builder::new().name("lc-gpu-window".into()).spawn(move || {
            match lightcraft_engine::gpu::adopt_window_device(device, queue, info) {
                Ok(()) => log::info!("gpu: rendering zero-copy on window Vulkan device"),
                Err(e) => log::warn!("gpu: falling back to readback device: {e}"),
            }
            ctx.request_repaint();
        });
        if let Err(e) = spawned {
            log::warn!("gpu: could not spawn lc-gpu-window: {e}");
            lightcraft_engine::gpu::set_window_device_pending(false);
        }
        WindowTextures { device: rs.device.clone(), queue: rs.queue.clone(), renderer: rs.renderer.clone() }
    }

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

    /// Background watcher moving incoming SAF/Intent files into `Documents/` and waking egui.
    fn spawn_inbox_watcher(
        watch_dirs: Vec<PathBuf>,
        docs_dir: PathBuf,
        ctx: egui::Context,
        stop: Arc<AtomicBool>,
    ) -> mpsc::Receiver<String> {
        let (tx, rx) = mpsc::channel();
        let _ = std::thread::Builder::new().name("lc-inbox-watch".into()).spawn(move || {
            while !stop.load(Ordering::Relaxed) {
                let mut found_any = false;
                for dir in &watch_dirs {
                    let Ok(entries) = std::fs::read_dir(dir) else { continue };
                    for entry in entries.flatten() {
                        let src = entry.path();
                        if !src.is_file() {
                            continue;
                        }
                        let Some(name) = src.file_name().map(|n| n.to_string_lossy().into_owned()) else { continue };
                        if name.starts_with('.') || name.ends_with(".tmp") {
                            continue;
                        }
                        let dest = unique_dest(&docs_dir, &name);
                        let moved = std::fs::rename(&src, &dest).or_else(|_| {
                            let tmp = dest.with_extension("lc_copying");
                            std::fs::copy(&src, &tmp)?;
                            std::fs::rename(&tmp, &dest)?;
                            let _ = std::fs::remove_file(&src);
                            Ok::<(), std::io::Error>(())
                        });
                        if moved.is_ok() {
                            let _ = tx.send(dest.to_string_lossy().into_owned());
                            found_any = true;
                        }
                    }
                }
                if found_any {
                    ctx.request_repaint();
                }
                std::thread::sleep(Duration::from_millis(160));
            }
        });
        rx
    }

    /// Background writer for `ui.json` so disk I/O never stalls the UI thread.
    fn spawn_prefs_writer(path: PathBuf) -> mpsc::Sender<Vec<u8>> {
        let (tx, rx) = mpsc::channel::<Vec<u8>>();
        let _ = std::thread::Builder::new().name("lc-prefs-writer".into()).spawn(move || {
            while let Ok(mut latest) = rx.recv() {
                while let Ok(newer) = rx.try_recv() {
                    latest = newer;
                }
                write_atomic_file(&path, &latest);
            }
        });
        tx
    }

    fn write_atomic_file(path: &Path, bytes: &[u8]) {
        let tmp = path.with_extension("json.tmp");
        if std::fs::write(&tmp, bytes).is_ok() {
            let _ = std::fs::rename(&tmp, path);
        }
    }

    /// One-time migration of an existing `external/Library` from v1 into fast internal UFS flash.
    fn migrate_legacy_library(legacy_dir: &Path, fast_dir: &Path) {
        if fast_dir.join("catalog.snap").exists() || fast_dir.join("catalog.log").exists() {
            return;
        }
        if !legacy_dir.join("catalog.snap").exists() && !legacy_dir.join("catalog.log").exists() {
            return;
        }
        let Ok(entries) = std::fs::read_dir(legacy_dir) else { return };
        for entry in entries.flatten() {
            let src = entry.path();
            if !src.is_file() {
                continue;
            }
            let Some(name) = src.file_name() else { continue };
            let name_str = name.to_string_lossy();
            if name_str.starts_with("catalog.lock") {
                continue;
            }
            let dst = fast_dir.join(&name);
            if !dst.exists() {
                let _ = std::fs::copy(&src, &dst);
            }
        }
        log::info!("lightcraft-android: migrated catalog from FUSE external storage to fast internal UFS");
    }

    struct AndroidHost {
        app: LightcraftApp,
        window_textures: Option<WindowTextures>,
        trigger_open: PathBuf,
        ui_prefs_path: PathBuf,
        inbox_rx: mpsc::Receiver<String>,
        pending_imports: Vec<String>,
        prefs_tx: mpsc::Sender<Vec<u8>>,
        watcher_stop: Arc<AtomicBool>,
        last_prefs_save: Instant,
        saved_ui_json: Vec<u8>,
        viewport_lock: ViewportLock,
        touch_filter: RightPanelTouchFilter,
        ui_scale: f32,
        show_perf: bool,
    }

    impl AndroidHost {
        fn new(cc: &eframe::CreationContext<'_>, internal_root: PathBuf, external_root: PathBuf) -> Result<Self, String> {
            let library_dir = internal_root.join("Library");
            let docs_dir = internal_root.join("Documents");
            let fast_inbox = internal_root.join("Inbox");
            let ext_inbox = external_root.join("Inbox");
            let exports_dir = external_root.join("Exports");
            for d in [&library_dir, &docs_dir, &fast_inbox, &ext_inbox, &exports_dir] {
                let _ = std::fs::create_dir_all(d);
            }

            // Preserve catalog if user upgraded from v1 (which placed Library on external FUSE storage).
            let legacy_lib = external_root.join("Library");
            if legacy_lib != library_dir {
                migrate_legacy_library(&legacy_lib, &library_dir);
            }

            let ui_prefs_path = internal_root.join("ui.json");
            let legacy_ui_prefs = external_root.join("ui.json");
            if !ui_prefs_path.exists() && legacy_ui_prefs != ui_prefs_path && legacy_ui_prefs.exists() {
                let _ = std::fs::copy(&legacy_ui_prefs, &ui_prefs_path);
            }

            // Start adopting the window's Vulkan device immediately on a background thread before
            // the first frame can spin up a second Vulkan device on the UI thread.
            let window_textures = cc.wgpu_render_state.as_ref().map(|rs| adopt_window_device(rs, &cc.egui_ctx));

            let mut session = Session::new();
            let _ = session.set_memory_budget(ANDROID_MEMORY_BUDGET);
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

            let trigger_open = internal_root.join(".pick_open");
            let trigger_for_service = trigger_open.clone();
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
                    let _ = std::fs::write(&trigger_for_service, b"image/*,*/*");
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
            app.ui = std::mem::take(&mut app.ui).sanitized();
            app.ui.settings.check_for_updates_at_start = false;
            app.ui.settings.gpu = true;

            if app.session.catalog.is_empty() {
                lightcraft_ui_egui::panels::empty_library::open_on_empty_library(&mut app);
            }

            let ui_scale = 0.95_f32;
            cc.egui_ctx.set_zoom_factor(ui_scale);

            let watcher_stop = Arc::new(AtomicBool::new(false));
            let mut watch_dirs = vec![fast_inbox];
            if ext_inbox != internal_root.join("Inbox") {
                watch_dirs.push(ext_inbox);
            }
            let inbox_rx = spawn_inbox_watcher(watch_dirs, docs_dir, cc.egui_ctx.clone(), watcher_stop.clone());
            let prefs_tx = spawn_prefs_writer(ui_prefs_path.clone());

            Ok(Self {
                app,
                window_textures,
                trigger_open,
                ui_prefs_path,
                inbox_rx,
                pending_imports: Vec::new(),
                prefs_tx,
                watcher_stop,
                last_prefs_save: Instant::now(),
                saved_ui_json,
                viewport_lock: ViewportLock::default(),
                touch_filter: RightPanelTouchFilter::default(),
                ui_scale,
                show_perf: false,
            })
        }

        /// Non-blocking drain of newly imported paths from the background watcher into LightCraft's
        /// own background `ImportTask` (`start_paths`), so importing never freezes the UI thread.
        fn drain_inbox(&mut self, ctx: &egui::Context) {
            while let Ok(path) = self.inbox_rx.try_recv() {
                self.pending_imports.push(path);
            }
            if self.pending_imports.is_empty() || lightcraft_ui_egui::import::running(&self.app) {
                return;
            }
            let batch = std::mem::take(&mut self.pending_imports);
            match lightcraft_ui_egui::import::start_paths(&mut self.app, batch) {
                Ok(_) => {
                    ctx.request_repaint();
                }
                Err(e) => {
                    self.app.toast(ctx, format!("Import failed: {e}"));
                }
            }
        }

        fn save_ui_if_needed(&mut self) {
            if self.app.session.interaction.is_some()
                || self.app.ui.dragging_control.is_some()
                || lightcraft_ui_egui::import::running(&self.app)
            {
                return;
            }
            if self.last_prefs_save.elapsed() < Duration::from_secs(10) {
                return;
            }
            self.last_prefs_save = Instant::now();
            self.app.session.save_view();
            if let Ok(bytes) = serde_json::to_vec(&self.app.ui)
                && bytes != self.saved_ui_json
            {
                self.saved_ui_json = bytes.clone();
                let _ = self.prefs_tx.send(bytes);
            }
        }

        fn draw_tablet_bar(&mut self, ctx: &egui::Context) {
            let active_fill = egui::Color32::from_rgb(38, 92, 168);
            let idle_fill = egui::Color32::from_rgba_unmultiplied(28, 31, 38, 225);
            let text_col = egui::Color32::from_rgb(235, 240, 248);
            let in_loupe = matches!(self.app.ui.view, ViewMode::Detail | ViewMode::Compare | ViewMode::Reference);

            egui::Area::new(egui::Id::new("lightcraft_android_bar"))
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
                                    let _ = std::fs::write(&self.trigger_open, b"image/*,*/*");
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
                let mode = if self.app.renderer.has_screen_textures() { "Zero-Copy GPU" } else { "GPU" };
                let text = format!(
                    "ARM64 {mode} · {:.0} fps · {:.1} ms (ui {:.1}) · scale {:.0}%",
                    p.fps,
                    p.host_frame_ms.unwrap_or(p.update_ms),
                    p.frame_ms,
                    self.ui_scale * 100.0
                );
                egui::Area::new(egui::Id::new("lightcraft_android_perf"))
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
        fn clear_color(&self, _visuals: &egui::Visuals) -> [f32; 4] {
            egui::Color32::from_rgb(12, 12, 12).to_normalized_gamma_f32()
        }

        fn logic(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
            self.app.drain_ui_completions(ctx);
            self.drain_inbox(ctx);
            self.app.logic(ctx);
            self.save_ui_if_needed();
        }

        fn raw_input_hook(&mut self, ctx: &egui::Context, raw: &mut egui::RawInput) {
            self.app.drain_ui_completions(ctx);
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

        fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
            self.app.perf.host_frame_ms = frame.info().cpu_usage.map(|s| f64::from(s) * 1000.0);
            if lightcraft_engine::gpu::on_window_device()
                && let Some(t) = self.window_textures.take()
            {
                self.app.renderer.set_screen_textures(Box::new(t));
            }
            let ctx = ui.ctx().clone();
            self.viewport_lock.enforce(&mut self.app.ui);
            self.app.ui(ui);
            self.viewport_lock.enforce(&mut self.app.ui);
            self.draw_tablet_bar(&ctx);
        }

        fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
            self.watcher_stop.store(true, Ordering::Relaxed);
            self.app.sync_settings_at_exit();
            self.app.session.save_view();
            if let Ok(bytes) = serde_json::to_vec(&self.app.ui) {
                write_atomic_file(&self.ui_prefs_path, &bytes);
            }
            if let Err(e) = self.app.session.close_library() {
                log::error!("closing library failed: {e}");
            }
            let _ = self.app.shutdown(Duration::from_secs(2));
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

        let internal_root = app
            .internal_data_path()
            .or_else(|| app.external_data_path())
            .unwrap_or_else(|| PathBuf::from("/data/local/tmp/lightcraft"));
        let external_root = app.external_data_path().unwrap_or_else(|| internal_root.clone());

        let _ = lightcraft_engine::config::set_profile_root(internal_root.clone());
        lightcraft_engine::memory::set_budget(ANDROID_MEMORY_BUDGET);
        lightcraft_engine::gpu::set_enabled(true);

        let mut options = eframe::NativeOptions {
            android_app: Some(app),
            renderer: eframe::Renderer::Wgpu,
            system_font_fallback: false,
            persist_window: false,
            ..Default::default()
        };
        // Smooth 120 Hz presentation aligned with MainActivity's preferredDisplayModeId.
        options.wgpu_options.surface.present_mode = eframe::wgpu::PresentMode::AutoVsync;
        if let eframe::egui_wgpu::WgpuSetup::CreateNew(create) = &mut options.wgpu_options.wgpu_setup {
            create.power_preference = eframe::wgpu::PowerPreference::HighPerformance;
            create.instance_descriptor.backends = eframe::wgpu::Backends::VULKAN | eframe::wgpu::Backends::GL;
            // Request the Adreno 730 adapter's full Vulkan limits so `adopt_window_device`
            // succeeds (>= 10 storage buffers per stage & full storage buffer size) and stays
            // zero-copy on a single Vulkan device.
            let default_desc = create.device_descriptor.clone();
            create.device_descriptor = Arc::new(move |adapter| {
                if adapter.get_info().backend == eframe::wgpu::Backend::Gl {
                    return default_desc(adapter);
                }
                eframe::wgpu::DeviceDescriptor {
                    label: Some("lightcraft android window"),
                    required_limits: adapter.limits(),
                    ..Default::default()
                }
            });
        }

        if let Err(e) = eframe::run_native(
            "LightCraft",
            options,
            Box::new(move |cc| Ok(Box::new(AndroidHost::new(cc, internal_root, external_root)?))),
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
