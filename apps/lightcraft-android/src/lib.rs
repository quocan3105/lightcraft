//! Native ARM64 Android host for LightCraft (Galaxy Tab S8: Snapdragon 8 Gen 1, Adreno 730 Vulkan,
//! 120 Hz, S Pen, Book Cover Keyboard & Samsung DeX).
//!
//! Deeply optimized for low-RAM Android tablets & high-volume batch photo editing:
//! - Full native decoder stack (`Session::new().with_fs().with_default_denoise_models()
//!   .with_default_map_cache().with_system_clock()`).
//! - Single shared Adreno 730 Vulkan device (`adopt_window_device` on background thread
//!   `lc-gpu-window`) + zero-copy `WindowTextures` + `MemoryHints::MemoryUsage` + `AutoVsync`.
//! - Adaptive RAM budget read from `/proc/meminfo` (384 MiB on 8 GB Tab S8, 256 MiB on <=6 GB,
//!   512 MiB on 12 GB+) + Bionic Scudo allocator purge (`mallopt(M_PURGE_ALL, 0)`) registered as
//!   LightCraft's memory release hook + Android `onTrimMemory` reaction.
//! - Bounded 2-thread render worker pool (`Renderer::with_worker_threads(2)`) so batch imports and
//!   multi-photo scrubbing never saturate all 6 thermal-throttled cores or spike transient RAM.
//! - Fast internal UFS 3.1 storage (`internal_data_path`) for `Library/`, `Documents/`, `Inbox/`,
//!   and background-written `ui.json`, with 0-copy atomic rename on incoming SAF files and
//!   non-blocking `lightcraft_ui_egui::import::start_paths`.
//! - One-tap batch editing bar (`Import`, `Copy`, `Paste`, `Prev`, `AutoSync`, `Zoom`/`Frame`
//!   locks, `UI-/UI+`, live `FPS + RAM` HUD).

#[cfg(target_os = "android")]
mod android_app {
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::{Arc, mpsc};
    use std::time::{Duration, Instant};

    use android_activity::AndroidApp;
    use lightcraft_engine::Session;
    use lightcraft_ui_egui::state::{RightPanel, UiState, ViewMode, Zoom};
    use lightcraft_ui_egui::{LightcraftApp, Services};
    use serde_json::json;

    // Android Bionic Scudo allocator mallopt constants (<malloc.h>).
    const M_PURGE: i32 = -101;
    const M_PURGE_ALL: i32 = -104;

    #[allow(unsafe_code)]
    unsafe extern "C" {
        fn mallopt(param: i32, value: i32) -> i32;
    }

    /// Return freed Scudo heap pages back to the Android kernel immediately so batch RAW/JPEG
    /// decodes never accumulate resident memory and trigger LMK kills.
    #[allow(unsafe_code)]
    fn android_purge_allocator() {
        // SAFETY: `mallopt(M_PURGE_ALL, 0)` / `mallopt(M_PURGE, 0)` are documented, thread-safe
        // Android Bionic calls that only release already-freed allocator pages via `madvise`.
        unsafe {
            if mallopt(M_PURGE_ALL, 0) == 0 {
                let _ = mallopt(M_PURGE, 0);
            }
        }
    }

    /// Adaptive process memory budget from `/proc/meminfo` `MemTotal`:
    /// - <= 6 GiB devices: 256 MiB
    /// - <= 9 GiB devices (Galaxy Tab S8 8 GB): 384 MiB
    /// - >  9 GiB devices (Galaxy Tab S8 12 GB+): 512 MiB
    fn adaptive_memory_budget() -> usize {
        let total_gib = read_memtotal_kib().map(|kib| kib / (1024 * 1024)).unwrap_or(8);
        if total_gib <= 6 {
            256 << 20
        } else if total_gib <= 9 {
            384 << 20
        } else {
            512 << 20
        }
    }

    fn read_memtotal_kib() -> Option<u64> {
        let text = std::fs::read_to_string("/proc/meminfo").ok()?;
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("MemTotal:") {
                return rest.split_whitespace().next()?.parse::<u64>().ok();
            }
        }
        None
    }

    /// Current process resident memory in MiB from `/proc/self/statm` (4 KiB pages).
    fn current_rss_mib() -> u64 {
        let Ok(text) = std::fs::read_to_string("/proc/self/statm") else { return 0 };
        let pages = text.split_whitespace().nth(1).and_then(|s| s.parse::<u64>().ok()).unwrap_or(0);
        (pages * 4) / 1024
    }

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

    enum BgEvent {
        ImportPath(String),
        TrimMemory,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum GpuMode {
        /// Dedicated Vulkan compute device separate from the window's SurfaceView queue (avoids
        /// Adreno 730 compute + swapchain present deadlocks).
        Separate,
        /// Pure ARM64 NEON+dotprod+fp16 CPU develop pipeline (UI still rendered on Adreno Vulkan).
        Cpu,
        /// Shared window Vulkan device (zero-copy drafts; may deadlock on some Adreno drivers).
        Window,
    }

    impl GpuMode {
        fn load(external_root: &Path, internal_root: &Path) -> Self {
            for p in [external_root.join(".gpu_mode"), internal_root.join(".gpu_mode")] {
                if let Ok(text) = std::fs::read_to_string(&p) {
                    match text.trim().to_ascii_lowercase().as_str() {
                        "cpu" | "off" | "0" => return Self::Cpu,
                        "window" | "zerocopy" => return Self::Window,
                        "separate" | "gpu" | "1" => return Self::Separate,
                        _ => {}
                    }
                }
            }
            Self::Window
        }

        fn label(self) -> &'static str {
            match self {
                Self::Separate => "Vulkan GPU",
                Self::Cpu => "ARM64 NEON CPU",
                Self::Window => "Zero-Copy GPU",
            }
        }
    }

    /// Background watcher moving incoming SAF/Intent files into `Documents/` (only after their size
    /// is stable across one tick so partial copies are never moved), watching `.trim_mem` signals
    /// from Android `onTrimMemory`, and waking egui immediately.
    fn spawn_bg_watcher(
        watch_dirs: Vec<PathBuf>,
        docs_dir: PathBuf,
        trim_flag: PathBuf,
        ctx: egui::Context,
        stop: Arc<AtomicBool>,
    ) -> mpsc::Receiver<BgEvent> {
        let (tx, rx) = mpsc::channel();
        let _ = std::thread::Builder::new().name("lc-bg-watch".into()).spawn(move || {
            let mut seen_sizes: std::collections::HashMap<PathBuf, u64> = std::collections::HashMap::new();
            while !stop.load(Ordering::Relaxed) {
                let mut wake = false;
                if trim_flag.exists() && std::fs::remove_file(&trim_flag).is_ok() {
                    lightcraft_engine::gpu::trim_pool(0);
                    android_purge_allocator();
                    let _ = tx.send(BgEvent::TrimMemory);
                    wake = true;
                }
                let mut present = std::collections::HashSet::new();
                for dir in &watch_dirs {
                    let Ok(entries) = std::fs::read_dir(dir) else { continue };
                    for entry in entries.flatten() {
                        let src = entry.path();
                        let Ok(meta) = std::fs::metadata(&src) else { continue };
                        if !meta.is_file() {
                            continue;
                        }
                        let Some(name) = src.file_name().map(|n| n.to_string_lossy().into_owned()) else { continue };
                        if name.starts_with('.') || name.ends_with(".tmp") {
                            continue;
                        }
                        let size = meta.len();
                        present.insert(src.clone());
                        if size == 0 || seen_sizes.get(&src).copied() != Some(size) {
                            seen_sizes.insert(src, size);
                            continue;
                        }
                        seen_sizes.remove(&src);
                        let dest = unique_dest(&docs_dir, &name);
                        let moved = std::fs::rename(&src, &dest).or_else(|_| {
                            let tmp = dest.with_extension("lc_copying");
                            std::fs::copy(&src, &tmp)?;
                            std::fs::rename(&tmp, &dest)?;
                            let _ = std::fs::remove_file(&src);
                            Ok::<(), std::io::Error>(())
                        });
                        if moved.is_ok() {
                            let _ = tx.send(BgEvent::ImportPath(dest.to_string_lossy().into_owned()));
                            wake = true;
                        }
                    }
                }
                seen_sizes.retain(|p, _| present.contains(p));
                if wake {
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
        log::info!("lightcraft-android: migrated catalog to fast internal UFS");
    }

    struct AndroidHost {
        app: LightcraftApp,
        gpu_mode: GpuMode,
        window_textures: Option<WindowTextures>,
        trigger_open: PathBuf,
        ui_prefs_path: PathBuf,
        bg_rx: mpsc::Receiver<BgEvent>,
        pending_imports: Vec<String>,
        prefs_tx: mpsc::Sender<Vec<u8>>,
        watcher_stop: Arc<AtomicBool>,
        last_prefs_save: Instant,
        last_idle_trim: Instant,
        last_stat_log: Instant,
        last_completed: u64,
        frame_count: u64,
        saved_ui_json: Vec<u8>,
        memory_budget_mib: usize,
        viewport_lock: ViewportLock,
        touch_filter: RightPanelTouchFilter,
        ui_scale: f32,
        show_perf: bool,
    }

    impl AndroidHost {
        fn new(
            cc: &eframe::CreationContext<'_>,
            internal_root: PathBuf,
            external_root: PathBuf,
            budget: usize,
            gpu_mode: GpuMode,
        ) -> Result<Self, String> {
            let library_dir = internal_root.join("Library");
            let docs_dir = internal_root.join("Documents");
            let fast_inbox = internal_root.join("Inbox");
            let ext_inbox = external_root.join("Inbox");
            let exports_dir = external_root.join("Exports");
            for d in [&library_dir, &docs_dir, &fast_inbox, &ext_inbox, &exports_dir] {
                let _ = std::fs::create_dir_all(d);
            }

            let legacy_lib = external_root.join("Library");
            if legacy_lib != library_dir {
                migrate_legacy_library(&legacy_lib, &library_dir);
            }

            let ui_prefs_path = internal_root.join("ui.json");
            let first_run = !ui_prefs_path.exists();
            let legacy_ui_prefs = external_root.join("ui.json");
            if first_run && legacy_ui_prefs != ui_prefs_path && legacy_ui_prefs.exists() {
                let _ = std::fs::copy(&legacy_ui_prefs, &ui_prefs_path);
            }

            // Only adopt the window's Vulkan device in explicit `Window` mode; in `Separate` mode
            // compute uses its own Vulkan device warmed up off the UI thread so Adreno 730 never
            // deadlocks between compute passes and SurfaceView present.
            let window_textures = if gpu_mode == GpuMode::Window {
                cc.wgpu_render_state.as_ref().map(|rs| adopt_window_device(rs, &cc.egui_ctx))
            } else {
                if gpu_mode == GpuMode::Separate {
                    lightcraft_engine::gpu::warm_up();
                }
                None
            };

            // CRITICAL: `.with_fs().with_system_clock()` registers all native JPEG/PNG/TIFF/RAW
            // decoders and real timestamps (bare `Session::new()` has no file decoders!).
            let mut session = Session::new()
                .with_fs()
                .with_default_denoise_models()
                .with_default_map_cache()
                .with_system_clock();
            let _ = session.set_memory_budget(budget);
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
            let gallery_out_dir = internal_root.join(".gallery_out");
            let _ = std::fs::create_dir_all(&gallery_out_dir);
            let trigger_for_service = trigger_open.clone();
            let exports_for_write = exports_dir.clone();
            let exports_for_shared = exports_dir.clone();
            let gallery_for_write = gallery_out_dir.clone();
            let gallery_for_shared = gallery_out_dir.clone();
            let docs_str = docs_dir.to_string_lossy().into_owned();
            let exports_str = exports_dir.to_string_lossy().into_owned();
            let exports_for_pick = exports_str.clone();

            // Android has no $HOME env var, so desktop's `default_export_dir()` returns "" and
            // disables the Export button. Pre-seed `last_export.dir` with our writable Exports
            // folder (which MainActivity automatically mirrors to Samsung Gallery Pictures/LightCraft).
            let missing_export_dir = session
                .last_export
                .as_ref()
                .and_then(|v| v.get("dir"))
                .and_then(|v| v.as_str())
                .is_none_or(|s| s.trim().is_empty());
            if missing_export_dir {
                let mut prev = session.last_export.clone().unwrap_or_else(|| json!({}));
                if let Some(obj) = prev.as_object_mut() {
                    obj.insert("dir".into(), json!(exports_str.clone()));
                }
                session.last_export = Some(prev);
            }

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
                pick_folder: Some(Box::new(move || Some(exports_for_pick.clone()))),
                write: Some(Box::new(move |path: &str, bytes: &[u8]| write_export(&exports_for_write, &gallery_for_write, path, bytes))),
                write_shared: Some(Arc::new(move |path: &str, bytes: &[u8]| write_export(&exports_for_shared, &gallery_for_shared, path, bytes))),
                png: Some(Box::new(|img: &lightcraft_raster::Rgba8| {
                    lightcraft_codecs::encode_png(&lightcraft_codecs::EncodeImage::rgba8(img), &lightcraft_codecs::EncodeMeta::default())
                        .unwrap_or_default()
                })),
                ..Services::default()
            };
            services.system_theme = None;

            let mut app = LightcraftApp::new(session, services);
            // Cap render worker threads to 2 on mobile SoC: 1 active loupe/draft worker + 1
            // background thumbnail/prefetch worker leaves CPU headroom for 120 Hz UI/Vulkan and
            // cuts transient decode RAM spikes by 3x during 50-200 photo batch imports.
            app.renderer = lightcraft_ui_egui::render::Renderer::with_worker_threads(2);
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
            app.ui.settings.gpu = gpu_mode != GpuMode::Cpu;
            // Skip the desktop Welcome Tour modal on Android tablet so the workspace is ready immediately.
            app.ui.seen_version = Some(env!("CARGO_PKG_VERSION").to_string());
            // On first run, cap standard/loupe previews to 1600px (crisp on Tab S8 canvas,
            // 4x faster & 4x less RAM when batch-editing dozens of 12-48 MP photos; user can
            // still raise it to 2560/Auto in Settings -> Performance) and disable desktop's
            // whole-library background preview churn while keeping 1-photo-ahead prefetch for
            // instant next-photo stepping.
            if first_run {
                if app.ui.settings.preview_limit == 0 {
                    app.ui.settings.preview_limit = 1600;
                }
                app.ui.settings.background_prep.culling.previews = false;
                app.ui.settings.background_prep.culling.ahead = 1;
                app.ui.settings.background_prep.culling.eye_ahead = 0;
                app.ui.settings.background_prep.library.previews = false;
                app.ui.settings.background_prep.library.ahead = 1;
                app.ui.settings.background_prep.library.eye_ahead = 0;
                app.ui.settings.background_prep.develop.ahead = 1;
            }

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
            let trim_flag = internal_root.join(".trim_mem");
            let bg_rx = spawn_bg_watcher(watch_dirs, docs_dir, trim_flag, cc.egui_ctx.clone(), watcher_stop.clone());
            let prefs_tx = spawn_prefs_writer(ui_prefs_path.clone());

            log::info!(
                "lightcraft-android ready: mode={}, budget={} MiB, workers=2, preview_limit={}px, catalog={}",
                gpu_mode.label(),
                budget >> 20,
                app.ui.settings.preview_limit,
                app.session.catalog.len(),
            );

            Ok(Self {
                app,
                gpu_mode,
                window_textures,
                trigger_open,
                ui_prefs_path,
                bg_rx,
                pending_imports: Vec::new(),
                prefs_tx,
                watcher_stop,
                last_prefs_save: Instant::now(),
                last_idle_trim: Instant::now(),
                last_stat_log: Instant::now(),
                last_completed: 0,
                frame_count: 0,
                saved_ui_json,
                memory_budget_mib: budget >> 20,
                viewport_lock: ViewportLock::default(),
                touch_filter: RightPanelTouchFilter::default(),
                ui_scale,
                show_perf: false,
            })
        }

        /// Non-blocking drain of incoming SAF/Intent files & Android trim-memory events.
        fn drain_bg(&mut self, ctx: &egui::Context) {
            let mut trimmed = false;
            while let Ok(ev) = self.bg_rx.try_recv() {
                match ev {
                    BgEvent::ImportPath(path) => self.pending_imports.push(path),
                    BgEvent::TrimMemory => trimmed = true,
                }
            }
            if trimmed {
                // Shed recycled GPU buffers and Scudo allocator pages under OS memory pressure.
                lightcraft_engine::gpu::trim_pool(0);
                lightcraft_engine::memory::release();
                log::info!("lightcraft-android: trimmed memory on Android onTrimMemory (rss={} MiB)", current_rss_mib());
            }
            if self.pending_imports.is_empty() || lightcraft_ui_egui::import::running(&self.app) {
                return;
            }
            let batch = std::mem::take(&mut self.pending_imports);
            let count = batch.len();
            match lightcraft_ui_egui::import::start_paths(&mut self.app, batch) {
                Ok(_) => {
                    log::info!("lightcraft-android: started background import of {count} photo(s)");
                    ctx.request_repaint();
                }
                Err(e) => {
                    self.app.toast(ctx, format!("Import failed: {e}"));
                }
            }
        }

        fn periodic_maintenance(&mut self) {
            let busy = self.app.session.interaction.is_some()
                || self.app.ui.dragging_control.is_some()
                || lightcraft_ui_egui::import::running(&self.app);
            if busy {
                return;
            }
            // Gently release freed Scudo pages & oversized GPU pool every 6s when idle
            // so 8 GB tablets never accumulate resident buffers between batch edits.
            if self.last_idle_trim.elapsed() >= Duration::from_secs(6) {
                self.last_idle_trim = Instant::now();
                lightcraft_engine::gpu::trim_pool(16 << 20);
                lightcraft_engine::memory::release();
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
            let has_photos = !self.app.session.catalog.is_empty();
            let auto_sync = self.app.session.auto_sync;

            egui::Area::new(egui::Id::new("lightcraft_android_bar"))
                .anchor(egui::Align2::LEFT_BOTTOM, egui::vec2(10.0, -52.0))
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
                                if has_photos {
                                    if ui.add(egui::Button::new(egui::RichText::new("All").size(11.5).color(text_col)).fill(idle_fill)).clicked() {
                                        let _ = self.app.run("library.selectAll", json!({}));
                                    }
                                    if ui.add(egui::Button::new(egui::RichText::new("Auto").size(11.5).color(text_col)).fill(idle_fill)).clicked() {
                                        let _ = self.app.run("develop.auto", json!({}));
                                    }
                                    if ui.add(egui::Button::new(egui::RichText::new("Copy").size(11.5).color(text_col)).fill(idle_fill)).clicked() {
                                        let _ = self.app.run("develop.copy", json!({}));
                                    }
                                    if ui.add(egui::Button::new(egui::RichText::new("Paste").size(11.5).color(text_col)).fill(idle_fill)).clicked() {
                                        let _ = self.app.run("develop.paste", json!({}));
                                    }
                                    if ui.add(egui::Button::new(egui::RichText::new("Prev").size(11.5).color(text_col)).fill(idle_fill)).clicked() {
                                        let _ = self.app.run("develop.pastePrevious", json!({}));
                                    }
                                    if ui
                                        .add(
                                            egui::Button::new(egui::RichText::new("AutoSync").size(11.5).color(text_col))
                                                .fill(if auto_sync { active_fill } else { idle_fill }),
                                        )
                                        .clicked()
                                    {
                                        let _ = self.app.run("develop.autoSync", json!({}));
                                    }
                                    if ui.add(egui::Button::new(egui::RichText::new("Export").size(11.5).color(text_col)).fill(active_fill)).clicked() {
                                        let _ = self.app.run("dialog.export", json!({}));
                                    }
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
                let mode = if self.app.renderer.has_screen_textures() { "Zero-Copy GPU" } else { self.gpu_mode.label() };
                let text = format!(
                    "ARM64 {mode} · {:.0} fps · {:.1} ms (render {:.1}) · RSS {}M / {}M · {} photos",
                    p.fps,
                    p.host_frame_ms.unwrap_or(p.update_ms),
                    self.app.renderer.last_main_ms,
                    current_rss_mib(),
                    self.memory_budget_mib,
                    self.app.session.catalog.len(),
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
            self.drain_bg(ctx);
            self.app.logic(ctx);
            self.periodic_maintenance();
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
            self.frame_count += 1;
            if self.frame_count <= 3 {
                log::info!("lightcraft-android: ui frame #{} begin (catalog={})", self.frame_count, self.app.session.catalog.len());
            }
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
            if self.frame_count <= 3 {
                log::info!("lightcraft-android: ui frame #{} end", self.frame_count);
            }
            let done = self.app.renderer.completed;
            if done != self.last_completed && self.last_stat_log.elapsed() >= Duration::from_secs(2) {
                self.last_completed = done;
                self.last_stat_log = Instant::now();
                log::info!(
                    "lightcraft-android: renders_done={} thumbs={} last_main={:.1}ms rss={}MiB",
                    done,
                    self.app.renderer.thumbs_made,
                    self.app.renderer.last_main_ms,
                    current_rss_mib(),
                );
            }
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
            android_purge_allocator();
        }
    }

    static GALLERY_SEQ: AtomicU64 = AtomicU64::new(1);

    fn write_export(exports_dir: &Path, gallery_out_dir: &Path, path: &str, bytes: &[u8]) -> Result<(), String> {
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
        std::fs::write(&target, bytes).map_err(|e| format!("write {}: {e}", target.display()))?;
        // Notify MainActivity to mirror the exported image into Samsung Gallery (Pictures/LightCraft).
        let seq = GALLERY_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = gallery_out_dir.join(format!(".{seq}.tmp"));
        let marker = gallery_out_dir.join(format!("{seq}.path"));
        if std::fs::write(&tmp, target.to_string_lossy().as_bytes()).is_ok() {
            let _ = std::fs::rename(&tmp, &marker);
        }
        Ok(())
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

        let budget = adaptive_memory_budget();
        let gpu_mode = GpuMode::load(&external_root, &internal_root);
        let _ = lightcraft_engine::config::set_profile_root(internal_root.clone());
        lightcraft_engine::memory::set_release_hook(android_purge_allocator);
        lightcraft_engine::memory::set_budget(budget);
        lightcraft_engine::gpu::set_enabled(gpu_mode != GpuMode::Cpu);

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
            // Use `MemoryHints::MemoryUsage` to keep Vulkan allocator slabs lean on 8 GB tablets;
            // request full adapter limits only when `Window` zero-copy compute mode is selected.
            let default_desc = create.device_descriptor.clone();
            let need_compute_limits = gpu_mode == GpuMode::Window;
            create.device_descriptor = Arc::new(move |adapter| {
                if adapter.get_info().backend == eframe::wgpu::Backend::Gl {
                    return default_desc(adapter);
                }
                let mut desc = if need_compute_limits {
                    eframe::wgpu::DeviceDescriptor {
                        label: Some("lightcraft android window"),
                        required_limits: adapter.limits(),
                        ..Default::default()
                    }
                } else {
                    default_desc(adapter)
                };
                desc.memory_hints = eframe::wgpu::MemoryHints::MemoryUsage;
                desc
            });
        }

        if let Err(e) = eframe::run_native(
            "LightCraft",
            options,
            Box::new(move |cc| Ok(Box::new(AndroidHost::new(cc, internal_root, external_root, budget, gpu_mode)?))),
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
