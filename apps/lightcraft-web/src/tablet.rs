//! Tablet optimizations for iPad Pro (Safari + Apple Pencil + Magic Keyboard) and
//! Samsung Galaxy Tab S8 (Chrome / DeX + S Pen + Book Cover Keyboard):
//! - Device-aware render worker count, preview cache sizing, and loupe preview limit.
//! - `?scale=<0.75..1.75>` UI zoom factor parser.
//! - Smart right-panel touch/stylus filter so `ScrollArea` never steals slider drags from
//!   fingers, Apple Pencil, or S Pen while vertical finger swipes still scroll smoothly.
//! - Keyboard chord guard, canvas `contextmenu` suppression, Android edge-back guard, and
//!   Fullscreen Keyboard Lock (`navigator.keyboard.lock`).

/// Parse optional `?scale=` parameter clamped to `[0.75, 1.75]`.
pub fn parse_scale(val: Option<&str>) -> Option<f32> {
    val.and_then(|s| s.parse::<f32>().ok()).filter(|v| v.is_finite()).map(|v| v.clamp(0.75, 1.75))
}

/// Choose a balanced default Web Worker count for the device so background RAW rendering stays
/// fast without exceeding mobile Safari's per-tab RAM budget (each worker instantiates its own
/// WASM linear memory).
pub fn recommended_workers(cores: usize, is_ios: bool, is_android: bool) -> usize {
    if is_ios {
        cores.saturating_sub(1).clamp(1, 2)
    } else if is_android {
        cores.saturating_sub(1).clamp(1, 3)
    } else {
        cores.saturating_sub(1).clamp(1, 4)
    }
}

/// Preview cache slots tuned for 32-bit WASM address space and tablet memory pressure.
pub fn recommended_preview_capacity(is_ios: bool) -> usize {
    if is_ios { 2 } else { 3 }
}

/// Recommended max loupe preview edge (px) on tablets when user hasn't set a custom limit.
/// 1600 px looks crisp on 11" tablets while cutting live slider develop & WebGL2 upload work by ~60%.
pub fn recommended_preview_limit(is_ios: bool, is_android: bool, hd: bool) -> u32 {
    if !hd && (is_ios || is_android) { 1600 } else { 0 }
}

/// Classifies touch gestures inside the right Edit/Develop slider panel so `egui::ScrollArea`'s
/// `DragScroll::OnTouch` never hijacks horizontal slider drags or stylus (Apple Pencil / S Pen)
/// drags, while clear vertical finger swipes continue scrolling the panel normally.
#[derive(Clone, Copy, Debug, Default)]
pub struct RightPanelTouchFilter {
    origin: Option<(f32, f32)>,
    mode: TouchPanelMode,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum TouchPanelMode {
    #[default]
    Idle,
    /// Touch began in the right panel; waiting to see if movement is vertical scroll or horizontal slider drag.
    Pending,
    /// Horizontal drag or active slider/stylus: suppress `Touch::Move` so `ScrollArea` yields to slider.
    Slider,
    /// Clear vertical finger swipe: allow `ScrollArea` touch scrolling.
    VerticalScroll,
}

impl RightPanelTouchFilter {
    /// Update state for a single touch event (`phase`: 0=Start, 1=Move, 2=End/Cancel).
    /// Returns `true` if this touch event should be KEPT for egui's `ScrollArea`, or `false` if it
    /// should be suppressed (while preserving `PointerButton`/`PointerMoved` for sliders).
    pub fn should_keep_touch(&mut self, phase: u8, x: f32, y: f32, right_panel_left: Option<f32>, slider_active: bool, pen_down: bool) -> bool {
        if phase == 2 {
            self.origin = None;
            self.mode = TouchPanelMode::Idle;
            // Always let End/Cancel through so egui clears internal touch state cleanly.
            return true;
        }
        let in_right = right_panel_left.is_some_and(|left| x >= left);
        if phase == 0 {
            if slider_active || (pen_down && in_right) {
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
        // phase == 1 (Move)
        if slider_active || self.mode == TouchPanelMode::Slider {
            self.mode = TouchPanelMode::Slider;
            return false;
        }
        if pen_down && in_right {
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
            // Small initial wobble while finger lands on a slider track: don't scroll yet.
            return false;
        }
        true
    }
}

/// Filter `egui::RawInput` touch events using [`RightPanelTouchFilter`], always preserving
/// `PointerButton`/`PointerMoved` and `TouchPhase::End | Cancel`.
#[cfg(target_arch = "wasm32")]
pub fn filter_right_panel_touches(
    filter: &mut RightPanelTouchFilter,
    raw: &mut egui::RawInput,
    right_panel_left: Option<f32>,
    slider_active: bool,
) {
    let pen_down = is_pen_down();
    raw.events.retain(|ev| match ev {
        egui::Event::Touch { phase, pos, .. } => {
            let p = match phase {
                egui::TouchPhase::Start => 0,
                egui::TouchPhase::Move => 1,
                egui::TouchPhase::End | egui::TouchPhase::Cancel => 2,
            };
            filter.should_keep_touch(p, pos.x, pos.y, right_panel_left, slider_active, pen_down)
        }
        _ => true,
    });
}

/// Returns `true` for Cmd/Ctrl chords on the canvas that LightCraft uses and tablet browsers
/// would otherwise intercept (`Cmd/Ctrl+Z`, `S`, `O`, `E`, `G`, `D`, `L`, `K`, `M`, `P`, `I`,
/// `H`, `=`, `-`, `0`, `1`, `[`, `]`, `'`). Leaves clipboard (`C`/`V`/`X`), reload (`R`),
/// browser Find (`F`), IME composition, and AltGr untouched.
pub fn should_prevent_browser_chord(key: &str, code: &str, ctrl_or_meta: bool, alt_graph: bool, composing: bool) -> bool {
    if composing || alt_graph || !ctrl_or_meta {
        return false;
    }
    let key_lower = key.to_ascii_lowercase();
    if matches!(key_lower.as_str(), "c" | "v" | "x" | "r" | "f") || matches!(code, "KeyC" | "KeyV" | "KeyX" | "KeyR" | "KeyF") {
        return false;
    }
    matches!(
        key_lower.as_str(),
        "z" | "=" | "+" | "-" | "_" | "0" | "1" | "s" | "o" | "e" | "g" | "d" | "l" | "k" | "m" | "p" | "i" | "h" | "[" | "]" | "'"
    ) || matches!(
        code,
        "KeyZ"
            | "Equal"
            | "Minus"
            | "Digit0"
            | "Digit1"
            | "KeyS"
            | "KeyO"
            | "KeyE"
            | "KeyG"
            | "KeyD"
            | "KeyL"
            | "KeyK"
            | "KeyM"
            | "KeyP"
            | "KeyI"
            | "KeyH"
            | "BracketLeft"
            | "BracketRight"
            | "Quote"
    )
}

/// Additional chords (`Ctrl+T`, `Ctrl+W`, `Ctrl+N`, `Ctrl+R`) intercepted only while fullscreen.
pub fn should_prevent_fullscreen_chord(key: &str, code: &str, ctrl_or_meta: bool, alt_graph: bool, composing: bool) -> bool {
    if composing || alt_graph || !ctrl_or_meta {
        return false;
    }
    let key_lower = key.to_ascii_lowercase();
    matches!(key_lower.as_str(), "t" | "w" | "n" | "r") || matches!(code, "KeyT" | "KeyW" | "KeyN" | "KeyR")
}

#[cfg(target_arch = "wasm32")]
thread_local! {
    static PEN_DOWN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// True while an Apple Pencil / S Pen (`pointerType == "pen"`) is actively pressed on the canvas.
#[cfg(target_arch = "wasm32")]
pub fn is_pen_down() -> bool {
    PEN_DOWN.with(|c| c.get())
}

/// Detect iPadOS / iOS (including iPad desktop-class Safari reporting "Macintosh" + touch points).
#[cfg(target_arch = "wasm32")]
pub fn is_ios_tablet() -> bool {
    let Some(w) = web_sys::window() else { return false };
    let nav = w.navigator();
    let ua = nav.user_agent().unwrap_or_default();
    if ua.contains("iPad") || ua.contains("iPhone") {
        return true;
    }
    ua.contains("Macintosh") && nav.max_touch_points() > 1
}

/// Detect Android (Galaxy Tab S8, Chrome Android, Samsung DeX).
#[cfg(target_arch = "wasm32")]
pub fn is_android_device() -> bool {
    web_sys::window().and_then(|w| w.navigator().user_agent().ok()).is_some_and(|ua| ua.contains("Android"))
}

/// Install tablet event guards on the canvas and window:
/// - Canvas `contextmenu` suppression (lets S Pen barrel button / long-press reach LightCraft).
/// - Passive stylus (`pointerType == "pen"`) tracker (never blocks `touchstart`/`touchmove` so
///   Apple Pencil, S Pen, and finger strokes always reach egui sliders cleanly).
/// - Keyboard shortcut protection for Magic Keyboard / Book Cover Keyboard.
/// - Android edge-back gesture guard (`history.pushState` + `popstate`).
/// - Fullscreen Keyboard Lock (`navigator.keyboard.lock`) on Chrome / Samsung DeX.
#[cfg(target_arch = "wasm32")]
pub fn install_tablet_guards(canvas: &web_sys::HtmlCanvasElement) {
    install_contextmenu_guard(canvas);
    install_stylus_tracker(canvas);
    install_keyboard_guard();
    if is_android_device() || is_ios_tablet() {
        install_back_gesture_guard();
    }
    install_fullscreen_keyboard_lock();
}

#[cfg(target_arch = "wasm32")]
fn install_contextmenu_guard(canvas: &web_sys::HtmlCanvasElement) {
    use wasm_bindgen::JsCast;
    use wasm_bindgen::closure::Closure;

    let cb = Closure::<dyn FnMut(web_sys::Event)>::new(|e: web_sys::Event| {
        e.prevent_default();
    });
    let _ = canvas.add_event_listener_with_callback("contextmenu", cb.as_ref().unchecked_ref());
    cb.forget();
}

#[cfg(target_arch = "wasm32")]
fn install_stylus_tracker(canvas: &web_sys::HtmlCanvasElement) {
    use wasm_bindgen::JsCast;
    use wasm_bindgen::closure::Closure;

    let passive = web_sys::AddEventListenerOptions::new();
    passive.set_passive(true);

    let on_down = Closure::<dyn FnMut(web_sys::PointerEvent)>::new(|e: web_sys::PointerEvent| {
        if e.pointer_type() == "pen" {
            PEN_DOWN.with(|c| c.set(true));
        }
    });
    let _ = canvas.add_event_listener_with_callback_and_add_event_listener_options("pointerdown", on_down.as_ref().unchecked_ref(), &passive);
    on_down.forget();

    for ev_name in ["pointerup", "pointercancel"] {
        let on_up = Closure::<dyn FnMut(web_sys::PointerEvent)>::new(|e: web_sys::PointerEvent| {
            if e.pointer_type() == "pen" {
                PEN_DOWN.with(|c| c.set(false));
            }
        });
        let _ = canvas.add_event_listener_with_callback_and_add_event_listener_options(ev_name, on_up.as_ref().unchecked_ref(), &passive);
        on_up.forget();
    }
}

#[cfg(target_arch = "wasm32")]
fn is_text_input_focused() -> bool {
    let Some(el) = web_sys::window().and_then(|w| w.document()).and_then(|d| d.active_element()) else {
        return false;
    };
    let tag = el.tag_name();
    if tag.eq_ignore_ascii_case("TEXTAREA") {
        return true;
    }
    if tag.eq_ignore_ascii_case("INPUT") {
        return false;
    }
    el.get_attribute("contenteditable").is_some_and(|v| v != "false")
}

#[cfg(target_arch = "wasm32")]
fn install_keyboard_guard() {
    use wasm_bindgen::JsCast;
    use wasm_bindgen::closure::Closure;

    let Some(w) = web_sys::window() else { return };
    let on_key = Closure::<dyn FnMut(web_sys::KeyboardEvent)>::new(|e: web_sys::KeyboardEvent| {
        if is_text_input_focused() {
            return;
        }
        let ctrl_or_meta = e.ctrl_key() || e.meta_key();
        let alt_graph = e.get_modifier_state("AltGraph");
        let composing = e.is_composing();
        let key = e.key();
        let code = e.code();
        let in_fullscreen = web_sys::window().and_then(|w| w.document()).and_then(|d| d.fullscreen_element()).is_some();
        if should_prevent_browser_chord(&key, &code, ctrl_or_meta, alt_graph, composing)
            || (in_fullscreen && should_prevent_fullscreen_chord(&key, &code, ctrl_or_meta, alt_graph, composing))
        {
            e.prevent_default();
        }
    });
    let _ = w.add_event_listener_with_callback("keydown", on_key.as_ref().unchecked_ref());
    on_key.forget();
}

#[cfg(target_arch = "wasm32")]
fn install_back_gesture_guard() {
    use wasm_bindgen::JsCast;
    use wasm_bindgen::closure::Closure;

    let Some(w) = web_sys::window() else { return };
    if let Ok(h) = w.history() {
        let _ = h.push_state_with_url(&wasm_bindgen::JsValue::NULL, "", None);
    }
    let on_pop = Closure::<dyn FnMut(web_sys::Event)>::new(|_e: web_sys::Event| {
        if let Some(h) = web_sys::window().and_then(|w| w.history().ok()) {
            let _ = h.push_state_with_url(&wasm_bindgen::JsValue::NULL, "", None);
        }
    });
    let _ = w.add_event_listener_with_callback("popstate", on_pop.as_ref().unchecked_ref());
    on_pop.forget();
}

#[cfg(target_arch = "wasm32")]
fn install_fullscreen_keyboard_lock() {
    use wasm_bindgen::JsCast;
    use wasm_bindgen::closure::Closure;

    let Some(doc) = web_sys::window().and_then(|w| w.document()) else { return };
    let on_fs = Closure::<dyn FnMut(web_sys::Event)>::new(|_e: web_sys::Event| {
        let Some(w) = web_sys::window() else { return };
        let Some(doc) = w.document() else { return };
        let Ok(kb) = js_sys::Reflect::get(&w.navigator(), &"keyboard".into()) else { return };
        if kb.is_null() || kb.is_undefined() {
            return;
        }
        if doc.fullscreen_element().is_some() {
            if let Ok(lock_fn) = js_sys::Reflect::get(&kb, &"lock".into())
                && let Some(lock_fn) = lock_fn.dyn_ref::<js_sys::Function>()
            {
                let keys = js_sys::Array::new();
                for k in ["KeyW", "KeyT", "KeyN", "KeyR", "Escape"] {
                    keys.push(&k.into());
                }
                let _ = lock_fn.call1(&kb, &keys);
            }
        } else if let Ok(unlock_fn) = js_sys::Reflect::get(&kb, &"unlock".into())
            && let Some(unlock_fn) = unlock_fn.dyn_ref::<js_sys::Function>()
        {
            let _ = unlock_fn.call0(&kb);
        }
    });
    let _ = doc.add_event_listener_with_callback("fullscreenchange", on_fs.as_ref().unchecked_ref());
    on_fs.forget();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clamps_scale_param() {
        assert_eq!(parse_scale(Some("0.95")), Some(0.95));
        assert_eq!(parse_scale(Some("0.2")), Some(0.75));
        assert_eq!(parse_scale(Some("4.0")), Some(1.75));
        assert_eq!(parse_scale(Some("bad")), None);
        assert_eq!(parse_scale(None), None);
    }

    #[test]
    fn tunes_worker_count_and_preview_limit_per_device() {
        assert_eq!(recommended_workers(8, true, false), 2);
        assert_eq!(recommended_workers(8, false, true), 3);
        assert_eq!(recommended_workers(8, false, false), 4);
        assert_eq!(recommended_preview_capacity(true), 2);
        assert_eq!(recommended_preview_limit(true, false, false), 1600);
        assert_eq!(recommended_preview_limit(false, true, false), 1600);
        assert_eq!(recommended_preview_limit(true, false, true), 0);
        assert_eq!(recommended_preview_limit(false, false, false), 0);
    }

    #[test]
    fn right_panel_touch_filter_separates_slider_drags_from_vertical_scrolls() {
        let mut f = RightPanelTouchFilter::default();
        // Horizontal finger drag in right panel (x >= 700): suppresses Touch::Move so slider wins.
        assert!(f.should_keep_touch(0, 760.0, 200.0, Some(700.0), false, false));
        assert!(!f.should_keep_touch(1, 772.0, 203.0, Some(700.0), false, false));
        assert!(!f.should_keep_touch(1, 780.0, 225.0, Some(700.0), false, false));
        assert!(f.should_keep_touch(2, 780.0, 225.0, Some(700.0), false, false));

        // Clear vertical finger swipe in right panel: allows ScrollArea touch scrolling.
        assert!(f.should_keep_touch(0, 760.0, 200.0, Some(700.0), false, false));
        assert!(f.should_keep_touch(1, 762.0, 220.0, Some(700.0), false, false));
        assert!(f.should_keep_touch(2, 762.0, 220.0, Some(700.0), false, false));

        // Apple Pencil / S Pen in right panel: suppresses touch scroll from frame 0.
        assert!(!f.should_keep_touch(0, 760.0, 200.0, Some(700.0), false, true));
        assert!(!f.should_keep_touch(1, 762.0, 220.0, Some(700.0), false, true));
        assert!(f.should_keep_touch(2, 762.0, 220.0, Some(700.0), false, true));
    }

    #[test]
    fn browser_chord_guard_preserves_clipboard_and_ime() {
        assert!(should_prevent_browser_chord("s", "KeyS", true, false, false));
        assert!(should_prevent_browser_chord("z", "KeyZ", true, false, false));
        assert!(!should_prevent_browser_chord("c", "KeyC", true, false, false));
        assert!(!should_prevent_browser_chord("r", "KeyR", true, false, false));
        assert!(should_prevent_fullscreen_chord("w", "KeyW", true, false, false));
    }
}
