//! Tablet optimizations for iPad Pro (Safari + Apple Pencil + Magic Keyboard) and
//! Samsung Galaxy Tab S8 (Chrome / DeX + S Pen + Book Cover Keyboard):
//! - Device-aware render worker count and preview cache sizing to stay well under iPad Safari Jetsam.
//! - `?scale=<0.75..1.75>` UI zoom factor parser.
//! - Keyboard chord guard so Cmd/Ctrl Lightroom shortcuts aren't hijacked by the browser.
//! - Canvas `contextmenu` suppression (S Pen side button / long-press), stylus palm rejection,
//!   Android edge-back guard, and Fullscreen Keyboard Lock (`navigator.keyboard.lock`).

/// Parse optional `?scale=` parameter clamped to `[0.75, 1.75]`.
pub fn parse_scale(val: Option<&str>) -> Option<f32> {
    val.and_then(|s| s.parse::<f32>().ok()).filter(|v| v.is_finite()).map(|v| v.clamp(0.75, 1.75))
}

/// Choose a balanced default Web Worker count for the device so background RAW rendering stays
/// fast without exceeding mobile Safari's per-tab RAM budget (each worker instantiates its own
/// WASM linear memory).
pub fn recommended_workers(cores: usize, is_ios: bool, is_android: bool) -> usize {
    if is_ios {
        // iPad Pro 2020 (6 GB RAM): 2 SIMD workers + main thread keeps peak heap safely under Jetsam.
        cores.saturating_sub(1).clamp(1, 2)
    } else if is_android {
        // Galaxy Tab S8 (8-12 GB RAM, 8 cores): 3 SIMD workers give fast culling/develop with headroom.
        cores.saturating_sub(1).clamp(1, 3)
    } else {
        cores.saturating_sub(1).clamp(1, 4)
    }
}

/// Preview cache slots tuned for 32-bit WASM address space and tablet memory pressure.
pub fn recommended_preview_capacity(is_ios: bool) -> usize {
    if is_ios { 2 } else { 3 }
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

/// Additional chords (`Ctrl+T`, `Ctrl+W`, `Ctrl+N`, `Ctrl+R`) intercepted only while fullscreen
/// (when Android Chrome / Samsung DeX Keyboard Lock hands them to the app).
pub fn should_prevent_fullscreen_chord(key: &str, code: &str, ctrl_or_meta: bool, alt_graph: bool, composing: bool) -> bool {
    if composing || alt_graph || !ctrl_or_meta {
        return false;
    }
    let key_lower = key.to_ascii_lowercase();
    matches!(key_lower.as_str(), "t" | "w" | "n" | "r") || matches!(code, "KeyT" | "KeyW" | "KeyN" | "KeyR")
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
/// - Stylus palm rejection (`touchstart`/`touchmove` prevented while pen is active or just hovered).
/// - Keyboard shortcut protection for Magic Keyboard / Book Cover Keyboard.
/// - Android edge-back gesture guard (`history.pushState` + `popstate`).
/// - Fullscreen Keyboard Lock (`navigator.keyboard.lock`) on Chrome / Samsung DeX.
#[cfg(target_arch = "wasm32")]
pub fn install_tablet_guards(canvas: &web_sys::HtmlCanvasElement) {
    install_contextmenu_guard(canvas);
    install_palm_rejection(canvas);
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
fn install_palm_rejection(canvas: &web_sys::HtmlCanvasElement) {
    use std::cell::Cell;
    use std::rc::Rc;
    use wasm_bindgen::JsCast;
    use wasm_bindgen::closure::Closure;

    let pen_active = Rc::new(Cell::new(false));
    let pen_last_ms = Rc::new(Cell::new(0.0_f64));
    let now_ms = || web_sys::window().and_then(|w| w.performance()).map_or(0.0, |p| p.now());

    // Passive pointermove tracks S Pen / Apple Pencil hover & stroke timestamps at zero latency.
    let passive = web_sys::AddEventListenerOptions::new();
    passive.set_passive(true);

    let on_pen_move = Closure::<dyn FnMut(web_sys::PointerEvent)>::new({
        let pen_last_ms = Rc::clone(&pen_last_ms);
        move |e: web_sys::PointerEvent| {
            if e.pointer_type() == "pen" {
                pen_last_ms.set(now_ms());
            }
        }
    });
    let _ = canvas.add_event_listener_with_callback_and_add_event_listener_options("pointermove", on_pen_move.as_ref().unchecked_ref(), &passive);
    on_pen_move.forget();

    let on_pen_down = Closure::<dyn FnMut(web_sys::PointerEvent)>::new({
        let pen_active = Rc::clone(&pen_active);
        let pen_last_ms = Rc::clone(&pen_last_ms);
        move |e: web_sys::PointerEvent| {
            if e.pointer_type() == "pen" {
                pen_active.set(true);
                pen_last_ms.set(now_ms());
            }
        }
    });
    let _ = canvas.add_event_listener_with_callback_and_add_event_listener_options("pointerdown", on_pen_down.as_ref().unchecked_ref(), &passive);
    on_pen_down.forget();

    for ev_name in ["pointerup", "pointercancel"] {
        let on_pen_up = Closure::<dyn FnMut(web_sys::PointerEvent)>::new({
            let pen_active = Rc::clone(&pen_active);
            let pen_last_ms = Rc::clone(&pen_last_ms);
            move |e: web_sys::PointerEvent| {
                if e.pointer_type() == "pen" {
                    pen_active.set(false);
                    pen_last_ms.set(now_ms());
                }
            }
        });
        let _ = canvas.add_event_listener_with_callback_and_add_event_listener_options(ev_name, on_pen_up.as_ref().unchecked_ref(), &passive);
        on_pen_up.forget();
    }

    // Non-passive capture touch guard cancels palm touches while stylus is active or hovered within 350 ms.
    let non_passive = web_sys::AddEventListenerOptions::new();
    non_passive.set_passive(false);
    non_passive.set_capture(true);
    for ev_name in ["touchstart", "touchmove"] {
        let on_touch = Closure::<dyn FnMut(web_sys::TouchEvent)>::new({
            let pen_active = Rc::clone(&pen_active);
            let pen_last_ms = Rc::clone(&pen_last_ms);
            move |e: web_sys::TouchEvent| {
                let recent_pen = pen_active.get() || (now_ms() - pen_last_ms.get() < 350.0);
                if recent_pen && e.cancelable() {
                    e.prevent_default();
                }
            }
        });
        let _ = canvas.add_event_listener_with_callback_and_add_event_listener_options(ev_name, on_touch.as_ref().unchecked_ref(), &non_passive);
        on_touch.forget();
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
        // egui's hidden text input has zero width/height unless actively editing text; still let
        // browser shortcuts be guarded on canvas chords because Ctrl+S/O/Z shouldn't trigger browser menus.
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
    fn tunes_worker_count_per_device() {
        assert_eq!(recommended_workers(8, true, false), 2);
        assert_eq!(recommended_workers(8, false, true), 3);
        assert_eq!(recommended_workers(8, false, false), 4);
        assert_eq!(recommended_workers(1, true, false), 1);
        assert_eq!(recommended_preview_capacity(true), 2);
        assert_eq!(recommended_preview_capacity(false), 3);
    }

    #[test]
    fn browser_chord_guard_preserves_clipboard_and_ime() {
        assert!(should_prevent_browser_chord("s", "KeyS", true, false, false));
        assert!(should_prevent_browser_chord("z", "KeyZ", true, false, false));
        assert!(should_prevent_browser_chord("=", "Equal", true, false, false));
        assert!(!should_prevent_browser_chord("c", "KeyC", true, false, false));
        assert!(!should_prevent_browser_chord("v", "KeyV", true, false, false));
        assert!(!should_prevent_browser_chord("r", "KeyR", true, false, false));
        assert!(!should_prevent_browser_chord("s", "KeyS", false, false, false));
        assert!(!should_prevent_browser_chord("s", "KeyS", true, true, false));
        assert!(!should_prevent_browser_chord("s", "KeyS", true, false, true));
        assert!(should_prevent_fullscreen_chord("w", "KeyW", true, false, false));
        assert!(should_prevent_fullscreen_chord("t", "KeyT", true, false, false));
    }
}
