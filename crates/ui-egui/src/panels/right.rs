//! The right-hand panel next to the tool strip: Edit, Crop, Remove, Masking, Red Eye, Info,
//! Keywords, Versions, Activity, Bursts.

use egui::{Align2, Rect, Sense, pos2, vec2};
use lightcraft_catalog::PhotoId;
use serde_json::json;

use crate::LightcraftApp;
use crate::icons::{Icon, paint};
use crate::state::RightPanel;
use crate::theme::Tokens;
use crate::widgets::{divider, register, slider, text_button, text_button_quiet};

mod crop;
mod history;
mod info;
mod keywords;

#[cfg(test)]
pub(crate) use crop::aspect_label;
use crop::{crop, red_eye, remove};
pub(crate) use crop::{tool_overlay_options, upright_note};
#[cfg(test)]
use history::{HistoryRow, history_row, short_time};
use history::{activity, versions};
use info::info;
#[cfg(test)]
pub(crate) use info::mixed_meta;
pub(crate) use keywords::forget_stale_enter_keywords;
use keywords::keywords;

/// Scroll source that disables egui's built-in `DragScroll::OnTouch` background drag widget
/// (`id.with("area")`, `Sense::DRAG`). On touchscreens, that raw egui drag-only widget covers the
/// whole scroll area and causes `craft::ui`'s press arbiter (`drag_elsewhere`) to strip
/// `Sense::DRAG` from every slider, dial, and scrub inside the panel, leaving only clicks.
pub(crate) const TOUCH_SAFE_SCROLL: egui::scroll_area::ScrollSource = egui::scroll_area::ScrollSource {
    scroll_bar: true,
    drag: egui::scroll_area::DragScroll::Never,
    mouse_wheel: true,
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum TouchScrollMode {
    #[default]
    Idle,
    Pending,
    Control,
    Scrolling,
}

#[derive(Clone, Copy, Debug, Default)]
struct TouchScrollState {
    panel: Option<RightPanel>,
    touch_id: Option<egui::TouchId>,
    origin: egui::Pos2,
    last_y: f32,
    last_t: f64,
    mode: TouchScrollMode,
    velocity_y: f32,
    last_frame_t: f64,
    last_frame_nr: u64,
}

/// Whether `pos` lies inside a 2D draggable control (Tone Curve or Color Grading wheel) whose
/// vertical drag edits the photo rather than scrolling the panel.
fn on_2d_control(app: &LightcraftApp, pos: egui::Pos2) -> bool {
    app.widgets
        .iter()
        .any(|(id, rect)| (id == "curve" || id.starts_with("wheel:")) && rect.expand(6.0).contains(pos))
}

/// Smart directional vertical touch scroll + inertial fling for panels/dialogs using
/// [`TOUCH_SAFE_SCROLL`]. Horizontal drags lock immediately to `Control` (zero scroll interference
/// with sliders); vertical drags lock to `Scrolling` and cleanly cancel any accidental slider press.
pub(crate) fn step_touch_scroll(
    ctx: &egui::Context,
    key: egui::Id,
    panel: Option<RightPanel>,
    scroll_rect: Rect,
    control_busy: bool,
    on_2d: impl Fn(egui::Pos2) -> bool,
) -> (f32, bool) {
    let frame_nr = ctx.cumulative_frame_nr();
    // Read all egui input BEFORE touching `ctx.data_mut` (nested locks deadlock native RwLock).
    let (touches, now, dt, multi_touch) = ctx.input(|i| {
        let touches: Vec<(egui::TouchId, egui::TouchPhase, egui::Pos2)> = i
            .events
            .iter()
            .filter_map(|e| match *e {
                egui::Event::Touch { id, phase, pos, .. } => Some((id, phase, pos)),
                _ => None,
            })
            .collect();
        (touches, i.time, i.stable_dt.clamp(1.0 / 240.0, 0.05), i.multi_touch().is_some())
    });

    let mut state = ctx.data(|d| d.get_temp::<TouchScrollState>(key)).unwrap_or_default();
    if state.last_frame_nr == frame_nr {
        return (0.0, false);
    }
    state.last_frame_nr = frame_nr;

    if state.panel != panel {
        state.panel = panel;
        state.touch_id = None;
        state.mode = TouchScrollMode::Idle;
        state.velocity_y = 0.0;
    }

    let mut scroll_dy = 0.0_f32;
    let mut cancel_control = false;

    if multi_touch {
        state.touch_id = None;
        state.mode = TouchScrollMode::Idle;
        state.velocity_y = 0.0;
    } else {
        for (id, phase, pos) in touches {
            match phase {
                egui::TouchPhase::Start => {
                    if state.touch_id.is_none() && scroll_rect.contains(pos) {
                        state.touch_id = Some(id);
                        state.origin = pos;
                        state.last_y = pos.y;
                        state.last_t = now;
                        state.velocity_y = 0.0;
                        state.mode = if control_busy || on_2d(pos) {
                            TouchScrollMode::Control
                        } else {
                            TouchScrollMode::Pending
                        };
                    }
                }
                egui::TouchPhase::Move if state.touch_id == Some(id) => {
                    let dx = (pos.x - state.origin.x).abs();
                    let dy = (pos.y - state.origin.y).abs();
                    match state.mode {
                        TouchScrollMode::Pending => {
                            if dx >= 4.0 && dx >= dy * 0.85 {
                                state.mode = TouchScrollMode::Control;
                            } else if dy >= 12.0 && dy > dx * 1.4 {
                                state.mode = TouchScrollMode::Scrolling;
                                cancel_control = true;
                                let step_dy = pos.y - state.origin.y;
                                scroll_dy += step_dy;
                                let step_dt = (now - state.last_t).max(0.004) as f32;
                                state.velocity_y = (step_dy / step_dt).clamp(-4000.0, 4000.0);
                                state.last_y = pos.y;
                                state.last_t = now;
                            }
                        }
                        TouchScrollMode::Scrolling => {
                            let step_dy = pos.y - state.last_y;
                            scroll_dy += step_dy;
                            let step_dt = (now - state.last_t).max(0.004) as f32;
                            let inst_v = (step_dy / step_dt).clamp(-4500.0, 4500.0);
                            state.velocity_y = state.velocity_y * 0.55 + inst_v * 0.45;
                            state.last_y = pos.y;
                            state.last_t = now;
                            if control_busy {
                                cancel_control = true;
                            }
                        }
                        TouchScrollMode::Control | TouchScrollMode::Idle => {}
                    }
                }
                egui::TouchPhase::End | egui::TouchPhase::Cancel if state.touch_id == Some(id) => {
                    if state.mode != TouchScrollMode::Scrolling || (now - state.last_t) > 0.12 {
                        state.velocity_y = 0.0;
                    }
                    state.touch_id = None;
                    state.mode = TouchScrollMode::Idle;
                }
                _ => {}
            }
        }
    }

    if state.touch_id.is_none() && state.velocity_y.abs() > 12.0 {
        let step_dt = if state.last_frame_t > 0.0 && now > state.last_frame_t {
            ((now - state.last_frame_t) as f32).clamp(1.0 / 240.0, 0.05)
        } else {
            dt
        };
        scroll_dy += state.velocity_y * step_dt;
        state.velocity_y *= (-step_dt * 7.5).exp();
        if state.velocity_y.abs() <= 12.0 {
            state.velocity_y = 0.0;
        } else {
            ctx.request_repaint();
        }
    }
    state.last_frame_t = now;
    ctx.data_mut(|d| d.insert_temp(key, state));

    if cancel_control {
        craft::ui::runtime::drag::cancel(ctx, craft::behavior::CancelReason::HostChanged);
        craft::ui::runtime::edit::cancel_all(ctx, craft::behavior::CancelReason::HostChanged);
        ctx.stop_dragging();
    }
    (scroll_dy, cancel_control)
}

/// The right column's scroll area for `panel`: one per panel, the same with or without a selected photo (the
/// Keywords panel shows its list either way).
fn scroll_salt(panel: RightPanel) -> (&'static str, RightPanel) {
    ("right-scroll", panel)
}

pub fn show(app: &mut LightcraftApp, ui: &mut egui::Ui) {
    let t = Tokens::get(ui.ctx());
    let panel_rect = ui.max_rect();
    let frame = egui::Frame::NONE.fill(t.chrome).stroke(egui::Stroke::new(1.0, t.divider));
    frame.show(ui, |ui| {
        // the bursts are the view's, not a photo's: they are there without a selection
        if app.ui.right == RightPanel::Bursts {
            super::bursts::show(app, ui);
            return;
        }
        // (taken on every pass the panel is drawn; one from earlier than the pass before is forgotten)
        // (a sizing or measuring run in the pass leaves it for the real draw, which would else find it gone)
        let held = if ui.is_sizing_pass() || craft::ui::runtime::measure::active(ui.ctx()) { None } else { held_offset(ui.ctx()) };
        let Some(id) = app.session.active() else {
            // the Keyword List is the library's, not a photo's: it is there without a selection
            if app.ui.right == RightPanel::Keywords {
                // (without a selection there is no Add keyword box for Add Keywords to put the cursor in)
                app.ui.focus_keywords = None;
                let touch_mode = cfg!(target_os = "android") || ui.ctx().input(|i| i.has_touch_screen());
                let scroll_rect = ui.available_rect_before_wrap();
                let real_pass = !(ui.is_sizing_pass() || craft::ui::runtime::measure::active(ui.ctx()));
                let touch_dy = if touch_mode && real_pass {
                    step_touch_scroll(ui.ctx(), egui::Id::unique("lc-right-touch-scroll"), Some(RightPanel::Keywords), scroll_rect, false, |_| false)
                        .0
                } else {
                    0.0
                };
                let mut kw_area = egui::ScrollArea::vertical().id_salt(scroll_salt(RightPanel::Keywords)).auto_shrink([false, false]);
                if touch_mode {
                    kw_area = kw_area.scroll_source(TOUCH_SAFE_SCROLL);
                }
                kw_area.show(ui, |ui| {
                    if touch_dy != 0.0 {
                        ui.scroll_with_delta_animation(vec2(0.0, touch_dy), egui::style::ScrollAnimation::none());
                    }
                    ui.spacing_mut().item_spacing.y = 0.0;
                    if fold_header(app, ui, "keywording", "Keywords") {
                        padded(ui, |ui| {
                            ui.label(egui::RichText::new(crate::i18n::tr("Select photos to give them keywords.")).color(t.text_dim));
                        });
                    }
                    super::keyword_list::show(app, ui);
                });
                return;
            }
            if app.ui.right == RightPanel::Info && !super::empty_library::shown(&app.session) {
                header(ui, "Info");
                let any_gps = lightcraft_engine::cmd::geocode::has_usable_gps(&app.session, &app.session.selected());
                padded(ui, |ui| super::locations::controls(app, ui, any_gps));
                return;
            }
            let r = ui.max_rect();
            // the panel's frame goes round the whole panel, as it does round a photo's tools: with nothing allocated it
            // drew its border round an empty rect, a stray dot under the tab
            ui.allocate_rect(r, egui::Sense::hover());
            // every tab (Edit, Info, Versions…) says it: nothing to show until photos come in
            if super::empty_library::shown(&app.session) {
                super::empty_message(ui, r, "No photos yet", "Import photos to get started");
            } else {
                super::empty_message(ui, r, "No photo selected", "Select a photo to edit");
            }
            return;
        };
        // the Edit panel's histogram stays above its sliders as they scroll (#2679)
        if app.ui.right == RightPanel::Edit && app.ui.histogram {
            ui.spacing_mut().item_spacing.y = 0.0;
            super::edit::histogram(app, ui, id);
        }
        // under it, also above the scrolling sliders: the values of the pixel under the pointer
        // (Window ▸ Pixel Values) and the scope chosen in Window ▸ Vectorscope
        if app.ui.right == RightPanel::Edit {
            ui.spacing_mut().item_spacing.y = 0.0;
            super::scopes::request_frame(app, ui, id);
            if app.ui.pixel_values {
                super::pixel_values::show(app, ui, id);
            }
            super::scopes::show(app, ui, id);
        }
        // each panel keeps its own scroll position: Edit is where it was after Masking or Crop
        let touch_mode = cfg!(target_os = "android") || ui.ctx().input(|i| i.has_touch_screen());
        let scroll_rect = ui.available_rect_before_wrap();
        let real_pass = !(ui.is_sizing_pass() || craft::ui::runtime::measure::active(ui.ctx()));
        let touch_dy = if touch_mode && real_pass {
            let busy = app.session.interaction.is_some() || app.ui.dragging_control.is_some();
            let (dy, cancel_develop) = step_touch_scroll(
                ui.ctx(),
                egui::Id::unique("lc-right-touch-scroll"),
                Some(app.ui.right),
                scroll_rect,
                busy,
                |pos| on_2d_control(app, pos),
            );
            if cancel_develop && (app.ui.dragging_control.is_some() || app.session.interaction.is_some()) {
                let _ = app.run("develop.cancelInteraction", json!({}));
                app.ui.dragging_control = None;
                app.ui.dragging_interaction = None;
            }
            dy
        } else {
            0.0
        };
        let mut area = egui::ScrollArea::vertical().id_salt(scroll_salt(app.ui.right)).auto_shrink([false, false]);
        if touch_mode {
            area = area.scroll_source(TOUCH_SAFE_SCROLL);
        }
        if let Some(offset) = held {
            area = area.vertical_scroll_offset(offset);
        }
        // (where the pass starts: by its end egui may have pulled a shrunken panel's offset back)
        let area_id = ui.data(|d| d.get_temp::<egui::Id>(egui::Id::unique(AREA)));
        let ended = ui.data(|d| d.get_temp::<f32>(egui::Id::unique(ENDED)));
        let start = held.or(ended).or_else(|| area_id.and_then(|a| egui::scroll_area::State::load(ui.ctx(), a)).map(|s| s.clamped_offset().y));
        // (only a real pass says where it started: a sizing or measuring run in the next pass would write the offset
        // the last pass ended at, which egui has already pulled back as the content shrank, and the hold would count that
        // change twice)
        if real_pass {
            ui.data_mut(|d| match start {
                Some(o) => {
                    d.insert_temp(egui::Id::unique(OFFSET), o);
                }
                None => d.remove::<f32>(egui::Id::unique(OFFSET)),
            });
        }
        let scrolled = area.show(ui, |ui| {
            if touch_dy != 0.0 {
                ui.scroll_with_delta_animation(vec2(0.0, touch_dy), egui::style::ScrollAnimation::none());
            }
            ui.spacing_mut().item_spacing.y = 0.0;
            match app.ui.right {
                RightPanel::Edit => super::edit::show(app, ui, id),
                RightPanel::Profiles => super::profiles::show(app, ui, id),
                RightPanel::Crop => crop(app, ui, id),
                RightPanel::Remove => remove(app, ui, id),
                RightPanel::Masking => super::masking::show_in_panel(app, ui, id, panel_rect),
                RightPanel::RedEye => red_eye(app, ui, id),
                RightPanel::Negative => super::negative::show(app, ui, id),
                RightPanel::Info => info(app, ui, id),
                RightPanel::Keywords => keywords(app, ui, id),
                RightPanel::Versions => versions(app, ui, id),
                RightPanel::Activity => activity(app, ui, id),
                RightPanel::Bursts | RightPanel::None => {}
            }
            // Tab and focus requests keep the focused control in view
            super::scroll_focus::reveal_focus(ui, egui::Id::unique("right-scroll-focus"));
        });
        ui.data_mut(|d| d.insert_temp(egui::Id::unique(AREA), scrolled.id));
        // (the offset this real pass ended at: the next pass holds from it, not from the state a sizing or
        // measuring run in between may already have pulled back as the content shrank)
        if !(ui.is_sizing_pass() || craft::ui::runtime::measure::active(ui.ctx())) {
            ui.data_mut(|d| d.insert_temp(egui::Id::unique(ENDED), scrolled.state.clamped_offset().y));
        }
    });
}

/// The panel's scroll area, its offset as the last pass started, and how far
/// [`hold_list_in_place`] asks it to move.
const AREA: &str = "right-scroll-id";
const OFFSET: &str = "right-scroll-offset";
const HOLD: &str = "right-scroll-hold";
const ENDED: &str = "right-scroll-ended";

/// Where [`hold_list_in_place`] holds the panel: its offset as the pass before started, moved by as much as
/// the Keywords box grew. Set on the scroll area as it starts, so the pass drawn again shows the list
/// in place (a scroll asked for during a pass only lands a frame later).
fn held_offset(ctx: &egui::Context) -> Option<f32> {
    let (grew, asked) = ctx.data_mut(|d| d.remove_temp::<(f32, u64)>(egui::Id::unique(HOLD)))?;
    if asked.checked_add(1) != Some(ctx.cumulative_pass_nr()) {
        return None;
    }
    let offset = ctx.data(|d| d.get_temp::<f32>(egui::Id::unique(OFFSET)))?;
    Some((offset + grew).max(0.0)).filter(|o| o.is_finite())
}

pub fn header(ui: &mut egui::Ui, title: &str) {
    let t = Tokens::get(ui.ctx());
    let title = crate::i18n::tr(title);
    let (r, response) = ui.allocate_exact_size(vec2(ui.available_width(), 46.0), Sense::hover());
    ui.painter().text(
        pos2(r.left() + 24.0, r.center().y + 2.0),
        Align2::LEFT_CENTER,
        title,
        Tokens::role(ui, craft::theme::TypeRole::Heading),
        t.text,
    );
    response.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Label, true, title));
    // Keep the label's bounds, and expose the title as a heading with a single spoken name.
    ui.ctx().accesskit_node_builder(response.id, |node| {
        node.set_role(egui::accesskit::Role::Heading);
        node.set_level(2);
        node.clear_value();
        node.set_label(title);
    });
}

/// A panel title that folds its section shut and open again (`section:{id}`; kept in
/// [`crate::state::UiState::folded_sections`]). Says whether the section is open.
pub fn fold_header(app: &mut LightcraftApp, ui: &mut egui::Ui, id: &str, title: &str) -> bool {
    let (_, r) = ui.allocate_space(vec2(ui.available_width(), 46.0));
    let title = crate::i18n::tr(title);
    let resp = crate::panels::detail::host::target(ui, ("fold-header", id), r, crate::panels::detail::host::Target::new(title));
    fold_title(app, ui, id, r, &resp, title)
}

/// [`fold_header`] for a title whose room is already taken (`r`, answering as `resp`).
pub fn fold_title(app: &mut LightcraftApp, ui: &egui::Ui, id: &str, r: Rect, resp: &egui::Response, title: &str) -> bool {
    let t = Tokens::get(ui.ctx());
    let open = !app.ui.section_folded(id);
    crate::widgets::announce_disclosure(resp, true, open, title);
    register(ui, format!("section:{id}"), r);
    let p = ui.painter();
    if resp.hovered() {
        p.rect_filled(r, 0.0, t.chrome.gamma_multiply(1.06));
    }
    if resp.has_focus() {
        p.rect_stroke(r.shrink(2.0), 4.0, egui::Stroke::new(1.5, t.accent), egui::StrokeKind::Inside);
    }
    p.text(pos2(r.left() + 24.0, r.center().y + 2.0), Align2::LEFT_CENTER, title, Tokens::role(ui, craft::theme::TypeRole::Heading), t.text);
    let chevron = Rect::from_center_size(pos2(r.right() - 30.0, r.center().y + 2.0), vec2(14.0, 14.0));
    paint(p, chevron, if open { Icon::ChevronDown } else { Icon::ChevronRight }, t.icon);
    if craft::ui::contract::clicked(resp) {
        app.ui.toggle_folded(id);
    }
    open
}

pub fn label_row(ui: &mut egui::Ui, label: &str, value: &str) {
    let t = Tokens::get(ui.ctx());
    let (r, _) = ui.allocate_exact_size(vec2(ui.available_width(), 24.0), Sense::hover());
    ui.painter().text(pos2(r.left() + 24.0, r.center().y), Align2::LEFT_CENTER, crate::i18n::tr(label), t.font(12.5), t.text_dim);
    ui.painter().text(pos2(r.left() + 110.0, r.center().y), Align2::LEFT_CENTER, value, t.font(12.5), t.text_label);
}

fn padded(ui: &mut egui::Ui, add: impl FnOnce(&mut egui::Ui)) {
    egui::Frame::NONE.inner_margin(egui::Margin { left: 24, right: 22, top: 6, bottom: 6 }).show(ui, add);
}

#[cfg(test)]
mod tests;
