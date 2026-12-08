//! Studio darkroom visual theme & custom single-row photographic sliders (`retusz-app`).
//! Compact 23px single-row sliders with authentic colour gradient rails, crisp white thumbs,
//! fixed 54px tabular monospace readouts (zero widget jumping — Hard Rule #6), and 1-click section reset.
//! Author: Jack4B.

use eframe::egui;

pub const BG_CANVAS: egui::Color32 = egui::Color32::from_rgb(16, 17, 21);
pub const BG_PANEL: egui::Color32 = egui::Color32::from_rgb(24, 26, 32);
pub const BG_CARD: egui::Color32 = egui::Color32::from_rgb(31, 34, 42);
pub const BG_ELEVATED: egui::Color32 = egui::Color32::from_rgb(40, 44, 54);
pub const BORDER_SUBTLE: egui::Color32 = egui::Color32::from_rgb(52, 56, 68);
pub const ACCENT_GOLD: egui::Color32 = egui::Color32::from_rgb(235, 168, 52);
pub const ACCENT_TEAL: egui::Color32 = egui::Color32::from_rgb(76, 185, 170);
pub const TEXT_PRIMARY: egui::Color32 = egui::Color32::from_rgb(236, 238, 244);
pub const TEXT_MUTED: egui::Color32 = egui::Color32::from_rgb(148, 154, 168);
pub const FLAG_PICK: egui::Color32 = egui::Color32::from_rgb(92, 206, 132);
pub const FLAG_REJECT: egui::Color32 = egui::Color32::from_rgb(228, 92, 96);

/// Configure the native darkroom studio palette, spacing, and Polish Unicode typography for `egui`.
pub fn apply_studio_visuals(ctx: &egui::Context) {
    let mut visuals = egui::Visuals::dark();
    visuals.panel_fill = BG_PANEL;
    visuals.window_fill = BG_PANEL;
    visuals.extreme_bg_color = BG_CANVAS;
    visuals.faint_bg_color = BG_CARD;
    visuals.widgets.noninteractive.bg_fill = BG_CARD;
    visuals.widgets.noninteractive.bg_stroke = egui::Stroke::new(1.0_f32, BORDER_SUBTLE);
    visuals.widgets.noninteractive.fg_stroke = egui::Stroke::new(1.0_f32, TEXT_PRIMARY);
    visuals.widgets.inactive.bg_fill = BG_ELEVATED;
    visuals.widgets.inactive.bg_stroke = egui::Stroke::new(1.0_f32, BORDER_SUBTLE);
    visuals.widgets.inactive.fg_stroke = egui::Stroke::new(1.0_f32, TEXT_PRIMARY);
    visuals.widgets.inactive.rounding = egui::Rounding::same(5.0);
    visuals.widgets.hovered.bg_fill = egui::Color32::from_rgb(54, 59, 73);
    visuals.widgets.hovered.bg_stroke = egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(92, 98, 118));
    visuals.widgets.hovered.fg_stroke = egui::Stroke::new(1.0_f32, egui::Color32::WHITE);
    visuals.widgets.hovered.rounding = egui::Rounding::same(5.0);
    visuals.widgets.active.bg_fill = egui::Color32::from_rgb(76, 62, 34);
    visuals.widgets.active.fg_stroke = egui::Stroke::new(1.0_f32, egui::Color32::WHITE);
    visuals.widgets.active.rounding = egui::Rounding::same(5.0);
    visuals.selection.bg_fill = egui::Color32::from_rgb(56, 46, 26);
    visuals.selection.stroke = egui::Stroke::new(1.2_f32, ACCENT_GOLD);
    visuals.window_rounding = egui::Rounding::same(8.0);
    visuals.menu_rounding = egui::Rounding::same(6.0);
    ctx.set_visuals(visuals);

    let mut style = (*ctx.style()).clone();
    style.spacing.item_spacing = egui::vec2(6.0, 4.0);
    style.spacing.button_padding = egui::vec2(8.0, 4.0);
    ctx.set_style(style);

    // Load crisp system sans-serif font with full Polish (ą ć ę ł ń ó ś ź ż) + technical symbol coverage
    let font_candidates = [
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ];
    for fp in font_candidates {
        if let Ok(bytes) = std::fs::read(fp) {
            let mut fonts = egui::FontDefinitions::default();
            fonts.font_data.insert(
                "studio_ui_font".to_owned(),
                std::sync::Arc::new(egui::FontData::from_owned(bytes)),
            );
            fonts
                .families
                .entry(egui::FontFamily::Proportional)
                .or_default()
                .insert(0, "studio_ui_font".to_owned());
            ctx.set_fonts(fonts);
            break;
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub enum SliderFmt {
    SignedPct,   // -100 .. +100
    UnsignedPct, // 0 .. 100
    Ev,          // +0.25 EV
    Degrees,     // +2.5°
}

#[derive(Debug, Clone, Copy)]
pub enum RailStyle {
    Neutral,
    Temperature, // Cool blue <-> Warm amber
    Tint,        // Green <-> Magenta
    Vibrance,    // Muted gray <-> Vivid gold
    SkinHue,     // Rose <-> Golden peach
    SplitTone,   // Cool steel blue <-> Warm golden amber
}

fn lerp_c32(a: egui::Color32, b: egui::Color32, t: f32) -> egui::Color32 {
    let t = t.clamp(0.0, 1.0);
    egui::Color32::from_rgb(
        (a.r() as f32 + (b.r() as f32 - a.r() as f32) * t) as u8,
        (a.g() as f32 + (b.g() as f32 - a.g() as f32) * t) as u8,
        (a.b() as f32 + (b.b() as f32 - a.b() as f32) * t) as u8,
    )
}

/// Result of a single-row darkroom studio slider interaction.
pub struct SliderResult {
    pub changed: bool,
    pub committed: bool,
    pub dragging: bool,
    pub hovered: bool,
}

/// Compact 23px single-row studio slider:
/// `[ Label (126px) ] [ 3px colour/neutral rail + crisp 11px white knob ] [ 54px right-aligned mono readout ]`
/// Double-clicking label, track, or value resets to `default`.
#[allow(clippy::too_many_arguments)]
pub fn studio_slider_styled(
    ui: &mut egui::Ui,
    label: &str,
    val: &mut f32,
    range: std::ops::RangeInclusive<f32>,
    default: f32,
    fmt: SliderFmt,
    rail: RailStyle,
) -> SliderResult {
    let mut changed = false;
    let mut committed = false;
    let mut dragging = false;
    let mut hovered = false;

    let min_v = *range.start();
    let max_v = *range.end();
    let span = (max_v - min_v).max(1e-6);
    let active = (*val - default).abs() > 1e-3;

    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;

        // 1. Fixed-width left-aligned label (122px)
        let lbl_col = if active { ACCENT_GOLD } else { TEXT_PRIMARY };
        let lbl = ui
            .allocate_ui_with_layout(
                egui::vec2(122.0, 21.0),
                egui::Layout::left_to_right(egui::Align::Center),
                |ui| {
                    ui.add(
                        egui::Label::new(egui::RichText::new(label).size(11.8).color(lbl_col))
                            .truncate()
                            .sense(egui::Sense::click()),
                    )
                },
            )
            .inner;
        hovered |= lbl.hovered();

        // 2. Custom-painted thin track + crisp circular white thumb
        let track_w = (ui.available_width() - 60.0).max(90.0);
        let (rect, resp) = ui.allocate_exact_size(egui::vec2(track_w, 21.0), egui::Sense::click_and_drag());
        hovered |= resp.hovered();

        let pad = 6.0f32;
        let x0 = rect.left() + pad;
        let x1 = rect.right() - pad;
        let rw = (x1 - x0).max(1.0);
        let cy = rect.center().y;

        let is_dragged = resp.dragged();
        dragging = is_dragged;

        if resp.double_clicked() || lbl.double_clicked() {
            *val = default;
            changed = true;
            committed = true;
            dragging = false;
        } else if is_dragged || resp.drag_started() || resp.clicked() {
            let fine = ui.input(|i| i.modifiers.shift);
            if fine && is_dragged {
                let dx = resp.drag_delta().x;
                if dx.abs() > 0.0 {
                    let nv = (*val + (dx / rw) * span * 0.25).clamp(min_v, max_v);
                    if (nv - *val).abs() > 1e-5 {
                        *val = nv;
                        changed = true;
                    }
                }
            } else if let Some(pos) = resp.interact_pointer_pos() {
                let t = ((pos.x - x0) / rw).clamp(0.0, 1.0);
                let nv = min_v + t * span;
                if (nv - *val).abs() > 1e-5 {
                    *val = nv;
                    changed = true;
                }
            }
        }
        if resp.drag_stopped() {
            committed = true;
            dragging = false;
        }

        let painter = ui.painter_at(rect.expand(2.0));
        let rail_h = 3.0f32;
        let rail_rect = egui::Rect::from_min_max(
            egui::pos2(x0, cy - rail_h * 0.5),
            egui::pos2(x1, cy + rail_h * 0.5),
        );

        // Paint rail (either subtle photographic gradient or clean dark rail with default-to-val gold accent)
        match rail {
            RailStyle::Neutral => {
                painter.rect_filled(rail_rect, 1.5, egui::Color32::from_rgb(56, 61, 74));
                let t_def = ((default - min_v) / span).clamp(0.0, 1.0);
                let t_cur = ((*val - min_v) / span).clamp(0.0, 1.0);
                let fa = x0 + t_def.min(t_cur) * rw;
                let fb = x0 + t_def.max(t_cur) * rw;
                if fb - fa > 0.5 {
                    painter.rect_filled(
                        egui::Rect::from_min_max(egui::pos2(fa, cy - rail_h * 0.5), egui::pos2(fb, cy + rail_h * 0.5)),
                        1.5,
                        ACCENT_GOLD,
                    );
                }
            }
            _ => {
                let (c_left, c_mid, c_right) = match rail {
                    RailStyle::Temperature => (
                        egui::Color32::from_rgb(66, 134, 224),
                        egui::Color32::from_rgb(96, 100, 110),
                        egui::Color32::from_rgb(235, 168, 52),
                    ),
                    RailStyle::Tint => (
                        egui::Color32::from_rgb(76, 186, 118),
                        egui::Color32::from_rgb(96, 100, 110),
                        egui::Color32::from_rgb(214, 98, 182),
                    ),
                    RailStyle::Vibrance => (
                        egui::Color32::from_rgb(84, 88, 98),
                        egui::Color32::from_rgb(138, 128, 96),
                        egui::Color32::from_rgb(235, 168, 52),
                    ),
                    RailStyle::SkinHue => (
                        egui::Color32::from_rgb(214, 112, 116),
                        egui::Color32::from_rgb(192, 152, 126),
                        egui::Color32::from_rgb(232, 186, 98),
                    ),
                    RailStyle::SplitTone => (
                        egui::Color32::from_rgb(74, 132, 208),
                        egui::Color32::from_rgb(92, 96, 106),
                        egui::Color32::from_rgb(228, 156, 68),
                    ),
                    RailStyle::Neutral => unreachable!(),
                };
                let segs = 14usize;
                for s in 0..segs {
                    let t0 = s as f32 / segs as f32;
                    let t1 = (s + 1) as f32 / segs as f32;
                    let tm = 0.5 * (t0 + t1);
                    let col = if tm < 0.5 {
                        lerp_c32(c_left, c_mid, tm * 2.0)
                    } else {
                        lerp_c32(c_mid, c_right, (tm - 0.5) * 2.0)
                    };
                    painter.rect_filled(
                        egui::Rect::from_min_max(
                            egui::pos2(x0 + t0 * rw, cy - rail_h * 0.5),
                            egui::pos2(x0 + t1 * rw + 0.5, cy + rail_h * 0.5),
                        ),
                        1.0,
                        col,
                    );
                }
            }
        }

        // Subtle tick at default position
        let t_def = ((default - min_v) / span).clamp(0.0, 1.0);
        let dx = x0 + t_def * rw;
        painter.line_segment(
            [egui::pos2(dx, cy - 4.0), egui::pos2(dx, cy + 4.0)],
            egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(92, 98, 112)),
        );

        // Crisp white circular studio thumb (gold ring when hovered/dragged)
        let t_cur = ((*val - min_v) / span).clamp(0.0, 1.0);
        let kx = x0 + t_cur * rw;
        let krad = if resp.hovered() || resp.dragged() { 6.0 } else { 5.2 };
        painter.circle_filled(egui::pos2(kx, cy), krad + 1.0, egui::Color32::from_rgba_unmultiplied(0, 0, 0, 140));
        painter.circle_filled(egui::pos2(kx, cy), krad, egui::Color32::from_rgb(242, 244, 248));
        if resp.hovered() || resp.dragged() || active {
            painter.circle_stroke(
                egui::pos2(kx, cy),
                krad,
                egui::Stroke::new(1.2_f32, if resp.hovered() || resp.dragged() { ACCENT_GOLD } else { BORDER_SUBTLE }),
            );
        }

        // 3. Fixed-width right-aligned monospace value box (54px)
        let txt = match fmt {
            SliderFmt::Ev => format!("{:+.2}", *val),
            SliderFmt::SignedPct => {
                let iv = (*val * 100.0).round() as i32;
                if iv == 0 { "0".into() } else { format!("{iv:+}") }
            }
            SliderFmt::UnsignedPct => format!("{:.0}%", *val * 100.0),
            SliderFmt::Degrees => format!("{:+.1}°", *val),
        };
        let val_col = if active { ACCENT_GOLD } else { TEXT_MUTED };
        let val_lbl = ui
            .allocate_ui_with_layout(
                egui::vec2(54.0, 21.0),
                egui::Layout::right_to_left(egui::Align::Center),
                |ui| {
                    ui.add(
                        egui::Label::new(egui::RichText::new(txt).monospace().size(11.3).color(val_col))
                            .sense(egui::Sense::click()),
                    )
                },
            )
            .inner;
        hovered |= val_lbl.hovered();
        if val_lbl.double_clicked() {
            *val = default;
            changed = true;
            committed = true;
        }
    });

    SliderResult { changed, committed, dragging, hovered }
}

/// Convenience neutral-rail slider wrapper.
#[allow(dead_code)]
pub fn studio_slider(
    ui: &mut egui::Ui,
    label: &str,
    val: &mut f32,
    range: std::ops::RangeInclusive<f32>,
    default: f32,
    fmt: SliderFmt,
) -> (bool, bool) {
    let r = studio_slider_styled(ui, label, val, range, default, fmt, RailStyle::Neutral);
    (r.changed, r.committed)
}

/// Accordion header with active-adjustment badge (`• N`), single-click toggle, and 1-click `↺` section reset.
/// Returns `true` if the user clicked the reset button `↺`.
pub fn accordion_header_ex(
    ui: &mut egui::Ui,
    title: &str,
    active_count: usize,
    is_open: &mut bool,
    accent: Option<egui::Color32>,
) -> bool {
    let arrow = if *is_open { "▾" } else { "▸" };
    let title_col = accent.unwrap_or(TEXT_PRIMARY);
    let mut reset_clicked = false;
    egui::Frame::none()
        .fill(BG_CARD)
        .stroke(egui::Stroke::new(1.0_f32, BORDER_SUBTLE))
        .rounding(6.0)
        .inner_margin(egui::Margin::symmetric(8.0, 5.0))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                let resp = ui.add(
                    egui::Label::new(
                        egui::RichText::new(format!("{arrow}  {title}"))
                            .strong()
                            .size(12.6)
                            .color(title_col),
                    )
                    .sense(egui::Sense::click()),
                );
                if resp.clicked() {
                    *is_open = !*is_open;
                }
                if active_count > 0 {
                    ui.label(
                        egui::RichText::new(format!("• {active_count}"))
                            .strong()
                            .size(11.3)
                            .color(ACCENT_GOLD),
                    );
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui
                        .add(
                            egui::Button::new(egui::RichText::new("↺").size(12.0).color(TEXT_MUTED))
                                .frame(false),
                        )
                        .on_hover_text(format!("Wyzeruj sekcję „{title}”"))
                        .clicked()
                    {
                        reset_clicked = true;
                    }
                });
            });
        });
    reset_clicked
}
