//! Studio dark visual theme & fixed-width stable slider/badge widgets (`retusz-app`).
//! Fixed-width value boxes guarantee zero widget jumping (Hard Rule #6).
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

/// Configure the native dark studio palette & typography for `egui`.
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
    visuals.widgets.inactive.fg_stroke = egui::Stroke::new(1.0_f32, TEXT_PRIMARY);
    visuals.widgets.hovered.bg_fill = egui::Color32::from_rgb(52, 57, 70);
    visuals.widgets.hovered.fg_stroke = egui::Stroke::new(1.0_f32, egui::Color32::WHITE);
    visuals.widgets.active.bg_fill = egui::Color32::from_rgb(76, 62, 34);
    visuals.widgets.active.fg_stroke = egui::Stroke::new(1.0_f32, egui::Color32::WHITE);
    visuals.selection.bg_fill = egui::Color32::from_rgb(56, 46, 26);
    visuals.selection.stroke = egui::Stroke::new(1.2_f32, ACCENT_GOLD);
    visuals.window_rounding = egui::Rounding::same(8.0);
    ctx.set_visuals(visuals);

    // Load a clean system sans-serif font with full Polish (ą ć ę ł ń ó ś ź ż) + technical symbol coverage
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

/// Stable fixed-width slider row (label + fixed 62px right-aligned readout + full-width slider).
/// Double-clicking the label, value box, or slider resets to `default`.
pub fn studio_slider(
    ui: &mut egui::Ui,
    label: &str,
    val: &mut f32,
    range: std::ops::RangeInclusive<f32>,
    default: f32,
    fmt: SliderFmt,
) -> (bool, bool) {
    let mut changed = false;
    let mut committed = false;
    ui.horizontal(|ui| {
        let lbl = ui.add(egui::Label::new(egui::RichText::new(label).size(12.2).color(TEXT_PRIMARY)).sense(egui::Sense::click()));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let txt = match fmt {
                SliderFmt::Ev => format!("{:+.2} EV", *val),
                SliderFmt::SignedPct => format!("{:+.0}", *val * 100.0),
                SliderFmt::UnsignedPct => format!("{:.0}%", *val * 100.0),
                SliderFmt::Degrees => format!("{:+.1}°", *val),
            };
            let active = (*val - default).abs() > 1e-3;
            let col = if active { ACCENT_GOLD } else { TEXT_MUTED };
            let val_lbl = ui.add_sized(
                [62.0, 18.0],
                egui::Label::new(egui::RichText::new(txt).monospace().size(11.6).color(col))
                    .sense(egui::Sense::click()),
            );
            if lbl.double_clicked() || val_lbl.double_clicked() {
                *val = default;
                changed = true;
                committed = true;
            }
        });
    });
    let prev_w = ui.spacing().slider_width;
    ui.spacing_mut().slider_width = (ui.available_width() - 8.0).max(160.0);
    let resp = ui.add(egui::Slider::new(val, range).show_value(false).trailing_fill(true));
    ui.spacing_mut().slider_width = prev_w;
    if resp.double_clicked() {
        *val = default;
        changed = true;
        committed = true;
    }
    if resp.changed() {
        changed = true;
    }
    if resp.drag_stopped() {
        committed = true;
    }
    (changed, committed)
}

/// Accordion header with active-adjustment badge (`• N`) and single-click toggle.
pub fn accordion_header(
    ui: &mut egui::Ui,
    title: &str,
    active_count: usize,
    is_open: &mut bool,
    accent: Option<egui::Color32>,
) -> bool {
    let arrow = if *is_open { "▾" } else { "▸" };
    let title_col = accent.unwrap_or(TEXT_PRIMARY);
    let mut clicked = false;
    egui::Frame::none()
        .fill(BG_CARD)
        .rounding(6.0)
        .inner_margin(egui::Margin::symmetric(8.0, 6.0))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                let resp = ui.add(
                    egui::Label::new(
                        egui::RichText::new(format!("{arrow}  {title}"))
                            .strong()
                            .size(13.0)
                            .color(title_col),
                    )
                    .sense(egui::Sense::click()),
                );
                if resp.clicked() {
                    *is_open = !*is_open;
                    clicked = true;
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if active_count > 0 {
                        ui.label(
                            egui::RichText::new(format!("• {active_count}"))
                                .strong()
                                .size(11.5)
                                .color(ACCENT_GOLD),
                        );
                    }
                });
            });
        });
    clicked
}
