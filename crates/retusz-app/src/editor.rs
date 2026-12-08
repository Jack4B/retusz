//! Tryb `Edycja (D)` (`retusz-app` v1.2 — Studio Ciemniowe FOSS):
//! - Collapsible Left `Presety i Historia` Panel (`F7`): 17+ categorized presets (`Ciepły złoty`,
//!   `Filmowy miękki`, Analog 35 mm, Studio, Monochrom, User), live `Siła presetu (0–150%)`,
//!   `.cube` 3D LUT import, `Migawki A/B`, and clickable `Historia zmian`
//! - Live R/G/B/L Histogram + OKLCh Skóra 52° Vectorscope
//! - Interactive 4-channel `Krzywa tonalna` (`RGB / R / G / B`, Fritsch–Carlson monotone cubic spline)
//! - Local Tools Drawer (`Kadr C`, `Usuń Q`, `✦ Obiekt O`, `◐ Maski L`, `Pędzel K`, `Pipeta W`, `Maska AI M`)
//! - Collapsible Accordion (`Podstawowe`, `Krzywa tonalna`, `Portret 3D`, `Kolor HSL + .cube LUT`, `Optyka`, `Detal`, `Wzorzec + ColorChecker 24`)
//! - Bottom viewport bar with EXIF strip + real async-loaded thumbnail carousel (`F6`).
//! Author: Jack4B.

use crate::state::{CanvasView, LocalTool, ObjectSelectKind, RetuszStudioApp};
use crate::theme::{
    accordion_header_ex, studio_slider_styled, RailStyle, SliderFmt, ACCENT_GOLD, ACCENT_TEAL,
    BG_CANVAS, BG_CARD, BORDER_SUBTLE, FLAG_PICK, FLAG_REJECT, TEXT_MUTED, TEXT_PRIMARY,
};
use eframe::egui;
use retusz_core::curve::{curve_preset_points, eval_spline, sanitize_points};
use retusz_core::inpaint::{InpaintMode, ObjectShape};
use retusz_core::masks::MaskKind;
use retusz_core::tone::HSL_CHANNELS;

fn draw_left_presets_panel(
    app: &mut RetuszStudioApp,
    ctx: &egui::Context,
    frame_any_dragging: &mut bool,
) {
    if !app.show_left_panel || app.focus_mode {
        return;
    }
    egui::SidePanel::left("left_presets_panel_v1_2")
        .resizable(false)
        .exact_width(236.0)
        .frame(
            egui::Frame::none()
                .fill(egui::Color32::from_rgb(20, 22, 27))
                .stroke(egui::Stroke::new(1.0_f32, BORDER_SUBTLE))
                .inner_margin(egui::Margin::symmetric(8.0, 8.0)),
        )
        .show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new("Presety i Style")
                        .strong()
                        .size(13.2)
                        .color(ACCENT_GOLD),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui
                        .small_button("◀")
                        .on_hover_text("Ukryj panel presetów (F7)")
                        .clicked()
                    {
                        app.show_left_panel = false;
                    }
                    if ui
                        .small_button("+ Zapisz")
                        .on_hover_text("Zapisz bieżące ustawienia jako własny preset")
                        .clicked()
                    {
                        app.show_save_preset = !app.show_save_preset;
                    }
                });
            });
            ui.add_space(4.0);

            // Live Preset Strength slider (`Siła presetu 0..150%`)
            let mut amt = app.preset_amount;
            let r = studio_slider_styled(
                ui,
                "Siła presetu",
                &mut amt,
                0.0..=1.5,
                1.0,
                SliderFmt::UnsignedPct,
                RailStyle::Neutral,
            );
            *frame_any_dragging |= r.dragging;
            if r.changed {
                app.update_preset_amount(amt, r.dragging);
            }
            if r.committed {
                app.record_history("Siła presetu");
            }
            ui.add_space(4.0);

            // Quick `.cube` 3D LUT import button right in the Looks panel
            ui.horizontal(|ui| {
                if ui
                    .small_button("◧ Wczytaj .cube LUT…")
                    .on_hover_text("Importuj dowolny plik 3D LUT .cube (17³/33³/65³)")
                    .clicked()
                {
                    if let Some(p) = rfd::FileDialog::new()
                        .add_filter("3D LUT (.cube)", &["cube", "CUBE"])
                        .pick_file()
                    {
                        app.import_cube_lut(&p);
                    }
                }
                if app.params.cube_lut_path.is_some() && ui.small_button("✕ LUT").clicked() {
                    app.clear_cube_lut();
                }
            });
            ui.add_space(4.0);
            ui.separator();

            egui::ScrollArea::vertical()
                .id_salt("left_presets_scroll")
                .show(ui, |ui| {
                    let presets_snapshot = app.presets.clone();
                    let categories = [
                        ("Portret", true),
                        ("Filmowe / 35 mm", true),
                        ("Studyjne", false),
                        ("Plener / Ślub", false),
                        ("Monochrom", false),
                        ("Własne", true),
                    ];
                    let mut to_apply = None;
                    let mut to_delete: Option<String> = None;

                    for (cat, def_open) in categories {
                        let items: Vec<_> = presets_snapshot
                            .iter()
                            .filter(|pr| {
                                if cat == "Własne" {
                                    !pr.builtin
                                } else {
                                    pr.builtin && pr.category == cat
                                }
                            })
                            .collect();
                        if items.is_empty() && cat == "Własne" {
                            continue;
                        }
                        egui::CollapsingHeader::new(
                            egui::RichText::new(format!("{cat} ({})", items.len()))
                                .strong()
                                .size(11.8),
                        )
                        .default_open(def_open)
                        .show(ui, |ui| {
                            for pr in items {
                                let selected = app.selected_preset == pr.name;
                                ui.horizontal(|ui| {
                                    let dot_col = match cat {
                                        "Portret" => ACCENT_GOLD,
                                        "Filmowe / 35 mm" => egui::Color32::from_rgb(232, 134, 92),
                                        "Studyjne" => ACCENT_TEAL,
                                        "Plener / Ślub" => egui::Color32::from_rgb(122, 204, 136),
                                        "Monochrom" => egui::Color32::from_rgb(186, 192, 206),
                                        _ => egui::Color32::from_rgb(196, 152, 240),
                                    };
                                    ui.label(egui::RichText::new("●").size(8.5).color(dot_col));
                                    let lbl = if selected {
                                        egui::RichText::new(&pr.name)
                                            .strong()
                                            .size(11.8)
                                            .color(ACCENT_GOLD)
                                    } else {
                                        egui::RichText::new(&pr.name)
                                            .size(11.8)
                                            .color(TEXT_PRIMARY)
                                    };
                                    if ui
                                        .add(egui::SelectableLabel::new(selected, lbl))
                                        .clicked()
                                    {
                                        to_apply = Some(pr.clone());
                                    }
                                    if !pr.builtin {
                                        ui.with_layout(
                                            egui::Layout::right_to_left(egui::Align::Center),
                                            |ui| {
                                                if ui
                                                    .small_button("✕")
                                                    .on_hover_text("Usuń własny preset")
                                                    .clicked()
                                                {
                                                    to_delete = Some(pr.name.clone());
                                                }
                                            },
                                        );
                                    }
                                });
                            }
                        });
                    }

                    if let Some(pr) = to_apply {
                        app.apply_preset(pr);
                    }
                    if let Some(nm) = to_delete {
                        app.delete_user_preset(&nm);
                    }

                    ui.add_space(6.0);
                    ui.separator();

                    // ═══ Migawki A/B ═══
                    egui::CollapsingHeader::new(format!("Migawki A/B ({})", app.snapshots.len()))
                        .default_open(false)
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.add(
                                    egui::TextEdit::singleline(&mut app.new_snapshot_name)
                                        .desired_width(142.0)
                                        .hint_text("Nazwa…"),
                                );
                                if ui.small_button("+").on_hover_text("Zapisz migawkę").clicked() {
                                    let nm = std::mem::take(&mut app.new_snapshot_name);
                                    app.add_snapshot(nm);
                                }
                            });
                            let mut apply_idx = None;
                            let mut del_idx = None;
                            for (i, sn) in app.snapshots.iter().enumerate() {
                                ui.horizontal(|ui| {
                                    if ui.selectable_label(false, &sn.name).clicked() {
                                        apply_idx = Some(i);
                                    }
                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            if ui.small_button("✕").clicked() {
                                                del_idx = Some(i);
                                            }
                                        },
                                    );
                                });
                            }
                            if let Some(i) = apply_idx {
                                app.apply_snapshot(i);
                            }
                            if let Some(i) = del_idx {
                                app.delete_snapshot(i);
                            }
                        });

                    // ═══ Klikalna Historia zmian ═══
                    egui::CollapsingHeader::new(format!("Historia zmian ({})", app.history.len()))
                        .default_open(true)
                        .show(ui, |ui| {
                            let mut jump_to = None;
                            for (i, h) in app.history.iter().enumerate().rev().take(24) {
                                let cur = i == app.history_pos;
                                if ui
                                    .selectable_label(cur, format!("{}. {}", i + 1, h.label))
                                    .clicked()
                                {
                                    jump_to = Some(i);
                                }
                            }
                            if let Some(j) = jump_to {
                                app.jump_history(j);
                            }
                        });
                });
        });
}

fn draw_tone_curve_widget(
    app: &mut RetuszStudioApp,
    p: &mut retusz_core::params::Params,
    ui: &mut egui::Ui,
    any_changed: &mut bool,
    any_dragging: &mut bool,
    commit_label: &mut Option<&'static str>,
) {
    ui.horizontal(|ui| {
        for (idx, lbl, col) in [
            (0usize, "RGB", TEXT_PRIMARY),
            (1, "R", egui::Color32::from_rgb(240, 102, 102)),
            (2, "G", egui::Color32::from_rgb(104, 214, 132)),
            (3, "B", egui::Color32::from_rgb(106, 166, 248)),
        ] {
            let active = app.curve_channel == idx;
            let txt = if active {
                egui::RichText::new(lbl).strong().color(col)
            } else {
                egui::RichText::new(lbl).color(TEXT_MUTED)
            };
            if ui.selectable_label(active, txt).clicked() {
                app.curve_channel = idx;
                app.curve_drag_idx = None;
            }
        }
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui.small_button("Reset").clicked() {
                p.curve.reset_channel(app.curve_channel);
                *any_changed = true;
                *commit_label = Some("Reset kanału krzywej");
            }
        });
    });

    let (rect, resp) = ui.allocate_exact_size(
        egui::vec2(ui.available_width().min(324.0), 138.0),
        egui::Sense::click_and_drag(),
    );
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 6.0, BG_CANVAS);
    painter.rect_stroke(rect, 6.0, egui::Stroke::new(1.0_f32, BORDER_SUBTLE));

    // 4×4 subtle darkroom grid + diagonal identity guide
    let grid_col = egui::Color32::from_rgb(38, 42, 52);
    for k in 1..4 {
        let f = k as f32 / 4.0;
        let gx = rect.left() + f * rect.width();
        let gy = rect.top() + f * rect.height();
        painter.line_segment([egui::pos2(gx, rect.top()), egui::pos2(gx, rect.bottom())], egui::Stroke::new(0.8_f32, grid_col));
        painter.line_segment([egui::pos2(rect.left(), gy), egui::pos2(rect.right(), gy)], egui::Stroke::new(0.8_f32, grid_col));
    }
    painter.line_segment(
        [egui::pos2(rect.left(), rect.bottom()), egui::pos2(rect.right(), rect.top())],
        egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(56, 62, 74)),
    );

    // Subtle live histogram behind the curve
    let (h_bins, h_col, curve_col) = match app.curve_channel {
        1 => (
            &app.histo.r,
            egui::Color32::from_rgba_unmultiplied(230, 82, 82, 55),
            egui::Color32::from_rgb(245, 108, 108),
        ),
        2 => (
            &app.histo.g,
            egui::Color32::from_rgba_unmultiplied(92, 204, 120, 55),
            egui::Color32::from_rgb(108, 224, 138),
        ),
        3 => (
            &app.histo.b,
            egui::Color32::from_rgba_unmultiplied(88, 148, 240, 55),
            egui::Color32::from_rgb(112, 174, 252),
        ),
        _ => (
            &app.histo.l,
            egui::Color32::from_rgba_unmultiplied(195, 202, 218, 45),
            egui::Color32::from_rgb(240, 242, 248),
        ),
    };
    for i in (0..256).step_by(2) {
        let x = rect.left() + i as f32 / 255.0 * rect.width();
        let y_top = rect.bottom() - h_bins[i] * (rect.height() - 10.0);
        painter.line_segment([egui::pos2(x, rect.bottom()), egui::pos2(x, y_top)], egui::Stroke::new(1.5_f32, h_col));
    }

    let to_scr = |pt: [f32; 2]| {
        egui::pos2(
            rect.left() + pt[0].clamp(0.0, 1.0) * rect.width(),
            rect.bottom() - pt[1].clamp(0.0, 1.0) * rect.height(),
        )
    };
    let to_norm = |pos: egui::Pos2| -> [f32; 2] {
        [
            ((pos.x - rect.left()) / rect.width().max(1.0)).clamp(0.0, 1.0),
            ((rect.bottom() - pos.y) / rect.height().max(1.0)).clamp(0.0, 1.0),
        ]
    };

    // Interactive control point manipulation
    let pts = p.curve.channel_mut(app.curve_channel);
    if pts.len() < 2 {
        *pts = vec![[0.0, 0.0], [1.0, 1.0]];
    }

    // Right-click or double-click removes an interior control point
    if (resp.secondary_clicked() || resp.double_clicked()) && pts.len() > 2 {
        if let Some(pos) = resp.interact_pointer_pos() {
            if let Some((best_i, dist)) = pts
                .iter()
                .enumerate()
                .skip(1)
                .take(pts.len().saturating_sub(2))
                .map(|(i, pt)| (i, to_scr(*pt).distance(pos)))
                .min_by(|a, b| a.1.total_cmp(&b.1))
            {
                if dist < 14.0 {
                    pts.remove(best_i);
                    app.curve_drag_idx = None;
                    *any_changed = true;
                    *commit_label = Some("Krzywa tonalna");
                }
            }
        }
    } else if resp.drag_started() || resp.clicked() {
        if let Some(pos) = resp.interact_pointer_pos() {
            let nearest = pts
                .iter()
                .enumerate()
                .map(|(i, pt)| (i, to_scr(*pt).distance(pos)))
                .min_by(|a, b| a.1.total_cmp(&b.1));
            if let Some((i, d)) = nearest {
                if d < 13.0 {
                    app.curve_drag_idx = Some(i);
                } else if pts.len() < 12 {
                    let np = to_norm(pos);
                    pts.push(np);
                    *pts = sanitize_points(pts);
                    let new_i = pts
                        .iter()
                        .enumerate()
                        .min_by(|a, b| (a.1[0] - np[0]).abs().total_cmp(&(b.1[0] - np[0]).abs()))
                        .map(|(idx, _)| idx);
                    app.curve_drag_idx = new_i;
                    *any_changed = true;
                    if resp.clicked() {
                        *commit_label = Some("Krzywa tonalna");
                    }
                }
            }
        }
    }

    if resp.dragged() {
        if let (Some(di), Some(pos)) = (app.curve_drag_idx, resp.interact_pointer_pos()) {
            if di < pts.len() {
                let np = to_norm(pos);
                let last = pts.len() - 1;
                if di == 0 {
                    pts[0] = [0.0, np[1]];
                } else if di == last {
                    pts[last] = [1.0, np[1]];
                } else {
                    let lo_x = pts[di - 1][0] + 0.025;
                    let hi_x = pts[di + 1][0] - 0.025;
                    pts[di] = [np[0].clamp(lo_x, hi_x.max(lo_x)), np[1]];
                }
                *any_changed = true;
                *any_dragging = true;
            }
        }
    }
    if resp.drag_stopped() && app.curve_drag_idx.is_some() {
        app.curve_drag_idx = None;
        *any_changed = true;
        *commit_label = Some("Krzywa tonalna");
    }

    // Draw smooth Fritsch–Carlson monotone curve polyline
    let mut poly = Vec::with_capacity(65);
    for k in 0..=64 {
        let x = k as f32 / 64.0;
        let y = eval_spline(pts, x);
        poly.push(to_scr([x, y]));
    }
    painter.add(egui::Shape::line(poly, egui::Stroke::new(2.1_f32, curve_col)));

    // Draw control point handles
    for (i, pt) in pts.iter().enumerate() {
        let sp = to_scr(*pt);
        let active_pt = app.curve_drag_idx == Some(i);
        painter.circle_filled(sp, if active_pt { 5.2 } else { 4.2 }, if active_pt { ACCENT_GOLD } else { curve_col });
        painter.circle_stroke(sp, if active_pt { 5.2 } else { 4.2 }, egui::Stroke::new(1.3_f32, BG_CANVAS));
    }

    // Quick curve preset pills
    ui.add_space(3.0);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        for (id, lbl) in [
            ("liniowa", "Liniowa"),
            ("lekkie_s", "Lekkie S"),
            ("sredni_kontrast", "Średni"),
            ("matowy", "Matowy"),
            ("mocne_s", "Mocne S"),
        ] {
            if ui.small_button(lbl).clicked() {
                *p.curve.channel_mut(app.curve_channel) = curve_preset_points(id);
                *any_changed = true;
                *commit_label = Some("Krzywa tonalna (preset)");
            }
        }
    });
    ui.label(
        egui::RichText::new("Kliknij aby dodać punkt · przeciągnij · PPM/dwuklik usuwa punkt.")
            .size(10.2)
            .color(TEXT_MUTED),
    );
}

fn draw_histogram_and_vectorscope(app: &mut RetuszStudioApp, ui: &mut egui::Ui) {
    ui.horizontal(|ui| {
        ui.strong("Histogram i Skóra OKLCh 52°");
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let clip_txt = format!("J: {:.1}% / {:.1}%", app.histo.lo_pct, app.histo.hi_pct);
            if ui
                .selectable_label(app.show_clip, clip_txt)
                .on_hover_text("Pokaż przepały i czernie (J)")
                .clicked()
            {
                app.show_clip = !app.show_clip;
                app.dirty = true;
            }
        });
    });

    ui.horizontal(|ui| {
        let (h_rect, _) = ui.allocate_exact_size(egui::vec2(232.0, 62.0), egui::Sense::hover());
        let p = ui.painter_at(h_rect);
        p.rect_filled(h_rect, 6.0, BG_CANVAS);
        p.rect_stroke(h_rect, 6.0, egui::Stroke::new(1.0_f32, BORDER_SUBTLE));
        for (bins, col) in [
            (&app.histo.r, egui::Color32::from_rgba_unmultiplied(230, 82, 82, 165)),
            (&app.histo.g, egui::Color32::from_rgba_unmultiplied(92, 204, 120, 165)),
            (&app.histo.b, egui::Color32::from_rgba_unmultiplied(88, 148, 240, 165)),
            (&app.histo.l, egui::Color32::from_rgb(228, 230, 238)),
        ] {
            for i in 1..256 {
                let x0 = h_rect.left() + (i - 1) as f32 / 255.0 * h_rect.width();
                let x1 = h_rect.left() + i as f32 / 255.0 * h_rect.width();
                let y0 = h_rect.bottom() - bins[i - 1] * (h_rect.height() - 6.0);
                let y1 = h_rect.bottom() - bins[i] * (h_rect.height() - 6.0);
                p.line_segment([egui::pos2(x0, y0), egui::pos2(x1, y1)], egui::Stroke::new(1.1_f32, col));
            }
        }

        let (v_rect, _) = ui.allocate_exact_size(egui::vec2(84.0, 62.0), egui::Sense::hover());
        let vp = ui.painter_at(v_rect);
        vp.rect_filled(v_rect, 6.0, BG_CANVAS);
        vp.rect_stroke(v_rect, 6.0, egui::Stroke::new(1.0_f32, BORDER_SUBTLE));
        let center = v_rect.center();
        let rad = 25.0f32;
        vp.circle_stroke(center, rad, egui::Stroke::new(0.8_f32, egui::Color32::from_rgb(55, 60, 72)));
        let ang = 52.0f32.to_radians();
        let tip = egui::pos2(center.x + rad * ang.cos(), center.y - rad * ang.sin());
        vp.line_segment([center, tip], egui::Stroke::new(1.3_f32, ACCENT_GOLD));
        for &(a, b) in &app.skin_vectorscope {
            let px = center.x + (a / 0.16).clamp(-1.0, 1.0) * rad;
            let py = center.y - (b / 0.16).clamp(-1.0, 1.0) * rad;
            vp.circle_filled(egui::pos2(px, py), 1.3, egui::Color32::from_rgba_unmultiplied(242, 194, 152, 175));
        }
    });
}

fn draw_local_tools_drawer(
    app: &mut RetuszStudioApp,
    ui: &mut egui::Ui,
    frame_any_dragging: &mut bool,
) {
    let mask_lbl = if app.params.local_masks.is_empty() {
        "◐ Maski L".to_string()
    } else {
        format!("◐ Maski ({})", app.params.local_masks.len())
    };
    egui::Grid::new("local_tools_grid").num_columns(3).spacing([5.0, 4.0]).show(ui, |ui| {
        for (idx, (tool, lbl)) in [
            (LocalTool::Crop, "Kadr C".to_string()),
            (LocalTool::Heal, "Usuń skazę Q".to_string()),
            (LocalTool::ObjectRemove, "✦ Obiekt O".to_string()),
            (LocalTool::LocalMasks, mask_lbl),
            (LocalTool::Brush, "Pędzel K".to_string()),
            (LocalTool::WbDrop, "Pipeta W".to_string()),
            (LocalTool::MaskAi, "Maska AI M".to_string()),
            (LocalTool::ColorChecker, "Karta CC24".to_string()),
        ]
        .iter()
        .enumerate()
        {
            let active = app.active_tool == *tool;
            let txt = if (*tool == LocalTool::ObjectRemove || *tool == LocalTool::LocalMasks) && active {
                egui::RichText::new(lbl).strong().size(11.3).color(ACCENT_GOLD)
            } else {
                egui::RichText::new(lbl).size(11.3)
            };
            if ui.add_sized([104.0, 23.0], egui::SelectableLabel::new(active, txt)).clicked() {
                app.active_tool = if active { LocalTool::None } else { *tool };
                app.show_mask_overlay = app.active_tool == LocalTool::MaskAi;
                app.dirty = true;
            }
            if idx % 3 == 2 {
                ui.end_row();
            }
        }
        // 9th balanced slot: 1-click lossless 90° CW rotation
        if ui
            .add_sized([104.0, 23.0], egui::Button::new(egui::RichText::new("↻ Obróć 90°").size(11.3)))
            .on_hover_text("Bezstratny obrót zdjęcia o 90° w prawo")
            .clicked()
        {
            app.rotate_photo_90(1);
        }
        ui.end_row();
    });

    match app.active_tool {
        LocalTool::None => {}
        LocalTool::Crop => {
            egui::Frame::none().fill(BG_CARD).stroke(egui::Stroke::new(1.0_f32, BORDER_SUBTLE)).rounding(6.0).inner_margin(7.0).show(ui, |ui| {
                ui.label(egui::RichText::new("Przeciągnij na zdjęciu, aby ustawić kadr (siatka trójpodziału).").size(10.8).color(TEXT_MUTED));
                ui.horizontal(|ui| {
                    for (key, lbl) in [("orig", "Oryg."), ("4:5", "4:5"), ("2:3", "2:3"), ("1:1", "1:1"), ("16:9", "16:9")] {
                        if ui.selectable_label(app.params.aspect == key, lbl).clicked() {
                            app.apply_aspect_crop(key);
                        }
                    }
                });
                let mut ang = app.params.angle;
                let r = studio_slider_styled(ui, "Prostowanie", &mut ang, -45.0..=45.0, 0.0, SliderFmt::Degrees, RailStyle::Neutral);
                *frame_any_dragging |= r.dragging;
                if r.changed { app.params.angle = ang; app.mark_slider_drag(r.dragging); }
                if r.committed { app.record_history("Prostowanie kadru"); }
                if ui.small_button("Reset kadru").clicked() {
                    app.params.crop = None;
                    app.params.angle = 0.0;
                    app.params.aspect = "orig".into();
                    app.record_history("Reset kadru");
                    app.dirty = true;
                }
            });
        }
        LocalTool::Heal => {
            egui::Frame::none().fill(BG_CARD).stroke(egui::Stroke::new(1.0_f32, BORDER_SUBTLE)).rounding(6.0).inner_margin(7.0).show(ui, |ui| {
                ui.label(egui::RichText::new("Kliknij lub przeciągnij na zdjęciu, aby usunąć skazę (z zachowaniem porów).").size(10.8).color(TEXT_MUTED));
                ui.add(egui::Slider::new(&mut app.brush_size, 0.008..=0.08).text("Rozmiar"));
                if !app.params.heal_strokes.is_empty() && ui.small_button(format!("Wyczyść usuwania ({})", app.params.heal_strokes.len())).clicked() {
                    app.params.heal_strokes.clear();
                    app.record_history("Wyczyść Usuń (Q)");
                    app.dirty = true;
                }
            });
        }
        LocalTool::ObjectRemove => {
            egui::Frame::none().fill(BG_CARD).stroke(egui::Stroke::new(1.0_f32, ACCENT_GOLD)).rounding(6.0).inner_margin(8.0).show(ui, |ui| {
                ui.strong("Usuwanie obiektów AI (Wypełnianie zawartością)");
                ui.label(
                    egui::RichText::new("Zaznacz niechciany obiekt (Pędzel / Lasso / Prostokąt) i naciśnij Enter lub kliknij przycisk poniżej.")
                        .size(10.8)
                        .color(TEXT_MUTED),
                );
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new("Kształt:").size(11.3).color(TEXT_MUTED));
                    ui.selectable_value(&mut app.obj_select_kind, ObjectSelectKind::Brush, "Pędzel");
                    ui.selectable_value(&mut app.obj_select_kind, ObjectSelectKind::Lasso, "Lasso");
                    ui.selectable_value(&mut app.obj_select_kind, ObjectSelectKind::Rect, "Prostokąt");
                });
                if app.obj_select_kind == ObjectSelectKind::Brush {
                    ui.add(egui::Slider::new(&mut app.obj_brush_size, 0.008..=0.14).text("Rozmiar"));
                }
                ui.add(egui::Slider::new(&mut app.obj_dilate_px, 0.0..=16.0).text("Rozszerz (px)"));
                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new("Tryb:").size(11.3).color(TEXT_MUTED));
                    for m in [InpaintMode::PatchMatch, InpaintMode::Smooth, InpaintMode::Fast] {
                        let lbl = match m {
                            InpaintMode::PatchMatch => "Auto AI",
                            InpaintMode::Smooth => "Gładkie",
                            InpaintMode::Fast => "Szybkie",
                        };
                        ui.selectable_value(&mut app.obj_mode, m, lbl);
                    }
                });
                ui.add_space(4.0);
                let has_pending = !app.pending_obj_shapes.is_empty();
                ui.horizontal(|ui| {
                    let btn = egui::Button::new(
                        egui::RichText::new("✦ Usuń zaznaczenie AI (Enter)")
                            .strong()
                            .color(egui::Color32::BLACK),
                    )
                    .fill(ACCENT_GOLD);
                    if ui.add_enabled(has_pending, btn).clicked() {
                        app.commit_object_removal();
                    }
                    if ui.add_enabled(has_pending, egui::Button::new("Wyczyść")).clicked() {
                        app.pending_obj_shapes.clear();
                        app.pending_rect_start = None;
                        app.pending_rect_cur = None;
                    }
                });
                if !app.params.object_removals.is_empty() {
                    ui.add_space(4.0);
                    ui.separator();
                    ui.horizontal(|ui| {
                        ui.label(
                            egui::RichText::new(format!("Usunięte: {}", app.params.object_removals.len()))
                                .size(11.3)
                                .color(ACCENT_TEAL),
                        );
                        if ui.small_button("↻ Inny wariant").clicked() {
                            app.reroll_last_object_removal();
                        }
                        if ui.small_button("Cofnij").clicked() {
                            app.undo_last_object_removal();
                        }
                        if ui.small_button("Reset").clicked() {
                            app.params.object_removals.clear();
                            app.record_history("Wyczyść usuwania obiektów");
                            app.dirty = true;
                        }
                    });
                }
            });
        }
        LocalTool::Brush => {
            egui::Frame::none().fill(BG_CARD).stroke(egui::Stroke::new(1.0_f32, BORDER_SUBTLE)).rounding(6.0).inner_margin(7.0).show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.selectable_value(&mut app.brush_mode_burn, false, "Rozjaśnij (Dodge)");
                    ui.selectable_value(&mut app.brush_mode_burn, true, "Przyciemnij (Burn)");
                });
                ui.add(egui::Slider::new(&mut app.brush_size, 0.01..=0.12).text("Rozmiar"));
                ui.add(egui::Slider::new(&mut app.brush_strength, 0.1..=1.0).text("Siła"));
                if !app.params.strokes.is_empty() && ui.small_button(format!("Wyczyść pędzel ({})", app.params.strokes.len())).clicked() {
                    app.params.strokes.clear();
                    app.record_history("Wyczyść Pędzel (K)");
                    app.dirty = true;
                }
            });
        }
        LocalTool::WbDrop => {
            egui::Frame::none().fill(BG_CARD).stroke(egui::Stroke::new(1.0_f32, BORDER_SUBTLE)).rounding(6.0).inner_margin(7.0).show(ui, |ui| {
                ui.label(egui::RichText::new("Kliknij neutralny punkt (biel/szarość) na zdjęciu — Bradford CAT wyrówna balans bieli.").size(10.8).color(ACCENT_TEAL));
            });
        }
        LocalTool::MaskAi => {
            egui::Frame::none().fill(BG_CARD).stroke(egui::Stroke::new(1.0_f32, BORDER_SUBTLE)).rounding(6.0).inner_margin(7.0).show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.selectable_value(&mut app.mask_mode_sub, false, "+ Dodaj skórę");
                    ui.selectable_value(&mut app.mask_mode_sub, true, "- Usuń ze skóry");
                });
                ui.add(egui::Slider::new(&mut app.brush_size, 0.01..=0.12).text("Rozmiar"));
                if ui.checkbox(&mut app.show_mask_overlay, "Pokaż nakładkę maski (M)").changed() {
                    app.dirty = true;
                }
                if !app.params.mask_strokes.is_empty() && ui.small_button(format!("Wyczyść korekty maski ({})", app.params.mask_strokes.len())).clicked() {
                    app.params.mask_strokes.clear();
                    app.record_history("Reset korekt maski AI");
                    app.dirty = true;
                }
            });
        }
        LocalTool::LocalMasks => {
            egui::Frame::none()
                .fill(BG_CARD)
                .stroke(egui::Stroke::new(1.0_f32, ACCENT_GOLD))
                .rounding(6.0)
                .inner_margin(8.0)
                .show(ui, |ui| {
                    ui.strong("Maski lokalne (Gradient liniowy / Radialna)");
                    ui.label(
                        egui::RichText::new("Przeciągaj złote uchwyty na zdjęciu, aby ustawić zasięg maski.")
                            .size(10.6)
                            .color(TEXT_MUTED),
                    );
                    ui.add_space(4.0);
                    ui.horizontal(|ui| {
                        if ui.small_button("+ Gradient liniowy").clicked() {
                            app.add_local_mask_linear();
                        }
                        if ui.small_button("+ Radialna").clicked() {
                            app.add_local_mask_radial();
                        }
                    });
                    if ui
                        .checkbox(&mut app.show_local_mask_overlay, "Pokaż maskę (rubin)")
                        .changed()
                    {
                        app.dirty = true;
                    }
                    if !app.params.local_masks.is_empty() {
                        ui.separator();
                        let mut del_i = None;
                        let mut toggled = false;
                        for (i, m) in app.params.local_masks.iter_mut().enumerate() {
                            let sel = app.selected_mask_idx == Some(i);
                            ui.horizontal(|ui| {
                                if ui.checkbox(&mut m.enabled, "").changed() {
                                    toggled = true;
                                }
                                let icon = match m.shape {
                                    MaskKind::Linear { .. } => "◧",
                                    MaskKind::Radial { .. } => "◎",
                                };
                                let txt = if sel {
                                    egui::RichText::new(format!("{icon} {}", m.name))
                                        .strong()
                                        .color(ACCENT_GOLD)
                                } else {
                                    egui::RichText::new(format!("{icon} {}", m.name))
                                };
                                if ui.selectable_label(sel, txt).clicked() {
                                    app.selected_mask_idx = Some(i);
                                    app.dirty = true;
                                }
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    if ui.small_button("✕").clicked() {
                                        del_i = Some(i);
                                    }
                                });
                            });
                        }
                        if toggled {
                            app.record_history("Przełącz maskę lokalną");
                            app.dirty = true;
                        }
                        if let Some(i) = del_i {
                            app.delete_local_mask(i);
                        }

                        if let Some(si) = app.selected_mask_idx {
                            if let Some(m) = app.params.local_masks.get_mut(si) {
                                ui.separator();
                                let mut m_changed = false;
                                let mut m_dragging = false;
                                let mut m_commit = false;
                                if let MaskKind::Radial {
                                    ref mut feather,
                                    ref mut invert,
                                    ..
                                } = m.shape
                                {
                                    if ui.checkbox(invert, "Odwróć maskę (na zewnątrz)").changed() {
                                        m_changed = true;
                                        m_commit = true;
                                    }
                                    let rf = studio_slider_styled(
                                        ui,
                                        "Wtapianie",
                                        feather,
                                        0.05..=1.0,
                                        0.55,
                                        SliderFmt::UnsignedPct,
                                        RailStyle::Neutral,
                                    );
                                    m_changed |= rf.changed;
                                    m_dragging |= rf.dragging;
                                    m_commit |= rf.committed;
                                }
                                for (lbl, val, rng, fmt, rail) in [
                                    ("Ekspozycja", &mut m.exposure, -2.0..=2.0, SliderFmt::Ev, RailStyle::Neutral),
                                    ("Kontrast", &mut m.contrast, -1.0..=1.0, SliderFmt::SignedPct, RailStyle::Neutral),
                                    ("Światła", &mut m.highlights, -1.0..=1.0, SliderFmt::SignedPct, RailStyle::Neutral),
                                    ("Cienie", &mut m.shadows, -1.0..=1.0, SliderFmt::SignedPct, RailStyle::Neutral),
                                    ("Temperatura", &mut m.temp, -1.0..=1.0, SliderFmt::SignedPct, RailStyle::Temperature),
                                    ("Odcień", &mut m.tint, -1.0..=1.0, SliderFmt::SignedPct, RailStyle::Tint),
                                    ("Nasycenie", &mut m.saturation, -1.0..=1.0, SliderFmt::SignedPct, RailStyle::Vibrance),
                                ] {
                                    let r = studio_slider_styled(ui, lbl, val, rng, 0.0, fmt, rail);
                                    m_changed |= r.changed;
                                    m_dragging |= r.dragging;
                                    m_commit |= r.committed;
                                }
                                *frame_any_dragging |= m_dragging;
                                if m_changed {
                                    app.mark_slider_drag(m_dragging);
                                }
                                if m_commit {
                                    app.record_history("Edycja maski lokalnej");
                                }
                            }
                        }
                    }
                });
        }
        LocalTool::ColorChecker => {
            egui::Frame::none().fill(BG_CARD).stroke(egui::Stroke::new(1.0_f32, ACCENT_GOLD)).rounding(6.0).inner_margin(7.0).show(ui, |ui| {
                ui.label(
                    egui::RichText::new(format!(
                        "ColorChecker 24: kliknij 4 narożniki tablicy (LG → PG → PD → LD) · zaznaczono {}/4.",
                        app.cc_corners.len()
                    ))
                    .size(11.0)
                    .color(ACCENT_GOLD),
                );
                if !app.cc_corners.is_empty() && ui.small_button("Resetuj narożniki").clicked() {
                    app.cc_corners.clear();
                }
            });
        }
    }
}

pub fn draw_editor(app: &mut RetuszStudioApp, ctx: &egui::Context) {
    let mut frame_any_dragging = false;

    // ═══ LEFT COLLAPSIBLE PRESETS & HISTORY PANEL (`F7`) ═══
    draw_left_presets_panel(app, ctx, &mut frame_any_dragging);

    // ═══ BOTTOM FILMSTRIP CAROUSEL (`F6`) with REAL ASYNC THUMBNAIL PREVIEWS ═══
    if app.show_filmstrip && !app.focus_mode && !app.photos.is_empty() {
        let photo_list = app.photos.clone();
        // Queue thumbnails around active index first so visible strip loads instantaneously
        for p in &photo_list {
            app.request_thumbnail(p);
        }

        egui::TopBottomPanel::bottom("editor_filmstrip")
            .exact_height(88.0)
            .frame(
                egui::Frame::none()
                    .fill(egui::Color32::from_rgb(20, 22, 27))
                    .stroke(egui::Stroke::new(1.0_f32, BORDER_SUBTLE))
                    .inner_margin(egui::Margin::symmetric(8.0, 5.0)),
            )
            .show(ctx, |ui| {
                egui::ScrollArea::horizontal().show(ui, |ui| {
                    ui.horizontal_centered(|ui| {
                        ui.spacing_mut().item_spacing.x = 7.0;
                        for (i, p) in photo_list.iter().enumerate() {
                            let nm = p.file_name().and_then(|s| s.to_str()).unwrap_or("foto");
                            let sel = app.idx == i;
                            let pr = app.series.as_ref().map(|s| s.params_for(p)).unwrap_or_default();
                            let stroke = if sel {
                                egui::Stroke::new(2.0_f32, ACCENT_GOLD)
                            } else {
                                egui::Stroke::new(1.0_f32, BORDER_SUBTLE)
                            };
                            let resp = egui::Frame::none()
                                .fill(BG_CARD)
                                .stroke(stroke)
                                .rounding(5.0)
                                .inner_margin(4.0)
                                .show(ui, |ui| {
                                    ui.vertical(|ui| {
                                        ui.set_width(92.0);
                                        if let Some(tex) = app.thumb_cache.get(p) {
                                            let sz = tex.size_vec2();
                                            let sc = (90.0 / sz.x).min(50.0 / sz.y);
                                            ui.allocate_ui_with_layout(
                                                egui::vec2(90.0, 50.0),
                                                egui::Layout::centered_and_justified(egui::Direction::TopDown),
                                                |ui| {
                                                    ui.image((tex.id(), sz * sc));
                                                },
                                            );
                                        } else {
                                            ui.allocate_ui_with_layout(
                                                egui::vec2(90.0, 50.0),
                                                egui::Layout::centered_and_justified(egui::Direction::TopDown),
                                                |ui| {
                                                    ui.label(egui::RichText::new("…").size(10.0).color(TEXT_MUTED));
                                                },
                                            );
                                        }
                                        ui.horizontal(|ui| {
                                            ui.add(
                                                egui::Label::new(
                                                    egui::RichText::new(nm)
                                                        .size(9.8)
                                                        .color(if sel { ACCENT_GOLD } else { TEXT_PRIMARY }),
                                                )
                                                .truncate(),
                                            );
                                            if pr.flag > 0 {
                                                ui.label(egui::RichText::new("⚑").size(9.5).color(FLAG_PICK));
                                            } else if pr.flag < 0 {
                                                ui.label(egui::RichText::new("✕").size(9.5).color(FLAG_REJECT));
                                            }
                                        });
                                    });
                                })
                                .response
                                .interact(egui::Sense::click());
                            if resp.clicked() {
                                app.select_photo(i);
                            }
                        }
                    });
                });
            });
    }

    // ═══ RIGHT 1-COLUMN STUDIO INSPECTOR (356px, fixed bottom dock + single-row colour sliders!) ═══
    if !app.focus_mode {
        egui::SidePanel::right("studio_inspector_v1_1")
            .resizable(false)
            .exact_width(356.0)
            .show(ctx, |ui| {
                // Fixed bottom action dock (always reachable without scrolling!)
                egui::TopBottomPanel::bottom("inspector_action_dock")
                    .frame(
                        egui::Frame::none()
                            .fill(egui::Color32::from_rgb(20, 22, 27))
                            .stroke(egui::Stroke::new(1.0_f32, BORDER_SUBTLE))
                            .inner_margin(egui::Margin::symmetric(6.0, 6.0)),
                    )
                    .show_inside(ui, |ui| {
                        ui.label(
                            egui::RichText::new(&app.hovered_hint)
                                .size(10.5)
                                .color(TEXT_MUTED),
                        );
                        ui.add_space(4.0);
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 4.0;
                            if ui.small_button("Kopiuj").on_hover_text("Skopiuj wszystkie ustawienia").clicked() {
                                app.clipboard = Some(app.params.clone());
                                app.status = "Skopiowano ustawienia zdjęcia".into();
                            }
                            if ui.small_button("Kopiuj…").on_hover_text("Kopiuj/Wklej wybrane grupy (Ctrl+Shift+C)").clicked() {
                                app.show_copy_groups_dialog = true;
                            }
                            if ui.add_enabled(app.clipboard.is_some(), egui::Button::new("Wklej").small()).clicked() {
                                if let Some(cp) = app.clipboard.clone() {
                                    app.params.copy_global_from(&cp);
                                    app.record_history("Wklej ustawienia");
                                    app.dirty = true;
                                }
                            }
                            if ui.small_button("→ Seria").on_hover_text("Synchronizuj obróbkę dla całej serii").clicked() {
                                app.sync_series_from_current();
                            }
                            if ui.small_button("Czyste 0%").on_hover_text("Oryginał bez retuszu (0% D&B, 0% 3D)").clicked() {
                                app.apply_clean_original();
                            }
                        });
                    });

                // Scrollable 1-column darkroom stack
                egui::ScrollArea::vertical().show(ui, |ui| {
                    ui.add_space(4.0);
                    draw_histogram_and_vectorscope(app, ui);
                    ui.add_space(5.0);

                    // Local Tools Drawer (C / Q / O / K / W / M / L)
                    draw_local_tools_drawer(app, ui, &mut frame_any_dragging);
                    ui.add_space(5.0);

                    // Quick AI Action Bar (Auto Ton AI · Auto WB · WB→seria)
                    ui.horizontal(|ui| {
                        if ui.add_sized([132.0, 24.0], egui::Button::new("✦ Auto Ton AI")).clicked() {
                            app.run_auto_tone();
                        }
                        if ui.add_sized([92.0, 24.0], egui::Button::new("Auto WB")).clicked() {
                            app.run_auto_wb();
                        }
                        if ui.add_sized([94.0, 24.0], egui::Button::new("↺ Czyste 0%")).clicked() {
                            app.apply_clean_original();
                        }
                    });
                    ui.add_space(6.0);

                    let mut p = app.params.clone();
                    let mut any_changed = false;
                    let mut any_dragging = false;
                    let mut commit_label: Option<&'static str> = None;
                    let mut new_hint: Option<&'static str> = None;
                    let mut reset_sec: Option<&'static str> = None;

                    let mut run_sl = |ui: &mut egui::Ui,
                                      lbl: &'static str,
                                      hint: &'static str,
                                      v: &mut f32,
                                      rng: std::ops::RangeInclusive<f32>,
                                      def: f32,
                                      fmt: SliderFmt,
                                      rail: RailStyle| {
                        let r = studio_slider_styled(ui, lbl, v, rng, def, fmt, rail);
                        if r.changed { any_changed = true; }
                        if r.dragging { any_dragging = true; }
                        if r.committed { commit_label = Some(lbl); }
                        if r.hovered { new_hint = Some(hint); }
                    };

                    // ═══ SEKCJA 1: Podstawowe ═══
                    let mut open1 = app.open_sections.contains("Podstawowe");
                    if accordion_header_ex(ui, "Podstawowe", app.section_active_count("Podstawowe"), &mut open1, None) {
                        reset_sec = Some("Podstawowe");
                    }
                    if open1 {
                        app.open_sections.insert("Podstawowe".into());
                        ui.add_space(2.0);
                        run_sl(ui, "Temperatura", "Temperatura barwowa (Bradford CAT): chłodny błękit ↔ ciepły bursztyn.", &mut p.temp, -1.0..=1.0, 0.0, SliderFmt::SignedPct, RailStyle::Temperature);
                        run_sl(ui, "Odcień (Tint)", "Korekta zafarbu zieleni ↔ magenty w przestrzeni Bradford.", &mut p.tint, -1.0..=1.0, 0.0, SliderFmt::SignedPct, RailStyle::Tint);
                        run_sl(ui, "Ekspozycja", "Ekspozycja liniowa EV z filmową ochroną prześwietleń.", &mut p.exposure, -2.0..=2.0, 0.0, SliderFmt::Ev, RailStyle::Neutral);
                        run_sl(ui, "Kontrast", "Krzywa S w OKLab bez przesunięcia odcienia skóry.", &mut p.contrast, -1.0..=1.0, 0.0, SliderFmt::SignedPct, RailStyle::Neutral);
                        run_sl(ui, "Jasność", "Krzywa półtonów w OKLab L — rozjaśnia środek bez utraty świateł.", &mut p.brightness, -1.0..=1.0, 0.0, SliderFmt::SignedPct, RailStyle::Neutral);
                        run_sl(ui, "Światła", "Odzyskiwanie detali w najjaśniejszych partiach kadru.", &mut p.highlights, -1.0..=1.0, 0.0, SliderFmt::SignedPct, RailStyle::Neutral);
                        run_sl(ui, "Cienie", "Otwieranie szczegółów w ciemnych partiach i tle.", &mut p.shadows, -1.0..=1.0, 0.0, SliderFmt::SignedPct, RailStyle::Neutral);
                        run_sl(ui, "Biele", "Punkt bieli w OKLab — regulacja górnego progu jasności.", &mut p.whites, -1.0..=1.0, 0.0, SliderFmt::SignedPct, RailStyle::Neutral);
                        run_sl(ui, "Czernie", "Punkt czerni w OKLab — głębia najciemniejszych tonów.", &mut p.blacks, -1.0..=1.0, 0.0, SliderFmt::SignedPct, RailStyle::Neutral);
                        run_sl(ui, "Zamglenie", "Usuwanie zamglenia (Dehaze) przywracające mikrokontrast.", &mut p.dehaze, -1.0..=1.0, 0.0, SliderFmt::SignedPct, RailStyle::Neutral);
                        run_sl(ui, "Jaskrawość", "Podbija zgaszone kolory, chroniąc naturalny odcień skóry.", &mut p.vibrance, -1.0..=1.0, 0.0, SliderFmt::SignedPct, RailStyle::Vibrance);
                        run_sl(ui, "Nasycenie", "Równomierne nasycenie wszystkich barw w OKLab.", &mut p.saturation, -1.0..=1.0, 0.0, SliderFmt::SignedPct, RailStyle::Vibrance);
                        run_sl(ui, "Przejrzystość", "Lokalny kontrast półtonów (Fast LLF), oszczędzający skórę.", &mut p.clarity, -1.0..=1.0, 0.0, SliderFmt::SignedPct, RailStyle::Neutral);
                        run_sl(ui, "Winieta", "Delikatne przyciemnienie lub rozjaśnienie krawędzi kadru.", &mut p.vignette, -1.0..=1.0, 0.0, SliderFmt::SignedPct, RailStyle::Neutral);
                    } else {
                        app.open_sections.remove("Podstawowe");
                    }
                    ui.add_space(4.0);

                    // ═══ SEKCJA 1B: Krzywa tonalna (RGB / R / G / B) ═══
                    let mut curve_changed = false;
                    let mut curve_dragging = false;
                    let mut curve_commit: Option<&'static str> = None;
                    let mut open_curve = app.open_sections.contains("Krzywa tonalna");
                    if accordion_header_ex(ui, "Krzywa tonalna", app.section_active_count("Krzywa tonalna"), &mut open_curve, None) {
                        reset_sec = Some("Krzywa tonalna");
                    }
                    if open_curve {
                        app.open_sections.insert("Krzywa tonalna".into());
                        ui.add_space(3.0);
                        draw_tone_curve_widget(
                            app,
                            &mut p,
                            ui,
                            &mut curve_changed,
                            &mut curve_dragging,
                            &mut curve_commit,
                        );
                    } else {
                        app.open_sections.remove("Krzywa tonalna");
                    }
                    ui.add_space(4.0);

                    // ═══ SEKCJA 2: Portret 3D ═══
                    let mut open2 = app.open_sections.contains("Portret 3D");
                    if accordion_header_ex(ui, "Portret 3D", app.section_active_count("Portret 3D"), &mut open2, None) {
                        reset_sec = Some("Portret 3D");
                    }
                    if open2 {
                        app.open_sections.insert("Portret 3D".into());
                        ui.add_space(2.0);
                        run_sl(ui, "Dodge & Burn v2", "Równanie tonalne skóry z pełnym zachowaniem naturalnych porów.", &mut p.db, 0.0..=1.0, 0.40, SliderFmt::UnsignedPct, RailStyle::Neutral);
                        run_sl(ui, "Plastyka 3D", "Rzeźbienie światłocienia na mapie głębi bez efektu halo.", &mut p.plastic, 0.0..=1.0, 0.30, SliderFmt::UnsignedPct, RailStyle::Neutral);
                        run_sl(ui, "Światło 3D: Poz.", "Kierunek wirtualnego światła studyjnego: Lewo ↔ Prawo.", &mut p.light_x, -1.0..=1.0, 0.0, SliderFmt::SignedPct, RailStyle::Neutral);
                        run_sl(ui, "Światło 3D: Pion", "Kierunek wirtualnego światła studyjnego: Dół ↔ Góra.", &mut p.light_y, -1.0..=1.0, 0.0, SliderFmt::SignedPct, RailStyle::Neutral);
                        run_sl(ui, "Separacja tła 3D", "Niezależna ekspozycja tła za portretowaną osobą.", &mut p.bg_exposure, -1.0..=1.0, 0.0, SliderFmt::SignedPct, RailStyle::Neutral);
                        run_sl(ui, "Dopełnienie skóry", "Blenda rozświetlająca wyłącznie skórę w OKLCh (cel 52°).", &mut p.skin_fill, -1.0..=1.0, 0.0, SliderFmt::SignedPct, RailStyle::SkinHue);
                        run_sl(ui, "Równanie skóry", "Biofizyczne wyrównanie melaniny i hemoglobiny.", &mut p.skin_even, 0.0..=1.0, 0.0, SliderFmt::UnsignedPct, RailStyle::Neutral);
                        run_sl(ui, "Światło LED", "Ujednolicenie mieszanych zafarbów na twarzy (Dual-Illuminant).", &mut p.mixed_light, 0.0..=1.0, 0.0, SliderFmt::UnsignedPct, RailStyle::Neutral);
                        run_sl(ui, "Czysta skóra", "Redukcja obcych zafarbów z odbić tła na skórze.", &mut p.skin_cast, 0.0..=1.0, 0.0, SliderFmt::UnsignedPct, RailStyle::Neutral);
                        run_sl(ui, "Odcień skóry", "Subtelny obrót barwy skóry: chłodniejszy róż ↔ ciepłe złoto.", &mut p.skin_hue, -1.0..=1.0, 0.0, SliderFmt::SignedPct, RailStyle::SkinHue);
                        run_sl(ui, "Redukcja połysku", "Matowienie tłustych blików na czole i nosie (SUV De-Shine).", &mut p.deshine, 0.0..=1.0, 0.0, SliderFmt::UnsignedPct, RailStyle::Neutral);
                        run_sl(ui, "Niedoskonałości", "Automatyczne usuwanie drobnych skaz z zachowaniem porów.", &mut p.blemish, 0.0..=1.0, 0.0, SliderFmt::UnsignedPct, RailStyle::Neutral);
                        run_sl(ui, "Cienie pod oczami", "Anatomiczne rozjaśnienie cieni pod powiekami.", &mut p.under_eye, 0.0..=1.0, 0.0, SliderFmt::UnsignedPct, RailStyle::Neutral);
                        run_sl(ui, "Oczy i zęby", "Delikatne rozjaśnienie twardówek, tęczówek i zębów.", &mut p.eyes_teeth, 0.0..=1.0, 0.0, SliderFmt::UnsignedPct, RailStyle::Neutral);
                    } else {
                        app.open_sections.remove("Portret 3D");
                    }
                    ui.add_space(4.0);

                    // ═══ SEKCJA 3: Kolor HSL, Grading & .cube 3D LUT ═══
                    let mut open3 = app.open_sections.contains("Kolor HSL");
                    if accordion_header_ex(ui, "Kolor HSL", app.section_active_count("Kolor HSL"), &mut open3, None) {
                        reset_sec = Some("Kolor HSL");
                    }
                    if open3 {
                        app.open_sections.insert("Kolor HSL".into());
                        ui.add_space(2.0);
                        ui.horizontal(|ui| {
                            ui.selectable_value(&mut app.hsl_tab, 0, "Barwa");
                            ui.selectable_value(&mut app.hsl_tab, 1, "Nasycenie");
                            ui.selectable_value(&mut app.hsl_tab, 2, "Jasność");
                        });
                        for (i, &(_, pl_name, _, _)) in HSL_CHANNELS.iter().enumerate() {
                            let target = match app.hsl_tab {
                                0 => &mut p.hsl_hue[i],
                                1 => &mut p.hsl_sat[i],
                                _ => &mut p.hsl_lum[i],
                            };
                            run_sl(ui, pl_name, "8-kanałowy mikser HSL OKLCh chroniący naturalny odcień skóry.", target, -1.0..=1.0, 0.0, SliderFmt::SignedPct, RailStyle::Neutral);
                        }
                        ui.separator();
                        run_sl(ui, "Ciepło cieni", "3-torowy Color Grading OKLab: chłodne ↔ ciepłe cienie.", &mut p.shadow_tone, -1.0..=1.0, 0.0, SliderFmt::SignedPct, RailStyle::SplitTone);
                        run_sl(ui, "Barwa półtonów", "3-torowy Color Grading OKLab: tonacja półtonów.", &mut p.midtone_tone, -1.0..=1.0, 0.0, SliderFmt::SignedPct, RailStyle::SplitTone);
                        run_sl(ui, "Blask świateł", "3-torowy Color Grading OKLab: chłodne ↔ złote światła.", &mut p.highlight_tone, -1.0..=1.0, 0.0, SliderFmt::SignedPct, RailStyle::SplitTone);
                        run_sl(ui, "Balans tonów", "Punkt przejścia między tonacją cieni a świateł.", &mut p.grading_balance, -1.0..=1.0, 0.0, SliderFmt::SignedPct, RailStyle::Neutral);
                        run_sl(ui, "Zieleń (Plener)", "Kontrola zieleni liści i trawy bez wpływu na skórę.", &mut p.hsl_green, -1.0..=1.0, 0.0, SliderFmt::SignedPct, RailStyle::Neutral);
                        run_sl(ui, "Błękit (Niebo)", "Kontrola błękitu nieba i chłodnych cieni na koszulach.", &mut p.hsl_blue, -1.0..=1.0, 0.0, SliderFmt::SignedPct, RailStyle::Neutral);
                        run_sl(ui, "Pełne barwy", "Bogactwo kolorów z zachowaniem przestrzeni gamutu.", &mut p.wide, 0.0..=1.0, 0.0, SliderFmt::UnsignedPct, RailStyle::Vibrance);
                        ui.separator();
                        ui.horizontal(|ui| {
                            if ui.small_button("◧ Wczytaj .cube 3D LUT…").clicked() {
                                if let Some(lp) = rfd::FileDialog::new()
                                    .add_filter("3D LUT (.cube)", &["cube", "CUBE"])
                                    .pick_file()
                                {
                                    app.import_cube_lut(&lp);
                                    p = app.params.clone();
                                }
                            }
                            if p.cube_lut_path.is_some() && ui.small_button("Wyłącz").clicked() {
                                app.clear_cube_lut();
                                p = app.params.clone();
                            }
                        });
                        if let Some(ref lp) = p.cube_lut_path {
                            let fname = std::path::Path::new(lp)
                                .file_name()
                                .and_then(|s| s.to_str())
                                .unwrap_or(lp);
                            ui.label(
                                egui::RichText::new(format!("LUT 3D: {fname}"))
                                    .size(11.0)
                                    .color(ACCENT_TEAL),
                            );
                            run_sl(ui, "Siła LUT 3D", "Stopień mieszania wczytanego profilu 3D LUT .cube.", &mut p.cube_lut_strength, 0.0..=1.0, 1.0, SliderFmt::UnsignedPct, RailStyle::Neutral);
                        }
                    } else {
                        app.open_sections.remove("Kolor HSL");
                    }
                    ui.add_space(4.0);

                    // ═══ SEKCJA 3B: Optyka i Transformacje Obiektywu ═══
                    let mut open_opt = app.open_sections.contains("Optyka");
                    if accordion_header_ex(ui, "Optyka", app.section_active_count("Optyka"), &mut open_opt, None) {
                        reset_sec = Some("Optyka");
                    }
                    if open_opt {
                        app.open_sections.insert("Optyka".into());
                        ui.add_space(3.0);
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 5.0;
                            if ui.small_button("↺ 90°").on_hover_text("Obrót bezstratny 90° w lewo").clicked() {
                                app.rotate_photo_90(-1);
                                p = app.params.clone();
                            }
                            if ui.small_button("↻ 90°").on_hover_text("Obrót bezstratny 90° w prawo").clicked() {
                                app.rotate_photo_90(1);
                                p = app.params.clone();
                            }
                            if ui.selectable_label(p.flip_h, "⇄ Odbij poz.").clicked() {
                                app.toggle_flip_h();
                                p = app.params.clone();
                            }
                            if ui.selectable_label(p.flip_v, "⇅ Odbij pion.").clicked() {
                                app.toggle_flip_v();
                                p = app.params.clone();
                            }
                        });
                        ui.add_space(2.0);
                        run_sl(ui, "Dystorsja", "Korekcja zniekształceń beczkowych / poduszkowych (Brown–Conrady).", &mut p.lens_distortion, -0.5..=0.5, 0.0, SliderFmt::SignedPct, RailStyle::Neutral);
                        run_sl(ui, "Aberracja R", "Korekcja bocznej aberracji chromatycznej (kanał czerwony).", &mut p.lens_ca_red, -1.0..=1.0, 0.0, SliderFmt::SignedPct, RailStyle::Neutral);
                        run_sl(ui, "Aberracja B", "Korekcja bocznej aberracji chromatycznej (kanał niebieski).", &mut p.lens_ca_blue, -1.0..=1.0, 0.0, SliderFmt::SignedPct, RailStyle::Neutral);
                        run_sl(ui, "Usuń obwódki", "Redukcja fioletowych i zielonych obwódek na kontrastowych krawędziach.", &mut p.lens_defringe, 0.0..=1.0, 0.0, SliderFmt::UnsignedPct, RailStyle::Neutral);
                    } else {
                        app.open_sections.remove("Optyka");
                    }
                    ui.add_space(4.0);

                    // ═══ SEKCJA 4: Detal ═══
                    let mut open4 = app.open_sections.contains("Detal");
                    if accordion_header_ex(ui, "Detal", app.section_active_count("Detal"), &mut open4, None) {
                        reset_sec = Some("Detal");
                    }
                    if open4 {
                        app.open_sections.insert("Detal".into());
                        ui.add_space(2.0);
                        run_sl(ui, "Odszumianie", "Odszumianie kierowane luminancją zachowujące detale rzęs.", &mut p.denoise, 0.0..=1.0, 0.0, SliderFmt::UnsignedPct, RailStyle::Neutral);
                        run_sl(ui, "Struktura", "Mikrotekstura bez efektu przeostrzenia krawędzi.", &mut p.texture, -1.0..=1.0, 0.0, SliderFmt::SignedPct, RailStyle::Neutral);
                        run_sl(ui, "Ostrość", "Wyostrzanie portretowe z ochroną skóry.", &mut p.sharpen_amount, 0.0..=1.0, 0.0, SliderFmt::UnsignedPct, RailStyle::Neutral);
                        let mut mode_changed = false;
                        ui.horizontal(|ui| {
                            ui.label(egui::RichText::new("Tryb:").size(11.3).color(TEXT_MUTED));
                            for (key, lbl) in [("portrait", "Portret"), ("rl", "RL"), ("edges", "Krawędzie"), ("soft", "Soft")] {
                                if ui.selectable_label(p.sharpen_mode == key, lbl).clicked() {
                                    p.sharpen_mode = key.to_string();
                                    mode_changed = true;
                                }
                            }
                        });
                        run_sl(ui, "Ziarno 35 mm", "Organiczne monochromatyczne ziarno analogowe 35 mm.", &mut p.grain, 0.0..=1.0, 0.0, SliderFmt::UnsignedPct, RailStyle::Neutral);
                        if mode_changed {
                            app.params.sharpen_mode = p.sharpen_mode.clone();
                            app.dirty = true;
                        }
                    } else {
                        app.open_sections.remove("Detal");
                    }
                    ui.add_space(4.0);

                    // ═══ SEKCJA 5: Wzorzec & ColorChecker 24 ═══
                    let mut open5 = app.open_sections.contains("Wzorzec");
                    if accordion_header_ex(ui, "Wzorzec", app.section_active_count("Wzorzec"), &mut open5, Some(ACCENT_GOLD)) {
                        reset_sec = Some("Wzorzec");
                    }
                    if open5 {
                        app.open_sections.insert("Wzorzec".into());
                        ui.add_space(2.0);
                        ui.horizontal(|ui| {
                            if ui.small_button("♦ Własny wzorzec…").clicked() {
                                if let Some(rp) = rfd::FileDialog::new().pick_file() {
                                    app.set_photo_reference(&rp);
                                }
                            }
                            if ui.small_button("Z serii").clicked() {
                                app.use_series_reference_for_photo();
                            }
                            if app.ref_img.is_some() && ui.small_button("Brak").clicked() {
                                app.set_photo_standalone();
                            }
                        });
                        if let Some(ref rf) = app.ref_img {
                            let nm = rf.path.file_name().and_then(|s| s.to_str()).unwrap_or("wzorzec");
                            ui.label(egui::RichText::new(format!("Aktywny: {nm}")).size(11.3).color(ACCENT_GOLD));
                        }
                        run_sl(ui, "Siła wzorca", "Stopień dopasowania kolorystyki do aktywnego wzorca.", &mut p.strength, 0.0..=1.0, 1.0, SliderFmt::UnsignedPct, RailStyle::Neutral);
                        run_sl(ui, "Ochrona skóry", "Chroni naturalny odcień karnacji podczas dopasowania wzorca.", &mut p.skin, 0.0..=1.0, 1.0, SliderFmt::UnsignedPct, RailStyle::Neutral);

                        ui.add_space(4.0);
                        ui.separator();
                        ui.strong("ColorChecker 24 (Kalibracja ΔE₀₀)");
                        ui.horizontal(|ui| {
                            if ui.small_button("4 narożniki").clicked() {
                                app.cc_corners.clear();
                                app.active_tool = LocalTool::ColorChecker;
                                app.status = "ColorChecker 24: kliknij 4 narożniki tablicy (LG → PG → PD → LD)".into();
                            }
                            if ui.small_button("Wczytaj kartę…").clicked() {
                                if let Some(cp) = rfd::FileDialog::new().pick_file() {
                                    app.calibrate_colorchecker_from_file(&cp);
                                }
                            }
                            if app.params.cc_measured.is_some() && ui.small_button("Wyłącz").clicked() {
                                app.clear_colorchecker();
                            }
                        });
                        if let Some(ref rep) = app.cc_report {
                            ui.label(egui::RichText::new(rep.summary_pl()).size(10.8).color(ACCENT_TEAL));
                        }
                    } else {
                        app.open_sections.remove("Wzorzec");
                    }

                    drop(run_sl);
                    any_changed |= curve_changed;
                    any_dragging |= curve_dragging;
                    frame_any_dragging |= any_dragging;
                    if commit_label.is_none() {
                        commit_label = curve_commit;
                    }
                    if let Some(h) = new_hint {
                        app.hovered_hint = h.to_string();
                    }
                    if let Some(sec) = reset_sec {
                        app.reset_section(sec);
                    } else if any_changed {
                        app.params = p;
                        app.mark_slider_drag(any_dragging);
                    }
                    if let Some(lbl) = commit_label {
                        app.record_history(lbl);
                    }
                });
            });
    }

    // ═══ CENTRAL STUDIO VIEWPORT + SLIM TOP EXIF BAR + CLEAN BOTTOM CONTROL BAR ═══
    egui::CentralPanel::default()
        .frame(egui::Frame::none().fill(BG_CANVAS).inner_margin(6.0))
        .show(ctx, |ui| {
            // Slim top canvas metadata strip (Filename · Camera/Lens · EXIF shooting summary)
            if let Some(cur) = app.photos.get(app.idx) {
                let nm = cur.file_name().and_then(|s| s.to_str()).unwrap_or("");
                egui::TopBottomPanel::top("viewport_exif_strip")
                    .exact_height(22.0)
                    .frame(
                        egui::Frame::none()
                            .fill(egui::Color32::from_rgb(18, 20, 25))
                            .inner_margin(egui::Margin::symmetric(8.0, 2.0)),
                    )
                    .show_inside(ui, |ui| {
                        ui.horizontal_centered(|ui| {
                            ui.label(
                                egui::RichText::new(format!("{}/{} · {nm}", app.idx + 1, app.photos.len()))
                                    .strong()
                                    .size(11.0)
                                    .color(TEXT_PRIMARY),
                            );
                            if let Some(ref src) = app.src {
                                if !src.exif_camera.is_empty() {
                                    ui.label(egui::RichText::new("·").color(TEXT_MUTED));
                                    ui.label(egui::RichText::new(&src.exif_camera).size(10.8).color(TEXT_MUTED));
                                }
                                if !src.exif_shooting.is_empty() {
                                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                        ui.label(
                                            egui::RichText::new(&src.exif_shooting)
                                                .monospace()
                                                .size(10.8)
                                                .color(ACCENT_GOLD),
                                        );
                                    });
                                }
                            }
                        });
                    });
            }

            // Bottom Viewport Control Bar (spacious, collision-free even with Left & Right panels open!)
            egui::TopBottomPanel::bottom("viewport_control_bar")
                .exact_height(32.0)
                .frame(
                    egui::Frame::none()
                        .fill(egui::Color32::from_rgb(22, 24, 30))
                        .stroke(egui::Stroke::new(1.0_f32, BORDER_SUBTLE))
                        .rounding(5.0)
                        .inner_margin(egui::Margin::symmetric(8.0, 4.0)),
                )
                .show_inside(ui, |ui| {
                    ui.horizontal_centered(|ui| {
                        ui.spacing_mut().item_spacing.x = 4.0;
                        if ui.selectable_label(app.show_left_panel, "◫").on_hover_text("Pokaż / ukryj panel presetów i historii (F7)").clicked() {
                            app.show_left_panel = !app.show_left_panel;
                        }
                        if ui.selectable_label(app.show_filmstrip, "▤").on_hover_text("Pokaż / ukryj pasek miniaturek (F6)").clicked() {
                            app.show_filmstrip = !app.show_filmstrip;
                        }
                        if ui.add_enabled(app.idx > 0, egui::Button::new("◀").small()).clicked() {
                            app.select_photo(app.idx - 1);
                        }
                        if ui.add_enabled(app.idx + 1 < app.photos.len(), egui::Button::new("▶").small()).clicked() {
                            app.select_photo(app.idx + 1);
                        }
                        ui.separator();
                        for (cv, lbl) in [
                            (CanvasView::Wynik, "Wynik"),
                            (CanvasView::Przed, "Przed"),
                            (CanvasView::PrzedPo, "Przed|Po"),
                            (CanvasView::Podzial, "Podział"),
                            (CanvasView::ZWzorcem, "Wzorzec"),
                        ] {
                            if ui.selectable_label(app.canvas_view == cv, lbl).clicked() {
                                app.canvas_view = cv;
                            }
                        }
                        if app.canvas_view == CanvasView::Podzial {
                            ui.add(egui::Slider::new(&mut app.split_pos, 0.05..=0.95).show_value(false));
                        }

                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.small_button("100%").clicked() {
                                app.zoom = 2.0;
                            }
                            if ui.small_button("Dopasuj").clicked() {
                                app.zoom = 1.0;
                                app.pan = egui::Vec2::ZERO;
                            }
                            ui.separator();
                            for star in (1..=5u8).rev() {
                                let filled = app.params.rating >= star;
                                if ui
                                    .small_button(
                                        egui::RichText::new(if filled { "★" } else { "☆" })
                                            .color(if filled { ACCENT_GOLD } else { TEXT_MUTED }),
                                    )
                                    .clicked()
                                {
                                    app.set_rating(if app.params.rating == star { 0 } else { star });
                                }
                            }
                            if ui
                                .selectable_label(
                                    app.params.flag < 0,
                                    egui::RichText::new("✕").color(if app.params.flag < 0 { FLAG_REJECT } else { TEXT_MUTED }),
                                )
                                .on_hover_text("Odrzucone (X)")
                                .clicked()
                            {
                                app.set_flag(if app.params.flag < 0 { 0 } else { -1 });
                            }
                            if ui
                                .selectable_label(
                                    app.params.flag > 0,
                                    egui::RichText::new("⚑").color(if app.params.flag > 0 { FLAG_PICK } else { TEXT_MUTED }),
                                )
                                .on_hover_text("Wybrane (P)")
                                .clicked()
                            {
                                app.set_flag(if app.params.flag > 0 { 0 } else { 1 });
                            }
                        });
                    });
                });

            let avail = ui.available_size();
            let view_mode = if app.hold_original { CanvasView::Przed } else { app.canvas_view };

            match view_mode {
                CanvasView::Wynik | CanvasView::Przed => {
                    let tex_opt = if view_mode == CanvasView::Przed { &app.tex_src } else { &app.tex_res };
                    if let Some(tex) = tex_opt.clone() {
                        let sz = tex.size_vec2();
                        let scale = ((avail.x - 16.0) / sz.x).min((avail.y - 16.0) / sz.y).max(0.05) * app.zoom;
                        let draw_sz = sz * scale;
                        let (rect, resp) = ui.allocate_exact_size(avail, egui::Sense::click_and_drag());
                        let img_rect = egui::Rect::from_center_size(rect.center() + app.pan, draw_sz);
                        let painter = ui.painter_at(rect);
                        painter.image(
                            tex.id(),
                            img_rect,
                            egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                            egui::Color32::WHITE,
                        );

                        let to_screen = |nx: f32, ny: f32| {
                            egui::pos2(img_rect.left() + nx * img_rect.width(), img_rect.top() + ny * img_rect.height())
                        };
                        let to_norm = |pos: egui::Pos2| {
                            [
                                ((pos.x - img_rect.left()) / img_rect.width()).clamp(0.0, 1.0),
                                ((pos.y - img_rect.top()) / img_rect.height()).clamp(0.0, 1.0),
                            ]
                        };

                        // ── Live Ruby Selection Overlay for Content-Aware Object Removal (`Obiekt O`) ──
                        if app.active_tool == LocalTool::ObjectRemove {
                            let ruby_fill = egui::Color32::from_rgba_unmultiplied(238, 66, 98, 120);
                            let ruby_edge = egui::Stroke::new(2.0_f32, egui::Color32::from_rgb(255, 118, 144));
                            let min_px = img_rect.width().min(img_rect.height());

                            for sh in &app.pending_obj_shapes {
                                match sh {
                                    ObjectShape::Brush { size, points } => {
                                        let r = (size * min_px).max(3.0);
                                        for pt in points {
                                            painter.circle_filled(to_screen(pt[0], pt[1]), r, ruby_fill);
                                        }
                                        if points.len() >= 2 {
                                            let screen_pts: Vec<egui::Pos2> = points.iter().map(|p| to_screen(p[0], p[1])).collect();
                                            painter.add(egui::Shape::line(screen_pts, egui::Stroke::new(r * 2.0, ruby_fill)));
                                        }
                                    }
                                    ObjectShape::Lasso { points } => {
                                        if points.len() >= 3 {
                                            let screen_pts: Vec<egui::Pos2> = points.iter().map(|p| to_screen(p[0], p[1])).collect();
                                            painter.add(egui::Shape::closed_line(screen_pts.clone(), ruby_edge));
                                            painter.add(egui::Shape::convex_polygon(screen_pts, ruby_fill, egui::Stroke::NONE));
                                        }
                                    }
                                    ObjectShape::Rect { x0, y0, x1, y1 } => {
                                        let r = egui::Rect::from_two_pos(to_screen(*x0, *y0), to_screen(*x1, *y1));
                                        painter.rect_filled(r, 2.0, ruby_fill);
                                        painter.rect_stroke(r, 2.0, ruby_edge);
                                    }
                                }
                            }
                            if !app.active_stroke_pts.is_empty() {
                                let screen_pts: Vec<egui::Pos2> = app.active_stroke_pts.iter().map(|p| to_screen(p[0], p[1])).collect();
                                match app.obj_select_kind {
                                    ObjectSelectKind::Brush => {
                                        let r = (app.obj_brush_size * min_px).max(3.0);
                                        painter.add(egui::Shape::line(screen_pts, egui::Stroke::new(r * 2.0, ruby_fill)));
                                    }
                                    ObjectSelectKind::Lasso => {
                                        painter.add(egui::Shape::line(screen_pts, ruby_edge));
                                    }
                                    ObjectSelectKind::Rect => {}
                                }
                            }
                            if let (Some(a), Some(b)) = (app.pending_rect_start, app.pending_rect_cur) {
                                let r = egui::Rect::from_two_pos(to_screen(a[0], a[1]), to_screen(b[0], b[1]));
                                painter.rect_filled(r, 2.0, ruby_fill);
                                painter.rect_stroke(r, 2.0, ruby_edge);
                            }
                        }

                        // ── Live Golden Rule-of-Thirds Crop Overlay (`Kadr C`) ──
                        if app.active_tool == LocalTool::Crop {
                            let c = app.params.crop.unwrap_or([0.05, 0.05, 0.95, 0.95]);
                            let cr = egui::Rect::from_two_pos(to_screen(c[0], c[1]), to_screen(c[2], c[3]));
                            let dim = egui::Color32::from_rgba_unmultiplied(0, 0, 0, 140);
                            painter.rect_filled(egui::Rect::from_min_max(img_rect.min, egui::pos2(img_rect.max.x, cr.min.y)), 0.0, dim);
                            painter.rect_filled(egui::Rect::from_min_max(egui::pos2(img_rect.min.x, cr.max.y), img_rect.max), 0.0, dim);
                            painter.rect_filled(egui::Rect::from_min_max(egui::pos2(img_rect.min.x, cr.min.y), egui::pos2(cr.min.x, cr.max.y)), 0.0, dim);
                            painter.rect_filled(egui::Rect::from_min_max(egui::pos2(cr.max.x, cr.min.y), egui::pos2(img_rect.max.x, cr.max.y)), 0.0, dim);
                            painter.rect_stroke(cr, 0.0, egui::Stroke::new(2.0_f32, ACCENT_GOLD));
                            let gstroke = egui::Stroke::new(1.0_f32, egui::Color32::from_rgba_unmultiplied(235, 168, 52, 130));
                            for k in 1..3 {
                                let t = k as f32 / 3.0;
                                let vx = cr.left() + cr.width() * t;
                                let hy = cr.top() + cr.height() * t;
                                painter.line_segment([egui::pos2(vx, cr.top()), egui::pos2(vx, cr.bottom())], gstroke);
                                painter.line_segment([egui::pos2(cr.left(), hy), egui::pos2(cr.right(), hy)], gstroke);
                            }
                        }

                        // ── ColorChecker 24 4-Corner Overlay ──
                        if app.active_tool == LocalTool::ColorChecker && !app.cc_corners.is_empty() {
                            let pts: Vec<egui::Pos2> = app.cc_corners.iter().map(|c| to_screen(c[0], c[1])).collect();
                            for (i, pt) in pts.iter().enumerate() {
                                painter.circle_filled(*pt, 6.0, ACCENT_GOLD);
                                painter.text(
                                    *pt + egui::vec2(8.0, -8.0),
                                    egui::Align2::LEFT_BOTTOM,
                                    format!("{}", i + 1),
                                    egui::FontId::proportional(13.0),
                                    ACCENT_GOLD,
                                );
                            }
                            if pts.len() >= 2 {
                                painter.add(egui::Shape::line(pts, egui::Stroke::new(2.0_f32, ACCENT_TEAL)));
                            }
                        }

                        // ── Interactive Local Adjustment Masks Overlay (`Maski L`) ──
                        if app.active_tool == LocalTool::LocalMasks {
                            if let Some(mask) = app
                                .selected_mask_idx
                                .and_then(|i| app.params.local_masks.get(i))
                            {
                                match mask.shape {
                                    MaskKind::Linear { x0, y0, x1, y1 } => {
                                        let p0 = to_screen(x0, y0);
                                        let p1 = to_screen(x1, y1);
                                        let dir = p1 - p0;
                                        let perp = egui::vec2(-dir.y, dir.x).normalized() * 68.0;
                                        painter.line_segment([p0 - perp, p0 + perp], egui::Stroke::new(1.5_f32, ACCENT_GOLD));
                                        painter.line_segment([p1 - perp, p1 + perp], egui::Stroke::new(1.5_f32, ACCENT_TEAL));
                                        painter.line_segment([p0, p1], egui::Stroke::new(1.8_f32, egui::Color32::from_rgba_unmultiplied(240, 242, 248, 200)));
                                        painter.circle_filled(p0, 6.5, ACCENT_GOLD);
                                        painter.circle_stroke(p0, 6.5, egui::Stroke::new(1.6_f32, BG_CANVAS));
                                        painter.circle_filled(p1, 5.5, ACCENT_TEAL);
                                        painter.circle_stroke(p1, 5.5, egui::Stroke::new(1.6_f32, BG_CANVAS));
                                    }
                                    MaskKind::Radial { cx, cy, rx, ry, feather, .. } => {
                                        let pc = to_screen(cx, cy);
                                        let mut outer_pts = Vec::with_capacity(49);
                                        let mut inner_pts = Vec::with_capacity(49);
                                        let inner_scale = (1.0 - feather.clamp(0.05, 1.0)).max(0.05);
                                        for k in 0..=48 {
                                            let a = (k as f32 / 48.0) * std::f32::consts::TAU;
                                            let (ca, sa) = (a.cos(), a.sin());
                                            outer_pts.push(to_screen(cx + rx * ca, cy + ry * sa));
                                            inner_pts.push(to_screen(
                                                cx + rx * inner_scale * ca,
                                                cy + ry * inner_scale * sa,
                                            ));
                                        }
                                        painter.add(egui::Shape::line(outer_pts, egui::Stroke::new(1.8_f32, ACCENT_GOLD)));
                                        painter.add(egui::Shape::line(
                                            inner_pts,
                                            egui::Stroke::new(1.1_f32, egui::Color32::from_rgba_unmultiplied(74, 200, 186, 175)),
                                        ));
                                        let rim = to_screen(cx + rx, cy);
                                        let bot = to_screen(cx, cy + ry);
                                        painter.circle_filled(pc, 6.5, ACCENT_GOLD);
                                        painter.circle_stroke(pc, 6.5, egui::Stroke::new(1.6_f32, BG_CANVAS));
                                        painter.circle_filled(rim, 5.5, ACCENT_TEAL);
                                        painter.circle_stroke(rim, 5.5, egui::Stroke::new(1.6_f32, BG_CANVAS));
                                        painter.circle_filled(bot, 5.5, ACCENT_TEAL);
                                        painter.circle_stroke(bot, 5.5, egui::Stroke::new(1.6_f32, BG_CANVAS));
                                    }
                                }
                            }
                        }

                        // Mouse gestures
                        let scroll = ui.input(|i| i.raw_scroll_delta.y);
                        if resp.hovered() && scroll.abs() > 0.1 {
                            app.zoom = (app.zoom * (1.0 + scroll * 0.0015)).clamp(0.4, 6.0);
                        }
                        if app.active_tool == LocalTool::LocalMasks {
                            if let Some(si) = app.selected_mask_idx {
                                if si < app.params.local_masks.len() {
                                    if resp.drag_started() {
                                        if let Some(pos) = resp.interact_pointer_pos() {
                                            let shape = app.params.local_masks[si].shape.clone();
                                            app.mask_drag_handle = match shape {
                                                MaskKind::Linear { x0, y0, x1, y1 } => {
                                                    let d0 = to_screen(x0, y0).distance(pos);
                                                    let d1 = to_screen(x1, y1).distance(pos);
                                                    if d0 <= d1 && d0 < 28.0 {
                                                        Some(0)
                                                    } else if d1 < 28.0 {
                                                        Some(1)
                                                    } else if img_rect.contains(pos) {
                                                        Some(2) // drag whole new gradient
                                                    } else {
                                                        None
                                                    }
                                                }
                                                MaskKind::Radial { cx, cy, rx, ry, .. } => {
                                                    let dc = to_screen(cx, cy).distance(pos);
                                                    let dr = to_screen(cx + rx, cy).distance(pos);
                                                    let db = to_screen(cx, cy + ry).distance(pos);
                                                    if dr < 24.0 {
                                                        Some(1)
                                                    } else if db < 24.0 {
                                                        Some(2)
                                                    } else if dc < 36.0 || img_rect.contains(pos) {
                                                        Some(0)
                                                    } else {
                                                        None
                                                    }
                                                }
                                            };
                                            if app.mask_drag_handle == Some(2) {
                                                if let MaskKind::Linear { ref mut x0, ref mut y0, ref mut x1, ref mut y1 } =
                                                    app.params.local_masks[si].shape
                                                {
                                                    let np = to_norm(pos);
                                                    *x0 = np[0];
                                                    *y0 = np[1];
                                                    *x1 = np[0];
                                                    *y1 = np[1];
                                                }
                                            }
                                        }
                                    }
                                    if resp.dragged() {
                                        if let (Some(h), Some(pos)) = (app.mask_drag_handle, resp.interact_pointer_pos()) {
                                            let np = to_norm(pos);
                                            match &mut app.params.local_masks[si].shape {
                                                MaskKind::Linear { x0, y0, x1, y1 } => {
                                                    if h == 0 {
                                                        *x0 = np[0];
                                                        *y0 = np[1];
                                                    } else {
                                                        *x1 = np[0];
                                                        *y1 = np[1];
                                                    }
                                                }
                                                MaskKind::Radial { cx, cy, rx, ry, .. } => {
                                                    if h == 0 {
                                                        *cx = np[0];
                                                        *cy = np[1];
                                                    } else if h == 1 {
                                                        *rx = (np[0] - *cx).abs().clamp(0.03, 1.0);
                                                    } else {
                                                        *ry = (np[1] - *cy).abs().clamp(0.03, 1.0);
                                                    }
                                                }
                                            }
                                            app.mark_slider_drag(true);
                                        }
                                    }
                                    if resp.drag_stopped() && app.mask_drag_handle.is_some() {
                                        app.mask_drag_handle = None;
                                        app.mark_slider_drag(false);
                                        app.record_history("Pozycja maski lokalnej");
                                    }
                                }
                            }
                        } else if app.active_tool == LocalTool::WbDrop && resp.clicked() {
                            if let Some(pos) = resp.interact_pointer_pos() {
                                if img_rect.contains(pos) {
                                    let [nx, ny] = to_norm(pos);
                                    app.sample_wb_eyedropper(nx, ny);
                                }
                            }
                        } else if app.active_tool == LocalTool::ColorChecker && resp.clicked() {
                            if let Some(pos) = resp.interact_pointer_pos() {
                                if img_rect.contains(pos) {
                                    let [nx, ny] = to_norm(pos);
                                    app.add_colorchecker_corner(nx, ny);
                                }
                            }
                        } else if app.active_tool == LocalTool::Crop {
                            if resp.drag_started() {
                                if let Some(pos) = resp.interact_pointer_pos() {
                                    if img_rect.contains(pos) {
                                        app.crop_drag_start = Some(to_norm(pos));
                                    }
                                }
                            }
                            if resp.dragged() {
                                if let (Some(a), Some(pos)) = (app.crop_drag_start, resp.interact_pointer_pos()) {
                                    let b = to_norm(pos);
                                    let x0 = a[0].min(b[0]);
                                    let y0 = a[1].min(b[1]);
                                    let x1 = a[0].max(b[0]).max(x0 + 0.05).min(1.0);
                                    let y1 = a[1].max(b[1]).max(y0 + 0.05).min(1.0);
                                    app.params.crop = Some([x0, y0, x1, y1]);
                                    app.params.aspect = "free".into();
                                }
                            }
                            if resp.drag_stopped() && app.crop_drag_start.is_some() {
                                app.crop_drag_start = None;
                                app.record_history("Kadrowanie");
                            }
                        } else if app.active_tool == LocalTool::ObjectRemove && app.obj_select_kind == ObjectSelectKind::Rect {
                            if resp.drag_started() {
                                if let Some(pos) = resp.interact_pointer_pos() {
                                    if img_rect.contains(pos) {
                                        let p = to_norm(pos);
                                        app.pending_rect_start = Some(p);
                                        app.pending_rect_cur = Some(p);
                                    }
                                }
                            }
                            if resp.dragged() {
                                if let Some(pos) = resp.interact_pointer_pos() {
                                    app.pending_rect_cur = Some(to_norm(pos));
                                }
                            }
                            if resp.drag_stopped() {
                                if let (Some(a), Some(b)) = (app.pending_rect_start.take(), app.pending_rect_cur.take()) {
                                    if (a[0] - b[0]).abs() > 0.005 && (a[1] - b[1]).abs() > 0.005 {
                                        app.pending_obj_shapes.push(ObjectShape::Rect {
                                            x0: a[0].min(b[0]),
                                            y0: a[1].min(b[1]),
                                            x1: a[0].max(b[0]),
                                            y1: a[1].max(b[1]),
                                        });
                                    }
                                }
                            }
                        } else if matches!(
                            app.active_tool,
                            LocalTool::Heal | LocalTool::Brush | LocalTool::MaskAi | LocalTool::ObjectRemove
                        ) {
                            if resp.dragged() || resp.clicked() {
                                if let Some(pos) = resp.interact_pointer_pos() {
                                    if img_rect.contains(pos) {
                                        app.active_stroke_pts.push(to_norm(pos));
                                    }
                                }
                            }
                            if resp.drag_stopped() || resp.clicked() {
                                app.commit_local_stroke();
                            }
                        } else if resp.dragged() && app.zoom > 1.01 {
                            app.pan += resp.drag_delta();
                        }
                    } else {
                        ui.centered_and_justified(|ui| {
                            ui.label(egui::RichText::new("Otwórz zdjęcie lub przejdź do Biblioteki (G).").size(15.0).color(TEXT_MUTED));
                        });
                    }
                }
                CanvasView::Podzial => {
                    if let (Some(ts), Some(tr)) = (app.tex_src.clone(), app.tex_res.clone()) {
                        let sz = tr.size_vec2();
                        let scale = ((avail.x - 16.0) / sz.x).min((avail.y - 16.0) / sz.y).max(0.05) * app.zoom;
                        let draw_sz = sz * scale;
                        let (rect, _) = ui.allocate_exact_size(avail, egui::Sense::hover());
                        let img_rect = egui::Rect::from_center_size(rect.center() + app.pan, draw_sz);
                        let split_x = img_rect.left() + img_rect.width() * app.split_pos;
                        let left_rect = egui::Rect::from_min_max(img_rect.min, egui::pos2(split_x, img_rect.max.y));
                        let right_rect = egui::Rect::from_min_max(egui::pos2(split_x, img_rect.min.y), img_rect.max);
                        let painter = ui.painter_at(rect);
                        painter.image(ts.id(), left_rect, egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(app.split_pos, 1.0)), egui::Color32::WHITE);
                        painter.image(tr.id(), right_rect, egui::Rect::from_min_max(egui::pos2(app.split_pos, 0.0), egui::pos2(1.0, 1.0)), egui::Color32::WHITE);
                        painter.line_segment([egui::pos2(split_x, img_rect.top()), egui::pos2(split_x, img_rect.bottom())], egui::Stroke::new(2.0_f32, ACCENT_GOLD));
                    }
                }
                CanvasView::PrzedPo => {
                    ui.columns(2, |cols| {
                        cols[0].vertical_centered(|ui| {
                            ui.label(egui::RichText::new("Przed (Oryginał)").size(11.5).color(TEXT_MUTED));
                            if let Some(ts) = &app.tex_src {
                                let sz = ts.size_vec2();
                                let sc = ((avail.x * 0.48) / sz.x).min((avail.y - 30.0) / sz.y).max(0.05);
                                ui.image((ts.id(), sz * sc));
                            }
                        });
                        cols[1].vertical_centered(|ui| {
                            ui.label(egui::RichText::new("Po (Wynik)").size(11.5).color(ACCENT_GOLD));
                            if let Some(tr) = &app.tex_res {
                                let sz = tr.size_vec2();
                                let sc = ((avail.x * 0.48) / sz.x).min((avail.y - 30.0) / sz.y).max(0.05);
                                ui.image((tr.id(), sz * sc));
                            }
                        });
                    });
                }
                CanvasView::ZWzorcem => {
                    ui.columns(3, |cols| {
                        cols[0].vertical_centered(|ui| {
                            ui.label(egui::RichText::new("Przed (Źródło)").size(11.3).color(TEXT_MUTED));
                            if let Some(ts) = &app.tex_src {
                                let sz = ts.size_vec2();
                                let sc = ((avail.x * 0.31) / sz.x).min((avail.y - 30.0) / sz.y).max(0.05);
                                ui.image((ts.id(), sz * sc));
                            }
                        });
                        cols[1].vertical_centered(|ui| {
                            ui.label(egui::RichText::new("Wynik").size(11.3).color(ACCENT_GOLD));
                            if let Some(tr) = &app.tex_res {
                                let sz = tr.size_vec2();
                                let sc = ((avail.x * 0.31) / sz.x).min((avail.y - 30.0) / sz.y).max(0.05);
                                ui.image((tr.id(), sz * sc));
                            }
                        });
                        cols[2].vertical_centered(|ui| {
                            ui.label(egui::RichText::new("Wzorzec").size(11.3).color(ACCENT_TEAL));
                            if let Some(tf) = &app.tex_ref {
                                let sz = tf.size_vec2();
                                let sc = ((avail.x * 0.31) / sz.x).min((avail.y - 30.0) / sz.y).max(0.05);
                                ui.image((tf.id(), sz * sc));
                            } else {
                                ui.label(egui::RichText::new("Brak aktywnego wzorca — wybierz w sekcji „Wzorzec” lub Bibliotece.").size(11.0).color(TEXT_MUTED));
                            }
                        });
                    });
                }
            }
        });

    frame_any_dragging |= app.mask_drag_handle.is_some();
    app.sync_slider_drag_state(frame_any_dragging);
}
