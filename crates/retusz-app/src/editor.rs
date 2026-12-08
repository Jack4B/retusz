//! Tryb `Edycja (D)` (`retusz-app`):
//! - Live R/G/B/L Histogram + OKLCh Skóra 52° Vectorscope
//! - 1-column 5-section vertical Accordion (`Podstawowe`, `Portret 3D`, `Kolor HSL`, `Detal`, `Wzorzec`) with `• N` badges
//! - Local Tools Drawer (`Kadr C`, `Usuń Q`, `Pędzel K`, `Pipeta W`, `Maska AI M` with `+ Dodaj` / `- Usuń`)
//! - `Auto Ton AI`, `Auto WB`, `Czyste 0%`, `Migawki A/B`, clickable named `Historia zmian`
//! - Central zoom/pan studio canvas (`Wynik | Przed | Przed | Po | Podział | Z wzorcem`) + bottom filmstrip (`F6`).
//! Author: Jack4B.

use crate::state::{CanvasView, LocalTool, RetuszStudioApp};
use crate::theme::{
    accordion_header, studio_slider, SliderFmt, ACCENT_GOLD, ACCENT_TEAL, BG_CANVAS, BG_CARD,
    TEXT_MUTED,
};
use eframe::egui;
use retusz_core::params::Preset;
use retusz_core::tone::HSL_CHANNELS;

fn draw_histogram_and_vectorscope(app: &mut RetuszStudioApp, ui: &mut egui::Ui) {
    ui.horizontal(|ui| {
        ui.strong("Histogram i Skóra OKLCh 52°");
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let clip_txt = format!("J: {:.1}% / {:.1}%", app.histo.lo_pct, app.histo.hi_pct);
            if ui.selectable_label(app.show_clip, clip_txt).on_hover_text("Pokaż przepały i czernie (J)").clicked() {
                app.show_clip = !app.show_clip;
                app.dirty = true;
            }
        });
    });

    ui.horizontal(|ui| {
        // Left: R/G/B/L Histogram (218 x 68)
        let (h_rect, _) = ui.allocate_exact_size(egui::vec2(218.0, 68.0), egui::Sense::hover());
        let p = ui.painter_at(h_rect);
        p.rect_filled(h_rect, 6.0, BG_CANVAS);
        for (bins, col) in [
            (&app.histo.r, egui::Color32::from_rgba_unmultiplied(230, 82, 82, 160)),
            (&app.histo.g, egui::Color32::from_rgba_unmultiplied(92, 204, 120, 160)),
            (&app.histo.b, egui::Color32::from_rgba_unmultiplied(88, 148, 240, 160)),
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

        // Right: OKLCh 52° Skin Vectorscope (82 x 68)
        let (v_rect, _) = ui.allocate_exact_size(egui::vec2(82.0, 68.0), egui::Sense::hover());
        let vp = ui.painter_at(v_rect);
        vp.rect_filled(v_rect, 6.0, BG_CANVAS);
        let center = v_rect.center();
        let rad = 28.0f32;
        vp.circle_stroke(center, rad, egui::Stroke::new(0.8_f32, egui::Color32::from_rgb(55, 60, 72)));
        // 52° canonical portrait skin locus line in OKLab (a, b)
        let ang = 52.0f32.to_radians();
        let tip = egui::pos2(center.x + rad * ang.cos(), center.y - rad * ang.sin());
        vp.line_segment([center, tip], egui::Stroke::new(1.3_f32, ACCENT_GOLD));
        for &(a, b) in &app.skin_vectorscope {
            let px = center.x + (a / 0.16).clamp(-1.0, 1.0) * rad;
            let py = center.y - (b / 0.16).clamp(-1.0, 1.0) * rad;
            vp.circle_filled(egui::pos2(px, py), 1.3, egui::Color32::from_rgba_unmultiplied(242, 194, 152, 170));
        }
    });
}

fn draw_local_tools_drawer(app: &mut RetuszStudioApp, ui: &mut egui::Ui) {
    ui.horizontal(|ui| {
        for (tool, lbl) in [
            (LocalTool::Crop, "Kadr C"),
            (LocalTool::Heal, "Usuń Q"),
            (LocalTool::Brush, "Pędzel K"),
            (LocalTool::WbDrop, "Pipeta W"),
            (LocalTool::MaskAi, "Maska M"),
        ] {
            let active = app.active_tool == tool;
            if ui.selectable_label(active, lbl).clicked() {
                app.active_tool = if active { LocalTool::None } else { tool };
                app.show_mask_overlay = app.active_tool == LocalTool::MaskAi;
                app.dirty = true;
            }
        }
    });

    match app.active_tool {
        LocalTool::None => {}
        LocalTool::Crop => {
            egui::Frame::none().fill(BG_CARD).rounding(6.0).inner_margin(6.0).show(ui, |ui| {
                let mut ang = app.params.angle;
                let (ch, cm) = studio_slider(ui, "Prostowanie", &mut ang, -45.0..=45.0, 0.0, SliderFmt::Degrees);
                if ch { app.params.angle = ang; app.dirty = true; }
                if cm { app.record_history("Prostowanie kadru"); }
                ui.horizontal(|ui| {
                    if ui.small_button("Reset kadru").clicked() {
                        app.params.crop = None;
                        app.params.angle = 0.0;
                        app.record_history("Reset kadru");
                        app.dirty = true;
                    }
                });
            });
        }
        LocalTool::Heal => {
            egui::Frame::none().fill(BG_CARD).rounding(6.0).inner_margin(6.0).show(ui, |ui| {
                ui.label(egui::RichText::new("Kliknij lub przeciągnij na zdjęciu, aby usunąć skazę (z zachowaniem porów).").size(11.0).color(TEXT_MUTED));
                ui.add(egui::Slider::new(&mut app.brush_size, 0.008..=0.08).text("Rozmiar"));
                if !app.params.heal_strokes.is_empty() && ui.small_button(format!("Wyczyść usuwania ({})", app.params.heal_strokes.len())).clicked() {
                    app.params.heal_strokes.clear();
                    app.record_history("Wyczyść Usuń (Q)");
                    app.dirty = true;
                }
            });
        }
        LocalTool::Brush => {
            egui::Frame::none().fill(BG_CARD).rounding(6.0).inner_margin(6.0).show(ui, |ui| {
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
            egui::Frame::none().fill(BG_CARD).rounding(6.0).inner_margin(6.0).show(ui, |ui| {
                ui.label(egui::RichText::new("Kliknij neutralny punkt (biel/szarość) na zdjęciu — Bradford CAT wyrówna balans bieli.").size(11.0).color(ACCENT_TEAL));
            });
        }
        LocalTool::MaskAi => {
            egui::Frame::none().fill(BG_CARD).rounding(6.0).inner_margin(6.0).show(ui, |ui| {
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
    }
}

pub fn draw_editor(app: &mut RetuszStudioApp, ctx: &egui::Context) {
    // Bottom Filmstrip (F6) — hidden in Focus mode
    if app.show_filmstrip && !app.focus_mode && !app.photos.is_empty() {
        egui::TopBottomPanel::bottom("editor_filmstrip")
            .exact_height(64.0)
            .show(ctx, |ui| {
                egui::ScrollArea::horizontal().show(ui, |ui| {
                    ui.horizontal_centered(|ui| {
                        let list = app.photos.clone();
                        for (i, p) in list.iter().enumerate() {
                            let nm = p.file_name().and_then(|s| s.to_str()).unwrap_or("foto");
                            let sel = app.idx == i;
                            let btn = egui::SelectableLabel::new(sel, nm);
                            if ui.add_sized([110.0, 44.0], btn).clicked() {
                                app.select_photo(i);
                            }
                        }
                    });
                });
            });
    }

    // Right 1-Column Studio Inspector (hidden in Focus mode)
    if !app.focus_mode {
        egui::SidePanel::right("studio_inspector_v1")
            .resizable(false)
            .exact_width(342.0)
            .show(ctx, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    ui.add_space(6.0);
                    draw_histogram_and_vectorscope(app, ui);
                    ui.add_space(6.0);

                    // Quick Action Strip: Auto Ton AI · Auto WB · Czyste 0%
                    ui.horizontal(|ui| {
                        if ui.add_sized([98.0, 26.0], egui::Button::new("✦ Auto Ton AI")).clicked() {
                            app.run_auto_tone();
                        }
                        if ui.add_sized([96.0, 26.0], egui::Button::new("⚖ Auto WB")).clicked() {
                            app.run_auto_wb();
                        }
                        if ui.add_sized([104.0, 26.0], egui::Button::new("↺ Czyste 0%")).clicked() {
                            app.apply_clean_original();
                        }
                    });
                    ui.add_space(6.0);
                    draw_local_tools_drawer(app, ui);
                    ui.add_space(6.0);
                    ui.separator();

                    // Presets selector
                    ui.horizontal(|ui| {
                        ui.label(egui::RichText::new("Preset:").size(12.0).color(TEXT_MUTED));
                        egui::ComboBox::from_id_salt("preset_v1_combo")
                            .selected_text(&app.selected_preset)
                            .width(190.0)
                            .show_ui(ui, |ui| {
                                let list = app.presets.clone();
                                for pr in list {
                                    let tag = if pr.builtin {
                                        format!("{} ({})", pr.name, pr.category)
                                    } else {
                                        format!("★ {}", pr.name)
                                    };
                                    if ui.selectable_label(app.selected_preset == pr.name, tag).clicked() {
                                        app.params = pr.apply_to(&app.params);
                                        app.selected_preset = pr.name.clone();
                                        app.record_history(format!("Preset: {}", pr.name));
                                        app.dirty = true;
                                    }
                                }
                            });
                        if ui.small_button("+ Zapisz").clicked() {
                            app.show_save_preset = !app.show_save_preset;
                        }
                    });
                    if app.show_save_preset {
                        ui.horizontal(|ui| {
                            ui.text_edit_singleline(&mut app.new_preset_name);
                            if ui.small_button("OK").clicked() && !app.new_preset_name.trim().is_empty() {
                                let name = app.new_preset_name.trim().to_string();
                                let pr = Preset {
                                    name: name.clone(),
                                    category: "Własne".into(),
                                    builtin: false,
                                    params: app.params.clone(),
                                };
                                let path = RetuszStudioApp::presets_dir().join(format!("{name}.retusz-preset.json"));
                                let _ = pr.save_to_file(&path);
                                app.presets = RetuszStudioApp::load_all_presets();
                                app.selected_preset = name;
                                app.new_preset_name.clear();
                                app.show_save_preset = false;
                            }
                        });
                    }
                    ui.add_space(6.0);

                    let mut p = app.params.clone();
                    let mut any_changed = false;
                    let mut commit_label: Option<&'static str> = None;

                    let mut run_sl = |ui: &mut egui::Ui, lbl: &'static str, v: &mut f32, rng: std::ops::RangeInclusive<f32>, def: f32, fmt: SliderFmt| {
                        let (ch, cm) = studio_slider(ui, lbl, v, rng, def, fmt);
                        if ch { any_changed = true; }
                        if cm { commit_label = Some(lbl); }
                    };

                    // ═══ SEKCJA 1: Podstawowe ═══
                    let mut open1 = app.open_sections.contains("Podstawowe");
                    accordion_header(ui, "Podstawowe", app.section_active_count("Podstawowe"), &mut open1, None);
                    if open1 {
                        app.open_sections.insert("Podstawowe".into());
                        ui.add_space(3.0);
                        run_sl(ui, "Ekspozycja", &mut p.exposure, -2.0..=2.0, 0.0, SliderFmt::Ev);
                        run_sl(ui, "Kontrast", &mut p.contrast, -1.0..=1.0, 0.0, SliderFmt::SignedPct);
                        run_sl(ui, "Jasność (Półtony)", &mut p.brightness, -1.0..=1.0, 0.0, SliderFmt::SignedPct);
                        run_sl(ui, "Zamglenie (Dehaze)", &mut p.dehaze, -1.0..=1.0, 0.0, SliderFmt::SignedPct);
                        run_sl(ui, "Światła", &mut p.highlights, -1.0..=1.0, 0.0, SliderFmt::SignedPct);
                        run_sl(ui, "Cienie", &mut p.shadows, -1.0..=1.0, 0.0, SliderFmt::SignedPct);
                        run_sl(ui, "Biele", &mut p.whites, -1.0..=1.0, 0.0, SliderFmt::SignedPct);
                        run_sl(ui, "Czernie", &mut p.blacks, -1.0..=1.0, 0.0, SliderFmt::SignedPct);
                        run_sl(ui, "Temperatura (Bradford)", &mut p.temp, -1.0..=1.0, 0.0, SliderFmt::SignedPct);
                        run_sl(ui, "Odcień (Tint)", &mut p.tint, -1.0..=1.0, 0.0, SliderFmt::SignedPct);
                        run_sl(ui, "Jaskrawość (Vibrance)", &mut p.vibrance, -1.0..=1.0, 0.0, SliderFmt::SignedPct);
                        run_sl(ui, "Nasycenie", &mut p.saturation, -1.0..=1.0, 0.0, SliderFmt::SignedPct);
                        run_sl(ui, "Przejrzystość (Clarity)", &mut p.clarity, -1.0..=1.0, 0.0, SliderFmt::SignedPct);
                        run_sl(ui, "Winieta", &mut p.vignette, -1.0..=1.0, 0.0, SliderFmt::SignedPct);
                    } else {
                        app.open_sections.remove("Podstawowe");
                    }
                    ui.add_space(4.0);

                    // ═══ SEKCJA 2: Portret 3D ═══
                    let mut open2 = app.open_sections.contains("Portret 3D");
                    accordion_header(ui, "Portret 3D", app.section_active_count("Portret 3D"), &mut open2, None);
                    if open2 {
                        app.open_sections.insert("Portret 3D".into());
                        ui.add_space(3.0);
                        run_sl(ui, "Dodge & Burn v2", &mut p.db, 0.0..=1.0, 0.40, SliderFmt::UnsignedPct);
                        run_sl(ui, "Plastyka 3D", &mut p.plastic, 0.0..=1.0, 0.30, SliderFmt::UnsignedPct);
                        run_sl(ui, "Światło 3D: Lewo ↔ Prawo", &mut p.light_x, -1.0..=1.0, 0.0, SliderFmt::SignedPct);
                        run_sl(ui, "Światło 3D: Dół ↔ Góra", &mut p.light_y, -1.0..=1.0, 0.0, SliderFmt::SignedPct);
                        run_sl(ui, "Separacja tła 3D", &mut p.bg_exposure, -1.0..=1.0, 0.0, SliderFmt::SignedPct);
                        run_sl(ui, "Dopełnienie skóry (OKLCh)", &mut p.skin_fill, -1.0..=1.0, 0.0, SliderFmt::SignedPct);
                        run_sl(ui, "Równanie skóry", &mut p.skin_even, 0.0..=1.0, 0.0, SliderFmt::UnsignedPct);
                        run_sl(ui, "Światło mieszane (LED)", &mut p.mixed_light, 0.0..=1.0, 0.0, SliderFmt::UnsignedPct);
                        run_sl(ui, "Czysta skóra (zafarb)", &mut p.skin_cast, 0.0..=1.0, 0.0, SliderFmt::UnsignedPct);
                        run_sl(ui, "Odcień skóry (OKLCh)", &mut p.skin_hue, -1.0..=1.0, 0.0, SliderFmt::SignedPct);
                        run_sl(ui, "Redukcja połysku (De-Shine)", &mut p.deshine, 0.0..=1.0, 0.0, SliderFmt::UnsignedPct);
                        run_sl(ui, "Niedoskonałości", &mut p.blemish, 0.0..=1.0, 0.0, SliderFmt::UnsignedPct);
                        run_sl(ui, "Cienie pod oczami", &mut p.under_eye, 0.0..=1.0, 0.0, SliderFmt::UnsignedPct);
                        run_sl(ui, "Oczy i zęby", &mut p.eyes_teeth, 0.0..=1.0, 0.0, SliderFmt::UnsignedPct);
                    } else {
                        app.open_sections.remove("Portret 3D");
                    }
                    ui.add_space(4.0);

                    // ═══ SEKCJA 3: Kolor HSL & Grading ═══
                    let mut open3 = app.open_sections.contains("Kolor HSL");
                    accordion_header(ui, "Kolor HSL", app.section_active_count("Kolor HSL"), &mut open3, None);
                    if open3 {
                        app.open_sections.insert("Kolor HSL".into());
                        ui.add_space(3.0);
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
                            run_sl(ui, pl_name, target, -1.0..=1.0, 0.0, SliderFmt::SignedPct);
                        }
                        ui.separator();
                        run_sl(ui, "Ciepło cieni", &mut p.shadow_tone, -1.0..=1.0, 0.0, SliderFmt::SignedPct);
                        run_sl(ui, "Barwa półtonów", &mut p.midtone_tone, -1.0..=1.0, 0.0, SliderFmt::SignedPct);
                        run_sl(ui, "Blask świateł", &mut p.highlight_tone, -1.0..=1.0, 0.0, SliderFmt::SignedPct);
                        run_sl(ui, "Balans cieni/świateł", &mut p.grading_balance, -1.0..=1.0, 0.0, SliderFmt::SignedPct);
                        run_sl(ui, "Zieleń (Plener)", &mut p.hsl_green, -1.0..=1.0, 0.0, SliderFmt::SignedPct);
                        run_sl(ui, "Błękit (Niebo/Koszule)", &mut p.hsl_blue, -1.0..=1.0, 0.0, SliderFmt::SignedPct);
                        run_sl(ui, "Pełne barwy", &mut p.wide, 0.0..=1.0, 0.0, SliderFmt::UnsignedPct);
                    } else {
                        app.open_sections.remove("Kolor HSL");
                    }
                    ui.add_space(4.0);

                    // ═══ SEKCJA 4: Detal ═══
                    let mut open4 = app.open_sections.contains("Detal");
                    accordion_header(ui, "Detal", app.section_active_count("Detal"), &mut open4, None);
                    if open4 {
                        app.open_sections.insert("Detal".into());
                        ui.add_space(3.0);
                        run_sl(ui, "Odszumianie", &mut p.denoise, 0.0..=1.0, 0.0, SliderFmt::UnsignedPct);
                        run_sl(ui, "Struktura (Texture)", &mut p.texture, -1.0..=1.0, 0.0, SliderFmt::SignedPct);
                        run_sl(ui, "Ostrość", &mut p.sharpen_amount, 0.0..=1.0, 0.0, SliderFmt::UnsignedPct);
                        let mut mode_changed = false;
                        ui.horizontal(|ui| {
                            ui.label(egui::RichText::new("Tryb ostrości:").size(11.5).color(TEXT_MUTED));
                            for (key, lbl) in [("portrait", "Portret"), ("rl", "RL"), ("edges", "Krawędzie"), ("soft", "Soft")] {
                                if ui.selectable_label(p.sharpen_mode == key, lbl).clicked() {
                                    p.sharpen_mode = key.to_string();
                                    mode_changed = true;
                                }
                            }
                        });
                        run_sl(ui, "Ziarno filmowe (35 mm)", &mut p.grain, 0.0..=1.0, 0.0, SliderFmt::UnsignedPct);
                        if mode_changed {
                            // Propagated cleanly after run_sl borrow ends below
                            app.params.sharpen_mode = p.sharpen_mode.clone();
                            app.dirty = true;
                        }
                    } else {
                        app.open_sections.remove("Detal");
                    }
                    ui.add_space(4.0);

                    // ═══ SEKCJA 5: Wzorzec (AI Color Match) ═══
                    let mut open5 = app.open_sections.contains("Wzorzec");
                    accordion_header(ui, "Wzorzec", app.section_active_count("Wzorzec"), &mut open5, Some(ACCENT_GOLD));
                    if open5 {
                        app.open_sections.insert("Wzorzec".into());
                        ui.add_space(3.0);
                        ui.horizontal(|ui| {
                            if ui.button("Wybierz wzorzec…").clicked() {
                                if let Some(rp) = rfd::FileDialog::new().pick_file() {
                                    app.set_reference(&rp);
                                }
                            }
                            if app.ref_img.is_some() && ui.button("Wyłącz").clicked() {
                                app.clear_reference();
                            }
                        });
                        if let Some(ref rf) = app.ref_img {
                            let nm = rf.path.file_name().and_then(|s| s.to_str()).unwrap_or("wzorzec");
                            ui.label(egui::RichText::new(format!("Wzorzec: {nm}")).size(11.5).color(ACCENT_GOLD));
                        }
                        run_sl(ui, "Siła kolorów wzorca", &mut p.strength, 0.0..=1.0, 1.0, SliderFmt::UnsignedPct);
                        run_sl(ui, "Ochrona skóry", &mut p.skin, 0.0..=1.0, 1.0, SliderFmt::UnsignedPct);
                    } else {
                        app.open_sections.remove("Wzorzec");
                    }

                    if any_changed {
                        app.params = p;
                        app.dirty = true;
                    }
                    if let Some(lbl) = commit_label {
                        app.record_history(lbl);
                    }

                    ui.add_space(8.0);
                    ui.separator();

                    // ═══ Migawki A/B ═══
                    egui::CollapsingHeader::new(format!("Migawki A/B ({})", app.snapshots.len()))
                        .default_open(false)
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.add(egui::TextEdit::singleline(&mut app.new_snapshot_name).desired_width(180.0).hint_text("Nazwa migawki…"));
                                if ui.small_button("+ Zapisz").clicked() {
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
                                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                        if ui.small_button("✕").clicked() {
                                            del_idx = Some(i);
                                        }
                                    });
                                });
                            }
                            if let Some(i) = apply_idx { app.apply_snapshot(i); }
                            if let Some(i) = del_idx { app.delete_snapshot(i); }
                        });

                    // ═══ Klikalna Historia zmian ═══
                    egui::CollapsingHeader::new(format!("Historia zmian ({})", app.history.len()))
                        .default_open(false)
                        .show(ui, |ui| {
                            let mut jump_to = None;
                            for (i, h) in app.history.iter().enumerate().rev() {
                                let cur = i == app.history_pos;
                                if ui.selectable_label(cur, format!("{}. {}", i + 1, h.label)).clicked() {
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

    // Central Studio Viewport
    egui::CentralPanel::default()
        .frame(egui::Frame::none().fill(BG_CANVAS).inner_margin(8.0))
        .show(ctx, |ui| {
            // Viewport sub-bar: Canvas View switcher + Zoom + Rating/Flag
            ui.horizontal(|ui| {
                for (cv, lbl) in [
                    (CanvasView::Wynik, "Wynik"),
                    (CanvasView::Przed, "Przed"),
                    (CanvasView::PrzedPo, "Przed | Po"),
                    (CanvasView::Podzial, "Podział"),
                    (CanvasView::ZWzorcem, "Z wzorcem"),
                ] {
                    if ui.selectable_label(app.canvas_view == cv, lbl).clicked() {
                        app.canvas_view = cv;
                    }
                }
                if app.canvas_view == CanvasView::Podzial {
                    ui.add(egui::Slider::new(&mut app.split_pos, 0.05..=0.95).show_value(false));
                }
                ui.separator();
                if ui.small_button("Dopasuj").clicked() {
                    app.zoom = 1.0;
                    app.pan = egui::Vec2::ZERO;
                }
                if ui.small_button("100%").clicked() {
                    app.zoom = 2.0;
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(egui::RichText::new(format!("{:.1} ms", app.last_render_ms)).monospace().size(11.0).color(TEXT_MUTED));
                    if let Some(ref src) = app.src {
                        let tag = if src.is_raw { format!("RAW · {}", src.camera_label) } else { src.camera_label.clone() };
                        ui.label(egui::RichText::new(tag).size(11.0).color(if src.is_raw { ACCENT_GOLD } else { TEXT_MUTED }));
                    }
                    ui.separator();
                    for star in (1..=5u8).rev() {
                        let filled = app.params.rating >= star;
                        if ui.small_button(egui::RichText::new(if filled { "★" } else { "☆" }).color(if filled { ACCENT_GOLD } else { TEXT_MUTED })).clicked() {
                            app.set_rating(if app.params.rating == star { 0 } else { star });
                        }
                    }
                });
            });
            ui.add_space(4.0);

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
                        ui.painter_at(rect).image(
                            tex.id(),
                            img_rect,
                            egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                            egui::Color32::WHITE,
                        );

                        // Interactive mouse gestures: zoom wheel, pan, local strokes, WB eyedropper
                        let scroll = ui.input(|i| i.raw_scroll_delta.y);
                        if resp.hovered() && scroll.abs() > 0.1 {
                            app.zoom = (app.zoom * (1.0 + scroll * 0.0015)).clamp(0.4, 6.0);
                        }
                        if app.active_tool == LocalTool::WbDrop && resp.clicked() {
                            if let Some(pos) = resp.interact_pointer_pos() {
                                if img_rect.contains(pos) {
                                    let nx = (pos.x - img_rect.left()) / img_rect.width();
                                    let ny = (pos.y - img_rect.top()) / img_rect.height();
                                    app.sample_wb_eyedropper(nx, ny);
                                }
                            }
                        } else if matches!(app.active_tool, LocalTool::Heal | LocalTool::Brush | LocalTool::MaskAi) {
                            if resp.dragged() || resp.clicked() {
                                if let Some(pos) = resp.interact_pointer_pos() {
                                    if img_rect.contains(pos) {
                                        let nx = (pos.x - img_rect.left()) / img_rect.width();
                                        let ny = (pos.y - img_rect.top()) / img_rect.height();
                                        app.active_stroke_pts.push([nx, ny]);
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
                            ui.label("Przed (Oryginał)");
                            if let Some(ts) = &app.tex_src {
                                let sz = ts.size_vec2();
                                let sc = ((avail.x * 0.48) / sz.x).min((avail.y - 30.0) / sz.y).max(0.05);
                                ui.image((ts.id(), sz * sc));
                            }
                        });
                        cols[1].vertical_centered(|ui| {
                            ui.label("Po (Wynik)");
                            if let Some(tr) = &app.tex_res {
                                let sz = tr.size_vec2();
                                let sc = ((avail.x * 0.48) / sz.x).min((avail.y - 30.0) / sz.y).max(0.05);
                                ui.image((tr.id(), sz * sc));
                            }
                        });
                    });
                }
                CanvasView::ZWzorcem => {
                    ui.columns(2, |cols| {
                        cols[0].vertical_centered(|ui| {
                            ui.label("Wynik");
                            if let Some(tr) = &app.tex_res {
                                let sz = tr.size_vec2();
                                let sc = ((avail.x * 0.48) / sz.x).min((avail.y - 30.0) / sz.y).max(0.05);
                                ui.image((tr.id(), sz * sc));
                            }
                        });
                        cols[1].vertical_centered(|ui| {
                            ui.label("Wzorzec");
                            if let Some(tf) = &app.tex_ref {
                                let sz = tf.size_vec2();
                                let sc = ((avail.x * 0.48) / sz.x).min((avail.y - 30.0) / sz.y).max(0.05);
                                ui.image((tf.id(), sz * sc));
                            } else {
                                ui.label(egui::RichText::new("Wybierz wzorzec w sekcji „Wzorzec” po prawej.").color(TEXT_MUTED));
                            }
                        });
                    });
                }
            }
        });
}
