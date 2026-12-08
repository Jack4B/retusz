//! Studio modal dialogs (`Eksportuj jako…`, `Ustawienia`, `Kopiuj wybrane…`, `Skróty i Pomoc`).
//! Author: Jack4B.

use crate::state::RetuszStudioApp;
use crate::theme::{ACCENT_GOLD, ACCENT_TEAL, TEXT_MUTED};
use eframe::egui;
use retusz_core::export::ExportFormat;

pub fn draw_dialogs(app: &mut RetuszStudioApp, ctx: &egui::Context) {
    // 1. Eksportuj jako… (16-bit TIFF/PNG + JPG/WebP + ICC + Batch)
    if app.show_export_dialog {
        let mut open = app.show_export_dialog;
        egui::Window::new("Eksportuj jako…")
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .default_width(440.0)
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label("Format:");
                    for (fmt, lbl) in [
                        (ExportFormat::Jpg, "JPEG (8-bit)"),
                        (ExportFormat::Png8, "PNG 8-bit"),
                        (ExportFormat::Png16, "PNG 16-bit"),
                        (ExportFormat::Tiff16, "TIFF 16-bit"),
                        (ExportFormat::WebP, "WebP"),
                    ] {
                        if ui.selectable_label(app.export_opts.format == fmt, lbl).clicked() {
                            app.export_opts.format = fmt;
                        }
                    }
                });
                ui.add_space(6.0);
                if app.export_opts.format == ExportFormat::Jpg {
                    ui.horizontal(|ui| {
                        ui.label("Jakość JPG:");
                        let mut q = app.export_opts.quality as i32;
                        if ui.add(egui::Slider::new(&mut q, 60..=100)).changed() {
                            app.export_opts.quality = q as u8;
                        }
                    });
                }
                ui.horizontal(|ui| {
                    ui.label("Profil barw ICC:");
                    for (key, lbl) in [("srgb", "sRGB"), ("p3", "Display P3"), ("adobergb", "Adobe RGB (1998)")] {
                        if ui.selectable_label(app.export_opts.color_space == key, lbl).clicked() {
                            app.export_opts.color_space = key.to_string();
                        }
                    }
                });
                ui.horizontal(|ui| {
                    ui.label("Długi bok (px, 0 = pełny):");
                    let mut edge = app.export_opts.long_edge as i32;
                    if ui.add(egui::DragValue::new(&mut edge).range(0..=12000).speed(50)).changed() {
                        app.export_opts.long_edge = edge.max(0) as u32;
                    }
                });
                ui.horizontal(|ui| {
                    ui.label("Wyostrzanie wyjściowe:");
                    ui.add(egui::Slider::new(&mut app.export_opts.sharpen_output, 0.0..=1.0));
                });
                ui.horizontal(|ui| {
                    ui.label("Przyrostek nazwy:");
                    ui.text_edit_singleline(&mut app.export_opts.suffix);
                });
                ui.checkbox(
                    &mut app.export_all_series,
                    format!("Eksportuj całą serię ({} zdjęć · wielowątkowo Rayon)", app.photos.len()),
                );
                ui.label(
                    egui::RichText::new("Oryginały pozostają w 100% tylko do odczytu. TIFF 16-bit i PNG 16-bit działają bez kwantyzacji 8-bit.")
                        .size(11.0)
                        .color(TEXT_MUTED),
                );
                ui.separator();
                ui.horizontal(|ui| {
                    if ui
                        .add(
                            egui::Button::new(egui::RichText::new("Eksportuj teraz").strong().color(egui::Color32::BLACK))
                                .fill(ACCENT_GOLD),
                        )
                        .clicked()
                    {
                        app.execute_export();
                        app.show_export_dialog = false;
                    }
                    if ui.button("Anuluj").clicked() {
                        app.show_export_dialog = false;
                    }
                });
            });
        app.show_export_dialog &= open;
    }

    // 2. Ustawienia — w tym podwójny silnik Hybrydowy CPU + GPU (zoptymalizowany pod Intel iGPU!)
    if app.show_settings_dialog {
        let mut open = app.show_settings_dialog;
        egui::Window::new("Ustawienia — Retusz 1.3")
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .default_width(470.0)
            .show(ctx, |ui| {
                ui.strong("Silnik obliczeniowy (CPU + GPU)");
                for (key, lbl) in [
                    ("hybrid", "Hybrydowy CPU (Rayon) + GPU (ekran) — ZALECANY dla Intel iGPU"),
                    ("gpu", "GPU Compute (wgpu DX12/Vulkan) — dla mocnych kart NVIDIA / AMD"),
                    ("cpu", "Tylko CPU (Rayon SIMD)"),
                ] {
                    if ui.radio_value(&mut app.settings.device, key.to_string(), lbl).clicked() {
                        app.dirty = true;
                    }
                }
                ui.label(
                    egui::RichText::new(format!("Wykryty sprzęt: {}", app.gpu_label))
                        .size(11.2)
                        .color(ACCENT_TEAL),
                );
                ui.separator();

                ui.strong("Okno przy starcie");
                for (key, lbl) in [
                    ("maximized", "Zmaksymalizowane (cały ekran z paskiem zadań)"),
                    ("fullscreen", "Pełny ekran bez ramek (F11)"),
                    ("windowed", "Okno standardowe (1440×900)"),
                ] {
                    if ui.radio_value(&mut app.settings.window_mode, key.to_string(), lbl).clicked() {
                        app.fullscreen = key == "fullscreen";
                        ctx.send_viewport_cmd(egui::ViewportCommand::Fullscreen(app.fullscreen));
                    }
                }
                ui.separator();

                ui.strong("Profil wywoływania RAW (Studio RAW 16-bit)");
                for (key, lbl) in [
                    ("camera", "Profil aparatu (ISP + odzysk świateł)"),
                    ("studio", "Studyjny portretowy (Filmic DRT)"),
                    ("linear", "Neutralny liniowy (pod ColorChecker 24)"),
                ] {
                    ui.radio_value(&mut app.settings.raw_profile, key.to_string(), lbl);
                }
                ui.separator();

                ui.horizontal(|ui| {
                    ui.label("Rozmiar podglądu (px):");
                    let mut side = app.settings.preview_side as i32;
                    if ui.add(egui::Slider::new(&mut side, 800..=2400)).changed() {
                        app.settings.preview_side = side as u32;
                    }
                });
                ui.horizontal(|ui| {
                    ui.label("Podfolder eksportu:");
                    ui.text_edit_singleline(&mut app.settings.output_subfolder);
                });
                ui.separator();
                if ui
                    .add(
                        egui::Button::new(egui::RichText::new("Zapisz ustawienia").strong().color(egui::Color32::BLACK))
                            .fill(ACCENT_GOLD),
                    )
                    .clicked()
                {
                    let _ = app.settings.save();
                    app.status = "Zapisano ustawienia Retusz 1.3".into();
                    app.show_settings_dialog = false;
                }
            });
        app.show_settings_dialog &= open;
    }

    // 3. Selektywne Kopiuj / Wklej wybrane grupy ustawień (Ctrl+Shift+C)
    if app.show_copy_groups_dialog {
        let mut open = app.show_copy_groups_dialog;
        egui::Window::new("Kopiuj / Wklej wybrane ustawienia")
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .default_width(370.0)
            .show(ctx, |ui| {
                ui.label(
                    egui::RichText::new("Wybierz grupy parametrów do skopiowania lub wklejenia na inne zdjęcie (usuwanie obiektów i maski pozostają lokalne):")
                        .size(11.3)
                        .color(TEXT_MUTED),
                );
                ui.add_space(6.0);
                ui.checkbox(&mut app.copy_groups.tone_wb, "Światło, Krzywa tonalna i Balans bieli (Bradford)");
                ui.checkbox(&mut app.copy_groups.color_hsl_grading, "Kolor HSL, Grading i profil .cube 3D LUT");
                ui.checkbox(&mut app.copy_groups.portrait_3d, "Portret 3D (D&B, Plastyka, Skóra, Oczy)");
                ui.checkbox(&mut app.copy_groups.detail, "Detal (Odszumianie, Ostrość, Ziarno 35 mm)");
                ui.checkbox(&mut app.copy_groups.reference_cc, "Wzorzec i Kalibracja ColorChecker 24");
                ui.checkbox(&mut app.copy_groups.crop, "Kadr, Obrót i Optyka obiektywu");
                ui.separator();
                ui.horizontal(|ui| {
                    if ui
                        .add(
                            egui::Button::new(egui::RichText::new("Kopiuj z bieżącego").strong().color(egui::Color32::BLACK))
                                .fill(ACCENT_GOLD),
                        )
                        .clicked()
                    {
                        app.clipboard = Some(app.params.clone());
                        app.status = "Skopiowano wybrane grupy ustawień do schowka".into();
                        app.show_copy_groups_dialog = false;
                    }
                    if ui
                        .add_enabled(app.clipboard.is_some(), egui::Button::new("Wklej wybrane"))
                        .clicked()
                    {
                        if let Some(cp) = app.clipboard.clone() {
                            app.params.copy_groups_from(&cp, app.copy_groups);
                            app.record_history("Wklej wybrane ustawienia");
                            app.dirty = true;
                        }
                        app.show_copy_groups_dialog = false;
                    }
                });
            });
        app.show_copy_groups_dialog &= open;
    }

    // 4. Pomoc i skróty klawiszowe (?)
    if app.show_help_dialog {
        let mut open = app.show_help_dialog;
        egui::Window::new("Skróty klawiszowe — Retusz 1.3")
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .default_width(440.0)
            .show(ctx, |ui| {
                for (k, desc) in [
                    ("G / D", "Przełącz Biblioteka (G) ↔ Edycja (D)"),
                    ("Spacja / \\", "Podgląd oryginału (przytrzymaj)"),
                    ("F7", "Pokaż / ukryj lewy panel Presetów i Historii"),
                    ("F6", "Pokaż / ukryj dolną karuzelę miniaturek"),
                    ("L", "Maski lokalne (Gradient liniowy / Radialna)"),
                    ("O / Enter", "Usuwanie obiektów AI (zaznacz i zatwierdź Enter)"),
                    ("C / Q / K / W / M", "Kadr · Usuń skazę · Pędzel · Pipeta WB · Maska AI"),
                    ("Ctrl+Shift+C", "Kopiuj / Wklej wybrane grupy ustawień"),
                    ("J", "Włącz / wyłącz zebrę przepałów i cieni"),
                    ("P / X / U", "Flaga: Wybrane / Odrzucone / Brak"),
                    ("0–5", "Ocena gwiazdkowa zdjęcia"),
                    ("F11 / Esc", "Pełny ekran bez ramek / wyjście"),
                    ("Ctrl+Z / Ctrl+Y", "Cofnij / Ponów (Historia zmian)"),
                    ("← / →", "Poprzednie / następne zdjęcie w serii"),
                ] {
                    ui.horizontal(|ui| {
                        ui.add_sized([125.0, 18.0], egui::Label::new(egui::RichText::new(k).monospace().strong().color(ACCENT_GOLD)));
                        ui.label(desc);
                    });
                }
            });
        app.show_help_dialog &= open;
    }
}
