//! Studio modal dialogs (`Eksportuj jako…`, `Ustawienia`, `Skróty i Pomoc`).
//! Author: Jack4B.

use crate::state::RetuszStudioApp;
use crate::theme::{ACCENT_GOLD, TEXT_MUTED};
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
            .default_width(420.0)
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
                ui.checkbox(&mut app.export_all_series, format!("Eksportuj całą serię ({} zdjęć · wielowątkowo Rayon)", app.photos.len()));
                ui.label(
                    egui::RichText::new("Oryginały pozostają w 100% tylko do odczytu. TIFF 16-bit i PNG 16-bit działają bez kwantyzacji 8-bit.")
                        .size(11.0)
                        .color(TEXT_MUTED),
                );
                ui.separator();
                ui.horizontal(|ui| {
                    if ui.add(egui::Button::new(egui::RichText::new("Eksportuj teraz").strong().color(egui::Color32::BLACK)).fill(ACCENT_GOLD)).clicked() {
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

    // 2. Ustawienia
    if app.show_settings_dialog {
        let mut open = app.show_settings_dialog;
        egui::Window::new("Ustawienia — Retusz 1.0")
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .default_width(440.0)
            .show(ctx, |ui| {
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
                ui.label(egui::RichText::new(format!("Silnik obliczeniowy: {}", app.gpu_label)).size(11.5).color(TEXT_MUTED));
                ui.separator();
                if ui.add(egui::Button::new(egui::RichText::new("Zapisz ustawienia").strong().color(egui::Color32::BLACK)).fill(ACCENT_GOLD)).clicked() {
                    let _ = app.settings.save();
                    app.status = "Zapisano ustawienia Retusz 1.0".into();
                    app.show_settings_dialog = false;
                }
            });
        app.show_settings_dialog &= open;
    }

    // 3. Pomoc i skróty klawiszowe (?)
    if app.show_help_dialog {
        let mut open = app.show_help_dialog;
        egui::Window::new("Skróty klawiszowe — Retusz 1.0")
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .default_width(380.0)
            .show(ctx, |ui| {
                for (k, desc) in [
                    ("G / D", "Przełącz Biblioteka (G) ↔ Edycja (D)"),
                    ("Spacja / \\", "Podgląd oryginału (przytrzymaj)"),
                    ("C / Q / K / W / M", "Kadr · Usuń · Pędzel · Pipeta WB · Maska AI"),
                    ("J", "Włącz / wyłącz zebrę przepałów i cieni"),
                    ("P / X / U", "Flaga: Wybrane / Odrzucone / Brak"),
                    ("0–5", "Ocena gwiazdkowa zdjęcia"),
                    ("F6", "Pokaż / ukryj dolny pasek filmu"),
                    ("F11 / Esc", "Pełny ekran bez ramek / wyjście"),
                    ("Ctrl+Z / Ctrl+Y", "Cofnij / Ponów (Historia zmian)"),
                    ("← / →", "Poprzednie / następne zdjęcie w serii"),
                ] {
                    ui.horizontal(|ui| {
                        ui.add_sized([115.0, 18.0], egui::Label::new(egui::RichText::new(k).monospace().strong().color(ACCENT_GOLD)));
                        ui.label(desc);
                    });
                }
            });
        app.show_help_dialog &= open;
    }
}
