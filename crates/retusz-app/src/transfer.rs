//! Tryby `Porównaj` (A/B dwóch zdjęć z serii) oraz `Grading z AI` (Transfer BGU na pełny oryginał).
//! Author: Jack4B.

use crate::state::RetuszStudioApp;
use crate::theme::{ACCENT_GOLD, BG_CANVAS, TEXT_MUTED};
use eframe::egui;
use retusz_io::loader::load_preview_u8;

pub fn draw_compare(app: &mut RetuszStudioApp, ctx: &egui::Context) {
    egui::CentralPanel::default()
        .frame(egui::Frame::none().fill(BG_CANVAS).inner_margin(10.0))
        .show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.strong("Porównanie A / B z serii");
                ui.separator();
                if app.photos.len() >= 2 {
                    let cur_b = app.compare_idx.unwrap_or((app.idx + 1) % app.photos.len());
                    let b_name = app
                        .photos
                        .get(cur_b)
                        .and_then(|p| p.file_name())
                        .and_then(|s| s.to_str())
                        .unwrap_or("Zdjęcie B");
                    egui::ComboBox::from_id_salt("cmp_b_combo")
                        .selected_text(format!("Kandydat B: {b_name}"))
                        .show_ui(ui, |ui| {
                            let list = app.photos.clone();
                            for (i, p) in list.iter().enumerate() {
                                let nm = p.file_name().and_then(|s| s.to_str()).unwrap_or("foto");
                                if ui.selectable_label(cur_b == i, nm).clicked() {
                                    app.compare_idx = Some(i);
                                    app.tex_cmp = None;
                                }
                            }
                        });
                    if app.tex_cmp.is_none() {
                        if let Some(pb) = app.photos.get(cur_b).cloned() {
                            if let Ok(loaded) = load_preview_u8(&pb, 1000, app.raw_profile()) {
                                let cimg = egui::ColorImage::from_rgb([loaded.w, loaded.h], &loaded.rgb8);
                                app.tex_cmp = Some(ctx.load_texture("cmp_tex", cimg, egui::TextureOptions::LINEAR));
                            }
                        }
                    }
                }
            });
            ui.separator();
            let avail = ui.available_size();
            ui.columns(2, |cols| {
                cols[0].vertical_centered(|ui| {
                    ui.label(egui::RichText::new("Zdjęcie A (aktywne)").strong().color(ACCENT_GOLD));
                    if let Some(tr) = &app.tex_res {
                        let sz = tr.size_vec2();
                        let sc = ((avail.x * 0.48) / sz.x).min((avail.y - 36.0) / sz.y).max(0.05);
                        ui.image((tr.id(), sz * sc));
                    } else {
                        ui.label(egui::RichText::new("Otwórz zdjęcie w Bibliotece (G).").color(TEXT_MUTED));
                    }
                });
                cols[1].vertical_centered(|ui| {
                    ui.label("Kandydat B");
                    if let Some(tc) = &app.tex_cmp {
                        let sz = tc.size_vec2();
                        let sc = ((avail.x * 0.48) / sz.x).min((avail.y - 36.0) / sz.y).max(0.05);
                        ui.image((tc.id(), sz * sc));
                    } else {
                        ui.label(egui::RichText::new("Wybierz drugie zdjęcie z serii powyżej.").color(TEXT_MUTED));
                    }
                });
            });
        });
}

pub fn draw_grading_ai(app: &mut RetuszStudioApp, ctx: &egui::Context) {
    egui::SidePanel::right("ai_transfer_panel")
        .resizable(false)
        .exact_width(310.0)
        .show(ctx, |ui| {
            ui.add_space(6.0);
            ui.strong("Transfer Gradingu AI (BGU)");
            ui.label(
                egui::RichText::new("Przenosi kolor i kontrast z niskorozdzielczej wersji AI na pełny, ostry oryginał (Bilateral Guided Upsampling).")
                    .size(11.5)
                    .color(TEXT_MUTED),
            );
            ui.separator();
            if ui.button("1. Wybierz oryginał (pełna rozdzielczość)…").clicked() {
                if let Some(p) = rfd::FileDialog::new().pick_file() {
                    app.ai_orig_path = Some(p);
                    app.build_ai_transfer(ctx);
                }
            }
            if let Some(ref p) = app.ai_orig_path {
                ui.label(egui::RichText::new(p.file_name().and_then(|s| s.to_str()).unwrap_or("")).size(11.0));
            }
            ui.add_space(4.0);
            if ui.button("2. Wybierz wersję po AI (grading)…").clicked() {
                if let Some(p) = rfd::FileDialog::new().pick_file() {
                    app.ai_grade_path = Some(p);
                    app.build_ai_transfer(ctx);
                }
            }
            if let Some(ref p) = app.ai_grade_path {
                ui.label(egui::RichText::new(p.file_name().and_then(|s| s.to_str()).unwrap_or("")).size(11.0));
            }
            ui.separator();
            let mut changed = false;
            changed |= ui.add(egui::Slider::new(&mut app.ai_params.kolor, 0.0..=1.5).text("Kolor")).changed();
            changed |= ui.add(egui::Slider::new(&mut app.ai_params.jasnosc, 0.0..=1.5).text("Jasność")).changed();
            changed |= ui.checkbox(&mut app.ai_params.protect, "Ochrona drobnych detali").changed();
            if changed {
                app.update_ai_transfer_mix(ctx);
            }
            ui.add_space(8.0);
            if !app.ai_res_rgb8.is_empty()
                && ui
                    .add_sized(
                        [280.0, 30.0],
                        egui::Button::new(egui::RichText::new("Zapisz wynik gradingu AI…").strong().color(egui::Color32::BLACK)).fill(ACCENT_GOLD),
                    )
                    .clicked()
            {
                if let Some(dst) = rfd::FileDialog::new().set_file_name("grading_ai.jpg").save_file() {
                    let (w, h) = app.ai_res_dims;
                    if let Some(im) = image::RgbImage::from_raw(w as u32, h as u32, app.ai_res_rgb8.clone()) {
                        if im.save(&dst).is_ok() {
                            app.status = format!("Zapisano transfer AI: {}", dst.display());
                        }
                    }
                }
            }
        });

    egui::CentralPanel::default()
        .frame(egui::Frame::none().fill(BG_CANVAS).inner_margin(10.0))
        .show(ctx, |ui| {
            let avail = ui.available_size();
            if let Some(tex) = &app.tex_ai_res {
                let sz = tex.size_vec2();
                let sc = ((avail.x - 16.0) / sz.x).min((avail.y - 16.0) / sz.y).max(0.05);
                ui.centered_and_justified(|ui| {
                    ui.image((tex.id(), sz * sc));
                });
            } else {
                ui.centered_and_justified(|ui| {
                    ui.label(egui::RichText::new("Wybierz oryginał oraz wersję z AI po prawej, aby rozpocząć transfer BGU.").size(14.0).color(TEXT_MUTED));
                });
            }
        });
}
