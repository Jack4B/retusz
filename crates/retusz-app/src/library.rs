//! Tryb `Biblioteka (G)` (`retusz-app`):
//! - Left sidebar: immediate `Ostatnie katalogi`, `Przeglądarka folderów`, `Kolekcje Smart` (3×2)
//! - Center: search bar, 3/4-column thumbnail grid with stars, pick/reject flags (`P`/`X`/`U`), edited badge
//! - Right: `Inspektor Wzorców i Serii` (bank wzorców, synchronizacja serii, szybki eksport)
//! Author: Jack4B.

use crate::state::{AppMode, RetuszStudioApp, SmartCollection};
use crate::theme::{ACCENT_GOLD, BG_CARD, BG_ELEVATED, FLAG_PICK, FLAG_REJECT, TEXT_MUTED};
use eframe::egui;
use retusz_io::loader::load_preview_u8;
use std::path::PathBuf;

pub fn draw_library(app: &mut RetuszStudioApp, ctx: &egui::Context) {
    // Left Sidebar: Recent Folders + Workspace Folder Browser + Smart Collections (3x2)
    egui::SidePanel::left("library_sidebar")
        .resizable(true)
        .default_width(250.0)
        .min_width(210.0)
        .show(ctx, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| {
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    ui.strong("Katalogi");
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.small_button("Otwórz folder…").clicked() {
                            if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                                app.open_path(&dir);
                            }
                        }
                    });
                });
                ui.separator();

                // 1. Ostatnie katalogi (always visible even before opening any photo!)
                ui.label(egui::RichText::new("Ostatnie katalogi").size(11.5).color(TEXT_MUTED));
                let recents = app.settings.recent_folders.clone();
                if recents.is_empty() {
                    ui.label(egui::RichText::new("Brak historii — wybierz folder zdjęć.").size(11.0).color(TEXT_MUTED));
                } else {
                    for rec in recents {
                        let p = PathBuf::from(&rec);
                        let nm = p.file_name().and_then(|s| s.to_str()).unwrap_or(&rec);
                        let is_cur = app.series.as_ref().map(|s| s.folder == p).unwrap_or(false);
                        if ui.selectable_label(is_cur, format!("▸ {nm}")).on_hover_text(&rec).clicked() {
                            app.open_path(&p);
                        }
                    }
                }

                ui.add_space(8.0);
                ui.separator();
                ui.label(egui::RichText::new("Przeglądarka folderów").size(11.5).color(TEXT_MUTED));
                let ws = app.workspace_folders.clone();
                for (dir, cnt) in ws {
                    let nm = dir.file_name().and_then(|s| s.to_str()).unwrap_or("Folder");
                    let is_cur = app.series.as_ref().map(|s| s.folder == dir).unwrap_or(false);
                    if ui
                        .selectable_label(is_cur, format!("▪ {nm} ({cnt})"))
                        .on_hover_text(dir.display().to_string())
                        .clicked()
                    {
                        app.open_path(&dir);
                    }
                }

                ui.add_space(10.0);
                ui.separator();
                ui.strong("Kolekcje Smart");
                ui.add_space(4.0);
                egui::Grid::new("smart_col_grid").num_columns(2).spacing([6.0, 6.0]).show(ui, |ui| {
                    let items = [
                        (SmartCollection::All, "Wszystkie"),
                        (SmartCollection::Picked, "Wybrane (P)"),
                        (SmartCollection::Unflagged, "Bez flagi"),
                        (SmartCollection::Rejected, "Odrzucone (X)"),
                        (SmartCollection::Rated3Plus, "★ 3+ gwiazdki"),
                        (SmartCollection::Edited, "Edytowane"),
                    ];
                    for (idx, (sc, lbl)) in items.iter().enumerate() {
                        let active = app.smart_filter == *sc;
                        if ui.add_sized([105.0, 26.0], egui::SelectableLabel::new(active, *lbl)).clicked() {
                            app.smart_filter = *sc;
                        }
                        if idx % 2 == 1 {
                            ui.end_row();
                        }
                    }
                });
            });
        });

    // Right Inspector: Inspektor Wzorców i Serii
    egui::SidePanel::right("library_inspector")
        .resizable(false)
        .exact_width(275.0)
        .show(ctx, |ui| {
            ui.add_space(6.0);
            ui.strong("Inspektor Wzorców i Serii");
            ui.separator();
            ui.label(
                egui::RichText::new(format!("Zdjęć w folderze: {}", app.photos.len()))
                    .size(12.0),
            );
            ui.add_space(6.0);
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
                ui.label(egui::RichText::new(format!("Aktywny wzorzec: {nm}")).size(11.5).color(ACCENT_GOLD));
            }
            if let Some(ref ser) = app.series {
                if !ser.reference_bank.is_empty() {
                    ui.add_space(6.0);
                    ui.label(egui::RichText::new("Bank wzorców serii:").size(11.5).color(TEXT_MUTED));
                    let bank = ser.reference_bank.clone();
                    for b in bank {
                        let nm = b.file_name().and_then(|s| s.to_str()).unwrap_or("wzorzec");
                        if ui.small_button(format!("● {nm}")).clicked() {
                            app.set_reference(&b);
                        }
                    }
                }
            }
            ui.add_space(10.0);
            ui.separator();
            ui.strong("Akcje na serii");
            if ui.add_sized([250.0, 28.0], egui::Button::new("Synchronizuj obróbkę dla całej serii")).clicked() {
                app.sync_series_from_current();
            }
            ui.add_space(4.0);
            if ui
                .add_sized(
                    [250.0, 30.0],
                    egui::Button::new(egui::RichText::new("Eksportuj całą serię…").strong().color(egui::Color32::BLACK)).fill(ACCENT_GOLD),
                )
                .clicked()
            {
                app.export_all_series = true;
                app.show_export_dialog = true;
            }
        });

    // Center: Search bar + 3/4-column Thumbnail Grid
    egui::CentralPanel::default().show(ctx, |ui| {
        ui.horizontal(|ui| {
            ui.label("Szukaj:");
            ui.add(egui::TextEdit::singleline(&mut app.lib_search).desired_width(220.0).hint_text("nazwa pliku…"));
            ui.separator();
            ui.label("Kolumny:");
            for c in [3usize, 4, 5] {
                if ui.selectable_label(app.lib_cols == c, format!("{c}")).clicked() {
                    app.lib_cols = c;
                }
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.button("Otwórz zdjęcie…").clicked() {
                    if let Some(p) = rfd::FileDialog::new().pick_file() {
                        app.open_path(&p);
                    }
                }
            });
        });
        ui.separator();

        if app.photos.is_empty() {
            ui.centered_and_justified(|ui| {
                ui.vertical_centered(|ui| {
                    ui.add_space(80.0);
                    ui.heading("Retusz 1.0 — Biblioteka Studio");
                    ui.add_space(8.0);
                    ui.label(
                        egui::RichText::new("Wybierz folder po lewej z „Ostatnich katalogów” lub kliknij „Otwórz folder…”")
                            .color(TEXT_MUTED),
                    );
                });
            });
            return;
        }

        let q = app.lib_search.trim().to_ascii_lowercase();
        let filtered: Vec<(usize, PathBuf)> = app
            .photos
            .iter()
            .enumerate()
            .filter(|(_, p)| {
                let nm = p.file_name().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
                if !q.is_empty() && !nm.contains(&q) {
                    return false;
                }
                let pr = app.series.as_ref().map(|s| s.params_for(p)).unwrap_or_default();
                let edited = app.series.as_ref().map(|s| s.has_override(p)).unwrap_or(false);
                match app.smart_filter {
                    SmartCollection::All => true,
                    SmartCollection::Picked => pr.flag > 0,
                    SmartCollection::Unflagged => pr.flag == 0,
                    SmartCollection::Rejected => pr.flag < 0,
                    SmartCollection::Rated3Plus => pr.rating >= 3,
                    SmartCollection::Edited => edited,
                }
            })
            .map(|(i, p)| (i, p.clone()))
            .collect();

        // Lazily load up to 4 thumbnails per frame so Library stays 60 FPS!
        let mut loaded_this_frame = 0usize;
        for (_, p) in &filtered {
            if !app.thumb_cache.contains_key(p) && loaded_this_frame < 4 {
                if let Ok(th) = load_preview_u8(p, 240, app.raw_profile()) {
                    let cimg = egui::ColorImage::from_rgb([th.w, th.h], &th.rgb8);
                    let tex = ctx.load_texture(format!("th_{}", p.display()), cimg, egui::TextureOptions::LINEAR);
                    app.thumb_cache.insert(p.clone(), tex);
                    loaded_this_frame += 1;
                    ctx.request_repaint();
                }
            }
        }

        let cols = app.lib_cols.max(2);
        let card_w = ((ui.available_width() - (cols as f32 + 1.0) * 12.0) / cols as f32).clamp(140.0, 280.0);

        egui::ScrollArea::vertical().show(ui, |ui| {
            egui::Grid::new("lib_thumb_grid")
                .num_columns(cols)
                .spacing([10.0, 10.0])
                .show(ui, |ui| {
                    for (grid_i, (orig_idx, path)) in filtered.iter().enumerate() {
                        let is_sel = app.idx == *orig_idx;
                        let pr = app.series.as_ref().map(|s| s.params_for(path)).unwrap_or_default();
                        let edited = app.series.as_ref().map(|s| s.has_override(path)).unwrap_or(false);
                        let stroke = if is_sel {
                            egui::Stroke::new(2.0_f32, ACCENT_GOLD)
                        } else {
                            egui::Stroke::new(1.0_f32, BG_ELEVATED)
                        };
                        let resp = egui::Frame::none()
                            .fill(BG_CARD)
                            .stroke(stroke)
                            .rounding(6.0)
                            .inner_margin(6.0)
                            .show(ui, |ui| {
                                ui.vertical(|ui| {
                                    ui.set_width(card_w);
                                    let img_h = card_w * 0.78;
                                    if let Some(tex) = app.thumb_cache.get(path) {
                                        let sz = tex.size_vec2();
                                        let sc = (card_w / sz.x).min(img_h / sz.y);
                                        ui.allocate_ui_with_layout(
                                            egui::vec2(card_w, img_h),
                                            egui::Layout::centered_and_justified(egui::Direction::TopDown),
                                            |ui| {
                                                ui.image((tex.id(), sz * sc));
                                            },
                                        );
                                    } else {
                                        ui.allocate_exact_size(egui::vec2(card_w, img_h), egui::Sense::click());
                                    }
                                    ui.add_space(4.0);
                                    ui.horizontal(|ui| {
                                        let nm = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
                                        ui.add(egui::Label::new(egui::RichText::new(nm).size(11.5)).truncate());
                                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                            if pr.flag > 0 {
                                                ui.label(egui::RichText::new("⚑").color(FLAG_PICK));
                                            } else if pr.flag < 0 {
                                                ui.label(egui::RichText::new("✕").color(FLAG_REJECT));
                                            }
                                            if edited {
                                                ui.label(egui::RichText::new("●").color(ACCENT_GOLD));
                                            }
                                        });
                                    });
                                    if pr.rating > 0 {
                                        ui.label(
                                            egui::RichText::new("★".repeat(pr.rating as usize))
                                                .size(10.5)
                                                .color(ACCENT_GOLD),
                                        );
                                    }
                                });
                            })
                            .response
                            .interact(egui::Sense::click());

                        if resp.clicked() {
                            app.select_photo(*orig_idx);
                        }
                        if resp.double_clicked() {
                            app.select_photo(*orig_idx);
                            app.mode = AppMode::Edycja;
                        }
                        if (grid_i + 1) % cols == 0 {
                            ui.end_row();
                        }
                    }
                });
        });
    });
}
