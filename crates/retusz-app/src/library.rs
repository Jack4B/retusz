//! Tryb `Biblioteka (G)` (`retusz-app` v1.1):
//! Redesigned to match & surpass Python v0.9.3 Studio UX:
//! - Left sidebar: gold `Otwórz folder…` + `Pliki…`, `Ostatnie katalogi`, `Przeglądarka folderów`
//!   with quick navigation (`↑ Wyżej`, `Obrazy`, `Pulpit`, `Dom`), and `Kolekcje Smart` (3×2 with live counts)
//! - Center: filter pills bar + async non-blocking thumbnail cards showing active reference (`Seria:` / `Własny:` / `Samodzielna`),
//!   flags, stars, and direct `♦ Wzorzec` + gold `Edytuj` buttons
//! - Right: `Inspektor Wzorców i Serii` (per-photo reference override, ColorChecker 24, `Pula Wzorców Serii`,
//!   `✦ Auto-dopasuj wzorce z puli (AI)`, quick star rating `0..5★`, and batch export).
//! Author: Jack4B.

use crate::state::{AppMode, RetuszStudioApp, SmartCollection};
use crate::theme::{
    ACCENT_GOLD, ACCENT_TEAL, BG_CARD, BG_ELEVATED, BORDER_SUBTLE, FLAG_PICK, FLAG_REJECT,
    TEXT_MUTED, TEXT_PRIMARY,
};
use eframe::egui;
use std::path::PathBuf;

pub fn draw_library(app: &mut RetuszStudioApp, ctx: &egui::Context) {
    // Precompute smart collection counts once per frame
    let total_cnt = app.photos.len();
    let (mut picked_cnt, mut rejected_cnt, mut rated3_cnt, mut edited_cnt, mut custom_ref_cnt) =
        (0usize, 0usize, 0usize, 0usize, 0usize);
    for p in &app.photos {
        let pr = app.series.as_ref().map(|s| s.params_for(p)).unwrap_or_default();
        if pr.flag > 0 { picked_cnt += 1; }
        if pr.flag < 0 { rejected_cnt += 1; }
        if pr.rating >= 3 { rated3_cnt += 1; }
        if app.series.as_ref().is_some_and(|s| s.has_override(p)) { edited_cnt += 1; }
        if pr.reference_path.as_deref().is_some_and(|r| r != "__none__" && !r.is_empty()) {
            custom_ref_cnt += 1;
        }
    }

    // ═══ LEFT SIDEBAR: Folders + Quick Nav + Smart Collections (3×2 with live counts) ═══
    egui::SidePanel::left("library_sidebar")
        .resizable(true)
        .default_width(256.0)
        .min_width(220.0)
        .show(ctx, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| {
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    if ui
                        .add_sized(
                            [146.0, 28.0],
                            egui::Button::new(
                                egui::RichText::new("Otwórz folder…")
                                    .strong()
                                    .color(egui::Color32::BLACK),
                            )
                            .fill(ACCENT_GOLD),
                        )
                        .clicked()
                    {
                        if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                            app.open_path(&dir);
                        }
                    }
                    if ui.add_sized([82.0, 28.0], egui::Button::new("Pliki…")).clicked() {
                        if let Some(p) = rfd::FileDialog::new().pick_file() {
                            app.open_path(&p);
                        }
                    }
                });
                ui.add_space(8.0);

                // 1. Ostatnie katalogi
                ui.strong("Ostatnie katalogi");
                ui.add_space(3.0);
                let recents = app.settings.recent_folders.clone();
                if recents.is_empty() {
                    ui.label(egui::RichText::new("Brak historii — wybierz folder zdjęć.").size(11.0).color(TEXT_MUTED));
                } else {
                    for rec in recents.iter().take(6) {
                        let p = PathBuf::from(rec);
                        let nm = p.file_name().and_then(|s| s.to_str()).unwrap_or(rec);
                        let is_cur = app.series.as_ref().is_some_and(|s| s.folder == p);
                        if ui.selectable_label(is_cur, format!("▸ {nm}")).on_hover_text(rec).clicked() {
                            app.open_path(&p);
                        }
                    }
                }

                ui.add_space(8.0);
                ui.separator();

                // 2. Przeglądarka folderów + quick jump buttons (↑ Wyżej, Obrazy, Pulpit, Dom)
                ui.horizontal(|ui| {
                    ui.strong("Przeglądarka folderów");
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.small_button("↑ Wyżej").clicked() {
                            if let Some(parent) = app.series.as_ref().and_then(|s| s.folder.parent()).map(PathBuf::from) {
                                app.open_path(&parent);
                            }
                        }
                    });
                });
                if let Some(ref ser) = app.series {
                    ui.label(
                        egui::RichText::new(ser.folder.display().to_string())
                            .size(10.5)
                            .color(ACCENT_GOLD),
                    );
                }
                ui.horizontal(|ui| {
                    if let Some(home) = std::env::var_os("USERPROFILE")
                        .or_else(|| std::env::var_os("HOME"))
                        .map(PathBuf::from)
                    {
                        for (lbl, target) in [
                            ("Obrazy", home.join("Pictures")),
                            ("Pulpit", home.join("Desktop")),
                            ("Dom", home.clone()),
                        ] {
                            if ui.small_button(lbl).clicked() && target.is_dir() {
                                app.open_path(&target);
                            }
                        }
                    }
                });
                ui.add_space(4.0);
                let ws = app.workspace_folders.clone();
                for (dir, cnt) in ws.iter().take(18) {
                    let nm = dir.file_name().and_then(|s| s.to_str()).unwrap_or("Folder");
                    let is_cur = app.series.as_ref().is_some_and(|s| s.folder == *dir);
                    if ui
                        .selectable_label(is_cur, format!("▪ {nm} ({cnt})"))
                        .on_hover_text(dir.display().to_string())
                        .clicked()
                    {
                        app.open_path(dir);
                    }
                }

                ui.add_space(10.0);
                ui.separator();

                // 3. Kolekcje Smart (3×2 with live counts)
                ui.strong("Kolekcje Smart");
                ui.add_space(4.0);
                egui::Grid::new("smart_col_grid").num_columns(2).spacing([5.0, 5.0]).show(ui, |ui| {
                    let items = [
                        (SmartCollection::All, format!("Wszystkie ({total_cnt})")),
                        (SmartCollection::Picked, format!("⚑ Wybrane ({picked_cnt})")),
                        (SmartCollection::Rated3Plus, format!("★ 3+ ({rated3_cnt})")),
                        (SmartCollection::CustomRef, format!("♦ Wzorzec ({custom_ref_cnt})")),
                        (SmartCollection::Edited, format!("● Edytowane ({edited_cnt})")),
                        (SmartCollection::Rejected, format!("✕ Odrzucone ({rejected_cnt})")),
                    ];
                    for (idx, (sc, lbl)) in items.iter().enumerate() {
                        let active = app.smart_filter == *sc;
                        if ui.add_sized([112.0, 26.0], egui::SelectableLabel::new(active, lbl)).clicked() {
                            app.smart_filter = *sc;
                        }
                        if idx % 2 == 1 {
                            ui.end_row();
                        }
                    }
                });
            });
        });

    // ═══ RIGHT INSPECTOR: Inspektor Wzorców i Serii (100% Python v0.9.3 workflow parity!) ═══
    egui::SidePanel::right("library_inspector")
        .resizable(false)
        .exact_width(284.0)
        .show(ctx, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| {
                ui.add_space(6.0);
                ui.strong("Inspektor Wzorców i Serii");
                ui.label(
                    egui::RichText::new(format!(
                        "Zdjęć w folderze: {} · aktywne: #{}",
                        app.photos.len(),
                        if app.photos.is_empty() { 0 } else { app.idx + 1 }
                    ))
                    .size(11.3)
                    .color(TEXT_MUTED),
                );
                ui.separator();

                // Per-photo reference controls
                ui.strong("Wzorzec dla zaznaczonego zdjęcia:");
                ui.add_space(4.0);
                if ui
                    .add_sized(
                        [260.0, 28.0],
                        egui::Button::new(
                            egui::RichText::new("♦ Przypisz własny wzorzec…")
                                .strong()
                                .color(egui::Color32::BLACK),
                        )
                        .fill(ACCENT_GOLD),
                    )
                    .clicked()
                {
                    if let Some(rp) = rfd::FileDialog::new().pick_file() {
                        app.set_photo_reference(&rp);
                    }
                }
                if ui.add_sized([260.0, 25.0], egui::Button::new("Kalibruj ColorChecker 24…")).clicked() {
                    if let Some(cp) = rfd::FileDialog::new().pick_file() {
                        app.calibrate_colorchecker_from_file(&cp);
                    }
                }
                if ui.add_sized([260.0, 25.0], egui::Button::new("Używaj domyślnego wzorca serii")).clicked() {
                    app.use_series_reference_for_photo();
                }
                if ui.add_sized([260.0, 25.0], egui::Button::new("Brak wzorca (samodzielny edytor)")).clicked() {
                    app.set_photo_standalone();
                }

                if let Some(ref rf) = app.ref_img {
                    let nm = rf.path.file_name().and_then(|s| s.to_str()).unwrap_or("wzorzec");
                    ui.add_space(4.0);
                    ui.label(egui::RichText::new(format!("Aktywny wzorzec: {nm}")).size(11.5).color(ACCENT_TEAL));
                }

                ui.add_space(8.0);
                ui.separator();

                // Pula Wzorców Serii (AI)
                let bank: Vec<PathBuf> = app
                    .series
                    .as_ref()
                    .map(|s| s.reference_bank.clone())
                    .unwrap_or_default();
                ui.strong(format!("Pula Wzorców Serii ({}):", bank.len()));
                ui.add_space(3.0);
                if ui.add_sized([260.0, 25.0], egui::Button::new("+ Dodaj wzorzec do puli serii…")).clicked() {
                    if let Some(rp) = rfd::FileDialog::new().pick_file() {
                        app.add_to_reference_bank(&rp);
                    }
                }
                if ui
                    .add_enabled(
                        !bank.is_empty(),
                        egui::Button::new("✦ Auto-dopasuj wzorce z puli (AI)").min_size(egui::vec2(260.0, 26.0)),
                    )
                    .clicked()
                {
                    app.auto_match_references_ai();
                }
                for b in &bank {
                    let nm = b.file_name().and_then(|s| s.to_str()).unwrap_or("wzorzec");
                    let is_cur = app.ref_img.as_ref().is_some_and(|r| r.path == *b);
                    if ui.selectable_label(is_cur, format!("♦ {nm}")).clicked() {
                        app.set_photo_reference(b);
                    }
                }

                ui.add_space(8.0);
                ui.separator();

                // Quick star rating strip (0 .. 5★)
                ui.strong("Ocena aktywnego zdjęcia:");
                ui.horizontal(|ui| {
                    for r in 0..=5u8 {
                        let lbl = if r == 0 { "0".into() } else { format!("{r}★") };
                        if ui.selectable_label(app.params.rating == r, lbl).clicked() {
                            app.set_rating(r);
                        }
                    }
                });

                if let Some(ref src) = app.src {
                    ui.add_space(8.0);
                    ui.separator();
                    ui.strong("Metadane EXIF");
                    ui.label(
                        egui::RichText::new(format!("Wymiary: {}×{} px", src.w, src.h))
                            .size(11.2)
                            .color(TEXT_MUTED),
                    );
                    if !src.exif_camera.is_empty() {
                        ui.label(
                            egui::RichText::new(format!("Sprzęt: {}", src.exif_camera))
                                .size(11.2)
                                .color(TEXT_PRIMARY),
                        );
                    }
                    if !src.exif_shooting.is_empty() {
                        ui.label(
                            egui::RichText::new(&src.exif_shooting)
                                .size(11.2)
                                .color(ACCENT_GOLD),
                        );
                    }
                    if let Some(ref dt) = src.exif_date {
                        ui.label(
                            egui::RichText::new(format!("Data: {dt}"))
                                .size(10.8)
                                .color(TEXT_MUTED),
                        );
                    }
                }

                ui.add_space(10.0);
                ui.separator();
                ui.strong("Akcje na serii");
                if ui.add_sized([260.0, 26.0], egui::Button::new("Synchronizuj obróbkę dla całej serii")).clicked() {
                    app.sync_series_from_current();
                }
                ui.add_space(4.0);
                if ui
                    .add_sized(
                        [260.0, 30.0],
                        egui::Button::new(
                            egui::RichText::new("Eksportuj całą serię…")
                                .strong()
                                .color(egui::Color32::BLACK),
                        )
                        .fill(ACCENT_GOLD),
                    )
                    .clicked()
                {
                    app.export_all_series = true;
                    app.show_export_dialog = true;
                }
                ui.add_space(6.0);
                ui.label(
                    egui::RichText::new("▸ Dwuklik na miniaturze otwiera zdjęcie w Edycji (D).\n▸ Każdy wzorzec serii i pliku (.retusz.json) jest zgodny z wcześniejszą bazą.")
                        .size(10.8)
                        .color(TEXT_MUTED),
                );
            });
        });

    // ═══ CENTER PANEL: Filter Bar + Async Rich Thumbnail Grid ═══
    egui::CentralPanel::default().show(ctx, |ui| {
        ui.horizontal(|ui| {
            for (sc, lbl) in [
                (SmartCollection::All, "Wszystkie"),
                (SmartCollection::Picked, "Wybrane"),
                (SmartCollection::CustomRef, "Własny wzorzec"),
                (SmartCollection::Edited, "Edytowane"),
            ] {
                if ui.selectable_label(app.smart_filter == sc, lbl).clicked() {
                    app.smart_filter = sc;
                }
            }
            ui.separator();
            ui.add(
                egui::TextEdit::singleline(&mut app.lib_search)
                    .desired_width(180.0)
                    .hint_text("Szukaj pliku…"),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                for c in [5usize, 4, 3] {
                    if ui.selectable_label(app.lib_cols == c, format!("{c} kol.")).clicked() {
                        app.lib_cols = c;
                    }
                }
            });
        });
        ui.separator();

        if app.photos.is_empty() {
            ui.centered_and_justified(|ui| {
                ui.vertical_centered(|ui| {
                    ui.add_space(80.0);
                    ui.heading("Retusz 1.2 — Biblioteka Studio");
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
                let edited = app.series.as_ref().is_some_and(|s| s.has_override(p));
                match app.smart_filter {
                    SmartCollection::All => true,
                    SmartCollection::Picked => pr.flag > 0,
                    SmartCollection::Unflagged => pr.flag == 0,
                    SmartCollection::Rejected => pr.flag < 0,
                    SmartCollection::Rated3Plus => pr.rating >= 3,
                    SmartCollection::Edited => edited,
                    SmartCollection::CustomRef => pr
                        .reference_path
                        .as_deref()
                        .is_some_and(|r| r != "__none__" && !r.is_empty()),
                }
            })
            .map(|(i, p)| (i, p.clone()))
            .collect();

        // Queue async background thumbnails for visible items (zero UI freeze!)
        for (_, p) in &filtered {
            app.request_thumbnail(p);
        }

        let cols = app.lib_cols.max(2);
        let card_w = ((ui.available_width() - (cols as f32 + 1.0) * 14.0) / cols as f32).clamp(165.0, 290.0);

        let mut open_edit_idx: Option<usize> = None;
        let mut pick_ref_idx: Option<usize> = None;
        let mut select_idx: Option<usize> = None;

        egui::ScrollArea::vertical().show(ui, |ui| {
            egui::Grid::new("lib_thumb_grid")
                .num_columns(cols)
                .spacing([10.0, 10.0])
                .show(ui, |ui| {
                    for (grid_i, (orig_idx, path)) in filtered.iter().enumerate() {
                        let is_sel = app.idx == *orig_idx;
                        let pr = app.series.as_ref().map(|s| s.params_for(path)).unwrap_or_default();
                        let edited = app.series.as_ref().is_some_and(|s| s.has_override(path));
                        let ref_lbl = app
                            .series
                            .as_ref()
                            .map(|s| s.reference_label_for(path))
                            .unwrap_or_else(|| "Samodzielna edycja".into());

                        let stroke = if is_sel {
                            egui::Stroke::new(2.0_f32, ACCENT_GOLD)
                        } else {
                            egui::Stroke::new(1.0_f32, BORDER_SUBTLE)
                        };
                        let resp = egui::Frame::none()
                            .fill(BG_CARD)
                            .stroke(stroke)
                            .rounding(7.0)
                            .inner_margin(7.0)
                            .show(ui, |ui| {
                                ui.vertical(|ui| {
                                    ui.set_width(card_w);
                                    let img_h = card_w * 0.72;
                                    egui::Frame::none()
                                        .fill(egui::Color32::from_rgb(20, 22, 27))
                                        .rounding(5.0)
                                        .show(ui, |ui| {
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
                                                ui.allocate_ui_with_layout(
                                                    egui::vec2(card_w, img_h),
                                                    egui::Layout::centered_and_justified(egui::Direction::TopDown),
                                                    |ui| {
                                                        ui.label(egui::RichText::new("Wczytywanie…").size(10.5).color(TEXT_MUTED));
                                                    },
                                                );
                                            }
                                        });
                                    ui.add_space(5.0);
                                    let nm = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
                                    ui.horizontal(|ui| {
                                        if edited {
                                            ui.label(egui::RichText::new("●").size(10.0).color(ACCENT_GOLD));
                                        }
                                        ui.add(
                                            egui::Label::new(
                                                egui::RichText::new(nm)
                                                    .strong()
                                                    .size(11.5)
                                                    .color(if is_sel { ACCENT_GOLD } else { TEXT_PRIMARY }),
                                            )
                                            .truncate(),
                                        );
                                    });
                                    ui.add(
                                        egui::Label::new(
                                            egui::RichText::new(&ref_lbl).size(10.5).color(TEXT_MUTED),
                                        )
                                        .truncate(),
                                    );
                                    ui.add_space(3.0);
                                    ui.horizontal(|ui| {
                                        if pr.flag > 0 {
                                            ui.label(egui::RichText::new("⚑").color(FLAG_PICK));
                                        } else if pr.flag < 0 {
                                            ui.label(egui::RichText::new("✕").color(FLAG_REJECT));
                                        }
                                        let stars = if pr.rating > 0 {
                                            "★".repeat(pr.rating as usize)
                                        } else {
                                            "☆☆☆☆☆".into()
                                        };
                                        ui.label(
                                            egui::RichText::new(stars)
                                                .size(10.5)
                                                .color(if pr.rating > 0 { ACCENT_GOLD } else { TEXT_MUTED }),
                                        );
                                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                            let edit_btn = if is_sel {
                                                egui::Button::new(
                                                    egui::RichText::new("Edytuj")
                                                        .strong()
                                                        .size(11.0)
                                                        .color(egui::Color32::BLACK),
                                                )
                                                .fill(ACCENT_GOLD)
                                            } else {
                                                egui::Button::new(egui::RichText::new("Edytuj").size(11.0))
                                                    .fill(BG_ELEVATED)
                                            };
                                            if ui.add(edit_btn).clicked() {
                                                open_edit_idx = Some(*orig_idx);
                                            }
                                            if ui.small_button("♦ Wzorzec").clicked() {
                                                pick_ref_idx = Some(*orig_idx);
                                            }
                                        });
                                    });
                                });
                            })
                            .response
                            .interact(egui::Sense::click());

                        if resp.clicked() {
                            select_idx = Some(*orig_idx);
                        }
                        if resp.double_clicked() {
                            open_edit_idx = Some(*orig_idx);
                        }
                        if (grid_i + 1) % cols == 0 {
                            ui.end_row();
                        }
                    }
                });
        });

        if let Some(i) = select_idx {
            app.select_photo(i);
        }
        if let Some(i) = pick_ref_idx {
            app.select_photo(i);
            if let Some(rp) = rfd::FileDialog::new().pick_file() {
                app.set_photo_reference(&rp);
            }
        }
        if let Some(i) = open_edit_idx {
            app.select_photo(i);
            app.mode = AppMode::Edycja;
        }
    });
}
