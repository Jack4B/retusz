//! Retusz 1.0 – Native Studio Portrait Editor (`eframe` / `egui` + `wgpu` + `rayon`) & CLI.
//! Author: Jack4B.

mod dialogs;
mod editor;
mod library;
mod state;
mod theme;
mod transfer;

use clap::{Parser, Subcommand};
use eframe::egui;
use retusz_ai::faces::detect_faces_fallback;
use retusz_core::bgu::{fit_bgu, PreviewCache};
use retusz_core::dnb::FaceBox;
use retusz_core::export::{export_photo, ExportFormat, ExportOptions};
use retusz_core::params::{builtin_presets, load_sidecar, TransferParams};
use retusz_core::pipeline::{render_photo_u16, ReferenceStats};
use retusz_core::settings::Settings;
use retusz_core::sidecar::list_images_in_dir;
use retusz_core::skin_physics::Landmarks5;
use retusz_io::icc::{convert_u16, ColorSpace};
use retusz_io::loader::{load_photo_u16, load_preview_u8};
use retusz_io::raw::RawProfile;
use state::{AppMode, LocalTool, RetuszStudioApp};
use std::fs;
use std::path::{Path, PathBuf};
use theme::{apply_studio_visuals, ACCENT_GOLD, TEXT_MUTED};

#[derive(Parser, Debug)]
#[command(name = "retusz", version = "1.0.0", author = "Jack4B")]
struct CliArgs {
    #[command(subcommand)]
    cmd: Option<Command>,
    /// Optional photo or folder to open in the Studio GUI
    path: Option<PathBuf>,
    /// Optional reference photo to load
    #[arg(long)]
    reference: Option<PathBuf>,
    /// Optional PNG path: capture a screenshot of the Studio GUI after rendering and exit cleanly
    #[arg(long)]
    screenshot: Option<PathBuf>,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Process a photo or folder headlessly (8-bit or true 16-bit TIFF/PNG + ICC)
    Cli {
        path: PathBuf,
        #[arg(long)]
        reference: Option<PathBuf>,
        #[arg(long)]
        preset: Option<String>,
        #[arg(long)]
        out: Option<PathBuf>,
        #[arg(long, default_value = "jpg")]
        format: String,
        #[arg(long, default_value = "camera")]
        raw_profile: String,
        #[arg(long, default_value = "srgb")]
        icc: String,
    },
    /// Transfer AI colour/tone grading onto the full-resolution original via BGU
    Transfer {
        original: PathBuf,
        ai_version: PathBuf,
        #[arg(long)]
        out: Option<PathBuf>,
    },
}

fn handle_shortcuts(app: &mut RetuszStudioApp, ctx: &egui::Context) {
    if ctx.wants_keyboard_input() {
        return;
    }
    ctx.input(|i| {
        app.hold_original = i.key_down(egui::Key::Space) || i.key_down(egui::Key::Backslash);

        if i.key_pressed(egui::Key::G) {
            app.mode = AppMode::Biblioteka;
        }
        if i.key_pressed(egui::Key::D) {
            app.mode = AppMode::Edycja;
        }
        if i.key_pressed(egui::Key::F6) {
            app.show_filmstrip = !app.show_filmstrip;
        }
        if i.key_pressed(egui::Key::F11) {
            app.fullscreen = !app.fullscreen;
            ctx.send_viewport_cmd(egui::ViewportCommand::Fullscreen(app.fullscreen));
        }
        if i.key_pressed(egui::Key::Escape) && app.fullscreen {
            app.fullscreen = false;
            ctx.send_viewport_cmd(egui::ViewportCommand::Fullscreen(false));
        }
        if i.key_pressed(egui::Key::J) {
            app.show_clip = !app.show_clip;
            app.dirty = true;
        }
        if i.key_pressed(egui::Key::C) && !i.modifiers.ctrl {
            app.active_tool = if app.active_tool == LocalTool::Crop { LocalTool::None } else { LocalTool::Crop };
        }
        if i.key_pressed(egui::Key::Q) {
            app.active_tool = if app.active_tool == LocalTool::Heal { LocalTool::None } else { LocalTool::Heal };
        }
        if i.key_pressed(egui::Key::K) {
            app.active_tool = if app.active_tool == LocalTool::Brush { LocalTool::None } else { LocalTool::Brush };
        }
        if i.key_pressed(egui::Key::W) {
            app.active_tool = if app.active_tool == LocalTool::WbDrop { LocalTool::None } else { LocalTool::WbDrop };
        }
        if i.key_pressed(egui::Key::M) {
            app.active_tool = if app.active_tool == LocalTool::MaskAi { LocalTool::None } else { LocalTool::MaskAi };
            app.show_mask_overlay = app.active_tool == LocalTool::MaskAi;
            app.dirty = true;
        }
        if i.key_pressed(egui::Key::P) { app.set_flag(1); }
        if i.key_pressed(egui::Key::X) { app.set_flag(-1); }
        if i.key_pressed(egui::Key::U) { app.set_flag(0); }
        if i.key_pressed(egui::Key::Num0) { app.set_rating(0); }
        if i.key_pressed(egui::Key::Num1) { app.set_rating(1); }
        if i.key_pressed(egui::Key::Num2) { app.set_rating(2); }
        if i.key_pressed(egui::Key::Num3) { app.set_rating(3); }
        if i.key_pressed(egui::Key::Num4) { app.set_rating(4); }
        if i.key_pressed(egui::Key::Num5) { app.set_rating(5); }

        if i.modifiers.ctrl && i.key_pressed(egui::Key::Z) {
            app.undo();
        }
        if i.modifiers.ctrl && i.key_pressed(egui::Key::Y) {
            app.redo();
        }
        if i.key_pressed(egui::Key::ArrowLeft) && app.idx > 0 {
            app.select_photo(app.idx - 1);
        }
        if i.key_pressed(egui::Key::ArrowRight) && app.idx + 1 < app.photos.len() {
            app.select_photo(app.idx + 1);
        }
    });
}

fn draw_top_bar(app: &mut RetuszStudioApp, ctx: &egui::Context) {
    egui::TopBottomPanel::top("top_studio_bar")
        .exact_height(44.0)
        .show(ctx, |ui| {
            ui.horizontal_centered(|ui| {
                // Zone 1 (Left): Compact Studio Menus
                ui.menu_button("Plik", |ui| {
                    if ui.button("Otwórz zdjęcie…").clicked() {
                        if let Some(p) = rfd::FileDialog::new().pick_file() {
                            app.open_path(&p);
                        }
                        ui.close_menu();
                    }
                    if ui.button("Otwórz folder…").clicked() {
                        if let Some(p) = rfd::FileDialog::new().pick_folder() {
                            app.open_path(&p);
                        }
                        ui.close_menu();
                    }
                    ui.separator();
                    if ui.button("Eksportuj jako…").clicked() {
                        app.export_all_series = false;
                        app.show_export_dialog = true;
                        ui.close_menu();
                    }
                    if ui.button("Ustawienia…").clicked() {
                        app.show_settings_dialog = true;
                        ui.close_menu();
                    }
                });
                ui.menu_button("Edycja", |ui| {
                    if ui.add_enabled(app.history_pos > 0, egui::Button::new("Cofnij (Ctrl+Z)")).clicked() {
                        app.undo();
                        ui.close_menu();
                    }
                    if ui.add_enabled(app.history_pos + 1 < app.history.len(), egui::Button::new("Ponów (Ctrl+Y)")).clicked() {
                        app.redo();
                        ui.close_menu();
                    }
                    ui.separator();
                    if ui.button("Kopiuj ustawienia").clicked() {
                        app.clipboard = Some(app.params.clone());
                        ui.close_menu();
                    }
                    if ui.add_enabled(app.clipboard.is_some(), egui::Button::new("Wklej ustawienia")).clicked() {
                        if let Some(cp) = app.clipboard.clone() {
                            app.params.copy_global_from(&cp);
                            app.record_history("Wklej ustawienia");
                            app.dirty = true;
                        }
                        ui.close_menu();
                    }
                    if ui.button("Czyste 0% (Oryginał)").clicked() {
                        app.apply_clean_original();
                        ui.close_menu();
                    }
                });
                ui.menu_button("Widok", |ui| {
                    if ui.checkbox(&mut app.show_filmstrip, "Dolny pasek filmu (F6)").clicked() {
                        ui.close_menu();
                    }
                    if ui.checkbox(&mut app.show_clip, "Zebra przepałów (J)").clicked() {
                        app.dirty = true;
                        ui.close_menu();
                    }
                });

                ui.separator();

                // Zone 2 (Center): 4-Mode Studio Switcher
                for (m, lbl) in [
                    (AppMode::Biblioteka, "Biblioteka (G)"),
                    (AppMode::Edycja, "Edycja (D)"),
                    (AppMode::Porownaj, "Porównaj"),
                    (AppMode::GradingAi, "Grading z AI"),
                ] {
                    let active = app.mode == m;
                    let txt = if active {
                        egui::RichText::new(lbl).strong().color(ACCENT_GOLD)
                    } else {
                        egui::RichText::new(lbl)
                    };
                    if ui.selectable_label(active, txt).clicked() {
                        app.mode = m;
                    }
                }

                // Zone 3 (Right): Focus, Fullscreen, Settings, Help, Save, Export
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui
                        .add(
                            egui::Button::new(egui::RichText::new("Eksportuj…").strong().color(egui::Color32::BLACK))
                                .fill(ACCENT_GOLD),
                        )
                        .clicked()
                    {
                        app.export_all_series = false;
                        app.show_export_dialog = true;
                    }
                    if ui.button("Zapisz").on_hover_text("Szybki zapis JPG/16-bit według ostatnich opcji").clicked() {
                        app.export_all_series = false;
                        app.execute_export();
                    }
                    if ui.button("?").on_hover_text("Skróty klawiszowe i pomoc").clicked() {
                        app.show_help_dialog = !app.show_help_dialog;
                    }
                    if ui.button("Ustawienia").on_hover_text("Ustawienia aplikacji i profilu RAW").clicked() {
                        app.show_settings_dialog = !app.show_settings_dialog;
                    }
                    if ui.button("F11").on_hover_text("Pełny ekran bez ramek (F11)").clicked() {
                        app.fullscreen = !app.fullscreen;
                        ctx.send_viewport_cmd(egui::ViewportCommand::Fullscreen(app.fullscreen));
                    }
                    if ui.selectable_label(app.focus_mode, "Skupienie").clicked() {
                        app.focus_mode = !app.focus_mode;
                    }
                });
            });
        });
}

impl eframe::App for RetuszStudioApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        handle_shortcuts(self, ctx);
        if self.dirty && self.mode != AppMode::Biblioteka {
            self.rerender(ctx);
        }

        draw_top_bar(self, ctx);

        egui::TopBottomPanel::bottom("status_bar_v1")
            .exact_height(24.0)
            .show(ctx, |ui| {
                ui.horizontal_centered(|ui| {
                    ui.label(egui::RichText::new(&self.status).size(11.5).color(TEXT_MUTED));
                });
            });

        match self.mode {
            AppMode::Biblioteka => library::draw_library(self, ctx),
            AppMode::Edycja => editor::draw_editor(self, ctx),
            AppMode::Porownaj => transfer::draw_compare(self, ctx),
            AppMode::GradingAi => transfer::draw_grading_ai(self, ctx),
        }

        dialogs::draw_dialogs(self, ctx);

        // Headless/Xvfb visual screenshot verification hook (--screenshot <out.png>)
        if let Some(ref out_path) = self.screenshot_out.clone() {
            let mut saved = false;
            ctx.input(|i| {
                for ev in &i.events {
                    if let egui::Event::Screenshot { image, .. } = ev {
                        let (w, h) = (image.width() as u32, image.height() as u32);
                        let raw: Vec<u8> = image.pixels.iter().flat_map(|c| [c.r(), c.g(), c.b(), c.a()]).collect();
                        if let Some(rgba) = image::RgbaImage::from_raw(w, h, raw) {
                            let _ = rgba.save(out_path);
                            saved = true;
                        }
                    }
                }
            });
            if saved {
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            } else {
                self.screenshot_frames += 1;
                if self.screenshot_frames == 4 {
                    ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(Default::default()));
                }
                ctx.request_repaint();
            }
        }
    }
}

fn parse_export_format(s: &str) -> ExportFormat {
    match s.trim().to_ascii_lowercase().as_str() {
        "tiff16" | "tif" | "tiff" => ExportFormat::Tiff16,
        "png16" => ExportFormat::Png16,
        "png" | "png8" => ExportFormat::Png8,
        "webp" => ExportFormat::WebP,
        _ => ExportFormat::Jpg,
    }
}

fn run_headless_cli(
    path: &Path,
    reference: Option<&Path>,
    preset_name: Option<&str>,
    out_dir: Option<&Path>,
    format_str: &str,
    raw_profile_str: &str,
    icc_str: &str,
) -> Result<(), String> {
    let raw_prof = RawProfile::from_str_lossy(raw_profile_str);
    let dst_cs = ColorSpace::from_name(icc_str);
    let fmt = parse_export_format(format_str);
    let opts = ExportOptions {
        format: fmt,
        color_space: icc_str.to_string(),
        ..ExportOptions::default()
    };

    let ref_stats = reference
        .and_then(|rp| load_preview_u8(rp, 800, raw_prof).ok())
        .map(|img| ReferenceStats::from_rgb8(&img.rgb8));
    let presets = builtin_presets();
    let chosen_preset = preset_name.and_then(|nm| presets.iter().find(|p| p.name == nm));

    let files: Vec<PathBuf> = if path.is_dir() {
        list_images_in_dir(path)
    } else {
        vec![path.to_path_buf()]
    };

    for f in files {
        let loaded = load_photo_u16(&f, raw_prof).map_err(|e| e.to_string())?;
        let mut params = load_sidecar(&f).unwrap_or_default();
        if let Some(pr) = chosen_preset {
            params = pr.apply_to(&params);
        }
        let proxy8: Vec<u8> = loaded.rgb16.iter().map(|&v| (v >> 8) as u8).collect();
        let dets = detect_faces_fallback(&proxy8, loaded.w, loaded.h);
        let boxes: Vec<FaceBox> = dets.iter().map(|d| d.box_px).collect();
        let lms: Vec<Landmarks5> = dets.iter().map(|d| d.landmarks).collect();

        let (mut out16, rw, rh) = render_photo_u16(
            &loaded.rgb16,
            loaded.w,
            loaded.h,
            &params,
            &boxes,
            if lms.is_empty() { None } else { Some(lms.as_slice()) },
            None,
            ref_stats,
        );
        if dst_cs != ColorSpace::Srgb {
            out16 = convert_u16(&out16, ColorSpace::Srgb, dst_cs);
        }
        let dst_folder = out_dir
            .map(PathBuf::from)
            .unwrap_or_else(|| f.parent().unwrap_or_else(|| Path::new(".")).join("Retusz"));
        fs::create_dir_all(&dst_folder).map_err(|e| e.to_string())?;
        let stem = f.file_stem().and_then(|s| s.to_str()).unwrap_or("out");
        let dst = dst_folder.join(format!("{stem}_retusz.{}", opts.format.extension()));
        export_photo(&out16, rw, rh, &dst, &opts).map_err(|e| e.to_string())?;
        println!("Zapisano {}", dst.display());
    }
    Ok(())
}

fn run_headless_transfer(original: &Path, ai_version: &Path, out_dir: Option<&Path>) -> Result<(), String> {
    let orig = load_photo_u16(original, RawProfile::Camera).map_err(|e| e.to_string())?;
    let ai = load_preview_u8(ai_version, 1024, RawProfile::Camera).map_err(|e| e.to_string())?;
    let (w, h) = (orig.w, orig.h);
    let orig_f: Vec<f32> = orig.rgb16.iter().map(|&v| v as f32 / 65535.0).collect();

    // Downsampled fit frame for fast BGU grid fitting
    let sc = (800.0 / w.max(h) as f32).min(1.0);
    let fw = ((w as f32 * sc).round() as usize).max(16);
    let fh = ((h as f32 * sc).round() as usize).max(16);
    let mut g_sm = vec![0.0f32; fw * fh * 3];
    let mut t_sm = vec![0.0f32; fw * fh * 3];
    for y in 0..fh {
        let oy = (y * h) / fh;
        let ay = (y * ai.h) / fh;
        for x in 0..fw {
            let ox = (x * w) / fw;
            let ax = (x * ai.w) / fw;
            let di = (y * fw + x) * 3;
            let oi = (oy * w + ox) * 3;
            let ai_i = (ay * ai.w + ax) * 3;
            for c in 0..3 {
                g_sm[di + c] = orig_f[oi + c];
                t_sm[di + c] = ai.rgb8[ai_i + c] as f32 / 255.0;
            }
        }
    }
    let grid = fit_bgu(&g_sm, &t_sm, None, fw, fh, 8.0, 8, 1e-4);
    let cache = PreviewCache::build(orig_f, w, h, &grid, &grid, 1.0, 1.0);
    let out8 = cache.mix_rgb8(TransferParams::default(), None);

    let dst_folder = out_dir
        .map(PathBuf::from)
        .unwrap_or_else(|| original.parent().unwrap_or_else(|| Path::new(".")).join("Retusz"));
    fs::create_dir_all(&dst_folder).map_err(|e| e.to_string())?;
    let stem = original.file_stem().and_then(|s| s.to_str()).unwrap_or("out");
    let dst = dst_folder.join(format!("{stem}_grading-ai.jpg"));
    let rgb_img = image::RgbImage::from_raw(w as u32, h as u32, out8)
        .ok_or_else(|| "Błąd bufora obrazu".to_string())?;
    rgb_img.save(&dst).map_err(|e| e.to_string())?;
    println!("Zapisano {}", dst.display());
    Ok(())
}

fn main() -> eframe::Result<()> {
    let args = CliArgs::parse();
    match args.cmd {
        Some(Command::Cli { path, reference, preset, out, format, raw_profile, icc }) => {
            if let Err(e) = run_headless_cli(
                &path,
                reference.as_deref(),
                preset.as_deref(),
                out.as_deref(),
                &format,
                &raw_profile,
                &icc,
            ) {
                eprintln!("Błąd: {e}");
                std::process::exit(1);
            }
            return Ok(());
        }
        Some(Command::Transfer { original, ai_version, out }) => {
            if let Err(e) = run_headless_transfer(&original, &ai_version, out.as_deref()) {
                eprintln!("Błąd: {e}");
                std::process::exit(1);
            }
            return Ok(());
        }
        None => {}
    }

    let settings = Settings::load();
    let mut vp = egui::ViewportBuilder::default()
        .with_inner_size([1440.0, 900.0])
        .with_min_inner_size([1120.0, 700.0])
        .with_title("Retusz 1.0 — Studio Portretowe (Native Rust + wgpu)");
    if args.screenshot.is_none() {
        if settings.window_mode == "fullscreen" {
            vp = vp.with_fullscreen(true);
        } else if settings.window_mode == "maximized" {
            vp = vp.with_maximized(true);
        }
    }

    let options = eframe::NativeOptions { viewport: vp, ..Default::default() };
    let screenshot_out = args.screenshot;
    eframe::run_native(
        "Retusz 1.0",
        options,
        Box::new(move |cc| {
            apply_studio_visuals(&cc.egui_ctx);
            let mut app = RetuszStudioApp::new(args.path, args.reference);
            app.screenshot_out = screenshot_out;
            Ok(Box::new(app))
        }),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_studio_app_library_snapshots_history_clean_and_cli_16bit_export() {
        let dir = std::env::temp_dir().join(format!("retusz_app_v1_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let img_path = dir.join("portret.png");
        let buf: image::RgbImage = image::ImageBuffer::from_fn(96, 96, |x, y| {
            if (24..72).contains(&x) && (18..78).contains(&y) {
                image::Rgb([204, 158, 134])
            } else {
                image::Rgb([60, 88, 120])
            }
        });
        buf.save(&img_path).unwrap();

        // 1. Opening without a photo still populates Biblioteka folder browser
        let mut app = RetuszStudioApp::new(None, None);
        assert_eq!(app.mode, AppMode::Biblioteka);

        // 2. Open folder -> loads photo, supports named History, Snapshots A/B, Auto Ton, Auto WB, Czyste 0%
        app.open_path(&dir);
        assert_eq!(app.photos.len(), 1);
        assert!(app.src.is_some());

        app.run_auto_tone();
        app.run_auto_wb();
        app.add_snapshot("Look A".into());
        assert_eq!(app.snapshots.len(), 1);
        assert!(app.history.len() >= 3);

        app.apply_clean_original();
        assert_eq!(app.params.db, 0.0);
        assert_eq!(app.params.plastic, 0.0);
        assert_eq!(app.params.exposure, 0.0);

        app.apply_snapshot(0);
        assert!(app.history.len() >= 5);

        // Undo / jump_history works cleanly
        app.jump_history(0);
        assert_eq!(app.history_pos, 0);

        // 3. Headless CLI 16-bit TIFF export + BGU Transfer smoke test
        let out_cli = dir.join("out_cli");
        run_headless_cli(&img_path, None, Some("Ciepły złoty"), Some(&out_cli), "tiff16", "studio", "p3").unwrap();
        assert!(out_cli.join("portret_retusz.tif").exists());

        let ai_path = dir.join("portret_ai.png");
        buf.save(&ai_path).unwrap();
        let out_tr = dir.join("out_tr");
        run_headless_transfer(&img_path, &ai_path, Some(&out_tr)).unwrap();
        assert!(out_tr.join("portret_grading-ai.jpg").exists());

        let _ = fs::remove_dir_all(&dir);
    }
}
