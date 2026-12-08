//! Parameters, presets (`*.retusz-preset.json`), and non-destructive sidecars (`*.retusz.json`).
//! Author: Jack4B.

use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};

fn default_one() -> f32 { 1.0 }
fn default_dnb() -> f32 { 0.40 }
fn default_plastic() -> f32 { 0.30 }
fn default_true() -> bool { true }
fn default_aspect() -> String { "free".to_string() }
fn default_preset_cat() -> String { "Własne".to_string() }

fn default_sharpen_mode() -> String { "portrait".to_string() }
fn default_brush_mode() -> String { "dodge".to_string() }
fn default_mask_mode() -> String { "add".to_string() }
fn default_brush_size() -> f32 { 0.03 }
fn default_heal_size() -> f32 { 0.018 }
fn default_half() -> f32 { 0.5 }
fn default_soft4() -> f32 { 0.4 }

/// Manual Dodge/Burn local adjustment stroke (`Pędzel K`), normalized 0..1 coordinates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BrushStroke {
    #[serde(default = "default_brush_mode")]
    pub mode: String, // "dodge" | "burn"
    #[serde(default = "default_brush_size")]
    pub size: f32,
    #[serde(default = "default_half")]
    pub strength: f32,
    #[serde(default = "default_half")]
    pub softness: f32,
    #[serde(default)]
    pub points: Vec<[f32; 2]>,
}

/// Non-destructive Frequency-Separated Healing Brush stroke (`Usuń Q`), normalized 0..1 coordinates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HealStroke {
    #[serde(default = "default_heal_size")]
    pub size: f32,
    #[serde(default)]
    pub points: Vec<[f32; 2]>,
}

/// Manual AI Skin Mask refinement stroke (`+ Dodaj` / `- Usuń`), normalized 0..1 coordinates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MaskStroke {
    #[serde(default = "default_mask_mode")]
    pub mode: String, // "add" | "sub"
    #[serde(default = "default_brush_size")]
    pub size: f32,
    #[serde(default = "default_soft4")]
    pub softness: f32,
    #[serde(default)]
    pub points: Vec<[f32; 2]>,
}

/// Named editing snapshot (`Migawki A/B`) for rapid non-destructive look comparisons.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Snapshot {
    pub name: String,
    pub params: Params,
}

impl Snapshot {
    pub fn new(name: impl Into<String>, params: &Params) -> Self {
        Self {
            name: name.into(),
            params: params.clone(),
        }
    }
}

/// Non-destructive photographic and portrait adjustment parameters.
/// Fully backwards-compatible with `*.retusz.json` and `retusz-seria.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Params {
    #[serde(default = "default_one")]
    pub strength: f32,
    #[serde(default = "default_one")]
    pub skin: f32,
    #[serde(default)]
    pub skin_fill: f32,      // -1.0 .. +1.0 ('Dopełnienie skóry' OKLCh skin reflector fill light)
    #[serde(default)]
    pub skin_even: f32,
    #[serde(default)]
    pub mixed_light: f32,    //  0.0 .. +1.0 ('Światło mieszane (LED)' Dual-Illuminant split-face unification)
    #[serde(default)]
    pub skin_cast: f32,      //  0.0 .. +1.0 ('Czysta skóra' OKLCh cast reduction)
    #[serde(default)]
    pub skin_hue: f32,       // -1.0 .. +1.0 ('Odcień skóry' OKLCh hue rotation)
    #[serde(default)]
    pub deshine: f32,        //  0.0 .. +1.0 ('Redukcja połysku' Dichromatic SUV De-Shine)
    #[serde(default)]
    pub blemish: f32,        //  0.0 .. +1.0 ('Niedoskonałości' Two-band pore-preserving auto-heal)
    #[serde(default)]
    pub under_eye: f32,      //  0.0 .. +1.0 ('Cienie pod oczami' Anatomical under-eye dark-circle softener)
    #[serde(default)]
    pub eyes_teeth: f32,     //  0.0 .. +1.0 ('Oczy i zęby' Anatomical iris/sclera/teeth enhancer)
    #[serde(default)]
    pub mask_hue_tol: f32,   // -1.0 .. +1.0 ('Maska AI: Zasięg odcienia')
    #[serde(default)]
    pub mask_protect: f32,   //  0.0 .. +1.0 ('Maska AI: Ochrona oczu i ust')
    #[serde(default)]
    pub exposure: f32,       // -2.0 .. +2.0 EV
    #[serde(default)]
    pub contrast: f32,       // -1.0 .. +1.0
    #[serde(default)]
    pub brightness: f32,     // -1.0 .. +1.0 ('Jasność / Półtony' midtone curve)
    #[serde(default)]
    pub dehaze: f32,         // -1.0 .. +1.0 ('Zamglenie / Dehaze' OKLab veil removal)
    #[serde(default)]
    pub highlights: f32,     // -1.0 .. +1.0
    #[serde(default)]
    pub shadows: f32,        // -1.0 .. +1.0
    #[serde(default)]
    pub whites: f32,         // -1.0 .. +1.0
    #[serde(default)]
    pub blacks: f32,         // -1.0 .. +1.0
    #[serde(default)]
    pub clarity: f32,        // -1.0 .. +1.0
    #[serde(default)]
    pub texture: f32,        // -1.0 .. +1.0 ('Struktura')
    #[serde(default)]
    pub sharpen_amount: f32, //  0.0 .. +1.0 ('Ostrość')
    #[serde(default = "default_sharpen_mode")]
    pub sharpen_mode: String,// 'portrait' | 'rl' | 'edges' | 'soft'
    #[serde(default)]
    pub denoise: f32,        //  0.0 .. +1.0 ('Odszumianie')
    #[serde(default)]
    pub grain: f32,          //  0.0 .. +1.0 ('Ziarno filmowe' organic midtone monochrome 35 mm grain)
    #[serde(default)]
    pub vibrance: f32,       // -1.0 .. +1.0
    #[serde(default)]
    pub saturation: f32,     // -1.0 .. +1.0
    #[serde(default)]
    pub shadow_tone: f32,    // -1.0 .. +1.0 ('Ciepło cieni' OKLab Split Toning)
    #[serde(default)]
    pub midtone_tone: f32,   // -1.0 .. +1.0 ('Barwa półtonów' OKLab 3-Way Color Grading)
    #[serde(default)]
    pub highlight_tone: f32, // -1.0 .. +1.0 ('Blask świateł' OKLab Split Toning)
    #[serde(default)]
    pub grading_balance: f32,// -1.0 .. +1.0 ('Balans cieni/świateł')
    #[serde(default)]
    pub hsl_green: f32,      // -1.0 .. +1.0 ('Zieleń (Plener)' OKLCh HSL)
    #[serde(default)]
    pub hsl_blue: f32,       // -1.0 .. +1.0 ('Błękit (Niebo/Koszule)' OKLCh HSL)
    #[serde(default)]
    pub hsl_hue: [f32; 8],   // 8-channel OKLCh Hue (-1..1)
    #[serde(default)]
    pub hsl_sat: [f32; 8],   // 8-channel OKLCh Saturation (-1..1)
    #[serde(default)]
    pub hsl_lum: [f32; 8],   // 8-channel OKLCh Luminance (-1..1)
    #[serde(default)]
    pub vignette: f32,       // -1.0 .. +1.0
    #[serde(default = "default_dnb", alias = "dnb")]
    pub db: f32,             //  0.0 .. +1.0
    #[serde(default = "default_plastic")]
    pub plastic: f32,        //  0.0 .. +1.0
    #[serde(default)]
    pub light_angle: Option<f32>,
    #[serde(default)]
    pub light_x: f32,        // -1.0 .. +1.0 ('Światło 3D: Lewo ↔ Prawo')
    #[serde(default)]
    pub light_y: f32,        // -1.0 .. +1.0 ('Światło 3D: Dół ↔ Góra')
    #[serde(default)]
    pub bg_exposure: f32,    // -1.0 .. +1.0 ('Separacja tła 3D')
    #[serde(default, alias = "vivid")]
    pub wide: f32,           //  0.0 .. +1.0
    #[serde(default)]
    pub temp: f32,           // -1.0 .. +1.0
    #[serde(default)]
    pub tint: f32,           // -1.0 .. +1.0
    #[serde(default)]
    pub angle: f32,          // -45.0 .. +45.0 deg
    #[serde(default)]
    pub crop: Option<[f32; 4]>,
    #[serde(default = "default_aspect", alias = "crop_aspect")]
    pub aspect: String,
    #[serde(default)]
    pub strokes: Vec<BrushStroke>,
    #[serde(default)]
    pub heal_strokes: Vec<HealStroke>,
    #[serde(default)]
    pub mask_strokes: Vec<MaskStroke>,
    #[serde(default)]
    pub object_removals: Vec<crate::inpaint::ObjectRemovalOp>,
    #[serde(default)]
    pub cc_measured: Option<[[f32; 3]; 24]>,
    #[serde(default)]
    pub rating: u8,
    #[serde(default)]
    pub flag: i8,
    #[serde(default)]
    pub reference_path: Option<String>,
    #[serde(default)]
    pub ref_colorchecker: bool,
}

/// Selective copy/paste mask (`Kopiuj wybrane…` / `Ctrl+Shift+C`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CopyGroups {
    pub tone_wb: bool,
    pub color_hsl_grading: bool,
    pub portrait_3d: bool,
    pub detail: bool,
    pub reference_cc: bool,
    pub crop: bool,
}

impl Default for CopyGroups {
    fn default() -> Self {
        Self {
            tone_wb: true,
            color_hsl_grading: true,
            portrait_3d: true,
            detail: true,
            reference_cc: true,
            crop: false,
        }
    }
}

impl Default for Params {
    fn default() -> Self {
        Self {
            strength: 1.0,
            skin: 1.0,
            skin_fill: 0.0,
            skin_even: 0.0,
            mixed_light: 0.0,
            skin_cast: 0.0,
            skin_hue: 0.0,
            deshine: 0.0,
            blemish: 0.0,
            under_eye: 0.0,
            eyes_teeth: 0.0,
            mask_hue_tol: 0.0,
            mask_protect: 0.0,
            exposure: 0.0,
            contrast: 0.0,
            brightness: 0.0,
            dehaze: 0.0,
            highlights: 0.0,
            shadows: 0.0,
            whites: 0.0,
            blacks: 0.0,
            clarity: 0.0,
            texture: 0.0,
            sharpen_amount: 0.0,
            sharpen_mode: "portrait".to_string(),
            denoise: 0.0,
            grain: 0.0,
            vibrance: 0.0,
            saturation: 0.0,
            shadow_tone: 0.0,
            midtone_tone: 0.0,
            highlight_tone: 0.0,
            grading_balance: 0.0,
            hsl_green: 0.0,
            hsl_blue: 0.0,
            hsl_hue: [0.0; 8],
            hsl_sat: [0.0; 8],
            hsl_lum: [0.0; 8],
            vignette: 0.0,
            db: 0.40,
            plastic: 0.30,
            light_angle: None,
            light_x: 0.0,
            light_y: 0.0,
            bg_exposure: 0.0,
            wide: 0.0,
            temp: 0.0,
            tint: 0.0,
            angle: 0.0,
            crop: None,
            aspect: "orig".to_string(),
            strokes: Vec::new(),
            heal_strokes: Vec::new(),
            mask_strokes: Vec::new(),
            object_removals: Vec::new(),
            cc_measured: None,
            rating: 0,
            flag: 0,
            reference_path: None,
            ref_colorchecker: false,
        }
    }
}

impl Params {
    /// Pure as-loaded zeroed parameters (`Czyste 0%`): 0% D&B, 0% 3D, 0% vignette, 0% reference, no strokes/crop.
    /// Optionally preserves per-photo metadata (`rating`, `flag`, `reference_path`, `ref_colorchecker`).
    pub fn clean_original(keep_from: Option<&Params>) -> Self {
        let mut p = Self {
            strength: 0.0,
            skin: 1.0,
            vignette: 0.0,
            db: 0.0,
            plastic: 0.0,
            skin_even: 0.0,
            ..Self::default()
        };
        if let Some(k) = keep_from {
            p.rating = k.rating;
            p.flag = k.flag;
            p.reference_path = k.reference_path.clone();
            p.ref_colorchecker = k.ref_colorchecker;
        }
        p
    }

    /// Clear strictly per-photo fields (strokes, heal/mask/object removals, straighten, crop, rating, flag, reference override).
    pub fn strip_per_photo(&mut self) {
        self.strokes.clear();
        self.heal_strokes.clear();
        self.mask_strokes.clear();
        self.object_removals.clear();
        self.angle = 0.0;
        self.crop = None;
        self.rating = 0;
        self.flag = 0;
        self.reference_path = None;
        self.ref_colorchecker = false;
    }

    /// Copy global/series adjustments from `src` while strictly preserving this photo's per-photo fields.
    pub fn copy_global_from(&mut self, src: &Params) {
        let strokes = self.strokes.clone();
        let heal_strokes = self.heal_strokes.clone();
        let mask_strokes = self.mask_strokes.clone();
        let object_removals = self.object_removals.clone();
        let angle = self.angle;
        let crop = self.crop;
        let aspect = self.aspect.clone();
        let rating = self.rating;
        let flag = self.flag;
        let reference_path = self.reference_path.clone();
        let ref_colorchecker = self.ref_colorchecker;

        *self = src.clone();
        self.strokes = strokes;
        self.heal_strokes = heal_strokes;
        self.mask_strokes = mask_strokes;
        self.object_removals = object_removals;
        self.angle = angle;
        self.crop = crop;
        self.aspect = aspect;
        self.rating = rating;
        self.flag = flag;
        self.reference_path = reference_path;
        self.ref_colorchecker = ref_colorchecker;
    }

    /// Selective copy/paste of specific parameter groups (`Kopiuj wybrane…`).
    pub fn copy_groups_from(&mut self, src: &Params, g: CopyGroups) {
        if g.tone_wb {
            self.exposure = src.exposure;
            self.contrast = src.contrast;
            self.brightness = src.brightness;
            self.dehaze = src.dehaze;
            self.highlights = src.highlights;
            self.shadows = src.shadows;
            self.whites = src.whites;
            self.blacks = src.blacks;
            self.clarity = src.clarity;
            self.vignette = src.vignette;
            self.temp = src.temp;
            self.tint = src.tint;
        }
        if g.color_hsl_grading {
            self.vibrance = src.vibrance;
            self.saturation = src.saturation;
            self.shadow_tone = src.shadow_tone;
            self.midtone_tone = src.midtone_tone;
            self.highlight_tone = src.highlight_tone;
            self.grading_balance = src.grading_balance;
            self.hsl_green = src.hsl_green;
            self.hsl_blue = src.hsl_blue;
            self.hsl_hue = src.hsl_hue;
            self.hsl_sat = src.hsl_sat;
            self.hsl_lum = src.hsl_lum;
            self.wide = src.wide;
        }
        if g.portrait_3d {
            self.db = src.db;
            self.plastic = src.plastic;
            self.light_angle = src.light_angle;
            self.light_x = src.light_x;
            self.light_y = src.light_y;
            self.bg_exposure = src.bg_exposure;
            self.skin_fill = src.skin_fill;
            self.skin_even = src.skin_even;
            self.mixed_light = src.mixed_light;
            self.skin_cast = src.skin_cast;
            self.skin_hue = src.skin_hue;
            self.deshine = src.deshine;
            self.blemish = src.blemish;
            self.under_eye = src.under_eye;
            self.eyes_teeth = src.eyes_teeth;
            self.mask_hue_tol = src.mask_hue_tol;
            self.mask_protect = src.mask_protect;
        }
        if g.detail {
            self.denoise = src.denoise;
            self.texture = src.texture;
            self.sharpen_amount = src.sharpen_amount;
            self.sharpen_mode = src.sharpen_mode.clone();
            self.grain = src.grain;
        }
        if g.reference_cc {
            self.strength = src.strength;
            self.skin = src.skin;
            self.cc_measured = src.cc_measured;
        }
        if g.crop {
            self.angle = src.angle;
            self.crop = src.crop;
            self.aspect = src.aspect.clone();
        }
    }

    /// Clamp all numeric sliders into their valid photographic ranges.
    pub fn clamped(mut self) -> Self {
        self.exposure = self.exposure.clamp(-2.0, 2.0);
        self.strength = self.strength.clamp(0.0, 1.0);
        self.skin = self.skin.clamp(0.0, 1.0);
        self.vignette = self.vignette.clamp(-1.0, 1.0);
        self.db = self.db.clamp(0.0, 1.0);
        self.plastic = self.plastic.clamp(0.0, 1.0);
        self.skin_even = self.skin_even.clamp(0.0, 1.0);
        self.mixed_light = self.mixed_light.clamp(0.0, 1.0);
        self.skin_cast = self.skin_cast.clamp(0.0, 1.0);
        self.deshine = self.deshine.clamp(0.0, 1.0);
        self.blemish = self.blemish.clamp(0.0, 1.0);
        self.under_eye = self.under_eye.clamp(0.0, 1.0);
        self.eyes_teeth = self.eyes_teeth.clamp(0.0, 1.0);
        self.mask_protect = self.mask_protect.clamp(0.0, 1.0);
        self.sharpen_amount = self.sharpen_amount.clamp(0.0, 1.0);
        self.denoise = self.denoise.clamp(0.0, 1.0);
        self.grain = self.grain.clamp(0.0, 1.0);
        self.wide = self.wide.clamp(0.0, 1.0);

        self.contrast = self.contrast.clamp(-1.0, 1.0);
        self.brightness = self.brightness.clamp(-1.0, 1.0);
        self.dehaze = self.dehaze.clamp(-1.0, 1.0);
        self.texture = self.texture.clamp(-1.0, 1.0);
        self.shadows = self.shadows.clamp(-1.0, 1.0);
        self.highlights = self.highlights.clamp(-1.0, 1.0);
        self.whites = self.whites.clamp(-1.0, 1.0);
        self.blacks = self.blacks.clamp(-1.0, 1.0);
        self.clarity = self.clarity.clamp(-1.0, 1.0);
        self.saturation = self.saturation.clamp(-1.0, 1.0);
        self.vibrance = self.vibrance.clamp(-1.0, 1.0);
        self.shadow_tone = self.shadow_tone.clamp(-1.0, 1.0);
        self.midtone_tone = self.midtone_tone.clamp(-1.0, 1.0);
        self.highlight_tone = self.highlight_tone.clamp(-1.0, 1.0);
        self.grading_balance = self.grading_balance.clamp(-1.0, 1.0);
        self.hsl_green = self.hsl_green.clamp(-1.0, 1.0);
        self.hsl_blue = self.hsl_blue.clamp(-1.0, 1.0);
        self.skin_fill = self.skin_fill.clamp(-1.0, 1.0);
        self.skin_hue = self.skin_hue.clamp(-1.0, 1.0);
        self.mask_hue_tol = self.mask_hue_tol.clamp(-1.0, 1.0);
        self.temp = self.temp.clamp(-1.0, 1.0);
        self.tint = self.tint.clamp(-1.0, 1.0);
        self.light_x = self.light_x.clamp(-1.0, 1.0);
        self.light_y = self.light_y.clamp(-1.0, 1.0);
        self.bg_exposure = self.bg_exposure.clamp(-1.0, 1.0);
        self.angle = self.angle.clamp(-45.0, 45.0);
        for i in 0..8 {
            self.hsl_hue[i] = self.hsl_hue[i].clamp(-1.0, 1.0);
            self.hsl_sat[i] = self.hsl_sat[i].clamp(-1.0, 1.0);
            self.hsl_lum[i] = self.hsl_lum[i].clamp(-1.0, 1.0);
        }
        if !matches!(self.sharpen_mode.as_str(), "portrait" | "rl" | "edges" | "soft") {
            self.sharpen_mode = "portrait".to_string();
        }
        self.rating = self.rating.min(5);
        self.flag = self.flag.clamp(-1, 1);
        self
    }
}


/// Parameters for AI Grading Transfer (`Przenieś grading z AI`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TransferParams {
    #[serde(default = "default_one")]
    pub kolor: f32,
    #[serde(default = "default_one")]
    pub jasnosc: f32,
    #[serde(default = "default_true")]
    pub protect: bool,
}

impl Default for TransferParams {
    fn default() -> Self {
        Self { kolor: 1.0, jasnosc: 1.0, protect: true }
    }
}

/// A named photographic preset (`*.retusz-preset.json`).
/// Does not overwrite per-photo crop/straighten geometry when applied.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Preset {
    pub name: String,
    #[serde(default = "default_preset_cat")]
    pub category: String,
    #[serde(default)]
    pub builtin: bool,
    pub params: Params,
}

impl Preset {
    /// Apply preset's tonal, colour, and portrait parameters while keeping the photo's crop/angle and reference settings.
    pub fn apply_to(&self, current: &Params) -> Params {
        let mut out = self.params.clone();
        out.angle = current.angle;
        out.crop = current.crop;
        out.aspect = current.aspect.clone();
        out.strength = current.strength;
        out.skin = current.skin;
        out
    }

    pub fn save_to_file(&self, path: &Path) -> std::io::Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let txt = serde_json::to_string_pretty(self)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        fs::write(path, txt)
    }

    pub fn load_from_file(path: &Path) -> std::io::Result<Self> {
        let txt = fs::read_to_string(path)?;
        serde_json::from_str(&txt)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))
    }
}

/// Built-in studio portrait presets.
pub fn builtin_presets() -> Vec<Preset> {
    vec![
        Preset {
            name: "Portret naturalny".to_string(),
            category: "Portret".to_string(),
            builtin: true,
            params: Params {
                db: 0.40,
                plastic: 0.30,
                ..Params::default()
            },
        },
        Preset {
            name: "Ciepły złoty".to_string(),
            category: "Portret".to_string(),
            builtin: true,
            params: Params {
                exposure: 0.15,
                contrast: 0.12,
                highlights: -0.20,
                shadows: 0.22,
                whites: 0.08,
                temp: 0.18,
                tint: 0.04,
                vibrance: 0.18,
                db: 0.45,
                plastic: 0.35,
                vignette: -0.15,
                ..Params::default()
            },
        },
        Preset {
            name: "Filmowy miękki".to_string(),
            category: "Filmowe".to_string(),
            builtin: true,
            params: Params {
                exposure: 0.05,
                contrast: -0.12,
                highlights: -0.30,
                shadows: 0.28,
                whites: -0.10,
                blacks: 0.15,
                clarity: -0.22,
                vibrance: 0.10,
                saturation: -0.08,
                db: 0.50,
                plastic: 0.25,
                vignette: -0.20,
                ..Params::default()
            },
        },
        Preset {
            name: "High-Key (jasny)".to_string(),
            category: "Studyjne".to_string(),
            builtin: true,
            params: Params {
                exposure: 0.45,
                contrast: -0.08,
                highlights: -0.25,
                shadows: 0.35,
                whites: 0.15,
                blacks: 0.10,
                clarity: -0.12,
                vibrance: 0.10,
                db: 0.50,
                plastic: 0.20,
                ..Params::default()
            },
        },
        Preset {
            name: "Studyjny kontrast 3D".to_string(),
            category: "Studyjne".to_string(),
            builtin: true,
            params: Params {
                contrast: 0.24,
                highlights: -0.18,
                shadows: 0.15,
                whites: 0.12,
                blacks: -0.10,
                clarity: 0.25,
                vibrance: 0.15,
                db: 0.55,
                plastic: 0.55,
                vignette: -0.22,
                ..Params::default()
            },
        },
        Preset {
            name: "B&W Klasyczny".to_string(),
            category: "Monochrom".to_string(),
            builtin: true,
            params: Params {
                exposure: 0.08,
                contrast: 0.28,
                highlights: -0.22,
                shadows: 0.18,
                whites: 0.14,
                blacks: -0.12,
                clarity: 0.20,
                saturation: -1.0,
                vibrance: -1.0,
                db: 0.50,
                plastic: 0.45,
                vignette: -0.25,
                ..Params::default()
            },
        },
    ]
}

/// Sidecar path next to the photo: `IMG_001.jpg.retusz.json`.
pub fn sidecar_path(photo: &Path) -> PathBuf {
    let mut os = photo.as_os_str().to_owned();
    os.push(".retusz.json");
    PathBuf::from(os)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SidecarFile {
    #[serde(default = "default_version")]
    pub version: u32,
    pub params: Params,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub brush_png_b64: Option<String>,
}

fn default_version() -> u32 { 1 }

pub fn save_sidecar(photo: &Path, params: &Params) -> std::io::Result<()> {
    let sp = sidecar_path(photo);
    let sc = SidecarFile { version: 1, params: params.clone(), brush_png_b64: None };
    let txt = serde_json::to_string_pretty(&sc)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    fs::write(sp, txt)
}

pub fn load_sidecar(photo: &Path) -> Option<Params> {
    let sp = sidecar_path(photo);
    let txt = fs::read_to_string(sp).ok()?;
    let sc: SidecarFile = serde_json::from_str(&txt).ok()?;
    Some(sc.params)
}
