//! Photographic tone, colour, 8-channel OKLCh HSL, 3-Way OKLab Color Grading, Auto Ton AI v2 (ITA°),
//! and local contrast engine in linear light & OKLab (Björn Ottosson 2020/2021).
//! Mathematically aligned with Retusz v0.9.4 for cross-engine ΔE₀₀ < 0.5 parity.
//! Author: Jack4B.

use crate::color::{guided_filter, rgb01_to_lab, srgb_to_lin};
use crate::params::Params;

/// 8 perceptual OKLCh hue centers (degrees) and half-widths:
/// Red, Orange, Yellow, Green, Aqua, Blue, Purple, Magenta.
pub const HSL_CHANNELS: [(&str, &str, f32, f32); 8] = [
    ("red", "Czerwony", 26.0, 26.0),
    ("orange", "Pomarańczowy", 54.0, 24.0),
    ("yellow", "Żółty", 92.0, 26.0),
    ("green", "Zielony", 138.0, 34.0),
    ("aqua", "Akwamaryna", 190.0, 30.0),
    ("blue", "Niebieski", 248.0, 36.0),
    ("purple", "Fioletowy", 296.0, 28.0),
    ("magenta", "Magenta", 334.0, 28.0),
];

/// Linear sRGB -> OKLab `[L, a, b]` (Ottosson 2020).
#[inline]
pub fn lin_to_oklab(lin: [f32; 3]) -> [f32; 3] {
    let r = lin[0].max(0.0);
    let g = lin[1].max(0.0);
    let b = lin[2].max(0.0);
    let l = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b).cbrt();
    let m = (0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b).cbrt();
    let s = (0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b).cbrt();
    [
        0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
        1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
        0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s,
    ]
}

/// OKLab `[L, a, b]` -> raw Linear sRGB (unclamped).
#[inline]
pub fn oklab_to_lin_raw(lab: [f32; 3]) -> [f32; 3] {
    let (l_, a, b) = (lab[0], lab[1], lab[2]);
    let l = l_ + 0.3963377774 * a + 0.2158037573 * b;
    let m = l_ - 0.1055613458 * a - 0.0638541728 * b;
    let s = l_ - 0.0894841775 * a - 1.2914855480 * b;
    let (l3, m3, s3) = (l * l * l, m * m * m, s * s * s);
    [
         4.0767416621 * l3 - 3.3077115913 * m3 + 0.2309699292 * s3,
        -1.2684380046 * l3 + 2.6097574011 * m3 - 0.3413193965 * s3,
        -0.0041960863 * l3 - 0.7034186147 * m3 + 1.7076147010 * s3,
    ]
}

/// OKLab -> Linear sRGB [0..1] with constant-hue, constant-lightness gamut clipping (Ottosson 2021).
/// Scales only OKLab chroma `(a, b)` via 9-step bisection when out of `[0, 1]^3`, achieving `0 deg` hue drift.
#[inline]
pub fn oklab_to_lin_gamut(mut lab: [f32; 3]) -> [f32; 3] {
    lab[0] = lab[0].clamp(0.0, 1.0);
    let raw = oklab_to_lin_raw(lab);
    if raw[0] >= -1e-5
        && raw[0] <= 1.00001
        && raw[1] >= -1e-5
        && raw[1] <= 1.00001
        && raw[2] >= -1e-5
        && raw[2] <= 1.00001
    {
        return [
            raw[0].clamp(0.0, 1.0),
            raw[1].clamp(0.0, 1.0),
            raw[2].clamp(0.0, 1.0),
        ];
    }
    let mut lo = 0.0f32;
    let mut hi = 1.0f32;
    for _ in 0..9 {
        let mid = 0.5 * (lo + hi);
        let c = oklab_to_lin_raw([lab[0], lab[1] * mid, lab[2] * mid]);
        if c[0] >= 0.0 && c[0] <= 1.0 && c[1] >= 0.0 && c[1] <= 1.0 && c[2] >= 0.0 && c[2] <= 1.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let out = oklab_to_lin_raw([lab[0], lab[1] * lo, lab[2] * lo]);
    [out[0].clamp(0.0, 1.0), out[1].clamp(0.0, 1.0), out[2].clamp(0.0, 1.0)]
}

/// Exposure in EV (`-2.0..+2.0`) in linear light with chromaticity-preserving filmic highlight shoulder.
#[inline]
pub fn apply_exposure_lin(lin: [f32; 3], ev: f32) -> [f32; 3] {
    if ev.abs() < 1e-6 {
        return lin;
    }
    let g = 2.0_f32.powf(ev);
    let x = [lin[0] * g, lin[1] * g, lin[2] * g];
    if ev < 0.0 {
        return [x[0].clamp(0.0, 1.0), x[1].clamp(0.0, 1.0), x[2].clamp(0.0, 1.0)];
    }
    let knee = 0.82f32;
    let span = 1.0 - knee;
    let mx = x[0].max(x[1]).max(x[2]);
    let mx_out = if mx > knee {
        knee + span * (1.0 - (-(mx - knee) / span).exp())
    } else {
        mx
    };
    let scale = mx_out / mx.max(1e-6);
    let desat = 1.0 - (-(mx - 1.0).max(0.0) * 0.45).exp();
    let out = [
        x[0] * scale * (1.0 - desat) + mx_out * desat,
        x[1] * scale * (1.0 - desat) + mx_out * desat,
        x[2] * scale * (1.0 - desat) + mx_out * desat,
    ];
    [out[0].clamp(0.0, 1.0), out[1].clamp(0.0, 1.0), out[2].clamp(0.0, 1.0)]
}

#[inline]
fn apply_tone_oklab_inplace(
    l: &mut f32,
    a: &mut f32,
    b: &mut f32,
    contrast: f32,
    highlights: f32,
    shadows: f32,
    whites: f32,
    blacks: f32,
    brightness: f32,
    dehaze: f32,
) {
    let l0 = l.clamp(0.0, 1.0);
    let mut dl = 0.0f32;
    if brightness.abs() > 1e-6 {
        dl += (brightness * 0.34) * l0 * (1.0 - l0) * (1.15 - 0.30 * l0);
    }
    if dehaze.abs() > 1e-6 {
        dl -= (dehaze * 0.30) * l0 * (1.0 - 0.72 * l0 * l0);
    }
    if contrast.abs() > 1e-6 {
        let piv = 0.58f32;
        let t = if l0 <= piv {
            (l0 / piv) * 0.5
        } else {
            0.5 + ((l0 - piv) / (1.0 - piv)) * 0.5
        };
        dl += (contrast * 0.14) * (std::f32::consts::PI * t).sin() * (2.0 * t - 1.0);
    }
    if shadows.abs() > 1e-6 {
        let w_sh = (1.0 - l0 / 0.68).clamp(0.0, 1.0).powi(2) * (1.0 - (-l0 / 0.06).exp());
        dl += (shadows * 0.20) * w_sh;
    }
    if highlights.abs() > 1e-6 {
        let w_hi = ((l0 - 0.35) / 0.65).clamp(0.0, 1.0).powi(2) * (1.0 - l0.powi(6));
        dl += (highlights * 0.20) * w_hi;
    }
    if blacks.abs() > 1e-6 {
        dl += (blacks * 0.15) * (1.0 - l0).powi(3);
    }
    if whites.abs() > 1e-6 {
        dl += (whites * 0.14) * l0.powi(3);
    }
    let l_new = (l0 + dl).clamp(0.0, 1.0);
    let ratio = if l0 > 1e-4 { l_new / l0.max(1e-4) } else { 1.0 };
    let mut c_scale = ratio.clamp(0.65, 1.20);
    if dehaze.abs() > 1e-6 {
        c_scale = (c_scale * (1.0 + (dehaze * 0.38) * (1.0 - 0.55 * l_new))).clamp(0.45, 1.55);
    }
    let hi_taper = if l_new > l0 && l_new > 0.85 {
        ((1.0 - l_new) / (1.0 - l0).max(0.08)).clamp(0.0, 1.0).powf(0.35)
    } else {
        1.0
    };
    c_scale *= hi_taper;
    *l = l_new;
    *a *= c_scale;
    *b *= c_scale;
}

/// Perceptual tonal curve in OKLab lightness `L` (constant-hue gamut clipped).
#[inline]
pub fn apply_tone_lin(
    lin: [f32; 3],
    contrast: f32,
    highlights: f32,
    shadows: f32,
    whites: f32,
    blacks: f32,
) -> [f32; 3] {
    apply_tone_lin_ex(lin, contrast, highlights, shadows, whites, blacks, 0.0, 0.0)
}

/// Extended perceptual tonal curve in OKLab `L` including `brightness` and `dehaze`.
#[inline]
pub fn apply_tone_lin_ex(
    lin: [f32; 3],
    contrast: f32,
    highlights: f32,
    shadows: f32,
    whites: f32,
    blacks: f32,
    brightness: f32,
    dehaze: f32,
) -> [f32; 3] {
    if contrast.abs() < 1e-6
        && highlights.abs() < 1e-6
        && shadows.abs() < 1e-6
        && whites.abs() < 1e-6
        && blacks.abs() < 1e-6
        && brightness.abs() < 1e-6
        && dehaze.abs() < 1e-6
    {
        return lin;
    }
    let mut ok = lin_to_oklab([
        lin[0].clamp(0.0, 1.0),
        lin[1].clamp(0.0, 1.0),
        lin[2].clamp(0.0, 1.0),
    ]);
    let (mut l, mut a, mut b) = (ok[0], ok[1], ok[2]);
    apply_tone_oklab_inplace(
        &mut l, &mut a, &mut b, contrast, highlights, shadows, whites, blacks, brightness, dehaze,
    );
    ok = [l, a, b];
    oklab_to_lin_gamut(ok)
}

#[inline]
fn apply_skin_fill_inplace(l: &mut f32, a: &mut f32, b: &mut f32, skin_fill: f32) {
    let sf = skin_fill.clamp(-1.0, 1.0);
    if sf.abs() < 1e-5 {
        return;
    }
    let l0 = l.clamp(0.0, 1.0);
    let c = a.hypot(*b);
    let h = b.atan2(*a);
    let dh = (h - 48.0f32.to_radians()).sin().atan2((h - 48.0f32.to_radians()).cos());
    let w_hue = (-(dh / 1.05).powi(4)).exp();
    let w_dark = ((l0 - 0.20) / 0.11).clamp(0.0, 1.0);
    let w_loc = w_dark * (0.35 + 0.65 * w_hue);
    let (l_new, c_new) = if sf > 0.0 {
        let t_hi = ((0.91 - l0) / 0.32).clamp(0.0, 1.0);
        let w_hi = t_hi * t_hi * (3.0 - 2.0 * t_hi);
        let d = 0.175 * sf * w_loc * w_hi;
        let room = (0.96 - l0).max(1e-4);
        let ln = (l0 + d.min(room * (1.0 - (-d / room).exp()))).clamp(0.0, 0.985);
        let kc = (ln / l0.max(0.20)).max(1.0).powf(0.50).clamp(1.0, 1.20);
        let hi_tame = 1.0 - 0.35 * ((c - 0.095) / 0.055).clamp(0.0, 1.0);
        (ln, c * (1.0 + (kc - 1.0) * hi_tame))
    } else {
        let w_neg = w_loc * ((l0 - 0.28) / 0.42).clamp(0.0, 1.0).powf(1.10) * (1.0 - l0.powi(12));
        let ln = (l0 + 0.18 * sf * w_neg).clamp(0.0, 1.0);
        let c_rec = 1.0 + 0.08 * (-sf) * w_neg * ((0.09 - c) / 0.06).clamp(0.0, 1.0);
        (ln, c * c_rec)
    };
    *l = l_new;
    *a = c_new * h.cos();
    *b = c_new * h.sin();
}

#[inline]
fn apply_skin_oklch_inplace(a: &mut f32, b: &mut f32, skin_cast: f32, skin_hue: f32) {
    if skin_cast.abs() < 1e-6 && skin_hue.abs() < 1e-6 {
        return;
    }
    let c = a.hypot(*b);
    let h = b.atan2(*a);
    let h_target = 50.0f32.to_radians();
    let dh = (h - h_target).sin().atan2((h - h_target).cos());
    let w_locus = (-(dh / 1.15).powi(4)).exp() * (c / 0.015).clamp(0.0, 1.0);
    let h_new = h - skin_cast * 0.88 * w_locus * dh + skin_hue * 0.16 * w_locus;
    let c_excess = (c - 0.11).max(0.0);
    let c_new = c - skin_cast.max(0.0) * 0.35 * w_locus * c_excess;
    *a = c_new * h_new.cos();
    *b = c_new * h_new.sin();
}

#[inline]
fn wrap_deg180(diff: f32) -> f32 {
    ((diff + 180.0).rem_euclid(360.0)) - 180.0
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn apply_grading_oklab_inplace(
    l: &mut f32,
    a: &mut f32,
    b: &mut f32,
    shadow_tone: f32,
    highlight_tone: f32,
    hsl_green: f32,
    hsl_blue: f32,
    midtone_tone: f32,
    grading_balance: f32,
    hsl_hue: &[f32; 8],
    hsl_sat: &[f32; 8],
    hsl_lum: &[f32; 8],
    is_skin: bool,
) {
    let has_hsl8 = hsl_hue.iter().any(|v| v.abs() > 1e-4)
        || hsl_sat.iter().any(|v| v.abs() > 1e-4)
        || hsl_lum.iter().any(|v| v.abs() > 1e-4);

    if hsl_green.abs() > 1e-5 || hsl_blue.abs() > 1e-5 || has_hsl8 {
        let mut c = a.hypot(*b);
        let mut h = b.atan2(*a);
        let h_deg = h.to_degrees().rem_euclid(360.0);
        let dh_skin = wrap_deg180(h_deg - 50.0).abs();
        let w_not_skin = if is_skin {
            0.0
        } else {
            1.0 - (-(dh_skin / 32.0).powi(4)).exp()
        };
        let c_gate = (c / 0.018).clamp(0.0, 1.0);

        if has_hsl8 {
            let mut d_h_tot = 0.0f32;
            let mut c_mult_tot = 1.0f32;
            let mut d_l_tot = 0.0f32;
            for (idx, &(_, _, center_deg, width_deg)) in HSL_CHANNELS.iter().enumerate() {
                let (vh, vs, vl) = (hsl_hue[idx], hsl_sat[idx], hsl_lum[idx]);
                if vh.abs() <= 1e-4 && vs.abs() <= 1e-4 && vl.abs() <= 1e-4 {
                    continue;
                }
                let dh_c = wrap_deg180(h_deg - center_deg);
                let mut w_c = (-(dh_c / width_deg).powi(2)).exp() * c_gate;
                if is_skin {
                    w_c *= if idx == 1 { 0.28 } else { 0.06 };
                }
                if vh.abs() > 1e-4 {
                    d_h_tot += (22.0 * vh).to_radians() * w_c;
                }
                if vs.abs() > 1e-4 {
                    let ks = if vs < 0.0 { 0.65 * vs } else { 0.55 * vs };
                    c_mult_tot *= (1.0 + ks * w_c).clamp(0.15, 1.75);
                }
                if vl.abs() > 1e-4 {
                    d_l_tot += 0.085 * vl * w_c * (1.0 - l.powi(6));
                }
            }
            h += d_h_tot;
            c *= c_mult_tot;
            *l = (*l + d_l_tot).clamp(0.0, 1.0);
        }

        if hsl_green.abs() > 1e-5 {
            let hg = hsl_green.clamp(-1.0, 1.0);
            let dh_g = wrap_deg180(h_deg - 132.0);
            let w_g = (-(dh_g / 36.0).powi(2)).exp() * (c / 0.022).clamp(0.0, 1.0) * w_not_skin;
            let k_g = if hg < 0.0 { 0.48 * hg } else { 0.42 * hg };
            let c_mult_g = (1.0 + k_g * w_g).clamp(0.25, 1.65);
            h += (-10.0 * hg).to_radians() * w_g;
            *l = (*l + 0.045 * hg * w_g).clamp(0.0, 1.0);
            c *= c_mult_g;
        }

        if hsl_blue.abs() > 1e-5 {
            let hb = hsl_blue.clamp(-1.0, 1.0);
            let dh_b = wrap_deg180(h_deg - 252.0);
            let w_b = (-(dh_b / 40.0).powi(2)).exp() * (c / 0.018).clamp(0.0, 1.0) * w_not_skin;
            let k_b = if hb < 0.0 { 0.58 * hb } else { 0.48 * hb };
            let c_mult_b = (1.0 + k_b * w_b).clamp(0.20, 1.65);
            *l = (*l - 0.055 * hb * w_b).clamp(0.0, 1.0);
            c *= c_mult_b;
        }

        *a = c * h.cos();
        *b = c * h.sin();
    }

    let lv = *l;
    let piv = (0.55 - 0.20 * grading_balance).clamp(0.25, 0.82);
    if shadow_tone.abs() > 1e-5 {
        let st = shadow_tone.clamp(-1.0, 1.0) * if is_skin { 0.38 } else { 1.0 };
        let w_sh = (1.0 - lv / (piv + 0.25).max(0.35)).clamp(0.0, 1.0).powi(2)
            * (lv / 0.03).clamp(0.0, 1.0);
        *a += st * 0.014 * w_sh;
        *b += st * 0.036 * w_sh;
    }
    if midtone_tone.abs() > 1e-5 {
        let mt = midtone_tone.clamp(-1.0, 1.0) * if is_skin { 0.45 } else { 1.0 };
        let w_mid = (-((lv - piv).powi(2)) / (2.0 * 0.22 * 0.22)).exp()
            * (lv / 0.05).clamp(0.0, 1.0)
            * (1.0 - lv.powi(8));
        *a += mt * 0.012 * w_mid;
        *b += mt * 0.030 * w_mid;
    }
    if highlight_tone.abs() > 1e-5 {
        let ht = highlight_tone.clamp(-1.0, 1.0) * if is_skin { 0.65 } else { 1.0 };
        let base_p = piv - 0.25;
        let w_hi = ((lv - base_p) / (1.0 - base_p).max(0.25)).clamp(0.0, 1.0).powi(2)
            * (1.0 - lv.powi(10));
        *a += ht * 0.010 * w_hi;
        *b += ht * 0.034 * w_hi;
    }
}

#[inline]
fn apply_sat_vib_inplace(a: &mut f32, b: &mut f32, saturation: f32, vibrance: f32, is_skin: bool) {
    if saturation.abs() < 1e-6 && vibrance.abs() < 1e-6 {
        return;
    }
    let c = a.hypot(*b);
    let hue = b.atan2(*a).to_degrees().rem_euclid(360.0);
    let dh = wrap_deg180(hue - 48.0).abs();
    let skin_hue = (1.0 - dh / 28.0).clamp(0.0, 1.0) * (c / 0.025).clamp(0.0, 1.0);
    let prot = if is_skin { 0.35 } else { 1.0 - 0.65 * skin_hue };
    let f = ((1.0 + vibrance * (1.0 - c / 0.18).clamp(0.0, 1.0) * prot) * (1.0 + saturation))
        .max(0.0);
    *a *= f;
    *b *= f;
}

/// Perceptual 3-Way OKLab Color Grading + 8-Channel OKLCh HSL Mixer with skin-locus protection.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn apply_color_grading_oklab(
    lin: [f32; 3],
    shadow_tone: f32,
    highlight_tone: f32,
    hsl_green: f32,
    hsl_blue: f32,
    midtone_tone: f32,
    grading_balance: f32,
    hsl_hue: &[f32; 8],
    hsl_sat: &[f32; 8],
    hsl_lum: &[f32; 8],
    is_skin: bool,
) -> [f32; 3] {
    let has_hsl8 = hsl_hue.iter().any(|v| v.abs() > 1e-4)
        || hsl_sat.iter().any(|v| v.abs() > 1e-4)
        || hsl_lum.iter().any(|v| v.abs() > 1e-4);
    if shadow_tone.abs() < 1e-6
        && midtone_tone.abs() < 1e-6
        && highlight_tone.abs() < 1e-6
        && hsl_green.abs() < 1e-6
        && hsl_blue.abs() < 1e-6
        && !has_hsl8
    {
        return lin;
    }
    let ok = lin_to_oklab([
        lin[0].clamp(0.0, 1.0),
        lin[1].clamp(0.0, 1.0),
        lin[2].clamp(0.0, 1.0),
    ]);
    let (mut l, mut a, mut b) = (ok[0].clamp(0.0, 1.0), ok[1], ok[2]);
    apply_grading_oklab_inplace(
        &mut l,
        &mut a,
        &mut b,
        shadow_tone,
        highlight_tone,
        hsl_green,
        hsl_blue,
        midtone_tone,
        grading_balance,
        hsl_hue,
        hsl_sat,
        hsl_lum,
        is_skin,
    );
    oklab_to_lin_gamut([l, a, b])
}

/// Saturation and skin-sparing vibrance in OKLab with constant-hue gamut clipping.
#[inline]
pub fn apply_color_oklab(lin: [f32; 3], saturation: f32, vibrance: f32) -> [f32; 3] {
    if saturation.abs() < 1e-6 && vibrance.abs() < 1e-6 {
        return lin;
    }
    let ok = lin_to_oklab([
        lin[0].clamp(0.0, 1.0),
        lin[1].clamp(0.0, 1.0),
        lin[2].clamp(0.0, 1.0),
    ]);
    let (l, mut a, mut b) = (ok[0], ok[1], ok[2]);
    apply_sat_vib_inplace(&mut a, &mut b, saturation, vibrance, false);
    oklab_to_lin_gamut([l, a, b])
}

/// OKLCh skin-locus cast reduction (`skin_cast` in `0.0..1.0`) and skin hue control (`skin_hue` in `-1.0..1.0`).
#[inline]
pub fn apply_skin_oklch(lin: [f32; 3], skin_cast: f32, skin_hue: f32) -> [f32; 3] {
    if skin_cast.abs() < 1e-6 && skin_hue.abs() < 1e-6 {
        return lin;
    }
    let ok = lin_to_oklab([
        lin[0].clamp(0.0, 1.0),
        lin[1].clamp(0.0, 1.0),
        lin[2].clamp(0.0, 1.0),
    ]);
    let (l, mut a, mut b) = (ok[0], ok[1], ok[2]);
    apply_skin_oklch_inplace(&mut a, &mut b, skin_cast, skin_hue);
    oklab_to_lin_gamut([l, a, b])
}

/// Dedicated OKLCh Skin Fill Light (`skin_fill` in `-1.0..1.0`).
#[inline]
pub fn apply_skin_fill_oklch(lin: [f32; 3], skin_fill: f32) -> [f32; 3] {
    if skin_fill.abs() < 1e-5 {
        return lin;
    }
    let ok = lin_to_oklab([
        lin[0].clamp(0.0, 1.0),
        lin[1].clamp(0.0, 1.0),
        lin[2].clamp(0.0, 1.0),
    ]);
    let (mut l, mut a, mut b) = (ok[0], ok[1], ok[2]);
    apply_skin_fill_inplace(&mut l, &mut a, &mut b, skin_fill);
    oklab_to_lin_gamut([l, a, b])
}

/// Fused single-roundtrip OKLab chain:
/// Tone (`contrast`, `brightness`, `dehaze`, `highlights`, `shadows`, `whites`, `blacks`)
/// + Skin Fill + Skin Cast/Hue (when `is_skin`) + 8-ch OKLCh HSL + 3-Way OKLab Grading
/// + OKLab Vibrance & Saturation -> single constant-hue gamut clip back to Linear sRGB.
#[inline]
pub fn apply_oklab_chain(lin: [f32; 3], p: &Params, is_skin: bool) -> [f32; 3] {
    let has_tone = p.contrast.abs() > 1e-6
        || p.highlights.abs() > 1e-6
        || p.shadows.abs() > 1e-6
        || p.whites.abs() > 1e-6
        || p.blacks.abs() > 1e-6
        || p.brightness.abs() > 1e-6
        || p.dehaze.abs() > 1e-6;
    let has_sf = is_skin && p.skin_fill.abs() > 1e-5;
    let has_sk = is_skin && (p.skin_cast.abs() > 1e-6 || p.skin_hue.abs() > 1e-6);
    let has_hsl8 = p.hsl_hue.iter().any(|v| v.abs() > 1e-4)
        || p.hsl_sat.iter().any(|v| v.abs() > 1e-4)
        || p.hsl_lum.iter().any(|v| v.abs() > 1e-4);
    let has_grad = p.shadow_tone.abs() > 1e-5
        || p.midtone_tone.abs() > 1e-5
        || p.highlight_tone.abs() > 1e-5
        || p.hsl_green.abs() > 1e-5
        || p.hsl_blue.abs() > 1e-5
        || has_hsl8;
    let vib = p.vibrance + 0.25 * p.wide;
    let sat = p.saturation + 0.12 * p.wide;
    let has_col = sat.abs() > 1e-6 || vib.abs() > 1e-6;

    if !(has_tone || has_sf || has_sk || has_grad || has_col) {
        return lin;
    }

    let ok = lin_to_oklab([
        lin[0].clamp(0.0, 1.0),
        lin[1].clamp(0.0, 1.0),
        lin[2].clamp(0.0, 1.0),
    ]);
    let (mut l, mut a, mut b) = (ok[0].clamp(0.0, 1.0), ok[1], ok[2]);

    if has_tone {
        apply_tone_oklab_inplace(
            &mut l,
            &mut a,
            &mut b,
            p.contrast,
            p.highlights,
            p.shadows,
            p.whites,
            p.blacks,
            p.brightness,
            p.dehaze,
        );
    }
    if has_sf {
        apply_skin_fill_inplace(&mut l, &mut a, &mut b, p.skin_fill);
    }
    if has_sk {
        apply_skin_oklch_inplace(&mut a, &mut b, p.skin_cast, p.skin_hue);
    }
    if has_grad {
        apply_grading_oklab_inplace(
            &mut l,
            &mut a,
            &mut b,
            p.shadow_tone,
            p.highlight_tone,
            p.hsl_green,
            p.hsl_blue,
            p.midtone_tone,
            p.grading_balance,
            &p.hsl_hue,
            &p.hsl_sat,
            &p.hsl_lum,
            is_skin,
        );
    }
    if has_col {
        apply_sat_vib_inplace(&mut a, &mut b, sat, vib, is_skin);
    }

    oklab_to_lin_gamut([l, a, b])
}

fn percentile_sorted(sorted: &[f32], pct: f32) -> f32 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((pct.clamp(0.0, 100.0) / 100.0) * (sorted.len() - 1) as f32).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

/// Compute Individual Typology Angle `ITA° = atan2(L* - 50, b*) * 180 / pi` in CIE 1976 LAB
/// (Chardon, Cretois & Hourseau 1991) on clean facial skin.
pub fn skin_ita_deg(rgb8: &[u8], w: usize, h: usize, faces_norm: &[[f32; 4]]) -> Option<f32> {
    if faces_norm.is_empty() || w == 0 || h == 0 || rgb8.len() < w * h * 3 {
        return None;
    }
    let step = (w.max(h) / 320).max(1);
    let mut itas = Vec::new();
    for &[fx, fy, fw, fh] in faces_norm {
        let x0 = ((fx + 0.22 * fw) * w as f32).clamp(0.0, (w - 1) as f32) as usize;
        let x1 = ((fx + 0.78 * fw) * w as f32).clamp(0.0, w as f32) as usize;
        let y0 = ((fy + 0.22 * fh) * h as f32).clamp(0.0, (h - 1) as f32) as usize;
        let y1 = ((fy + 0.78 * fh) * h as f32).clamp(0.0, h as f32) as usize;
        if x1 <= x0 + 3 || y1 <= y0 + 3 {
            continue;
        }
        let mut ls = Vec::new();
        let mut pairs = Vec::new();
        let mut y = y0;
        while y < y1 {
            let mut x = x0;
            while x < x1 {
                let i = (y * w + x) * 3;
                let lab = rgb01_to_lab([
                    rgb8[i] as f32 / 255.0,
                    rgb8[i + 1] as f32 / 255.0,
                    rgb8[i + 2] as f32 / 255.0,
                ]);
                ls.push(lab[0]);
                pairs.push((lab[0], lab[2]));
                x += step;
            }
            y += step;
        }
        if ls.is_empty() {
            continue;
        }
        ls.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let p25 = percentile_sorted(&ls, 25.0);
        let mut cl_l = Vec::new();
        let mut cl_b = Vec::new();
        for &(lv, bv) in &pairs {
            if lv >= p25 {
                cl_l.push(lv);
                cl_b.push(bv);
            }
        }
        if cl_l.is_empty() {
            continue;
        }
        cl_l.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        cl_b.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let l_med = percentile_sorted(&cl_l, 50.0);
        let b_med = percentile_sorted(&cl_b, 50.0);
        itas.push((l_med - 50.0).atan2(b_med.max(1.0)).to_degrees());
    }
    if itas.is_empty() {
        return None;
    }
    itas.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    Some(percentile_sorted(&itas, 50.0))
}

/// Suggested tone parameters from Auto Ton AI v2.
#[derive(Debug, Clone, Copy, Default)]
pub struct AutoToneResult {
    pub exposure: f32,
    pub contrast: f32,
    pub highlights: f32,
    pub shadows: f32,
    pub whites: f32,
    pub blacks: f32,
    pub vibrance: f32,
    pub skin_fill: Option<f32>,
    pub mixed_light: Option<f32>,
}

/// Auto Ton AI v2 in CIELAB + OKLab perceptual space:
/// Adapts skin lightness target via Individual Typology Angle ITA° (Chardon 1991),
/// respects low-key/high-key studio lighting, protects highlight headroom (linear P99.5 < 0.98),
/// and detects backlit portraits (`skin_fill`) and split mixed lighting (`mixed_light`).
pub fn auto_tone_params(rgb8: &[u8], w: usize, h: usize, faces_norm: &[[f32; 4]]) -> AutoToneResult {
    if w == 0 || h == 0 || rgb8.len() < w * h * 3 {
        return AutoToneResult::default();
    }
    let step = (w.max(h) / 320).max(1);
    let sw = (w / step).max(1);
    let sh = (h / step).max(1);
    let sn = sw * sh;

    let mut l_ok = vec![0.0f32; sn];
    let mut a_ok = vec![0.0f32; sn];
    let mut b_ok = vec![0.0f32; sn];
    let mut c_sum = 0.0f64;
    let mut lin_max = vec![0.0f32; sn];
    let mut l_cie = vec![0.0f32; sn];
    let mut b_cie = vec![0.0f32; sn];

    for sy in 0..sh {
        let y = (sy * step).min(h - 1);
        for sx in 0..sw {
            let x = (sx * step).min(w - 1);
            let si = sy * sw + sx;
            let pi = (y * w + x) * 3;
            let srgb = [
                rgb8[pi] as f32 / 255.0,
                rgb8[pi + 1] as f32 / 255.0,
                rgb8[pi + 2] as f32 / 255.0,
            ];
            let lin = srgb_to_lin(srgb);
            lin_max[si] = lin[0].max(lin[1]).max(lin[2]);
            let ok = lin_to_oklab(lin);
            l_ok[si] = ok[0].clamp(0.0, 1.0);
            a_ok[si] = ok[1];
            b_ok[si] = ok[2];
            c_sum += ok[1].hypot(ok[2]) as f64;
            let cie = rgb01_to_lab(srgb);
            l_cie[si] = cie[0];
            b_cie[si] = cie[2];
        }
    }

    let mut l_sorted = l_ok.clone();
    l_sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let p01 = percentile_sorted(&l_sorted, 1.0);
    let p15 = percentile_sorted(&l_sorted, 15.0);
    let p50 = percentile_sorted(&l_sorted, 50.0);
    let p88 = percentile_sorted(&l_sorted, 88.0);
    let p99 = percentile_sorted(&l_sorted, 99.0);

    lin_max.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let lin_p995 = percentile_sorted(&lin_max, 99.5);

    let mut bg_excl = vec![false; sn];
    let mut face_px = 0usize;
    let mut face_vals_ok = Vec::new();
    let mut face_itas = Vec::new();
    let mut mixed_light_score = 0.0f32;

    for &[fx, fy, fw, fh] in faces_norm {
        let bx0 = ((fx - 0.05 * fw) * sw as f32).clamp(0.0, (sw - 1) as f32) as usize;
        let bx1 = ((fx + 1.05 * fw) * sw as f32).clamp(0.0, sw as f32) as usize;
        let by0 = ((fy - 0.05 * fh) * sh as f32).clamp(0.0, (sh - 1) as f32) as usize;
        let by1 = ((fy + 1.05 * fh) * sh as f32).clamp(0.0, sh as f32) as usize;
        for sy in by0..by1 {
            for sx in bx0..bx1 {
                bg_excl[sy * sw + sx] = true;
            }
        }
        let x0 = ((fx + 0.18 * fw) * sw as f32).clamp(0.0, (sw - 1) as f32) as usize;
        let x1 = ((fx + 0.82 * fw) * sw as f32).clamp(0.0, sw as f32) as usize;
        let y0 = ((fy + 0.22 * fh) * sh as f32).clamp(0.0, (sh - 1) as f32) as usize;
        let y1 = ((fy + 0.78 * fh) * sh as f32).clamp(0.0, sh as f32) as usize;
        if x1 > x0 + 4 && y1 > y0 + 2 {
            let mut p_ok = Vec::new();
            let mut p_lc = Vec::new();
            let mut p_pairs = Vec::new();
            let mut p_a = Vec::new();
            let mut p_b = Vec::new();
            let xm = (x0 + x1) / 2;
            let (mut la, mut lb, mut lc) = (0.0f32, 0.0f32, 0.0f32);
            let (mut ra, mut rb, mut rc) = (0.0f32, 0.0f32, 0.0f32);

            for sy in y0..y1 {
                for sx in x0..x1 {
                    let si = sy * sw + sx;
                    face_px += 1;
                    p_ok.push(l_ok[si]);
                    p_lc.push(l_cie[si]);
                    p_pairs.push((l_cie[si], b_cie[si]));
                    p_a.push(a_ok[si]);
                    p_b.push(b_ok[si]);
                    if sx < xm {
                        la += a_ok[si]; lb += b_ok[si]; lc += 1.0;
                    } else {
                        ra += a_ok[si]; rb += b_ok[si]; rc += 1.0;
                    }
                }
            }
            p_ok.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            face_vals_ok.push(percentile_sorted(&p_ok, 60.0));

            p_lc.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let p25 = percentile_sorted(&p_lc, 25.0);
            let mut cl_l = Vec::new();
            let mut cl_b = Vec::new();
            for &(lv, bv) in &p_pairs {
                if lv >= p25 {
                    cl_l.push(lv);
                    cl_b.push(bv);
                }
            }
            cl_l.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            cl_b.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            if !cl_l.is_empty() {
                let lm = percentile_sorted(&cl_l, 50.0);
                let bm = percentile_sorted(&cl_b, 50.0);
                face_itas.push((lm - 50.0).atan2(bm.max(1.0)).to_degrees());
            }
            p_a.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            p_b.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let d_lr = if lc > 0.0 && rc > 0.0 {
                (la / lc - ra / rc).hypot(lb / lc - rb / rc)
            } else {
                0.0
            };
            let sp_ab = (percentile_sorted(&p_a, 85.0) - percentile_sorted(&p_a, 15.0))
                .hypot(percentile_sorted(&p_b, 85.0) - percentile_sorted(&p_b, 15.0));
            if d_lr > 0.028 || sp_ab > 0.052 {
                let sc = ((d_lr - 0.022).max(sp_ab - 0.042) * 8.5).clamp(0.0, 0.90);
                mixed_light_score = mixed_light_score.max(sc);
            }
        }
    }

    let face_l_ok = if !face_vals_ok.is_empty() {
        face_vals_ok.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        Some(percentile_sorted(&face_vals_ok, 50.0))
    } else {
        None
    };
    let face_ita = if !face_itas.is_empty() {
        face_itas.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        Some(percentile_sorted(&face_itas, 50.0))
    } else {
        None
    };

    let mut bg_l: Vec<f32> = (0..sn).filter(|&i| !bg_excl[i]).map(|i| l_ok[i]).collect();
    if bg_l.len() <= 32 {
        bg_l = l_ok.clone();
    }
    bg_l.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let bg_p50 = percentile_sorted(&bg_l, 50.0);
    let bg_p88 = percentile_sorted(&bg_l, 88.0);
    let is_low_key = bg_p50 < 0.28 && bg_p88 < 0.36;
    let is_high_key = bg_p50 > 0.74;

    let ev_raw = if let Some(fl) = face_l_ok.filter(|&v| v > 0.08) {
        let mut eff_ita = face_ita.unwrap_or(25.0);
        if !is_low_key && p99 < 0.72 && bg_p88 >= fl * 0.92 {
            let l_norm = ((fl / p99.max(0.32)) * 78.0).min(92.0);
            eff_ita = eff_ita.max((l_norm - 50.0).atan2(16.0).to_degrees());
        }
        let t_ita = ((eff_ita + 35.0) / 75.0).clamp(0.0, 1.0);
        let target_skin_ok = 0.54 + 0.18 * t_ita;
        let ev_lim = if is_low_key { 0.85 } else { 1.15 };
        let ev_face = (3.0 * (target_skin_ok / fl).clamp(0.52, 1.95).log2()).clamp(-ev_lim, ev_lim);
        let target_scene_ok = if is_low_key { 0.42 } else if is_high_key { 0.68 } else { 0.58 };
        let ev_scene = (3.0 * (target_scene_ok / p50.max(0.12)).clamp(0.52, 1.95).log2()).clamp(-1.15, 1.20);
        let face_frac = ((face_px as f32 / sn.max(1) as f32) * 3.2).clamp(0.42, 0.74);
        let mut r = face_frac * ev_face + (1.0 - face_frac) * ev_scene;
        if is_low_key || eff_ita < 10.0 {
            r = r.clamp(-0.95, 0.68);
        }
        r
    } else {
        let target_mid_l = if is_low_key { 0.44 } else if is_high_key { 0.68 } else { 0.58 };
        3.0 * (target_mid_l / p50.max(0.10)).clamp(0.55, 1.85).log2()
    };

    let max_ev_hi = (0.975 / lin_p995.max(0.22)).max(0.55).log2();
    let ev_cap: f32 = if is_low_key && face_ita.map(|v| v < 10.0).unwrap_or(false) {
        0.68
    } else {
        1.30
    };
    let ev = (0.86 * ev_raw).clamp(-1.25, ev_cap.min(max_ev_hi + 0.35));

    let l_mult = 2.0_f32.powf(ev / 3.0);
    let p15_post = (p15 * l_mult).min(1.0);
    let p88_post = (p88 * l_mult).min(1.0);
    let p99_post = (p99 * l_mult).min(1.0);

    let sh_target = if is_low_key { 0.26 } else { 0.42 };
    let sh_deficit = (sh_target - p15_post).max(0.0) + (ev_raw - ev).max(0.0) * 0.22;
    let shadows = (sh_deficit * if is_low_key { 0.95 } else { 1.45 })
        .clamp(-0.10, if is_low_key { 0.25 } else { 0.65 });

    let hi_excess = (p88_post - 0.76).max(0.0) + (p99_post - 0.92).max(0.0) * 1.2;
    let highlights = (-hi_excess * 2.1).clamp(-0.75, 0.15);

    let spread = p88_post - p15_post;
    let contrast = ((0.46 - spread) * if is_low_key { 0.30 } else { 0.55 }).clamp(-0.10, 0.22);
    let whites = ((0.92 - p99_post) * if is_low_key { 0.35 } else { 0.75 }).clamp(-0.20, 0.22);
    let blacks = ((0.12 - (p01 * l_mult).min(1.0)) * 0.60).clamp(-0.22, 0.12);
    let mean_c = (c_sum / sn.max(1) as f64) as f32;
    let vibrance = ((0.085 - mean_c) * 2.0).clamp(0.0, 0.20);

    let r2 = |v: f32| (v * 100.0).round() / 100.0;
    let skin_fill = face_l_ok.and_then(|fl| {
        if !is_low_key && (bg_p88 - fl) > 0.18 && fl < 0.62 {
            let sf = ((bg_p88 - fl - 0.14) * 1.35).clamp(0.0, 0.65);
            if sf > 0.05 { Some(r2(sf)) } else { None }
        } else {
            None
        }
    });
    let mixed_light = if mixed_light_score > 0.05 {
        Some(r2(mixed_light_score))
    } else {
        None
    };

    AutoToneResult {
        exposure: r2(ev),
        contrast: r2(contrast),
        highlights: r2(highlights),
        shadows: r2(shadows),
        whites: r2(whites),
        blacks: r2(blacks),
        vibrance: r2(vibrance),
        skin_fill,
        mixed_light,
    }
}

/// Halo-free mid-tone local contrast (Clarity, `-1.0..+1.0`) via Guided Filter on CIELAB `L*`.
/// Returns a relative luminance gain map `g` (`w * h`) for linear light: `L_lin_out = L_lin * (1 + g)`.
pub fn clarity_gain(rgb8: &[u8], w: usize, h: usize, skin_mask: Option<&[f32]>, clarity: f32) -> Vec<f32> {
    let n = w * h;
    if clarity.abs() < 1e-3 || n == 0 {
        return vec![0.0f32; n];
    }
    let mut l_star = vec![0.0f32; n];
    for i in 0..n {
        let rgb = [
            rgb8[i * 3] as f32 / 255.0,
            rgb8[i * 3 + 1] as f32 / 255.0,
            rgb8[i * 3 + 2] as f32 / 255.0,
        ];
        l_star[i] = rgb01_to_lab(rgb)[0];
    }
    let r = (w.max(h) / 48).max(2);
    let base = guided_filter(&l_star, &l_star, w, h, r, 64.0);
    let mut gain = vec![0.0f32; n];
    for i in 0..n {
        let l = l_star[i];
        let d = l - base[i];
        let d_soft = 10.0 * (d / 10.0).tanh();
        let mid = (4.0 * (l / 100.0) * (1.0 - l / 100.0)).clamp(0.0, 1.0);
        let sk = skin_mask.map(|m| m[i].clamp(0.0, 1.0)).unwrap_or(0.0);
        let sw = if clarity > 0.0 { 1.0 - 0.72 * sk } else { 1.0 - 0.25 * sk };
        let dl = 0.55 * clarity * d_soft * mid * sw;
        gain[i] = (3.0 * dl / l.max(25.0)).clamp(-0.35, 0.35);
    }
    gain
}
