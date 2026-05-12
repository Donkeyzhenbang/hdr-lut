#!/usr/bin/env python3
"""
v4: Overexposure-Aware Enhancement
===================================

v3 → v4 changes (all inside the tone curve, no extra detection modules):
  1. Highlight roll-off starts earlier (p70 vs p80) + steeper (^0.6) → sky preserved
  2. Linear bottom segment (V < p5*0.6) → no quantization-step artifacts in deep shadows
  3. Two-pass denoise: pre-gamma strong + post-gamma light on boosted darks (night only)
  4. Night dual-reference WB: Gray World + bright-is-white blend
  5. Stronger saturation: base exponent 0.65, green ×1.15, scene global boost

Key design: overexposure suppression is BUILT INTO the curve, not a separate sky
detection module. The highlight roll-off naturally protects bright regions regardless
of where they are in the image.
"""

import cv2
import numpy as np
from dataclasses import dataclass
from typing import Tuple
from enum import Enum
import os


# ===========================================================================
# Data structures
# ===========================================================================

class SceneType(Enum):
    NORMAL       = 'normal'
    DIM_DAYLIGHT = 'dim_daylight'
    BACKLIT      = 'backlit'
    NIGHT        = 'night'
    NIGHT_COLD   = 'night_cold'


@dataclass
class SceneInfo:
    mean: float; std: float; skew: float
    p5: float; p10: float; p25: float; p50: float
    p70: float; p75: float; p85: float; p90: float
    p95: float; p98: float; p99: float
    b_mean: float; g_mean: float; r_mean: float
    scene:       SceneType = SceneType.NORMAL
    is_bimodal:  bool = False
    color_temp:  str   = 'neutral'

    # Derived params
    shadow_gamma:      float = 0.50
    s_curve_contrast:  float = 2.0
    denoise_pre:       float = 0.0
    denoise_post:      float = 0.0
    wb_strength:       float = 0.0
    hi_roll_start:     float = 0.70   # highlight roll-off start (normalised)
    hi_roll_end:       float = 0.95
    hi_roll_steep:     float = 0.7    # steepness exponent (<1 = steeper)
    oe_compress_gamma: float = 1.04
    linear_shadow_v:   float = 12.0   # V threshold for linear bottom segment
    sat_global_boost:  float = 1.0


# ===========================================================================
# Step 0: Scene analysis
# ===========================================================================

def _detect_bimodal(v_u8: np.ndarray) -> Tuple[bool, float]:
    hist = cv2.calcHist([v_u8], [0], None, [256], [0, 256]).ravel()
    hist_sm = cv2.GaussianBlur(hist.astype(np.float32), (1, 5), 2.0).ravel()
    peaks = []
    for i in range(2, 254):
        if (hist_sm[i] > hist_sm[i-1] and hist_sm[i] > hist_sm[i+1] and
            hist_sm[i] > hist_sm[i-2] and hist_sm[i] > hist_sm[i+2] and
            hist_sm[i] > hist_sm.mean() * 0.3):
            peaks.append(i)
    if len(peaks) >= 2:
        pv = sorted(peaks, key=lambda p: hist_sm[p], reverse=True)
        sep = abs(pv[0] - pv[1])
        if sep > 50:
            return True, float(sep)
    return False, 0.0


def _estimate_color_temp(b_mean, g_mean, r_mean):
    br = b_mean / (r_mean + 1e-6)
    if br > 1.12:   return 'cold'
    if br < 0.88:   return 'warm'
    return 'neutral'


def analyse_scene(img_bgr: np.ndarray) -> SceneInfo:
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    v_u8 = hsv[:, :, 2]

    b, g, r = cv2.split(img_bgr.astype(np.float32))
    b_mean, g_mean, r_mean = float(b.mean()), float(g.mean()), float(r.mean())

    mean = float(v_u8.mean())
    std  = float(v_u8.std())
    v_f  = v_u8.astype(np.float32)
    skew = float(np.mean((v_f - mean) ** 3)) / (std ** 3 + 1e-6)

    ps = np.percentile(v_u8, [5, 10, 25, 50, 70, 75, 85, 90, 95, 98, 99])
    (p5, p10, p25, p50, p70, p75, p85, p90, p95, p98, p99) = map(float, ps)

    is_bimodal, _ = _detect_bimodal(v_u8)
    color_temp = _estimate_color_temp(b_mean, g_mean, r_mean)

    if mean < 55:
        scene = SceneType.NIGHT_COLD if b_mean > r_mean * 1.1 else SceneType.NIGHT
    elif mean < 100:
        scene = SceneType.BACKLIT if is_bimodal else SceneType.DIM_DAYLIGHT
    else:
        scene = SceneType.NORMAL

    info = SceneInfo(
        mean=mean, std=std, skew=skew,
        p5=p5, p10=p10, p25=p25, p50=p50,
        p70=p70, p75=p75, p85=p85, p90=p90,
        p95=p95, p98=p98, p99=p99,
        b_mean=b_mean, g_mean=g_mean, r_mean=r_mean,
        scene=scene, is_bimodal=is_bimodal, color_temp=color_temp,
    )
    _derive_params(info)
    return info


def _derive_params(s: SceneInfo):
    scene = s.scene

    # --- shadow gamma (same as v3) ---
    gm = {SceneType.NIGHT: 0.38, SceneType.NIGHT_COLD: 0.38,
          SceneType.DIM_DAYLIGHT: 0.50, SceneType.BACKLIT: 0.46,
          SceneType.NORMAL: 0.80}
    s.shadow_gamma = gm[scene]

    # --- S-curve contrast (same as v3) ---
    sc = {SceneType.NIGHT: 1.5, SceneType.NIGHT_COLD: 1.5,
          SceneType.DIM_DAYLIGHT: 2.2, SceneType.BACKLIT: 2.0,
          SceneType.NORMAL: 1.4}
    s.s_curve_contrast = sc[scene]

    # --- two-pass denoise (night / dim only) ---
    if scene in (SceneType.NIGHT, SceneType.NIGHT_COLD):
        s.denoise_pre  = 1.0
        s.denoise_post = 0.6
    elif scene == SceneType.DIM_DAYLIGHT:
        s.denoise_pre  = 0.55
        s.denoise_post = 0.25
    elif scene == SceneType.BACKLIT:
        s.denoise_pre  = 0.6
        s.denoise_post = 0.3
    else:
        s.denoise_pre  = 0.0
        s.denoise_post = 0.0

    # --- white balance ---
    if s.color_temp == 'cold':
        s.wb_strength = 0.7
    elif s.color_temp == 'warm':
        s.wb_strength = 0.3
    else:
        s.wb_strength = 0.0
    if scene == SceneType.NIGHT_COLD:
        s.wb_strength = 0.95
    elif scene == SceneType.NIGHT:
        s.wb_strength = 0.6

    # --- highlight roll-off ---
    # Normal scenes: if no real overexposure (p90 < 220), start at p90 (v3-like).
    # If there IS overexposure risk (p90 > 220, e.g. bright sky), start earlier.
    if scene == SceneType.NORMAL:
        if s.p90 > 220:   # actual overexposure risk
            s.hi_roll_start = max(s.p85 / 255.0, 0.75)
            s.hi_roll_steep = 0.55
        else:
            s.hi_roll_start = max(s.p90 / 255.0, 0.82)  # v3-compatible
            s.hi_roll_steep = 0.7
    elif scene in (SceneType.DIM_DAYLIGHT, SceneType.BACKLIT):
        s.hi_roll_start = max(s.p70 / 255.0, 0.62)
        s.hi_roll_steep = 0.5   # aggressive sky protection
    else:
        s.hi_roll_start = max(s.p75 / 255.0, 0.68)
        s.hi_roll_steep = 0.65

    s.hi_roll_end = max(s.p98 / 255.0, s.hi_roll_start + 0.06)

    # --- overexposure compression gamma ---
    if scene == SceneType.BACKLIT:
        s.oe_compress_gamma = 1.08
    elif scene in (SceneType.DIM_DAYLIGHT, SceneType.NIGHT, SceneType.NIGHT_COLD):
        s.oe_compress_gamma = 1.04
    else:
        s.oe_compress_gamma = 1.02

    # --- linear shadow threshold ---
    s.linear_shadow_v = max(s.p5 * 0.6, 8.0)

    # --- global saturation boost ---
    if scene in (SceneType.DIM_DAYLIGHT, SceneType.BACKLIT):
        s.sat_global_boost = 1.08
    elif scene in (SceneType.NIGHT, SceneType.NIGHT_COLD):
        s.sat_global_boost = 1.15
    else:
        s.sat_global_boost = 1.00   # normal: no global boost (v4 had 1.02)


# ===========================================================================
# Step 1: White balance
# ===========================================================================

def white_balance(img_bgr: np.ndarray, s: SceneInfo) -> np.ndarray:
    if s.wb_strength < 1e-6:
        return img_bgr

    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    v, sat = hsv[:, :, 2], hsv[:, :, 1]

    # Gray World on valid pixels
    mask_gw = (v > s.p10) & (v < s.p95) & (sat > 10) & (sat < 240)
    b, g, r = cv2.split(img_bgr.astype(np.float32))
    b_m, g_m, r_m = b[mask_gw].mean(), g[mask_gw].mean(), r[mask_gw].mean()

    if b_m < 1 or g_m < 1 or r_m < 1:
        return img_bgr

    k_r = np.clip(g_m / r_m, 0.78, 1.28)
    k_b = np.clip(g_m / b_m, 0.78, 1.28)

    # Night: blend with bright-is-white reference
    if s.scene in (SceneType.NIGHT, SceneType.NIGHT_COLD):
        v_bright = np.percentile(v, 99)
        mask_b = v > v_bright * 0.9
        if mask_b.sum() > 100:
            bb, gb, rb = b[mask_b].mean(), g[mask_b].mean(), r[mask_b].mean()
            k_rb = np.clip(gb / (rb + 1e-6), 0.80, 1.25)
            k_bb = np.clip(gb / (bb + 1e-6), 0.80, 1.25)
            blend = 0.4
            k_r = (1 - blend) * k_r + blend * k_rb
            k_b = (1 - blend) * k_b + blend * k_bb

    r_new = r * (1.0 + (k_r - 1.0) * s.wb_strength)
    b_new = b * (1.0 + (k_b - 1.0) * s.wb_strength)

    return cv2.merge([
        np.clip(b_new, 0, 255).astype(np.uint8),
        g.astype(np.uint8),
        np.clip(r_new, 0, 255).astype(np.uint8),
    ])


# ===========================================================================
# Step 2: Two-pass denoising
# ===========================================================================

def _smoothstep(t):
    return t * t * (3.0 - 2.0 * t)


def denoise_pre_gamma(v_u8: np.ndarray, s: SceneInfo) -> np.ndarray:
    """Pre-gamma: bilateral on dark regions."""
    if s.denoise_pre < 1e-6:
        return v_u8

    v_f = v_u8.astype(np.float32)
    dark_weight = np.clip(1.0 - v_f / max(s.p75, 1), 0.0, 1.0)

    sigma_color = 30.0 * s.denoise_pre
    v_den = cv2.bilateralFilter(v_u8, 7, sigma_color, 5.0)

    return np.clip((1.0 - dark_weight) * v_f + dark_weight * v_den.astype(np.float32),
                   0, 255).astype(np.uint8)


def denoise_post_gamma(v_enhanced: np.ndarray, v_original: np.ndarray,
                       s: SceneInfo) -> np.ndarray:
    """Post-gamma: light bilateral on heavily boosted regions."""
    if s.denoise_post < 1e-6:
        return v_enhanced

    v_f = v_enhanced.astype(np.float32)
    boost = np.clip(v_f / (v_original.astype(np.float32) + 1e-6), 1.0, 10.0)
    weight = np.clip((boost - 1.0) * 0.4 * s.denoise_post, 0.0, 0.5)

    if weight.max() < 1e-6:
        return v_enhanced

    sigma_color = 15.0 * s.denoise_post
    v_den = cv2.bilateralFilter(v_enhanced, 5, sigma_color, 3.0)
    result = (1.0 - weight) * v_f + weight * v_den.astype(np.float32)

    return np.clip(result, 0, 255).astype(np.uint8)


# ===========================================================================
# Step 3: S-curve tone mapping (the core)
# ===========================================================================

def build_s_curve(s: SceneInfo) -> np.ndarray:
    """
    Build 256-entry LUT (float32 in [0,1]).

    Four-segment composite:
      ① Linear bottom (V < linear_shadow_v) → prevents quantization artifacts
      ② Shadow lift: V^gamma
      ③ Midtone S-curve: Gaussian-weighted around v_lift ≈ 0.5
      ④ Highlight roll-off: smoothstep toward identity, starts at p70, steep ^0.6
         + gentle overexposure compression (p95-p98)
    """
    gamma    = s.shadow_gamma
    contrast = s.s_curve_contrast
    lin_v    = s.linear_shadow_v / 255.0
    hi_start = s.hi_roll_start
    hi_end   = s.hi_roll_end
    oe_start = s.p95 / 255.0
    oe_end   = s.p98 / 255.0
    oe_gamma = s.oe_compress_gamma
    sigma_m  = 0.18

    lut = np.empty(256, dtype=np.float32)

    for i in range(256):
        v = i / 255.0

        # ① + ② Shadow lift
        if v <= lin_v and lin_v > 0:
            v_target = lin_v ** gamma
            v_lift = v * (v_target / lin_v)
        else:
            v_lift = v ** gamma

        # ③ Midtone S-curve (Gaussian-weighted)
        vc = v_lift ** contrast
        eps = (1.0 - v_lift) ** contrast
        v_sc = vc / (vc + eps) if (vc + eps) > 1e-12 else v_lift

        d = abs(v_lift - 0.5)
        w_sc = np.exp(-d * d / (2.0 * sigma_m * sigma_m))
        v_mid = (1.0 - w_sc) * v_lift + w_sc * v_sc

        # ④ Highlight roll-off (steepness scene-dependent)
        if v >= hi_start:
            t = min((v - hi_start) / (hi_end - hi_start + 1e-6), 1.0)
            w_hi = _smoothstep(t) ** s.hi_roll_steep
            v_mid = (1.0 - w_hi) * v_mid + w_hi * v

        # Overexposure compression (gentle, p95-p98)
        if oe_end > oe_start and v >= oe_start:
            t_oe = min((v - oe_start) / (oe_end - oe_start + 1e-6), 1.0)
            w_oe = _smoothstep(t_oe) * 0.35
            v_comp = v ** oe_gamma
            v_mid = (1.0 - w_oe) * v_mid + w_oe * v_comp

        lut[i] = np.clip(v_mid, 0.0, 1.0)

    return lut


# ===========================================================================
# Step 4: Dynamic CLAHE blend
# ===========================================================================

def dynamic_clahe_blend(v_curved: np.ndarray, s: SceneInfo) -> np.ndarray:
    clip = 2.5 if s.scene in (SceneType.NIGHT, SceneType.NIGHT_COLD) else 1.8
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8))
    v_clahe = clahe.apply(v_curved)

    v_f = v_curved.astype(np.float32)
    kernel = np.ones((9, 9), np.float32) / 81.0
    local_mean = cv2.filter2D(v_f, -1, kernel)
    local_sq   = cv2.filter2D(v_f * v_f, -1, kernel)
    local_var  = np.maximum(local_sq - local_mean * local_mean, 0)
    local_std  = np.sqrt(local_var)

    std_min = max(local_std.min(), 1.0)
    std_max = max(local_std.max(), std_min + 1.0)
    std_norm = np.clip((local_std - std_min) / (std_max - std_min), 0.0, 1.0)

    clahe_weight = 0.05 + 0.35 * (1.0 - std_norm)
    v_out = (1.0 - clahe_weight) * v_f + clahe_weight * v_clahe.astype(np.float32)

    return np.clip(v_out, 0, 255).astype(np.uint8)


# ===========================================================================
# Step 5: Sun halo suppression
# ===========================================================================

def suppress_sun_halo(v_enhanced: np.ndarray,
                      v_original: np.ndarray,
                      s: SceneInfo) -> np.ndarray:
    """
    Detect sun core + surrounding halo.

    Uses EXPONENTIAL falloff (not linear) to eliminate hard ring artifacts.
    Weight is a product of spatial proximity AND V-based brightness,
    so the halo naturally follows the image gradient rather than a fixed circle.

    Only activates for daytime scenes with actual near-saturated pixels.
    """
    if s.scene in (SceneType.NIGHT, SceneType.NIGHT_COLD):
        return v_enhanced

    sun_thresh = max(s.p99, 240)
    sun_core = (v_original > sun_thresh).astype(np.uint8)

    if sun_core.sum() < 50:
        return v_enhanced

    # --- Spatial weight: exponential falloff (no hard edge) ---
    dist = cv2.distanceTransform(1 - sun_core, cv2.DIST_L2, 3)
    spatial_w = np.exp(-dist / 80.0)   # smooth, never hits 0 abruptly
    spatial_w[sun_core > 0] = 0.0      # skip sun core itself

    # --- V-based weight: how close is this pixel to overexposure? ---
    v_orig_f = v_original.astype(np.float32)
    v_w = np.clip((v_orig_f - s.p95) / (sun_thresh - s.p95 + 1e-6), 0.0, 1.0)

    # Combined halo weight
    halo_raw = spatial_w * v_w

    if halo_raw.max() < 1e-6:
        return v_enhanced

    # Large-radius blur to eliminate any remaining edge
    halo_weight = cv2.GaussianBlur(halo_raw.astype(np.float32), (51, 51), 20.0)

    # ---- 1. Gentle brightness reduction ----
    darken_amount = 0.05 * halo_weight
    v_darkened = v_enhanced.astype(np.float32) * (1.0 - darken_amount)

    # ---- 2. Light local contrast boost ----
    v_blur = cv2.GaussianBlur(v_darkened, (0, 0), 3.0)
    detail = v_darkened - v_blur
    sharpen_amount = 0.25 * halo_weight
    v_sharpened = v_darkened + detail * sharpen_amount

    v_out = (1.0 - halo_weight) * v_enhanced.astype(np.float32) + halo_weight * v_sharpened

    return np.clip(v_out, 0, 255).astype(np.uint8)


# ===========================================================================
# Step 6: Saturation compensation
# ===========================================================================

def saturation_compensate(h: np.ndarray, s: np.ndarray,
                          v_old: np.ndarray, v_new: np.ndarray,
                          info: SceneInfo) -> np.ndarray:
    v_ratio = np.clip(v_new.astype(np.float32) / (v_old.astype(np.float32) + 1e-6),
                      0.4, 2.5)

    v_center = v_old.astype(np.float32) / 255.0
    brightness_exp = 0.65 - 0.30 * np.clip(v_center / 0.6, 0.0, 1.0)

    # Hue-dependent modulation
    h_f = h.astype(np.float32)
    hue_factor = np.ones_like(h_f, dtype=np.float32)
    hue_factor[(h_f < 15) | (h_f >= 165)] = 0.88          # red
    hue_factor[(h_f >= 35) & (h_f < 85)]  = 1.05          # green (v4 had 1.15, too warm)
    hue_factor[(h_f >= 95) & (h_f < 125)] = 0.85          # blue
    hue_factor[(h_f >= 135) & (h_f < 155)] = 0.85         # purple

    s_scale = np.power(v_ratio, brightness_exp) * hue_factor * info.sat_global_boost
    s_scale = np.clip(s_scale, 0.5, 2.2)

    s_new = s.astype(np.float32) * s_scale
    return np.clip(s_new, 0, 255).astype(np.uint8)


# ===========================================================================
# Main pipeline
# ===========================================================================

def enhance(img_bgr: np.ndarray) -> np.ndarray:
    # 0. Scene analysis
    info = analyse_scene(img_bgr)

    # 1. White balance
    img_wb = white_balance(img_bgr, info)

    # 2. HSV
    hsv = cv2.cvtColor(img_wb, cv2.COLOR_BGR2HSV).astype(np.float32)
    h, s, v_orig = cv2.split(hsv)
    v_u8 = v_orig.astype(np.uint8)

    # 3a. Pre-gamma denoise
    v_denoised = denoise_pre_gamma(v_u8, info)

    # 3b. S-curve (no sky detection — roll-off is in the curve itself)
    lut = build_s_curve(info)
    v_curved = cv2.LUT(v_denoised, (lut * 255).astype(np.uint8))

    # 3c. Post-gamma denoise
    v_denoised2 = denoise_post_gamma(v_curved, v_denoised, info)

    # 4. Dynamic CLAHE
    v_enhanced = dynamic_clahe_blend(v_denoised2, info)

    # 5. Sun halo suppression
    v_enhanced = suppress_sun_halo(v_enhanced, v_u8, info)

    # 6. Saturation
    s_new = saturation_compensate(h, s, v_u8.astype(np.float32),
                                  v_enhanced.astype(np.float32), info)

    # 7. Merge
    result_hsv = cv2.merge([h.astype(np.uint8), s_new,
                            v_enhanced.astype(np.uint8)])
    return cv2.cvtColor(result_hsv, cv2.COLOR_HSV2BGR)


# ===========================================================================
# Utility
# ===========================================================================

def entropy(img_bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
    hist = hist / hist.sum()
    return float(-np.sum(hist[hist > 0] * np.log2(hist[hist > 0])))


# ===========================================================================
# CLI
# ===========================================================================

if __name__ == '__main__':
    import argparse

    ap = argparse.ArgumentParser(description='v4 Overexposure-Aware Enhancement')
    ap.add_argument('input', help='Input image or directory')
    ap.add_argument('-o', '--output', default='./output_v4')
    ap.add_argument('--ext', default='.jpg')
    args = ap.parse_args()

    os.makedirs(args.output, exist_ok=True)

    if os.path.isdir(args.input):
        files = sorted([os.path.join(args.input, f) for f in os.listdir(args.input)
                        if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))])
    else:
        files = [args.input]

    print(f"{'File':<50s}  {'Scene':>12s}  {'Ent in':>7s}  {'Ent out':>7s}  {'Delta':>7s}")
    print('-' * 92)

    for path in files:
        img = cv2.imread(path)
        if img is None:
            print(f"  [SKIP] cannot read: {path}")
            continue

        info = analyse_scene(img)
        ent_in = entropy(img)
        result = enhance(img)
        ent_out = entropy(result)

        basename = os.path.splitext(os.path.basename(path))[0]
        out_path = os.path.join(args.output, basename + '_enhanced' + args.ext)
        cv2.imwrite(out_path, result)

        delta = ent_out - ent_in
        symbol = '+' if delta > 0 else ' '
        print(f"{basename:<50s}  {info.scene.value:>12s}  {ent_in:7.4f}  {ent_out:7.4f}  {symbol}{delta:6.4f}")

    print(f"\nDone. {len(files)} images saved to {args.output}/")
