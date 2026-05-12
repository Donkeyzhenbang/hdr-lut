#!/usr/bin/env python3
"""
v4: Overexposure-Aware Image Enhancement
=========================================

Environment
-----------
  Python 3.8+
  opencv-python (cv2) >= 4.5
  numpy >= 1.20

  Install:  pip install opencv-python numpy

Usage
-----
  # Single image
  python enhance_v4.py input.jpg -o output_dir/

  # Batch (all images in a directory)
  python enhance_v4.py ./hdr-pics/11.25/ -o ./output_v4/

  # Save evaluation metrics as JSON
  python enhance_v4.py ./hdr-pics/11.25/ -o ./output_v4/ --metrics metrics.json

Output
------
  Each input image produces:  <basename>_enhanced.jpg

  Console output shows per-image metrics:
    Ent Δ    — entropy change (higher = more information recovered)
    OE% Δ    — overexposure ratio change (negative = less overexposure)
    SkyGrd   — sky gradient smoothness (lower = smoother sky)
    Contrast — mean local std (higher = more texture)

Algorithm
---------
  v3 S-curve enhancement + three improvements:
    1. Sun-adaptive highlight roll-off (p99>245 → steeper curve near white)
    2. Linear shadow bottom segment (prevents quantization artifacts in V<15)
    3. Post-gamma denoise on boosted dark regions

  No spatial masks, no sky detection, no halo suppression.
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
    linear_shadow_v:   float = 12.0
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

    # shadow gamma (v3 values)
    gm = {SceneType.NIGHT: 0.38, SceneType.NIGHT_COLD: 0.38,
          SceneType.DIM_DAYLIGHT: 0.50, SceneType.BACKLIT: 0.46,
          SceneType.NORMAL: 0.80}
    s.shadow_gamma = gm[scene]

    # S-curve contrast (v3 values)
    sc = {SceneType.NIGHT: 1.5, SceneType.NIGHT_COLD: 1.5,
          SceneType.DIM_DAYLIGHT: 2.2, SceneType.BACKLIT: 2.0,
          SceneType.NORMAL: 1.4}
    s.s_curve_contrast = sc[scene]

    # denoise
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

    # white balance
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

    # linear shadow
    s.linear_shadow_v = max(s.p5 * 0.6, 8.0)

    # saturation
    if scene in (SceneType.DIM_DAYLIGHT, SceneType.BACKLIT):
        s.sat_global_boost = 1.08
    elif scene in (SceneType.NIGHT, SceneType.NIGHT_COLD):
        s.sat_global_boost = 1.15
    else:
        s.sat_global_boost = 1.00

    # detail boost
    if scene in (SceneType.NIGHT, SceneType.NIGHT_COLD):
        s.detail_boost = 0.35
    elif scene in (SceneType.DIM_DAYLIGHT, SceneType.BACKLIT):
        s.detail_boost = 0.50
    else:
        s.detail_boost = 0.45


# ===========================================================================
# Step 1: White balance
# ===========================================================================

def white_balance(img_bgr: np.ndarray, s: SceneInfo) -> np.ndarray:
    if s.wb_strength < 1e-6:
        return img_bgr

    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    v, sat = hsv[:, :, 2], hsv[:, :, 1]

    mask_gw = (v > s.p10) & (v < s.p95) & (sat > 10) & (sat < 240)
    b, g, r = cv2.split(img_bgr.astype(np.float32))
    b_m, g_m, r_m = b[mask_gw].mean(), g[mask_gw].mean(), r[mask_gw].mean()

    if b_m < 1 or g_m < 1 or r_m < 1:
        return img_bgr

    k_r = np.clip(g_m / r_m, 0.78, 1.28)
    k_b = np.clip(g_m / b_m, 0.78, 1.28)

    if s.scene in (SceneType.NIGHT, SceneType.NIGHT_COLD):
        v_bright = np.percentile(v, 99)
        mask_b = v > v_bright * 0.9
        if mask_b.sum() > 100:
            bb, gb, rb = b[mask_b].mean(), g[mask_b].mean(), r[mask_b].mean()
            k_rb = np.clip(gb / (rb + 1e-6), 0.80, 1.25)
            k_bb = np.clip(gb / (bb + 1e-6), 0.80, 1.25)
            k_r = 0.6 * k_r + 0.4 * k_rb
            k_b = 0.6 * k_b + 0.4 * k_bb

    r_new = r * (1.0 + (k_r - 1.0) * s.wb_strength)
    b_new = b * (1.0 + (k_b - 1.0) * s.wb_strength)

    return cv2.merge([
        np.clip(b_new, 0, 255).astype(np.uint8),
        g.astype(np.uint8),
        np.clip(r_new, 0, 255).astype(np.uint8),
    ])


# ===========================================================================
# Step 2: Denoising
# ===========================================================================

def _smoothstep(t):
    return t * t * (3.0 - 2.0 * t)


def denoise_pre_gamma(v_u8: np.ndarray, s: SceneInfo) -> np.ndarray:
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
# Step 3: Bilateral decomposition + sky-safe enhancement (THE CORE)
# ===========================================================================

def _smoothstep_np(t):
    """Vectorised smoothstep."""
    return np.clip(t, 0, 1) ** 2 * (3.0 - 2.0 * np.clip(t, 0, 1))


def _build_v3_lut(s: SceneInfo, has_sun: bool) -> np.ndarray:
    """Build v3-style S-curve LUT (float32 in [0,1])."""
    gamma    = s.shadow_gamma
    contrast = s.s_curve_contrast
    lin_v    = s.linear_shadow_v / 255.0
    sigma_m  = 0.18

    if has_sun:
        hi_start = max(s.p85 / 255.0, 0.72)
        hi_steep = 0.50
    else:
        hi_start = max(s.p90 / 255.0, 0.82)
        hi_steep = 0.70

    hi_end = max(s.p98 / 255.0, hi_start + 0.06)

    lut = np.empty(256, dtype=np.float32)
    for i in range(256):
        v = i / 255.0
        if v <= lin_v and lin_v > 0:
            v_lift = v * (lin_v ** gamma) / lin_v
        else:
            v_lift = v ** gamma

        vc = v_lift ** contrast
        eps = (1.0 - v_lift) ** contrast
        v_sc = vc / (vc + eps) if (vc + eps) > 1e-12 else v_lift

        d = abs(v_lift - 0.5)
        w_sc = np.exp(-d * d / (2.0 * sigma_m * sigma_m))
        v_mid = (1.0 - w_sc) * v_lift + w_sc * v_sc

        if v >= hi_start:
            t = min((v - hi_start) / (hi_end - hi_start + 1e-6), 1.0)
            w_hi = _smoothstep(t) ** hi_steep
            v_mid = (1.0 - w_hi) * v_mid + w_hi * v

        lut[i] = np.clip(v_mid, 0.0, 1.0)

    return lut


def enhance_v_channel(v_u8: np.ndarray, s: SceneInfo) -> np.ndarray:
    """
    Retinex-based enhancement for sun/backlight scenes.

    Inspired by CLIP-LIT (ICCV 2023) and classical Retinex theory:
      1. Decompose V into illumination (smooth) + reflectance (texture)
      2. Apply S-curve enhancement to illumination layer ONLY
      3. Reflectance stays mostly unchanged → no halo amplification
      4. Recombine: V_out = enhanced_illum × reflectance

    The illumination layer around the sun is already smooth (it IS the glow).
    Enhancing it cannot create edges because there are no edges to begin with.

    For non-sun scenes, falls back to direct v3 S-curve.
    """
    has_sun = (s.p99 > 245)

    if not has_sun:
        # Direct v3 curve — no Retinex needed
        lut = _build_v3_lut(s, False)
        return cv2.LUT(v_u8, (lut * 255).astype(np.uint8))

    # ── Retinex decomposition (sun scene) ──
    v_f = v_u8.astype(np.float32) / 255.0

    # Illumination: heavily smoothed bilateral — edge-preserving but
    # the sun→sky gradient is a genuine illumination gradient, not an edge.
    # Large sigmaColor=80 groups the entire sky+sun into one smooth region.
    illum_u8 = cv2.bilateralFilter(v_u8, 31, 80, 80)
    illum = illum_u8.astype(np.float32) / 255.0

    # Reflectance: texture / detail
    refl = v_f / (illum + 1e-6)
    refl = np.clip(refl, 0.3, 3.0)

    # ── Enhance illumination with v3 S-curve ──
    lut = _build_v3_lut(s, True)
    illum_enh = cv2.LUT(illum_u8, (lut * 255).astype(np.uint8)).astype(np.float32) / 255.0

    # ── Mild detail boost in reflectance (NOT in sky) ──
    # Only boost reflectance where illumination is dark (ground), not in sky
    detail_boost = 1.0 + 0.20 * (1.0 - illum)  # +20% in deep shadow, 0% in sky
    refl = np.clip(refl * detail_boost, 0.3, 3.0)

    # ── Recombine ──
    v_out = illum_enh * refl

    return np.clip(v_out * 255.0, 0, 255).astype(np.uint8)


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
# Step 5: Saturation compensation
# ===========================================================================

def saturation_compensate(h: np.ndarray, s: np.ndarray,
                          v_old: np.ndarray, v_new: np.ndarray,
                          info: SceneInfo) -> np.ndarray:
    # Overexposed regions (V > p95): freeze saturation
    oe_mask = (v_old.astype(np.float32) > info.p95).astype(np.float32)
    oe_mask = cv2.GaussianBlur(oe_mask, (7, 7), 2.0)

    v_ratio = np.clip(v_new.astype(np.float32) / (v_old.astype(np.float32) + 1e-6),
                      0.4, 2.5)

    v_center = v_old.astype(np.float32) / 255.0
    brightness_exp = 0.65 - 0.30 * np.clip(v_center / 0.6, 0.0, 1.0)

    h_f = h.astype(np.float32)
    hue_factor = np.ones_like(h_f, dtype=np.float32)
    hue_factor[(h_f < 15) | (h_f >= 165)] = 0.88
    hue_factor[(h_f >= 35) & (h_f < 85)]  = 1.05
    hue_factor[(h_f >= 95) & (h_f < 125)] = 0.85
    hue_factor[(h_f >= 135) & (h_f < 155)] = 0.85

    s_scale = np.power(v_ratio, brightness_exp) * hue_factor * info.sat_global_boost
    s_scale = np.clip(s_scale, 0.5, 2.2)
    s_scale = s_scale * (1.0 - oe_mask) + 1.0 * oe_mask

    s_new = s.astype(np.float32) * s_scale
    return np.clip(s_new, 0, 255).astype(np.uint8)


# ===========================================================================
# Main pipeline
# ===========================================================================

def enhance(img_bgr: np.ndarray) -> np.ndarray:
    info = analyse_scene(img_bgr)
    img_wb = white_balance(img_bgr, info)

    hsv = cv2.cvtColor(img_wb, cv2.COLOR_BGR2HSV).astype(np.float32)
    h, s, v_orig = cv2.split(hsv)
    v_u8 = v_orig.astype(np.uint8)

    # Denoise (pre)
    v_denoised = denoise_pre_gamma(v_u8, info)

    # v3 S-curve with sun-adaptive roll-off
    v_curved = enhance_v_channel(v_denoised, info)

    # CLAHE blend (v3's local contrast enhancement)
    v_enhanced = dynamic_clahe_blend(v_curved, info)

    # Denoise (post, on boosted regions)
    v_enhanced = denoise_post_gamma(v_enhanced, v_denoised, info)

    # Saturation
    s_new = saturation_compensate(h, s, v_u8.astype(np.float32),
                                  v_enhanced.astype(np.float32), info)

    result_hsv = cv2.merge([h.astype(np.uint8), s_new, v_enhanced])
    return cv2.cvtColor(result_hsv, cv2.COLOR_HSV2BGR)


# ===========================================================================
# Evaluation metrics
# ===========================================================================

def entropy(img_bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
    hist = hist / hist.sum()
    return float(-np.sum(hist[hist > 0] * np.log2(hist[hist > 0])))


def overexposure_ratio(v_channel: np.ndarray) -> float:
    """% of pixels at or near saturation (>250)."""
    return float((v_channel > 250).sum()) / v_channel.size * 100.0


def sky_gradient_error(v_channel: np.ndarray) -> float:
    """
    Sky smoothness metric: mean Laplacian variance in the top 50% of image.
    Lower = smoother sky gradient (better).
    """
    h, w = v_channel.shape
    sky_region = v_channel[:h//2, :]  # top half

    lap = cv2.Laplacian(sky_region.astype(np.float32), cv2.CV_32F)
    return float(np.var(lap))


def local_contrast(v_channel: np.ndarray) -> float:
    """Mean local standard deviation (9x9). Higher = more texture."""
    v_f = v_channel.astype(np.float32)
    kernel = np.ones((9, 9), np.float32) / 81.0
    local_mean = cv2.filter2D(v_f, -1, kernel)
    local_sq   = cv2.filter2D(v_f * v_f, -1, kernel)
    local_var  = np.maximum(local_sq - local_mean * local_mean, 0)
    return float(np.sqrt(local_var).mean())


def evaluate(img_bgr: np.ndarray, enhanced_bgr: np.ndarray) -> dict:
    """Compute all metrics. Returns dict."""
    v_orig = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)[:, :, 2]
    v_enh  = cv2.cvtColor(enhanced_bgr, cv2.COLOR_BGR2HSV)[:, :, 2]

    return {
        'entropy':       entropy(enhanced_bgr),
        'entropy_delta': entropy(enhanced_bgr) - entropy(img_bgr),
        'overexp_pct':   overexposure_ratio(v_enh),
        'overexp_delta': overexposure_ratio(v_enh) - overexposure_ratio(v_orig),
        'sky_gradient':  sky_gradient_error(v_enh),
        'local_contrast':local_contrast(v_enh),
    }


# ===========================================================================
# CLI
# ===========================================================================

if __name__ == '__main__':
    import argparse
    import json

    ap = argparse.ArgumentParser(
        description='v4 Overexposure-Aware Enhancement',
        epilog='Example: python enhance_v4.py ./images/ -o ./output/ --metrics m.json')
    ap.add_argument('input', help='Input image or directory')
    ap.add_argument('-o', '--output', default='./output_v4')
    ap.add_argument('--ext', default='.jpg')
    ap.add_argument('--metrics', default='', help='Save metrics JSON to path')
    args = ap.parse_args()

    os.makedirs(args.output, exist_ok=True)

    if os.path.isdir(args.input):
        files = sorted([os.path.join(args.input, f) for f in os.listdir(args.input)
                        if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))])
    else:
        files = [args.input]

    all_metrics = {}

    print(f"{'File':<50s}  {'Scene':>12s}  {'Ent Δ':>7s}  {'OE% Δ':>7s}  {'SkyGrd':>8s}  {'Contrast':>9s}")
    print('-' * 100)

    for path in files:
        img = cv2.imread(path)
        if img is None:
            continue

        result = enhance(img)
        met = evaluate(img, result)

        basename = os.path.splitext(os.path.basename(path))[0]
        out_path = os.path.join(args.output, basename + '_enhanced' + args.ext)
        cv2.imwrite(out_path, result)

        info = analyse_scene(img)
        print(f"{basename:<50s}  {info.scene.value:>12s}  "
              f"{met['entropy_delta']:+7.4f}  {met['overexp_delta']:+7.3f}  "
              f"{met['sky_gradient']:8.2f}  {met['local_contrast']:9.2f}")

        all_metrics[basename] = met

    print(f"\nDone. {len(files)} images saved to {args.output}/")

    if args.metrics:
        with open(args.metrics, 'w') as f:
            json.dump(all_metrics, f, indent=2)
        print(f"Metrics saved to {args.metrics}")
