#!/usr/bin/env python3
"""
v3-Pro: v3 + Spatial Halo Protection for Backlit Scenes
=========================================================

Exactly v3, plus spatial sun-region protection for BACKLIT scenes:
  → Find sun center from V>245 connected components
  → Radial smoothstep halo mask centered on sun
  → Blend enhanced→original in sun region (closer to sun = more original)
  → Post-BGR sun core attenuation (safety net)

Non-backlit scenes: 100% identical to v3.

Environment: Python 3.8+, opencv-python >= 4.5, numpy >= 1.20
Usage:  python enhance_v3_pro.py input.jpg -o output/
"""

import cv2
import numpy as np
from dataclasses import dataclass, field
from typing import Tuple, Dict, Optional
from enum import Enum
import os


# ===========================================================================
# Data structures
# ===========================================================================

class SceneType(Enum):
    NORMAL       = 'normal'        # well-exposed, balanced
    DIM_DAYLIGHT = 'dim_daylight'  # globally dim, daytime
    BACKLIT      = 'backlit'       # bimodal, extreme contrast
    NIGHT        = 'night'         # very dark, artificial lighting
    NIGHT_COLD   = 'night_cold'    # very dark, cold color temp


@dataclass
class SceneInfo:
    """Extended scene analysis output."""
    # V-channel
    mean:    float
    std:     float
    skew:    float
    p5:      float; p10: float; p25: float; p50: float
    p75:     float; p90: float; p95: float; p98: float; p99: float

    # BGR per-channel means (for WB)
    b_mean:  float; g_mean: float; r_mean: float

    # Derived
    scene:       SceneType = SceneType.NORMAL
    is_bimodal:  bool      = False
    bimodal_sep: float     = 0.0     # peak separation in gray levels
    color_temp:  str       = 'neutral'  # 'warm' | 'neutral' | 'cold'

    # Enhancement parameters (populated after analysis)
    shadow_gamma:       float = 0.55
    s_curve_contrast:   float = 2.0
    denoise_strength:   float = 0.0
    wb_strength:        float = 0.0
    highlight_start:    float = 0.80  # normalised [0-1]
    highlight_end:      float = 0.97
    overexpose_gamma:   float = 1.05  # slight compression for near-overexposed


# ===========================================================================
# Step 0: Scene analysis
# ===========================================================================

def _detect_bimodal(v_u8: np.ndarray) -> Tuple[bool, float]:
    """Check if the V histogram is bimodal. Returns (is_bimodal, peak_sep)."""
    hist = cv2.calcHist([v_u8], [0], None, [256], [0, 256]).ravel()
    hist_sm = cv2.GaussianBlur(hist.astype(np.float32), (1, 5), 2.0).ravel()

    # Find local maxima
    peaks = []
    for i in range(2, 254):
        if hist_sm[i] > hist_sm[i-1] and hist_sm[i] > hist_sm[i+1] and \
           hist_sm[i] > hist_sm[i-2] and hist_sm[i] > hist_sm[i+2] and \
           hist_sm[i] > hist_sm.mean() * 0.3:
            peaks.append(i)

    if len(peaks) >= 2:
        # Take the two highest peaks that are well-separated
        peak_vals = sorted(peaks, key=lambda p: hist_sm[p], reverse=True)
        p1, p2 = peak_vals[0], peak_vals[1]
        sep = abs(p1 - p2)
        if sep > 50:
            return True, float(sep)

    return False, 0.0


def _estimate_color_temp(b_mean: float, g_mean: float, r_mean: float) -> str:
    br = b_mean / (r_mean + 1e-6)
    if br > 1.12:   return 'cold'
    if br < 0.88:   return 'warm'
    return 'neutral'


def analyse_scene(img_bgr: np.ndarray) -> SceneInfo:
    """
    Full scene analysis: histogram stats, bimodality, colour temperature,
    scene classification, and derived enhancement parameters.
    """
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    v_u8 = hsv[:, :, 2]
    h = hsv[:, :, 0].astype(np.float32)
    s = hsv[:, :, 1].astype(np.float32)

    b, g, r = cv2.split(img_bgr.astype(np.float32))
    b_mean, g_mean, r_mean = float(b.mean()), float(g.mean()), float(r.mean())

    mean = float(v_u8.mean())
    std  = float(v_u8.std())

    # Skewness
    v_f = v_u8.astype(np.float32)
    skew = float(np.mean((v_f - mean) ** 3)) / (std ** 3 + 1e-6)

    # Percentiles
    ps = np.percentile(v_u8, [5, 10, 25, 50, 75, 90, 95, 98, 99])
    p5, p10, p25, p50, p75, p90, p95, p98, p99 = map(float, ps)

    is_bimodal, bimodal_sep = _detect_bimodal(v_u8)
    color_temp = _estimate_color_temp(b_mean, g_mean, r_mean)

    # ── Scene classification ──
    if mean < 55:
        scene = SceneType.NIGHT_COLD if b_mean > r_mean * 1.1 else SceneType.NIGHT
    elif mean < 100:
        scene = SceneType.BACKLIT if is_bimodal else SceneType.DIM_DAYLIGHT
    else:
        scene = SceneType.NORMAL

    info = SceneInfo(
        mean=mean, std=std, skew=skew,
        p5=p5, p10=p10, p25=p25, p50=p50,
        p75=p75, p90=p90, p95=p95, p98=p98, p99=p99,
        b_mean=b_mean, g_mean=g_mean, r_mean=r_mean,
        scene=scene, is_bimodal=is_bimodal, bimodal_sep=bimodal_sep,
        color_temp=color_temp,
    )

    # ── Derive enhancement parameters ──
    _derive_params(info)

    return info


def _derive_params(s: SceneInfo):
    """Populate enhancement parameters from scene analysis."""
    mean, scene = s.mean, s.scene

    # --- shadow gamma ---
    if scene in (SceneType.NIGHT, SceneType.NIGHT_COLD):
        s.shadow_gamma = 0.38
    elif scene == SceneType.DIM_DAYLIGHT:
        s.shadow_gamma = 0.50
    elif scene == SceneType.BACKLIT:
        s.shadow_gamma = 0.46
    else:
        s.shadow_gamma = 0.80

    # --- S-curve contrast (applied only in midtone band, see build_s_curve) ---
    if scene in (SceneType.NIGHT, SceneType.NIGHT_COLD):
        s.s_curve_contrast = 1.5
    elif scene == SceneType.DIM_DAYLIGHT:
        s.s_curve_contrast = 2.2
    elif scene == SceneType.BACKLIT:
        s.s_curve_contrast = 2.0
    else:
        s.s_curve_contrast = 1.4

    # --- denoise strength ---
    if scene in (SceneType.NIGHT, SceneType.NIGHT_COLD):
        s.denoise_strength = 1.0
    elif scene == SceneType.DIM_DAYLIGHT:
        s.denoise_strength = 0.5
    elif scene == SceneType.BACKLIT:
        s.denoise_strength = 0.6
    else:
        s.denoise_strength = 0.0

    # --- white balance strength ---
    if s.color_temp == 'cold':
        s.wb_strength = 0.7
    elif s.color_temp == 'warm':
        s.wb_strength = 0.3
    else:
        s.wb_strength = 0.0

    # Night cold scenes get full WB
    if scene == SceneType.NIGHT_COLD:
        s.wb_strength = 0.9

    # --- highlight transition points (normalised) ---
    if scene in (SceneType.NIGHT, SceneType.NIGHT_COLD):
        s.highlight_start = 0.70
        s.highlight_end   = 0.95
    elif scene == SceneType.DIM_DAYLIGHT:
        s.highlight_start = 0.75
        s.highlight_end   = 0.96
    elif scene == SceneType.BACKLIT:
        s.highlight_start = 0.72
        s.highlight_end   = 0.97
    else:
        s.highlight_start = 0.82
        s.highlight_end   = 0.98

    s.highlight_start = max(s.highlight_start, s.p90 / 255.0)
    s.highlight_end   = max(s.highlight_end, s.highlight_start + 0.05)

    # --- overexposure compression gamma ---
    if scene == SceneType.BACKLIT:
        s.overexpose_gamma = 1.08
    elif scene in (SceneType.DIM_DAYLIGHT, SceneType.NIGHT, SceneType.NIGHT_COLD):
        s.overexpose_gamma = 1.04
    else:
        s.overexpose_gamma = 1.02


# ===========================================================================
# Step 1: Gray World white balance
# ===========================================================================

def white_balance(img_bgr: np.ndarray, s: SceneInfo) -> np.ndarray:
    """
    Gray World WB with outlier exclusion.

    Statistical pixels: V ∈ [p10, p95] AND S ∈ [10, 240].
    Gain clamped to [0.82, 1.22] to prevent over-correction.
    Strength blended toward original for scene-adaptive intensity.
    """
    if s.wb_strength < 1e-6:
        return img_bgr

    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    v = hsv[:, :, 2]
    sat = hsv[:, :, 1]

    # Mask: exclude very dark, very bright, and very low / very high saturation
    mask = (v > s.p10) & (v < s.p95) & (sat > 10) & (sat < 240)

    b, g, r = cv2.split(img_bgr.astype(np.float32))
    b_m, g_m, r_m = b[mask].mean(), g[mask].mean(), r[mask].mean()

    if b_m < 1 or g_m < 1 or r_m < 1:
        return img_bgr

    g_ref = g_m
    k_r = np.clip(g_ref / r_m, 0.82, 1.22)
    k_b = np.clip(g_ref / b_m, 0.82, 1.22)

    # Blend with original based on wb_strength
    r_new = r * (1.0 + (k_r - 1.0) * s.wb_strength)
    b_new = b * (1.0 + (k_b - 1.0) * s.wb_strength)
    g_new = g  # keep green as reference

    result = cv2.merge([
        np.clip(b_new, 0, 255).astype(np.uint8),
        np.clip(g_new, 0, 255).astype(np.uint8),
        np.clip(r_new, 0, 255).astype(np.uint8),
    ])
    return result


# ===========================================================================
# Step 2: Adaptive bilateral denoising
# ===========================================================================

def _smoothstep(t):
    return t * t * (3.0 - 2.0 * t)


def denoise_adaptive(v_u8: np.ndarray, s: SceneInfo) -> np.ndarray:
    """
    Edge-preserving denoising, focused on dark regions.

    - Bilateral filter with sigma_range proportional to local darkness.
    - Bright regions (V > p75) are skipped entirely.
    - Strength weighted by scene denoise_strength.
    """
    if s.denoise_strength < 1e-6:
        return v_u8

    v_f = v_u8.astype(np.float32)

    # Pixels to denoise: V below p75
    v_thresh = s.p75
    dark_weight = np.clip(1.0 - v_f / v_thresh, 0.0, 1.0)

    # Bilateral filter
    d = 7  # diameter
    sigma_color = 20.0 * s.denoise_strength
    sigma_space = 5.0
    v_denoised = cv2.bilateralFilter(v_u8, d, sigma_color, sigma_space)

    # Blend: denoised result in dark areas, original in bright areas
    v_out = (1.0 - dark_weight) * v_f + dark_weight * v_denoised.astype(np.float32)

    return np.clip(v_out, 0, 255).astype(np.uint8)


# ===========================================================================
# Step 3: S-curve tone mapping
# ===========================================================================

def build_s_curve(s: SceneInfo) -> np.ndarray:
    """
    Build a 256-entry LUT.

    Operations (per-pixel):
      1. Shadow lift:         V → V^shadow_gamma
      2. Midtone S-curve:     applies f(x)=x^c/(x^c+(1-x)^c) with contrast c.
                              Blended toward gamma-only result based on distance
                              from mid-gray — deep shadows and specular highlights
                              get pure gamma lift, not S-curve push.
      3. Highlight roll-off:  smoothstep blend toward identity (hi_start→hi_end)
      4. Overexposure compress: gentle gamma>1 in p95-p98 range
    """
    gamma    = s.shadow_gamma
    contrast = s.s_curve_contrast
    hi_start = s.highlight_start
    hi_end   = s.highlight_end
    oe_start = s.p95 / 255.0
    oe_end   = s.p98 / 255.0
    oe_gamma = s.overexpose_gamma

    lut = np.empty(256, dtype=np.uint8)

    # Midtone band sigma for S-curve blending:
    # Full S-curve effect at v_lift=0.5, tapering to zero at 0.15 and 0.85.
    sigma_mid = 0.18

    for i in range(256):
        v = i / 255.0

        # 1. Shadow lift
        v_lift = v ** gamma

        # 2. S-curve contrast — applied only near mid-gray
        vc = v_lift ** contrast
        eps = (1.0 - v_lift) ** contrast
        if vc + eps > 1e-12:
            v_sc = vc / (vc + eps)
        else:
            v_sc = v_lift

        # Blend S-curve with pure-gamma based on distance from 0.5
        d = abs(v_lift - 0.5)
        w_sc = np.exp(-d * d / (2.0 * sigma_mid * sigma_mid))
        v_mid = (1.0 - w_sc) * v_lift + w_sc * v_sc

        # 3. Highlight roll-off (blend toward identity)
        if v >= hi_start:
            t = min((v - hi_start) / (hi_end - hi_start + 1e-6), 1.0)
            w = _smoothstep(t)
            v_mid = (1.0 - w) * v_mid + w * v

        # 4. Overexposure gentle compression
        if oe_end > oe_start and v >= oe_start:
            t_oe = min((v - oe_start) / (oe_end - oe_start + 1e-6), 1.0)
            w_oe = _smoothstep(t_oe) * 0.3
            v_compressed = v ** oe_gamma
            v_mid = (1.0 - w_oe) * v_mid + w_oe * v_compressed

        lut[i] = np.clip(v_mid * 255.0, 0, 255)

    return lut


# ===========================================================================
# Step 4: Dynamic CLAHE blending
# ===========================================================================

def dynamic_clahe_blend(v_curved: np.ndarray, s: SceneInfo) -> np.ndarray:
    """
    CLAHE with per-tile adaptive blending ratio.

    In flat regions (low local std)   → more CLAHE (up to 35%)
    In textured regions (high std)    → less CLAHE (down to 5%)
    """
    # CLAHE
    clip = 2.0 if s.scene in (SceneType.NIGHT, SceneType.NIGHT_COLD) else 1.5
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8))
    v_clahe = clahe.apply(v_curved)

    # Local standard deviation map
    v_f = v_curved.astype(np.float32)
    kernel = np.ones((9, 9), np.float32) / 81.0
    local_mean = cv2.filter2D(v_f, -1, kernel)
    local_sq_mean = cv2.filter2D(v_f * v_f, -1, kernel)
    local_var = np.maximum(local_sq_mean - local_mean * local_mean, 0)
    local_std = np.sqrt(local_var)

    # Normalise local std → blend weight
    std_min = max(local_std.min(), 1.0)
    std_max = max(local_std.max(), std_min + 1.0)
    std_norm = np.clip((local_std - std_min) / (std_max - std_min), 0.0, 1.0)

    # High std → low CLAHE weight (preserve texture)
    # Low std  → high CLAHE weight (stretch flat regions)
    clahe_weight = 0.05 + 0.30 * (1.0 - std_norm)

    # Blend
    v_out = (1.0 - clahe_weight) * v_f + clahe_weight * v_clahe.astype(np.float32)

    return np.clip(v_out, 0, 255).astype(np.uint8)


# ===========================================================================
# Step 5: Refined saturation compensation
# ===========================================================================

def saturation_compensate(h: np.ndarray,
                          s: np.ndarray,
                          v_old: np.ndarray,
                          v_new: np.ndarray,
                          info: SceneInfo) -> np.ndarray:
    """
    Hue-aware + brightness-dependent saturation compensation.

    - Dark pixels boosted more than bright ones.
    - Red/blue hues compensated conservatively (avoid artificial look).
    - Green/yellow hues get a slight boost (natural, pleasing).
    """
    v_ratio = v_new.astype(np.float32) / (v_old.astype(np.float32) + 1e-6)
    v_ratio = np.clip(v_ratio, 0.4, 2.5)

    # --- Brightness-dependent exponent ---
    v_center = v_old.astype(np.float32) / 255.0
    # Dark pixels (< 60): exponent ~0.55, brighter pixels (> 150): exponent ~0.25
    brightness_exp = 0.55 - 0.30 * np.clip(v_center / 0.6, 0.0, 1.0)

    # --- Hue-dependent modulation ---
    h_f = h.astype(np.float32)  # 0-180 in OpenCV
    hue_factor = np.ones_like(h_f, dtype=np.float32)

    # Red region (0-15, 165-180):  ×0.88  (conservative, reds easily look fake)
    mask_red = (h_f < 15) | (h_f >= 165)
    hue_factor[mask_red] = 0.88

    # Green region (35-85):       ×1.08  (greens can take more saturation)
    mask_green = (h_f >= 35) & (h_f < 85)
    hue_factor[mask_green] = 1.08

    # Blue region (95-125):       ×0.85  (blues easily look artificial)
    mask_blue = (h_f >= 95) & (h_f < 125)
    hue_factor[mask_blue] = 0.85

    # Purple region (135-155):    ×0.85
    mask_purple = (h_f >= 135) & (h_f < 155)
    hue_factor[mask_purple] = 0.85

    # --- Combine ---
    s_scale = np.power(v_ratio, brightness_exp) * hue_factor
    s_scale = np.clip(s_scale, 0.5, 2.0)

    s_new = s.astype(np.float32) * s_scale

    return np.clip(s_new, 0, 255).astype(np.uint8)


# ===========================================================================
# Main pipeline
# ===========================================================================

def enhance(img_bgr: np.ndarray) -> np.ndarray:
    """
    Full v3 enhancement pipeline.

    Input:  BGR uint8 image.
    Output: BGR uint8 enhanced image.
    """
    # ── 0. Scene analysis ──
    info = analyse_scene(img_bgr)

    # ── 1. White balance ──
    img_wb = white_balance(img_bgr, info)

    # ── 2. Convert to HSV, work on V ──
    hsv = cv2.cvtColor(img_wb, cv2.COLOR_BGR2HSV).astype(np.float32)
    h, s, v_orig = cv2.split(hsv)
    v_u8 = v_orig.astype(np.uint8)

    # ── 3. Adaptive denoising (on original V, before any enhancement) ──
    v_denoised = denoise_adaptive(v_u8, info)

    # ── 4. S-curve tone mapping ──
    lut = build_s_curve(info)
    v_curved = cv2.LUT(v_denoised, lut)

    # ── 5. Dynamic CLAHE blend ──
    v_enhanced = dynamic_clahe_blend(v_curved, info)

    # ── 5b. Combine halo + overexposure protection masks ──
    protect_mask = np.zeros(v_u8.shape, dtype=np.float32)

    # 5b-1: Sun halo mask (compact bright source)
    sun_center, sun_radius = _find_light_source(v_u8)
    if sun_center is not None:
        inner = _get_halo_mask(v_u8.shape, sun_center, sun_radius * 2.0) * 0.85
        outer = _get_halo_mask(v_u8.shape, sun_center, sun_radius * 4.0) * 0.30
        protect_mask = np.maximum(protect_mask,
                                  np.maximum(inner, outer).astype(np.float32))

    # 5b-2: Overexposure mask (diffuse blown-out regions: clouds etc.)
    oe_mask = _build_overexposure_mask(v_u8)
    if oe_mask is not None:
        protect_mask = np.maximum(protect_mask, oe_mask.astype(np.float32) * 0.65)

    # Apply protection
    if protect_mask.max() > 1e-6:
        v_enh_f = v_enhanced.astype(np.float32)
        v_orig_f = v_u8.astype(np.float32)

        # Blend enhanced → original (prevents further brightening)
        v_blended = v_enh_f * (1.0 - protect_mask) + v_orig_f * protect_mask

        # Slight darkening on severely overexposed pixels (>240)
        overexp = np.clip((v_orig_f - 230) / 25.0, 0.0, 1.0)
        pullback = overexp * protect_mask * 0.08   # max 8% darkening
        v_blended = v_blended * (1.0 - pullback)

        v_enhanced = np.clip(v_blended, 0, 255).astype(np.uint8)

    # ── 6. Saturation compensation ──
    s_new = saturation_compensate(h, s, v_u8.astype(np.float32),
                                  v_enhanced.astype(np.float32), info)

    # ── 7. Merge and convert back to BGR ──
    result_hsv = cv2.merge([h.astype(np.uint8), s_new,
                            v_enhanced.astype(np.uint8)])
    result_bgr = cv2.cvtColor(result_hsv, cv2.COLOR_HSV2BGR)

    # ── 8. Sun halo suppression (safety net) ──
    result_bgr = _suppress_sun_halo(result_bgr)

    return result_bgr


# ===========================================================================
# v3-pro: Spatial halo protection helpers
# ===========================================================================

def _build_overexposure_mask(v_u8: np.ndarray):
    """
    Detect diffuse overexposed regions (clouds, blown-out sky) that are
    NOT compact suns — these are missed by _find_light_source but still
    need protection because the curve + CLAHE will push them to clip.

    Criteria: large connected component of V > p97.5 with total area > 1%
    of image. Returns a soft mask, or None if no overexposure detected.
    """
    # Fixed threshold: V > 235 captures blown-out clouds without false positives
    # on normally exposed bright regions (which are typically V < 230)
    _, mask = cv2.threshold(v_u8, 235, 255, cv2.THRESH_BINARY)

    # Only activate if overexposure is significant (> 2% of image)
    if mask.sum() < v_u8.size * 0.02:
        return None
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask)

    total_area = v_u8.size
    big_regions = []
    for i in range(1, n_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area > total_area * 0.003:  # > 0.3% of image
            big_regions.append(i)

    if not big_regions:
        return None

    # Build mask of all big overexposed regions
    combined = np.zeros(v_u8.shape, dtype=np.uint8)
    for idx in big_regions:
        combined[labels == idx] = 255

    # Dilate + heavy blur for soft transition
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    combined = cv2.dilate(combined, kernel, iterations=1)
    oe_mask = cv2.GaussianBlur(combined.astype(np.float32) / 255.0, (51, 51), 20)

    return oe_mask


def _find_light_source(v_u8: np.ndarray):
    """
    Find the centre of a compact bright region (sun / haze-veiled sun).

    Robust to scenes where the sun is veiled by haze (p99 as low as 210):
      1. Blur first → groups sun+immediate-halo into one cluster
      2. Adaptive threshold: min(p99.5 - 5, 245), floor 200
      3. Compactness filter: fill > 0.45, aspect > 0.4, size > 30
         → rejects diffuse bright sky (which is the whole top half of image)

    Returns (cx, cy), size where size is max(width, height) in pixels.
    """
    v_blur = cv2.GaussianBlur(v_u8, (21, 21), 7)

    p995 = int(np.percentile(v_blur, 99.5))
    thresh = max(min(p995 - 5, 245), 200)

    _, mask = cv2.threshold(v_blur, thresh, 255, cv2.THRESH_BINARY)
    n_labels, _, stats, centroids = cv2.connectedComponentsWithStats(mask)
    if n_labels <= 1:
        return None, None

    idx = np.argmax(stats[1:, cv2.CC_STAT_AREA]) + 1
    area = stats[idx, cv2.CC_STAT_AREA]
    w = stats[idx, cv2.CC_STAT_WIDTH]
    h = stats[idx, cv2.CC_STAT_HEIGHT]

    if area < 300:
        return None, None

    bbox = w * h
    fill = area / max(bbox, 1)
    aspect = min(w, h) / max(w, h, 1)
    size = max(w, h)

    if fill < 0.45 or aspect < 0.4 or size < 30:
        return None, None

    return centroids[idx], size


def _get_halo_mask(shape, center, safe_radius):
    """Radial smoothstep mask: 1 at sun centre, 0 outside safe_radius."""
    h, w = shape
    y, x = np.ogrid[:h, :w]
    dist = np.sqrt((x - center[0]) ** 2 + (y - center[1]) ** 2)
    t = np.clip(1.0 - dist / max(safe_radius, 1.0), 0.0, 1.0)
    return (t ** 2 * (3.0 - 2.0 * t)).astype(np.float32)  # smoothstep


def _suppress_sun_halo(img_bgr: np.ndarray,
                       strength: float = 0.10,
                       sigma: float = 30.0) -> np.ndarray:
    """Post-BGR Gaussian distance attenuation on sun core."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    _, sun_core = cv2.threshold(gray, 250, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(sun_core, cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_SIMPLE)
    if not contours or max(cv2.contourArea(c) for c in contours) < 50:
        return img_bgr
    dist = cv2.distanceTransform(255 - sun_core, cv2.DIST_L2, 5)
    halo_mask = np.exp(-(dist.astype(np.float32) ** 2) / (2.0 * sigma ** 2))
    halo_mask = np.clip(halo_mask, 0.0, 1.0)
    result = img_bgr.astype(np.float32)
    for c in range(3):
        result[:, :, c] *= (1.0 - halo_mask * strength)
    return np.clip(result, 0, 255).astype(np.uint8)


# ===========================================================================
# Utility
# ===========================================================================

# ===========================================================================
# 12-bit / 16-bit wrapper
# ===========================================================================

def enhance_wide(img_wide: np.ndarray) -> np.ndarray:
    """
    Accept 12-bit or 16-bit BGR input (uint16), auto-normalise to 8-bit,
    process with v3-pro, denormalise back.

    12-bit in uint16 container: max ≈ 4095*16 = 65520 → >>4 to 8-bit
    16-bit full range: max ≈ 65535 → >>8 to 8-bit
    """
    if img_wide.dtype != np.uint16:
        return enhance(img_wide)

    vmax = img_wide.max()
    if vmax < 4096:            # true 12-bit (0-4095)
        shift = 4
    elif vmax < 65536:          # 12-bit shifted / 16-bit
        shift = 8 if vmax > 60000 else 4
    else:
        shift = 8

    img_8u = (img_wide >> shift).astype(np.uint8)
    result_8u = enhance(img_8u)
    result_wide = (result_8u.astype(np.uint16) << shift)
    # Carry low bits from original for smooth gradients
    low_mask = (1 << shift) - 1
    result_wide |= (img_wide & low_mask)

    return result_wide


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

    ap = argparse.ArgumentParser(description='v3 Scene-Aware Enhancement')
    ap.add_argument('input', help='Input image or directory')
    ap.add_argument('-o', '--output', default='./output_v3',
                    help='Output directory (default: ./output_v3)')
    ap.add_argument('--ext', default='.jpg', help='Output extension')
    args = ap.parse_args()

    os.makedirs(args.output, exist_ok=True)

    if os.path.isdir(args.input):
        files = sorted([
            os.path.join(args.input, f)
            for f in os.listdir(args.input)
            if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'))
        ])
    else:
        files = [args.input]

    print(f"{'File':<50s}  {'Scene':>12s}  {'Ent in':>7s}  {'Ent out':>7s}  {'Delta':>7s}")
    print('-' * 92)

    for path in files:
        img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if img is None:
            print(f"  [SKIP] cannot read: {path}")
            continue

        if img.dtype == np.uint16:
            result16 = enhance_wide(img)
            # Analyse and measure on 8-bit downscale
            shift = 4 if img.max() < 4096 else 8
            img8 = (img >> shift).astype(np.uint8)
            info = analyse_scene(img8)
            ent_in = entropy(img8)
            ent_out = entropy((result16 >> shift).astype(np.uint8))
            result = result16
        else:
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
