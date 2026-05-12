#!/usr/bin/env python3
"""
Histogram-Driven Adaptive Enhancement with Highlight Protection.

Core idea:
  - Replace Otsu 3-region split with a single, smooth, data-driven tone curve.
  - Analyze the V-channel histogram to decide enhancement strength.
  - Apply an adaptive gamma lift to shadows/midtones, smoothly roll off to
    preserve highlights (sun area).
  - Work in HSV space (V only) to avoid LAB colour shifts.
  - Compensate saturation to prevent the "washed-out" look.
  - Light CLAHE as a local-contrast finishing pass.
"""

import cv2
import numpy as np
import os
import sys
from dataclasses import dataclass
from typing import Tuple


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class ImageStats:
    mean: float
    std: float
    p5: float
    p25: float
    p50: float
    p75: float
    p90: float
    p95: float
    p99: float
    strength: str       # 'strong' | 'medium' | 'light' | 'minimal'


# ---------------------------------------------------------------------------
# Histogram analysis
# ---------------------------------------------------------------------------

def analyse(v: np.ndarray) -> ImageStats:
    """Extract key statistics from the V channel (0-255 uint8)."""
    mean = float(np.mean(v))
    std  = float(np.std(v))

    p5, p25, p50, p75, p90, p95, p99 = np.percentile(
        v, [5, 25, 50, 75, 90, 95, 99])

    # Heuristic strength classification
    if mean < 60:
        strength = 'strong'
    elif mean < 100:
        strength = 'medium'
    elif mean < 150:
        strength = 'light'
    else:
        strength = 'minimal'

    return ImageStats(mean=mean, std=std,
                      p5=p5, p25=p25, p50=p50, p75=p75,
                      p90=p90, p95=p95, p99=p99,
                      strength=strength)


# ---------------------------------------------------------------------------
# Adaptive tone-curve builder
# ---------------------------------------------------------------------------

def _smoothstep(t: np.ndarray) -> np.ndarray:
    """Smoothstep polynomial: 3t^2 - 2t^3."""
    return t * t * (3.0 - 2.0 * t)


def build_tone_curve(stats: ImageStats) -> Tuple[np.ndarray, float]:
    """
    Build a 256-element LUT (uint8) and return (lut, clahe_clip_limit).

    The curve has three regimes blended smoothly:
      shadows / midtones  → gamma < 1  (lift)
      highlights          → smooth roll-off toward identity
      specular (p99+)     → identity (pass-through)
    """
    # ── gamma from mean brightness ──
    gamma_map = {
        'strong':  0.42,
        'medium':  0.55,
        'light':   0.70,
        'minimal': 0.85,
    }
    gamma = gamma_map[stats.strength]

    # ── transition points (normalised) ──
    hi_start = stats.p90 / 255.0   # start blending toward identity
    hi_end   = min(stats.p99 / 255.0 + 0.02, 1.0)  # fully preserve

    # Clamp to sane ranges
    hi_start = max(hi_start, 0.6)
    hi_end   = max(hi_end, hi_start + 0.05)

    lut = np.empty(256, dtype=np.uint8)
    for i in range(256):
        v = i / 255.0

        gamma_val = v ** gamma          # shadow/mid lift

        if v <= hi_start:
            out = gamma_val
        elif v >= hi_end:
            out = v                      # pass-through
        else:
            t = (v - hi_start) / (hi_end - hi_start)
            t_sm = _smoothstep(t)
            out = (1.0 - t_sm) * gamma_val + t_sm * v

        lut[i] = np.clip(out * 255.0, 0, 255)

    # ── CLAHE clip limit ──
    clahe_clip = {'strong': 3.0, 'medium': 2.0,
                  'light': 1.5, 'minimal': 1.0}[stats.strength]

    return lut, clahe_clip


# ---------------------------------------------------------------------------
# Main enhancement entry point
# ---------------------------------------------------------------------------

def enhance(img_bgr: np.ndarray) -> np.ndarray:
    """
    Enhance a BGR image.

    Parameters
    ----------
    img_bgr : np.ndarray   HxWx3, uint8, BGR

    Returns
    -------
    np.ndarray             HxWx3, uint8, BGR
    """
    # 1. HSV colour space — only V is modified
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    h, s, v = cv2.split(hsv)

    v_u8 = v.astype(np.uint8)

    # 2. Analyse & build curve
    stats = analyse(v_u8)
    lut, clahe_clip = build_tone_curve(stats)

    # 3. Apply global tone curve
    v_curved = cv2.LUT(v_u8, lut)

    # 4. Light local contrast via CLAHE
    clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(8, 8))
    v_clahe = clahe.apply(v_curved)

    # Blend: 80 % global + 20 % local  (keep the global tonality dominant)
    v_final = cv2.addWeighted(v_curved, 0.80, v_clahe, 0.20, 0)

    # 5. Saturation compensation
    #    When V is lifted, perceived saturation drops.
    #    Scale S by the ratio of new V to old V, clamped.
    v_ratio = v_final.astype(np.float32) / (v + 1e-6)
    v_ratio = np.clip(v_ratio, 0.5, 2.0)            # safety clamp
    s_scale = np.power(v_ratio, 0.4)                 # sqrt-ish compensation
    s_new = np.clip(s * s_scale, 0, 255)

    # 6. Merge
    result_hsv = cv2.merge([h, s_new, v_final.astype(np.float32)])
    result_bgr = cv2.cvtColor(result_hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    return result_bgr


# ---------------------------------------------------------------------------
# Utility: entropy (no-reference quality hint)
# ---------------------------------------------------------------------------

def entropy(img_bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
    hist = hist / hist.sum()
    return float(-np.sum(hist[hist > 0] * np.log2(hist[hist > 0])))


# ---------------------------------------------------------------------------
# CLI / batch runner
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    import argparse

    ap = argparse.ArgumentParser(description='Adaptive Image Enhancement v2')
    ap.add_argument('input', help='Input image or directory')
    ap.add_argument('-o', '--output', default='./output_v2',
                    help='Output directory (default: ./output_v2)')
    ap.add_argument('--ext', default='.jpg',
                    help='Output extension (default: .jpg)')
    args = ap.parse_args()

    os.makedirs(args.output, exist_ok=True)

    # Gather files
    if os.path.isdir(args.input):
        files = sorted([
            os.path.join(args.input, f)
            for f in os.listdir(args.input)
            if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))
        ])
    else:
        files = [args.input]

    print(f"{'File':<50s}  {'Ent in':>7s}  {'Ent out':>7s}  {'Delta':>7s}")
    print('-' * 76)

    for path in files:
        img = cv2.imread(path)
        if img is None:
            print(f"  [SKIP] cannot read: {path}")
            continue

        ent_in = entropy(img)
        result = enhance(img)
        ent_out = entropy(result)

        # Save
        basename = os.path.splitext(os.path.basename(path))[0]
        out_path = os.path.join(args.output, basename + '_enhanced' + args.ext)
        cv2.imwrite(out_path, result)

        delta = ent_out - ent_in
        symbol = '+' if delta > 0 else ' '
        print(f"{basename:<50s}  {ent_in:7.4f}  {ent_out:7.4f}  {symbol}{delta:6.4f}")

    print(f"\nDone. {len(files)} images saved to {args.output}/")
