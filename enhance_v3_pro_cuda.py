from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from functools import lru_cache
import ctypes as ct
import os
import math
from threading import local
import cv2
import numpy as np
import enhance_v3_pro_fast as cpu

lib = ct.CDLL(str(Path(__file__).with_name("liblut_accel.so")))
ptr = ct.c_void_p
lib.setup.argtypes = [ptr, ptr]
lib.calc_std.argtypes = [ptr, ptr, ct.c_int, ct.c_int, ct.c_int]
lib.compose.argtypes = [ptr] * 4 + [ct.c_int] * 2 + [ct.c_double] * 3
lib.adaptive.argtypes = [ptr] * 3 + [ct.c_int] * 2 + [ptr] * 3 + [ct.c_int] * 2
lib.dilate31.argtypes = [ptr, ptr, ct.c_int, ct.c_int, ptr]
lib.attenuate.argtypes = [ptr, ct.c_size_t, ptr, ct.c_int, ct.c_int, ptr, ptr]
lib.attenuate.restype = None
lib.denoise7.argtypes = [ptr, ptr, ct.c_int, ct.c_int, ptr, ct.c_float, ct.c_int]
radius = (
    (cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)).sum(axis=1) - 1) // 2
).astype(np.uint8)
state = local()
pool = ThreadPoolExecutor(2)


def check(code):
    if code:
        raise RuntimeError("CUDA error %d" % code)


def cuda_std(v, mode):
    h, w = v.shape
    out = np.empty((h, w), np.float32)
    check(lib.calc_std(v.ctypes.data, out.ctypes.data, w, h, mode))
    return out


def enhance(img):
    if not getattr(state, "ready", False):
        check(lib.setup(*(t.ctypes.data for t in cpu._saturation_tables())))
        state.ready = True
    info = cpu.analyse_scene(img, diagnostics=False)
    hsv = cv2.cvtColor(cpu.white_balance(img, info), cv2.COLOR_BGR2HSV)
    v = cv2.extractChannel(hsv, 2)
    source = pool.submit(cpu._find_light_source, v)
    diffuse = pool.submit(diffuse_mask, v)
    curved = cv2.LUT(denoise(v, info), tone_curve(info))
    enhanced = adaptive_blend(curved, info)
    center, r = source.result()
    oe = diffuse.result()
    out = np.empty_like(hsv)
    x, y = center if center is not None else (0, 0)
    h, w = v.shape
    check(
        lib.compose(
            hsv.ctypes.data,
            enhanced.ctypes.data,
            oe.ctypes.data if oe is not None else None,
            out.ctypes.data,
            w,
            h,
            x,
            y,
            r if center is not None else -1,
        )
    )
    return post_halo(cv2.cvtColor(out, cv2.COLOR_HSV2BGR))


def diffuse_mask(v):
    mask = cv2.threshold(v, 235, 255, cv2.THRESH_BINARY)[1]
    if cv2.countNonZero(mask) * 255 < v.size * 0.02:
        return None
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    keep = stats[:, cv2.CC_STAT_AREA] > v.size * 0.003
    keep[0] = False
    ids = np.flatnonzero(keep)
    if not len(ids):
        return None
    h, w = v.shape
    # A 31x31 dilation and 51x51 Gaussian only reach 40 rows beyond the mask.
    y0 = max(0, int(stats[ids, cv2.CC_STAT_TOP].min()) - 41)
    y1 = min(
        h,
        int((stats[ids, cv2.CC_STAT_TOP] + stats[ids, cv2.CC_STAT_HEIGHT]).max()) + 41,
    )
    src = (keep.astype(np.uint8) * 255)[labels[y0:y1]]
    dil = np.empty_like(src)
    check(
        lib.dilate31(src.ctypes.data, dil.ctypes.data, w, y1 - y0, radius.ctypes.data)
    )
    out = np.zeros(v.shape, np.float32)
    out[y0:y1] = cv2.GaussianBlur(dil.astype(np.float32) / 255.0, (51, 51), 20)
    return out


def post_halo(bgr):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    core = cv2.threshold(gray, 250, 255, cv2.THRESH_BINARY)[1]
    contours, _ = cv2.findContours(core, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not any(cv2.contourArea(c) >= 50 for c in contours):
        return bgr
    # 200 rows of padding: 0.1*exp(-200^2/1800) is below half an ulp at 1.
    x, y, w, h = cv2.boundingRect(core)
    sy = slice(max(0, y - 200), min(bgr.shape[0], y + h + 200))
    sx = slice(max(0, x - 200), min(bgr.shape[1], x + w + 200))
    dist = cv2.distanceTransform(255 - core[sy, sx], cv2.DIST_L2, 5)
    values, cuts = attenuation_table()
    roi = bgr[sy, sx]
    lib.attenuate(
        roi.ctypes.data,
        roi.strides[0],
        dist.ctypes.data,
        roi.shape[1],
        roi.shape[0],
        values.ctypes.data,
        cuts.ctypes.data,
    )
    return bgr


@lru_cache(maxsize=8)
def bilateral_weights(strength):
    scale = -0.5 / ((20.0 * strength) ** 2)
    cw = np.array([math.exp(i * i * scale) for i in range(256)], np.float32)
    sw = np.array(
        [math.exp(math.sqrt(i) ** 2 * (-0.5 / 25.0)) for i in range(10)], np.float32
    )
    return sw[:, None] * cw


def denoise(v, info):
    if info.denoise_strength < 1e-6:
        return v
    h, w = v.shape
    if w % 4 or info.p75 <= 0:
        return cpu.denoise_adaptive(v, info)
    out = np.empty_like(v)
    check(
        lib.denoise7(
            v.ctypes.data,
            out.ctypes.data,
            w,
            h,
            bilateral_weights(info.denoise_strength).ctypes.data,
            info.p75,
            0,
        )
    )
    return out


@lru_cache(maxsize=16)
def tone_base(gamma, contrast, start, end, oe):
    x = np.arange(256, dtype=np.float64) / 255.0
    mid = np.empty_like(x)
    comp = np.empty_like(x)
    for i in range(256):
        v = i / 255.0
        a = v**gamma
        p = a**contrast
        q = (1.0 - a) ** contrast
        sc = p / (p + q) if p + q > 1e-12 else a
        d = abs(a - 0.5)
        weight = np.exp(-d * d / (2.0 * 0.18 * 0.18))
        b = (1.0 - weight) * a + weight * sc
        if v >= start:
            t = min((v - start) / (end - start + 1e-6), 1.0)
            weight = cpu._smoothstep(t)
            b = (1.0 - weight) * b + weight * v
        mid[i] = b
        comp[i] = v**oe
    return x, mid, comp


def tone_curve(info):
    x, mid, comp = tone_base(
        info.shadow_gamma,
        info.s_curve_contrast,
        info.highlight_start,
        info.highlight_end,
        info.overexpose_gamma,
    )
    lo, hi = info.p95 / 255.0, info.p98 / 255.0
    if hi > lo:
        first = np.searchsorted(x, lo)
        t = np.minimum((x[first:] - lo) / (hi - lo + 1e-6), 1.0)
        weight = cpu._smoothstep(t) * 0.3
        mid = mid.copy()
        mid[first:] = (1.0 - weight) * mid[first:] + weight * comp[first:]
    return np.clip(mid * 255.0, 0, 255).astype(np.uint8)


@lru_cache(maxsize=1)
def attenuation_table():
    colors = np.arange(256, dtype=np.float32)[:, None]

    def evaluate(d):
        return (colors * (1.0 - np.exp(-(d * d) / 1800.0) * 0.10)).astype(np.uint8)

    d = (np.arange(401, dtype=np.float32) * 0.5)[None, :]
    v = evaluate(d)
    values = np.ascontiguousarray(v[:, :-1])
    changes = v[:, 1:].astype(int) - values
    if changes.min() < 0 or changes.max() > 1:
        raise RuntimeError("non-unit attenuation transition")
    lo = np.broadcast_to(d[:, :-1].view(np.uint32), values.shape).copy()
    hi = np.broadcast_to(d[:, 1:].view(np.uint32), values.shape).copy()
    for _ in range(31):
        mid = lo + (hi - lo) // 2
        right = evaluate(mid.view(np.float32)) > values
        hi = np.where(right, mid, hi)
        lo = np.where(right, lo, mid)
    cuts = np.where(changes, hi.view(np.float32), np.float32(np.inf))
    return values, np.ascontiguousarray(cuts)


def adaptive_blend(curved, info):
    if os.environ.get("LUT_EXACT_CPU_STATS") == "1":
        return cpu.dynamic_clahe_blend(curved, info)
    clip = 2.0 if info.scene in (cpu.SceneType.NIGHT, cpu.SceneType.NIGHT_COLD) else 1.5
    c = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8)).apply(curved)
    out = np.empty_like(curved)
    h, w = curved.shape
    ker = dft_kernel(h, w)
    bh, bw = min(h, ker.shape[0] - 8), min(w, ker.shape[1] - 8)
    nx = (w + bw - 1) // bw
    flags = np.zeros(1 + nx * ((h + bh - 1) // bh), np.int32)
    args = (curved.ctypes.data, c.ctypes.data, out.ctypes.data, w, h, flags.ctypes.data)
    check(lib.adaptive(*args, None, None, bw, bh))
    state.calls = getattr(state, "calls", 0) + 1
    if flags[0]:
        state.fallback = getattr(state, "fallback", 0) + 1
        pad = cv2.copyMakeBorder(curved, 4, 4, 4, 4, cv2.BORDER_REFLECT_101)
        planes = [None, None]
        for _ in range(4):
            for pi, bit in enumerate((1, 2)):
                if not flags[0] & bit:
                    continue
                if planes[pi] is None:
                    planes[pi] = np.full((h, w), np.nan, np.float32)
                for tile in np.flatnonzero(flags[1:] & bit):
                    y, x = divmod(int(tile), nx)
                    y *= bh
                    x *= bw
                    hh, ww = min(bh, h - y), min(bw, w - x)
                    z = np.zeros_like(ker)
                    block = z[: hh + 8, : ww + 8]
                    block[:] = pad[y : y + hh + 8, x : x + ww + 8]
                    if pi:
                        block *= block
                    cv2.dft(z, z, nonzeroRows=hh + 8)
                    cv2.mulSpectrums(z, ker, 0, z, True)
                    cv2.dft(z, z, flags=cv2.DFT_INVERSE | cv2.DFT_SCALE, nonzeroRows=hh)
                    planes[pi][y : y + hh, x : x + ww] = z[:hh, :ww]
            check(
                lib.adaptive(
                    *args,
                    *(p.ctypes.data if p is not None else None for p in planes),
                    bw,
                    bh,
                )
            )
            if not flags[0]:
                break
        if flags[0]:
            return cpu.dynamic_clahe_blend(curved, info)
    return out


@lru_cache(maxsize=12)
def dft_kernel(h, w):
    ker = np.zeros(
        (
            cv2.getOptimalDFTSize(min(h, 248) + 8),
            cv2.getOptimalDFTSize(min(w, 248) + 8),
        ),
        np.float64,
    )
    ker[:9, :9] = np.float32(1 / 81)
    return cv2.dft(ker, ker, nonzeroRows=9)
