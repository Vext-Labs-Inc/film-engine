"""helpers for act-2 scenes """
import math
import numpy as np
import cv2
from core import *

def blur(a, s):
    return cv2.GaussianBlur(a, (0, 0), s)

def bloom(a, r=8, gain=1.0, thr=0.55):
    """cheap bloom: threshold, blur at 1/4 res, upsample, add"""
    hi = np.clip(a - thr, 0, None)
    sm = cv2.resize(hi, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    g1 = cv2.resize(blur(sm, r / 4), (W, H), interpolation=cv2.INTER_LINEAR)
    g2 = cv2.resize(blur(sm, r * 3 / 4), (W, H), interpolation=cv2.INTER_LINEAR)
    return a + (g1 * .9 + g2 * 1.1) * gain

def splat(acc, x, y, rgb, w=1.0):
    """bilinear additive splat of points into acc (H,W,3). rgb (N,3) or (3,), w (N,) weights"""
    x = np.asarray(x, np.float32); y = np.asarray(y, np.float32)
    ok = (x > 0) & (x < W - 1) & (y > 0) & (y < H - 1)
    x, y = x[ok], y[ok]
    rgb = np.asarray(rgb, np.float32)
    rgb = rgb[ok] if rgb.ndim == 2 else np.broadcast_to(rgb, (len(x), 3))
    w = np.asarray(w, np.float32)
    w = w[ok] if w.ndim else np.full(len(x), float(w), np.float32)
    x0 = np.floor(x).astype(np.int64); y0 = np.floor(y).astype(np.int64)
    fx = x - x0; fy = y - y0
    idx = np.concatenate([(y0 + dy) * W + x0 + dx for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1))])
    ws = [(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy]
    flat = acc.reshape(-1, 3)
    for c in range(3):
        wt = np.concatenate([rgb[:, c] * w * q for q in ws])
        flat[:, c] += np.bincount(idx, weights=wt, minlength=H * W).astype(np.float32)
    return acc

def hstreak(px, py, length=160, thick=2.0, color=(1, 1, 1), gain=1.0):
    ax = np.exp(-np.abs(xx[0] - px) / length)
    ay = np.exp(-((yy[:, 0] - py) / thick) ** 2)
    return (np.outer(ay, ax) * gain)[..., None] * np.array(color, np.float32)

def lerp(a, b, t): return a + (b - a) * t

def band(y0, y1, soft=40, strength=.8):
    """horizontal dark band multiplier (H,W,1) for text backing"""
    m = np.clip(np.minimum(yy[:, :1] - y0, y1 - yy[:, :1]) / soft, 0, 1)
    return (1 - strength * m)[..., None] * np.ones((1, W, 1), np.float32)
