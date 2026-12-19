"""Helpers: raster text masks, cheap bloom / anamorphic streaks, compositing."""
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from core import *

def down(a, k):
    h, w = a.shape[:2]
    return a.reshape(h // k, k, w // k, k, *a.shape[2:]).mean((1, 3))

def up(a):
    return np.asarray(Image.fromarray(np.ascontiguousarray(a, np.float32), "F").resize((W, H), Image.BILINEAR), np.float32)

def blur(m, sig):
    k = 1 if sig < 3 else 2 if sig < 7 else 4
    if k == 1: return ndi.gaussian_filter(m, sig)
    return up(ndi.gaussian_filter(down(m, k), sig / k))

def bloom(m, sigs=(3, 9, 28), gains=(.9, .6, .5)):
    out = np.zeros_like(m)
    for s, g in zip(sigs, gains): out += blur(m, s) * g
    return out

def streak(m, sx, sy=2.0):
    s = down(m, 4)
    s = ndi.gaussian_filter1d(s, sx / 4, axis=1)
    s = ndi.gaussian_filter1d(s, max(.4, sy / 4), axis=0)
    return up(s)

def tmask(lines, ox=0, oy=0):
    """lines: [(string, fontpath, size, cx, cy, sp)] -> HxW coverage mask"""
    def f(d):
        for s, fp, sz, x, y, sp in lines:
            text(d, (x + ox, y + oy), s, fp, sz, 255, anchor="mm", sp=sp)
    return mask(f)

def addc(img, m, c, g=1.0):
    img += m[..., None] * (col(c) * g)
    return img

def noise_rows(seed, n):
    return seeded("nr", seed).random(n).astype(np.float32)
