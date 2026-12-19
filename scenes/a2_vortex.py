import math
import numpy as np
import cv2
from PIL import Image, ImageDraw
from core import *
import lib1
from scenes.a2_util import *

_G = None
def _geo():
    global _G
    if _G is None:
        x = xx - cx0; y = yy - cy0
        _G = (np.log(np.hypot(x, y) + 1.0).astype(np.float32), np.arctan2(y, x).astype(np.float32), np.hypot(x, y))
    return _G

def _layer(s, th, arms, pitch, rot, seed, sharp, tex_s):
    ph = arms * th + pitch * s - rot
    a = .5 + .5 * np.sin(ph)
    ti = ((th / (2 * np.pi)) % 1 * 1023).astype(np.int32)
    si = ((s * tex_s) % 511).astype(np.int32)
    nz = NOISE2[si, ti]
    nz2 = NOISE[(si * 2 + seed) % 512, (ti * 2) % 1024]
    return (a ** sharp) * (.35 + 1.2 * nz) * (.5 + nz2)

def _figure_layer(u, n, px, py, size, rot):
    sc = 2
    side = 360
    im = Image.new("L", (side * sc, side * sc), 0); dd = ImageDraw.Draw(im)
    # draw with lib1.figure on an RGB canvas in white, then rotate
    big = Image.new("RGB", (side * sc, side * sc), (0, 0, 0)); d2 = ImageDraw.Draw(big)
    import core as _c
    # lib1.figure uses core.S scaling and 1x coords
    lib1.figure(d2, side / 2 * 1.0 * (sc / _c.S), side / 2 * (sc / _c.S), size * (sc / _c.S), (255, 255, 255), 1)
    m = big.convert("L").rotate(math.degrees(rot), resample=Image.BICUBIC).reduce(sc)
    m = np.asarray(m, np.float32) / 255
    out = np.zeros((H, W), np.float32)
    x0 = int(px - side / 2); y0 = int(py - side / 2)
    xa, ya = max(0, x0), max(0, y0); xb, yb = min(W, x0 + side), min(H, y0 + side)
    if xb > xa and yb > ya: out[ya:yb, xa:xb] = m[ya - y0:yb - y0, xa - x0:xb - x0]
    return out

def render(u, n, label=True):
    s, th, r = _geo()
    zoom = u * 1.6                      # log-zoom inward
    rot0 = u * 3.2 + .0
    s2 = s + zoom
    # three depth layers, different speeds / arm counts
    L1 = _layer(s2 * 1.0, th, 3, -2.6, rot0 * 1.0, 0, 5, 60)
    L2 = _layer(s2 * 1.35 + .4, th, 5, -3.4, rot0 * 1.7 + 1.0, 100, 7, 90)
    L3 = _layer(s2 * 1.9 + .9, th, 7, -5.0, rot0 * 2.6 + 2.0, 200, 9, 140)
    L4 = _layer(s2 * 1.15, th, 21, -17.0, rot0 * 1.3 + .5, 300, 16, 200) * (.25 + 1.4 * L1 ** .5)
    L5 = _layer(s2 * 1.6 + .2, th, 33, -26.0, rot0 * 2.1, 400, 22, 260) * (.2 + L2 ** .5)
    fog = np.clip(r / 130, 0, 1) ** 1.2
    c1 = np.array([.55, .38, 1.0], np.float32); c2 = np.array([.25, .75, 1.0], np.float32); c3 = np.array([.95, 1.0, 1.0], np.float32)
    out = (L1[..., None] * c1 * .75 + L2[..., None] * c2 * .8 + L3[..., None] * c3 * .55 + L4[..., None] * c3 * 1.1 + L5[..., None] * c2 * 1.1) * fog[..., None]
    # accretion brightening toward the centre
    core_g = (np.exp(-r / 70) * .8 + np.exp(-r / 220) * .25)[..., None] * np.array([.7, .8, 1.1], np.float32)
    out = out * (.5 + .8 * np.exp(-r / 160)[..., None]) + core_g * np.clip(r / 40 - .3, 0, 1)[..., None]
    out += (NOISE[:H, :W] if False else 0)
    # dark event disc + photon ring
    disc = np.clip((r - 34) / 10, 0, 1)
    out *= disc[..., None]
    ring = np.exp(-((r - 38) / 3.5) ** 2)[..., None] * np.array([1.2, 1.3, 1.5], np.float32)
    out += ring
    # swirled stars with motion trails
    rg = seeded("vortex-st"); N = 1400
    a0 = rg.random(N) * 6.283; r0 = rg.random(N) ** .7; sp = .6 + rg.random(N) * .8
    acc = np.zeros((H, W, 3), np.float32)
    for k in range(4):
        uu = u - k * .012
        rr = ((r0 - uu * .9 * sp) % 1) ** 1.6 * 760 + 40
        aa = a0 + (1.0 / (rr / 120 + .15)) * (uu * 4.5 + 1.0) * .6
        splat(acc, cx0 + rr * np.cos(aa), cy0 + rr * np.sin(aa) * 1.0, np.array([.8, .9, 1.0], np.float32), (1 - k * .22) * 2.6)
    out += acc
    # falling figure: spirals inward, tumbling, shrinking
    fu = ease_in(u, 1.4)
    fr = lerp(300, 70, fu); fa = -2.2 + fu * 5.5 - rot0 * 0
    fa = 2.3 - u * 4.2
    fx = cx0 + fr * math.cos(fa); fy = cy0 + fr * math.sin(fa) * .8
    fs = lerp(48, 18, fu)
    fm = _figure_layer(u, n, fx, fy, fs, 2.0 + u * 6.0)
    dark = blur(fm, 9)
    out = out * (1 - np.clip(dark * 2.2, 0, .85))[..., None]
    out += fm[..., None] * np.array([1, 1, 1.05], np.float32) * 1.15 + blur(fm, 5)[..., None] * np.array([.4, .7, 1.2], np.float32) * 1.2
    out = bloom(out, 12, .8, .7)
    # camera punch + roll via affine
    out = camera(out, 1.0 + .22 * (1 - ease_out(u * 2.5)) , 0, 0, (1 - ease_out(u * 1.6)) * .10)
    out = grade(out, .3 + .15 * u)
    if label:
        out *= band(585, 690, 28, .7)
        def f(d):
            w0 = text_width("r = a·e", MATH, 40); x0 = 640 - (w0 + 40) / 2
            text(d, (x0, 636), "r = a·e", MATH, 40, (240, 245, 255), anchor="lm")
            text(d, (x0 + w0 + 2, 618), "bθ", MATH, 26, (240, 245, 255), anchor="lm")
        out += vec(f, 3, .5)
    return out
