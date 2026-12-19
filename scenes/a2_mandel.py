import math
import numpy as np
import cv2
from core import *
from scenes.a2_util import *

GW, GH = 640, 360   # compute grid, upscaled 2.5x

def _fractal(u):
    cxm, cym = -0.743643887037, 0.131825904205
    z0 = 0.016 * (0.09 ** u)                   # dive ~22x over the shot
    ang = u * 0.9 - .3
    gx = (np.arange(GW, dtype=np.float64) / GW - .5) * 2 * z0 * 16 / 9
    gy = (np.arange(GH, dtype=np.float64) / GH - .5) * 2 * z0
    X, Y = np.meshgrid(gx, gy)
    c, s = math.cos(ang), math.sin(ang)
    C = ((X * c - Y * s) + cxm) + 1j * ((X * s + Y * c) + cym)
    C = C.ravel()
    N = int(90 + 110 * u)
    C = C.astype(np.complex64)
    it = np.zeros(C.shape, np.float32); de = np.full(C.shape, 1e9, np.float32)
    idx = np.arange(C.size); Ca = C; Za = np.zeros_like(C); Da = np.zeros_like(C)
    alive = np.ones(C.size, bool)
    lb = math.log(100.0)
    for i in range(N):
        Da = 2 * Za * Da + 1
        Za = Za * Za + Ca
        m = ((Za.real ** 2 + Za.imag ** 2) > 1e4) & alive
        if m.any():
            e = idx[m]; az = np.abs(Za[m])
            it[e] = i + 1 - np.log2(np.log(az) / lb + 1e-9)
            de[e] = az * np.log(az) / np.abs(Da[m])
            alive[m] = False; Za[m] = 0; Da[m] = 0
        if i % 6 == 5:
            k = alive; idx = idx[k]; Ca = Ca[k]; Za = Za[k]; Da = Da[k]; alive = alive[k]
            if idx.size == 0: break
    inside = np.ones(C.size, bool); inside[it > 0] = False
    return it.reshape(GH, GW), de.reshape(GH, GW), inside.reshape(GH, GW), z0 / GH * 2

def render(u, n, label=True):
    it, de, inside, px = _fractal(u)
    # distance estimate in pixel units: glowing hairlines on the boundary
    dpx = de / px
    edge = np.exp(-dpx * 1.1)
    glow = np.exp(-dpx * .05)
    t = np.log1p(np.maximum(it, 0)) * 2.2 - u * 3.0
    pal = .5 + .5 * np.cos(6.283 * (t[..., None] * .25 + np.array([0.55, .62, .72], np.float32)))
    pal = pal * np.array([.5, .6, 1.0], np.float32)
    img = pal * (.14 + .5 * glow + .5 * (.5 + .5 * np.sin(it * .8)) ** 3)[..., None] + edge[..., None] * np.array([.6, .9, 1.1], np.float32) * .9 \
        + (glow ** 3)[..., None] * np.array([.35, .25, .9], np.float32) * .35
    img *= (~inside)[..., None]
    img += inside[..., None] * col(NAVY) * .6
    img = img.astype(np.float32)
    out = cv2.resize(img, (W, H), interpolation=cv2.INTER_CUBIC)
    out = np.clip(out, 0, None)
    out = bloom(out, 10, .9, .5)
    sh = shake(("mandel", int(u * n)), 5 * max(0, 1 - u * n / 3))
    out = camera(out, 1.0 + .12 * (1 - ease_out(u * 3)), sh[0], sh[1], 0)
    out = grade(out, .25)
    if label:
        out *= band(560, 700, 34, .88)
        def f(d):
            fz = 42; sub = 26
            parts = [("z", fz, 0), ("n+1", sub, 9), (" = z", fz, 0), ("n", sub, 9), ("2", sub, -14), (" + c", fz, 0)]
            wid = [text_width(t, MATH, sz) for t, sz, _ in parts]
            x = 640 - sum(wid) / 2
            for (t, sz, dy), wd in zip(parts, wid):
                text(d, (x, 632 + dy), t, MATH, sz, (240, 246, 255), anchor="lm"); x += wd
        out += vec(f, 3, .5)
    return out
