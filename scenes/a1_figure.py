import math
import numpy as np
import core, lib1
from core import *
from scipy import ndimage as ndi

# Glowing Vitruvian figure: white-hot silhouette, rim light, god-rays, construction geometry drawing on.
_fog = None
def _rays():
    global _fog
    if _fog is None:
        th = np.arctan2(yy - 250, xx - 700); r = np.hypot(xx - 700, yy - 250)
        ang = (th / (2 * np.pi) + .5)
        n = NOISE2[(ang * 511).astype(int) % 512, (ang * 1000).astype(int) % 1024]
        ray = np.clip((n - .35) * 2.2, 0, 1) ** 1.6
        _fog = (ray * np.exp(-r / 420)).astype(np.float32)
    return _fog

def render(u, n):
    e = ease_out(u, 2)
    k = punch(u, n, 0, .08, 4)
    s = (124 + 26 * e) * k
    cx, cy = 640 + 6 * (1 - u), 418 - 24 * u
    def fig(d): lib1.figure(d, cx, cy, s, 255, 0)
    m = mask(fig)
    # interior shading: brighter toward the rim, cool core
    dist = ndi.distance_transform_edt(m > .5).astype(np.float32)
    rim = np.exp(-dist / 5.0) * (m > .5)
    inner = (.72 + .3 * np.exp(-dist / 12.0)) * m
    body = inner[..., None] * np.array([1.0, .96, .9], np.float32) + rim[..., None] * np.array([.5, .45, .3], np.float32)
    a = np.zeros((H, W, 3), np.float32)
    # background: warm ember fog behind the figure, deep black elsewhere
    hx, hy = cx + .74 * s, cy - 2.16 * s
    a += halo(cx, cy - 1.0 * s, 560, 2.2)[..., None] * np.array([.2, .12, .06], np.float32)
    a += (_rays() * (.55 + .2 * math.sin(u * 5)))[..., None] * np.array([1.0, .72, .42], np.float32) * .5
    # Vitruvian construction: circle at navel and square, drawn on in sequence
    nav = (cx, cy - .45 * s)
    def geo(d):
        R = 2.05 * s; side = 3.3 * s
        sq = [(cx - side / 2, cy - 2.1 * s), (cx + side / 2, cy - 2.1 * s), (cx + side / 2, cy + 1.2 * s), (cx - side / 2, cy + 1.2 * s)]
        pp = sq + [sq[0]]
        t = seg(u, 0, .75) * 4; seg_i = int(t)
        for i in range(min(4, seg_i + 1)):
            f = 1 if i < seg_i else t - seg_i
            if f <= 0: continue
            a0, b0 = pp[i], pp[i + 1]
            line(d, [a0, (a0[0] + (b0[0] - a0[0]) * f, a0[1] + (b0[1] - a0[1]) * f)], (255, 190, 110), 1.3)
        ang = seg(u, .05, .9) * 2 * math.pi
        pts = [(nav[0] + R * math.cos(-math.pi / 2 + a_), nav[1] + R * math.sin(-math.pi / 2 + a_)) for a_ in np.linspace(0, ang, 120)]
        if len(pts) > 1: line(d, pts, (255, 200, 130), 1.3)
        for ang_ in np.linspace(0, math.pi * 2, 12, endpoint=False)[:int(2 + 10 * seg(u, .2, 1))]:
            line(d, [nav, (nav[0] + R * 1.05 * math.cos(ang_), nav[1] + R * 1.05 * math.sin(ang_))], (150, 100, 60), .7)
    g = vec(geo, 3, .5) * np.clip(1 - m[..., None] * 1.0, 0, 1)
    a += g * .75
    # figure and its bloom
    a += body * 1.0
    a = lib1.bloom(a, .8, (4, 14, 46), (.5, .35, .4), thr=.7)
    a = lib1.streak(a, 120, 1.0, (1, .75, .5), .18)
    # hand star
    a += halo(hx, hy, 50, 2.5)[..., None] * np.array([1, .85, .6], np.float32) * .5
    # dust motes drifting up
    a += lib1.stars("fig", 260, 0, -u * 300, .9, .5) * .9
    return a
