import math
import numpy as np
import core, lib1
from core import *

# Inverted flash: black ink on white paper. A tiny walker on a hard horizon while the world is tracked laterally
# (parallax posts, perspective ground stripes, motion-blurred by sub-frame accumulation).
HY = 415
def _ink(u, n, uf):
    sc = u * 2600   # world scroll in px
    def f(d):
        # ground perspective stripes (depth bands scroll at speed ~ 1/depth)
        for j in range(26):
            t = (j / 26) ** 2.0; y = HY + 8 + t * 330
            sp = .3 + 3.2 * t
            w = 2 + 6 * t
            lenp = 40 + 260 * t; gap = 50 + 330 * t
            x = -((sc * sp) % (lenp + gap)) - gap
            while x < W + 50:
                line(d, [(x, y), (x + lenp, y)], 255, w)
                x += lenp + gap
        # vertical posts at three parallax depths
        for layer, (sp, hgt, wid, sep) in enumerate(((.5, 70, 3, 230), (1.4, 150, 5, 420), (4.0, 420, 12, 880))):
            off = (sc * sp) % sep
            for i in range(-1, int(W / sep) + 3):
                x = i * sep - off + 90 * layer
                y0 = HY - hgt if layer < 2 else HY - hgt - 20
                line(d, [(x, y0), (x, HY + (0 if layer == 0 else 40 * layer))], 255, wid)
        # horizon: heavy bar
        line(d, [(-20, HY), (W + 20, HY)], 255, 6)
        line(d, [(-20, HY + 14), (W + 20, HY + 14)], 255, 1.5)
        # walker
        fx = 600 + 90 * uf
        lib1._PHASE[0] = uf * 12
        lib1.figure(d, fx, HY - 1.5 * 46, 46, 255, 3)
        # long cast shadow
        d.polygon(P([(fx - 10, HY + 4), (fx + 10, HY + 4), (fx - 340, HY + 40), (fx - 380, HY + 40)]), fill=130)
    return mask(f)

def render(u, n):
    acc = np.zeros((H, W), np.float32)
    ns = 4
    for i in range(ns):
        acc += _ink(u + (i / (ns - 1) - .5) * .5 / n, n, u)
    ink = np.clip(acc / ns * 1.15, 0, 1)
    ink = np.maximum(ink, lib1.blur(ink, 14) * .5 * 0)  # keep crisp
    # paper: warm white with soft light falloff + smudge below the horizon
    paper = 1.0 - .14 * np.clip((yy - HY) / 300, 0, 1) ** 1.5 - .08 * (RR / 800)
    sm = lib1.blur(ink, 9) * .35
    val = np.clip(paper - ink * 1.25 - sm, 0, 1.2)
    out = val[..., None] * np.array([1.0, .985, .94], np.float32)
    k = punch(u, n, 0, .05, 3)
    return core.camera(out, k, 0, 0)
