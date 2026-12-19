import math
import numpy as np
from PIL import Image, ImageDraw
import core, lib1
from core import *

# Sunflower phyllotaxis: 3400 shaded seeds on a domed head (137.508 deg), slow rotation, push-in toward the pole,
# golden spiral and Fibonacci squares drawing on over it.
_N = 3400
_K = np.arange(1, _N + 1)
_C = 10.4
_GA = math.pi * (3 - math.sqrt(5))
def _seeds(eye, rot, z, sh):
    r = _C * np.sqrt(_K); a = _K * _GA + rot
    R = r.max()
    # dome bulge: seeds near the centre sit higher (closer to camera): scale them out a little
    dome = 1 - (r / R) ** 2
    pr = r * (1 + .18 * dome * 0 + .0) * z
    x = eye[0] + pr * np.cos(a) * 1.0 + sh[0]; y = eye[1] + pr * np.sin(a) * .93 + sh[1]
    rad = (.84 * _C * z) * (.78 + .32 * dome + .0)
    return x, y, rad, dome

def _head(u, n, eye, z, rot, sh):
    x, y, rad, dome = _seeds(eye, rot, z, sh)
    im = Image.new("RGB", (W * 2, H * 2), (3, 14, 12)); d = ImageDraw.Draw(im)
    ok = (x > -40) & (x < W + 40) & (y > -40) & (y < H + 40)
    for i in np.nonzero(ok)[0][::-1]:
        k = _K[i]; f = k / _N; dm = dome[i]
        par = (k % 21) / 21.0; par2 = (k % 34) / 34.0
        # colour: deep teal/green centre -> gold/ember toward the rim, parastichy banding
        warm = clamp((f - .02) * 3.2)
        b = (1 - warm) * np.array([22, 96, 70]) + warm * np.array([214, 142, 38])
        b = b * (.68 + .32 * math.sin(par * 6.283 * 1) * .5 + .16 * (par2 > .5))
        light = .55 + .55 * dm
        bx, by, r_ = x[i] * 2, y[i] * 2, rad[i] * 2
        d.ellipse([bx - r_, by - r_, bx + r_, by + r_], fill=tuple(int(c * .32) for c in b))
        r2 = r_ * .86; ox, oy = -r_ * .1, -r_ * .12
        d.ellipse([bx - r2 + ox, by - r2 + oy, bx + r2 + ox, by + r2 + oy], fill=tuple(int(min(255, c * light)) for c in b))
        r3 = r_ * .42; ox, oy = -r_ * .3, -r_ * .34
        d.ellipse([bx - r3 + ox, by - r3 + oy, bx + r3 + ox, by + r3 + oy], fill=tuple(int(min(255, c * light * 1.5 + 30)) for c in b))
    a = np.asarray(im.reduce(2), np.float32) / 255
    # dome falloff + soft focus toward the rim
    rr = np.hypot(xx - eye[0] - sh[0], yy - eye[1] - sh[1])
    fall = np.clip(1 - (rr / 760) ** 2 * .55, .2, 1)[..., None]
    soft = np.clip((rr - 380) / 360, 0, 1)[..., None]
    a = a * (1 - soft * .7) + lib1.blur(a, 4) * soft * .7
    return a * fall

def render(u, n):
    pts, rects, eye = lib1.fib_points((250, 70, 1030, 650))
    z = 1.0 + 1.35 * ease_io(u) ** 1.3
    z *= punch(u, n, 0, .05, 3)
    rot = -.12 + u * .18
    sh = (-(z - 1) * 18, 0)
    def T(p): return (eye[0] + (p[0] - eye[0]) * z + sh[0], eye[1] + (p[1] - eye[1]) * z + sh[1])
    a = _head(u, n, eye, z, rot, sh) * 1.05
    # spiral over the seeds
    prog = .2 + .8 * ease_out(seg(u, 0, .85), 1.6)
    k = max(2, int(len(pts) * prog))
    def f(d):
        for r_ in rects:
            p0, p1 = T((r_[0], r_[1])), T((r_[2], r_[3]))
            d.rectangle([p0[0] * S, p0[1] * S, p1[0] * S, p1[1] * S], outline=(255, 214, 110), width=S)
        line(d, [T(p) for p in pts[:k]], (255, 252, 235), 5)
        tip = T(pts[k - 1]); circle(d, tip[0], tip[1], 8, fill=(255, 255, 255))
    a = a * .88 + vec(f, 7, 1.0) * 1.05
    a = lib1.bloom(a, .5, (4, 14, 44), (.4, .3, .3), thr=.8)
    a = lib1.label(a, "φ = (1+√5)/2", 330, 640, 36, (255, 238, 200), alpha=min(1, seg(u, .0, .12) * 3), wipe=seg(u, .0, .22))
    return a
