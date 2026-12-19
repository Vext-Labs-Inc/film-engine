import math
import numpy as np
from core import *
from scenes.a2_util import *

KS = list(range(1, 28, 2))   # 14 odd harmonics
BG = None
def _bg():
    global BG
    if BG is None:
        g = (np.clip(1 - RR / 900, 0, 1) ** 1.5)[..., None]
        BG = (col(NAVY) * .7 + g * np.array([.03, .05, .11], np.float32) + (cv2.resize(NOISE, (W, H)) ** 3)[..., None] * np.array([.02, .03, .06], np.float32)).astype(np.float32)
    return BG

def render(u, n, label=True):
    A = 165.0                       # radius of k=1 circle (px)
    tt = .5 + u * 2 * math.pi * 1.15
    z = 1.0 + .3 * ease_io(u)      # camera pushes in
    # chain world positions
    X0, Y0 = 330.0, 330.0
    pts = [(X0, Y0)]; x, y = X0, Y0
    for k in KS:
        r = A / k
        x += r * math.cos(k * tt); y += r * math.sin(k * tt); pts.append((x, y))
    tip = pts[-1]
    # trace in world coords, flowing right of the chain
    TX0 = 560.0; N = 420; dxs = 2.7
    ss = tt - np.arange(N) * 0.021
    ty = Y0 + sum(A / k * np.sin(k * ss) for k in KS)
    tx = TX0 + np.arange(N) * dxs
    # camera: focus drifts from the chain to the pen/trace head
    fx = lerp(560, TX0 + 220, ease_io(u)); fy = Y0 + 20 + (tip[1] - Y0) * .25
    sh = shake(("epi", int(u * n)), 5 * max(0, 1 - u * n / 2.5))
    zz = z * punch(u, n, 0, .09, 3)
    T = lambda p: (640 + (p[0] - fx) * zz + sh[0], 360 + (p[1] - fy) * zz + sh[1])
    px, py = T((TX0, tip[1]))
    def f(d):
        # faint world grid for parallax
        gx = 80 * zz
        ox = (-fx * zz + 640) % gx
        for i in range(-1, int(W / gx) + 2): line(d, [(ox + i * gx, 0), (ox + i * gx, H)], (14, 24, 46), 1)
        oy = (-fy * zz + 360) % gx
        for j in range(-1, int(H / gx) + 2): line(d, [(0, oy + j * gx), (W, oy + j * gx)], (14, 24, 46), 1)
        line(d, [T((0, Y0)), T((3000, Y0))], (30, 60, 100), 1)
        # epicycle circles
        for i, k in enumerate(KS):
            cxp, cyp = T(pts[i]); r = A / k * zz
            a = max(.25, 1 - i * .06)
            circle(d, cxp, cyp, r, outline=(int(70 * a), int(170 * a), int(255 * a)), w=1)
            ex, ey = T(pts[i + 1])
            line(d, [(cxp, cyp), (ex, ey)], (int(200 * a), int(225 * a), 255), 1.2 if i < 5 else 1)
            if r > 6: dot(d, ex, ey, 1.6, (255, 255, 255))
        # connector from pen to trace head (the horizontal reading line)
        tpx, tpy = T(tip)
        line(d, [(tpx, tpy), (px, py)], (255, 150, 90), 1)
        # partial-sum ghost (k=1 only) -- cyan
        g1 = [T((tx[i], Y0 + A * math.sin(ss[i]))) for i in range(0, N, 4)]
        line(d, g1, (40, 120, 180), 1)
        # trace with fading persistence: warm yellow hot at the pen
        seg = 4
        for i in range(0, N - seg, seg):
            t = i / N; b = (1 - t) ** 1.6
            c = (int(255 * (.25 + .75 * b)), int(215 * (.12 + .88 * b ** 1.2)), int(110 * b ** 2.2 + 25 * (1 - b)))
            line(d, [T((tx[j], ty[j])) for j in range(i, i + seg + 1)], c, 1.2 + 2.6 * b)
        # pen
        dot(d, px, py, 6, (255, 250, 220)); circle(d, px, py, 13, outline=(255, 190, 90), w=1)
    out = vec(f, 6, .85) * 1.0 + _bg()
    # lens streak + halation on the pen
    out += hstreak(px, py, 190 * zz, 2.2, (1, .8, .45), 1.1) + hstreak(px, py, 520, 1.2, (.5, .7, 1), .5)
    out += halo(px, py, 170, 2.2)[..., None] * np.array([1, .62, .25], np.float32) * .9
    # sparks flying off the pen
    r = seeded("epi-sp", int(u * n))
    m = 60; ang = r.random(m) * 6.283; dist = r.random(m) ** 2 * 90 * zz
    acc = np.zeros((H, W, 3), np.float32)
    splat(acc, px + np.cos(ang) * dist - dist * .8, py + np.sin(ang) * dist * .6, np.array([1, .8, .4], np.float32), r.random(m) * 1.4)
    out += acc
    out = bloom(out, 14, .8, .6)
    out = grade(out, .12 + .12 * u, tint=(.9, .85, .9))
    if label:
        out *= band(560, 690, 30, .72)
        out += vec(lambda d: text(d, (640, 626), "f(t) = Σ sin(kt)/k", MATH, 38, (235, 240, 255)), 3, .5)
    return out
