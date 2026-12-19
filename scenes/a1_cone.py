import math
import numpy as np
import core, lib1
from core import *

# Light cone: a wireframe of hairline generators and spacetime slices drawn on from the apex,
# streamlines bending around it, hot apex with lens flare, slow push-in.
def render(u, n):
    z = 1.0 + .22 * ease_out(u, 1.5) + .0 * u
    k = punch(u, n, 0, .07, 4)
    z *= k
    ax0, ay0 = 170, 372
    def T(x, y):
        return (cx0 + (x - cx0 + 0) * z - (z - 1) * 140 * 0 + (-60 * u), cy0 + (y - cy0) * z)
    grow = ease_out(seg(u, 0, .95), 1.4) * .8 + .2
    X0, XL = ax0, 1010
    def prof(t): return 285 * (t ** .85) * (1 + .12 * t)
    xs = lambda t: X0 + t * (XL - X0)
    def f(d):
        # streamlines flowing around the cone
        for j in range(34):
            y0 = (j - 16.5) * 20; pts = []
            for i in range(60):
                x = 40 + i * 21
                t = (x - X0) / (XL - X0)
                w = prof(clamp(t)) if t > 0 else 0
                off = y0 * (1 + .22 * math.sin(x * .008 + j * .7 + u * 4)) + math.copysign(1, y0 or 1) * w * .35 * (t > 0)
                pts.append(T(x, ay0 + off))
            c = 70 + int(60 * (1 - abs(j - 16.5) / 17))
            line(d, pts, (c, int(c * .55), int(c * .35)), 1)
        # slices
        ns = 26
        for i in range(1, ns + 1):
            t = i / ns * grow
            if t > grow: continue
            w = prof(t); rx = 8 + .2 * w
            pts = [T(xs(t) + rx * math.cos(a), ay0 + w * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 64)]
            br = .35 + .65 * (i / ns)
            line(d, pts, (int(255 * br), int(150 * br), int(90 * br)), 1)
        # generators
        for j in range(44):
            a = j / 44 * 2 * math.pi; pts = []
            for i in range(40):
                t = i / 39 * grow; w = prof(t); rx = 8 + .2 * w
                pts.append(T(xs(t) + rx * math.cos(a), ay0 + w * math.sin(a)))
            front = math.cos(a) > 0
            c = (255, 160, 110) if front else (150, 80, 55)
            line(d, pts, c, 1)
        # leading rim (the present moment) bright
        t = grow; w = prof(t); rx = 8 + .2 * w
        line(d, [T(xs(t) + rx * math.cos(a), ay0 + w * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 80)], (255, 235, 200), 2.2)
        # time axis + ticks
        p0, p1 = T(X0, ay0), T(xs(grow), ay0)
        dashed(d, p0, p1, (255, 225, 180), 1.5, 44)
        for i in range(1, 12):
            if i / 12 > grow: break
            q = T(xs(i / 12 * 1.0), ay0); line(d, [(q[0], q[1] - 6), (q[0], q[1] + 6)], (255, 225, 180), 1)
    a = vec(f, 3, .9)
    # volumetric interior haze
    t = np.clip((xx - (X0 * z + 0)) / ((XL - X0) * z), 0, 1.2)
    w = (285 * z * t ** .85)
    inside = np.clip(1 - np.abs(yy - ay0) / (w + 1e-3), 0, 1) * (t > 0) * (t < grow * 1.0)
    haze = (inside ** 1.5 * (1 - t * .3)) * .18
    a += haze[..., None] * np.array([1.0, .5, .25], np.float32)
    # hot apex
    ap = T(ax0, ay0)
    a += halo(ap[0], ap[1], 160, 2.2)[..., None] * np.array([1, .6, .3], np.float32) * 1.1
    a += halo(ap[0], ap[1], 26, 1.5)[..., None] * 1.3
    a += lib1.stars("cone", 500, u * 20, 0, .7, .4) * .6
    a = lib1.bloom(a, .6, (4, 14, 46), (.4, .35, .4), thr=.5)
    a = lib1.streak(a, 220, .9, (1, .6, .35), .35)
    wipe = seg(u, .15, .55)
    a = lib1.label(a, "ds² = c²dt² − dx²", 420, 645, 34, (255, 235, 205), alpha=min(1, wipe * 4), wipe=wipe)
    return a
