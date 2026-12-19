import math
import numpy as np
import core, lib1
from core import *
from scipy import ndimage as ndi

# Human intention diagram: glowing figure in a measuring frame, orb + ring of points above, a light shaft down,
# six formula boxes wired to the body by marching dashed connectors, drawn on in sequence.
BOXES = [  # text, box centre, anchor on body (units of s from hip)
    ("∇·E = ρ/ε₀", (285, 215), (-.7, -.9)),
    ("det(A − λI) = 0", (290, 400), (-.7, -.2)),
    ("ψ(x,t)", (320, 585), (-.3, .9)),
    ("∑ 1/n² = π²/6", (1000, 235), (.8, -1.6)),
    ("∫ f(x) dx", (1040, 420), (.45, -.6)),
    ("∂u/∂t = α∇²u", (960, 585), (.3, .8)),
]
_back = {}
def _bg_static():
    if "bg" not in _back:
        # faint blueprint dust field behind everything
        _back["bg"] = (lib1.stars("diag", 500, 0, 0, .55, .1) * .8).astype(np.float32)
    return _back["bg"]

def _scene(u, n):
    z = (1.0 + .12 * ease_out(u, 1.6)) * punch(u, n, 0, .06, 3)
    hx, hy = 640, 438
    def T(x, y, par=1.0):  # camera about the screen centre, `par` = parallax depth factor
        return (cx0 + (x - cx0) * z * par + (1 - par) * -30 * u, cy0 + (y - cy0) * z * par)
    s = 86
    # ---- light shaft + orb
    ox, oy = T(hx, 150)
    sig = 20 + (yy - oy) * .16
    shaft = np.exp(-((xx - ox) ** 2) / (2 * np.maximum(sig, 8) ** 2)) * np.clip((yy - oy) / 60, 0, 1) * np.exp(-np.clip(yy - oy, 0, None) / 520)
    ray = NOISE2[(yy.astype(int) * 2 + int(u * 40)) % 512, (xx.astype(int) // 2) % 1024]
    a = shaft[..., None] * (.35 + .5 * ray[..., None]) * np.array([.7, .85, 1.0], np.float32) * .7
    a += halo(ox, oy, 230, 2.0)[..., None] * np.array([.5, .65, 1.0], np.float32) * .75
    a += halo(ox, oy, 60, 1.6)[..., None] * np.array([1, 1, 1], np.float32) * 1.1
    # ---- figure with rim glow
    fx, fy = T(hx, hy)
    m = mask(lambda d: lib1.figure(d, fx, fy, s * z, 255, 0))
    dist = ndi.distance_transform_edt(m > .5).astype(np.float32)
    body = ((.55 + .4 * np.exp(-dist / 9.0)) * m)[..., None] * np.array([.95, .98, 1.0], np.float32)
    # ---- vectors
    def f(d):
        # ring of points above (tilted ellipse, rotating, nearer points larger)
        for i in range(56):
            th = i / 56 * 2 * math.pi + u * 1.2
            px = ox + 190 * z * math.cos(th); py = oy + 12 + 46 * z * math.sin(th)
            r_ = 2 + 2.6 * (math.sin(th) * .5 + .5)
            vis = clamp(u * 14 - i * .08)
            dot(d, px, py, r_ * vis, (230, 245, 255))
        for k_, (rx_, ry_) in enumerate(((190, 46), (150, 36))):
            pts = [(ox + rx_ * z * math.cos(t_), oy + 12 + ry_ * z * math.sin(t_)) for t_ in np.linspace(0, 2 * math.pi, 90)]
            line(d, pts, (120, 150, 200), .8)
        # measuring frame
        x0, y0 = T(hx - 150, 250); x1, y1 = T(hx + 150, 640)
        fr = ease_out(seg(u, 0, .3))
        yb = y0 + (y1 - y0) * fr
        d.rectangle([x0 * S, y0 * S, x1 * S, yb * S], outline=(215, 225, 245), width=S)
        for i in range(1, 12):
            yt = y0 + (y1 - y0) * i / 12
            if yt < yb: line(d, [(x0, yt), (x0 + (10 if i % 3 else 22), yt)], (215, 225, 245), 1)
        # foot-plane dashed ellipses
        for k_, (rx_, ry_) in enumerate(((140, 30), (95, 20))):
            fxp, fyp = T(hx, hy + 1.5 * s)
            pts = [(fxp + rx_ * z * math.cos(t_ + u), fyp + ry_ * z * math.sin(t_ + u)) for t_ in np.linspace(0, 2 * math.pi, 100)]
            for i in range(0, 98, 4): line(d, pts[i:i + 3], (170, 190, 230), 1)
        # equation boxes + marching connectors
        for i, (txt, (bx, by), (ax_, ay_)) in enumerate(BOXES):
            t0 = .06 + .12 * i
            p = ease_out(seg(u, t0, t0 + .22), 2)
            if p <= 0: continue
            bpx, bpy = T(bx, by, 1.08)
            tw = text_width(txt, MATH, 28) + 30; th_ = 52
            w2 = tw / 2 * clamp((p - .55) * 3); 
            ax, ay = T(hx + ax_ * s, hy + ay_ * s)
            # connector from the body out to the box edge
            ex = bpx + (tw / 2 if ax > bpx else -tw / 2)
            q = (ax + (ex - ax) * p, ay + (bpy - ay) * p)
            n_d = 26
            for j in range(0, n_d, 2):
                ph = ((j + (u * 40) % 2)) / n_d
                p0 = (ax + (q[0] - ax) * ph, ay + (q[1] - ay) * ph)
                ph2 = min(1, (j + 1 + (u * 40) % 2) / n_d)
                p1 = (ax + (q[0] - ax) * ph2, ay + (q[1] - ay) * ph2)
                line(d, [p0, p1], (190, 210, 245), 1.3)
            dot(d, ax, ay, 4 * p, (255, 255, 255))
            if p > .6:
                d.rectangle([(bpx - w2) * S, (bpy - th_ / 2) * S, (bpx + w2) * S, (bpy + th_ / 2) * S], outline=(235, 242, 255), width=S + 1)
                if p > .85: text(d, (bpx, bpy), txt, MATH, 28, (245, 248, 255))
    vv = vec(f, 3, .8)
    # dark backing inside boxes so text stays legible over the field
    a = a + _bg_static()
    a = a * (1 - .0) + body * 1.0 + vv * 1.05
    a = lib1.bloom(a, .6, (4, 14, 46), (.5, .35, .4), thr=.65)
    return a

def render(u, n, yellow=False):
    a = _scene(u, n)
    if yellow:
        v = np.clip(a.max(2), 0, 1)[..., None]
        v = np.clip(v * 1.15, 0, 1)
        return (1 - v) * np.array([1.0, .93, .1], np.float32) + v * np.array([.08, .06, .85], np.float32) * 1.0 + v * v * np.array([.0, .0, .25], np.float32)
    return a
