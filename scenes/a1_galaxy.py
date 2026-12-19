import math
import numpy as np
import core, lib1
from core import *

# Spiral galaxy: ~250k additive star particles on log-spiral arms with differential rotation, dust lanes,
# blue young-star knots, pink HII dots, tone-mapped warm nucleus; golden spiral drawn over it.
_G = None
def _gen():
    global _G
    if _G: return _G
    r = seeded("galaxy")
    N = 200000
    rad = np.where(r.random(N) < .55, 430 * r.random(N) ** .8, -170 * np.log(1 - r.random(N) * (1 - math.exp(-3.0))))
    rad = rad * 1.0 + 6
    arm = r.integers(0, 2, N) * math.pi
    inarm = r.random(N) < .6
    th_arm = 1.5 * np.log(rad / 9.0)
    scat = r.normal(0, 1, N) * (.2 + .25 * np.exp(-rad / 90))
    th = np.where(inarm, th_arm + arm + scat, r.random(N) * 2 * math.pi)
    # bulge
    nb = 30000
    rb = np.abs(r.normal(0, 1, nb)) * 26 + 2; tb = r.random(nb) * 2 * math.pi
    rad = np.concatenate([rad, rb]); th = np.concatenate([th, tb])
    cl = np.concatenate([np.clip(rad[:N] / 380, 0, 1), np.zeros(nb)])
    warm = np.array([1.0, .72, .42]); cool = np.array([.62, .76, 1.0])
    c = warm * (1 - cl[:, None]) + cool * cl[:, None]
    c = c * (.55 + .9 * r.random(len(rad)) ** 2)[:, None]
    w = np.concatenate([np.full(N, .3), np.full(nb, .9)])
    # knots & HII along arms
    nk = 900; rk = 25 + 360 * r.random(nk) ** .85
    tk = 1.5 * np.log(rk / 9.0) + r.integers(0, 2, nk) * math.pi + r.normal(0, .05, nk)
    # dust (inner edge of arm)
    nd = 30000; rd = -140 * np.log(1 - r.random(nd) * (1 - math.exp(-3.4))) * 1.1 + 20
    td = 1.5 * np.log(rd / 9.0) + r.integers(0, 2, nd) * math.pi - .22 + r.normal(0, .07, nd)
    nh = 200; rh = 40 + 340 * r.random(nh) ** .9
    th_ = 1.5 * np.log(rh / 9.0) + r.integers(0, 2, nh) * math.pi + r.normal(0, .08, nh)
    _G = dict(rad=rad, th=th, c=(c * w[:, None]).astype(np.float32), rk=rk, tk=tk, rd=rd, td=td, rh=rh, th_=th_)
    return _G

def _splat(x, y, c, nch=3):
    ok = (x >= 0) & (x < W - 1) & (y >= 0) & (y < H - 1)
    idx = (y[ok].astype(np.int64) * W + x[ok].astype(np.int64))
    if nch == 1: return np.bincount(idx, weights=c[ok], minlength=W * H).reshape(H, W).astype(np.float32)
    return np.stack([np.bincount(idx, weights=c[ok, i], minlength=W * H).reshape(H, W) for i in range(3)], -1).astype(np.float32)

def render(u, n, spiral=True):
    g = _gen(); pts, rects, eye = lib1.fib_points((250, 70, 1030, 650))
    z = (1.0 + .3 * ease_out(u, 1.6)) * punch(u, n, 0, .05, 3)
    rot = -.4 + u * .55
    tilt = -.42; ca, sa = math.cos(tilt), math.sin(tilt); sq = .72
    def proj(rad, th):
        t = th + rot * (1.4 / (1 + rad / 90))          # differential rotation
        px = rad * np.cos(t); py = rad * np.sin(t)
        qx = (px * ca - py * sa * 0 ) ; 
        X = px * ca - py * sq * sa; Y = px * sa + py * sq * ca
        return eye[0] + X * z * .92, eye[1] + Y * z * .92
    x, y = proj(g["rad"], g["th"])
    dif = _splat(x, y, g["c"])
    NS = 12000
    sts = _splat(x[:NS], y[:NS], g["c"][:NS] * 9)
    raw = lib1.blur(dif, 3.0) * 1.3 + lib1.blur(dif, 8) * .8 + sts * .5 + lib1.blur(sts, 1.2) * .9
    # dust lanes
    dx_, dy_ = proj(g["rd"], g["td"])
    dust = lib1.blur(_splat(dx_, dy_, np.full(len(dx_), 1.0, np.float32), 1), 5) * 1.4
    raw *= np.exp(-dust * .55)[..., None]
    # blue knots and pink HII
    kx, ky = proj(g["rk"], g["tk"])
    hx, hy = proj(g["rh"], g["th_"])
    cols = np.concatenate([np.tile(np.array([.55, .75, 1.0], np.float32) * 2.2, (len(kx), 1)),
                           np.tile(np.array([1.0, .22, .45], np.float32) * 3.0, (len(hx), 1))])
    kn = _splat(np.concatenate([kx, hx]), np.concatenate([ky, hy]), cols)
    raw += lib1.blur(kn, 2.2) * 6 + lib1.blur(kn, 7) * 3
    # nucleus
    rc = np.hypot(xx - eye[0], yy - eye[1])
    raw += (np.exp(-rc / (16 * z))[..., None] * np.array([1.0, .78, .5], np.float32) * .45)
    raw += (np.exp(-rc / (70 * z))[..., None] * np.array([.9, .55, .3], np.float32) * .16)
    a = 1 - np.exp(-raw * 1.25)             # filmic tone map: hot but structured
    a = a * 1.05
    # starfield parallax behind (near layer moves more)
    st = lib1.stars("g1", 700, -u * 40, u * 10, .9, .5) + lib1.stars("g2", 400, -u * 90, u * 20, 1.0, .4) * .9
    a = a + st * np.clip(1 - a.max(2, keepdims=True) * 1.5, 0, 1)
    # vignette-ish dark space
    if spiral:
        prog = .15 + .85 * ease_out(seg(u, 0, .85), 1.6); k = max(2, int(len(pts) * prog))
        def T(p): return (eye[0] + (p[0] - eye[0]) * z, eye[1] + (p[1] - eye[1]) * z)
        def f(d):
            for r_ in rects:
                p0, p1 = T((r_[0], r_[1])), T((r_[2], r_[3]))
                d.rectangle([p0[0] * S, p0[1] * S, p1[0] * S, p1[1] * S], outline=(235, 190, 90), width=S)
            line(d, [T(p) for p in pts[:k]], (255, 250, 235), 4.5)
            tip = T(pts[k - 1]); circle(d, tip[0], tip[1], 7, fill=(255, 255, 255))
        a = a + vec(f, 6, 1.0) * 1.1
    a = lib1.bloom(a, .5, (4, 16, 50), (.4, .3, .35), thr=.7)
    if spiral:
        a = lib1.label(a, "Fₙ₊₁ = Fₙ + Fₙ₋₁", 1000, 650, 34, (255, 238, 205), alpha=min(1, seg(u, .0, .12) * 3), wipe=seg(u, .0, .22))
    return a
