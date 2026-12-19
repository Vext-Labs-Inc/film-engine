import math
import numpy as np
from PIL import Image
import core, lib1
from core import *

# Moon with real relief: ~800 procedural craters stamped into a height field (shadowed rims at the terminator),
# maria, ray crater, limb darkening, crisp terminator, earthshine. Texture is in disc space, so no seam.
_M = None
def _build():
    global _M
    if _M: return _M
    N = 704; c0 = N / 2; U = 320.0
    r = seeded("moon")
    Hh = np.zeros((N, N), np.float32)
    n = 1100
    rad = np.clip(2.6 / np.sqrt(r.random(n)), 2.6, 62)
    ang = r.random(n) * 2 * math.pi; dd = np.sqrt(r.random(n)) * 330
    cxs = c0 + dd * np.cos(ang); cys = c0 + dd * np.sin(ang)
    order = np.argsort(-rad)
    for i in order:
        rr = rad[i]; x, y = cxs[i], cys[i]; R2 = int(rr * 1.9) + 2
        x0, y0 = int(x) - R2, int(y) - R2
        if x0 < 0 or y0 < 0 or x0 + 2 * R2 >= N or y0 + 2 * R2 >= N: continue
        gy_, gx_ = np.mgrid[0:2 * R2, 0:2 * R2].astype(np.float32)
        rho = np.hypot(gx_ + x0 - x, gy_ + y0 - y) / rr
        depth = .17 * rr ** .9
        bowl = np.where(rho < 1, -depth * np.clip(1 - rho ** 2, 0, 1) ** 1.1, 0)
        rim = .1 * depth * np.exp(-((rho - 1.04) / .16) ** 2) + .05 * depth * np.exp(-np.clip(rho - 1, 0, None) * 2.2) * (rho > 1)
        sl = Hh[y0:y0 + 2 * R2, x0:x0 + 2 * R2]
        sl *= np.where(rho < 1, .25, 1.0)      # newer craters erase older relief
        sl += bowl + rim
    # maria + albedo
    nz1 = np.asarray(Image.fromarray((NOISE * 255).astype(np.uint8)).crop((100, 60, 420, 380)).resize((N, N), Image.BICUBIC), np.float32) / 255
    nz2 = np.asarray(Image.fromarray((NOISE2 * 255).astype(np.uint8)).crop((300, 100, 600, 400)).resize((N, N), Image.BICUBIC), np.float32) / 255
    mar = np.clip((nz1 - .46) * 5.0, 0, 1); mar = mar * mar * (3 - 2 * mar)
    alb = .9 - .42 * mar + (nz2 - .5) * .22
    gy2, gx2 = np.mgrid[0:N, 0:N].astype(np.float32)
    # ray crater (Tycho-like)
    tx, ty = c0 - 70, c0 + 150
    ta = np.arctan2(gy2 - ty, gx2 - tx); td = np.hypot(gx2 - tx, gy2 - ty)
    rn = np.asarray(Image.fromarray((NOISE2[:1, :] * 0 + 0).astype(np.uint8)).resize((1, 1)))  # unused
    rays = np.clip(np.sin(ta * 23 + np.sin(ta * 7) * 2) * .5 + .45, 0, 1) ** 2.5 * np.exp(-td / 210) * (td > 14)
    alb += rays * .32 + np.exp(-td / 16) * .3
    # smooth the height a touch
    Hs = lib1.blur(Hh, .7)
    gy_, gx_ = np.gradient(Hs)
    _M = (gx_.astype(np.float32), gy_.astype(np.float32), alb.astype(np.float32))
    return _M

def _rs(a, P):
    return np.asarray(Image.fromarray(np.ascontiguousarray(a), "F").resize((P, P), Image.BILINEAR))

def render(u, n):
    gx, gy, alb = _build()
    Rm = 240 + 40 * ease_out(u, 1.6); Rm *= punch(u, n, 0, .06, 4)
    cx, cy = 690 - 24 * u, 345
    P = int(2 * Rm) + 8
    sx = int(round(u * 22 - 11)); sy = int(round(-u * 8 + 4))
    box = (32 + 32 - 2 + sx, 64 - 2 + sy, 32 + 32 - 2 + sx + 640 + 4, 64 - 2 + sy + 640 + 4)
    box = (32 + sx, 32 + sy, 32 + sx + 640, 32 + sy + 640)
    g1 = _rs(gx[box[1]:box[3], box[0]:box[2]], P); g2 = _rs(gy[box[1]:box[3], box[0]:box[2]], P)
    al = _rs(alb[box[1]:box[3], box[0]:box[2]], P)
    sc = P / 640.0
    g1 = g1 / sc * 1.0; g2 = g2 / sc * 1.0
    yy_, xx_ = np.mgrid[0:P, 0:P].astype(np.float32)
    nx = (xx_ - P / 2) / Rm; ny = (yy_ - P / 2) / Rm
    r2 = nx * nx + ny * ny; nzz = np.sqrt(np.clip(1 - r2, 0, 1))
    edge = np.clip((1 - np.sqrt(r2)) * Rm / 1.5, 0, 1)
    k = 1.5
    Nx = nx - g1 * k * nzz; Ny = ny - g2 * k * nzz; Nz = nzz
    ln = np.sqrt(Nx ** 2 + Ny ** 2 + Nz ** 2) + 1e-6
    ph = .55 - .12 * u              # sun angle drifts across the face during the shot
    L = np.array([-math.cos(ph) * .9, -.28, math.sin(ph) * .75 + .2]); L /= np.linalg.norm(L)
    lam = np.clip((Nx * L[0] + Ny * L[1] + Nz * L[2]) / ln, 0, 1)
    lam_s = np.clip((nx * L[0] + ny * L[1] + nzz * L[2]), 0, 1)       # smooth-sphere term -> crisp terminator
    shade = np.where(lam_s > 0, lam * (np.clip(lam_s * 6, 0, 1)), 0)
    limb = nzz ** .32
    lit = (al * shade * 1.25 * limb)
    earth = (al * .11 * (.35 + .65 * nzz))                     # earthshine on the dark side
    col = lit[..., None] * np.array([1.0, .96, .88], np.float32) + earth[..., None] * np.array([.55, .75, 1.0], np.float32)
    col = col * edge[..., None]
    a = np.zeros((H, W, 3), np.float32)
    # stars (parallax drift) behind
    a += lib1.stars("moon", 650, -u * 30, u * 6, 1.0, .5)
    a += lib1.stars("moon2", 300, -u * 70, u * 14, 1.0, .3) * .8
    # glow
    hal = halo(cx, cy, Rm * 1.7, 2.6)[..., None] * np.array([.5, .62, .85], np.float32) * .35
    a += hal
    # paste patch
    x0, y0 = int(cx - P / 2), int(cy - P / 2)
    sx0, sy0 = max(0, -x0), max(0, -y0); ex, ey = min(P, W - x0), min(P, H - y0)
    msk = (edge > 0)[sy0:ey, sx0:ex, None]
    reg = a[y0 + sy0:y0 + ey, x0 + sx0:x0 + ex]
    reg[:] = np.where(msk, col[sy0:ey, sx0:ex], reg)
    # thin radius line + circle, drawn on
    def f(d):
        pr = ease_out(seg(u, .05, .55), 2)
        circle(d, cx, cy, Rm + 14, outline=(150, 175, 215), w=1)
        line(d, [(cx, cy), (cx + (Rm + 14) * pr, cy)], (255, 232, 140), 1.6)
        dot(d, cx, cy, 4, (255, 240, 170))
        if pr > .6: text(d, (cx + Rm * .55, cy - 22), "r", MATH, 32, (255, 232, 140))
    a += vec(f, 3, .8)
    a = lib1.bloom(a, .4, (4, 14, 44), (.4, .3, .4), thr=.75)
    a = lib1.label(a, "A = 4πr²", 270, 625, 40, (235, 238, 250), alpha=min(1, seg(u, .0, .12) * 3), wipe=seg(u, .0, .22))
    return a
