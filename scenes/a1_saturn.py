import math
import numpy as np
import core, lib1
from core import *

# Saturn: ray-traced in numpy. Banded sphere (latitude bands with turbulence), ring plane with C/B/A rings,
# Cassini + Encke gaps, planet shadow cast across the rings, ring shadow cast across the southern bands,
# back ring occluded by the planet, front ring in front, slow tilt drift.
_rr = seeded("sat")
_RN = np.clip(np.convolve(_rr.random(1200), np.ones(3) / 3, "same"), 0, 1).astype(np.float32)  # radial ring noise
_RN2 = _rr.random(4000).astype(np.float32)

def _ring_profile(rho):
    """rho in planet radii -> (opacity, brightness)"""
    t = (rho - 1.24) / (2.38 - 1.24)
    idx = np.clip((t * 1199).astype(int), 0, 1199)
    n1 = _RN[idx]; n2 = _RN2[np.clip((t * 3999).astype(int), 0, 3999)]
    c = (rho > 1.24) & (rho < 1.52); b = (rho >= 1.52) & (rho < 1.95); a_ = (rho >= 2.03) & (rho < 2.36)
    op = np.where(c, .22 + .12 * n1, 0) + np.where(b, .78 + .22 * n1, 0) + np.where(a_, .62 + .28 * n1, 0)
    op = op * np.where((rho > 2.206) & (rho < 2.226), .12, 1)                  # Encke gap
    op = op * (.82 + .18 * np.sin(rho * 180 + n2 * 2))                          # ringlets
    op = op * (.88 + .12 * n2)
    br = np.where(c, .55, 0) + np.where(b, 1.0, 0) + np.where(a_, .82, 0)
    return np.clip(op, 0, 1), br * (.85 + .3 * n1)

def render(u, n):
    Rp = (186 + 18 * ease_out(u, 1.5)) * punch(u, n, 0, .06, 4)
    cx, cy = 640, 345 - 6 * u
    tau = -.26 + .07 * u
    e = .30 + .02 * u
    ce, se = math.cos(e), math.sin(e)
    dxp = xx - cx; dyp = yy - cy
    c_, s_ = math.cos(tau), math.sin(tau)
    sx = (dxp * c_ + dyp * s_) / Rp; sy = (-dxp * s_ + dyp * c_) / Rp          # planet-frame screen coords (radii)
    uy = -sy
    # light (camera frame, up positive) -> planet frame
    L = np.array([-.62, .34, .70]); L /= np.linalg.norm(L)
    Lp = np.array([L[0], L[1] * ce - L[2] * se * 0 , 0])  # placeholder, replaced below
    Lx, Ly, Lz = L[0], L[1] * ce - L[2] * se, L[1] * se + L[2] * ce   # planet frame: Y = u*cos - z*sin (see derivation), Z toward camera
    # ---- planet sphere (oblate)
    sq = .915
    nxx = sx; nyy = uy / sq
    r2 = nxx ** 2 + nyy ** 2; pm = r2 < 1
    nz = np.sqrt(np.clip(1 - r2, 0, 1))
    # camera frame normal (nxx, nyy, nz) -> planet frame
    NX = nxx; NY = nyy * ce + nz * se; NZ = -nyy * se + nz * ce
    # NOTE: planet axis is Y in planet frame; camera elevated by e above the ring plane (rings seen from above)
    lat = np.arcsin(np.clip(NY, -1, 1)); lon = np.arctan2(NX, NZ) + .5 + u * .12
    ix = (((lon / (2 * math.pi)) % 1) * 1023).astype(int); iy = ((lat / math.pi + .5) * 511).astype(int).clip(0, 511)
    nz1 = NOISE2[iy, ix]
    tur = (NOISE[iy, (ix + 300) % 1024] - .5)
    ph = lat * 30 + tur * 3.2 + nz1 * 1.2
    band = .62 + .2 * np.sin(ph) + .1 * np.sin(ph * 2.3 + 1) + .06 * np.sin(lat * 90 + tur * 6)
    band += (nz1 - .5) * .12
    pc = np.stack([band * 1.0, band * .84 + (np.sin(ph) * .04), band * .58 + np.sin(ph) * .05 - .02], -1)
    pc *= np.array([1, 1, 1], np.float32)
    lam = np.clip(NX * Lx + NY * Ly + NZ * Lz, 0, 1)
    # ring shadow on the planet: from surface point Q = (NX,NY,NZ) toward light, intersect Y=0
    with np.errstate(divide="ignore", invalid="ignore"):
        t = -NY / Ly
        HX = NX + t * Lx; HZ = NZ + t * Lz
    rho_h = np.hypot(HX, HZ)
    op_h, _ = _ring_profile(rho_h)
    shad_r = np.where((t > 0) & (NY < 0), op_h, 0)
    shad_r = lib1.blur(shad_r.astype(np.float32), 1.3)
    limb = np.clip(nz, 0, 1) ** .35
    term = np.clip(lam * 3.0, 0, 1)
    pl = pc * (lam ** .85 * term * (1 - .88 * shad_r) * 1.28 * limb + .03)[..., None]
    pl *= np.array([1, .97, .92], np.float32)
    pedge = np.clip((1 - np.sqrt(r2)) * Rp / 1.4, 0, 1)
    pl = pl * pedge[..., None]
    # ---- ring plane
    with np.errstate(divide="ignore", invalid="ignore"):
        Zr = sy / se; Xr = sx
    rho = np.hypot(Xr, Zr)
    op, br = _ring_profile(rho)
    inring = (rho > 1.24) & (rho < 2.38)
    # planet shadow on ring: ray from P=(X,0,Z) along L hits the unit sphere?
    bb = Xr * Lx + Zr * Lz
    cc = rho ** 2 - 1
    dsc = bb * bb - cc
    shad_p = ((dsc > 0) & (bb < 0)).astype(np.float32)
    shad_p = lib1.blur(shad_p, 2.0)
    lit_side = 1.0  # camera and light both above the ring plane -> lit face visible
    rc = np.array([1.0, .86, .64], np.float32)
    ringcol = (br * (1 - .93 * shad_p) * (.72 + .5 * lam_edge(rho)) * 1.25)[..., None] * rc
    front = Zr > 0
    a = np.zeros((H, W, 3), np.float32)
    a += lib1.stars("sat", 700, -u * 25, u * 5, .8, .5) + lib1.stars("sat2", 320, -u * 60, u * 12, .9, .3) * .8
    a += halo(cx, cy, 620, 2.4)[..., None] * np.array([.9, .6, .35], np.float32) * .09
    backm = (inring & ~front)[..., None] * op[..., None]
    a = a * (1 - backm) + ringcol * backm
    a = np.where(pm[..., None], pl * pedge[..., None] + a * (1 - pedge[..., None]), a)
    frontm = (inring & front)[..., None] * op[..., None]
    a = a * (1 - frontm) + ringcol * frontm
    # atmosphere haze on lit limb
    rim = np.exp(-np.abs(np.sqrt(r2) - 1) * Rp / 5.0) * np.clip(lam_ls(sx, uy, Lx, Ly, Lz), 0, 1)
    a += (rim * .22 * (pm | (np.sqrt(r2) < 1.03)))[..., None] * np.array([1, .85, .6], np.float32)
    a = lib1.bloom(a, .35, (4, 14, 44), (.4, .3, .3), thr=.8)
    a = lib1.label(a, "T² ∝ a³", 1010, 650, 36, (255, 232, 195), alpha=min(1, seg(u, .0, .12) * 3), wipe=seg(u, .0, .22))
    return a

def lam_edge(rho):
    return np.clip(1.4 - (rho - 1.2) * .5, 0, 1) * .0 + .5

def lam_ls(sx, uy, Lx, Ly, Lz):
    r2 = sx * sx + uy * uy; nz = np.sqrt(np.clip(1 - r2, 0, 1))
    return sx * Lx + uy * L_cam[1] + nz * L_cam[2] if False else (sx * -.62 + uy * .34 + nz * .7) / 0.98
