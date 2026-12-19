import math
import numpy as np
import core, lib1
from core import *

# Solar eclipse: limb-darkened sun, black moon (with a rough limb) sliding into near-totality, streamer corona that
# only appears as the glare dies, chromosphere pink, Baily's beads and a diamond-ring flare on the last frames.
_ph = seeded("ecl").random((2, 48)) * 2 * math.pi
def _wave(ang, ks, ph, amp):
    # 1-D lookup table over the angle (cheap), then index per pixel
    t = np.linspace(-math.pi, math.pi, 2049, dtype=np.float32)
    s = np.zeros_like(t)
    for k, p_, a_ in zip(ks, ph, amp): s += a_ * np.sin(k * t + p_)
    return s[((ang + math.pi) * (2048 / (2 * math.pi)) + .5).astype(np.int32)]

def render(u, n):
    R = 122 * (1 + .16 * ease_out(u, 1.5)) * punch(u, n, 0, .05, 3)
    cx, cy = 640 - 4 * u, 352
    Rm = R * 1.012
    p = ease_io(seg(u, 0, 1.0)) ** 1.15
    off = (1 - p) * 1.55 * R + .028 * R          # centre separation along a slanted path
    ang_p = -.35
    mx = cx - off * math.cos(ang_p); my = cy - off * math.sin(ang_p)
    d1 = np.hypot(xx - cx, yy - cy); ang1 = np.arctan2(yy - cy, xx - cx)
    d2 = np.hypot(xx - mx, yy - my); ang2 = np.arctan2(yy - my, xx - mx)
    ks = np.arange(14, 62, 3)
    rough = _wave(ang2, ks, _ph[0][:len(ks)], np.full(len(ks), .0012) * (1 + (ks % 7) / 5))
    moonm = np.clip((Rm * (1 + rough) - d2) / 1.3, 0, 1)
    sunm = np.clip((R - d1) / 1.3, 0, 1)
    mu = np.sqrt(np.clip(1 - (d1 / R) ** 2, 0, 1))
    I = (1 - .6 * (1 - mu)) * 1.05
    sun = sunm * (1 - moonm)
    vis = sun.sum() / max(1, sunm.sum()); cover = 1 - vis
    cw = ease_io(clamp((cover - .55) / .45))            # 0 glare, 1 totality-ish
    a = np.zeros((H, W, 3), np.float32)
    sky = np.array([.03, .035, .075], np.float32)
    a += halo(cx, cy, 900, 1.6)[..., None] * (sky * 3) * (.4 + .6 * (1 - cw))
    # corona streamers
    corona_k = cw ** .8
    st = _wave(ang1, np.arange(2, 26, 2), _ph[1][:12], np.concatenate([[.5, .45, .4], np.linspace(.3, .12, 9)]))
    st = np.clip(st * .8 + .3, 0, 1) ** 1.3
    st = st * (.55 + .45 * np.abs(np.cos(ang1 - .25)))   # longer along the solar equator
    rr = np.clip(d1 - R, 0, None)
    cor = (np.exp(-rr / (.28 * R)) * .85 + st * np.exp(-rr / (1.0 * R)) * .9 + np.exp(-rr / (.9 * R)) * .22) * (d1 > R * .96)
    cc = cor[..., None] * np.array([.93, .96, 1.0], np.float32) * corona_k
    cc += (st * np.exp(-rr / (2.6 * R)) * .5)[..., None] * np.array([.8, .55, .75], np.float32) * corona_k
    a += cc * (1 - moonm[..., None])
    # glare halo of the exposed sun
    a += halo(cx, cy, 520, 2.3)[..., None] * np.array([1, .55, .25], np.float32) * (.5 * vis + .05)
    a += halo(cx, cy, 190, 1.6)[..., None] * np.array([1, .8, .5], np.float32) * (.5 * vis + .02)
    # sun disc
    a += (sun * I)[..., None] * np.array([1.0, .82, .5], np.float32) * 1.0 + (sun * I ** 3 * .35)[..., None]
    # chromosphere pink at the limb
    chro = np.exp(-((d1 - R * .998) / (.022 * R)) ** 2) * (1 - moonm) * np.clip(cover * 2 - .8, 0, 1)
    a += chro[..., None] * np.array([1.0, .22, .3], np.float32) * 1.3
    # stars in the darkened sky
    a += lib1.stars("ecl", 600, -u * 20, 0, .9, .5) * cw * (1 - np.clip(d1 / (R * 1.6), 0, 1) * 0)[..., None] * (d1 > R * 2.2)[..., None]
    # moon: a hair of earthshine rim
    rim = np.exp(-((d2 - Rm) / 3.0) ** 2) * (1 - sunm) * .06
    a += rim[..., None] * np.array([.5, .6, .9], np.float32)
    # diamond ring on the last frames
    dr = ease_in(seg(u, .74, 1.0), 2)
    bx = cx + R * math.cos(ang_p) * 1.0; by = cy + R * math.sin(ang_p) * 1.0
    if dr > 0:
        dx_ = xx - bx; dy_ = yy - by
        sp = (np.exp(-dx_ ** 2 / (2 * 230 ** 2) - dy_ ** 2 / (2 * 2.2 ** 2)) + np.exp(-dy_ ** 2 / (2 * 120 ** 2) - dx_ ** 2 / (2 * 2.2 ** 2)) * .5)
        a += sp[..., None] * np.array([1.0, .93, .8], np.float32) * dr * .8
        a += halo(bx, by, 150, 2.6)[..., None] * np.array([1, .92, .8], np.float32) * dr * 1.4
        a += halo(bx, by, 24, 1.3)[..., None] * 1.4 * dr
        # thin full ring of the diamond
        a += (np.exp(-((d2 - Rm) / 2.2) ** 2) * (1 - 0))[..., None] * np.array([1, .95, .9], np.float32) * dr * .35 * (d2 > 0)[..., None]
    a = lib1.bloom(a, .55, (5, 18, 56), (.5, .4, .5), thr=.8)
    a = lib1.streak(a, 160, 1.2, (1, .8, .55), .1)
    a = lib1.label(a, "θ = arccos(d / 2r)", 330, 640, 36, (255, 222, 175), alpha=min(1, seg(u, .0, .12) * 3), wipe=seg(u, .0, .22))
    return a
