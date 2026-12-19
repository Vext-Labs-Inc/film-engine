import math
import numpy as np
from core import *
from scenes.a2_util import *

_PAL = np.array([(.55, .85, 1.0), (1, 1, 1), (.65, .5, 1.0), (.3, .55, 1.0), (.85, .95, 1.0)], np.float32)
_ST = None
def _stars():
    global _ST
    if _ST is None:
        r = seeded("warp-stars"); N = 3200
        _ST = (r.random(N) * 6.283, r.random(N) ** .6 * .9 + .05, r.random(N), _PAL[r.integers(0, 5, N)] * (.5 + r.random((N, 1))))
    return _ST

def render(u, n):
    ang, rho, z0, cols = _stars()
    # acceleration: speed grows through the shot
    acc_t = u + .6 * u * u * 3
    out = np.zeros((H, W, 3), np.float32)
    # volumetric tunnel / nebula in log-polar
    x = xx - cx0; y = yy - cy0; r = RR + 1; th = TH
    s = np.log(r)
    ti = ((th / (2 * np.pi)) % 1 * 1023).astype(np.int32)
    si = np.abs(((s * 80 + u * 140 * (1 + u)) % 1022) - 511).astype(np.int32)
    nb = .5 * (NOISE2[si, ti] + NOISE2[si, (ti + 512) % 1024]); nb2 = NOISE[np.abs((si // 2 + 90) % 1022 - 511), (ti // 2 + int(u * 80)) % 1024]
    neb = (nb * .6 + nb2 * .6) ** 3
    fall = np.clip(r / 700, 0, 1)
    out += (neb * (.25 + 1.5 * fall))[..., None] * np.array([.22, .30, .85], np.float32)
    out += (nb2 ** 4 * 1.2 * np.exp(-r / 380))[..., None] * np.array([.6, .25, .95], np.float32)
    # radial rays
    rays = (np.sin(th * 46 + nb * 9) * .5 + .5) ** 10 * (np.sin(th * 13 - u * 4) * .5 + .5)
    out += (rays * np.exp(-r / 420) * .3)[..., None] * np.array([.5, .8, 1.0], np.float32)
    # star streaks
    acc = np.zeros((H, W, 3), np.float32)
    zc = (z0 - acc_t * .9) % 1 + .03
    head = np.minimum(rho * 50 / zc ** 1.1, 2000)
    L = np.clip((.06 + .30 * u * u + .12 * u) * (.4 + head / 350), 0, .8)
    X = []; Y = []; C = []; Wt = []
    for k in range(56):
        f = k / 55
        rr = head * (1 - L * f)
        b = (1 - f) ** 1.3 * np.clip(1.3 - zc, .15, 1) * (1.2 + 2.5 * u) * (.5 + head / 450)
        X.append(cx0 + rr * np.cos(ang)); Y.append(cy0 + rr * np.sin(ang) * .9); C.append(cols); Wt.append(b * .26 * np.clip(head / 90 - .5, 0, 1))
    splat(acc, np.concatenate(X), np.concatenate(Y), np.concatenate(C), np.concatenate(Wt))
    out += acc * 1.3
    # hot centre
    out += halo(cx0, cy0, 330, 2.0)[..., None] * np.array([.35, .7, 1.2], np.float32) * (.25 + .5 * u)
    out += halo(cx0, cy0, 70, 1.5)[..., None] * np.array([1, 1, 1], np.float32) * (.05 + .12 * u)
    out += hstreak(cx0, cy0, 340 * (1 + u), 2.5, (.6, .85, 1.0), 1.3)
    out = out / (1 + .55 * out) * 1.45
    out = bloom(out, 12, .7, .65)
    # push-in + punch + chromatic stretch handled by post
    sh = shake(("warp", int(u * n)), 6 * max(0, 1 - u * n / 3))
    out = camera(out, 1.0 + .1 * (1 - ease_out(u * 3)) + .12 * u, sh[0], sh[1], .04 * (1 - u))
    return grade(out, .18)
