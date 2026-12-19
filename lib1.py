"""Shared drawing helpers for the scenes. These names and signatures are used by the scene modules:
    figure(d, cx, cy, s, col, pose)        pose 0 reaching up, 1 falling, 2 lying
    FIB, fib_points(box) -> (pts, squares, eye_xy)     golden spiral in a box (outside -> in)
    sphere(R, rot, tex, cx, cy, light, tint, squash) -> (rgb float HxWx3, mask HxW bool)
    eq_field(d, seed, n, col, boxes, szr, region, avoid)
    grid_floor(d, u, col, hy)
    EQS  list of formula strings
"""
import math
import numpy as np
import core
from core import S, P, line, dashed, text, xx, yy, cx0, cy0


from scipy import ndimage as ndi

def blur(a, sigma):
    """fast gaussian blur of an HxW or HxWx3 float array (quarter-res for big sigma)"""
    if sigma < 2.5:
        return ndi.gaussian_filter(a, (sigma, sigma) + (0,) * (a.ndim - 2))
    f = 4 if sigma >= 14 else 2
    h, w = a.shape[:2]
    from PIL import Image
    ch = [a] if a.ndim == 2 else [a[..., i] for i in range(a.shape[2])]
    out = []
    for c in ch:
        im = Image.fromarray(np.ascontiguousarray(c, np.float32), "F").resize((w // f, h // f), Image.BILINEAR)
        g = ndi.gaussian_filter(np.asarray(im), sigma / f)
        out.append(np.asarray(Image.fromarray(g, "F").resize((w, h), Image.BILINEAR)))
    return out[0] if a.ndim == 2 else np.stack(out, -1)

def bloom(a, k=1.0, sig=(5, 16, 48), w=(.5, .4, .5), thr=0.0):
    """add bloom from the bright parts of a"""
    b = np.clip(a - thr, 0, None)
    o = a.copy()
    for s_, w_ in zip(sig, w): o += blur(b, s_) * w_ * k
    return o

def streak(a, length=90, thr=.8, tint=(1, .8, .6), k=1.0, vertical=False):
    """anamorphic lens streak from the brightest points"""
    b = np.clip(a.max(2) - thr, 0, None)
    from PIL import Image
    im = Image.fromarray(b.astype(np.float32), "F").resize((W // 4, H // 4), Image.BILINEAR)
    g = ndi.gaussian_filter1d(np.asarray(im), length / 4, axis=0 if vertical else 1)
    g = np.asarray(Image.fromarray(g.astype(np.float32), "F").resize((W, H), Image.BILINEAR))
    return a + g[..., None] * np.array(tint, np.float32) * k * 3

W, H = core.W, core.H

def stars(seed, n=900, ox=0.0, oy=0.0, gain=1.0, warm=.3):
    """starfield layer, wraps with offset (parallax). deterministic."""
    r = core.seeded("stars", seed)
    x = (r.random(n) * W + ox) % W; y = (r.random(n) * H + oy) % H
    b = r.random(n) ** 3.5 * gain * 1.1 + .08 * gain
    t = r.random(n)
    c = np.stack([.8 + warm * t, .85 + .1 * t, 1.0 - warm * t], 1) * b[:, None]
    a = np.zeros((H, W, 3), np.float32)
    xi = x.astype(int); yi = y.astype(int); fx = (x - xi)[:, None]; fy = (y - yi)[:, None]
    for dx, dy, wgt in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
        np.add.at(a, ((yi + dy) % H, (xi + dx) % W), c * wgt)
    return a

_lab = {}
def label(out, s, cx, cy, size=32, c=(255, 240, 215), alpha=1.0, wipe=1.0, f=None, back=.8):
    """formula tag with a soft dark backing; wipe reveals left->right"""
    f = f or core.MATH
    key = (s, cx, cy, size, f)
    if key not in _lab:
        tw = core.text_width(s, f, size)
        tm = core.mask(lambda d: text(d, (cx, cy), s, f, size, 255))
        bx = core.mask(lambda d: d.rounded_rectangle([(cx - tw / 2 - 26) * S, (cy - size * .85) * S, (cx + tw / 2 + 26) * S, (cy + size * .85) * S], radius=14 * S, fill=255))
        _lab[key] = (tm, blur(bx, 14), blur(tm, 6), cx - tw / 2 - 20, tw + 40)
    tm, bk, gl, x0, tw = _lab[key]
    if alpha <= 0: return out
    m = np.ones(W, np.float32)
    if wipe < 1:
        m = np.clip((np.arange(W) - x0) / (tw + 1e-6) * 1.0 - (wipe * 1.2 - .2) * 0 , 0, 1)
        m = (np.arange(W) < x0 + tw * wipe).astype(np.float32)
    mm = m[None, :]
    cc = np.array(c, np.float32) / 255
    out = out * (1 - bk[..., None] * back * alpha)
    return out + (tm * mm + gl * mm * .6)[..., None] * cc * alpha * 1.15

def _chaikin(pts, it=2):
    p = np.array(pts, float)
    for _ in range(it):
        q = np.roll(p, -1, 0)
        p = np.stack([p * .75 + q * .25, p * .25 + q * .75], 1).reshape(-1, 2)
    return p

_PHASE = [0.0]
def figure_joints(pose=0):
    if pose == 0:
        return dict(head=(0.03, -1.56), neck=(0, -1.3), hip=(0, 0), lsh=(-.4, -1.15), rsh=(.4, -1.15),
                    lel=(-.66, -.74), lha=(-.78, -.26), rel=(.6, -1.66), rha=(.74, -2.16),
                    lkn=(-.24, .8), lft=(-.3, 1.55), rkn=(.22, .8), rft=(.2, 1.55))
    if pose == 3:   # walking, side view facing right (phase via figure.phase global)
        ph = _PHASE[0]; sw_ = math.sin(ph); cw = math.cos(ph)
        return dict(head=(.12, -1.58), neck=(.06, -1.3), hip=(0, 0), lsh=(.03, -1.15), rsh=(.03, -1.15),
                    lel=(.03 + .3 * sw_, -.72), lha=(.03 + .5 * sw_, -.38 + .05 * abs(sw_)),
                    rel=(.03 - .3 * sw_, -.72), rha=(.03 - .5 * sw_, -.38 + .05 * abs(sw_)),
                    lkn=(.4 * sw_ + .05, .75 - .05 * cw), lft=(.7 * sw_, 1.5 - .25 * max(0, -sw_)),
                    rkn=(-.4 * sw_ + .05, .75 + .05 * cw), rft=(-.7 * sw_, 1.5 - .25 * max(0, sw_)))
    if pose == 1:
        return dict(head=(-1.3, -.75), neck=(-1.0, -.5), hip=(0, 0), lsh=(-1.0, -.75), rsh=(-.9, -.2),
                    lel=(-1.5, -1.2), lha=(-1.9, -.9), rel=(-1.2, .4), rha=(-1.7, .6),
                    lkn=(.6, -.6), lft=(1.3, -.9), rkn=(.8, .3), rft=(1.5, .1))
    return dict(head=(-1.6, -.05), neck=(-1.25, 0), hip=(0, 0), lsh=(-1.15, -.25), rsh=(-1.15, .25),
                lel=(-.6, -.42), lha=(-.05, -.45), rel=(-.6, .42), rha=(-.05, .45),
                lkn=(.8, -.18), lft=(1.6, -.2), rkn=(.8, .18), rft=(1.6, .2))

def figure(d, cx, cy, s, col, pose=0):
    """Elegant filled silhouette (tapered limbs, shaped torso, oval head, hands, feet).
    hip at (cx,cy); head ~1.6 s above; feet ~1.55 s below (pose 0)."""
    J = figure_joints(pose)
    T = {k: np.array([cx + v[0] * s, cy + v[1] * s]) for k, v in J.items()}
    def poly(pts): d.polygon(P([tuple(p) for p in pts]), fill=col)
    def disc(p, r):
        d.ellipse([(p[0] - r) * S, (p[1] - r) * S, (p[0] + r) * S, (p[1] + r) * S], fill=col)
    def taper(a, b, ra, rb):
        a = np.array(a, float); b = np.array(b, float); v = b - a; L = np.hypot(*v) + 1e-9
        nrm = np.array([-v[1], v[0]]) / L
        poly([a + nrm * ra, b + nrm * rb, b - nrm * rb, a - nrm * ra]); disc(a, ra); disc(b, rb)
    # torso
    ms = (T["lsh"] + T["rsh"]) / 2; ax = T["hip"] - ms; L = np.hypot(*ax); ax = ax / L
    perp = np.array([-ax[1], ax[0]])
    sw = np.hypot(*(T["rsh"] - T["lsh"])) / 2
    prof = [(0.0, sw + .04 * s), (.08, sw + .02 * s), (.30, .3 * s), (.55, .22 * s), (.8, .26 * s), (1.0, .3 * s), (1.12, .22 * s)]
    sgn = 1 if np.dot(perp, T["rsh"] - T["lsh"]) > 0 else -1
    right = [ms + ax * L * t + perp * sgn * w for t, w in prof]
    left = [ms + ax * L * t - perp * sgn * w for t, w in prof]
    top = [ms - ax * .06 * s]
    sm = _chaikin(top + right + [ms + ax * L * 1.2] + left[::-1], 3)
    poly(sm)
    taper(T["neck"], ms, .095 * s, .15 * s)
    # head: oval along neck->head direction
    hv = T["head"] - T["neck"]; hn = hv / (np.hypot(*hv) + 1e-9); hp = np.array([-hn[1], hn[0]])
    hc = T["head"]
    poly([hc + hn * .24 * s * np.cos(a) + hp * .165 * s * np.sin(a) for a in np.linspace(0, 2 * np.pi, 40)])
    # arms
    for sh, el, ha in (("lsh", "lel", "lha"), ("rsh", "rel", "rha")):
        taper(T[sh], T[el], .115 * s, .08 * s); taper(T[el], T[ha], .08 * s, .05 * s)
        v = T[ha] - T[el]; v = v / (np.hypot(*v) + 1e-9); pv = np.array([-v[1], v[0]])
        hc2 = T[ha] + v * .07 * s
        poly([hc2 + v * .1 * s * np.cos(a) + pv * .05 * s * np.sin(a) for a in np.linspace(0, 2 * np.pi, 20)])
        disc(T[sh], .115 * s)
    # legs
    for kn, ft, sgl in (("lkn", "lft", -1), ("rkn", "rft", 1)):
        taper(T["hip"] + np.array([sgl * .14 * s, 0]), T[kn], .2 * s, .115 * s)
        mid = T[kn] + (T[ft] - T[kn]) * .3; taper(T[kn], mid, .115 * s, .095 * s); taper(mid, T[ft], .095 * s, .055 * s)
        toe = T[ft] + np.array([sgl * .1 * s, .09 * s]) if pose == 0 else T[ft] + (T[ft] - T[kn]) * .12
        taper(T[ft], toe, .055 * s, .028 * s)

def _fib_spiral(n=9):
    x0, y0, x1, y1 = 0., 0., 1., 1.
    sq = [(0, 0, 1, 1)]; arcs = [((1, 1), (0, 1), 1.)]
    for i in range(n):
        m = i % 4
        if m == 0: s = y1 - y0; sq.append((x1, y0, x1 + s, y1)); arcs.append(((x1, y1), (x1, y0), s)); x1 += s
        elif m == 1: s = x1 - x0; sq.append((x0, y1, x1, y1 + s)); arcs.append(((x0, y1), (x1, y1), s)); y1 += s
        elif m == 2: s = y1 - y0; sq.append((x0 - s, y0, x0, y1)); arcs.append(((x0, y0), (x0, y1), s)); x0 -= s
        else: s = x1 - x0; sq.append((x0, y0 - s, x1, y0)); arcs.append(((x1, y0), (x0, y0), s)); y0 -= s
    return sq, arcs, (x0, y0, x1, y1)
FIB = _fib_spiral(9)

def fib_points(box=(250, 70, 1030, 650)):
    """-> (spiral pts outside->in, squares as (x0,y0,x1,y1) screen rects, eye (x,y) = spiral pole)"""
    sq, arcs, (bx0, by0, bx1, by1) = FIB
    sc = min((box[2] - box[0]) / (bx1 - bx0), (box[3] - box[1]) / (by1 - by0))
    ox = (box[0] + box[2]) / 2 - (bx0 + bx1) / 2 * sc
    oy = (box[1] + box[3]) / 2 + (by0 + by1) / 2 * sc
    M = lambda x, y: (ox + x * sc, oy - y * sc)
    rects = []
    for (a, b, c, e) in sq:
        p, q = M(a, b), M(c, e); rects.append((p[0], q[1], q[0], p[1]))
    pts = []
    for (c, st, r) in arcs:
        a0 = math.atan2(st[1] - c[1], st[0] - c[0])
        for i in range(25):
            a = a0 + math.pi / 2 * i / 24
            pts.append(M(c[0] + r * math.cos(a), c[1] + r * math.sin(a)))
    return pts[::-1], rects, M(.7236, .2764)

def sphere(R, rot, tex, cx=cx0, cy=cy0, light=(-0.5, -0.4, 0.75), tint=(1, 1, 1), squash=1.0):
    nx = (xx - cx) / R; ny = (yy - cy) / (R * squash)
    r2 = nx * nx + ny * ny; m = r2 < 1
    nz = np.sqrt(np.clip(1 - r2, 0, 1))
    lon = np.arctan2(nx, nz) + rot; lat = np.arcsin(np.clip(ny, -1, 1))
    th, tw = tex.shape
    tx = ((lon / (2 * np.pi)) % 1 * (tw - 1)).astype(int)
    ty = ((lat / np.pi + .5) * (th - 1)).astype(int).clip(0, th - 1)
    t = tex[ty, tx]
    L = np.array(light, np.float32); L /= np.linalg.norm(L)
    sh = np.clip(nx * L[0] + ny * L[1] + nz * L[2], 0, 1)
    v = t * (0.08 + sh) * m
    v = v * np.clip((1 - np.sqrt(r2)) * R / 1.5, 0, 1) * m
    return v[..., None] * np.array(tint, np.float32), m

EQS = ["e^{iπ}+1=0", "∇·E = ρ/ε₀", "Σ aₙxⁿ", "∫ f(x)dx", "φ = (1+√5)/2", "∂u/∂t = α∇²u", "λx.f(x)",
       "argmin L(θ)", "P(A|B)", "x→∞", "∀ε>0 ∃δ", "det(A−λI)=0", "ζ(s)=Σ n⁻ˢ", "F=ma", "ψ(x,t)", "∮ B·dl"]

def eq_field(d, seed, n=14, col=(255, 255, 255), boxes=True, szr=(13, 22), region=(60, 40, 1220, 680), avoid=None):
    r = np.random.default_rng(seed); pts = []
    for i in range(n):
        x = r.uniform(region[0], region[2]); y = r.uniform(region[1], region[3])
        if avoid and abs(x - avoid[0]) < avoid[2] and abs(y - avoid[1]) < avoid[3]:
            x += avoid[2] * 2 * (1 if x > avoid[0] else -1); x = min(max(x, region[0]), region[2])
        sz = r.uniform(*szr); s = EQS[int(r.integers(len(EQS)))]
        text(d, (x, y), s, core.MATH, sz, col)
        if boxes and r.random() < .6:
            w = len(s) * sz * .36 + 10; h = sz * 1.1
            d.rectangle([(x - w) * S, (y - h) * S, (x + w) * S, (y + h) * S], outline=col, width=S)
        pts.append((x, y))
    for i in range(len(pts) - 1):
        if r.random() < .7: dashed(d, pts[i], pts[i + 1], col, 1, 26)

def grid_floor(d, u, col=(40, 120, 255), hy=430):
    for i in range(-16, 17): line(d, [(640 + i * 28, hy), (640 + i * 330, 760)], col, 1.5)
    for j in range(14):
        t = ((j + (u * 3) % 1) / 14) ** 2.2; y = hy + t * 330
        line(d, [(0, y), (1280, y)], col, 1.5)
    line(d, [(0, hy), (1280, hy)], (140, 200, 255), 2.5)
