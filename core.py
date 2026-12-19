"""Film engine: shared core. Scene modules import it and do not edit it.

Contract for a scene module  scenes/<name>.py :
    def render(u, n, **params) -> np.ndarray   # float32, shape (H, W, 3), linear-ish 0..~1.6
        u      : progress inside the shot, 0 <= u < 1  (u = local_frame / n)
        n      : number of frames in the shot
        params : extra keyword args from the timeline entry (e.g. word="ASK")
    Scenes must be deterministic in (u, n, params): seed any randomness from those
    (use core.seeded(...)), never from global state, so chunked parallel renders match.
    Scenes return the picture only. Cut flashes, aberration, scanlines, vignette, grain
    and glitch bands are added by core.post(); do not add them again.
"""
import math, importlib, os, sys, zlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path: sys.path.insert(0, HERE)

W, H, FPS = 1280, 720, 30
S = 2                    # supersampling factor for vector layers
BEAT = 12                # frames per beat (150 BPM at 30 fps)
cx0, cy0 = W / 2, H / 2

# ---------------- fonts ----------------
_ID = "/usr/share/fonts/opentype/inter/"
INTER = _ID + "InterDisplay-Bold.otf"
INTER_BLACK = _ID + "InterDisplay-Black.otf"
INTER_LIGHT = _ID + "InterDisplay-Light.otf"
INTER_REG = _ID + "InterDisplay-Regular.otf"
SERIF = "/usr/share/fonts/truetype/dejavu/DejaVuSerifCondensed-Bold.ttf"
SERIF_REG = "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf"
MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
MONO_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"
MATH = "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf"   # has the math glyphs
_LM = "/usr/share/texmf/fonts/opentype/public/lm/"
LMROMAN = _LM + "lmroman10-regular.otf"   # elegant serif (end title option); check glyph coverage
LMROMAN_BOLD = _LM + "lmroman10-bold.otf"
_fc = {}
def font(path, size):
    k = (path, int(size))
    if k not in _fc:
        try: _fc[k] = ImageFont.truetype(path, max(1, int(size)))
        except OSError: _fc[k] = ImageFont.load_default(max(1, int(size)))   # font not installed: Pillow's built-in face
    return _fc[k]

# ---------------- palette (0..255 tuples for drawing, use col() for float arrays) ----
NAVY = (8, 11, 24)          # near-black navy background
NAVY2 = (14, 20, 42)
CYAN = (90, 220, 255)
ICE = (200, 240, 255)
WHITE = (255, 255, 255)
VIOLET = (165, 120, 255)    # ring / loop accent
VIOLET_HI = (215, 190, 255)
PINK = (255, 70, 110)       # invalid / error accent
GREY = (120, 128, 145)      # bounding circle
GOLD = (255, 200, 60)       # act-1 warm accents
EMBER = (255, 120, 80)
def col(c): return np.array(c, np.float32) / 255.0
def bg(c): return np.broadcast_to(col(c), (H, W, 3)).astype(np.float32).copy()

# ---------------- pixel grids ----------------
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
RR = np.hypot(xx - cx0, yy - cy0)
TH = np.arctan2(yy - cy0, xx - cx0)

def seeded(*keys):
    """deterministic rng from any hashable keys, e.g. seeded('warp', 3)"""
    return np.random.default_rng(zlib.crc32(repr(keys).encode()))

def _smooth_noise(h, w, octaves, seed):
    r = np.random.default_rng(seed); out = np.zeros((h, w), np.float32)
    for o in range(octaves):
        n = 2 ** (o + 2)
        a = r.random((n, n * 2)).astype(np.float32)
        im = Image.fromarray((a * 255).astype(np.uint8)).resize((w, h), Image.BICUBIC)
        out += np.asarray(im, np.float32) / 255 / (1.6 ** o)
    out -= out.min(); out /= out.max(); return out
NOISE = _smooth_noise(512, 1024, 5, 7)    # soft value noise, 512x1024, 0..1
NOISE2 = _smooth_noise(512, 1024, 7, 8)   # more detailed

# ---------------- easing ----------------
def clamp(x, a=0.0, b=1.0): return max(a, min(b, x))
def ease_out(x, p=3): x = clamp(x); return 1 - (1 - x) ** p
def ease_in(x, p=3): x = clamp(x); return x ** p
def ease_io(x): x = clamp(x); return x * x * (3 - 2 * x)
def seg(u, a, b): """0..1 progress of u inside [a,b]""" ; return clamp((u - a) / max(1e-9, b - a))
def snap(u, k=10.0): """scale-snap curve: overshoots to ~1.08 then settles at 1"""; return 1 + 0.35 * math.exp(-u * k) * math.cos(u * k * 1.3) if u > 0 else 1.35

# ---------------- vector layer ----------------
def vec(fn, glow=10, gain=1.0, mode="RGB"):
    """Run fn(d) on a black 2x canvas (coords via P()/helpers are in 1x pixel units),
    downsample, add a two-radius glow. Returns float32 HxWx3 (additive light)."""
    im = Image.new("RGB", (W * S, H * S), (0, 0, 0))
    d = ImageDraw.Draw(im)
    fn(d)
    im = im.reduce(S)
    a = np.asarray(im, np.float32) / 255
    if glow:
        g = np.asarray(im.filter(ImageFilter.GaussianBlur(glow)), np.float32) / 255
        g2 = np.asarray(im.filter(ImageFilter.GaussianBlur(glow * 3.5)), np.float32) / 255
        a = a + g * 0.9 * gain + g2 * 0.7 * gain
    return a

def mask(fn):
    """Same canvas as vec but returns a float HxW coverage mask 0..1 (draw in white)."""
    im = Image.new("L", (W * S, H * S), 0); fn(ImageDraw.Draw(im))
    return np.asarray(im.reduce(S), np.float32) / 255

def glow_of(a, radius=8, gain=1.0):
    """add glow to an existing float image (bloom)"""
    im = Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8))
    g = np.asarray(im.filter(ImageFilter.GaussianBlur(radius)), np.float32) / 255
    g2 = np.asarray(im.filter(ImageFilter.GaussianBlur(radius * 3.5)), np.float32) / 255
    return a + (g * .9 + g2 * .7) * gain

def P(pts): return [(x * S, y * S) for x, y in pts]

def line(d, pts, c, w=2):
    d.line(P(pts), fill=c, width=max(1, int(round(w * S))), joint="curve")

def dashed(d, p0, p1, c, w=1, n=18):
    for i in range(0, n, 2):
        a, b = i / n, (i + 1) / n
        line(d, [(p0[0] + (p1[0] - p0[0]) * a, p0[1] + (p1[1] - p0[1]) * a),
                 (p0[0] + (p1[0] - p0[0]) * b, p0[1] + (p1[1] - p0[1]) * b)], c, w)

def circle(d, cx, cy, r, outline=None, fill=None, w=1):
    d.ellipse([(cx - r) * S, (cy - r) * S, (cx + r) * S, (cy + r) * S],
              outline=outline, fill=fill, width=max(1, int(round(w * S))))

def dot(d, cx, cy, r, c): circle(d, cx, cy, r, fill=c)

def text_width(s, f, sz, sp=0):
    fo = font(f, sz * S)
    return (sum(fo.getlength(ch) for ch in s) + sp * S * (len(s) - 1)) / S if sp else fo.getlength(s) / S

def text(d, xy, s, f, sz, c, anchor="mm", sp=0):
    """Draw text at 1x coords. sp = extra letter tracking in px (centres the run on xy,
    anchor ignored except vertical 'm'). Returns drawn width in px."""
    fo = font(f, sz * S)
    if sp:
        widths = [fo.getlength(ch) for ch in s]
        tot = sum(widths) + sp * S * (len(s) - 1)
        if anchor[0] == "l": x = xy[0] * S
        elif anchor[0] == "r": x = xy[0] * S - tot
        else: x = xy[0] * S - tot / 2
        for ch, wd in zip(s, widths):
            d.text((x, xy[1] * S), ch, font=fo, fill=c, anchor="lm")
            x += wd + sp * S
        return tot / S
    d.text((xy[0] * S, xy[1] * S), s, font=fo, fill=c, anchor=anchor)
    return fo.getlength(s) / S

def halo(cx, cy, R, power=2.0):
    return np.clip(1 - np.hypot(xx - cx, yy - cy) / R, 0, 1) ** power

# ---------------- camera ----------------
def camera(a, zoom=1.0, dx=0.0, dy=0.0, rot=0.0, cx=cx0, cy=cy0):
    """Affine camera move on a finished float frame: zoom about (cx,cy), then shift by
    (dx,dy) px, rotate rot radians. Bilinear. Use for push-ins / drift / punch-ins.
    Prefer rendering vector content at the final transform when possible (sharper)."""
    if zoom == 1 and dx == 0 and dy == 0 and rot == 0: return a
    c, s = math.cos(rot), math.sin(rot)
    # output pixel p -> source q = C + R^-1 (p - C - t) / zoom
    ia, ib = c / zoom, s / zoom
    id_, ie = -s / zoom, c / zoom
    ox = cx - ia * (cx + dx) - ib * (cy + dy)
    oy = cy - id_ * (cx + dx) - ie * (cy + dy)
    im = Image.fromarray(np.clip(a * (255 / 2), 0, 255).astype(np.uint8))  # keep headroom to 2.0
    im = im.transform((W, H), Image.AFFINE, (ia, ib, ox, id_, ie, oy), resample=Image.BILINEAR)
    return np.asarray(im, np.float32) * (2 / 255)

def shake(key, amp, u=None):
    """deterministic (dx, dy) jitter. key: e.g. (scene, frame)."""
    r = seeded("shake", key); return tuple((r.random(2) - .5) * 2 * amp)

def punch(u, n, at=0.0, k=0.06, dur_frames=4):
    """zoom factor for a beat punch-in: 1+k at the hit frame, decaying over dur_frames."""
    f = (u - at) * n
    return 1.0 if f < 0 or f > dur_frames else 1 + k * (1 - f / dur_frames) ** 2

# ---------------- colour grade ----------------
def grade(a, amount, tint=(0.55, 0.85, 1.15), lift=NAVY):
    """Pull a frame toward the film palette. amount 0 = untouched, 1 = full
    navy/cyan grade (luma remapped onto lift -> cyan-white)."""
    if amount <= 0: return a
    l = (a[..., 0] * .3 + a[..., 1] * .55 + a[..., 2] * .15)[..., None]
    g = col(lift) + l * np.array(tint, np.float32)
    return a * (1 - amount) + g * amount

# ---------------- scene registry ----------------
_mods = {}
def scene(name):
    """returns the render function of scenes/<name>.py (reloaded on each process)"""
    if name not in _mods: _mods[name] = importlib.import_module("scenes." + name)
    return _mods[name].render

# ---------------- post ----------------
VIG = (1 - np.clip(RR / 820, 0, 1) ** 2.4 * .75)[..., None].astype(np.float32)
SCAN = (1 - .11 * ((yy.astype(int) % 3) == 0))[..., None].astype(np.float32)

def post(a, gi, li, n, fx=None):
    """gi = global frame, li = frame inside the shot, n = shot length.
    fx (timeline entry options): {'flash': 0..1 white flash on frame 0 (default .25),
      'ab': base aberration px (default 3), 'glitch': prob of a glitch band (default .5),
      'grain': grain amount (default .08), 'whip': whip-blur strength on first 2 frames (0),
      'nopost': True to skip everything but clipping}"""
    fx = fx or {}
    r = np.random.default_rng(1000 + gi)
    a = np.clip(a, 0, 1.6).astype(np.float32)
    if fx.get("nopost"): return (np.clip(a, 0, 1) * 255).astype(np.uint8)
    whip = fx.get("whip", 0)
    if whip and li < 2:
        k = int(whip * (60 if li == 0 else 25))
        if k > 1:
            acc = np.zeros_like(a)
            for i in range(0, k, max(1, k // 8)): acc += np.roll(a, i - k // 2, 1)
            a = acc / len(range(0, k, max(1, k // 8)))
    base = fx.get("ab", 3)
    sh = int(base + (7 if li == 0 else 3 if li == 1 else 0))
    a = np.stack([np.roll(a[..., 0], sh, 1), a[..., 1], np.roll(a[..., 2], -sh, 1)], -1)
    fl = fx.get("flash", .25)
    if li == 0: a = a * (1 + fl) + fl * .3
    elif li == 1: a = a * (1 + fl * .3)
    a = a * VIG * SCAN
    a += (r.random((H, W, 1), dtype=np.float32) - .5) * fx.get("grain", .08)
    if li < 2 and n > 6 and r.random() < fx.get("glitch", .5):
        y = int(r.integers(0, H - 30)); h = int(r.integers(10, 34))
        a[y:y + h] = np.roll(a[y:y + h], int(r.integers(-50, 50)), 1)
    return (np.clip(a, 0, 1) * 255).astype(np.uint8)
