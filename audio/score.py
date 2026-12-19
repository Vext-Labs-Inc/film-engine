"""Score + sound design for the explainer films, generated from timing/<film>.json.

Everything musical that another film may want to reuse or transpose is DATA at the top of this
file: the series motif, the chord vocabulary, the body progression, the palette.

    python3 score.py <film>      renders the music and sfx buses to build/stems/<film>/score_*.wav
                                 (snd.py runs score + mix end to end)

Rules this file follows (the design rules of the pilot):
  * one motif for the series: it ASKS at the title (minor, ends open on the 2nd), is hinted in the
    gaps of the body, and is ANSWERED on the end card (A major, Picardy third, lands on the tonic);
  * melodic attacks are placed only where the narrator is silent (the timing file gives every line);
  * sustained parts are thinned in 1-4 kHz while she speaks (dynamic band cut on those tracks);
  * harmony changes on segment boundaries, which are on the 75 BPM grid; chords are voice-led;
  * sound design: one soft transition per picture cut, one pitched (harp) note per reveal taken
    from the current chord, weight (taiko/timpani/sub) only on the title and the end card.
Only the GeneralUser GS soundfont and our own synthesis are used.
"""
import os, sys, json, math, itertools
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SR = 44100

# =============================================================================================
# SERIES DATA  (edit here; everything below is generated from it)
# =============================================================================================
KEY_PC = 9                               # A. All pitches below are relative to the key centre.
EPISODE_SHIFT = [0, 2, -3, 5, -2, 3]     # semitones by episode number (ex1 -> 0, ex2 -> +2, ...)
MOTIF_REF = 69                           # motif is written relative to A4
#               (semitones from A4, length in beats)            E    A    B    C      B
MOTIF_ASK = [(-5, .5), (0, 1.0), (2, .5), (3, 1.5), (2, 2.5)]   # asks: minor 3rd, ends on the 2nd
#                                                              E    A    B    C#     B    A
MOTIF_ANSWER = [(-5, .5), (0, 1.0), (2, .5), (4, 1.5), (2, .5), (0, 3.0)]   # answers: major 3rd, home
ANSWER_SPLIT = 3                         # answer = head (pickup into the end cut) + tail (after her last line)
MOTIF_HINT = MOTIF_ASK[:3]               # the head (E A B) is what the body hints with

# chords: root (semitones above the key centre), intervals above the root
CHORDS = {
    "Am": (0, (0, 3, 7)),  "F": (8, (0, 4, 7, 11)),  "C": (3, (0, 4, 7, 14)),  "G": (10, (0, 4, 7)),
    "Dm": (5, (0, 3, 7, 10)), "Esus": (7, (0, 5, 7, 10)), "E": (7, (0, 4, 7, 10)), "A": (0, (0, 4, 7)),
}
TITLE_CHORD = "Am"
BODY_PROG = ["Am", "F", "C", "G", "Dm", "F", "C", "G", "Am", "Dm"]   # cycled over the body beats
LAST_BEAT = ("Esus", "E")                # last body beat: suspended dominant, resolves 4 beats early
END_CHORD = "A"                          # Picardy: the film ends in the major

# palette: name -> GM program, bus, gain dB, pan, lowpass Hz, highpass Hz, reverb send, band duck dB
PALETTE = {
    "piano":   dict(prog=0,   bus="music", gain=4,   pan=-.08, lp=2300, hp=50,  send=.30, bduck=0),
    "celeste": dict(prog=8,   bus="music", gain=-4,  pan=.30,  lp=5000, hp=200, send=.45, bduck=0),
    "strings": dict(prog=49,  bus="music", gain=0,   pan=0,    lp=6500, hp=70,  send=.38, bduck=9),
    "str_hi":  dict(prog=48,  bus="music", gain=-7,  pan=0,    lp=6000, hp=150, send=.42, bduck=9),
    "cello":   dict(prog=42,  bus="music", gain=-5,  pan=.25,  lp=3000, hp=50,  send=.30, bduck=6),
    "bass":    dict(prog=43,  bus="music", gain=-3,  pan=.10,  lp=900,  hp=30,  send=.20, bduck=0),
    "pizz":    dict(prog=45,  bus="music", gain=-9,  pan=-.20, lp=3500, hp=80,  send=.32, bduck=0),
    "harp":    dict(prog=46,  bus="music", gain=-9,  pan=-.35, lp=4500, hp=120, send=.40, bduck=3),
    "choir":   dict(prog=52,  bus="music", gain=-7,  pan=0,    lp=2600, hp=120, send=.50, bduck=9),
    "horn":    dict(prog=60,  bus="music", gain=-5,  pan=-.15, lp=3000, hp=60,  send=.45, bduck=0),
    "timp":    dict(prog=47,  bus="sfx",   gain=-2,  pan=0,    lp=1600, hp=30,  send=.45, bduck=0),
    "taiko":   dict(prog=116, bus="sfx",   gain=-2,  pan=0,    lp=450,  hp=25,  send=.30, bduck=0),
    "reveal":  dict(prog=46,  bus="sfx",   gain=-6,  pan=0,    lp=5500, hp=200, send=.45, bduck=0),
}
REVEAL_RANGE = (72, 92)                  # reveal notes sit above the voice's first formant region
SWELL = dict(prog=119, midi=60, gain=-17, lp=7000, hp=500, send=.55)   # reverse cymbal per cut



# =============================================================================================
# soundfont rendering
# =============================================================================================
def sf2_path():
    d = os.environ.get("FILM_AUDIO_CACHE") or os.path.expanduser("~/.cache/film-engine")
    return os.path.join(d, "GeneralUser-GS", "GeneralUser-GS.sf2")


def _synth(prog, bank=0):
    import tinysoundfont
    s = tinysoundfont.Synth(samplerate=SR); sid = s.sfload(sf2_path())
    s.program_select(0, sid, bank, prog)
    return s


def _gen(s, k):
    if k <= 0: return np.zeros((0, 2), np.float32)
    return np.frombuffer(bytes(s.generate(k)), dtype=np.float32).reshape(-1, 2)


def render_notes(prog, notes, ccs, n, bank=0, legato=False):
    """notes: [(t, midi, vel, dur)], ccs: [(t, cc, val)]. Sample-accurate offline render.
    legato=True: a note that overlaps the previous note of the same pitch is merged into it
    (common tones of voice-led chords are held, not re-bowed)."""
    ev = []
    byp = {}
    for t, m, v, d in sorted(notes):
        lst = byp.setdefault(m, [])
        if legato and lst and t <= lst[-1][0] + lst[-1][2]:
            lst[-1][2] = max(lst[-1][2], t + d - lst[-1][0]); continue
        lst.append([t, v, d])
    for m, lst in byp.items():                     # a re-strike ends the previous note just before it
        for a, b in zip(lst, lst[1:]):
            a[2] = min(a[2], b[0] - a[0] - 0.003)
        for t, v, d in lst:
            i0 = max(0, int(round(t * SR))); i1 = max(i0 + 1, int(round((t + max(d, .02)) * SR)))
            ev.append((i0, 2, "on", m, int(np.clip(v, 1, 127)))); ev.append((i1, 0, "off", m, 0))
    for t, c, val in ccs: ev.append((max(0, int(round(t * SR))), 1, "cc", c, int(val)))
    ev.sort(key=lambda e: (e[0], e[1]))
    s = _synth(prog, bank); out = np.zeros((n, 2), np.float32); pos = 0
    for i, _, kind, a, b in ev:
        i = min(i, n)
        if i > pos: out[pos:i] = _gen(s, i - pos); pos = i
        if kind == "on": s.noteon(0, a, b)
        elif kind == "off": s.noteoff(0, a)
        else: s.control_change(0, a, b)
    if pos < n: out[pos:] = _gen(s, n - pos)
    return out.astype(np.float64)


_ONESHOT = {}
def oneshot(prog, midi, vel, hold, tail=3.0):
    key = (prog, midi, vel, hold, tail)
    if key not in _ONESHOT:
        s = _synth(prog); s.noteon(0, midi, vel); a = _gen(s, int(hold * SR)); s.noteoff(0, midi)
        _ONESHOT[key] = np.concatenate([a, _gen(s, int(tail * SR))]).astype(np.float64)
    return _ONESHOT[key]


# =============================================================================================
# small DSP shared with mix.py
# =============================================================================================
import mix as M


def sub_hit(f=55.0, dur=4.5, glide=1.12):
    """Felt-not-heard sub: sine gliding down onto f, soft 8 ms attack, ~1.1 s decay, plus a quiet
    2nd harmonic so small speakers get a hint of it."""
    t = np.arange(int(dur * SR)) / SR
    fr = f * (1 + (glide - 1) * np.exp(-t / .08)); ph = 2 * np.pi * np.cumsum(fr) / SR
    env = np.clip(t / .008, 0, 1) ** 2 * np.exp(-t / 1.1)
    k = int(.5 * SR); env[-k:] *= M.raised(k)[::-1]
    x = (np.sin(ph) + .2 * np.sin(2 * ph)) * env
    return M.filt(x, M.sos_lp(140, 2))


# =============================================================================================
# timing helpers
# =============================================================================================
class Speech:
    def __init__(self, spans): self.spans = sorted(spans)
    def busy(self, t, pre=0.05, post=0.05):
        return any(a - pre <= t <= b + post for a, b in self.spans)
    def gaps(self, t0, t1, min_len):
        out, cur = [], t0
        for a, b in self.spans:
            if b < t0 or a > t1: continue
            if a - cur >= min_len: out.append((cur, a))
            cur = max(cur, b)
        if t1 - cur >= min_len: out.append((cur, t1))
        return out
    def env01(self, n, att=0.06, rel=0.30, look=0.06):
        c = np.zeros(n // M.CTRL + 1)
        for a, b in self.spans:
            c[int((a - look) * SR / M.CTRL):int(b * SR / M.CTRL) + 1] = 1
        c = M.smooth_ar(c, att, rel)
        return M.to_audio_rate(c, n)


def load_timing(film):
    with open(os.path.join(HERE, "timing", f"{film}.json")) as f: return json.load(f)


def episode_shift(film):
    import re
    m = re.match(r"ex(\d+)", film)
    return EPISODE_SHIFT[(int(m.group(1)) - 1) % len(EPISODE_SHIFT)] if m else 0


# =============================================================================================
# harmony
# =============================================================================================
def chord_pcs(name, shift):
    r, iv = CHORDS[name]; root = (KEY_PC + shift + r) % 12
    return root, [(root + i) % 12 for i in iv]


def voice_chord(name, shift, prev, lo, hi, nv=4):
    """Choose nv notes in [lo, hi] for the chord, minimising total motion from prev."""
    root, pcs = chord_pcs(name, shift); third = pcs[1]
    cands = [m for m in range(lo, hi + 1) if m % 12 in pcs]
    best, bc = None, 1e9
    for combo in itertools.combinations(cands, nv):
        if any(b - a < 2 for a, b in zip(combo, combo[1:])) or combo[-1] - combo[0] > 20: continue
        got = [m % 12 for m in combo]
        if root not in got or third not in got: continue
        cost = (sum(abs(a - b) for a, b in zip(combo, prev)) if prev else abs(np.mean(combo) - (lo + hi) / 2) * nv)
        cost += 3 * (got.count(third) - 1) + (2 if combo[0] % 12 == third else 0)
        if cost < bc: best, bc = combo, cost
    return list(best)


def nearest(pc, target, lo, hi):
    c = [m for m in range(lo, hi + 1) if m % 12 == pc]
    return min(c, key=lambda m: abs(m - target))


# =============================================================================================
# composition
# =============================================================================================
class Track:
    def __init__(self, name, **kw):
        self.name = name; self.p = dict(PALETTE.get(name, {})); self.p.update(kw)
        self.notes, self.ccs, self.auto = [], [], []
    def note(self, t, midi, vel, dur): self.notes.append((t, int(midi), vel, dur))


class Score:
    def __init__(self, T, seed=None):
        self.T = T; self.film = T["film"]; fps = T["fps"]
        self.beat = T["grid_frames"] / fps
        self.dur = T["total_frames"] / fps; self.n = int(round(self.dur * SR))
        self.shift = episode_shift(self.film)
        self.rng = np.random.default_rng(seed if seed is not None else abs(hash(self.film)) % 2 ** 32)
        self.segs = []
        spans = []
        for s in T["segments"]:
            t0 = s["start_frame"] / fps
            lines = [(t0 + l["start_f"] / fps, t0 + l["start_f"] / fps + l["dur_s"]) for l in s["lines"]]
            spans += lines
            self.segs.append(dict(name=s["seg"], t0=t0, t1=t0 + s["frames"] / fps,
                                  reveals=[t0 + r / fps for r in s.get("reveals", [])], lines=lines))
        self.speech = Speech(spans)
        self.tracks = {k: Track(k) for k in PALETTE}
        self.sfx_extra = np.zeros((self.n, 2)); self.sfx_extra_send = np.zeros((self.n, 2))
        self.meta = dict(shift=self.shift, chords=[], motif=[], hints=[], reveals=[], cuts=[])
        self.body = [s for s in self.segs if s["name"].startswith("beat")]

    # ---- humanised note -----------------------------------------------------------------
    def play(self, tr, t, midi, vel, dur, jitter=True):
        if jitter: t = max(0.0, t + float(np.clip(self.rng.normal(0, .005), -.012, .012)))
        v = vel + float(np.clip(self.rng.normal(0, 3), -6, 6))
        self.tracks[tr].note(t, midi, v, dur)

    def clear_vel(self, t, vel, window=.35, drop=8):
        """A melodic attack that lands just before she speaks is played softer."""
        nxt = min((a for a, _ in self.speech.spans if a >= t), default=1e9)
        return vel - drop * max(0.0, 1 - (nxt - t) / window)

    def m(self, semi):                               # motif note -> MIDI
        return MOTIF_REF + self.shift + semi

    # ---- phrase fitting: attacks only where she is silent --------------------------------
    def fit_phrase(self, notes, t0, t_end, grid=0.2, min_gap=0.35, stretches=(1.0, .75, .5)):
        best = None
        for st in stretches:
            placed, prev, nominal = [], None, t0
            for k, (semi, beats) in enumerate(notes):
                want = nominal if prev is None else max(nominal, prev + min_gap * st)
                left = len(notes) - k                # notes still to place, this one included
                if prev is not None and want + (left - 1) * min_gap * st > t_end:
                    want = max(prev + min_gap * .6, prev + (t_end - prev) / left)   # compress evenly
                cand = math.ceil(round(want / grid, 6)) * grid
                while cand <= t_end + 1e-6 and self.speech.busy(cand, pre=.12): cand += grid
                if cand > t_end + 1e-6:              # squeeze the note in before the limit
                    c2 = math.floor(round(t_end / grid, 6)) * grid
                    floor = (prev + min_gap * st) if prev is not None else t0
                    while c2 >= floor and self.speech.busy(c2, pre=.12): c2 -= grid
                    if c2 < floor - 1e-6: break
                    cand = c2
                placed.append((round(cand, 4), semi, beats * st)); prev = cand
                nominal = cand + beats * self.beat * st
                if cand >= t_end - 1e-6: break
            if best is None or len(placed) > len(best[1]): best = (st, placed)
            if len(placed) == len(notes): break
        return best

    def chord_at(self, t):
        for a, b, name in self.meta["chords"]:
            if a - 1e-6 <= t < b: return name
        return self.meta["chords"][-1][2]

    # ---- plan -------------------------------------------------------------------------------
    def plan_harmony(self):
        ch = [(self.segs[0]["t0"], self.segs[0]["t1"], TITLE_CHORD)]
        for i, s in enumerate(self.body):
            if i == len(self.body) - 1:
                split = max(s["t0"] + 2 * self.beat, s["t1"] - 4 * self.beat)
                ch += [(s["t0"], split, LAST_BEAT[0]), (split, s["t1"], LAST_BEAT[1])]
            else:
                ch.append((s["t0"], s["t1"], BODY_PROG[i % len(BODY_PROG)]))
        e = self.segs[-1]; ch.append((e["t0"], self.dur, END_CHORD))
        self.meta["chords"] = [(round(a, 3), round(b, 3), c) for a, b, c in ch]

    def phase(self, i):
        B = len(self.body); return ("early", "mid", "late")[min(2, i * 3 // B)]

    def compose(self):
        self.plan_harmony()
        beat, sh = self.beat, self.shift
        title, end = self.segs[0], self.segs[-1]
        t_release = self.dur - 1.9                   # nothing sustains past this: ring-out to silence

        # ---------- sustained harmony: strings (voice-led), bass floor, choir/hi strings late
        prev = None
        for a, b, name in self.meta["chords"]:
            seg_i = next((i for i, s in enumerate(self.body) if s["t0"] - 1e-6 <= a < s["t1"]), None)
            is_title, is_end = a < title["t1"] - 1e-6, a >= end["t0"] - 1e-6
            root, pcs = chord_pcs(name, sh)
            ph = "end" if is_end else ("title" if is_title else self.phase(seg_i))
            off = min(b + .3, t_release) if not is_end else t_release
            lead = .15 if a > 0 else 0
            # bass floor (all sections): root in the bottom octave, held, re-struck on change
            self.play("bass", a, nearest(root, 33 + sh, 28, 40), 52 if ph in ("title", "end") else 44, off - a, jitter=False)
            if ph == "title": continue               # title: weight + motif alone (bass pedal only)
            lo, hi = (52, 74) if ph in ("early", "mid") else (55, 79)
            v = voice_chord(name, sh, prev, lo, hi, 4); prev = v
            vel = dict(early=50, mid=56, late=64, end=70)[ph]
            for mnote in v: self.play("strings", a - lead, mnote, vel, off - a + lead, jitter=False)
            if ph in ("late", "end"):
                self.play("str_hi", a - lead, v[-1] + 12, vel - 6, off - a + lead, jitter=False)
                for mnote in voice_chord(name, sh, None, 52, 67, 3):
                    self.play("choir", a - lead, mnote, 44 if ph == "late" else 52, off - a + lead, jitter=False)
            if ph == "end":
                self.play("strings", a, nearest(root, 45 + sh, 40, 52), 64, off - a, jitter=False)
        # strings: early beats quieter, a long crescendo across the last beat into the end card
        auto = [(0, -6)]
        for i, s in enumerate(self.body):
            lvl = dict(early=-5, mid=-3, late=-1)[self.phase(i)]
            auto += [(s["t0"] + .01, lvl)]
        lb = self.body[-1]
        auto += [(lb["t1"] - 4 * beat, -1), (lb["t1"] - .05, 3), (end["t0"] + .3, 0)]
        for la, lz in end["lines"]:                  # end card: the bed steps back while she speaks
            auto += [(la - .25, -5), (lz + .05, -5)]
        auto += [(end["lines"][-1][1] + .5, 0) if end["lines"] else (end["t0"] + .4, 0), (self.dur, 0)]
        for k in ("strings", "str_hi", "choir"): self.tracks[k].auto = auto

        # ---------- title: weight + the motif, alone (attacks in her gaps)
        self.hit(title["t0"], big=False)
        st, ph_ = self.fit_phrase(MOTIF_ASK, title["t0"], title["t1"])
        self.meta["motif"].append(dict(where="title", stretch=st, notes=[(t, self.m(s)) for t, s, _ in ph_]))
        for k, (t, s, bl) in enumerate(ph_):
            nxt = ph_[k + 1][0] if k + 1 < len(ph_) else t + bl * beat
            self.play("piano", t, self.m(s), self.clear_vel(t, 46 if k else 50), max(nxt - t + .25, bl * beat))
        # a soft A in the low piano with the hit (the floor of the motif)
        self.play("piano", title["t0"], nearest(KEY_PC + sh, 45, 40, 52), 34, title["t1"])

        # ---------- body
        for i, s in enumerate(self.body):
            ph = self.phase(i); a, b = s["t0"], s["t1"]
            name = self.chord_at(a + .01); root, pcs = chord_pcs(name, sh)
            # a breath of piano on each change (early): low dyad, very soft
            if ph == "early":
                r = nearest(root, 45 + sh, 38, 50)
                self.play("piano", a + .02, r, 30, 3 * beat); self.play("piano", a + .4, r + 7, 26, 3 * beat)
            # mid + late: quiet pizzicato pulse on eighths and a slow cello line
            if ph in ("mid", "late"):
                stop = b - (2 * beat if s is self.body[-1] else 0)
                k, t = 0, a
                while t < stop - 1e-6:
                    nm = self.chord_at(t + .01); r2, p2 = chord_pcs(nm, sh)
                    base = nearest(r2, 50 + sh, 43, 55)
                    pat = [base, base + 7, base + 12, base + 7]
                    self.play("pizz", t, pat[k % 4], 38 if k % 2 == 0 else 30, .3)
                    k += 1; t += beat / 2
                cl = nearest(root, 50 + sh, 45, 57)
                t = a
                while t < b - 1e-6:
                    nm = self.chord_at(t + .01); r2, p2 = chord_pcs(nm, sh)
                    opts = [m for m in range(45, 60) if m % 12 in p2[:3]]
                    cl = min(opts, key=lambda m: (abs(m - cl) if m != cl else 9, abs(m - 52)))
                    self.play("cello", t, cl, 48 if ph == "mid" else 56, min(2 * beat + .2, end["t0"] + .25 - t))
                    t += 2 * beat
            # late: harp arpeggio (quarters, then eighths in the final beat)
            if ph == "late":
                step = beat / 2 if s is self.body[-1] else beat
                t, k = a, 0
                while t < b - 1e-6:
                    nm = self.chord_at(t + .01); r2, p2 = chord_pcs(nm, sh)
                    arp = sorted(m for m in range(57, 80) if m % 12 in p2[:3])
                    self.play("harp", t, arp[k % len(arp)], 30 + min(14, k // 3), 1.2)
                    k += 1; t += step
            # motif hints: the head of the motif in the silences that start inside this beat
            # (a silence may run across the next cut). Three notes if they fit unhurried, else two.
            lim = b - .2 if s is self.body[-1] else self.segs[self.segs.index(s) + 1]["t1"]
            for g0, g1 in self.speech.gaps(a, lim, 0.8):
                if not (a + .05 <= g0 < b): continue     # a gap starting at the cut belongs to the beat before
                if s is self.body[-1] and g1 > b - .5: continue   # the answer's pickup lives there
                for notes, sts in ((MOTIF_HINT, (1.0, .75)), (MOTIF_HINT[:2], (1.0, .75))):
                    st, ph_ = self.fit_phrase(notes, g0 + .08, g1 - .1, stretches=sts)
                    if len(ph_) == len(notes): break
                else: continue
                inst = "celeste" if ph == "early" else "piano"
                octv = 12 if inst == "celeste" else 0
                for k, (t, sm, bl) in enumerate(ph_):
                    self.play(inst, t, self.m(sm) + octv, self.clear_vel(t, 40 if inst == "piano" else 48), 1.6)
                self.meta["hints"].append(dict(seg=s["name"], inst=inst, notes=[(t, self.m(sm) + octv) for t, sm, _ in ph_]))
            # reveals: one harp note each, from the current chord, rising through the beat
            rv = s["reveals"]
            for k, t in enumerate(rv):
                nm = self.chord_at(t); r2, p2 = chord_pcs(nm, sh)
                pool = sorted(m for m in range(*REVEAL_RANGE) if m % 12 in p2)
                if len(rv) <= len(pool):             # rise evenly through the chord
                    j = int(round(k * (len(pool) - 1) / max(1, len(rv) - 1))) if len(rv) > 1 else 0
                    j = min(j, len(pool) - 1) if len(rv) > 2 else k
                else:                                # more reveals than notes: up, then back down
                    cyc = list(range(len(pool))) + list(range(len(pool) - 2, 0, -1)); j = cyc[k % len(cyc)]
                mnote = pool[j]
                tr = self.tracks["reveal"]
                tr.ccs.append((t - .01, 10, 64 + (18 if k % 2 else -18)))
                self.play("reveal", t, mnote, 50, .9, jitter=False)
                self.meta["reveals"].append((round(t, 3), mnote))

        # ---------- build into the end card: timpani roll on the dominant, louder swell
        lb = self.body[-1]
        t, r0 = end["t0"] - 2 * beat, end["t0"] - 2 * beat
        while t < end["t0"] - .06:
            u = (t - r0) / (2 * beat)
            self.play("timp", t, nearest((KEY_PC + sh + 7) % 12, 40, 35, 47), 18 + 46 * u ** 1.5, .3)
            t += .1
        # ---------- transitions: one soft swell landing on every picture cut
        for s in self.segs[1:]:
            self.swell(s["t0"], big=(s is end))

        # ---------- end card: low hit, resolved major chord (above), the motif answered
        self.hit(end["t0"], big=True)
        ph_, st = self.place_answer(end)
        self.meta["motif"].append(dict(where="end", stretch=st, notes=[(t, self.m(s)) for t, s, _ in ph_]))
        for k, (t, s, bl) in enumerate(ph_):
            last = k == len(ph_) - 1
            nxt = ph_[k + 1][0] if not last else self.dur - .2
            self.play("piano", t, self.m(s), self.clear_vel(t, 50 if not last else 46), nxt - t + (.25 if not last else 0))
        # horn doubles the resolution (last three notes) an octave down, after she has finished
        for t, s, bl in ph_[-3:]:
            if not self.speech.busy(t, 0, 0):
                self.play("horn", t, self.m(s) - 12, 44, min(1.2, t_release - t))
        self.play("piano", end["t0"], nearest(KEY_PC + sh, 45, 40, 52) - 12, 34, self.dur - end["t0"] - .2)

    def place_answer(self, end):
        """The answer in two halves. Head (E A B) as a pickup in the silence before the end cut,
        its B landing on the cut with the low hit (the question note, now over the major chord).
        Tail (C# B A) in the silence after her last line, before the ring-out."""
        head, tail = MOTIF_ANSWER[:ANSWER_SPLIT], MOTIF_ANSWER[ANSWER_SPLIT:]
        t0 = end["t0"]; placed, used = [], None
        offs = np.cumsum([0] + [b for _, b in head[:-1]])            # beats from the first head note
        for st in (1.0, .75, .5):
            ts = [t0 - (offs[-1] - o) * self.beat * st for o in offs]
            if all(not self.speech.busy(t, pre=.12) for t in ts[:-1]):
                placed = [(round(t, 4), sm, b * st) for t, (sm, b) in zip(ts, head)]; used = st; break
        if not placed:                                                # no pickup room: start on the cut
            used, placed = self.fit_phrase(head, t0, t0 + 2 * self.beat)
        last_line = max((b for _, b in end["lines"]), default=t0 + self.beat)
        st2, tl = self.fit_phrase(tail, max(last_line + .05, placed[-1][0] + .4), self.dur - 2.2)
        return placed + tl, (used, st2)

    # ---- sound design ----------------------------------------------------------------------
    def hit(self, t, big):
        sh = self.shift; a1 = nearest(KEY_PC + sh, 45, 40, 50)
        self.play("taiko", t, 45, 62 if big else 56, .8, jitter=False)
        self.play("timp", t, a1, 58 if big else 54, .8, jitter=False)      # damped after 0.8 s
        x = sub_hit(55 * 2 ** (sh / 12) if sh <= 2 else 55 * 2 ** ((sh - 12) / 12))
        x *= M.undb(-25 if big else -26)             # sits ~6 dB under the timpani peak
        i = int(t * SR); m = min(len(x), self.n - i)
        self.sfx_extra[i:i + m] += x[:m, None]

    def swell(self, t_cut, big=False):
        """Reverse cymbal whose peak lands on the cut: measured, band-limited, faded at the peak
        so its abrupt sample end never reaches the mix; the room carries it past the cut."""
        p = SWELL
        x = oneshot(p["prog"], p["midi"], 70 if big else 54, 2.5, 0.2)
        env = M.ctrl_env(x, "peak"); pk = int(np.argmax(env) * M.CTRL)
        fade_n = int(.06 * SR)
        y = x[:pk + 1].copy(); y[-fade_n:] *= M.raised(fade_n)[::-1, None]
        y = M.filt(y, M.sos_hp(p["hp"], 2)); y = M.filt(y, M.sos_lp(p["lp"] if not big else 9000, 2))
        y *= M.undb(p["gain"] + (5 if big else 0))
        i = int(round(t_cut * SR)) - len(y) + int(.02 * SR)
        a = max(0, i); y = y[a - i:]; m = min(len(y), self.n - a)
        self.sfx_extra[a:a + m] += y[:m]; self.sfx_extra_send[a:a + m] += y[:m] * p["send"]
        self.meta["cuts"].append(round(t_cut, 3))

    # ---- render ---------------------------------------------------------------------------
    def render(self, log=print):
        n = self.n
        buses = {k: np.zeros((n, 2)) for k in ("music_dry", "music_send", "sfx_dry", "sfx_send")}
        senv = self.speech.env01(n)
        levels = {}
        for name, tr in self.tracks.items():
            if not tr.notes: continue
            p = tr.p
            x = render_notes(p["prog"], tr.notes, tr.ccs, n, legato=name in ("strings", "str_hi", "choir", "bass"))
            if p.get("hp"): x = M.filt(x, M.sos_hp(p["hp"], 2))
            if p.get("lp"): x = M.filt(x, M.sos_lp(p["lp"], 2))
            if tr.auto:
                ts, ds = zip(*sorted(tr.auto)); x *= M.undb(np.interp(np.arange(n) / SR, ts, ds))[:, None]
            if p.get("bduck"): x = M.band_duck(x, senv, p["bduck"])
            pan = p.get("pan", 0); x[:, 0] *= 1 - max(0, pan); x[:, 1] *= 1 + min(0, pan)
            x *= M.undb(p.get("gain", 0))
            bus = p["bus"]
            buses[f"{bus}_dry"] += x; buses[f"{bus}_send"] += x * p.get("send", .3)
            levels[name] = round(M.lufs(x), 1)
        buses["sfx_dry"] += self.sfx_extra; buses["sfx_send"] += self.sfx_extra_send
        levels["sub+swells"] = round(M.lufs(self.sfx_extra), 1)
        self.meta["track_lufs"] = levels
        log("track LUFS (pre-mix): " + ", ".join(f"{k} {v}" for k, v in levels.items()))
        return buses


def note_name(m):
    return ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"][m % 12] + str(m // 12 - 1)


def build(film, log=print):
    T = load_timing(film)
    sc = Score(T, seed=sum(map(ord, film)))
    sc.compose()
    buses = sc.render(log)
    return T, sc, buses


if __name__ == "__main__":
    import soundfile as sf
    film = sys.argv[1]
    T, sc, buses = build(film)
    d = os.path.join(HERE, "build", "stems", film); os.makedirs(d, exist_ok=True)
    for k, x in buses.items(): sf.write(os.path.join(d, f"score_{k}.wav"), np.clip(x, -1, 1).astype(np.float32), SR, subtype="FLOAT")
    for mo in sc.meta["motif"]: print(mo["where"], mo["stretch"], [(t, note_name(m)) for t, m in mo["notes"]])
