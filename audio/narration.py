"""Generate narration for one film, measure it, write timing/<film>.json.

    python3 narration.py <film>

Reads script.NARR[film] / script.VOICE. Each sentence is synthesised on its own (Kokoro), trimmed,
resampled to 44.1 kHz mono and saved to build/vo/<film>/<seg>_<i>.wav. Word starts come from
faster-whisper (fallback: proportional to character position). Output: timing/<film>.json, the
contract read by the score/mix code.
"""
import os, sys, re, json, math, hashlib, subprocess
import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import script

FPS, GRID, SR = 30, 24, 44100
LEAD = dict(title=44, beat=10, end=14)          # frames
TAIL = dict(title=.35, beat=.4, end=4.2)        # seconds
MINF = dict(title=72, beat=0, end=120)
GAP_S, THRESH_DB, PAD_S = .22, -45.0, .03


def cache_dir():
    return os.environ.get("FILM_AUDIO_CACHE") or os.path.expanduser("~/.cache/film-engine")


NUMW = {"1": "one", "2": "two", "3": "three"}
def norm(w):
    n = re.sub(r"[^a-z0-9]", "", w.lower())
    return NUMW.get(n, n)


def voice_style(k, name):
    """name may be 'af_heart' or a blend like '0.6 af_bella + 0.4 af_nicole'."""
    if "+" not in name and " " not in name.strip():
        return name
    mix = 0
    for part in name.split("+"):
        w, v = part.split()
        mix = mix + float(w) * k.get_voice_style(v)
    return mix


def trim(a, sr):
    thr = 10 ** (THRESH_DB / 20)
    idx = np.where(np.abs(a) > thr)[0]
    if len(idx) == 0:
        return a
    pad = int(PAD_S * sr)
    return a[max(0, idx[0] - pad): idx[-1] + 1 + pad]


def resample44(a, sr):
    if sr == SR:
        return a
    from math import gcd
    from scipy.signal import resample_poly
    g = gcd(SR, sr)
    return resample_poly(a, SR // g, sr // g)


def pitch_shift(a, sr, factor):
    """HANDOFF recipe (loudnorm omitted: it is per-sentence unsafe; the mix normalises)."""
    tmp_in, tmp_out = os.path.join(HERE, "build", "_p_in.wav"), os.path.join(HERE, "build", "_p_out.wav")
    sf.write(tmp_in, a, sr, subtype="FLOAT")
    af = f"asetrate={sr * factor:.2f},aresample=44100,atempo={1 / factor:.5f},highshelf=f=6500:g=-4,acompressor=threshold=-20dB:ratio=2:attack=10:release=120"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", tmp_in, "-af", af, "-ar", "44100", "-ac", "1", "-c:a", "pcm_f32le", tmp_out], check=True)
    out, osr = sf.read(tmp_out, dtype="float32")
    return out, osr


_whisper = [None, False]
def get_whisper():
    if not _whisper[1]:
        _whisper[1] = True
        try:
            from faster_whisper import WhisperModel
            _whisper[0] = WhisperModel("base.en", device="cpu", compute_type="int8")
        except Exception as e:
            print("WARNING: faster-whisper unavailable (%s); using proportional alignment" % e)
    return _whisper[0]


def proportional(text, dur):
    words, out = text.split(), []
    for m in re.finditer(r"\S+", text):
        out.append(dict(w=m.group(), t=round(m.start() / max(1, len(text)) * dur, 3)))
    return out, "proportional"


def align(text, wav, dur):
    m = get_whisper()
    if m is None:
        return proportional(text, dur)
    try:
        a, sr = sf.read(wav, dtype="float32")
        from scipy.signal import resample_poly
        a = np.ascontiguousarray(resample_poly(a, 160, 441), dtype=np.float32)   # 44.1k -> 16k, avoids av decode
        segs, _ = m.transcribe(a, word_timestamps=True, language="en", beam_size=5, condition_on_previous_text=False)
        words = [dict(w=w.word.strip(), t=round(max(0.0, w.start), 3)) for s in segs for w in s.words]
        if not words:
            raise RuntimeError("no words")
        return words, "whisper"
    except Exception as e:
        print("WARNING: whisper failed on %r (%s); proportional" % (text, e))
        return proportional(text, dur)


def synth(k, text, vname, speed, pitch, path):
    h = hashlib.sha1(json.dumps([text, vname, speed, pitch, "v2"]).encode()).hexdigest()
    side = path[:-4] + ".json"
    if os.path.exists(path) and os.path.exists(side):
        try:
            d = json.load(open(side))
            if d.get("hash") == h:
                if d.get("align") != "whisper" and get_whisper() is not None:
                    d["words"], d["align"] = align(text, path, d["dur_s"]); json.dump(d, open(side, "w"))
                return d
        except Exception:
            pass
    a, sr = k.create(text, voice=voice_style(k, vname), speed=speed, lang="en-us")
    a = np.asarray(a, dtype=np.float32)
    if pitch != 1.0:
        a, sr = pitch_shift(a, sr, pitch)
    a = trim(a, sr)
    a = resample44(a, sr).astype(np.float32)
    pk = float(np.max(np.abs(a))) if len(a) else 0
    if pk > .97:
        a = a * (.97 / pk)
    sf.write(path, a, SR, subtype="PCM_16")
    dur = len(a) / SR
    words, method = align(text, path, dur)
    d = dict(hash=h, dur_s=dur, words=words, align=method)
    json.dump(d, open(side, "w"))
    return d


def find_cues(cues, lines):
    """lines: list of (start_f, text, words). Returns reveal frames (relative to seg start)."""
    stream = []   # (norm, nextnorm, line_idx, t)
    for li, (sf_, text, words) in enumerate(lines):
        for wi, w in enumerate(words):
            nxt = norm(words[wi + 1]["w"]) if wi + 1 < len(words) else ""
            stream.append((norm(w["w"]), nxt, li, w["t"]))
    out, pos = [], 0
    for cue in cues:
        c = norm(cue); hit = None
        for j in range(pos, len(stream)):
            n, nxt, li, t = stream[j]
            if not n:
                continue
            ok = n.startswith(c) or (len(n) >= 3 and c.startswith(n)) or (c == "os" and n == "o" and nxt == "s")
            if ok:
                hit = j; break
        if hit is None:
            # fallback: char position of cue word in sentence text, searching all lines after pos
            fr = None
            for li, (sf_, text, words) in enumerate(lines):
                m = re.search(r"\b" + re.escape(cue) + r"", text, re.I)
                if m and (fr is None):
                    est = m.start() / max(1, len(text)) * (words[-1]["t"] + .3 if words else 1)
                    fr = sf_ + round(est * FPS) - 3
            if fr is None:
                fr = (out[-1] + 12) if out else 8
            print("WARNING: cue %r not found in word stream; estimated frame %d" % (cue, fr))
            out.append(fr)
            continue
        n, nxt, li, t = stream[hit]
        out.append(lines[li][0] + round(t * FPS) - 3)
        pos = hit + 1
    fixed = []
    for i, r in enumerate(out):
        r = max(r, 8)
        if fixed and r < fixed[-1] + 6:
            r = fixed[-1] + 6
        fixed.append(r)
    return fixed


def main(film):
    N = script.NARR[film]; V = script.VOICE
    from kokoro_onnx import Kokoro
    cd = cache_dir()
    k = Kokoro(os.path.join(cd, "kokoro-v1.0.onnx"), os.path.join(cd, "voices-v1.0.bin"))
    vdir = os.path.join(HERE, "build", "vo", film); os.makedirs(vdir, exist_ok=True)
    segs_in = [("title", "title", N["title"])] + [("beat%d" % i, "beat", b) for i, b in enumerate(N["beats"])] + [("end", "end", N["end"])]
    segs, cur, methods = [], 0, set()
    print("%-7s %-5s %6s  %s" % ("seg", "line", "dur_s", "text"))
    for name, kind, d in segs_in:
        lines, f_cursor = [], LEAD[kind] / FPS
        for i, text in enumerate(d["vo"]):
            wav = os.path.join(vdir, "%s_%d.wav" % (name, i))
            r = synth(k, text, V["name"], V["speed"], V["pitch"], wav)
            methods.add(r["align"])
            lines.append(dict(text=text, wav="build/vo/%s/%s_%d.wav" % (film, name, i), start_f=round(f_cursor * FPS),
                              dur_s=round(r["dur_s"], 3), words=r["words"]))
            print("%-7s %-5d %6.2f  %s" % (name, i, r["dur_s"], text[:70]))
            f_cursor += r["dur_s"] + GAP_S
        end_s = f_cursor - GAP_S + TAIL[kind]
        fr = max(MINF[kind], math.ceil(end_s * FPS / GRID - 1e-9) * GRID)
        rev = []
        if kind == "beat":
            rev = find_cues(d["cues"], [(l["start_f"], l["text"], l["words"]) for l in lines])
            if rev and rev[-1] >= fr - 6:
                print("WARNING: %s last reveal %d is within 6 frames of segment end %d" % (name, rev[-1], fr))
        segs.append(dict(seg=name, start_frame=cur, frames=fr, reveals=rev, lines=lines))
        cur += fr
    align_m = "whisper" if methods == {"whisper"} else "proportional"
    if len(methods) > 1:
        print("WARNING: mixed alignment methods", methods)
    out = dict(film=film, fps=FPS, grid_frames=GRID, voice=V, align=align_m, total_frames=cur, segments=segs)
    os.makedirs(os.path.join(HERE, "timing"), exist_ok=True)
    json.dump(out, open(os.path.join(HERE, "timing", film + ".json"), "w"), indent=1)
    print("\n%-7s %6s %6s  reveals" % ("seg", "frames", "sec"))
    for s in segs:
        print("%-7s %6d %6.2f  %s" % (s["seg"], s["frames"], s["frames"] / FPS, s["reveals"]))
    print("TOTAL   %6d %6.2f s   align=%s" % (cur, cur / FPS, align_m))


if __name__ == "__main__":
    main(sys.argv[1])
