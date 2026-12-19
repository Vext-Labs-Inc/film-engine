"""Mix and master: stems in, master out.

    python3 mix.py <film>          (normally called through snd.py)

Signal flow
    voice  : placed from timing/<film>.json -> HP 80 Hz -> de-ess (only if sibilance measures hot)
             -> gentle compression -> level to VOICE_LUFS -> small send to the room
    music  : score.py stereo bus (dry + its own send to the room)
    sfx    : score.py stereo bus (dry + send)
    room   : ONE shared stereo reverb (synthetic decorrelated IR, pre-delay, damped highs).
             It is linear, so each source's return is kept on that source's stem.
    duck   : music (incl. its reverb return) and sfx are ducked by a sidechain envelope taken
             from the voice stem (lookahead, fast-ish attack, ~420 ms release, hold).
    level  : the music+sfx bus gain is solved so the voice sits >= VMD_MIN dB above it during
             every narration line (and VMD_TARGET on average).
    master : ring-out fade at the very end -> loudness to MASTER_LUFS -> true-peak lookahead
             limiter (4x oversampled detection) at TP_CEIL. Iterated until both hold.

Outputs: build/<film>.wav (44.1 kHz stereo 16-bit), build/stems/<film>/{voice,music,sfx}.wav
(scaled by the master gain, pre-limiter, so they sum to the master before the limiter) and
build/stems/<film>/mixdata.npz (duck gains, voice activity) for audiocheck.py.
"""
import os, sys, json
import numpy as np
import soundfile as sf
import pyloudnorm as pyln
from scipy.signal import butter, sosfilt, sosfiltfilt, fftconvolve, resample_poly
from scipy.ndimage import minimum_filter1d, maximum_filter1d, uniform_filter1d

HERE = os.path.dirname(os.path.abspath(__file__))
SR = 44100
CTRL = 441                      # control-rate block: 10 ms

# ---- targets -------------------------------------------------------------------------------
MASTER_LUFS = -16.0
TP_CEIL = -1.8                  # limiter ceiling in dBTP (target <= -1.5 measured by ebur128)
VOICE_LUFS = -18.0              # voice stem alone, before the master gain
VMD_TARGET = 13.0               # voice minus (music+sfx) during speech, mean over lines, dB
VMD_MIN = 11.0                  # ... and per line minimum
DUCK_MUSIC_DB = 7.5
DUCK_SFX_DB = 4.0
VOICE_SEND = 0.07               # voice -> room (music sends are ~0.3-0.5, set per track in score.py)


# ---- basic helpers ------------------------------------------------------------------------
def db(x): return 20 * np.log10(np.maximum(x, 1e-12))
def undb(d): return 10 ** (np.asarray(d) / 20)


def sos_hp(f, order=2): return butter(order, f, "highpass", fs=SR, output="sos")
def sos_lp(f, order=2): return butter(order, f, "lowpass", fs=SR, output="sos")
def sos_bp(f0, f1, order=2): return butter(order, [f0, f1], "bandpass", fs=SR, output="sos")


def filt(x, sos, zero_phase=False):
    f = sosfiltfilt if zero_phase else sosfilt
    return f(sos, x, axis=0)


def stereo(x):
    return np.stack([x, x], 1) if x.ndim == 1 else x


def lufs(x):
    x = stereo(np.asarray(x, float))
    if np.abs(x).max() < 1e-9: return -120.0
    with np.errstate(divide="ignore"):
        v = pyln.Meter(SR).integrated_loudness(x)
    return float(v) if np.isfinite(v) else -120.0


def kweight(x):
    """K-weighting (BS.1770 pre-filter) for level comparisons that should track loudness."""
    m = pyln.Meter(SR); y = np.asarray(x, float)
    for f in m._filters.values(): y = f.apply_filter(y)
    return y


def ctrl_env(x, kind="rms"):
    """Mono control-rate envelope (one value per 10 ms block)."""
    m = x if x.ndim == 1 else np.sqrt((x ** 2).mean(1))
    n = len(m) // CTRL * CTRL
    b = m[:n].reshape(-1, CTRL)
    e = np.sqrt((b ** 2).mean(1)) if kind == "rms" else np.abs(b).max(1)
    if n < len(m): e = np.append(e, np.sqrt((m[n:] ** 2).mean()))
    return e


def smooth_ar(sig, att_s, rel_s, rate=SR / CTRL, up_is_attack=True):
    """Asymmetric one-pole smoother on a control-rate signal. 'attack' applies when the signal
    moves in the up direction (or down, for gain reduction curves)."""
    aa = np.exp(-1 / max(1e-6, att_s * rate)); ar = np.exp(-1 / max(1e-6, rel_s * rate))
    out = np.empty_like(sig); y = sig[0]
    for i, v in enumerate(sig):
        rising = v > y
        a = aa if rising == up_is_attack else ar
        y = a * y + (1 - a) * v; out[i] = y
    return out


def to_audio_rate(c, n):
    """Linear interpolation of a control-rate curve to n samples."""
    t = (np.arange(len(c)) + .5) * CTRL
    return np.interp(np.arange(n), t, c)


def raised(n):
    return .5 - .5 * np.cos(np.linspace(0, np.pi, n))


# ---- reverb ---------------------------------------------------------------------------------
def make_ir(seed=7, length=3.0, predelay=0.024, rt=((150, 2.3), (900, 2.0), (3500, 1.45), (8000, 0.85)),
            er_taps=14, er_span=0.075):
    """Stereo room IR: early reflections + decorrelated exponentially decaying noise whose decay
    time falls with frequency (damped highs). Returns four channels LL, LR, RL, RR (N, 4)."""
    rng = np.random.default_rng(seed)
    n = int(length * SR); t = np.arange(n) / SR
    out = np.zeros((n, 4))
    edges = [0] + [r[0] for r in rt[1:]] + [SR / 2 - 1]
    bands = []
    for i, (fc, rt60) in enumerate(rt):                       # band split of the noise
        lo, hi = edges[i], edges[i + 1]
        if lo <= 0: sos = sos_lp(hi, 4)
        elif hi >= SR / 2 - 1: sos = sos_hp(lo, 4)
        else: sos = sos_bp(lo, hi, 2)
        bands.append((sos, rt60))
    pd = int(predelay * SR)
    for ch in range(4):
        noise = rng.standard_normal(n)
        late = np.zeros(n)
        for sos, rt60 in bands:
            late += sosfiltfilt(sos, noise) * np.exp(-6.9078 * t / rt60)
        onset = np.clip((t - predelay) / 0.05, 0, 1) ** 1.5    # late field builds after pre-delay
        late *= onset
        er = np.zeros(n)
        for k in range(er_taps):                               # sparse early reflections
            d = pd + int(rng.uniform(0.004, er_span) * SR)
            er[d] += rng.choice([-1, 1]) * rng.uniform(.25, 1) * np.exp(-k * .12)
        er = sosfiltfilt(sos_lp(6500, 2), er)
        y = late / np.sqrt((late ** 2).sum()) + er / np.sqrt((er ** 2).sum()) * .55
        out[:, ch] = y
    out[:, 1] *= .45; out[:, 2] *= .45                         # cross terms
    out = sosfilt(sos_hp(110, 2), out, axis=0)                 # keep the room out of the mud
    return out / np.sqrt((out ** 2).sum() / 2)


_IR = None
def room(send):
    """The one shared reverb. send: (n, 2). Returns the wet return (n, 2), same length."""
    global _IR
    if _IR is None: _IR = make_ir()
    s = stereo(send); n = len(s)
    if np.abs(s).max() < 1e-9: return np.zeros((n, 2))
    L = fftconvolve(s[:, 0], _IR[:, 0])[:n] + fftconvolve(s[:, 1], _IR[:, 2])[:n]
    R = fftconvolve(s[:, 0], _IR[:, 1])[:n] + fftconvolve(s[:, 1], _IR[:, 3])[:n]
    return np.stack([L, R], 1) * .5


# ---- dynamics -------------------------------------------------------------------------------
def compressor(x, thr_db=-24, ratio=2.5, att=0.008, rel=0.14, knee=6, makeup=True):
    """Feed-forward RMS compressor on a mono signal, control rate 10 ms + interpolation."""
    e = db(ctrl_env(x)); over = e - thr_db
    gr = np.where(over <= -knee / 2, 0, np.where(over >= knee / 2, over * (1 - 1 / ratio),
                  (1 - 1 / ratio) * (over + knee / 2) ** 2 / (2 * knee)))
    gr = smooth_ar(gr, att, rel)                               # gr rises = more reduction = attack
    g = undb(-to_audio_rate(gr, len(x)))
    y = x * g
    return y, float(np.percentile(gr[e > thr_db - 20], 95)) if (e > thr_db - 20).any() else 0.0


def deess(x, voice_mask, hot_db=-8.0, max_red=6.0, ratio=.6):
    """Split-band de-esser (zero-phase split at 5 kHz). Sibilance is measured as the 5-10 kHz
    band level relative to the loud-speech reference (90th percentile full-band block level).
    It is 'hot' where it comes within hot_db of that reference; only those blocks are reduced,
    by ratio * excess (max max_red). Returns y, sibilance p99 re reference, max reduction."""
    hi = filt(x, sos_hp(5000, 4), True); lo = x - hi
    eh = db(ctrl_env(hi)); ef = db(ctrl_env(x))
    act = voice_mask[:len(eh)] if voice_mask is not None else ef > ef.max() - 40
    ref = np.percentile(ef[act], 90) if act.any() else ef.max()
    rel = eh - ref
    sib99 = float(np.percentile(rel[act], 99)) if act.any() else -60.0
    if sib99 <= hot_db:
        return x, sib99, 0.0
    red = np.clip((rel - hot_db) * ratio, 0, max_red)
    red = smooth_ar(red, 0.002, 0.06)
    y = lo + hi * undb(-to_audio_rate(red, len(x)))
    return y, sib99, float(red.max())


def voice_activity(voice, rel_db=-28.0):
    """Control-rate boolean: voice block RMS within rel_db of the loud speech level."""
    e = db(ctrl_env(voice)); ref = np.percentile(e[e > e.max() - 50], 90)
    return e > ref + rel_db


def duck_gain(voice, depth_db, att=0.035, rel=0.42, hold=0.12, look=0.03):
    """Sidechain duck gain (audio rate) from the voice stem. Lookahead shifts the curve earlier
    so the bed is already moving down when a word starts."""
    e = db(ctrl_env(voice)); ref = np.percentile(e[e > e.max() - 50], 90)
    x = np.clip((e - (ref - 30)) / 12, 0, 1)                   # 0 below ref-30 dB, 1 above ref-18
    x = x * x * (3 - 2 * x)                                    # smoothstep
    hb = max(1, int(hold * SR / CTRL)); x = maximum_filter1d(x, hb * 2 + 1)   # hold (both sides)
    lb = int(look * SR / CTRL); x = np.concatenate([x[lb:], np.zeros(lb)])
    gr = smooth_ar(x * depth_db, att, rel)
    return undb(-to_audio_rate(gr, len(voice))), gr


def band_duck(x, env01, depth_db, lo=1000.0, hi=4000.0):
    """Dynamic band cut: the lo..hi band of x is lowered by depth_db * env01 (audio rate 0..1).
    Zero-phase split so the three bands sum back exactly when env01 == 0."""
    x = stereo(x)
    low = filt(x, sos_lp(lo, 4), True); high = filt(x, sos_hp(hi, 4), True); mid = x - low - high
    g = undb(-depth_db * np.clip(env01, 0, 1))[:, None]
    return low + mid * g + high


def true_peak_limiter(x, ceil_db=TP_CEIL, look_ms=5.0, rel_ms=120.0, os_factor=4):
    """Lookahead brick-wall limiter driven by 4x-oversampled (true-peak) detection.
    Gain = min over the lookahead window of ceil/|peak|, smoothed with a raised-cosine-ish
    moving average (attack = lookahead, so the gain is already down when the peak arrives)
    and an exponential release. A final hard safety clip at the ceiling catches residuals."""
    x = stereo(x); n = len(x); ceil = undb(ceil_db)
    up = resample_poly(x, os_factor, 1, axis=0)
    pk = np.abs(up).max(1).reshape(-1, os_factor).max(1)[:n]
    if len(pk) < n: pk = np.pad(pk, (0, n - len(pk)))
    need = np.minimum(1.0, ceil / np.maximum(pk, 1e-9))        # per-sample required gain
    L = int(look_ms * 1e-3 * SR)
    h = minimum_filter1d(need, 2 * L + 1)                      # min over [i-L, i+L]
    c = np.cumsum(np.concatenate([[0.0], h]))                  # trailing mean over [i-L, i]:
    idx = np.arange(n); lo = np.maximum(0, idx - L)            # every term contains need[i],
    g = (c[idx + 1] - c[lo]) / (idx + 1 - lo)                  # so g <= need everywhere
    g = np.minimum(g, need)
    # release: gain can drop instantly, recovers exponentially
    blk = 16; gb = g[:n // blk * blk].reshape(-1, blk).min(1)
    a = np.exp(-1 / (rel_ms * 1e-3 * SR / blk)); out = np.empty_like(gb); y = 1.0
    for i, v in enumerate(gb):
        y = v if v < y else a * y + (1 - a) * v; out[i] = y
    gr = np.repeat(out, blk); gr = np.concatenate([gr, g[len(gr):]])
    gr = np.minimum(gr, g)
    y = x * gr[:, None]
    # residual safety (inter-sample overs after gain): iterate a couple of times
    for _ in range(3):
        tp = np.abs(resample_poly(y, os_factor, 1, axis=0)).max()
        if tp <= ceil * 1.0001: break
        y *= ceil / tp
    return y, float(db(gr.min()))


# ---- voice ----------------------------------------------------------------------------------
def read_mono(path):
    a, sr = sf.read(path, dtype="float64", always_2d=True); a = a.mean(1)
    if sr != SR:
        from math import gcd
        g = gcd(SR, sr); a = resample_poly(a, SR // g, sr // g)
    return a


def place_voice(T, n):
    """Voice stem (mono) from the timing file, plus the list of absolute line spans."""
    v = np.zeros(n); spans = []
    fps = T["fps"]
    for s in T["segments"]:
        for l in s["lines"]:
            t0 = (s["start_frame"] + l["start_f"]) / fps
            a = read_mono(os.path.join(HERE, l["wav"]))
            i = int(round(t0 * SR)); m = min(len(a), n - i)
            if m <= 0: continue
            fade = min(64, m // 4)
            a = a[:m].copy(); a[:fade] *= raised(fade); a[-fade:] *= raised(fade)[::-1]
            v[i:i + m] += a; spans.append((t0, t0 + m / SR, l["text"]))
    return v, spans


def voice_chain(v):
    v = filt(v, sos_hp(80, 4))                                 # rumble / plosive floor
    act = voice_activity(v)
    v, sib, ds_red = deess(v, act)
    v, comp_gr = compressor(v, thr_db=db(np.percentile(ctrl_env(v)[act], 70)) - 4, ratio=2.5)
    v = v * undb(VOICE_LUFS - lufs(v))
    return v, dict(sibilance_rel_db=round(sib, 1), deess_max_db=round(ds_red, 1), comp_gr95_db=round(comp_gr, 1))


# ---- level solve ------------------------------------------------------------------------------
def line_vmd(voice, bed, spans):
    """Per-line voice minus bed (K-weighted power over the line span), dB."""
    kv = kweight(stereo(voice)); kb = kweight(stereo(bed)); out = []
    for t0, t1, _ in spans:
        a, b = int(t0 * SR), int(t1 * SR)
        pv = (kv[a:b] ** 2).mean(); pb = (kb[a:b] ** 2).mean()
        out.append(10 * np.log10(max(pv, 1e-20) / max(pb, 1e-20)))
    return np.array(out)


# ---- the whole mix --------------------------------------------------------------------------
def mixdown(film, T, music_dry, music_send, sfx_dry, sfx_send, out_dir=None, log=print):
    n = int(round(T["total_frames"] / T["fps"] * SR))
    fit = lambda x: stereo(x)[:n] if len(x) >= n else np.pad(stereo(x), ((0, n - len(x)), (0, 0)))
    music_dry, music_send, sfx_dry, sfx_send = map(fit, (music_dry, music_send, sfx_dry, sfx_send))
    out_dir = out_dir or os.path.join(HERE, "build")
    stem_dir = os.path.join(out_dir, "stems", film); os.makedirs(stem_dir, exist_ok=True)

    vraw, spans = place_voice(T, n)
    v, vinfo = voice_chain(vraw)
    vst = stereo(v)
    voice = vst + room(vst * VOICE_SEND)

    g_m, gr_m = duck_gain(v, DUCK_MUSIC_DB)
    g_s, gr_s = duck_gain(v, DUCK_SFX_DB)
    music = (music_dry + room(music_send)) * g_m[:, None]
    sfx = (sfx_dry + room(sfx_send)) * g_s[:, None]

    # bed level: satisfy both the mean and the per-line minimum voice-over-bed margin
    vmd = line_vmd(voice, music + sfx, spans)
    adj = np.mean(vmd) - VMD_TARGET                            # global bed level from the mean
    bed_gain = undb(adj); music *= bed_gain; sfx *= bed_gain
    ride = np.zeros(n)                                         # then ride the fader down only on
    for it in range(3):                                        # the lines that still fall short
        vmd = line_vmd(voice, music + sfx, spans)
        if vmd.min() >= VMD_MIN: break
        r = np.zeros(n)
        for (t0, t1, _), d in zip(spans, vmd):
            need = VMD_MIN + .4 - d
            if need <= 0: continue
            a, b = int((t0 - .25) * SR), int((t1 + .25) * SR); k = int(.25 * SR)
            shape = np.ones(b - a); shape[:k] = raised(k); shape[-k:] = raised(k)[::-1]
            a0 = max(a, 0); seg = -need * shape[a0 - a:min(b, n) - a]
            r[a0:a0 + len(seg)] = np.minimum(r[a0:a0 + len(seg)], seg)
        gr = undb(r)[:, None]; music *= gr; sfx *= gr; ride += r
    log(f"bed gain {adj:+.1f} dB, ride max {ride.min():.1f} dB; voice-over-bed per line: mean {vmd.mean():.1f}, min {vmd.min():.1f} dB")

    mix = voice + music + sfx
    # ring-out guard: the score already releases everything early; this only ensures digital
    # silence at the last frame (cos^2 over the final 1.4 s)
    k = int(1.4 * SR); fade = np.ones(n); fade[-k:] = np.cos(np.linspace(0, np.pi / 2, k)) ** 2
    mix *= fade[:, None]; voice *= fade[:, None]; music *= fade[:, None]; sfx *= fade[:, None]

    g = undb(MASTER_LUFS - lufs(mix))
    for it in range(4):                                         # loudness -> limiter, iterate
        y, gr = true_peak_limiter(mix * g)
        L = lufs(y)
        if abs(L - MASTER_LUFS) < 0.1: break
        g *= undb(MASTER_LUFS - L)
    log(f"master gain {db(g):+.1f} dB, limiter max GR {gr:.1f} dB, LUFS {L:.2f}")

    y = np.clip(y, -1, 1)
    path = os.path.join(out_dir, f"{film}.wav")
    sf.write(path, y.astype(np.float32), SR, subtype="PCM_16")
    for name, s in (("voice", voice), ("music", music), ("sfx", sfx)):
        sf.write(os.path.join(stem_dir, f"{name}.wav"), np.clip(s * g, -1, 1).astype(np.float32), SR, subtype="PCM_16")
    np.savez_compressed(os.path.join(stem_dir, "mixdata.npz"), duck_music_db=gr_m, duck_sfx_db=gr_s, ride_db=ride[::CTRL],
                        spans=np.array([(a, b) for a, b, _ in spans]), ctrl=CTRL, sr=SR)
    info = dict(voice=vinfo, bed_gain_db=round(float(adj), 2), master_gain_db=round(float(db(g)), 2),
                limiter_max_gr_db=round(gr, 2), lufs_pyln=round(L, 2), n=n)
    with open(os.path.join(stem_dir, "mixinfo.json"), "w") as f: json.dump(info, f, indent=1)
    log(f"wrote {path}  ({n / SR:.3f} s)")
    return path, info


if __name__ == "__main__":
    import snd
    snd.build_new(sys.argv[1])
