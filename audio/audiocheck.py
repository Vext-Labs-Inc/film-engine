"""Measure a finished soundtrack (nobody on this job can hear; this is how we check).

    python3 audiocheck.py <film> [--no-asr]

Reads build/<film>.wav, build/stems/<film>/{voice,music,sfx}.wav (+ mixdata.npz from mix.py) and
timing/<film>.json. Prints a summary and saves build/check/<film>.json plus spectrogram PNGs
(build/check/<film>_master.png, <film>_music.png). Pass/fail flags use the pilot targets.
"""
import os, sys, re, json, subprocess
import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import mix as M

SR = M.SR
TARGET = dict(lufs=(-17.0, -15.0), tp_max=-1.5, vmd_min=10.0, dur_tol_ms=1.0, tail_db=-60.0)
BANDS = [("sub<60", 20, 60), ("low60-250", 60, 250), ("mid250-2k", 250, 2000), ("pres2-6k", 2000, 6000), ("air>6k", 6000, 20000)]


def ebur128(path):
    r = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", path, "-af", "ebur128=peak=true", "-f", "null", "-"],
                       capture_output=True, text=True).stderr
    summ = r[r.rfind("Summary:"):]
    g = lambda pat: float(re.search(pat, summ, re.S).group(1))
    return dict(I=g(r"I:\s+(-?[\d.]+) LUFS"), LRA=g(r"LRA:\s+(-?[\d.]+) LU"), TP=g(r"True peak:\s+Peak:\s+(-?[\d.inf]+) dBFS"))


def spectrogram(path, png, title):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", path, "-lavfi",
                    "showspectrumpic=s=1600x700:legend=1:fscale=log:scale=log:color=intensity:drange=90:start=20:stop=20000",
                    png], check=True)
    return png


def band_balance(x):
    from scipy.signal import welch
    m = M.stereo(x).mean(1)
    f, p = welch(m, SR, nperseg=8192)
    tot = p[(f >= 20)].sum()
    return {name: round(float(10 * np.log10(max(p[(f >= a) & (f < b)].sum(), 1e-20) / tot)), 1) for name, a, b in BANDS}


def klevel(p):                                  # mean K-weighted power -> LUFS-like dB
    return float(-0.691 + 10 * np.log10(max(p, 1e-20)))


def block_power(x):
    k = M.kweight(M.stereo(x)); n = len(k) // M.CTRL * M.CTRL
    return (k[:n] ** 2).sum(1).reshape(-1, M.CTRL).mean(1)


def wer(ref, hyp):
    norm = lambda s: re.sub(r"[^a-z0-9' ]", " ", s.lower().replace("’", "'")).split()
    r, h = norm(ref), norm(hyp)
    d = np.zeros((len(r) + 1, len(h) + 1), int); d[:, 0] = range(len(r) + 1); d[0, :] = range(len(h) + 1)
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (r[i - 1] != h[j - 1]))
    return d[-1, -1] / max(1, len(r)), len(r)


def clicks(x, thr_db=18.0):
    """Count isolated high-frequency transients: 1 ms blocks of the >6 kHz band that jump more
    than thr_db above the median of the surrounding 60 ms. Meant for music/sfx stems."""
    from scipy.ndimage import median_filter
    h = M.filt(M.stereo(x).mean(1), M.sos_hp(6000, 4)); b = 44
    n = len(h) // b * b; e = np.abs(h[:n]).reshape(-1, b).max(1)
    med = median_filter(e, 61) + 1e-6
    hot = (M.db(e) - M.db(med) > thr_db) & (M.db(e) > -50)
    return int(hot.sum()), [round(i * b / SR, 3) for i in np.where(hot)[0][:10]]


def check(film, asr=True):
    B = os.path.join(HERE, "build"); C = os.path.join(B, "check"); os.makedirs(C, exist_ok=True)
    master = os.path.join(B, f"{film}.wav"); sd = os.path.join(B, "stems", film)
    T = json.load(open(os.path.join(HERE, "timing", f"{film}.json")))
    x, sr = sf.read(master, dtype="float64", always_2d=True); assert sr == SR
    raw, _ = sf.read(master, dtype="int16", always_2d=True)
    st = {k: sf.read(os.path.join(sd, f"{k}.wav"), dtype="float64", always_2d=True)[0] for k in ("voice", "music", "sfx")}
    R = dict(film=film)

    e = ebur128(master); R.update(lufs_I=e["I"], lra=e["LRA"], true_peak_dbtp=e["TP"])
    R["sample_peak_dbfs"] = round(float(M.db(np.abs(x).max())), 2)
    R["clipped_samples"] = int(((raw >= 32767) | (raw <= -32768)).sum())
    want = T["total_frames"] / T["fps"]
    R["duration_s"] = len(x) / SR; R["duration_target_s"] = want; R["duration_err_ms"] = round((len(x) / SR - want) * 1000, 3)
    R["stem_lufs"] = {k: round(M.lufs(v), 1) for k, v in st.items()}
    R["dc_offset"] = [round(float(v), 6) for v in x.mean(0)]
    R["tail_100ms_peak_dbfs"] = round(float(M.db(np.abs(x[-int(.1 * SR):]).max())), 1)

    # voice vs bed, measured only where the voice is active (from the voice stem itself)
    pv, pb = block_power(st["voice"]), block_power(st["music"] + st["sfx"])
    pm = block_power(st["music"])
    act = M.voice_activity(st["voice"])[:len(pv)]
    R["voice_active_s"] = round(act.sum() * M.CTRL / SR, 1)
    R["voice_minus_bed_during_speech_db"] = round(klevel(pv[act].mean()) - klevel(pb[act].mean()), 1)
    # per narration line (timing file spans)
    spans = []
    for s in T["segments"]:
        for l in s["lines"]:
            t0 = (s["start_frame"] + l["start_f"]) / T["fps"]; spans.append((t0, t0 + l["dur_s"], l["text"]))
    per = []
    for a, b, txt in spans:
        i, j = int(a * SR / M.CTRL), int(b * SR / M.CTRL)
        per.append((round(klevel(pv[i:j].mean()) - klevel(pb[i:j].mean()), 1), round(a, 2), txt[:40]))
    R["voice_minus_bed_per_line"] = dict(min=min(p[0] for p in per), median=float(np.median([p[0] for p in per])),
                                         worst=sorted(per)[:4])
    # music in the gaps: blocks inside the film that are not speech (with 300 ms guard)
    guard = int(.3 * SR / M.CTRL)
    from scipy.ndimage import binary_dilation
    near = binary_dilation(act, np.ones(2 * guard + 1, bool))
    gap = ~near; gap[-int(2.5 * SR / M.CTRL):] = False
    R["gap_s"] = round(gap.sum() * M.CTRL / SR, 1)
    R["music_level_speech_lufs"] = round(klevel(pm[act].mean()), 1)
    R["music_level_gaps_lufs"] = round(klevel(pm[gap].mean()), 1) if gap.any() else None
    R["voice_level_speech_lufs"] = round(klevel(pv[act].mean()), 1)
    # midrange thinning of the music under speech: 1-4 kHz band vs the whole music stem
    mb = M.filt(M.stereo(st["music"]), M.sos_bp(1000, 4000, 2)); nb = len(mb) // M.CTRL * M.CTRL
    pmb = (mb[:nb] ** 2).sum(1).reshape(-1, M.CTRL).mean(1); pmm = (M.stereo(st["music"])[:nb] ** 2).sum(1).reshape(-1, M.CTRL).mean(1)
    rel = lambda msk: round(float(10 * np.log10(pmb[msk[:len(pmb)]].mean() / pmm[msk[:len(pmm)]].mean())), 1)
    R["music_1k4k_share_db"] = dict(speech=rel(act), gaps=rel(gap) if gap.any() else None)

    # ducking actually applied (gain curves saved by mix.py)
    md = np.load(os.path.join(sd, "mixdata.npz"))
    dm, ds = md["duck_music_db"][:len(act)], md["duck_sfx_db"][:len(act)]
    R["duck_music_db"] = dict(speech_median=round(float(np.median(dm[act[:len(dm)]])), 1),
                              speech_p90=round(float(np.percentile(dm[act[:len(dm)]], 90)), 1),
                              gaps_median=round(float(np.median(dm[gap[:len(dm)]])), 1) if gap.any() else None)
    R["duck_sfx_db_speech_median"] = round(float(np.median(ds[act[:len(ds)]])), 1)
    # full recovery: in each speech-free stretch longer than 1.0 s, the reduction reaches < 1 dB
    runs, cur = [], None
    for i, v in enumerate(~act[:len(dm)]):
        if v and cur is None: cur = i
        if not v and cur is not None: runs.append((cur, i)); cur = None
    long_runs = [(a, b) for a, b in runs if (b - a) * M.CTRL / SR > 1.0]
    R["duck_recovers_in_long_gaps"] = f"{sum(dm[a:b].min() < 1.0 for a, b in long_runs)}/{len(long_runs)}"

    # silence inside the film
    env = M.db(M.ctrl_env(x, "peak")); quiet = env < -55
    sil, cur = [], None
    for i, q in enumerate(np.append(quiet, False)):
        if q and cur is None: cur = i
        if not q and cur is not None:
            if (i - cur) * M.CTRL / SR > 1.5: sil.append((round(cur * M.CTRL / SR, 2), round(i * M.CTRL / SR, 2)))
            cur = None
    R["silences_over_1.5s"] = [s for s in sil if s[1] < len(x) / SR - .05]
    R["clicks_music"], R["clicks_music_at"] = clicks(st["music"])
    R["clicks_sfx"], R["clicks_sfx_at"] = clicks(st["sfx"])
    R["band_balance_db"] = dict(master=band_balance(x), music=band_balance(st["music"]), voice=band_balance(st["voice"]))

    R["spectrograms"] = [spectrogram(master, os.path.join(C, f"{film}_master.png"), "master"),
                         spectrogram(os.path.join(sd, "music.wav"), os.path.join(C, f"{film}_music.png"), "music")]

    if asr:
        try:
            from faster_whisper import WhisperModel
            wm = WhisperModel("base.en", device="cpu", compute_type="int8", cpu_threads=4)
            from scipy.signal import resample_poly
            as16 = lambda a: resample_poly(M.stereo(a).mean(1), 160, 441).astype(np.float32)   # 44.1k -> 16k
            segs, _ = wm.transcribe(as16(x), language="en", beam_size=5, vad_filter=False)
            hyp = " ".join(s.text for s in segs)
            ref = " ".join(t for _, _, t in spans)
            w, nw = wer(ref, hyp)
            # the same on the dry voice stem, to separate mix masking from TTS/ASR errors
            segs2, _ = wm.transcribe(as16(st["voice"]), language="en", beam_size=5, vad_filter=False)
            w2, _ = wer(ref, " ".join(s.text for s in segs2))
            R["asr"] = dict(model="faster-whisper base.en int8", wer_master=round(float(w), 3), wer_voice_stem=round(float(w2), 3), ref_words=nw, hyp=hyp.strip())
        except Exception as ex:
            R["asr"] = dict(error=repr(ex))

    ok = dict(lufs=TARGET["lufs"][0] <= R["lufs_I"] <= TARGET["lufs"][1], true_peak=R["true_peak_dbtp"] <= TARGET["tp_max"],
              clipping=R["clipped_samples"] == 0, duration=abs(R["duration_err_ms"]) <= TARGET["dur_tol_ms"],
              voice_over_bed=R["voice_minus_bed_during_speech_db"] >= TARGET["vmd_min"],
              voice_over_bed_every_line=R["voice_minus_bed_per_line"]["min"] >= TARGET["vmd_min"],
              tail_silent=R["tail_100ms_peak_dbfs"] < TARGET["tail_db"], no_long_silence=not R["silences_over_1.5s"],
              dc=max(abs(v) for v in R["dc_offset"]) < 1e-3, no_clicks=R["clicks_music"] + R["clicks_sfx"] == 0)
    R["pass"] = ok
    with open(os.path.join(C, f"{film}.json"), "w") as f: json.dump(R, f, indent=1, default=str)
    return R


def show(R):
    p = R["pass"]; f = lambda k: "ok " if p[k] else "FAIL"
    print(f"[{f('lufs')}] integrated {R['lufs_I']} LUFS   LRA {R['lra']} LU")
    print(f"[{f('true_peak')}] true peak {R['true_peak_dbtp']} dBTP   sample peak {R['sample_peak_dbfs']} dBFS   [{f('clipping')}] clipped {R['clipped_samples']}")
    print(f"[{f('duration')}] duration {R['duration_s']:.4f} s vs {R['duration_target_s']:.4f} s ({R['duration_err_ms']} ms)")
    print(f"       stems LUFS {R['stem_lufs']}")
    print(f"[{f('voice_over_bed')}] voice over music+sfx during speech {R['voice_minus_bed_during_speech_db']} dB "
          f"[{f('voice_over_bed_every_line')}] per line min {R['voice_minus_bed_per_line']['min']} median {R['voice_minus_bed_per_line']['median']}")
    print(f"       worst lines {R['voice_minus_bed_per_line']['worst']}")
    print(f"       music level: speech {R['music_level_speech_lufs']}  gaps {R['music_level_gaps_lufs']}  (voice {R['voice_level_speech_lufs']}); gap time {R['gap_s']} s")
    print(f"       music 1-4 kHz share of music energy: {R['music_1k4k_share_db']} dB (speech vs gaps)")
    print(f"       duck music {R['duck_music_db']}  sfx {R['duck_sfx_db_speech_median']} dB; recovers in long gaps {R['duck_recovers_in_long_gaps']}")
    print(f"[{f('tail_silent')}] last 100 ms peak {R['tail_100ms_peak_dbfs']} dBFS  [{f('no_long_silence')}] silences {R['silences_over_1.5s']}  [{f('dc')}] DC {R['dc_offset']}")
    print(f"[{f('no_clicks')}] HF transients music {R['clicks_music']} {R['clicks_music_at']}  sfx {R['clicks_sfx']} {R['clicks_sfx_at']}")
    for k, v in R["band_balance_db"].items(): print(f"       balance {k:6s} {v}")
    if "asr" in R:
        a = R["asr"]; print("       ASR", {k: v for k, v in a.items() if k != "hyp"})
    print("       spectrograms", R["spectrograms"])


if __name__ == "__main__":
    show(check(sys.argv[1], asr="--no-asr" not in sys.argv))
