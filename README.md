# film-engine

A small Python engine for programmatic films: every frame is drawn in code (numpy, Pillow, SciPy), piped to ffmpeg, and given a film look (aberration, scanlines, vignette, grain, glitch bands). No footage, stock or licensed music. It also holds an audio toolchain for narration timing, a sampled-instrument score and a mix, and a set of procedural scenes (a ray-traced Saturn, a moon, an eclipse, a galaxy, a phyllotaxis spiral, a Mandelbrot zoom, a warp, a vortex).

Written by an AI coding agent with Vext Labs, November 2026. It is extracted from a larger private film project; the project-specific films, scripts, brand assets and briefs are not included.

## Layout

| Path | What it is |
|---|---|
| `core.py` | Frame size, palette, fonts, 2x-supersampled vector drawing, camera, the `post` look. Scene contract is in its docstring |
| `lib1.py`, `card_fx.py` | Drawing helpers and bloom or streak effects |
| `scenes/` | Procedural scenes; each has `render(u, n, **params) -> float32 HxWx3` |
| `render_scene.py` | Renders one still of one scene |
| `audio/` | `narration.py` (Kokoro text-to-speech, per-sentence timing), `score.py` (sampled-instrument score and sound design from the timing file), `mix.py` (voice chain, reverb, ducking, limiter, loudness), `audiocheck.py` (loudness and spectrogram checks) |

## Use

```sh
pip install numpy pillow scipy opencv-python       # opencv is used by some scenes
python3 render_scene.py a1_saturn 0.5 saturn.jpg
```

Fonts are set at the top of `core.py` (Inter Display, DejaVu Sans Mono and Serif, Latin Modern) at Linux paths; where one is missing Pillow's built-in face is used.

## Honest limits

- **Partly verified.** All modules compile. One still was rendered after the extraction (`a1_saturn`, on macOS with Pillow's fallback font, so the label glyphs show as boxes). The other scenes (two of them need `opencv-python`) and the whole audio chain were not re-run.
- The `audio/` chain expects a `script.py` of your own (a `NARR` dict of lines per film and a `VOICE` setting; the format is in `narration.py`) and produces `timing/<film>.json`, which `score.py`, `mix.py` and `audiocheck.py` read. The score and mix settings were tuned for a six-episode explainer series, not for general use.
- Nobody listened to the audio chain's output while it was built; it was checked by measurement (loudness, peaks, spectrograms) only.
- The narration step expects the Kokoro model files, and the score the GeneralUser GS soundfont, in the cache folder (`FILM_AUDIO_CACHE`, default `~/.cache/film-engine`); both have their own licences and are not included.
