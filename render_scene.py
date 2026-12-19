#!/usr/bin/env python3
"""Render one still from one scene module, with the film post treatment.

    python3 render_scene.py <scene> [u] [out.jpg]      # e.g. a1_saturn 0.5 saturn.jpg

u is the progress inside the shot (0 <= u < 1). Scenes are deterministic in (u, n)."""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import core
from PIL import Image

name = sys.argv[1]
u = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
out = sys.argv[3] if len(sys.argv) > 3 else f"{name}_u{u:.2f}.jpg"
n = 90
li = int(u * n)
frame = core.scene(name)(li / n, n)
Image.fromarray(core.post(frame, li, li, n)).save(out, quality=92)
print(out)
