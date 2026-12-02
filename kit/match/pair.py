"""Lay the see-through render over the studio plate, then make post pictures: photo | ours side by side
(1:1 each), and photo over ours stacked.

  python3 kit/match/pair.py <render.png RGBA> <plate.png> <photo.jpg> <out dir>
"""
import os, sys
import numpy as np
from PIL import Image

R, PLATE, PHOTO, OUT = sys.argv[1:5]
os.makedirs(OUT, exist_ok=True)
r = np.asarray(Image.open(R).convert("RGBA")).astype(np.float32) / 255
W, H = r.shape[1], r.shape[0]
p = np.asarray(Image.open(PLATE).convert("RGB").resize((W, H), Image.LANCZOS)).astype(np.float32) / 255
a = r[..., 3:4]
ours = np.clip(r[..., :3] * a + p * (1 - a), 0, 1)
ours_im = Image.fromarray((ours * 255).astype(np.uint8))
ours_im.save(os.path.join(OUT, "ours.jpg"), quality=94)
photo = Image.open(PHOTO).convert("RGB").resize((W, H), Image.LANCZOS)

gap = 12
side = Image.new("RGB", (W * 2 + gap, H), (12, 12, 12))
side.paste(photo, (0, 0)); side.paste(ours_im, (W + gap, 0))
side.save(os.path.join(OUT, "pair_side.jpg"), quality=92)
stack = Image.new("RGB", (W, H * 2 + gap), (12, 12, 12))
stack.paste(photo, (0, 0)); stack.paste(ours_im, (0, H + gap))
stack.save(os.path.join(OUT, "pair_stack.jpg"), quality=92)
print("wrote", OUT)
