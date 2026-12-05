"""Lay the see-through render over the studio plate, then make post pictures: photo | ours side by side
(1:1 each), and photo over ours stacked.

  python3 kit/match/pair.py <render.png RGBA> <plate.png> <photo.jpg> <out dir>
Settings (environment): SHADOW_GAIN=1 strength of the floor shadow; SHADOW_BLUR=0 softening in pixels at 2048 wide.
For these, render with CAR_MASK=1 so <render>_car.png tells the car from its shadow exactly.
If <render>_shadow.png exists (kit/match/shadow_layer.py: the floor shadow rendered on its own, complete under the
car), the shadow is taken from it instead: density = SHADOW_GAIN x layer ^ SHADOW_CURVE (1), with no halo round
the tyres. It needs <render>_car.png too.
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
G, B = float(os.environ.get("SHADOW_GAIN", 1)), float(os.environ.get("SHADOW_BLUR", 0))
SL = R[:-4] + "_shadow.png"
if os.path.exists(SL) and os.path.exists(R[:-4] + "_car.png"):      # the shadow rendered on its own, complete under the car
    from PIL import ImageFilter
    car = np.asarray(Image.open(R[:-4] + "_car.png").convert("RGBA").resize((W, H), Image.LANCZOS)).astype(np.float32)[..., 3] / 255
    sim = Image.open(SL).convert("RGBA").resize((W, H), Image.LANCZOS).getchannel("A")
    if B > 0:
        sim = sim.filter(ImageFilter.GaussianBlur(B * W / 2048))
    sh = np.clip(G * (np.asarray(sim).astype(np.float32) / 255) ** float(os.environ.get("SHADOW_CURVE", 1)), 0, 1)
    ours = np.clip(r[..., :3] * car[..., None] + p * (1 - car[..., None]) * (1 - sh[..., None]), 0, 1)
elif G != 1 or B > 0:               # the floor shadow is the see-through black part of the render: strengthen / soften it
    from PIL import ImageFilter
    cm = R[:-4] + "_car.png"                # written by render_studio.py with CAR_MASK=1: the car without its shadow
    if os.path.exists(cm):
        car = np.asarray(Image.open(cm).convert("RGBA").resize((W, H), Image.LANCZOS)).astype(np.float32)[..., 3] / 255
        sh = np.clip((a[..., 0] - car) / np.maximum(1 - car, 1e-3), 0, 1)
    else:                                   # guess: the shadow is the pure black see-through part (fails on very dark cars)
        sh = a[..., 0] * (r[..., :3].max(2) < 0.02)
        car = a[..., 0] - sh
    if B > 0:
        sh = np.asarray(Image.fromarray((sh * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(B * W / 2048))).astype(np.float32) / 255
    sh = np.clip(sh * G, 0, 1) * (1 - car)
    ours = np.clip(r[..., :3] * car[..., None] + p * (1 - car[..., None]) * (1 - sh[..., None]), 0, 1)
else:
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
