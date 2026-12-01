"""The kit's other wheel pictures, drawn with numpy (needs numpy, scipy, Pillow):
- tread: near-black rubber with graining, a heat-glazed band in the middle (shiny) and torn matt shoulders with
  rubber marbles; colour + roughness (green channel, as glTF reads it) + normal map
- worn sidewalls: brake dust near the rim, worn printing and flecks, for each lettering strip given
- wheel cover: dished carbon twill with 10 holes, 16 small vents, 10 fasteners and brake dust
- retaining ring: blue-grey ring with 10 oval cut-outs

  python3 -I kit/wheels/make_wear_tex.py <out dir> [tyre_side_*.png ...]

Writes tyre_tread_used.png, tyre_tread_rough.png, tyre_tread_normal.png, wheel_cover.png, wheel_cover_normal.png,
retainer.png, and <strip>_used.png for each sidewall strip given. Tread u = round the tyre, v = across it.
The cover and ring pictures are flat projections centred on the axle: the cover's picture edge = rim radius, the
ring's = 0.075 m on an 18 inch rim (build_wheels.py maps them that way, at any size).

Settings (environment):
  WEAR=used      or WEAR=new: no marbles, faint grain, even matt tread (the file names stay the same)
  SEED=11
  TREAD_W=4096 TREAD_H=512 COVER=2048 RING=512   picture sizes
"""
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
env = os.environ.get
NEW = env("WEAR", "used") == "new"
rng = np.random.default_rng(int(env("SEED", 11)))


def noise(h, w, bv, bu, amp=1.0, wrap=True):
    n = ndimage.gaussian_filter(rng.standard_normal((h, w)).astype(np.float32), (bv, bu),
                                mode="wrap" if wrap else "reflect")
    return n / (n.std() + 1e-6) * amp


def save(arr, name):
    Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8)).save(out / name)
    print("wrote", out / name)


def normal_from_height(hgt, strength):
    gy, gx = np.gradient(hgt)
    n = np.dstack([-gx * strength, -gy * strength, np.ones_like(hgt)])
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    return n * 0.5 + 0.5


# ---- tread
H, W = int(env("TREAD_H", 512)), int(env("TREAD_W", 4096))
f = W / 4096                                          # blur sizes below were tuned at 4096 x 512
v = np.linspace(0, 1, H)[:, None]
edge = np.clip(1 - np.minimum(v, 1 - v) / 0.2, 0, 1)                  # 1 at the shoulders
glaze = np.clip(np.exp(-((v - 0.5) / 0.22) ** 2) * (0.55 + 0.45 * noise(H, W, 14 * f, 90 * f)), 0, 1)
grain = noise(H, W, 0.8 * f, 3.0 * f)                 # torn graining, stretched a little round the tyre
streak = noise(H, W, 1.0 * f, 50 * f, 0.6)
blobs = noise(H, W, 2.2 * f, 2.2 * f)
marble = (blobs > 1.55 - 0.9 * edge) & (edge > 0.05)  # dense at the shoulders, sparse inward
if NEW:
    marble[:] = False; grain *= 0.35; streak *= 0.3; glaze *= 0.0
col = 0.070 + 0.012 * grain + 0.006 * streak - 0.012 * glaze
col = np.where(marble, 0.035 + 0.01 * noise(H, W, 1, 1), col)
rough = np.where(marble, 0.9, np.clip(0.82 + 0.04 * grain - 0.50 * glaze, 0.28, 0.9))
hgt = 0.6 * grain * (1 - glaze * 0.8) + 4.0 * ndimage.gaussian_filter(marble.astype(np.float32), 1.2 * f)
if NEW:
    rough = np.full_like(rough, 0.68); hgt = hgt * 0.3
save(np.dstack([col, col, col * 1.03]), "tyre_tread_used.png")
save(np.dstack([np.zeros_like(rough), rough, np.zeros_like(rough)]), "tyre_tread_rough.png")
save(normal_from_height(hgt, 1.6), "tyre_tread_normal.png")

# ---- worn sidewall strips (bead = bottom row, shoulder = top row)
for p in sys.argv[2:]:
    s = np.asarray(Image.open(p).convert("RGB")).astype(np.float32) / 255
    h, w, _ = s.shape
    g = w / 4096
    vv = np.linspace(1, 0, h)[:, None]
    lum = s.mean(2, keepdims=True)
    printed = (s.max(2, keepdims=True) - s.min(2, keepdims=True) > 0.15) | (lum > 0.3)
    wear = np.clip(0.72 + 0.28 * (noise(h, w, 1.5 * g, 6 * g) > -0.6) + 0.06 * noise(h, w, 0.7 * g, 2 * g),
                   0.55, 1.0)[..., None]
    o = np.where(printed, s * wear + (1 - wear) * 0.08, s)       # printing worn back toward the rubber
    o = o + noise(h, w, 0.7 * g, 1.5 * g, 0.012)[..., None]
    dust = np.clip(1 - vv / 0.4, 0, 1) * (0.06 + 0.03 * noise(h, w, 3 * g, 30 * g))
    fleck = (noise(h, w, 0.6 * g, 0.6 * g) > 2.6) * 0.18
    o = o + (dust + fleck)[..., None] * np.array([0.95, 0.88, 0.78])
    save(o, Path(p).stem + "_used.png")

# ---- carbon wheel cover: centre = axle, edge of the square = rim radius
N = int(env("COVER", 2048))
c_ = N / 2048
yy, xx = np.mgrid[0:N, 0:N]
r = np.hypot(xx - N / 2, yy - N / 2) / (N / 2)
cell = max(2, round(7 * c_))                          # 2x2 twill, ~2 mm tows on an 18 inch rim
i, j = xx // cell, yy // cell
over = ((i + j) // 2 + (i % 2)) % 2
tow = np.where(over, np.sin(np.pi * (xx % cell) / cell), np.sin(np.pi * (yy % cell) / cell))
cov = 0.094 + 0.060 * over + 0.026 * tow + 0.004 * noise(N, N, 2 * c_, 2 * c_, wrap=False)
hgt = 0.6 * tow + 0.3 * over


def ring_of(n, rr, rad, phase=0.0):
    m = np.zeros((N, N), bool); e = np.zeros((N, N), bool)
    for k in range(n):
        a = 2 * np.pi * (k + phase) / n
        cx, cy = N / 2 + rr * N / 2 * np.cos(a), N / 2 + rr * N / 2 * np.sin(a)
        d = np.hypot(xx - cx, yy - cy) / (N / 2)
        m |= d < rad; e |= (d >= rad) & (d < rad * 1.35)
    return m, e


holes, hole_edge = ring_of(10, 0.72, 0.040)
vents, vent_edge = ring_of(16, 0.90, 0.020, 0.25)
fast, fast_edge = ring_of(10, 0.72, 0.018, 0.5)       # small fasteners between the big holes
cov = np.where(hole_edge | vent_edge, 0.10, cov)
cov = np.where(fast_edge, 0.03, cov)
cov = np.where(fast, 0.30 + 0.05 * noise(N, N, 1, 1, wrap=False), cov)
cov = np.where(holes | vents, 0.0, cov)
hgt = np.where(holes | vents, -3.0, hgt) + np.where(fast, 1.5, 0)
dust = 0.02 * np.clip(r - 0.6, 0, 1) / 0.4
fleck = (noise(N, N, 0.8 * c_, 0.8 * c_, wrap=False) > 2.9) * 0.25
c = cov[..., None] + (dust + fleck)[..., None] * np.array([0.9, 0.85, 0.76])
c = np.where((holes | vents)[..., None], 0.0, c)
save(c, "wheel_cover.png")
save(normal_from_height(ndimage.gaussian_filter(hgt, 1.0 * c_), 2.2), "wheel_cover_normal.png")

# ---- retaining ring: centre = axle; radii below are shares of the picture's half-width
M = int(env("RING", 512))
y2, x2 = np.mgrid[0:M, 0:M]
rr = np.hypot(x2 - M / 2, y2 - M / 2) / (M / 2)
aa = np.arctan2(y2 - M / 2, x2 - M / 2)
ret = np.full((M, M, 3), [0.21, 0.27, 0.35]) * (1 + 0.04 * noise(M, M, 1, 1, wrap=False))[..., None]
seg = (aa / (2 * np.pi) * 10) % 1.0
cut = (np.abs(seg - 0.5) < 0.28) & (rr > 0.667) & (rr < 0.880)
ret[cut] = 0.01
rim = (np.abs(seg - 0.5) < 0.31) & (rr > 0.647) & (rr < 0.900) & ~cut
ret[rim] = [0.42, 0.46, 0.52]
save(ret, "retainer.png")
