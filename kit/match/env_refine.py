"""One round of correcting a light map rebuilt by env_from_photo.py: compare a render lit by the map with the photo,
and scale every map cell by how far its paint pixels are off (median of photo / render, in linear light), then
smooth. Run render -> refine a few times; it converges on the photo's lighting wherever the 3D shape agrees.

  python3 kit/match/env_refine.py <map.npy> <links.npy> <photo> <render.png (RGBA)> <plate> <out map.npy> <out.hdr> [blur deg=6] [floor=0.03]
"""
import sys
import numpy as np, cv2
env = np.load(sys.argv[1]).astype(np.float32); links = np.load(sys.argv[2])
ph = cv2.imread(sys.argv[3])[..., ::-1].astype(np.float32) / 255
r = cv2.imread(sys.argv[4], cv2.IMREAD_UNCHANGED).astype(np.float32) / 255
pl = cv2.imread(sys.argv[5])[..., ::-1].astype(np.float32) / 255
blur = float(sys.argv[8]) if len(sys.argv) > 8 else 6.0; floor = float(sys.argv[9]) if len(sys.argv) > 9 else 0.03
H, W = env.shape[:2]
lin = lambda c: np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
# links were made at SCALE of the photo; bring both pictures to that size
sx = links[:, 0].max() + 1; sy = links[:, 1].max() + 1
sz = (int(round(ph.shape[1] * (sx / ph.shape[1]))) if False else None)
scale = None
for s in (0.25, 0.5, 1.0):
    if abs(ph.shape[1] * s - (sx)) < ph.shape[1] * s * 0.05 or ph.shape[1] * s >= sx:
        scale = s; break
w, h = int(ph.shape[1] * scale), int(ph.shape[0] * scale)
ph = cv2.resize(ph, (w, h), interpolation=cv2.INTER_AREA)
r = cv2.resize(r, (w, h), interpolation=cv2.INTER_AREA); pl = cv2.resize(pl, (w, h), interpolation=cv2.INTER_AREA)
a = r[..., 3:4]; ours = r[..., 2::-1] * a + pl * (1 - a)
P = lin(ph).mean(2); O = lin(ours).mean(2)
x, y, ex, ey = links.T
ratio = (P[y, x] + 0.002) / (O[y, x] + 0.002)
cell = ey * W + ex
order = np.argsort(cell); cs = cell[order]; rs = ratio[order]
uniq, start = np.unique(cs, return_index=True)
med = np.array([np.median(rs[s:e]) for s, e in zip(start, list(start[1:]) + [len(rs)])])
fac = np.ones(H * W, np.float32); cnt = np.zeros(H * W, np.float32)
fac[uniq] = np.clip(med, 0.2, 5); cnt[uniq] = 1
fac = fac.reshape(H, W); cnt = cnt.reshape(H, W)
k = blur / 360 * W
fb = cv2.GaussianBlur(np.log(fac) * cnt, (0, 0), k); cb = cv2.GaussianBlur(cnt, (0, 0), k)
fac_s = np.exp(np.where(cb > 1e-3, fb / np.maximum(cb, 1e-3), 0))          # spread corrections to nearby cells
env = env * fac_s[..., None]
np.save(sys.argv[6], env)
out = np.repeat(env.mean(2, keepdims=True), 3, 2)
out = cv2.GaussianBlur(np.clip(out, 0, np.percentile(out, 99.5)), (0, 0), k)
out[H // 2 + 2:] = floor
cv2.imwrite(sys.argv[7], out[..., ::-1].astype(np.float32))
print("median correction", round(float(np.median(ratio)), 3), "map mean", round(float(out[:H // 2].mean()), 3))
