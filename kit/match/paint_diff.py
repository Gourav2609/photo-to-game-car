"""Compare the paint look of a render with the photo it matches: car body only (no livery, glass, wheels or lights),
both blurred so only the broad shading counts. Prints the mean brightness difference (0-255) and, per region, the
photo's and the render's mean brightness and spread.

  python3 kit/match/paint_diff.py <config.json> <render.png (RGBA)>

config.json: {"photo": ..., "plate": ..., "car_mask": ... (kit/match cutout), "livery_mask": ... (optional),
  "exclude": [{"ellipse": [cx, cy, rx, ry, angle]} or {"poly": [[x, y], ...]}],   photo pixels: wheels, lights, glass
  "regions": {"door": [x0, y0, x1, y1], ...}}
"""
import sys, json
import numpy as np, cv2

cfg = json.load(open(sys.argv[1])); render = sys.argv[2]
ph = cv2.imread(cfg["photo"]).astype(np.float32); H, W = ph.shape[:2]
r = cv2.resize(cv2.imread(render, cv2.IMREAD_UNCHANGED).astype(np.float32), (W, H)); a = r[..., 3:4] / 255
pl = cv2.resize(cv2.imread(cfg["plate"]), (W, H)).astype(np.float32)
ours = r[..., :3] * a + pl * (1 - a)
m = cv2.resize(cv2.imread(cfg["car_mask"], 0), (W, H)) > 127
m = cv2.erode(m.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
if cfg.get("livery_mask"):
    liv = cv2.resize(cv2.imread(cfg["livery_mask"], 0), (W, H)) > 30
    m &= ~cv2.dilate(liv.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
cut = np.zeros((H, W), np.uint8)
for e in cfg.get("exclude", []):
    if "ellipse" in e:
        cx, cy, rx, ry, ang = e["ellipse"]; cv2.ellipse(cut, (cx, cy), (rx, ry), ang, 0, 360, 1, -1)
    else:
        cv2.fillPoly(cut, [np.array(e["poly"], np.int32)], 1)
m &= cut == 0
L = lambda im: cv2.GaussianBlur(cv2.cvtColor(np.clip(im, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 12)
lp, lo = L(ph), L(ours)
out = {}
for k, (x0, y0, x1, y1) in cfg.get("regions", {}).items():
    mm = m[y0:y1, x0:x1]
    if mm.sum() < 50:
        continue
    out[k] = [round(float(x), 1) for x in (lp[y0:y1, x0:x1][mm].mean(), lo[y0:y1, x0:x1][mm].mean(),
                                            lp[y0:y1, x0:x1][mm].std(), lo[y0:y1, x0:x1][mm].std())]
print(json.dumps({"mean_abs_diff": round(float(np.abs(lp - lo)[m].mean()), 2),
                  "regions [photo, ours, photo spread, ours spread]": out}))
