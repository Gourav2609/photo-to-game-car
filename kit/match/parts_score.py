"""Score a photo-matched render part by part. The car is divided into named parts outlined on the photo (door,
bonnet, handle, splitter, ...); each part of each render is compared with the same part of the photo, so the
worst part is known by name and a fix can be checked on the part it was meant for.

  python3 kit/match/parts_score.py <parts.json> <render.png (RGBA)> [<render2.png> ...] [--sheet out.jpg] [--json out.json]

parts.json: {"photo": ..., "plate": ... (background the render is laid over),
  "parts": [{"name": "door upper", "poly": [[x, y], ...]} or {"name": "front wheel", "ellipse": [cx, cy, rx, ry, angle]}]}
  (photo pixels)
Per part and render it prints:
  light    mean difference in brightness from the photo, broad shading only (0-255; lower is better)
  bias     the same difference with its sign, in the --json output: above 0 = ours is brighter than the photo
  rough    how much more fine detail ours has than the photo (1.0 = the same; 2.0 = twice as busy: lumps, flecks)
  match    how well the pattern of light and dark follows the photo's (1 = same, 0 = unrelated)
  score    one number from the three (lower is better); parts are listed worst first by the LAST render given
With --sheet it writes the photo and each render side by side for every part, worst first.
"""
import sys, json
import numpy as np, cv2

args = sys.argv[1:]
opt = {}
for k in ("--sheet", "--json"):
    if k in args:
        i = args.index(k); opt[k] = args[i + 1]; del args[i:i + 2]
cfg = json.load(open(args[0])); renders = args[1:]
ph = cv2.imread(cfg["photo"]).astype(np.float32); H, W = ph.shape[:2]
pl = cv2.resize(cv2.imread(cfg["plate"]), (W, H)).astype(np.float32)


def laid(path):
    r = cv2.resize(cv2.imread(path, cv2.IMREAD_UNCHANGED).astype(np.float32), (W, H))
    if r.shape[2] == 4:
        a = r[..., 3:4] / 255; return r[..., :3] * a + pl * (1 - a)
    return r[..., :3]


def lum(im):
    return im @ np.array([0.114, 0.587, 0.299], np.float32)


def part_mask(p):
    m = np.zeros((H, W), np.uint8)
    if "poly" in p:
        cv2.fillPoly(m, [np.array(p["poly"], np.int32)], 255)
    else:
        cx, cy, rx, ry, ang = p["ellipse"]; cv2.ellipse(m, (int(cx), int(cy)), (int(rx), int(ry)), ang, 0, 360, 255, -1)
    return m > 0


def measures(L):
    return cv2.GaussianBlur(L, (0, 0), 5), L - cv2.GaussianBlur(L, (0, 0), 4), cv2.GaussianBlur(L, (0, 0), 1.5)


Lp = lum(ph); Bp, Dp, Sp = measures(Lp)
imgs = [laid(r) for r in renders]
rows = []
for p in cfg["parts"]:
    m = part_mask(p); n = int(m.sum())
    if n < 60:
        continue
    row = {"name": p["name"], "pixels": n, "r": []}
    for im in imgs:
        Lo = lum(im); Bo, Do, So = measures(Lo)
        light = float(np.abs(Bo[m] - Bp[m]).mean()); bias = float((Bo[m] - Bp[m]).mean())
        rough = float((Do[m].std() + 1.0) / (Dp[m].std() + 1.0))
        a, b = So[m] - So[m].mean(), Sp[m] - Sp[m].mean()
        match = float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-6))
        score = light / 25 + abs(np.log2(rough)) + (1 - max(match, 0))
        row["r"].append({"light": round(light, 1), "bias": round(bias, 1), "rough": round(rough, 2), "match": round(match, 2), "score": round(score, 2)})
    rows.append(row)
rows.sort(key=lambda r: -r["r"][-1]["score"])
names = [r.split("/")[-1].rsplit(".", 1)[0][-10:] for r in renders]
print(f"{'part':24s}" + "".join(f"| {n:>10s}: light rough match score " for n in names))
for r in rows:
    print(f"{r['name']:24s}" + "".join(f"| {'':>10s}  {x['light']:5.1f} {x['rough']:5.2f} {x['match']:5.2f} {x['score']:5.2f} " for x in r["r"]))
tot = [np.average([r["r"][i]["score"] for r in rows], weights=[np.sqrt(r["pixels"]) for r in rows]) for i in range(len(imgs))]
print(f"{'ALL (weighted by size)':24s}" + "".join(f"| {'':>10s}  {'':5s} {'':5s} {'':5s} {t:5.2f} " for t in tot))
if "--json" in opt:
    json.dump({"renders": renders, "parts": rows, "all": [round(float(t), 3) for t in tot]}, open(opt["--json"], "w"), indent=1)
if "--sheet" in opt:
    cw, chh, cols = 230, 150, 1 + len(imgs)
    per_row = max(1, 6 // cols * 1) if cols <= 3 else 1
    per_row = {2: 3, 3: 2}.get(cols, 1)
    cellw = cols * cw + 14; cellh = chh + 26
    nrow = (len(rows) + per_row - 1) // per_row
    sheet = np.full((nrow * cellh, per_row * cellw, 3), 24, np.uint8)
    byname = {p["name"]: p for p in cfg["parts"]}
    for k, r in enumerate(rows):
        m = part_mask(byname[r["name"]]); ys, xs = np.where(m)
        x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        pad = int(0.15 * max(x1 - x0, y1 - y0)) + 4
        x0, y0, x1, y1 = max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(H, y1 + pad)
        ox, oy = (k % per_row) * cellw, (k // per_row) * cellh
        edge = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))[y0:y1, x0:x1] > 0
        for j, im in enumerate([ph] + imgs):
            c = np.clip(im[y0:y1, x0:x1], 0, 255).astype(np.uint8).copy(); c[edge] = (0, 220, 255)
            s = min(cw / c.shape[1], chh / c.shape[0])
            c = cv2.resize(c, (max(1, int(c.shape[1] * s)), max(1, int(c.shape[0] * s))), interpolation=cv2.INTER_AREA)
            sheet[oy + 24:oy + 24 + c.shape[0], ox + j * cw:ox + j * cw + c.shape[1]] = c
        x = r["r"][-1]
        cv2.putText(sheet, f"{k + 1}. {r['name']}  score {x['score']}  light {x['light']} rough {x['rough']} match {x['match']}",
                    (ox + 2, oy + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(opt["--sheet"], sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print("sheet:", opt["--sheet"], "(photo first, then each render)")
