"""Turn a car's blotchy baked paint picture into a few flat colours with smooth edges, plus a roughness/metal
picture to go with it. Smeared AI lettering, specks and shading blotches disappear.

  python3 -I kit/paint/clean_paint.py <body colour picture> <out.png> [--settings kit/paint/paint.example.json]
                                      [--classes auto:4 | "#a01010,#e0e0de,#121212"] [--filter 13] [--upscale 2]

  <body colour picture>  e.g. the body_color picture taken out of the game glb (glb_paint.py extract)
  <out.png>              the clean colour picture; <out>_orm.png is the roughness/metal picture
                         (glTF layout: G = roughness, B = metal) and <out>.json lists each colour's share.

Colours (the "classes"):
  auto:N      pick the N main colours of the picture by clustering (default auto:4)
  #rgb list   your own colours; every texel goes to the nearest one (shading counts less than hue)
  a settings file can give each class a name, the colour to match, the colour to paint, roughness, metal,
  a carbon weave, and "replace" (e.g. turn a leftover blue badge into white). See paint.example.json.
  Tip: run auto:N first, then copy the "match" colours it found from <out>.json into a settings file and set the
  "colour" you want painted. Matching against bright target colours sends shaded paint to the dark class.

--filter    size in pixels of the vote that wipes out lettering strokes and specks (default 13 at 4K, scaled
            with the picture's size; ~19 at 4K cleans harder but rounds off small shapes)
--upscale   work out the colours at the picture's size, write the result this many times larger with smooth
            edges (2 turns a 4K bake into clean 8K paint without an 8K bake)

Needs numpy, scipy and Pillow. A 4K picture takes ~9 s and 1.7 GB of memory (16 s and 3.1 GB with --upscale 2).
"""
import argparse, json, sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

Image.MAX_IMAGE_PIXELS = None

DEFAULTS = {"filter": None, "smooth": 2.5, "upscale": 1, "unused_below": 3 / 255,
            "lightness_weight": 0.5, "merge": 12.0, "classes": "auto:4", "replace": {}}
PAINT = {"roughness": 0.14, "metal": 0.05, "weave": False}
CARBON = {"roughness": 0.40, "metal": 0.0, "weave": True}


def hex_rgb(h):
    h = h.lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], np.float32) / 255


def rgb_hex(c):
    return "#" + "".join(f"{int(round(float(v) * 255)):02x}" for v in np.clip(c, 0, 1))


def to_lab(rgb):
    """sRGB 0..1 (..., 3) -> CIE Lab (D65)."""
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]], np.float32)
    xyz = lin @ M.T / np.array([0.95047, 1.0, 1.08883], np.float32)
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def is_carbon(rgb):
    lab = to_lab(rgb[None])[0]
    return lab[0] < 22 and np.hypot(lab[1], lab[2]) < 12


def kmeans(x, k, seed=1, rounds=30):
    rng = np.random.default_rng(seed)
    c = [x[rng.integers(len(x))]]
    for _ in range(k - 1):                                  # k-means++ start
        d = np.min([((x - ci) ** 2).sum(1) for ci in c], 0)
        c.append(x[rng.choice(len(x), p=d / d.sum())])
    c = np.array(c)
    for _ in range(rounds):
        lab = np.argmin(((x[:, None] - c[None]) ** 2).sum(2), 1)
        new = np.array([x[lab == i].mean(0) if (lab == i).any() else c[i] for i in range(k)])
        if np.allclose(new, c, atol=0.05):
            break
        c = new
    return c, lab


def nearest(feat, centres, chunk=1 << 20):
    flat = feat.reshape(-1, 3)
    out = np.empty(len(flat), np.int16)
    for i in range(0, len(flat), chunk):
        f = flat[i:i + chunk]
        out[i:i + chunk] = np.argmin(((f[:, None] - centres[None]) ** 2).sum(2), 1)
    return out.reshape(feat.shape[:2])


def mode(labels, mask, n, size):
    votes = np.stack([ndimage.uniform_filter(((labels == c) & mask).astype(np.float32), size) for c in range(n)])
    return votes.argmax(0).astype(np.int16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src"); ap.add_argument("dst")
    ap.add_argument("--settings"); ap.add_argument("--classes")
    ap.add_argument("--filter", type=int); ap.add_argument("--upscale", type=int)
    args = ap.parse_args()

    S = dict(DEFAULTS)
    if args.settings:
        S.update(json.loads(Path(args.settings).read_text()))
    for k in ("classes", "filter", "upscale"):
        if getattr(args, k) is not None:
            S[k] = getattr(args, k)
    UP = int(S["upscale"])

    img = np.asarray(Image.open(args.src).convert("RGB")).astype(np.float32) / 255
    F = int(S["filter"]) if S["filter"] else max(3, round(13 * max(img.shape[:2]) / 4096))
    used = img.sum(2) > S["unused_below"]                  # never-baked texels are pure black
    if not used.any():
        sys.exit("the picture is empty (all black)")
    w = np.array([S["lightness_weight"], 1, 1], np.float32)  # shading mostly changes lightness, so it counts less
    feat = to_lab(img) * w

    spec = S["classes"]
    if isinstance(spec, str) and spec.startswith("auto"):
        k = int(spec.split(":")[1]) if ":" in spec else 4
        pick = np.random.default_rng(0).choice(int(used.sum()), min(int(used.sum()), 200_000), replace=False)
        sample, sample_rgb = feat[used][pick], img[used][pick]
        centres, lab = kmeans(sample, k)
        # two clusters of the same paint (lit and shaded) are merged; the biggest cluster survives
        keep = []
        for i in np.argsort(-np.bincount(lab, minlength=k)):
            if all(np.linalg.norm(centres[i] - centres[j]) >= S["merge"] for j in keep):
                keep.append(i)
        near = nearest(sample[:, None, :], centres[keep])[:, 0]
        classes = []
        for i in range(len(keep)):
            rgb = np.median(sample_rgb[near == i], 0)
            classes.append({"name": f"colour{i + 1}", "match": rgb_hex(rgb)})
    elif isinstance(spec, str):
        classes = [{"name": f"colour{i + 1}", "match": h.strip()} for i, h in enumerate(spec.split(",")) if h.strip()]
    else:
        classes = [dict(c) for c in spec]
    for c in classes:
        c.setdefault("match", c.get("colour"))
        rgb = hex_rgb(c["match"])
        base = CARBON if is_carbon(rgb) else PAINT
        for key, v in base.items():
            c.setdefault(key, v)
        c.setdefault("colour", c["match"])
    n = len(classes)
    if n < 2:
        sys.exit("need at least two colours")
    centres = np.stack([to_lab(hex_rgb(c["match"])[None])[0] * w for c in classes])

    lab = nearest(feat, centres)
    del feat
    lab = mode(lab, used, n, F)                             # lettering strokes and specks vote away
    big = mode(lab, used, n, F * 3)
    for c in range(n):                                      # islands smaller than about a coin join their surroundings
        comp, cnt = ndimage.label((lab == c) & used)
        if cnt == 0:
            continue
        sizes = np.bincount(comp.ravel(), minlength=cnt + 1)
        small = (sizes < F * F * 6)[comp] & (comp > 0)
        lab[small] = big[small]
    names = [c["name"] for c in classes]
    for a, b in S["replace"].items():
        lab[lab == names.index(a)] = names.index(b)
    # grow colours into the unused space first, so the edge smoothing below never pulls in the black background
    idx = ndimage.distance_transform_edt(~used, return_distances=False, return_indices=True)
    lab = lab[idx[0], idx[1]]
    del idx
    # smooth edges: soften each colour's mask and keep the strongest; with --upscale the softened masks are
    # enlarged before choosing, so the larger picture gets smooth edges instead of 2x blocks
    best, arg = None, None
    for c in range(n):
        m = ndimage.gaussian_filter((lab == c).astype(np.float32), S["smooth"])
        if UP > 1:
            m = ndimage.zoom(m, UP, order=1)
        if best is None:
            best, arg = m, np.zeros(m.shape, np.int16)
        else:
            win = m > best
            best = np.where(win, m, best); arg[win] = c
    del best
    lab = arg

    colours = np.stack([hex_rgb(c["colour"]) for c in classes])
    Image.fromarray((np.clip(colours[lab], 0, 1) * 255).astype(np.uint8)).save(args.dst)

    cell = max(2, round(6 * lab.shape[0] / 4096))           # carbon weave squares, ~6 px at 4K
    yy, xx = np.ogrid[0:lab.shape[0], 0:lab.shape[1]]
    weave = ((((xx // cell) + (yy // cell)) // 2 + (xx // cell) % 2) % 2).astype(np.float32)
    rough = np.array([c["roughness"] for c in classes], np.float32)[lab]
    weaving = np.array([bool(c["weave"]) for c in classes])[lab]
    rough = np.where(weaving, rough + 0.06 * weave, rough)
    metal = np.array([c["metal"] for c in classes], np.float32)[lab]
    orm = np.stack([np.ones_like(rough), rough, metal], -1)
    dst = Path(args.dst)
    Image.fromarray((np.clip(orm, 0, 1) * 255).astype(np.uint8)).save(dst.with_name(dst.stem + "_orm.png"))

    used_big = ndimage.zoom(used.astype(np.uint8), UP, order=0).astype(bool) if UP > 1 else used
    share = {c["name"]: round(float(((lab == i) & used_big).sum() / used_big.sum()) * 100, 1) for i, c in enumerate(classes)}
    report = {"source": args.src, "size": list(lab.shape[::-1]), "classes": classes, "share_of_used_texels_pct": share}
    dst.with_suffix(".json").write_text(json.dumps(report, indent=1) + "\n")
    print("WROTE", args.dst, "colours:", {c["name"]: c["colour"] for c in classes}, "share %:", share)


if __name__ == "__main__":
    main()
