"""Put the real photo and the 3D car's render side by side, show where they differ, and score how close they are.

  python3 compare.py <photo> <render.png> <photo_mask.png> <render_mask.png> <out prefix>
                     [--before old_render.png [--before-mask old_render_mask.png]] [--width 1600] [--title "..."]

<photo_mask.png>   the real car cut out of the photo (cutout.py, or any white-on-black mask the photo's size)
<render_mask.png>  the 3D car's outline from the same camera (render_match.py writes <render>_mask.png)

Writes
  <out>_side.jpg     photo | render, same size, with the main numbers underneath
  <out>_heat.jpg     the photo with a heat map over the car: red = most different; the worst areas boxed and numbered.
                     The colours are relative to this one picture (where it differs MOST, not how much): read
                     the amounts from the scores
  <out>_outline.jpg  the photo with both outlines: green = real car, magenta = 3D car
  <out>_scores.json  all the numbers (below)
  <out>_better_worse.jpg with --before: where the new render got closer to the photo (green) or further (red)

The numbers (colour difference is CIE Lab delta E: about 2 is just visible, 10 is clearly different):
  iou                      outline overlap: shared area / combined area of the two cut-outs (1 = same outline)
  only_photo / only_ours   share of the combined area that only the real car / only our car covers
                           (only_ours high: ours is too big or sits wrong; only_photo high: ours is too small)
  car.colour_dE            mean colour difference over pixels that are car in BOTH pictures: the main score
  car.colour_dE_shift      the same, letting each pixel match anything within 3 px (at 1600 px wide); the gap
                           between the two is what small misalignment costs, the rest is real colour difference
  car.lightness            how much lighter ours is on the car (Lab L, + = ours lighter)
  car.detail               1 - structural similarity, from 40 px tiles each slid up to 10 px to line up: how
                           different the shapes and edges inside the car are (0 = same)
  whole.colour_dE          mean colour difference over the whole frame
  background.colour_dE     the same outside both cars. Our render uses a plain grey studio, so this mostly
                           measures the photo's backdrop, not the car: judge the car by car.colour_dE.
Scores from different rounds compare only when made at the same --width from the same photo and cut-out.
"""
import argparse
import json
import os
import sys

import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matchlib as ml


def ssim(a, b):
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    ma, mb = a.mean(), b.mean()
    cov = ((a - ma) * (b - mb)).mean()
    return ((2 * ma * mb + c1) * (2 * cov + c2)) / ((ma ** 2 + mb ** 2 + c1) * (a.var() + b.var() + c2))


def tiles(photo, ours, car, T, SHIFT):
    """Per tile: colour dE, lightness (ours - photo), detail (1 - SSIM), after sliding ours to line up."""
    H, W = car.shape
    gp = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY).astype(np.float32)
    go = cv2.cvtColor(ours, cv2.COLOR_BGR2GRAY).astype(np.float32)
    Lp, Lo = ml.lab(photo), ml.lab(ours)
    ny, nx = H // T, W // T
    col, bri, det = (np.full((ny, nx), np.nan) for _ in range(3))
    for j in range(ny):
        for i in range(nx):
            y0, x0 = j * T, i * T
            m = car[y0:y0 + T, x0:x0 + T]
            if m.mean() < 0.4:
                continue
            ya, yb, xa, xb = max(0, y0 - SHIFT), min(H, y0 + T + SHIFT), max(0, x0 - SHIFT), min(W, x0 + T + SHIFT)
            tpl = go[y0:y0 + T, x0:x0 + T]
            dy = dx = 0
            if tpl.std() > 1 and gp[ya:yb, xa:xb].std() > 1:
                res = cv2.matchTemplate(gp[ya:yb, xa:xb], tpl, cv2.TM_CCOEFF_NORMED)
                _, _, _, loc = cv2.minMaxLoc(np.nan_to_num(res, nan=-1.0))
                dy, dx = loc[1] - (y0 - ya), loc[0] - (x0 - xa)
            py, px = y0 + dy, x0 + dx
            a_, b_ = Lp[py:py + T, px:px + T], Lo[y0:y0 + T, x0:x0 + T]
            if a_.shape != b_.shape:
                continue
            col[j, i] = np.sqrt(((a_ - b_) ** 2).sum(2))[m].mean()
            bri[j, i] = (b_[..., 0] - a_[..., 0])[m].mean()
            det[j, i] = 1 - ssim(gp[py:py + T, px:px + T][m], tpl[m])
    return col, bri, det


def label(img, text, h=34, scale=0.6):
    bar = np.full((h, img.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, text, (8, int(h * 0.7)), cv2.FONT_HERSHEY_SIMPLEX, scale, (20, 20, 20), 1, cv2.LINE_AA)
    return bar


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("photo"); ap.add_argument("render"); ap.add_argument("photo_mask"); ap.add_argument("render_mask")
    ap.add_argument("out")
    ap.add_argument("--before"); ap.add_argument("--before-mask")
    ap.add_argument("--width", type=int, default=1600)
    ap.add_argument("--title", default="")
    ap.add_argument("--top", type=int, default=8, help="how many worst areas to box")
    a = ap.parse_args()

    ph0 = ml.load_image(a.photo)
    W, H = ml.fit_width(ph0.shape[1], ph0.shape[0], a.width)
    rs = lambda im: cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)
    photo = rs(ph0)
    ours0 = ml.load_image(a.render)
    if abs(ours0.shape[1] / ours0.shape[0] - ph0.shape[1] / ph0.shape[0]) > 0.01:
        sys.exit(f"the render ({ours0.shape[1]}x{ours0.shape[0]}) and the photo ({ph0.shape[1]}x{ph0.shape[0]}) "
                 "are not the same shape: render from the camera solved for this photo")
    ours = rs(ours0)
    pm, om = ml.load_mask(a.photo_mask, (W, H)), ml.load_mask(a.render_mask, (W, H))
    k = W / 1600
    both, either = pm & om, pm | om
    grow = lambda m, r: cv2.dilate(m.astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)) > 0
    background = ~grow(either, max(1, round(8 * k)))

    Lp, Lo = ml.lab(photo), ml.lab(ours)
    dE = np.sqrt(((Lp - Lo) ** 2).sum(2))
    s = max(1, round(3 * k))
    shifted = dE.copy()
    for dy in (-s, 0, s):
        for dx in (-s, 0, s):
            shifted = np.minimum(shifted, np.sqrt(((np.roll(Lp, (dy, dx), (0, 1)) - Lo) ** 2).sum(2)))

    T, SHIFT = max(8, round(40 * k)), max(2, round(10 * k))
    col, bri, det = tiles(photo, ours, both, T, SHIFT)
    valid = ~np.isnan(col)
    nan = lambda f, x: float(f(x)) if np.isfinite(x).any() else None
    scores = {
        "iou": round(float(both.sum() / max(either.sum(), 1)), 4),
        "only_photo": round(float((pm & ~om).sum() / max(either.sum(), 1)), 4),
        "only_ours": round(float((om & ~pm).sum() / max(either.sum(), 1)), 4),
        "car": {"colour_dE": round(float(dE[both].mean()), 2) if both.any() else None,
                "colour_dE_median": round(float(np.median(dE[both])), 2) if both.any() else None,
                "colour_dE_shift": round(float(shifted[both].mean()), 2) if both.any() else None,
                "shift_px": s,
                "lightness": round(float((Lo[..., 0] - Lp[..., 0])[both].mean()), 2) if both.any() else None,
                "detail": round(nan(np.nanmean, det), 3) if valid.any() else None,
                "pixels": int(both.sum())},
        "whole": {"colour_dE": round(float(dE.mean()), 2)},
        "background": {"colour_dE": round(float(dE[background].mean()), 2) if background.any() else None,
                       "note": "our render's studio is plain grey on purpose; this measures the photo's backdrop"},
        "size": [W, H],
        "inputs": {"photo": a.photo, "render": a.render, "photo_mask": a.photo_mask, "render_mask": a.render_mask},
    }

    # ---- heat map: colour and detail per tile, each scaled by its own spread so neither swamps the other
    regions = []
    if valid.any():
        cs = np.nanpercentile(col, 75) + 1e-6
        ds = np.nanpercentile(det, 75) + 1e-6
        score = np.where(valid, 0.5 * np.nan_to_num(col) / cs + 0.5 * np.nan_to_num(det) / ds, 0)
        hot = (score > np.percentile(score[valid], 80)).astype(np.uint8)
        n, lab_r = cv2.connectedComponents(hot, connectivity=8)
        for r in range(1, n):
            m = lab_r == r
            regions.append((float(score[m].sum()), m))
        regions.sort(key=lambda x: -x[0])
        regions = regions[:a.top]
        heat = cv2.resize((np.clip(score / max(score.max(), 1e-6), 0, 1) * 255).astype(np.uint8), (W, H),
                          interpolation=cv2.INTER_NEAREST)
        cmap = cv2.applyColorMap(heat, cv2.COLORMAP_JET)
        on = cv2.resize(valid.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
        over = np.where(on[..., None], (0.55 * photo + 0.45 * cmap).astype(np.uint8), (0.5 * photo).astype(np.uint8))
    else:
        over = (0.5 * photo).astype(np.uint8)
    region_list = []
    for idx, (sc_, m) in enumerate(regions, 1):
        js, is_ = np.nonzero(m)
        y0, y1, x0, x1 = js.min() * T, (js.max() + 1) * T, is_.min() * T, (is_.max() + 1) * T
        c_, b_, d_ = np.nanmean(col[m]), np.nanmean(bri[m]), np.nanmean(det[m])
        kinds = []
        if c_ > cs * 1.3:
            kinds.append("colour")
        if abs(b_) > 8:
            kinds.append("ours lighter" if b_ > 0 else "ours darker")
        if d_ > ds * 1.3:
            kinds.append("shape/detail")
        region_list.append({"n": idx, "box_xyxy": [int(x0), int(y0), int(x1), int(y1)],
                            "kind": ", ".join(kinds) or "mixed", "colour_dE": round(float(c_), 1),
                            "lightness": round(float(b_), 1), "detail": round(float(d_), 3)})
        cv2.rectangle(over, (x0, y0), (x1, y1), (255, 255, 255), 2)
        cv2.putText(over, str(idx), (x0 + 4, y0 + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    scores["regions"] = region_list
    scores["regions_note"] = "worst areas first; boxes in pixels of the scored size (see size)"

    car = scores["car"]
    line = (f"outline overlap (IoU) {scores['iou']:.3f}   car colour difference (dE) {car['colour_dE']}   "
            f"allowing a {s} px shift {car['colour_dE_shift']}   ours lighter by {car['lightness']}"
            if both.any() else f"outline overlap (IoU) {scores['iou']:.3f}   the two cars do not overlap")

    # ---- side by side
    gap = np.full((H, max(6, round(8 * k)), 3), 255, np.uint8)
    pair = np.concatenate([photo, gap, ours], 1)
    heads = np.concatenate([label(photo, "photo"), label(gap, ""), label(ours, "game car (render)")], 1)
    parts = [heads, pair, label(pair, line, 40, 0.6 * max(k, 0.7))]
    if a.title:
        parts.insert(0, label(pair, a.title, 44, 0.8 * max(k, 0.7)))
    cv2.imwrite(a.out + "_side.jpg", np.concatenate(parts, 0), [cv2.IMWRITE_JPEG_QUALITY, 90])
    cv2.imwrite(a.out + "_heat.jpg", np.concatenate([over, label(over, line, 40, 0.6 * max(k, 0.7))], 0),
                [cv2.IMWRITE_JPEG_QUALITY, 88])
    ol = (0.7 * photo).astype(np.uint8)
    ol[ml.outline(pm, max(1, round(k * 1.5)))] = (60, 220, 60)
    ol[ml.outline(om, max(1, round(k * 1.5)))] = (255, 60, 255)
    cv2.imwrite(a.out + "_outline.jpg", np.concatenate([ol, label(ol, f"green = real car, magenta = game car,  "
                                                                      f"overlap (IoU) {scores['iou']:.3f}")], 0),
                [cv2.IMWRITE_JPEG_QUALITY, 88])

    # ---- before / after
    if a.before:
        old = rs(ml.load_image(a.before))
        Lb = ml.lab(old, 2)
        e_new = np.sqrt(((ml.lab(photo, 2) - ml.lab(ours, 2)) ** 2).sum(2))
        e_old = np.sqrt(((ml.lab(photo, 2) - Lb) ** 2).sum(2))
        d = cv2.GaussianBlur(e_new - e_old, (0, 0), 6 * k)
        bw = (0.5 * ours).astype(np.float32)
        bw[..., 2] += np.clip(d, 0, 30) / 30 * 200
        bw[..., 1] += np.clip(-d, 0, 30) / 30 * 200
        car_old = both
        if a.before_mask:
            car_old = pm & ml.load_mask(a.before_mask, (W, H))
        ch = {"car_colour_dE_before": round(float(e_old[car_old].mean()), 2) if car_old.any() else None,
              "car_colour_dE_after": round(float(e_new[both].mean()), 2) if both.any() else None,
              "whole_colour_dE_change": round(float((e_new - e_old).mean()), 2),
              "share_closer": round(float((d < -3).mean()), 4), "share_further": round(float((d > 3).mean()), 4),
              "note": "measured with a heavier blur (2 px) than the main scores, so the numbers differ slightly"}
        scores["before_after"] = ch
        bw8 = np.clip(bw, 0, 255).astype(np.uint8)
        cv2.imwrite(a.out + "_better_worse.jpg",
                    np.concatenate([bw8, label(bw8, f"green = closer to the photo than before, red = further   "
                                                    f"car dE {ch['car_colour_dE_before']} -> {ch['car_colour_dE_after']}")], 0),
                    [cv2.IMWRITE_JPEG_QUALITY, 88])

    with open(a.out + "_scores.json", "w") as f:
        json.dump(scores, f, indent=1)
        f.write("\n")
    print(line)
    print(f"whole frame dE {scores['whole']['colour_dE']}, background dE {scores['background']['colour_dE']} "
          "(plain studio on purpose), detail", car["detail"])
    for r in region_list:
        print(f"  {r['n']}. {r['kind']}: dE {r['colour_dE']}, lightness {r['lightness']:+}, detail {r['detail']}")
    print("->", a.out + "_side.jpg, _heat.jpg, _outline.jpg, _scores.json" + (", _better_worse.jpg" if a.before else ""))


if __name__ == "__main__":
    main()
