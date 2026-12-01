"""Nudge the solved camera so the 3D car's outline overlaps the real car's cut-out as much as possible.

  python3 refine_camera.py <car.glb> <camera.json> <photo_mask.png> <out camera.json>
          [--picks picks.json --landmarks landmarks.json] [--weight 1] [--width 480] [--tries 400]

Clicks are only good to a few pixels; the outline uses every edge of the car, so it pins the camera down better.
Moves 7 numbers (camera position 3, turn 3, lens 1) with the Nelder-Mead search (scipy) to raise the overlap
(IoU = shared area / combined area), drawing the outline at --width pixels wide for each try (~0.05 s each).

Overlap alone can drift: a slightly longer lens from slightly further away gives almost the same outline. With
--picks and --landmarks the clicked points hold it in place: the score becomes
    (1 - IoU) + weight * (landmark error in pixels / photo width)
so weight 1 means a landmark error of 1% of the width costs as much as 0.01 of overlap.

The overlap that remains is mostly real shape difference between the 3D car and the real one, plus mistakes in
the cut-out; it does not mean the camera is wrong. The cut-out was made from the solved camera's outline, so
after refining it is worth making the cut-out again with the refined camera (and refining once more).
"""
import argparse
import os
import sys

import numpy as np
import cv2
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matchlib as ml


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("car"); ap.add_argument("camera"); ap.add_argument("mask"); ap.add_argument("out")
    ap.add_argument("--picks"); ap.add_argument("--landmarks")
    ap.add_argument("--weight", type=float, default=1.0)
    ap.add_argument("--width", type=int, default=480)
    ap.add_argument("--tries", type=int, default=400)
    a = ap.parse_args()

    car = ml.read_car(a.car)
    cam0 = ml.load_json(a.camera)
    W, H = cam0["image"]["width"], cam0["image"]["height"]
    w, h = ml.fit_width(W, H, a.width)
    target = ml.load_mask(a.mask, (w, h))
    R0, t0, _ = ml.camera_cv(cam0)
    C0 = -R0.T @ t0
    f0 = cam0["f_px"]

    obj = img = None
    if a.picks and a.landmarks:
        lm = {m["name"]: m["xyz"] for m in ml.load_json(a.landmarks)["landmarks"]}
        pk = ml.load_json(a.picks)["points"]
        names = [n for n in pk if n in lm]
        obj = np.array([lm[n] for n in names], np.float64)
        img = np.array([pk[n] for n in names], np.float64)

    dist = float(np.linalg.norm(C0 - car["V"].mean(0)))
    step = np.array([0.02 * dist] * 3 + [np.radians(0.6)] * 3 + [0.03])

    def build(x):
        p = x * step
        dR, _ = cv2.Rodrigues(p[3:6].reshape(3, 1))
        R = dR @ R0                                    # turn about the camera's own axes
        C = C0 + p[:3]
        return R, -R @ C, f0 * np.exp(p[6])

    def scores(x):
        R, t, f = build(x)
        K = np.array([[f * w / W, 0, w / 2], [0, f * w / W, h / 2], [0, 0, 1]])
        m = ml.silhouette(car, R, t, K, w, h)
        iou = (m & target).sum() / max((m | target).sum(), 1)
        rms = 0.0
        if obj is not None:
            uv, _ = ml.project(obj, R, t, np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]]))
            rms = float(np.sqrt(((uv - img) ** 2).sum(1).mean()))
        return iou, rms

    def cost(x):
        iou, rms = scores(x)
        return (1 - iou) + a.weight * rms / W

    x0 = np.zeros(7)
    iou0, rms0 = scores(x0)
    print(f"start: overlap (IoU) {iou0:.3f}" + (f", landmark error {rms0:.1f} px" if obj is not None else ""),
          flush=True)
    simplex = np.vstack([x0] + [np.eye(7)[i] * 3 for i in range(7)])
    res = minimize(cost, x0, method="Nelder-Mead",
                   options={"initial_simplex": simplex, "maxfev": a.tries, "xatol": 0.05, "fatol": 1e-4})
    iou1, rms1 = scores(res.x)
    if cost(res.x) >= cost(x0):
        print("no better camera found; keeping the one given")
        res.x, iou1, rms1 = x0, iou0, rms0
    R, t, f = build(res.x)
    rv, _ = cv2.Rodrigues(R)
    cam = ml.camera_from_cv(rv, t, f, W, H)
    cam["photo"] = cam0.get("photo")
    if obj is not None:
        cam["rms_px"] = rms1
    cam.update({"made_by": "refine_camera.py", "refined": {
        "iou_before": round(float(iou0), 4), "iou_after": round(float(iou1), 4), "drawn_at_width": w,
        "tries": int(res.nfev), "moved_m": round(float(np.linalg.norm(res.x[:3] * step[:3])), 3),
        "turned_deg": round(float(np.degrees(np.linalg.norm(res.x[3:6] * step[3:6]))), 2),
        "lens_change": round(float(np.exp(res.x[6] * step[6])), 4)}})
    ml.save_json(a.out, cam)
    print(f"end: overlap (IoU) {iou1:.3f}" + (f", landmark error {rms1:.1f} px" if obj is not None else "") +
          f", camera moved {cam['refined']['moved_m']} m, turned {cam['refined']['turned_deg']} deg, "
          f"lens {cam['lens_mm']:.1f} mm, {res.nfev} tries -> {a.out}")


if __name__ == "__main__":
    main()
