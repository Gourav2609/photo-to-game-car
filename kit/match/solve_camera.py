"""Find the camera that took the photo: where it stood, which way it pointed and its lens, from landmarks on the
3D car (landmarks.json) and the same points marked in the photo (picks.json from mark.html).

  python3 solve_camera.py <landmarks.json> <picks.json> <out camera.json> [--photo photo.jpg --car car.glb]

How: for each of ~400 lenses, from very wide to long telephoto, OpenCV's solvePnP finds the camera position and
angle that best fits the points; the lens with the smallest error wins and is then searched finely around.
The error is the average distance in pixels between where you clicked and where the 3D point lands.

It also checks for the two usual mistakes:
- left and right swapped (they are the CAR's left and right): it tries the whole set swapped and says if that
  fits much better;
- one bad click: with 7 or more points it solves again without each point in turn and names any point whose
  removal cuts the error a lot.

With --photo and --car it writes <out>_check.jpg: the photo with your clicks (green circles), where the solved
camera puts each 3D point (red crosses, joined to the click), and the 3D car's outline from that camera (yellow).

Assumes the photo is not cropped off-centre and the lens has no strong barrel distortion (very wide phone lenses
do); both show up as a larger error. Under ~0.5% of the photo's width is a good fit; the silhouette step
(refine_camera.py) then tightens it.
"""
import argparse
import json
import os
import sys

import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matchlib as ml

SWAP = {"FL": "FR", "FR": "FL", "RL": "RR", "RR": "RL", "_L": "_R", "_R": "_L"}


def swapped(name):
    for a, b in SWAP.items():
        if a in name:
            return name.replace(a, b, 1)
    return name


def fit(obj, img, W, H, lenses):
    """Best (rms, f, rvec, tvec) over the given focal lengths in pixels, or None."""
    best = None
    for f in lenses:
        K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]])
        try:
            ok, rv, tv = cv2.solvePnP(obj, img, K, None, flags=cv2.SOLVEPNP_SQPNP)
            if not ok:
                continue
            ok, rv, tv = cv2.solvePnP(obj, img, K, None, rv, tv, True, cv2.SOLVEPNP_ITERATIVE)
        except cv2.error:
            continue
        R, _ = cv2.Rodrigues(rv)
        if (obj @ R.T + tv.ravel())[:, 2].min() <= 0:       # every point must be in front of the camera
            continue
        proj, _ = cv2.projectPoints(obj, rv, tv, K, None)
        rms = float(np.sqrt(((proj.reshape(-1, 2) - img) ** 2).sum(1).mean()))
        if best is None or rms < best[0]:
            best = (rms, float(f), rv.ravel(), tv.ravel())
    return best


def solve(obj, img, W, H):
    best = fit(obj, img, W, H, np.geomspace(0.25 * W, 25 * W, 400))
    if best is None:
        return None
    fine = fit(obj, img, W, H, np.geomspace(best[1] / 1.03, best[1] * 1.03, 61))
    return fine if fine and fine[0] <= best[0] else best


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("landmarks"); ap.add_argument("picks"); ap.add_argument("out")
    ap.add_argument("--photo"); ap.add_argument("--car")
    a = ap.parse_args()

    lm = {m["name"]: m["xyz"] for m in json.load(open(a.landmarks))["landmarks"]}
    pk = json.load(open(a.picks))
    W, H = pk["width"], pk["height"]
    if a.photo:
        ph = ml.load_image(a.photo)
        if (ph.shape[1], ph.shape[0]) != (W, H):
            sys.exit(f"the points were marked on a {W}x{H} picture but {a.photo} is {ph.shape[1]}x{ph.shape[0]}. "
                     "Mark them on this same file (if only width and height are swapped, the photo's rotation "
                     "flag was read differently: save an upright copy and mark again).")
    names = [n for n in pk["points"] if n in lm]
    unknown = [n for n in pk["points"] if n not in lm]
    if unknown:
        print("not in landmarks.json, left out:", ", ".join(unknown))
    if len(names) < 6:
        sys.exit(f"{len(names)} usable points; at least 6 are needed (8-12 spread over the car work best)")
    obj = np.array([lm[n] for n in names], np.float64)
    img = np.array([pk["points"][n] for n in names], np.float64)

    best = solve(obj, img, W, H)
    if best is None:
        sys.exit("no camera fits these points with every point in front of it: check the picks")
    rms, f, rv, tv = best
    print(f"{len(names)} points: error {rms:.1f} px ({rms / W * 100:.2f}% of the width), lens {f * 36 / W:.1f} mm "
          f"(36 mm wide sensor), focal length {f:.0f} px")

    warnings = []
    alt_names = [swapped(n) for n in names]
    if all(n in lm for n in alt_names) and alt_names != names:
        alt = solve(np.array([lm[n] for n in alt_names], np.float64), img, W, H)
        if alt and alt[0] < 0.5 * rms and rms > 0.005 * W:
            warnings.append(f"left and right look swapped: with every L/R label swapped the error is {alt[0]:.1f} px "
                            f"instead of {rms:.1f}. Left and right are the car's own (the driver's).")
    if len(names) >= 7 and rms > 0.003 * W:
        for i, n in enumerate(names):
            keep = np.arange(len(names)) != i
            r = solve(obj[keep], img[keep], W, H)
            if r and r[0] < 0.5 * rms:
                warnings.append(f"{n} looks wrongly placed: without it the error drops from {rms:.1f} to {r[0]:.1f} px")
    for w in warnings:
        print("WARNING:", w)

    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]])
    proj, _ = cv2.projectPoints(obj, rv, tv, K, None)
    proj = proj.reshape(-1, 2)
    errs = np.sqrt(((proj - img) ** 2).sum(1))
    cam = ml.camera_from_cv(rv, tv, f, W, H)
    cam.update({"rms_px": rms, "rms_share_of_width": rms / W, "warnings": warnings,
                "points": {n: {"picked": img[i].tolist(), "projected": [round(float(v), 1) for v in proj[i]],
                               "error_px": round(float(errs[i]), 1)} for i, n in enumerate(names)},
                "made_by": "solve_camera.py", "photo": pk.get("photo")})
    ml.save_json(a.out, cam)
    print("camera at", np.round(cam["location"], 2), "->", a.out)
    for i in np.argsort(-errs)[:5]:
        print(f"  {names[i]:20s} off by {errs[i]:.1f} px")

    if a.photo and a.car:
        check_picture(ph, ml.read_car(a.car), cam, names, img, proj, os.path.splitext(a.out)[0] + "_check.jpg")


def check_picture(ph, car, cam, names, img, proj, path):
    W = ph.shape[1]
    w, h = ml.fit_width(W, ph.shape[0], 1600)
    s = w / W
    out = cv2.resize(ph, (w, h), interpolation=cv2.INTER_AREA) if s < 1 else ph.copy()
    out = (out * 0.75).astype(np.uint8)
    R, t, K = ml.camera_cv(cam, w)
    out[ml.outline(ml.silhouette(car, R, t, K, w, h), 1)] = (0, 230, 255)
    to = lambda p: (int(round(p[0] * s - 0.5)), int(round(p[1] * s - 0.5)))
    for n, a_, b_ in zip(names, img, proj):
        cv2.line(out, to(a_), to(b_), (0, 0, 255), 1, cv2.LINE_AA)
        cv2.circle(out, to(a_), 6, (60, 220, 60), 2, cv2.LINE_AA)
        x, y = to(b_)
        cv2.line(out, (x - 5, y - 5), (x + 5, y + 5), (0, 0, 255), 2, cv2.LINE_AA)
        cv2.line(out, (x - 5, y + 5), (x + 5, y - 5), (0, 0, 255), 2, cv2.LINE_AA)
        cv2.putText(out, n, (to(a_)[0] + 8, to(a_)[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1,
                    cv2.LINE_AA)
    cv2.imwrite(path, out, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print("check picture:", path)


if __name__ == "__main__":
    main()
