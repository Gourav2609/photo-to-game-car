"""Cut the real car out of the photo (white car on black, same size as the photo), with OpenCV's GrabCut.

  python3 cutout.py <photo> <car.glb> <camera.json> <out photo_mask.png> [--work 1200] [--keep-below]

GrabCut needs a rough idea of what is car and what is not. It gets it from the 3D car's outline seen from the
solved camera: well inside the outline = car, far outside = background, the band in between = for GrabCut to
decide from the photo's colours. So the cut-out follows the REAL car's edges, not ours, as long as the camera is
roughly right.

A glossy floor mirrors the car; GrabCut would take the mirror image as car. So everything a little below the
lowest point of our outline is marked as background. --keep-below turns that off; it is turned off by itself
when the camera looks steeply down (a top view, where "below" is the car's side).

Also writes <out>_check.jpg: the photo with everything outside the cut-out darkened, the cut-out's edge in green
and our car's outline in yellow. Look at it: if the cut-out is wrong (a shadow taken as car, a wing tip lost), use
a mask from anywhere else instead (a background-removal tool, or painted by hand): the next steps only need a
white-on-black PNG the size of the photo.

--work sets the width GrabCut works at (bigger = slower, finer edges). The saved mask is full size.
"""
import argparse
import os
import sys

import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matchlib as ml


def disk(r):
    r = max(1, int(round(r)))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("photo"); ap.add_argument("car"); ap.add_argument("camera"); ap.add_argument("out")
    ap.add_argument("--work", type=int, default=1200)
    ap.add_argument("--keep-below", action="store_true")
    a = ap.parse_args()

    ph = ml.load_image(a.photo)
    cam = ml.load_json(a.camera)
    W, H = ph.shape[1], ph.shape[0]
    if (W, H) != (cam["image"]["width"], cam["image"]["height"]):
        sys.exit(f"{a.photo} is {W}x{H} but the camera was solved for "
                 f"{cam['image']['width']}x{cam['image']['height']}")
    w, h = ml.fit_width(W, H, a.work)
    k = w / 800                                       # the seed sizes below were tuned at 800 px wide
    img = cv2.resize(ph, (w, h), interpolation=cv2.INTER_AREA) if w < W else ph
    R, t, K = ml.camera_cv(cam, w)
    sil = ml.silhouette(ml.read_car(a.car), R, t, K, w, h).astype(np.uint8)
    if not sil.any():
        sys.exit("the 3D car is not in the picture from this camera: check camera.json")

    m = np.full((h, w), cv2.GC_BGD, np.uint8)
    m[cv2.dilate(sil, disk(40 * k)) > 0] = cv2.GC_PR_BGD
    m[cv2.dilate(sil, disk(8 * k)) > 0] = cv2.GC_PR_FGD
    m[cv2.erode(sil, disk(6 * k)) > 0] = cv2.GC_FGD
    forward_z = R[2, 2]                               # how much the camera looks up (+) or down (-)
    keep_below = a.keep_below or forward_z < -0.75
    ys = np.where(sil.any(1))[0]
    if not keep_below and ys.max() + 12 * k < h:
        m[int(ys.max() + 12 * k):, :] = cv2.GC_BGD
    bg, fg = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.grabCut(img, m, None, bg, fg, 6, cv2.GC_INIT_WITH_MASK)
    car = np.isin(m, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8) * 255
    car = cv2.morphologyEx(car, cv2.MORPH_OPEN, disk(2 * k))
    full = cv2.resize(car, (W, H), interpolation=cv2.INTER_LINEAR) > 127 if w < W else car > 127
    cv2.imwrite(a.out, full.astype(np.uint8) * 255)

    cut = car > 127
    inter, union = (cut & (sil > 0)).sum(), (cut | (sil > 0)).sum()
    print(f"cut-out covers {cut.mean() * 100:.1f}% of the photo, our outline {sil.mean() * 100:.1f}%, "
          f"overlap (IoU) {inter / max(union, 1):.3f}" + ("" if keep_below else "; floor below the car cut off"))
    chk = np.where(cut[..., None], img, (img * 0.3).astype(np.uint8))
    chk[ml.outline(cut, 1)] = (60, 220, 60)
    chk[ml.outline(sil > 0, 1)] = (0, 230, 255)
    cw, chh = ml.fit_width(w, h, 1600)
    cv2.imwrite(os.path.splitext(a.out)[0] + "_check.jpg", cv2.resize(chk, (cw, chh), interpolation=cv2.INTER_AREA),
                [cv2.IMWRITE_JPEG_QUALITY, 88])
    print("->", a.out)


if __name__ == "__main__":
    main()
