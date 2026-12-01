"""Find named points on the 3D car that are easy to spot in a photo (wheel hubs, tops and bottoms of the tyres,
front and rear wing tips, nose, tail, the top of the roll hoop), straight from the car's own shape. Nobody has
to click anything in 3D: you only mark the same points in the photo (mark.html).

  python3 landmarks.py <car.glb> <out landmarks.json>

The wheels are found by name: meshes (or their parents) called like wheel_FL, wheel_FR, wheel_RL, wheel_RR, as
scripts/make_game_car.py writes them. Without such names only the body points are made. Everything else comes
from the outermost points of the body in the game frame (metres, nose toward -Y, car's left toward +X, up +Z),
so an open-wheel race car gets sensible points; on other shapes the same rules still give real corners of the
body, and the small side, top and front views in mark.html show where each one is.

Also writes a thinned-out copy of the car's points into the file, which mark.html draws as those three views.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matchlib as ml

SIDE = {"L": "left", "R": "right"}
WHEEL_NAME = {"FL": "front-left", "FR": "front-right", "RL": "rear-left", "RR": "rear-right"}


def main(glb, out):
    car = ml.read_car(glb)
    wheels, body = ml.wheel_points(car)
    if len(body) == 0:
        body = car["V"]
    lo, hi = car["V"].min(0), car["V"].max(0)
    L = hi[1] - lo[1]
    y0, y1 = lo[1], hi[1]
    marks = []

    def add(name, xyz, label, help_):
        marks.append({"name": name, "xyz": [round(float(v), 4) for v in xyz], "label": label, "help": help_})

    for k in ml.WHEELS:
        if k not in wheels:
            continue
        w = wheels[k]
        a, b = w.min(0), w.max(0)
        c = (a + b) / 2
        s = 1.0 if c[0] > 0 else -1.0
        if (k[1] == "L") != (s > 0) or (k[0] == "F") != (c[1] < (y0 + y1) / 2):
            print(f"warning: wheel_{k} sits at x {c[0]:+.2f}, y {c[1]:+.2f}, which does not fit the game frame "
                  "(front = -Y, left = +X). Is the car turned round or are the wheels named wrongly?")
        outer = b[0] if s > 0 else a[0]
        nm = WHEEL_NAME[k]
        add(f"wheel_{k}_hub", (outer, c[1], c[2]), f"{nm} wheel: hub",
            "Centre of the wheel's OUTER face (the hub or wheel cover you see from outside).")
        add(f"wheel_{k}_top", (c[0], c[1], b[2]), f"{nm} wheel: top of tyre",
            "Highest point of the tyre, straight above the hub.")
        add(f"wheel_{k}_bottom", (c[0], c[1], a[2]), f"{nm} wheel: bottom of tyre",
            "Where the tyre touches the ground, straight below the hub.")
    if not wheels:
        print("warning: no meshes named like wheel_FL / wheel_FR / wheel_RL / wheel_RR; only body points made")

    mid = 0.03 * L                                     # "on the centre line": within 3% of the length of x = 0
    near = 0.006 * L                                   # "outermost": within 0.6% of the length of the widest point
    on_line = body[np.abs(body[:, 0]) < mid]
    if len(on_line):
        p = on_line[np.argmin(on_line[:, 1])]
        add("nose_tip", p, "nose tip", "Frontmost point on the car's centre line (tip of the nose).")
        z_lo, z_hi = body[:, 2].min(), body[:, 2].max()
        low = on_line[on_line[:, 2] < z_lo + 0.45 * (z_hi - z_lo)]
        if len(low):
            p = low[np.argmax(low[:, 1])]
            add("tail", p, "tail (rear light)",
                "Rearmost point on the centre line in the lower half of the car: the rear light / crash structure.")
        cockpit = on_line[(on_line[:, 1] > y0 + 0.3 * L) & (on_line[:, 1] < y0 + 0.7 * L)]
        if len(cockpit):
            p = cockpit[np.argmax(cockpit[:, 2])]
            add("roll_hoop_top", p, "roll hoop top",
                "Highest point in the middle of the car, on the centre line: the air intake / roll hoop above "
                "the driver's head (on a road car: the middle of the roof).")
    for band, end, key, label, help_ in (
            (body[body[:, 1] < y0 + 0.08 * L], "front", "fwing_tip", "front wing tip",
             "Top of the front wing's outer end plate (the outermost point at the very front of the car)."),
            (body[body[:, 1] > y1 - 0.06 * L], "rear", "rwing_tip", "rear wing tip",
             "Top of the rear wing's outer end plate (the outermost point at the very back of the car).")):
        for sd, s in (("L", 1), ("R", -1)):
            side = band[band[:, 0] * s > 0]
            if not len(side):
                continue
            edge = side[side[:, 0] * s > (side[:, 0] * s).max() - near]
            add(f"{key}_{sd}", edge[np.argmax(edge[:, 2])], f"{label}, {SIDE[sd]}", help_)
    rear = body[(body[:, 1] > y1 - 0.08 * L) & (np.abs(body[:, 0]) < mid)]
    if len(rear):
        add("rwing_top_mid", rear[np.argmax(rear[:, 2])], "rear wing top, middle",
            "Highest point of the rear wing on the centre line (top edge of the top flap).")

    pts = car["V"]
    g = np.unique(np.round(pts / 0.02).astype(np.int64), axis=0) * 0.02     # one point per 2 cm cube
    rng = np.random.default_rng(0)
    if len(g) > 5000:
        g = g[rng.choice(len(g), 5000, replace=False)]
    info = {
        "car": os.path.basename(glb),
        "frame": "metres; nose toward -Y, the car's left toward +X, up +Z (the game convention in Blender)",
        "size_m": {"length": round(float(L), 3), "width": round(float(hi[0] - lo[0]), 3),
                   "height": round(float(hi[2] - lo[2]), 3)},
        "wheels_found": sorted(wheels),
        "landmarks": marks,
        "preview": np.round(g, 2).tolist(),
    }
    ml.save_json(out, info)
    for m in marks:
        print(f"{m['name']:20s} {m['xyz']}")
    print(f"{len(marks)} points written to {out}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
