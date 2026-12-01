"""Put the kit's wheels on a game car made by scripts/make_game_car.py, at that car's wheel positions. The body is
not changed; the car's own wheels are dropped.

  Blender -b -P kit/wheels/swap_wheels.py -- <car.glb> <wheels.glb> <out.glb>

<car.glb>     from make_game_car.py: nodes body and wheel_FL/FR/RL/RR, each wheel's pivot at its centre
<wheels.glb>  from build_wheels.py (the game set, or the _hero set for renders)
Each kit wheel goes to the matching car wheel's centre along and across the car, and is lowered until its lowest
point is on the ground (after camber). The kit wheels keep their own size unless SCALE_TO_CAR=1; if <car>.json
(written by make_game_car.py) is there, a note says when the car's wheels were more than 3% bigger or smaller,
so you can rebuild the kit with RADIUS=<that size>.

Settings (environment):
  CAMBER_F=0 CAMBER_R=0   degrees, top of the wheel leaning in toward the car (a real F1 car runs about 3 and 1.5)
  SINK=0                  metres the tyres sit into the ground (a few mm looks like a loaded tyre)
  SCALE_TO_CAR=1          scale each kit wheel (all three sizes alike) to the car's wheel radius from the json
  WEBP=1 PYTHON=python3   as in make_game_car.py
  PROOF=<dir>             render before/after check pictures
Writes <out.glb> and <out>.json (the car's json, with the new wheel centres, radii and triangle counts).
"""
import json
import math
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import bpy
from mathutils import Quaternion, Vector
import carparts as cp

a = sys.argv[sys.argv.index("--") + 1:]
CAR, KIT, DST = Path(a[0]), Path(a[1]), Path(a[2])
env = os.environ.get
CAMBER = {"F": float(env("CAMBER_F", 0)), "R": float(env("CAMBER_R", 0))}
SINK = float(env("SINK", 0))
SCALE_TO_CAR = env("SCALE_TO_CAR") == "1"
PROOF = env("PROOF")
KEYS = cp.KEYS

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene


def load(path):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(path))
    return [o for o in bpy.data.objects if o not in before]


def wheel_nodes(objs, path):
    found = {}
    for k in KEYS:
        hits = [o for o in objs if o.name.split(".")[0] == f"wheel_{k}"]
        if len(hits) != 1:
            raise SystemExit(f"{path}: expected one node named wheel_{k}, found {len(hits)}")
        found[k] = hits[0]
    return found


def world_points(o):
    m = o.matrix_world
    return [m @ v.co for v in o.data.vertices]


car_objs = load(CAR)
old = wheel_nodes(car_objs, CAR)
body = [o for o in car_objs if o not in old.values()]
pos = {k: old[k].matrix_world.translation.copy() for k in KEYS}
for k, o in old.items():                              # frees the names for the kit (also after an earlier swap)
    o.name = o.data.name = f"old_wheel_{k}"
    for m in o.data.materials:
        if m and not m.name.startswith("old_"):
            m.name = "old_" + m.name

info_path = CAR.with_suffix(".json")
info = json.loads(info_path.read_text()) if info_path.exists() else {}
car_r = info.get("wheel_radius_m", {})

kit_objs = load(KIT)
new = wheel_nodes(kit_objs, KIT)
for o in kit_objs:
    if o not in new.values():
        bpy.data.objects.remove(o)

radius = {}
for k in KEYS:
    w = new[k]
    w.parent = None
    w.rotation_mode = "QUATERNION"
    kit_r = max(math.hypot(v.co.y, v.co.z) for v in w.data.vertices) * max(w.scale)
    s = 1.0
    if k in car_r:
        if SCALE_TO_CAR:
            s = car_r[k] / kit_r
        elif abs(car_r[k] / kit_r - 1) > 0.03:
            print(f"NOTE {k}: car wheel radius {car_r[k]:.3f} m, kit wheel {kit_r:.3f} m "
                  f"(rebuild with RADIUS={car_r[k]:.3f} or set SCALE_TO_CAR=1)")
    w.scale = w.scale * s
    radius[k] = kit_r * s
    deg = CAMBER[k[0]]
    if deg:                                           # turn about the length axis: a left wheel's top goes to -X
        sign = -1 if k.endswith("L") else 1
        w.rotation_quaternion = Quaternion((0, 1, 0), math.radians(sign * deg)) @ w.rotation_quaternion
    w.location = Vector((pos[k].x, pos[k].y, 0.0))
    bpy.context.view_layer.update()
    w.location.z = -min(p.z for p in world_points(w)) - SINK
    print(k, "car centre", [round(x, 3) for x in pos[k]], "kit centre", [round(x, 3) for x in w.location],
          "radius", round(radius[k], 3))


def export(dst):
    bpy.ops.object.select_all(action="DESELECT")
    for o in body + list(new.values()):
        o.select_set(True)
    raw = dst.with_suffix(".raw.glb") if env("WEBP", "1") == "1" else dst
    bpy.ops.export_scene.gltf(filepath=str(raw), export_format="GLB", export_yup=True, use_selection=True,
                              export_image_format="AUTO")
    if raw != dst:
        subprocess.run([env("PYTHON", "python3"), "-I", str(REPO / "scripts" / "glb_webp.py"), str(raw), str(dst),
                        "82"], check=True)
        raw.unlink()


for k in KEYS:
    old[k].hide_render = True
    new[k].name = new[k].data.name = f"wheel_{k}"
DST.parent.mkdir(parents=True, exist_ok=True)
export(DST)

tris = {o.name: cp.tris(o) for o in body + list(new.values()) if o.type == "MESH"}
info.update({
    "glb": str(DST), "size_mb": round(DST.stat().st_size / 1e6, 2), "wheels_from": str(KIT),
    "camber_deg": CAMBER, "sink_m": SINK,
    "triangles": tris, "triangles_total": sum(tris.values()),
    "wheel_radius_m": {k: round(r, 3) for k, r in radius.items()},
    # glTF axes (+Y up, nose toward +Z): x, y, z = Blender x, z, -y
    "wheel_centres_gltf": {k: [round(new[k].location.x, 3), round(new[k].location.z, 3),
                               round(-new[k].location.y, 3)] for k in KEYS},
})
info.pop("source_triangles_note", None)
DST.with_suffix(".json").write_text(json.dumps(info, indent=2) + "\n")
print("WROTE", DST, info["size_mb"], "MB")

if PROOF:
    Path(PROOF).mkdir(parents=True, exist_ok=True)
    shot = cp.proof_scene(sc, PROOF)
    L = float(info.get("length_m", 5.6))
    fl = pos["FL"]
    views = {"side": ((L * 1.25, 0.0, 0.7), (0, 0, 0.4), 45),
             "front": ((L * 0.6, -L * 0.85, 1.3), (0.2, -0.2 * L, 0.35), 50),
             "wheel": (fl + Vector((1.8, -1.2, 0.2)), fl, 50)}
    for name, (loc, target, lens) in views.items():
        for k in KEYS:
            old[k].hide_render, new[k].hide_render = False, True
        shot(f"before_{name}", loc, target, lens)
        for k in KEYS:
            old[k].hide_render, new[k].hide_render = True, False
        shot(f"after_{name}", loc, target, lens)
