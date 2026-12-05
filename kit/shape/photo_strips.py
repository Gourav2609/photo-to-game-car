"""Build clean body parts (sills, ledges, skirts) from lines traced on the matched photo: each traced line is placed
in 3D where its camera rays meet a side plane at a chosen distance from the car's middle; consecutive lines are
joined into smooth strips. The generated body's own faces behind the new strips can be removed. Strips are built
on the photo's side and mirrored to the other side. They take the body's material, so paint and projected
livery apply as usual.

  Blender -b --python-exit-code 1 -P kit/shape/photo_strips.py -- <car.glb> <camera.json> <strips.json> <out.glb>

strips.json:
  {"side": -1,                    # the photo's side of the car: -1 = negative x
   "y_range": [-0.8, 0.72],       # build only within this stretch along the car (metres)
   "lines": [{"name": "a", "x": 0.86, "pts": [[px, py], ...]},          # traced line, placed at |x| = 0.86 m
             {"name": "b", "x": 0.99, "from": "a", "dz": -0.03}],       # or a copy of another line moved down
   "strips": ["a", "b", "c"],     # lines joined in order (a-b, b-c)
   "remove": {"z": [0.12, 0.29], "x_min": 0.80}}  # body faces in this height band, beyond this |x|, inside y_range
Settings (environment):  STEPS=80 stations along the car
"""
import json, os, sys
import bpy, bmesh
import numpy as np
from mathutils import Matrix, Vector

SRC, CAM, SPEC, OUT = sys.argv[sys.argv.index("--") + 1:][:4]
STEPS = int(os.environ.get("STEPS", 80))
spec = json.load(open(SPEC))
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=SRC)
sc = bpy.context.scene
body = [o for o in sc.objects if o.type == "MESH" and o.name.startswith("body")][0]
c = json.load(open(CAM)); R = Matrix(c["rotation_matrix"]); O = Vector(c["location"]); f = c["lens_mm"]
sw = c.get("sensor_width_mm", 36); W, H = c["image"]["width"], c["image"]["height"]
S = spec["side"]; y0, y1 = spec["y_range"]


def placed(pts, x):
    out = []
    for px, py in pts:
        d = R @ Vector(((px / W - 0.5) * sw, -(py / H - 0.5) * sw * H / W, -f))
        t = (S * x - O.x) / d.x
        p = O + d * t
        out.append((p.y, p.z))
    out.sort()
    return np.array(out)


lines = {}
for ln in spec["lines"]:
    if "pts" in ln:
        yz = placed(ln["pts"], ln["x"])
    else:
        src = lines[ln["from"]]; yz = src["yz"].copy(); yz[:, 1] += ln.get("dz", 0)
    lines[ln["name"]] = {"x": ln.get("x", lines.get(ln.get("from"), {}).get("x")), "yz": yz}
    print(ln["name"], "y", round(yz[0, 0], 3), "to", round(yz[-1, 0], 3), "z", round(yz[:, 1].min(), 3), "to", round(yz[:, 1].max(), 3), flush=True)
ys = np.linspace(y0, y1, STEPS)


def at(name):
    L = lines[name]; yz = L["yz"]
    z = np.interp(ys, yz[:, 0], yz[:, 1])                  # held flat past a line's traced ends
    return np.stack([np.full_like(ys, S * L["x"]), ys, z], 1)


rows = [at(n) for n in spec["strips"]]
bm = bmesh.new()
for side in (1, -1):
    vs = [[bm.verts.new(tuple(p * np.array([side, 1, 1]))) for p in row] for row in rows]
    for a, b in zip(vs, vs[1:]):
        for i in range(STEPS - 1):
            q = (a[i], a[i + 1], b[i + 1], b[i]) if side == 1 else (a[i], b[i], b[i + 1], a[i + 1])
            fc = bm.faces.new(q); fc.smooth = True
bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
for fc in bm.faces:                                        # outward: away from the car's middle
    if (fc.normal.x * fc.calc_center_median().x) < 0:
        fc.normal_flip()
me = bpy.data.meshes.new("sill_strips"); bm.to_mesh(me); bm.free()
if body.data.materials:
    me.materials.append(body.data.materials[0])
ob = bpy.data.objects.new("body_sill", me); sc.collection.objects.link(ob)
print("strips", len(me.polygons), "faces", flush=True)

if "remove" in spec:                                       # the generated body's own faces behind the new strips
    rz0, rz1 = spec["remove"]["z"]; xm = spec["remove"]["x_min"]
    mw = body.matrix_world
    bm = bmesh.new(); bm.from_mesh(body.data); bm.transform(mw)
    gone = [fc for fc in bm.faces if (lambda p: y0 <= p.y <= y1 and rz0 <= p.z <= rz1 and abs(p.x) >= xm)(fc.calc_center_median())]
    bmesh.ops.delete(bm, geom=gone, context="FACES")
    bm.transform(mw.inverted()); bm.to_mesh(body.data); bm.free()
    print("removed", len(gone), "body faces behind the strips", flush=True)
bpy.ops.export_scene.gltf(filepath=OUT, export_format="GLB", export_normals=True)
print("WROTE", OUT, flush=True)
