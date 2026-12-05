"""Cut a generated body back to the real car's outline, as traced on the matched photo: body faces that the photo
camera looks at inside a traced shape are removed (hidden ones behind them too, up to a set reach), and faces
crossing the shape's edge are cut along it, so the new outline is clean. Use it where the generated body spills outside the real outline (ragged bodywork hanging under
a splitter, a corner that is too wide). The cut is made for that one camera: from other sides the body is left
open where it was cut, so use it for the photo-matched render, not for a game model.

  Blender -b --python-exit-code 1 -P kit/shape/trim_to_photo.py -- <car.glb> <camera.json> <trim.json> <out.glb>

trim.json: {"erase": [{"name": "under splitter", "poly": [[x, y], ...] photo pixels, "reach": 1.0}, ...]}
  reach: metres. Only faces up to this far behind the nearest body face inside the shape are removed, so parts
  of the car far behind the shape (the other end of the car) are kept.
Settings (environment):  NAMES=body   objects whose name starts with this are cut
"""
import json, os, sys
import bpy, bmesh
import numpy as np
from mathutils import Vector

SRC, CAM, SPEC, OUT = sys.argv[sys.argv.index("--") + 1:][:4]
NAMES = os.environ.get("NAMES", "body")
spec = json.load(open(SPEC))
c = json.load(open(CAM))
R = np.array(c["rotation_matrix"]); O = np.array(c["location"]); f = c["lens_mm"]; sw = c.get("sensor_width_mm", 36)
IW, IH = c["image"]["width"], c["image"]["height"]


def project(p):
    q = (p - O) @ R
    z = -q[:, 2]
    return np.stack([(0.5 + q[:, 0] * f / z / sw) * IW, (0.5 - q[:, 1] * f / z / (sw * IH / IW)) * IH], 1), z


def ray(px, py):
    d = R @ np.array([(px / IW - 0.5) * sw, -(py / IH - 0.5) * sw * IH / IW, -f])
    return d / np.linalg.norm(d)


def inside(px, poly):
    x, y = px[:, 0], px[:, 1]; res = np.zeros(len(px), bool)
    for (x0, y0), (x1, y1) in zip(poly, poly[1:] + poly[:1]):
        res ^= ((y0 > y) != (y1 > y)) & (x < (x1 - x0) * (y - y0) / (y1 - y0 + 1e-12) + x0)
    return res


bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=SRC)
for o in [o for o in bpy.context.scene.objects if o.type == "MESH" and o.name.startswith(NAMES)]:
    me = o.data
    cn = np.empty(len(me.corner_normals) * 3); me.corner_normals.foreach_get("vector", cn)
    me.attributes.new("keepn", "FLOAT_VECTOR", "CORNER").data.foreach_set("vector", cn)   # shading normals survive the cut
    bm = bmesh.new(); bm.from_mesh(me); bm.transform(o.matrix_world)
    lay = bm.faces.layers.int.new("cand")
    removed = 0
    for er in spec["erase"]:
        poly = [tuple(p) for p in er["poly"]]; reach = er.get("reach", 1.0)
        xs = [p[0] for p in poly]; ys = [p[1] for p in poly]
        bm.verts.ensure_lookup_table()
        vp, _ = project(np.array([v.co[:] for v in bm.verts]))
        near = (vp[:, 0] > min(xs) - 5) & (vp[:, 0] < max(xs) + 5) & (vp[:, 1] > min(ys) - 5) & (vp[:, 1] < max(ys) + 5)
        for fc in bm.faces:                                   # faces that may touch the shape: marked, and their pieces stay marked
            fc[lay] = 1 if any(near[v.index] for v in fc.verts) else 0
        for a, b in zip(poly, poly[1:] + poly[:1]):
            n = np.cross(ray(*a), ray(*b)); n /= np.linalg.norm(n) + 1e-12
            lo = (min(a[0], b[0]) - 3, min(a[1], b[1]) - 3); hi = (max(a[0], b[0]) + 3, max(a[1], b[1]) + 3)
            faces = []
            for fc in bm.faces:
                if not fc[lay]:
                    continue
                p, _ = project(np.array([v.co[:] for v in fc.verts]))
                if p[:, 0].max() > lo[0] and p[:, 0].min() < hi[0] and p[:, 1].max() > lo[1] and p[:, 1].min() < hi[1]:
                    faces.append(fc)
            if not faces:
                continue
            geom = set(faces)
            for fc in faces:
                geom.update(fc.edges); geom.update(fc.verts)
            bmesh.ops.bisect_plane(bm, geom=list(geom), dist=1e-6, plane_co=Vector(O), plane_no=Vector(n))
        cand = [fc for fc in bm.faces if fc[lay]]
        cen = np.array([fc.calc_center_median()[:] for fc in cand])
        px, z = project(cen)
        ins = inside(px, poly)
        if ins.any():
            ins &= z < np.percentile(z[ins], 2) + reach
        kill = [fc for fc, k in zip(cand, ins) if k]
        bmesh.ops.delete(bm, geom=kill, context="FACES")
        removed += len(kill)
        print(f"{o.name}: {er['name']}: removed {len(kill)} faces", flush=True)
    bm.faces.layers.int.remove(bm.faces.layers.int["cand"])
    bm.transform(o.matrix_world.inverted())
    bm.to_mesh(me); bm.free(); me.update()
    kn = np.empty(len(me.loops) * 3); me.attributes["keepn"].data.foreach_get("vector", kn); kn = kn.reshape(-1, 3)
    kn /= np.linalg.norm(kn, axis=1, keepdims=True) + 1e-12
    me.attributes.remove(me.attributes["keepn"])
    me.normals_split_custom_set([tuple(x) for x in kn])
bpy.ops.export_scene.gltf(filepath=OUT, export_format="GLB", export_normals=True)
print("WROTE", OUT, flush=True)
