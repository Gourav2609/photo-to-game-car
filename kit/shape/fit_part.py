"""Put one separately generated part (mirror, rear wing, ...) onto a car so that it matches the photo: the part is
turned, scaled and moved until its outline, seen through the photo's camera, covers the part's outline in the
photo. How far away it sits comes from the old body: the part goes where the body's own version of it is. The
body's old version of the part is then removed.

  Blender -b --python-exit-code 1 -P kit/shape/fit_part.py -- <car.glb> <part.glb> <camera.json> <mask.png> <out.glb>

mask.png: same size as the photo, white where the part is (cut it out of the photo, as for the generator's input).
A single picture cannot say how deep a part is, so the result is right for the photo's view and only roughly right
from other sides.
Settings (environment):
  NAME=part       the new object is called body_part_<NAME>; its materials are renamed keep_* (own colours kept)
  FACES=120000    thin a denser part down to about this many faces
  REACH=0.8       metres: body points inside the mask up to this far behind the nearest one count as the old part
                  (sets how far away the new part sits); CLEAR=<metres> the same for removing old faces (default
                  REACH; make it smaller when a panel sits close behind the part, such as a door behind a mirror)
  MIRROR=0        1 = also put a mirror-image copy on the other side of the car and remove the old one there
  TRIES=1400      outline comparisons spent on the search; SEED=1
  STRETCH=0       1 = the part may also be stretched along its own axes (a part generated from an angled picture
                  can come out squashed)
  KEEP_OLD=0      1 = leave the body's old version in place
"""
import json, math, os, sys
import bpy, bmesh
import numpy as np
from mathutils import Matrix, Vector

CAR, PART, CAM, MASK, OUT = sys.argv[sys.argv.index("--") + 1:][:5]
E = lambda k, d: float(os.environ.get(k, d))
NAME = os.environ.get("NAME", "part")
c = json.load(open(CAM))
R = np.array(c["rotation_matrix"]); O = np.array(c["location"]); f = c["lens_mm"]; sw = c.get("sensor_width_mm", 36)
IW, IH = c["image"]["width"], c["image"]["height"]
right, upv, back = R[:, 0], R[:, 1], R[:, 2]              # camera axes in the world (it looks along -back)


def project(p):
    q = (p - O) @ R
    z = -q[:, 2]
    return np.stack([(0.5 + q[:, 0] * f / z / sw) * IW, (0.5 - q[:, 1] * f / z / (sw * IH / IW)) * IH], 1), z


bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=CAR)
sc = bpy.context.scene
bodies = [o for o in sc.objects if o.type == "MESH" and o.name.startswith("body") and not o.name.startswith("body_part_")]
before = set(sc.objects)
bpy.ops.import_scene.gltf(filepath=PART)
new = [o for o in sc.objects if o not in before and o.type == "MESH"]
bpy.ops.object.select_all(action="DESELECT")
for o in new:
    o.select_set(True)
bpy.context.view_layer.objects.active = new[0]
if len(new) > 1:
    bpy.ops.object.join()
part = bpy.context.view_layer.objects.active
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
for o in [o for o in sc.objects if o not in before and o is not part]:
    bpy.data.objects.remove(o, do_unlink=True)
print("part faces", len(part.data.polygons), flush=True)
if E("FACES", 120000) < len(part.data.polygons):
    dm = part.modifiers.new("thin", "DECIMATE"); dm.ratio = E("FACES", 120000) / len(part.data.polygons)
    bpy.ops.object.modifier_apply(modifier="thin")
for i, m in enumerate([s.material for s in part.material_slots if s.material]):
    if not m.name.startswith("keep_"):
        m.name = f"keep_{NAME}_{i}"

# the part's outline in the photo, on a coarse grid round it
img = bpy.data.images.load(MASK)
mk = np.array(img.pixels[:]).reshape(img.size[1], img.size[0], -1)[::-1, :, 0] > 0.5      # top row first
ys, xs = np.where(mk)
x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
pad = int(0.25 * max(x1 - x0, y1 - y0)) + 4
gx0, gy0, gx1, gy1 = x0 - pad, y0 - pad, x1 + pad, y1 + pad
G = 150 / max(gx1 - gx0, gy1 - gy0)                      # grid cells per photo pixel
gw, gh = int((gx1 - gx0) * G) + 1, int((gy1 - gy0) * G) + 1
target = np.zeros((gh, gw), bool)
yy, xx = np.mgrid[0:gh, 0:gw]
sx, sy = np.clip((xx / G + gx0).astype(int), 0, IW - 1), np.clip((yy / G + gy0).astype(int), 0, IH - 1)
target = mk[sy, sx] & (xx / G + gx0 >= 0) & (xx / G + gx0 < IW) & (yy / G + gy0 >= 0) & (yy / G + gy0 < IH)

# where the body's own version of the part is: body points inside the outline, nearest first
inside = []
for b in bodies:
    P = np.array([(b.matrix_world @ v.co)[:] for v in b.data.vertices])
    px, z = project(P)
    ix, iy = px[:, 0].astype(int), px[:, 1].astype(int)
    ok = (ix >= 0) & (ix < IW) & (iy >= 0) & (iy < IH)
    ok[ok] = mk[iy[ok], ix[ok]]
    inside.append(z[ok])
inside = np.concatenate(inside)
cxp, cyp = xs.mean(), ys.mean()
ray = R @ np.array([(cxp / IW - 0.5) * sw, -(cyp / IH - 0.5) * sw * IH / IW, -f]); ray /= np.linalg.norm(ray)
near = np.percentile(inside, 5) if len(inside) else np.linalg.norm(O)
depth = float(np.median(inside[inside < near + E("REACH", 0.8)])) if len(inside) else near
depth /= float(-(ray @ back))                            # distance along the ray for that camera depth
anchor = O + ray * depth
print(f"old part: {len(inside)} body points inside the outline; placing the new part {depth:.2f} m from the camera", flush=True)

V = np.array([v.co[:] for v in part.data.vertices])
rng = np.random.default_rng(int(E("SEED", 1)))
V = V[rng.choice(len(V), min(len(V), 40000), replace=False)]
vc = (V.max(0) + V.min(0)) / 2; V0 = V - vc
size_px = math.hypot(x1 - x0, y1 - y0); size_m = size_px * depth * sw / (f * IW)
s0 = size_m / np.linalg.norm(V.max(0) - V.min(0))


def rot(a):
    th = np.linalg.norm(a)
    if th < 1e-9:
        return np.eye(3)
    k = a / th; K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


STRETCH = E("STRETCH", 0)                                # 1 = the part may also stretch along its own axes


def place(R0, p):
    Rm = rot(p[:3]) @ R0
    return Rm, s0 * math.exp(p[3]) * np.exp(np.array([p[6], p[7], 0.0])), anchor + right * p[4] * size_m + upv * p[5] * size_m


def pool(a, k):
    h, w = a.shape[0] // k * k, a.shape[1] // k * k
    return a[:h, :w].reshape(h // k, k, w // k, k).any((1, 3))


TARGETS = [target, pool(target, 2), pool(target, 4)]     # fine and coarse: coarse pulls a thin part into place


def score(R0, p):
    Rm, s, t = place(R0, p)
    px, _ = project((V0 * s) @ Rm.T + t)
    gxi, gyi = ((px[:, 0] - gx0) * G).astype(int), ((px[:, 1] - gy0) * G).astype(int)
    ok = (gxi >= 1) & (gxi < gw - 1) & (gyi >= 1) & (gyi < gh - 1)
    occ = np.zeros((gh, gw), bool)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            occ[gyi[ok] + dy, gxi[ok] + dx] = True
    out = (~ok).mean()                                   # points outside the grid count against the pose
    tot = 0.0
    for k_, tg in zip((1, 2, 4), TARGETS):
        oc = occ if k_ == 1 else pool(occ, k_)
        tot += (oc & tg).sum() / max((oc | tg).sum(), 1)
    return tot / 3 - out


def climb(R0, p, n, step):
    best = score(R0, p); stale = 0
    for _ in range(n):
        q = p + rng.normal(0, 1, 8) * step * np.array([1, 1, 1, 0.5, 0.35, 0.35, 0.4 * STRETCH, 0.4 * STRETCH])
        q[6:] = np.clip(q[6:], -0.6, 0.6)
        sq = score(R0, q)
        if sq > best:
            best, p, stale = sq, q, 0
        else:
            stale += 1
            if stale > 25:
                step *= 0.7; stale = 0
    return best, p


starts = []                                              # the 24 ways to stand a box on its faces
for a in range(3):
    for sa in (1, -1):
        for b in range(3):
            if b == a:
                continue
            for sb in (1, -1):
                X = np.zeros(3); X[a] = sa; Y = np.zeros(3); Y[b] = sb
                starts.append(np.stack([X, Y, np.cross(X, Y)], 1))
TRIES = int(E("TRIES", 1400))
first = sorted(((climb(R0, np.zeros(8), 20, 0.12), i) for i, R0 in enumerate(starts)), key=lambda t: -t[0][0])
best = (-9, None, None)
for (sc0, p0), i in first[:4]:
    sc1, p1 = climb(starts[i], p0, (TRIES - 24 * 20) // 4, 0.15)
    if sc1 > best[0]:
        best = (sc1, starts[i], p1)
Rm, s, t = place(best[1], best[2])
print(f"outline match {best[0]:.3f} (1 = the same outline at fine and coarse scale); scale {np.round(s, 4)}", flush=True)
A = Rm * s[None, :]                                      # stretch along the part's own axes, then turn
M = Matrix.Translation(Vector(t)) @ Matrix([[*A[0], 0], [*A[1], 0], [*A[2], 0], [0, 0, 0, 1]]) @ Matrix.Translation(Vector(-vc))
part.data.transform(M); part.name = f"body_part_{NAME}"
parts = [part]
MIRROR = os.environ.get("MIRROR", "0") == "1"
if MIRROR:
    tw = part.copy(); tw.data = part.data.copy(); sc.collection.objects.link(tw)
    tw.data.transform(Matrix.Diagonal(Vector((-1, 1, 1, 1))))
    bm = bmesh.new(); bm.from_mesh(tw.data); bmesh.ops.reverse_faces(bm, faces=bm.faces); bm.to_mesh(tw.data); bm.free()
    tw.name = f"body_part_{NAME}_other"

if os.environ.get("KEEP_OLD", "0") != "1":               # remove the body's old version (and its twin with MIRROR)
    for b in bodies:
        me = b.data
        cn = np.empty(len(me.corner_normals) * 3); me.corner_normals.foreach_get("vector", cn)
        me.attributes.new("keepn", "FLOAT_VECTOR", "CORNER").data.foreach_set("vector", cn)
        bm = bmesh.new(); bm.from_mesh(me)
        cen = np.array([(b.matrix_world @ fc.calc_center_median())[:] for fc in bm.faces])
        kill = np.zeros(len(cen), bool)
        for flip in ((1, -1) if MIRROR else (1,)):
            px, z = project(cen * np.array([flip, 1, 1]))
            ix, iy = px[:, 0].astype(int), px[:, 1].astype(int)
            ok = (ix >= 0) & (ix < IW) & (iy >= 0) & (iy < IH)
            ok[ok] = mk[iy[ok], ix[ok]]
            if ok.any():
                ok &= z < np.percentile(z[ok], 2) + E("CLEAR", E("REACH", 0.8))
            kill |= ok
        bm.faces.ensure_lookup_table()
        bmesh.ops.delete(bm, geom=[bm.faces[i] for i in np.where(kill)[0]], context="FACES")
        bm.to_mesh(me); bm.free(); me.update()
        kn = np.empty(len(me.loops) * 3); me.attributes["keepn"].data.foreach_get("vector", kn); kn = kn.reshape(-1, 3)
        kn /= np.linalg.norm(kn, axis=1, keepdims=True) + 1e-12
        me.attributes.remove(me.attributes["keepn"]); me.normals_split_custom_set([tuple(x) for x in kn])
        print(f"{b.name}: removed {int(kill.sum())} old faces", flush=True)
bpy.ops.export_scene.gltf(filepath=OUT, export_format="GLB", export_normals=True)
print("WROTE", OUT, flush=True)
