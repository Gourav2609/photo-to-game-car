"""Rebuild the studio lighting a glossy car was photographed in, from the photo itself: the car is used as a mirror
ball. Each paint pixel of the photo is traced back through the matched camera to the 3D car, reflected off the
car's surface there, and its brightness (corrected for how much a clear coat reflects at that angle) is plotted
in that reflected direction of an all-round (equirectangular) light map. Directions the car never reflects are
filled from their neighbours. Writes <out>.npy (linear RGB, top row first); kit/match/env_finish.py turns it into a .hdr light map for
render_studio.py HDRI=<map.hdr>.

  Blender -b --python-exit-code 1 -P kit/match/env_from_photo.py -- <car.glb> <camera.json> <photo> <paint mask png> <out.hdr>

<paint mask>: white where the photo shows plain paint (no livery, glass, wheels, lights), photo size.
Settings (environment):
  SCALE=0.5    trace every pixel of the photo at this scale (0.5 of 2048 px = 1024 px)
  ENV_W=1024   width of the light map (height is half)
  IOR=1.55     clear coat refractive index (for how much it reflects)
  BASE=0.004   the paint's own colour under the coat, taken off before plotting
"""
import json, math, os, sys
import bpy
import numpy as np
from mathutils import Matrix, Vector

CAR, CAM, PHOTO, MASK, OUT = sys.argv[sys.argv.index("--") + 1:][:5]
E = lambda k, d: float(os.environ.get(k, d))
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=CAR)
sc = bpy.context.scene
dg = bpy.context.evaluated_depsgraph_get()

c = json.load(open(CAM))
R = Matrix(c["rotation_matrix"]); O = Vector(c["location"]); f = c["lens_mm"]; sw = c.get("sensor_width_mm", 36)

img = bpy.data.images.load(PHOTO); PW, PH = img.size
px = np.array(img.pixels[:], np.float32).reshape(PH, PW, 4)[::-1, :, :3]           # top row first, linear colour
mk = bpy.data.images.load(MASK); mk.colorspace_settings.name = "Non-Color"
mpx = np.array(mk.pixels[:], np.float32).reshape(mk.size[1], mk.size[0], 4)[::-1, :, 0]
S = E("SCALE", 0.5); W, H = int(PW * S), int(PH * S)
ys, xs = np.mgrid[0:H, 0:W]
EW = int(E("ENV_W", 1024)); EH = EW // 2
acc = np.zeros((EH, EW, 3)); wsum = np.zeros((EH, EW)); links = []
F0 = ((E("IOR", 1.55) - 1) / (E("IOR", 1.55) + 1)) ** 2; BASE = E("BASE", 0.004)

# mesh data for smooth (interpolated) normals
meshes = {}
def corner_normals(ob):
    if ob.name not in meshes:
        ev = ob.evaluated_get(dg); me = ev.to_mesh()
        cn = np.empty(len(me.corner_normals) * 3); me.corner_normals.foreach_get("vector", cn)
        loops = [list(p.loop_indices) for p in me.polygons]; verts = [list(p.vertices) for p in me.polygons]
        co = np.empty(len(me.vertices) * 3); me.vertices.foreach_get("co", co)
        meshes[ob.name] = (cn.reshape(-1, 3), loops, verts, co.reshape(-1, 3), ev.matrix_world.copy())
    return meshes[ob.name]

hits = 0
for y in range(H):
    for x in range(W):
        u, v = (x + 0.5) / W, (y + 0.5) / H
        if mpx[int(v * mk.size[1]), int(u * mk.size[0])] < 0.5:
            continue
        d = (R @ Vector(((u - 0.5) * sw, -(v - 0.5) * sw * H / W, -f))).normalized()
        ok, loc, nrm, idx, ob, _ = sc.ray_cast(dg, O, d)
        if not ok or not ob.name.startswith("body"):
            continue
        cn, loops, verts, co, mw = corner_normals(ob)
        li, vi = loops[idx], verts[idx]
        if len(vi) == 3:                                  # barycentric blend of the three corner normals
            lp = mw.inverted() @ loc
            a, b, cc = (Vector(co[i]) for i in vi)
            v0, v1, v2 = b - a, cc - a, lp - a
            d00, d01, d11, d20, d21 = v0.dot(v0), v0.dot(v1), v1.dot(v1), v2.dot(v0), v2.dot(v1)
            den = d00 * d11 - d01 * d01 or 1e-12
            wb = (d11 * d20 - d01 * d21) / den; wc = (d00 * d21 - d01 * d20) / den; wa = 1 - wb - wc
            n = Vector(cn[li[0]] * wa + cn[li[1]] * wb + cn[li[2]] * wc)
            n = (mw.to_3x3().inverted().transposed() @ n).normalized()
        else:
            n = nrm
        if n.dot(d) > 0:
            n = -n
        r = d - 2 * d.dot(n) * n
        cos = max(0.0, -d.dot(n))
        F = F0 + (1 - F0) * (1 - cos) ** 5
        col = px[min(PH - 1, int(v * PH)), min(PW - 1, int(u * PW))]
        L = np.clip((col - BASE) / F, 0, 50)
        eu = (-math.atan2(r.y, r.x) / (2 * math.pi) + 0.5) % 1.0
        ev_ = math.atan2(r.z, math.hypot(r.x, r.y)) / math.pi + 0.5
        ex, ey = min(EW - 1, int(eu * EW)), min(EH - 1, int((1 - ev_) * EH))
        acc[ey, ex] += L; wsum[ey, ex] += 1; hits += 1; links.append((x, y, ex, ey))
print("plotted", hits, "pixels into", int((wsum > 0).sum()), "map cells", flush=True)

env = np.zeros_like(acc); have = wsum > 0
env[have] = acc[have] / wsum[have][:, None]
# fill the gaps: push-pull (average down to coarse levels, then fill holes from the coarse level)
lev = [(env, have.astype(np.float32))]
while lev[-1][0].shape[0] > 4:
    e, w = lev[-1]
    h2, w2 = e.shape[0] // 2, e.shape[1] // 2
    ew = (e * w[..., None])[:h2 * 2, :w2 * 2].reshape(h2, 2, w2, 2, 3).sum((1, 3))
    ww = w[:h2 * 2, :w2 * 2].reshape(h2, 2, w2, 2).sum((1, 3))
    lev.append((np.where(ww[..., None] > 0, ew / np.maximum(ww, 1e-9)[..., None], 0), (ww > 0).astype(np.float32)))
for i in range(len(lev) - 2, -1, -1):
    e, w = lev[i]; up = np.repeat(np.repeat(lev[i + 1][0], 2, 0), 2, 1)
    up = np.pad(up, ((0, e.shape[0] - up.shape[0]), (0, e.shape[1] - up.shape[1]), (0, 0)), mode="edge")
    lev[i] = (np.where(w[..., None] > 0, e, up), np.ones_like(w))
env = lev[0][0]
np.save(OUT + ".npy", env.astype(np.float32))               # rows top to bottom, RGB, linear
np.save(OUT + "_links.npy", np.array(links, np.int32))      # photo pixel (at SCALE) -> map cell, for env_refine.py
print("WROTE", OUT + ".npy", "max", round(float(env.max()), 2), "mean", round(float(env.mean()), 3), flush=True)
