"""From a generated car (one fused mesh with its own texture) to game parts that keep the generator's own look:
a body and four wheels as separate parts, each thinned to a game's triangle count, in the game frame (metres, nose
toward -Y, the car's left toward +X, up +Z, tyres on z = 0). The wheels are the generator's own wheels, cut out of
the mesh where the car touches the ground, each with its origin on its own centre so a game can spin and steer it.
The result is what kit/rig/rig_car.py takes.

  Blender -b --python-exit-code 1 -P kit/rig/car_parts.py -- <generated.glb> <out.glb>

Settings (environment):
  LENGTH=3.645        overall length in metres (the model is scaled to it)
  NOSE=+x             which way the nose points in the generated file: +x, -x, +y or -y (look at it first)
  BODY_FACES=420000   triangles kept in the body; WHEEL_FACES=60000 in each wheel
  COLOR_PX=0 MAP_PX=0 if given, the colour picture and the other pictures are made this size (0 = as they are)
  ROUND=1             the tread of each tyre is made a true circle (a generated tyre is flat where it stands)
  PIECE_OFF=0.05      loose pieces in a wheel's cut whose middle lies further than this from the axle go back to the body
  WHEEL_FROM=         e.g. RL=FL,RR=FR: these wheels are replaced by copies of other wheels (for wheels that came out
                      distorted), each standing on its own found centre
  SQUARE=1            a wheel that leans or points in or out by more than SQUARE_MIN=0.5 degrees is stood square
  RELIEF=1            0 leaves the generator's relief (normal) map out: after thinning it can show as blocky patches
  ROUGH_ADD=0 ROUGH_MUL=1   the generator's roughness is changed to ADD + MUL x itself (a generated paint is often a
                      near mirror, which shows every lump of a thinned mesh; 0.22 and 0.78 give a calmer gloss)
  SHARP=40            edges sharper than this many degrees keep a hard shading edge
Prints, for each wheel: its centre and radius from a circle fitted to the tread, how far the tread is from round
(millimetres), and how far the wheel leaned. A tread more than a few millimetres out of round will wobble when it
spins: use built wheels (kit/wheels/steel_wheels.py) in that case.
Memory: the whole job stays in arrays until the thinning, which is the heavy step (a 5 million triangle car: see
the peak the guard prints).
"""
import math, os, sys
import bpy
import numpy as np

SRC, OUT = sys.argv[sys.argv.index("--") + 1:][:2]
E = lambda k, d: float(os.environ.get(k, d))
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=SRC)
sc = bpy.context.scene
ms = [o for o in sc.objects if o.type == "MESH"]
bpy.ops.object.select_all(action="DESELECT")
for o in ms:
    o.select_set(True)
bpy.context.view_layer.objects.active = ms[0]
if len(ms) > 1:
    bpy.ops.object.join()
src = bpy.context.view_layer.objects.active
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
me = src.data
MAT = me.materials[0]; MAT.use_fake_user = True
nv, nl, nf = len(me.vertices), len(me.loops), len(me.polygons)
co = np.empty(nv * 3, np.float32); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3).astype(np.float64)
lv = np.empty(nl, np.int32); me.loops.foreach_get("vertex_index", lv)
ls = np.empty(nf, np.int32); me.polygons.foreach_get("loop_start", ls)
lt = np.empty(nf, np.int32); me.polygons.foreach_get("loop_total", lt)
assert (lt == 3).all(), "the generated mesh must be triangles"
tri = lv[ls[:, None] + np.arange(3)[None, :]]
uv = np.empty(nl * 2, np.float32); me.uv_layers.active.data.foreach_get("uv", uv)
uvf = uv.reshape(-1, 2)[ls[:, None] + np.arange(3)[None, :]]
print(f"generated car: {nf} triangles, {nv} points", flush=True)
for o in list(sc.objects):
    bpy.data.objects.remove(o, do_unlink=True)
bpy.data.meshes.remove(me)

# points at the same place become one point (a generated mesh is split along every edge of its texture layout;
# thinning a split mesh opens cracks there). The texture layout stays per triangle corner.
key = np.round(co * 2e5).astype(np.int64)
_, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
co = co[first]; tri = inv.reshape(-1)[tri]
ok = (tri[:, 0] != tri[:, 1]) & (tri[:, 1] != tri[:, 2]) & (tri[:, 0] != tri[:, 2])
tri, uvf = tri[ok], uvf[ok]
print(f"joined: {nv} -> {len(co)} points; {int((~ok).sum())} empty triangles dropped", flush=True)

# game frame
nose = os.environ.get("NOSE", "+x")
x, y = co[:, 0].copy(), co[:, 1].copy()
if nose == "+x": co[:, 0], co[:, 1] = y, -x
elif nose == "-x": co[:, 0], co[:, 1] = -y, x
elif nose == "+y": co[:, 0], co[:, 1] = -x, -y
k = E("LENGTH", 3.645) / (co[:, 1].max() - co[:, 1].min()); co *= k
co[:, 0] -= (co[:, 0].max() + co[:, 0].min()) / 2; co[:, 1] -= (co[:, 1].max() + co[:, 1].min()) / 2; co[:, 2] -= co[:, 2].min()
S = co.max(0) - co.min(0)
print(f"size {S[1]:.3f} long, {S[0]:.3f} wide, {S[2]:.3f} high (metres)", flush=True)

# the four tyres: where the car touches the ground
low = co[co[:, 2] < 0.04]
fc = co[tri].mean(1)
part = np.zeros(len(tri), np.int8)                       # 0 body, 1..4 wheels
found = []
for wi, (name, sx, sy) in enumerate((("FL", 1, -1), ("FR", -1, -1), ("RL", 1, 1), ("RR", -1, 1)), 1):
    c = low[(np.sign(low[:, 0]) == sx) & (np.sign(low[:, 1]) == sy)]
    # the tyre's own patch: the points furthest out from the car's middle (real underside parts may hang low too)
    c = c[np.abs(c[:, 0]) > np.abs(c[:, 0]).max() - 0.30]
    yc = float(np.median(c[:, 1])); xin, xout = float(np.abs(c[:, 0]).min()), float(np.abs(c[:, 0]).max())
    col = co[(np.abs(co[:, 1] - yc) < 0.04) & (np.abs(co[:, 0]) > xin) & (np.abs(co[:, 0]) < xout + 0.02) & (np.sign(co[:, 0]) == sx)]
    zs = np.sort(col[:, 2]); gaps = np.where(np.diff(zs) > 0.03)[0]
    R = float(zs[gaps[0]] if len(gaps) else zs.max()) / 2
    m = (fc[:, 0] * sx > xin - 0.05) & (fc[:, 0] * sx < xout + 0.08) & (np.hypot(fc[:, 1] - yc, fc[:, 2] - R) < R + 0.012)
    part[m] = wi
    found.append((name, sx, yc, xin, xout, R))
    print(f"wheel {name} found: centre y {yc:.3f}, radius {R:.3f}, tyre x {xin:.3f}..{xout:.3f}, {int(m.sum())} triangles", flush=True)


def circle(py, pz):
    A = np.c_[2 * py, 2 * pz, np.ones(len(py))]; b = py ** 2 + pz ** 2
    (a, c, d), *_ = np.linalg.lstsq(A, b, rcond=None)
    return a, c, math.sqrt(d + a * a + c * c)


def make(name, fmask, pts, origin=(0, 0, 0)):
    t = tri[fmask]; used = np.unique(t); remap = np.full(len(pts), -1, np.int32); remap[used] = np.arange(len(used), dtype=np.int32)
    m = bpy.data.meshes.new(name); m.vertices.add(len(used)); m.loops.add(t.size); m.polygons.add(len(t))
    m.vertices.foreach_set("co", (pts[used] - np.array(origin)).astype(np.float32).ravel())
    m.loops.foreach_set("vertex_index", remap[t].ravel())
    m.polygons.foreach_set("loop_start", np.arange(len(t), dtype=np.int32) * 3)
    try:
        m.polygons.foreach_set("loop_total", np.full(len(t), 3, np.int32))
    except Exception:
        pass
    m.update(calc_edges=True)
    m.uv_layers.new(name="UVMap").data.foreach_set("uv", uvf[fmask].astype(np.float32).ravel())
    m.materials.append(MAT)
    o = bpy.data.objects.new(name, m); sc.collection.objects.link(o); o.location = origin
    return o


objs = []
for wi, (name, sx, yc, xin, xout, R) in enumerate(found, 1):
    cy, cz, r = yc, R, R
    for rnd in range(3):
        # the wheel's triangles, cut round the circle found so far (the first guess can sit centimetres off)
        fm = (part == 0) | (part == wi)
        fm &= (fc[:, 0] * sx > xin - 0.05) & (fc[:, 0] * sx < xout + 0.08) & (np.hypot(fc[:, 1] - cy, fc[:, 2] - cz) < r + 0.012)
        part[part == wi] = 0; part[fm] = wi
        ids = np.unique(tri[fm]); P = co[ids]
        for _ in range(3):                               # circle through the tread's outermost points, every 5 degrees
            ang = np.arctan2(P[:, 2] - cz, P[:, 1] - cy); rad = np.hypot(P[:, 1] - cy, P[:, 2] - cz)
            b = np.clip(((ang + math.pi) / (2 * math.pi) * 72).astype(int), 0, 71)
            top = np.array([np.percentile(rad[b == i], 99) if (b == i).sum() > 20 else np.nan for i in range(72)])
            a = (np.arange(72) + 0.5) / 72 * 2 * math.pi - math.pi; g = ~np.isnan(top)
            cy, cz, r = circle(cy + top[g] * np.cos(a[g]), cz + top[g] * np.sin(a[g]))
    # loose pieces caught in the cut that are not part of the wheel (a mud flap's end, a bit of arch) go back to the
    # body: a wheel's own pieces all sit round its axle, so their middles lie on it
    fi = np.where(part == wi)[0]; t = tri[fi]
    ids, invt = np.unique(t, return_inverse=True); tt = invt.reshape(-1, 3); P = co[ids]
    lab = np.arange(len(ids)); e0 = np.r_[tt[:, 0], tt[:, 1], tt[:, 2]]; e1 = np.r_[tt[:, 1], tt[:, 2], tt[:, 0]]
    for _ in range(400):
        m = np.minimum(lab[e0], lab[e1]); new = lab.copy(); np.minimum.at(new, e0, m); np.minimum.at(new, e1, m)
        for _ in range(4):
            new = new[new]
        if (new == lab).all():
            break
        lab = new
    _, ci = np.unique(lab, return_inverse=True); cnt = np.bincount(ci)
    my, mz = np.bincount(ci, P[:, 1]) / cnt, np.bincount(ci, P[:, 2]) / cnt
    off = np.hypot(my - cy, mz - cz); keepc = off < E("PIECE_OFF", 0.05)
    back = ~keepc[ci[tt[:, 0]]]
    part[fi[back]] = 0
    # ...but bits that lie on the ground are scraps of the tyre's own tread: they are left out altogether (given to
    # the body they would hang beside the wheel when it steers)
    zmax = np.full(len(cnt), -1e9); np.maximum.at(zmax, ci, P[:, 2])
    scrap = (~keepc & (zmax < E("SCRAP_Z", 0.12)))[ci[tt[:, 0]]]
    part[fi[scrap]] = -1
    big = np.argsort(-cnt)[:4]
    print(f"wheel {name}: {len(cnt)} loose pieces; biggest (points, middle off the axle mm): "
          + ", ".join(f"{cnt[i]} {1000 * off[i]:.0f}" for i in big) + f"; {int(back.sum())} triangles in {int((~keepc).sum())} pieces not the wheel's "
          f"({int(scrap.sum())} of them scraps on the ground, left out; the rest given back to the body)", flush=True)
    # what is left of the tyre outside the cut (a generated tyre bulges where it stands, and a distorted one reaches
    # well past the fitted circle): body faces beside the wheel within SCRAP_R of the cut are tyre, and low down
    # within SCRAP_LOW of it; they are left out
    rr_ = np.hypot(fc[:, 1] - cy, fc[:, 2] - cz)
    near_ = (part == 0) & (fc[:, 0] * sx > xin - 0.03) & (fc[:, 0] * sx < xout + 0.04)
    low_ = near_ & ((rr_ < r + E("SCRAP_R", 0.035)) | ((fc[:, 2] < 0.2) & (rr_ < r + E("SCRAP_LOW", 0.05))))
    part[low_] = -1
    if low_.any():
        print(f"wheel {name}: {int(low_.sum())} triangles of tyre left outside the cut, left out", flush=True)
    fm = part == wi
    ids = np.unique(tri[fm]); P = co[ids]

    def tread():
        ang = np.arctan2(P[:, 2] - cz, P[:, 1] - cy); rad = np.hypot(P[:, 1] - cy, P[:, 2] - cz)
        b = np.clip(((ang + math.pi) / (2 * math.pi) * 72).astype(int), 0, 71)
        top = np.array([np.percentile(rad[b == i], 99) if (b == i).sum() > 20 else np.nan for i in range(72)])
        g = ~np.isnan(top); top[~g] = np.interp(np.where(~g)[0], np.where(g)[0], top[g], period=72)
        return ang, rad, top
    for _ in range(3):
        ang, rad, top = tread(); a = (np.arange(72) + 0.5) / 72 * 2 * math.pi - math.pi
        cy, cz, r = circle(cy + top * np.cos(a), cz + top * np.sin(a))
    ang, rad, top = tread()
    was = 1000 * (top.max() - top.min())
    if os.environ.get("ROUND_DEBUG"):
        print("  tread radius every 5 degrees, mm from the circle:", " ".join(f"{1000 * (t_ - r):+.0f}" for t_ in top), flush=True)
    if os.environ.get("ROUND", "1") == "1":
        # make the tread a true circle (a generated tyre is flattened where it stands on the ground, and would hop as
        # it turns): each point of the tyre moves in or out by what the tread is off at its angle, fading to nothing
        # at the rim
        ts = (np.roll(top, 1) + 2 * top + np.roll(top, -1)) / 4
        a = (np.arange(72) + 0.5) / 72 * 2 * math.pi - math.pi
        f = np.interp(ang, a, r / ts, period=2 * math.pi)
        w = np.clip((rad / r - 0.72) / 0.18, 0, 1); w = w * w * (3 - 2 * w)
        sc_ = 1 + w * (f - 1)
        P[:, 1] = cy + (P[:, 1] - cy) * sc_; P[:, 2] = cz + (P[:, 2] - cz) * sc_; co[ids] = P
        ang, rad, top = tread()
    tyre = P[rad > 0.8 * r]
    if os.environ.get("ROUND_DEBUG"):
        print("  tread radius every 5 degrees, mm from the circle:", " ".join(f"{1000 * (t - r):+.0f}" for t in top), flush=True)
    # the axle's line: the direction the tyre is thinnest in
    w_, v_ = np.linalg.eigh(np.cov((tyre - tyre.mean(0)).T)); ax = v_[:, 0] * np.sign(v_[0, 0])
    toe = math.degrees(math.atan2(ax[1], ax[0])); camber = math.degrees(math.atan2(ax[2], ax[0]))
    cx = (tyre[:, 0].min() + tyre[:, 0].max()) / 2
    print(f"wheel {name}: centre ({cx:.3f}, {cy:.3f}, {cz:.3f}), radius {r:.4f}; tread out of round {was:.1f} mm as made, {1000 * (top.max() - top.min()):.1f} mm now "
          f"(spread {1000 * top.std():.1f}); points in or out {toe:+.2f} deg, leans {camber:+.2f} deg; tyre {tyre[:, 0].max() - tyre[:, 0].min():.3f} wide", flush=True)
    if os.environ.get("SQUARE", "1") == "1" and max(abs(toe), abs(camber)) > E("SQUARE_MIN", 0.5):
        # the smallest turn that lays the axle's line along X, about the wheel's centre
        t_ = np.array([1.0, 0, 0]); v = np.cross(ax, t_); s = np.linalg.norm(v); c_ = ax @ t_
        if s > 1e-9:
            vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]); Rm = np.eye(3) + vx + vx @ vx * ((1 - c_) / s ** 2)
            ctr = np.array([cx, cy, cz]); co[ids] = (co[ids] - ctr) @ Rm.T + ctr
            print(f"wheel {name}: stood square", flush=True)
    objs.append((make(f"wheel_{name}", fm, co, (cx, cy, cz)), E("WHEEL_FACES", 60000)))
objs.append((make("body", part == 0, co), E("BODY_FACES", 420000)))
del uv

COPY = dict(kv.split("=") for kv in os.environ.get("WHEEL_FROM", "").split(",") if kv)      # e.g. RL=FL,RR=FR
for o, want in objs:
    if o.name[6:] in COPY:
        continue
    n0 = len(o.data.polygons)
    if n0 > want:
        bpy.ops.object.select_all(action="DESELECT"); o.select_set(True); bpy.context.view_layer.objects.active = o
        md = o.modifiers.new("thin", "DECIMATE"); md.ratio = want / n0
        bpy.ops.object.modifier_apply(modifier="thin")
    o.data.shade_smooth()
    try:
        o.data.set_sharp_from_angle(angle=math.radians(E("SHARP", 40)))
    except Exception as e:
        print("no sharp edges set:", e, flush=True)
    print(f"{o.name}: {n0} -> {len(o.data.polygons)} triangles", flush=True)
for dst, frm in COPY.items():
    o = bpy.data.objects[f"wheel_{dst}"]; old_ = o.data
    o.data = bpy.data.objects[f"wheel_{frm}"].data.copy(); bpy.data.meshes.remove(old_)
    print(f"wheel_{dst}: a copy of wheel_{frm} stands in its place", flush=True)

for im in bpy.data.images:
    if im.size[0] == 0:
        continue
    px = E("COLOR_PX", 0) if im.name.lower().startswith("color") else E("MAP_PX", 0)
    if px and im.size[0] > px:
        im.scale(int(px), int(px)); im.pack()
    print("picture", im.name, tuple(im.size), flush=True)
pb = MAT.node_tree.nodes.get("Principled BSDF")
if pb and os.environ.get("RELIEF", "1") != "1":
    for l in list(pb.inputs["Normal"].links):
        MAT.node_tree.links.remove(l)
    print("relief map left out", flush=True)
ra, rm = E("ROUGH_ADD", 0), E("ROUGH_MUL", 1)
if ra or rm != 1:
    for im in bpy.data.images:
        if im.name.lower().startswith("orm") and im.size[0]:
            px = np.empty(im.size[0] * im.size[1] * 4, np.float32); im.pixels.foreach_get(px)
            g = px[1::4]; before = float(np.median(g)); px[1::4] = np.clip(ra + rm * g, 0, 1)
            im.pixels.foreach_set(px); im.update(); im.pack()
            print(f"roughness in {im.name}: x{rm} + {ra} (middle value {before:.2f} -> {float(np.median(px[1::4])):.2f})", flush=True)
bpy.ops.export_scene.gltf(filepath=OUT, export_format="GLB", export_normals=True)
print("WROTE", OUT, os.path.getsize(OUT), flush=True)
