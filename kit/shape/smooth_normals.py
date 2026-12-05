"""Smooth the shading of a car body without moving any geometry: the direction each surface point faces (its
normal, which reflections follow) is averaged with its neighbours many times, so broad lumps stop breaking up
reflections while the outline, openings and details stay exactly where they are.

  Blender -b --python-exit-code 1 -P kit/shape/smooth_normals.py -- <car.glb> <out.glb>

Settings (environment):
  ITERS=40      how many averaging passes (more = smoother over a wider area)
  KEEP=30       degrees: a point's normal may not turn further than this from its own (keeps creases and edges)
  ZMIN=-1       only points at or above this height (metres) are smoothed
  NAMES=body    objects whose name starts with this are smoothed
  FLAT_MATS=<names>  materials (name starts, comma separated) whose every connected patch of faces gets ONE direction:
                for glass panes, which should mirror like a flat sheet
  SKIN=<skin.glb>  first take each point's direction from the nearest same-facing point of a clean panel surface
                   (kit/shape/clean_panels.py), within SKIN_D=0.05 metres; then the averaging passes run as usual
"""
import os, sys
import bpy
import numpy as np

SRC, OUT = sys.argv[sys.argv.index("--") + 1:][:2]
E = lambda k, d: float(os.environ.get(k, d))
ITERS, KEEP, ZMIN = int(E("ITERS", 40)), np.cos(np.radians(E("KEEP", 30))), E("ZMIN", -1)
NAMES = os.environ.get("NAMES", "body")
FLAT = [k for k in os.environ.get("FLAT_MATS", "").split(",") if k]

bpy.ops.wm.read_factory_settings(use_empty=True)
SKIN = None
if os.environ.get("SKIN"):
    from mathutils import kdtree
    bpy.ops.import_scene.gltf(filepath=os.environ["SKIN"])
    sk = [o for o in bpy.context.scene.objects if o.type == "MESH"][0]
    sm = sk.data; sm.transform(sk.matrix_world)
    sco = np.empty(len(sm.vertices) * 3); sm.vertices.foreach_get("co", sco); sco = sco.reshape(-1, 3)
    snn = np.empty(len(sm.vertices) * 3); sm.vertices.foreach_get("normal", snn); snn = snn.reshape(-1, 3)
    kd = kdtree.KDTree(len(sco))
    for i, p in enumerate(sco):
        kd.insert(p, i)
    kd.balance()
    SKIN = (sco, snn, kd)
    bpy.data.objects.remove(sk, do_unlink=True)
bpy.ops.import_scene.gltf(filepath=SRC)
for o in [o for o in bpy.context.scene.objects if o.type == "MESH" and o.name.startswith(NAMES)]:
    me = o.data
    n = len(me.vertices)
    co = np.empty(n * 3); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
    # weld by position (the file is split at texture seams) so smoothing crosses the seams
    key = np.round(co / 0.001).astype(np.int64)
    _, wid, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel(); m = len(wid)
    # face normals, area weighted, summed to welded vertices
    tri_loops = []
    me.calc_loop_triangles()
    t = np.empty(len(me.loop_triangles) * 3, np.int64); me.loop_triangles.foreach_get("vertices", t); t = inv[t.reshape(-1, 3)]
    wco = np.zeros((m, 3)); wco[inv] = co
    a, b, c = wco[t[:, 0]], wco[t[:, 1]], wco[t[:, 2]]
    fn = np.cross(b - a, c - a)                     # length = 2 x area
    vn = np.zeros((m, 3))
    for k in range(3):
        np.add.at(vn, t[:, k], fn)
    vn /= np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12
    orig = vn.copy()
    # neighbour pairs from the triangles
    e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    e = np.unique(np.sort(e, axis=1), axis=0)
    act = wco[:, 2] >= ZMIN
    if SKIN is not None:                        # take the direction from the clean panels (kit/shape/clean_panels.py)
        from mathutils import Vector
        sk_co, sk_n, kd = SKIN
        cand = np.array([[i for (_, i, _) in kd.find_n(Vector(p), 12)] for p in wco])
        dots = (sk_n[cand] * vn[:, None, :]).sum(2)          # same-facing candidates only (the shell has two sides)
        dist = np.linalg.norm(sk_co[cand] - wco[:, None, :], axis=2)
        dist[dots < 0.5] = 1e9
        best = cand[np.arange(m), dist.argmin(1)]
        ok = (dist.min(1) < E("SKIN_D", 0.05)) & act
        vn[ok] = sk_n[best[ok]]
        print("normals from the clean panels:", int(ok.sum()), flush=True)
    for _ in range(ITERS):
        acc = vn.copy()
        same = (vn[e[:, 0]] * vn[e[:, 1]]).sum(1) > 0.5          # do not average across sharp folds
        ee = e[same]
        np.add.at(acc, ee[:, 0], vn[ee[:, 1]]); np.add.at(acc, ee[:, 1], vn[ee[:, 0]])
        acc /= np.linalg.norm(acc, axis=1, keepdims=True) + 1e-12
        ok = (acc * orig).sum(1) >= KEEP                          # keep within KEEP degrees of the own normal
        upd = act & ok
        vn[upd] = acc[upd]
    out = vn[inv]
    flat = [i for i, m in enumerate(me.materials) if m and any(m.name.startswith(k) for k in FLAT)]
    if not flat:
        me.normals_split_custom_set_from_vertices([tuple(v) for v in out])
    else:
        # panes (glass): every connected patch of such faces gets one direction, so it mirrors like a flat sheet
        lv = np.empty(len(me.loops), np.int64); me.loops.foreach_get("vertex_index", lv)
        ln = out[lv].copy()
        pm = np.empty(len(me.polygons), np.int64); me.polygons.foreach_get("material_index", pm)
        ls = np.empty(len(me.polygons), np.int64); me.polygons.foreach_get("loop_start", ls)
        lt = np.empty(len(me.polygons), np.int64); me.polygons.foreach_get("loop_total", lt)
        pn = np.empty(len(me.polygons) * 3); me.polygons.foreach_get("normal", pn); pn = pn.reshape(-1, 3)
        pa = np.empty(len(me.polygons)); me.polygons.foreach_get("area", pa)
        faces = np.where(np.isin(pm, flat))[0]
        parent = {}
        def find(x):
            while parent.setdefault(x, x) != x:
                parent[x] = parent[parent[x]]; x = parent[x]
            return x
        for f in faces:                                   # join faces that share a (welded) point
            vs = inv[lv[ls[f]:ls[f] + lt[f]]]
            r0 = find(int(vs[0]))
            for w in vs[1:]:
                parent[find(int(w))] = r0
        groups = {}
        for f in faces:
            groups.setdefault(find(int(inv[lv[ls[f]]])), []).append(f)
        for g in groups.values():
            g = np.array(g); nrm = (pn[g] * pa[g][:, None]).sum(0); nrm /= np.linalg.norm(nrm) + 1e-12
            for f in g:
                ln[ls[f]:ls[f] + lt[f]] = nrm
        me.normals_split_custom_set([tuple(v) for v in ln])
        print(o.name, "flat panes:", len(groups), flush=True)
    print(o.name, "smoothed", int(act.sum()), "of", m, "points", flush=True)
bpy.ops.export_scene.gltf(filepath=OUT, export_format="GLB", export_normals=True)
print("WROTE", OUT, flush=True)
