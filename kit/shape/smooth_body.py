"""Smooth a generated car body all over, keeping its shape: every point is moved onto a smooth curved surface
fitted to its neighbours within RADIUS (a quadratic patch, fitted robustly), and takes that patch's normal.
Only neighbours facing nearly the same way are used, so sharp creases, edges and the two sides of thin parts are
not blended together; points far off their patch (vents, steps, small details) stay where they are. Ripples
shorter than about twice RADIUS go; broad shape stays.

  Blender -b --python-exit-code 1 -P kit/shape/smooth_body.py -- <car.glb> <out.glb>

Settings (environment):
  RADIUS=0.12   metres around each point used for its patch
  ANGLE=35      degrees: neighbours whose surface turns further than this are left out (keeps creases)
  T1=0.006 T2=0.015  metres from the patch: closer than T1 moves fully, further than T2 stays put
  PASSES=1      repeat the whole smoothing this many times
  CUTS=0        extra points per edge where the body was fully smoothed, each fitted on its own (can add fine noise)
  NAMES=body    objects whose name starts with this are smoothed
"""
import os, sys, time
import bpy
import numpy as np

SRC, OUT = sys.argv[sys.argv.index("--") + 1:][:2]
E = lambda k, d: float(os.environ.get(k, d))
R, COSA, T1, T2 = E("RADIUS", 0.12), np.cos(np.radians(E("ANGLE", 35))), E("T1", 0.006), E("T2", 0.015)
NAMES = os.environ.get("NAMES", "body")


def vertex_normals(P, tw, m):
    fn = np.cross(P[tw[:, 1]] - P[tw[:, 0]], P[tw[:, 2]] - P[tw[:, 0]])
    vn = np.zeros((m, 3))
    for k in range(3):
        np.add.at(vn, tw[:, k], fn)
    return vn / (np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12)


def groups(X):
    cell = np.floor(X / R).astype(np.int64)
    key = (cell[:, 0] * 73856093) ^ (cell[:, 1] * 19349663) ^ (cell[:, 2] * 83492791)
    order = np.argsort(key, kind="stable"); ks = key[order]
    uk, start = np.unique(ks, return_index=True); end = np.append(start[1:], len(ks))
    return cell, {k_: order[s_:e_] for k_, s_, e_ in zip(uk.tolist(), start.tolist(), end.tolist())}


def smooth(P, N, Q=None, QN=None):
    """One pass over the query points Q (default: the points themselves), fitted to the data points P: returns
    new query positions, patch normals and how far (0..1) each query was moved onto its patch."""
    if Q is None:
        Q, QN = P, N
    _, cell_of = groups(P)
    qcell, qgroups = groups(Q)
    newP = Q.copy(); newN = QN.copy(); wt = np.zeros(len(Q))
    offs = [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)]
    for k_, idx in qgroups.items():
        c0 = qcell[idx[0]]
        cand = [cell_of.get(int(((c0[0] + a) * 73856093) ^ ((c0[1] + b) * 19349663) ^ ((c0[2] + c) * 83492791)))
                for a, b, c in offs]
        cand = [x for x in cand if x is not None]
        if not cand:
            continue
        cand = np.concatenate(cand)
        for s in range(0, len(idx), 64):
            q = idx[s:s + 64]
            d = P[cand][None, :, :] - Q[q][:, None, :]                       # (k, m, 3)
            dist2 = (d ** 2).sum(2)
            same = (N[cand][None, :, :] * QN[q][:, None, :]).sum(2) > COSA
            w = np.where((dist2 < R * R) & same, np.exp(-dist2 / (0.5 * R) ** 2), 0.0)
            n0 = (w[:, :, None] * N[cand][None, :, :]).sum(1); n0 /= np.linalg.norm(n0, axis=1, keepdims=True) + 1e-12
            t1 = np.cross(n0, np.where(np.abs(n0[:, :1]) < 0.9, [[1.0, 0, 0]], [[0, 1.0, 0]]))
            t1 /= np.linalg.norm(t1, axis=1, keepdims=True); t2 = np.cross(n0, t1)
            u = (d * t1[:, None, :]).sum(2); v = (d * t2[:, None, :]).sum(2); h = (d * n0[:, None, :]).sum(2)
            A = np.stack([np.ones_like(u), u, v, u * u, u * v, v * v], 2)      # (k, m, 6)
            ww = w.copy()
            for _ in range(3):                                                   # robust: outlying neighbours stop pulling
                M = np.einsum("kmi,km,kmj->kij", A, ww, A) + 1e-10 * np.eye(6)
                rhs = np.einsum("kmi,km,km->ki", A, ww, h)
                coef = np.linalg.solve(M, rhs[:, :, None])[:, :, 0]
                res = h - np.einsum("kmi,ki->km", A, coef)
                ar = np.abs(res); msk = w > 0
                med = np.array([np.median(ar[i][msk[i]]) if msk[i].any() else 0 for i in range(len(q))])
                sc = np.maximum(0.002, 1.4826 * med)[:, None]
                ww = w * np.where(ar < 4.685 * sc, (1 - (res / (4.685 * sc)) ** 2) ** 2, 0)
            coef = np.nan_to_num(coef); n0 = np.nan_to_num(n0); t1 = np.nan_to_num(t1); t2 = np.nan_to_num(t2)
            a, b, c_ = coef[:, 0], coef[:, 1], coef[:, 2]
            nn = n0 - b[:, None] * t1 - c_[:, None] * t2; nn /= np.linalg.norm(nn, axis=1, keepdims=True)
            f = np.clip((T2 - np.abs(a)) / (T2 - T1), 0, 1)
            enough = ((w > 0).sum(1) >= 12) & np.isfinite(nn).all(1) & (np.linalg.norm(n0, axis=1) > 0.5)
            nn = np.nan_to_num(nn)
            f = np.where(enough, f, 0)
            newP[q] = Q[q] + (f * a)[:, None] * n0
            newN[q] = np.where(f[:, None] > 0, nn, QN[q]); wt[q] = f
    return newP, newN, wt


bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=SRC)
for o in [o for o in bpy.context.scene.objects if o.type == "MESH" and o.name.startswith(NAMES)]:
    me = o.data; mw = np.array(o.matrix_world); n = len(me.vertices)
    lco = np.empty(n * 3); me.vertices.foreach_get("co", lco); lco = lco.reshape(-1, 3)
    co = lco @ mw[:3, :3].T + mw[:3, 3]
    _, wid, inv = np.unique(np.round(co / 0.001).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel(); m = len(wid); P = np.zeros((m, 3)); P[inv] = co
    me.calc_loop_triangles()
    t = np.empty(len(me.loop_triangles) * 3, np.int64); me.loop_triangles.foreach_get("vertices", t); tw = inv[t.reshape(-1, 3)]
    N = vertex_normals(P, tw, m)
    t0 = time.time()
    for p_ in range(int(E("PASSES", 1))):
        P2, N2, wt = smooth(P, N)
        mv = np.linalg.norm(P2 - P, axis=1)
        print(f"{o.name} pass {p_ + 1}: {m} points, moved fully {np.mean(wt > 0.99) * 100:.0f}%, left alone "
              f"{np.mean(wt <= 0) * 100:.0f}%, mean move {mv.mean() * 1000:.2f} mm, {time.time() - t0:.0f} s", flush=True)
        P = P2; N = vertex_normals(P, tw, m) if p_ + 1 < int(E("PASSES", 1)) else N2
    # write positions; normals per corner from the patches (corners keep their own side at sharp edges)
    loc = (np.concatenate([P[inv], np.ones((n, 1))], 1) @ np.linalg.inv(mw).T)[:, :3]
    cn = np.empty(len(me.corner_normals) * 3); me.corner_normals.foreach_get("vector", cn); cn = cn.reshape(-1, 3)
    me.vertices.foreach_set("co", loc.ravel()); me.update()
    lv = np.empty(len(me.loops), np.int64); me.loops.foreach_get("vertex_index", lv)
    rot = mw[:3, :3]; rinv = np.linalg.inv(rot); cnw = cn @ rot.T; cnw /= np.linalg.norm(cnw, axis=1, keepdims=True) + 1e-12
    tg = N[inv[lv]]; tg *= np.where((tg * cnw).sum(1) < 0, -1, 1)[:, None]
    lw = wt[inv[lv]][:, None]; bl = (1 - lw) * cnw + lw * tg; bl /= np.linalg.norm(bl, axis=1, keepdims=True) + 1e-12
    CUTS = int(E("CUTS", 0))
    if CUTS > 0:                               # extra points on the smooth surface where the body was fully smoothed
        import bmesh
        me.attributes.new("keepn", "FLOAT_VECTOR", "CORNER").data.foreach_set("vector", (bl @ rinv.T).ravel())
        full = wt[inv] > 0.999
        bm = bmesh.new(); bm.from_mesh(me); bm.verts.ensure_lookup_table()
        bmesh.ops.subdivide_edges(bm, edges=[e for e in bm.edges if full[e.verts[0].index] and full[e.verts[1].index]],
                                  cuts=CUTS, use_grid_fill=True)
        bm.to_mesh(me); bm.free(); me.update()
        n2 = len(me.vertices)
        lco = np.empty(n2 * 3); me.vertices.foreach_get("co", lco); wco = lco.reshape(-1, 3) @ rot.T + mw[:3, 3]
        me.calc_loop_triangles()
        t2_ = np.empty(len(me.loop_triangles) * 3, np.int64); me.loop_triangles.foreach_get("vertices", t2_)
        vn2 = vertex_normals(wco, t2_.reshape(-1, 3), n2)
        Qn, QNn, qw = smooth(P, N, wco[n:], vn2[n:])
        wco[n:] = Qn
        me.vertices.foreach_set("co", ((wco - mw[:3, 3]) @ rinv.T).ravel()); me.update()
        kn = np.empty(len(me.loops) * 3); me.attributes["keepn"].data.foreach_get("vector", kn); kn = kn.reshape(-1, 3) @ rot.T
        lv = np.empty(len(me.loops), np.int64); me.loops.foreach_get("vertex_index", lv)
        newc = lv >= n
        tg = QNn[lv[newc] - n]; tg *= np.where((tg * kn[newc]).sum(1) < 0, -1, 1)[:, None]
        kn[newc] = tg
        bl = kn / (np.linalg.norm(kn, axis=1, keepdims=True) + 1e-12)
        me.attributes.remove(me.attributes["keepn"])
        print(f"added {n2 - n} points on the smooth surface ({np.mean(qw > 0.99) * 100:.0f}% placed fully)", flush=True)
    bl = bl @ rinv.T; bl /= np.linalg.norm(bl, axis=1, keepdims=True) + 1e-12
    me.normals_split_custom_set([tuple(x) for x in bl])
bpy.ops.export_scene.gltf(filepath=OUT, export_format="GLB", export_normals=True)
print("WROTE", OUT, flush=True)
