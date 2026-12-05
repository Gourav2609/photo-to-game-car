"""Make chosen body panels truly smooth: each panel's points are fitted with one stiff smooth surface (a cubic
B-spline with only a few spans, the scripted form of a sparse quad cage), so it cannot follow the generator's
ripples. Panel points are then moved onto that surface and take its normals; points far from it (vents, handle
recesses, lamp edges) stay where they are, with a soft change in between. Panels are outlined in the matched
photo and found on the 3D body through the photo camera; the hidden side of the car is found by mirroring.

  Blender -b --python-exit-code 1 -P kit/shape/fit_panels.py -- <car.glb> <camera.json> <panels.json> <out.glb>

panels.json: [{"name": "bonnet", "poly": [[x, y], ...] photo pixels, "spans": [5, 5], "central": true}, ...]
  optional per panel: "t1", "t2" (metres, override T1/T2), "mirror_fit": false (middle panel fitted as it is),
  "depth" (metres): also take points hidden up to this far behind the surface the camera sees, so the floors of
  grooves and pits are pulled up onto the panel with their rims (closes ragged cracks; keep it small)
  central: the panel crosses the middle of the car (fitted together with its mirror image); otherwise the panel
  exists on both sides and the two sides are fitted together, one mirrored onto the other.
Settings (environment):
  TRY=3,5,8   also print how far the points lie from fits with these span counts (to choose the stiffness)
  T1=0.008 T2=0.02   metres from the fit: closer than T1 moves fully, further than T2 stays put
  FEATHER=15  photo pixels over which the change fades out at the panel outline
  SMOOTH=1e-4 stiffness added on top of the span count
  DEBUG=<file.npy>  save each panel point's photo pixel, weight and distance from the fit, for checking
  CUTS=2      extra points per edge inside fully fitted parts, placed exactly on the fitted surface (removes the
              stair-step look that the generator's coarse triangles give the reflections)
"""
import json, os, sys
import bpy, bmesh
from mathutils import kdtree
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

SRC, CAM, PANELS, OUT = sys.argv[sys.argv.index("--") + 1:][:4]
E = lambda k, d: float(os.environ.get(k, d))
T1, T2, FEATHER, SMOOTH = E("T1", 0.008), E("T2", 0.02), E("FEATHER", 15), E("SMOOTH", 1e-4)
TRY = [int(s) for s in os.environ.get("TRY", "3,5,8").split(",") if s]

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=SRC)
body = [o for o in bpy.context.scene.objects if o.type == "MESH" and o.name.startswith("body")][0]
me = body.data
mw = np.array(body.matrix_world)
n = len(me.vertices)
lco = np.empty(n * 3); me.vertices.foreach_get("co", lco); lco = lco.reshape(-1, 3)
co = lco @ mw[:3, :3].T + mw[:3, 3]
key = np.round(co / 0.001).astype(np.int64)
_, wid, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
inv = inv.ravel(); m = len(wid)
P = np.zeros((m, 3)); P[inv] = co
me.calc_loop_triangles()
t = np.empty(len(me.loop_triangles) * 3, np.int64); me.loop_triangles.foreach_get("vertices", t); t = t.reshape(-1, 3)
tw = inv[t]
fn = np.cross(P[tw[:, 1]] - P[tw[:, 0]], P[tw[:, 2]] - P[tw[:, 0]])
VN = np.zeros((m, 3))
for k in range(3):
    np.add.at(VN, tw[:, k], fn)
VN /= np.linalg.norm(VN, axis=1, keepdims=True) + 1e-12
bvh = BVHTree.FromPolygons([tuple(p) for p in co], [tuple(x) for x in t])

c = json.load(open(CAM))
R = np.array(c["rotation_matrix"]); O = np.array(c["location"]); f = c["lens_mm"]; sw = c.get("sensor_width_mm", 36)
IW, IH = c["image"]["width"], c["image"]["height"]


def project(p):
    q = (p - O) @ R                                       # camera space (camera looks down -z)
    z = -q[:, 2]
    u = 0.5 + q[:, 0] * f / z / sw
    v = 0.5 - q[:, 1] * f / z / (sw * IH / IW)
    return np.stack([u * IW, v * IH], 1)


def inside(px, poly):
    x, y = px[:, 0], px[:, 1]; res = np.zeros(len(px), bool)
    for (x0, y0), (x1, y1) in zip(poly, poly[1:] + poly[:1]):
        hit = ((y0 > y) != (y1 > y)) & (x < (x1 - x0) * (y - y0) / (y1 - y0 + 1e-12) + x0)
        res ^= hit
    return res


def edge_dist(px, poly):
    d = np.full(len(px), 1e9)
    for a, b in zip(poly, poly[1:] + poly[:1]):
        a, b = np.array(a, float), np.array(b, float); ab = b - a
        s = np.clip(((px - a) @ ab) / (ab @ ab), 0, 1)
        d = np.minimum(d, np.linalg.norm(px - (a + s[:, None] * ab), axis=1))
    return d


def visible(p, nrm, depth=0.0):
    """Points the camera sees. With depth > 0, also points hidden less than that far (metres) behind the first
    surface the camera sees, whichever way they face: the floors and walls of grooves and pits in the panel."""
    out = np.zeros(len(p), bool)
    facing = ((p - O) * nrm).sum(1) < 0
    for i in (np.arange(len(p)) if depth > 0 else np.where(facing)[0]):
        d = p[i] - O; L = np.linalg.norm(d)
        hit = bvh.ray_cast(Vector(O), Vector(d / L), L + 0.05)
        out[i] = hit[0] is not None and hit[3] > L - (0.01 if facing[i] else 0.0) - depth
    return out


MIR = np.array([-1.0, 1, 1])


def basis(x, a, b, ns):
    s_ = np.clip((x - a) / (b - a), 0, 1) * ns
    k = np.minimum(np.floor(s_).astype(int), ns - 1); s = s_ - k
    B = np.stack([(1 - s) ** 3, 3 * s ** 3 - 6 * s ** 2 + 4, -3 * s ** 3 + 3 * s ** 2 + 3 * s + 1, s ** 3], 1) / 6
    D = np.stack([-3 * (1 - s) ** 2, 9 * s ** 2 - 12 * s, -9 * s ** 2 + 6 * s + 3, 3 * s ** 2], 1) / 6 * ns / (b - a)
    return k, B, D


def design(u, v, fr, nu, nv):
    ku, Bu, Du = basis(u, fr["u0"], fr["u1"], nu); kv, Bv, Dv = basis(v, fr["v0"], fr["v1"], nv)
    A = np.zeros((len(u), (nu + 3) * (nv + 3))); Au = np.zeros_like(A); Av = np.zeros_like(A); r = np.arange(len(u))
    for i in range(4):
        for j in range(4):
            col = (ku + i) * (nv + 3) + kv + j
            A[r, col] += Bu[:, i] * Bv[:, j]; Au[r, col] += Du[:, i] * Bv[:, j]; Av[r, col] += Bu[:, i] * Dv[:, j]
    return A, Au, Av


def fit(pts, nu, nv):
    cen = pts.mean(0); _, _, Vt = np.linalg.svd(pts - cen, full_matrices=False)
    U, V, W = Vt[0], Vt[1], Vt[2]
    q = (pts - cen) @ np.stack([U, V, W], 1)
    fr = dict(cen=cen, U=U, V=V, W=W, u0=q[:, 0].min() - 1e-3, u1=q[:, 0].max() + 1e-3,
              v0=q[:, 1].min() - 1e-3, v1=q[:, 1].max() + 1e-3, nu=nu, nv=nv)
    A, _, _ = design(q[:, 0], q[:, 1], fr, nu, nv)
    nc = (nu + 3, nv + 3); I = np.eye(nc[0] * nc[1]).reshape(nc[0], nc[1], -1)
    Lu = (I[2:] - 2 * I[1:-1] + I[:-2]).reshape(-1, I.shape[2]); Lv = (I[:, 2:] - 2 * I[:, 1:-1] + I[:, :-2]).reshape(-1, I.shape[2])
    Lc = (I[1:, 1:] - I[1:, :-1] - I[:-1, 1:] + I[:-1, :-1]).reshape(-1, I.shape[2])
    L = np.concatenate([Lu, Lv, 2 ** 0.5 * Lc]); lam = SMOOTH * len(pts)
    w = np.ones(len(pts))
    for _ in range(8):                                    # robust reweighting: vents and recesses stop pulling
        Aw = A * w[:, None]
        coef = np.linalg.solve(Aw.T @ A + lam * L.T @ L + 1e-9 * np.eye(A.shape[1]), Aw.T @ q[:, 2])
        r = q[:, 2] - A @ coef
        sc = max(0.002, 1.4826 * np.median(np.abs(r[w > 0])))
        w = np.where(np.abs(r) < 4.685 * sc, (1 - (r / (4.685 * sc)) ** 2) ** 2, 0)
    fr["coef"] = coef
    inl = w > 0
    return fr, r, inl


def evaluate(fr, pts):
    q = (pts - fr["cen"]) @ np.stack([fr["U"], fr["V"], fr["W"]], 1)
    A, Au, Av = design(q[:, 0], q[:, 1], fr, fr["nu"], fr["nv"])
    h = A @ fr["coef"]; du, dv = Au @ fr["coef"], Av @ fr["coef"]
    nl = np.stack([-du, -dv, np.ones_like(du)], 1); nl /= np.linalg.norm(nl, axis=1, keepdims=True)
    nrm = nl @ np.stack([fr["U"], fr["V"], fr["W"]])
    return q[:, 2] - h, nrm


new_P = P.copy(); new_N = np.full((m, 3), np.nan); wt = np.zeros(m)
DBG = []; FR = []; pid = np.full(m, -1); mir = np.zeros(m, bool)
for pan in json.load(open(PANELS)):
    poly = [tuple(p) for p in pan["poly"]]
    pxa = project(P); pxb = project(P * MIR)
    da = inside(pxa, poly); db = inside(pxb, poly)
    dep = pan.get("depth", 0.0)
    da[da] = visible(P[da], VN[da], dep); db[db] = visible((P * MIR)[db], (VN * MIR)[db], dep)
    db &= ~da
    if pan.get("central"):
        db[:] = False                                                   # a middle panel is seen whole in the photo
    idx = np.concatenate([np.where(da)[0], np.where(db)[0]])
    mirrored = np.concatenate([np.zeros(da.sum(), bool), np.ones(db.sum(), bool)])
    feather = np.where(mirrored, edge_dist(pxb[idx], poly), edge_dist(pxa[idx], poly))
    canon = np.where(mirrored[:, None], P[idx] * MIR, P[idx])          # side panels: all points on the photo's side
    fitpts = np.concatenate([canon, canon * MIR]) if pan.get("central") and pan.get("mirror_fit", True) else canon
    print(f"{pan['name']}: {da.sum()} points seen, {db.sum()} from the other side", flush=True)
    for s in TRY:
        _, r, inl = fit(fitpts, s, s)
        print(f"  {s}x{s} spans: rms {1000 * np.sqrt(np.mean(r[inl] ** 2)):.2f} mm over {inl.mean() * 100:.0f}% of points,"
              f" 95% within {1000 * np.percentile(np.abs(r[inl]), 95):.2f} mm", flush=True)
    nu, nv = pan["spans"]
    fr, _, _ = fit(fitpts, nu, nv)
    r, nf = evaluate(fr, canon)
    nf *= np.sign((nf * np.where(mirrored[:, None], VN[idx] * MIR, VN[idx])).sum(1))[:, None]
    if dep > 0:                                                         # groove walls face any way: use the camera's side
        nf *= np.sign(-(nf * (canon - O)).sum(1))[:, None]
    t1, t2 = pan.get("t1", T1), pan.get("t2", T2)                     # a panel may move further (e.g. a generated blend to undo)
    w = np.clip((t2 - np.abs(r)) / (t2 - t1), 0, 1) * np.clip(feather / max(FEATHER, 1e-6), 0, 1)
    moved = canon - (w * r)[:, None] * fr["W"]
    back = lambda a: np.where(mirrored[:, None], a * MIR, a)
    new_P[idx] = back(moved); new_N[idx] = back(nf); wt[idx] = w
    pid[idx] = len(FR); mir[idx] = mirrored; FR.append(fr)
    DBG.append(np.concatenate([np.where(mirrored[:, None], pxb[idx], pxa[idx]), w[:, None], r[:, None],
                               mirrored[:, None], np.full((len(idx), 1), len(FR) - 1)], 1))
    print(f"  used {nu}x{nv}: moved {np.mean(w > 0.99) * 100:.0f}% fully, {np.mean(w <= 0) * 100:.0f}% left alone,"
          f" largest move {1000 * np.max(np.abs(w * r)):.1f} mm", flush=True)

if os.environ.get("DEBUG"):                                 # photo pixel, weight, residual, mirrored, panel
    np.save(os.environ["DEBUG"], np.concatenate(DBG))
# write back: keep the incoming per-corner normals as an attribute so they survive the extra points
cn = np.empty(len(me.corner_normals) * 3); me.corner_normals.foreach_get("vector", cn)
me.attributes.new("keepn", "FLOAT_VECTOR", "CORNER").data.foreach_set("vector", cn)
loc = (np.concatenate([new_P[inv], np.ones((n, 1))], 1) @ np.linalg.inv(mw).T)[:, :3]
me.vertices.foreach_set("co", loc.ravel()); me.update()
CUTS = int(E("CUTS", 2))
full = wt[inv] > 0.999
bm = bmesh.new(); bm.from_mesh(me); bm.verts.ensure_lookup_table()
if CUTS > 0:
    edges = [e for e in bm.edges if full[e.verts[0].index] and full[e.verts[1].index]]
    bmesh.ops.subdivide_edges(bm, edges=edges, cuts=CUTS, use_grid_fill=True)
bm.to_mesh(me); bm.free()
n2 = len(me.vertices)
lco = np.empty(n2 * 3); me.vertices.foreach_get("co", lco); lco = lco.reshape(-1, 3)
wco = lco @ mw[:3, :3].T + mw[:3, 3]
# every point's panel, side and weight: old points keep theirs, new points take their nearest old point's
vp = np.concatenate([pid[inv], np.full(n2 - n, -1)]); vm = np.concatenate([mir[inv], np.zeros(n2 - n, bool)])
vw = np.concatenate([wt[inv], np.zeros(n2 - n)]); vn_fit = np.concatenate([new_N[inv], np.full((n2 - n, 3), np.nan)])
if n2 > n:
    kd = kdtree.KDTree(n)
    for i in np.where(full)[0]:
        kd.insert(co[i], i)
    kd.balance()
    for i in range(n, n2):
        j = kd.find(wco[i])[1]
        vp[i], vm[i], vw[i] = vp[j], vm[j], 1.0
    for k, fr in enumerate(FR):
        sel = np.arange(n, n2)[vp[n:] == k]
        if not len(sel):
            continue
        cpos = np.where(vm[sel][:, None], wco[sel] * MIR, wco[sel])
        r, nf = evaluate(fr, cpos)
        cpos = cpos - r[:, None] * fr["W"]
        wco[sel] = np.where(vm[sel][:, None], cpos * MIR, cpos)
        vn_fit[sel] = np.where(vm[sel][:, None], nf * MIR, nf)
    loc = (np.concatenate([wco, np.ones((n2, 1))], 1) @ np.linalg.inv(mw).T)[:, :3]
    me.vertices.foreach_set("co", loc.ravel()); me.update()
    print("added", n2 - n, "points on the fitted surfaces", flush=True)
nl = len(me.loops)
kn = np.empty(nl * 3); me.attributes["keepn"].data.foreach_get("vector", kn); kn = kn.reshape(-1, 3)
lv = np.empty(nl, np.int64); me.loops.foreach_get("vertex_index", lv)
rot = mw[:3, :3]; rinv = np.linalg.inv(rot)
knw = kn @ rot.T; knw /= np.linalg.norm(knw, axis=1, keepdims=True) + 1e-12
tg = vn_fit[lv]; lw = np.where(np.isnan(tg[:, 0]), 0, vw[lv])[:, None]; tg = np.nan_to_num(tg)
tg *= np.where((tg * knw).sum(1) < 0, -1, 1)[:, None]            # face the same way as the corner already did
blend = (1 - lw) * knw + lw * tg
blend /= np.linalg.norm(blend, axis=1, keepdims=True) + 1e-12
blend = blend @ rinv.T; blend /= np.linalg.norm(blend, axis=1, keepdims=True) + 1e-12
me.attributes.remove(me.attributes["keepn"])
me.normals_split_custom_set([tuple(x) for x in blend])
bpy.ops.export_scene.gltf(filepath=OUT, export_format="GLB", export_normals=True)
print("WROTE", OUT, flush=True)
