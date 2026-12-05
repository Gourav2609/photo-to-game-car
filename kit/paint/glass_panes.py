"""Turn a generated car's painted-on windows into real glass panes, using only the car's own texture and shape.
A generated car has its windows drawn in its colour picture (dark or grey areas above the waist) on closed
bodywork. This finds them, checks each lies on a flat pane, and gives those faces a see-through glass material
(look_glass), so a game can show a cabin behind them (kit/rig/rig_car.py CABIN=1, kit/threejs/rigged-car.js).

  Blender -b --python-exit-code 1 -P kit/paint/glass_panes.py -- <car.glb> <out.glb>

The car must be in the game frame (metres, nose toward -Y, the car's left toward +X, up +Z); the object named body
is worked on. Settings (environment):
  WAIST=0.95        windows lie above this height (metres)
  LUM_MAX=0.62      a window's colour is darker than this (0..1) and greyer than SAT_MAX=0.25
  PANE_TOL=0.025    a pane's faces lie within this distance of one flat plane (metres), facing its way (FACE=0.8)
  MIN_AREA=0.05     smallest pane (square metres)
  EDGE=0.012        the pane stops this far inside its smoothed outline; the rest of the painted window round it
                    becomes a black seal (material look_seal). CLOSE=0.008 OPEN=0.02: gaps narrower than twice CLOSE in the
                    outline are filled, spikes thinner than OPEN are cut off (metres)
  RIM=0.025 PROUD_RIM=0.035   within RIM of a pane's edge its surface may stand this far out and still be pane
  PROUD=0.015       faces standing further than this out of the pane keep their own picture (wipers)
  ALPHA=0.45 TINT=0.03 ROUGH=0.06   the glass: how solid, how dark, how smooth
  PANE_Z0, PANE_Z1  a pane's middle lies between these heights (default 0.66 and 0.88 of the car's height): keeps
                    dark flat things that are not windows out (spare wheel, grille, roof gutters)
  PANES=6           most panes looked for in one joined dark area
Prints each pane found: where it is, which way it faces, its area.
"""
import math, os, sys
import bpy
import numpy as np

SRC, OUT = sys.argv[sys.argv.index("--") + 1:][:2]
E = lambda k, d: float(os.environ.get(k, d))
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=SRC)
body = [o for o in bpy.context.scene.objects if o.type == "MESH" and o.name.startswith("body")][0]
me = body.data
nv, nl, nf = len(me.vertices), len(me.loops), len(me.polygons)
co = np.empty(nv * 3, np.float32); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3).astype(np.float64)
lv = np.empty(nl, np.int32); me.loops.foreach_get("vertex_index", lv)
ls = np.empty(nf, np.int32); me.polygons.foreach_get("loop_start", ls)
tri = lv[ls[:, None] + np.arange(3)[None, :]]
uv = np.empty(nl * 2, np.float32); me.uv_layers.active.data.foreach_get("uv", uv)
uvf = uv.reshape(-1, 2)[ls[:, None] + np.arange(3)[None, :]].astype(np.float64)
uvc = uvf.mean(1)

# the car's colour at the middle of each face (from a small copy of its picture)
mat0 = me.materials[0]; pb = mat0.node_tree.nodes["Principled BSDF"]
img = pb.inputs["Base Color"].links[0].from_node.image
small = img.copy(); n = int(E("READ_PX", 2048)); small.scale(n, n)
px = np.empty(n * n * 4, np.float32); small.pixels.foreach_get(px); px = px.reshape(n, n, 4); bpy.data.images.remove(small)
iu = np.clip((uvc[:, 0] % 1.0) * n, 0, n - 1).astype(int); iv = np.clip((uvc[:, 1] % 1.0) * n, 0, n - 1).astype(int)
rgb = px[iv, iu, :3]
lum = rgb @ np.array([0.2126, 0.7152, 0.0722]); sat = rgb.max(1) - rgb.min(1)

P = co[tri]; fc = P.mean(1)
nrm = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]); area = np.linalg.norm(nrm, axis=1) / 2; nrm /= (2 * area[:, None] + 1e-20)
# points at the same place count as one point (a saved mesh is split along texture and shading edges)
_, inv = np.unique(np.round(co * 1e5).astype(np.int64), axis=0, return_inverse=True); wt = inv.reshape(-1)[tri]


def pieces(mask):
    """Labels for the faces in mask: faces that share a point are one piece."""
    fi = np.where(mask)[0]; t = wt[fi]
    ids, it = np.unique(t, return_inverse=True); tt = it.reshape(-1, 3)
    lab = np.arange(len(ids)); e0 = np.r_[tt[:, 0], tt[:, 1], tt[:, 2]]; e1 = np.r_[tt[:, 1], tt[:, 2], tt[:, 0]]
    for _ in range(600):
        m = np.minimum(lab[e0], lab[e1]); new = lab.copy(); np.minimum.at(new, e0, m); np.minimum.at(new, e1, m)
        for _ in range(4):
            new = new[new]
        if (new == lab).all():
            break
        lab = new
    _, ci = np.unique(lab, return_inverse=True)
    return fi, ci[tt[:, 0]]


DARK = lambda l_, s_: (l_ < E("LUM_MAX", 0.62)) & (s_ < E("SAT_MAX", 0.25))
cand = (fc[:, 2] > E("WAIST", 0.95)) & DARK(lum, sat)
# a face is dark all over when its three corners are (read a little inside each corner)
uv3 = uv.reshape(-1, 2)[ls[:, None] + np.arange(3)[None, :]]; uv3 = uv3 * 0.8 + uvc[:, None, :] * 0.2
c3 = px[np.clip((uv3[..., 1] % 1.0) * n, 0, n - 1).astype(int), np.clip((uv3[..., 0] % 1.0) * n, 0, n - 1).astype(int), :3]
dark3 = DARK(c3 @ np.array([0.2126, 0.7152, 0.0722]), c3.max(-1) - c3.min(-1)).all(1)
fi, lab = pieces(cand)
glass = np.zeros(nf, bool); seal = np.zeros(nf, bool); rng = np.random.default_rng(3)
TOL, FACE, MINA = E("PANE_TOL", 0.025), E("FACE", 0.8), E("MIN_AREA", 0.05)
mid = np.array([0.0, 0.0, co[:, 2].max() * 0.6])
Hc = co[:, 2].max(); Z0, Z1 = E("PANE_Z0", 0.66 * Hc), E("PANE_Z1", 0.88 * Hc)
panes = []
for c in np.unique(lab):
    f = fi[lab == c]
    if area[f].sum() < MINA:
        continue
    left = np.ones(len(f), bool)
    for _ in range(int(E("PANES", 6))):
        g = f[left]
        if area[g].sum() < MINA:
            break
        # the flat plane that holds the most of what is left: tried from single faces, then fitted
        best, bn, bd = 0, None, None
        pick = rng.choice(len(g), min(300, len(g)), p=area[g] / area[g].sum())
        for i in pick:
            n0 = nrm[g[i]]; d0 = fc[g[i]] @ n0
            ok = (np.abs(fc[g] @ n0 - d0) < TOL) & (nrm[g] @ n0 > FACE)
            a_ = area[g][ok].sum()
            if a_ > best:
                best, bn, bd = a_, n0, d0
        for _ in range(3):
            ok = (np.abs(fc[g] @ bn - bd) < TOL) & (nrm[g] @ bn > FACE)
            w = area[g][ok]; cen = (fc[g][ok] * w[:, None]).sum(0) / w.sum()
            _, _, vt = np.linalg.svd((fc[g][ok] - cen) * np.sqrt(w)[:, None], full_matrices=False)
            n1 = vt[2] * np.sign(vt[2] @ bn); bn, bd = n1, cen @ n1
        ok = (np.abs(fc[g] @ bn - bd) < TOL) & (nrm[g] @ bn > FACE)
        if area[g][ok].sum() < MINA:
            break
        # a pane faces away from the car's middle; its middle sits between the waist and the roof; none looks straight up
        if (cen - mid) @ bn > 0 and Z0 < cen[2] < Z1 and bn[2] < 0.8:
            panes.append((float(area[g][ok].sum()), cen, bn, float(bd), f, g[ok]))
        left[np.where(left)[0][ok]] = False


def grow(m_, r):
    for i in range(r):
        q_ = np.pad(m_, 1)
        m_ = q_[1:-1, 1:-1] | q_[:-2, 1:-1] | q_[2:, 1:-1] | q_[1:-1, :-2] | q_[1:-1, 2:]
        if i % 2:
            m_ = m_ | q_[:-2, :-2] | q_[2:, 2:] | q_[:-2, 2:] | q_[2:, :-2]
    return m_


shrink = lambda m_, r: ~grow(~m_, r)
OUTL = []


def fill(m_):
    """Holes inside the outline are filled: whatever the outside cannot reach."""
    out = ~m_; seed = np.zeros_like(m_); seed[0, :] = seed[-1, :] = seed[:, 0] = seed[:, -1] = True; seed &= out
    while True:
        g2 = grow(seed, 1) & out
        if (g2 == seed).all():
            return ~seed
        seed = g2


def soft(m_):
    """For every cell, how far it is inside the outline (cells; negative outside). A cut placed where this is 0
    between two mesh points lands on the outline however far apart the points are (a blurred picture would not:
    it only changes within a cell or two of the line)."""
    bi = np.argwhere(m_ & ~shrink(m_, 1)).astype(np.float32); bo = np.argwhere(~m_ & grow(m_, 1)).astype(np.float32)

    def dist(pts, ref):
        pts = pts.astype(np.float32); d_ = np.empty(len(pts), np.float32)
        for i in range(0, len(pts), 2000):
            q_ = pts[i:i + 2000, None, :] - ref[None, :, :]
            d_[i:i + 2000] = np.sqrt((q_ * q_).sum(-1).min(1))
        return d_
    g_ = np.zeros(m_.shape)
    g_[m_] = dist(np.argwhere(m_), bo) - 0.5
    g_[~m_] = -(dist(np.argwhere(~m_), bi) - 0.5)
    q_ = np.pad(g_, 1, mode="edge")
    return (q_[1:-1, 1:-1] * 4 + (q_[:-2, 1:-1] + q_[2:, 1:-1] + q_[1:-1, :-2] + q_[1:-1, 2:]) * 2 + q_[:-2, :-2] + q_[2:, 2:] + q_[:-2, 2:] + q_[2:, :-2]) / 16


# Each pane's outline is drawn on its own plane as a picture of small cells, smoothed (gaps closed, spikes cut off),
# and brought in by EDGE; what is left of the painted window round it becomes a black seal.
CELL = 0.004; RC, RO, RE = int(E("CLOSE", 0.008) / CELL), int(E("OPEN", 0.02) / CELL), max(0, int(round(E("EDGE", 0.012) / CELL)))
for a_, cen, bn, bd, f, core in sorted(panes, key=lambda p_: -p_[0]):
    if glass[core].mean() > 0.5:
        continue                                           # already inside a bigger pane (a windscreen's curved ends)
    u_ = np.cross(bn, [0, 0, 1.0]); u_ /= np.linalg.norm(u_); v_ = np.cross(bn, u_)
    qc = np.c_[(fc[core] - cen) @ u_, (fc[core] - cen) @ v_]
    lo = qc.min(0) - 0.12; hi = qc.max(0) + 0.12
    # every face of the body near this pane (the painted window has light streaks too: reflections drawn into it)
    d = fc @ bn - bd; q = np.c_[(fc - cen) @ u_, (fc - cen) @ v_]
    near = (q > lo).all(1) & (q < hi).all(1) & (d > -E("DEEP", 0.08)) & (d < E("PROUD_MAX", 0.06)) & (nrm @ bn > 0.2)
    f = np.where(near)[0]; d, q = d[f], q[f]
    low = d < E("PROUD", 0.015)                            # on the pane or dented in; not standing proud (wipers, mirrors)
    W = np.ceil((hi - lo) / CELL).astype(int) + 1
    ij = np.clip(((q - lo) / CELL).astype(int), 0, W - 1)
    drawn = low & cand[f] & (nrm[f] @ bn > 0.5)
    # the dark faces drawn into the picture of cells, each as a whole triangle (flat panels have large triangles)
    grid = np.zeros(W, bool)
    T2 = np.stack([((co[tri[f[drawn]]] - cen) @ u_ - lo[0]) / CELL, ((co[tri[f[drawn]]] - cen) @ v_ - lo[1]) / CELL], -1)
    for t2 in T2:
        a0 = np.maximum(np.floor(t2.min(0)).astype(int), 0); a1 = np.minimum(np.ceil(t2.max(0)).astype(int) + 1, W)
        if (a1 <= a0).any():
            continue
        gx, gy = np.meshgrid(np.arange(a0[0], a1[0]) + 0.5, np.arange(a0[1], a1[1]) + 0.5, indexing="ij")
        e = lambda p0, p1: (p1[0] - p0[0]) * (gy - p0[1]) - (p1[1] - p0[1]) * (gx - p0[0])
        w0, w1, w2 = e(t2[0], t2[1]), e(t2[1], t2[2]), e(t2[2], t2[0])
        grid[a0[0]:a1[0], a0[1]:a1[1]] |= ((w0 >= -0.5) & (w1 >= -0.5) & (w2 >= -0.5)) | ((w0 <= 0.5) & (w1 <= 0.5) & (w2 <= 0.5))
    m_ = grow(grid, 1); m_ = shrink(grow(m_, RC), RC); m_ = fill(m_); m_ = grow(shrink(m_, RO), RO)
    # small stray blobs go (thin dark things nearby, a roof gutter, were already cut off by the step above); a window
    # that light streaks split in two keeps both parts
    rest = m_.copy(); blobs = []
    while rest.any() and len(blobs) < 60:
        i0 = np.argwhere(rest)[0]; seed = np.zeros_like(m_); seed[i0[0], i0[1]] = True
        while True:
            g2 = grow(seed, 1) & rest
            if (g2 == seed).all():
                break
            seed = g2
        blobs.append(seed); rest &= ~seed
    tot = sum(int(b_.sum()) for b_ in blobs); m_ = np.zeros_like(m_)
    for b_ in blobs:
        if b_.sum() >= E("BLOB", 0.1) * tot:
            m_ |= b_
    # a window has no notches: along every line across and every line up it is one stretch (light streaks painted
    # into a window's edge, drawn reflections, leave notches in the dark area)
    for _ in range(2):
        for ax in (1, 0):
            has = m_.any(ax); a0 = m_.argmax(ax); a1 = m_.shape[ax] - 1 - np.flip(m_, ax).argmax(ax)
            k = np.arange(m_.shape[ax])
            span = (k[None, :] >= a0[:, None]) & (k[None, :] <= a1[:, None]) & has[:, None]
            m_ = span if ax == 1 else span.T
    inner = shrink(m_, RE) if RE else m_
    OUTL.append((cen, bn, bd, u_, v_, lo, soft(m_), soft(inner), soft(shrink(m_, RE + int(E("RIM", 0.025) / CELL)))))
    print(f"pane: middle ({cen[0]:+.2f}, {cen[1]:+.2f}, {cen[2]:.2f}), faces ({bn[0]:+.2f}, {bn[1]:+.2f}, {bn[2]:+.2f}), "
          f"outline {m_.sum() * CELL * CELL:.3f} m2", flush=True)
    glass[f[inner[ij[:, 0], ij[:, 1]] & low]] = True       # so a smaller pane inside this one is skipped


def field(g_, cen, u_, v_, lo):
    """A function giving, for any points, the outline picture's value at their place on the pane (between cells)."""
    def at(pts):
        x = ((pts - cen) @ u_ - lo[0]) / CELL - 0.5; y = ((pts - cen) @ v_ - lo[1]) / CELL - 0.5
        ok = (x >= 0) & (y >= 0) & (x < g_.shape[0] - 1) & (y < g_.shape[1] - 1)
        x0 = np.clip(np.floor(x).astype(int), 0, g_.shape[0] - 2); y0 = np.clip(np.floor(y).astype(int), 0, g_.shape[1] - 2)
        fx, fy = np.clip(x - x0, 0, 1), np.clip(y - y0, 0, 1)
        v = g_[x0, y0] * (1 - fx) * (1 - fy) + g_[x0 + 1, y0] * fx * (1 - fy) + g_[x0, y0 + 1] * (1 - fx) * fy + g_[x0 + 1, y0 + 1] * fx * fy
        return np.where(ok, v, -1e3)
    return at


def cut(co, tri, uvf, kind, elig, at):
    """Triangles in elig that the line at = 0 crosses are cut in three along it, so the line becomes mesh edges."""
    sv = at(co); ts = sv[tri]; pos = ts > 0
    mixed = elig & pos.any(1) & ~pos.all(1)
    mi = np.where(mixed)[0]
    if not len(mi):
        return co, tri, uvf, kind
    p_ = pos[mi]; lone = np.where(p_.sum(1) == 1, p_.argmax(1), (~p_).argmax(1))
    r = (lone[:, None] + np.arange(3)[None, :]) % 3
    t = np.take_along_axis(tri[mi], r, 1); u = np.take_along_axis(uvf[mi], r[:, :, None], 1); s_ = np.take_along_axis(ts[mi], r, 1)
    a = (s_[:, 0] / (s_[:, 0] - s_[:, 1]))[:, None]; b = (s_[:, 0] / (s_[:, 0] - s_[:, 2]))[:, None]
    pa = co[t[:, 0]] + (co[t[:, 1]] - co[t[:, 0]]) * a; pb = co[t[:, 0]] + (co[t[:, 2]] - co[t[:, 0]]) * b
    ua = u[:, 0] + (u[:, 1] - u[:, 0]) * a; ub = u[:, 0] + (u[:, 2] - u[:, 0]) * b
    k = len(mi); ia = len(co) + np.arange(k); ib = ia + k
    co = np.vstack([co, pa, pb])
    T = np.vstack([tri[~mixed], np.c_[t[:, 0], ia, ib], np.c_[ia, t[:, 1], t[:, 2]], np.c_[ia, t[:, 2], ib]])
    U = np.vstack([uvf[~mixed], np.stack([u[:, 0], ua, ub], 1), np.stack([ua, u[:, 1], u[:, 2]], 1), np.stack([ua, u[:, 2], ub], 1)])
    K = np.r_[kind[~mixed], kind[mi], kind[mi], kind[mi]]
    return co, T, U, K


# The mesh is cut along each outline (the seal's outer edge, then the glass's edge), so both are clean lines however
# large the triangles are; then every face inside is classed by where its middle lies.
kind = np.zeros(len(tri), np.int8)                         # 0 the car's own picture, 1 glass, 2 seal
for cen, bn, bd, u_, v_, lo, g_out, g_in, g_core in OUTL:
    def on_pane():
        """Faces that belong to the pane: on it or dented in. Along the pane's rim (within RIM of its edge) the
        surface may also stand out a little (a generated window bulges where it meets its frame); further in,
        whatever stands proud is something else (wipers)."""
        fc_ = co[tri].mean(1); nn_ = np.cross(co[tri[:, 1]] - co[tri[:, 0]], co[tri[:, 2]] - co[tri[:, 0]])
        ar_ = np.linalg.norm(nn_, axis=1); nn_ /= ar_[:, None] + 1e-20; d_ = fc_ @ bn - bd
        rim = field(g_core, cen, u_, v_, lo)(fc_) < 0
        ok = (d_ > -E("DEEP", 0.08)) & (d_ < np.where(rim, E("PROUD_RIM", 0.035), E("PROUD", 0.015))) & (nn_ @ bn > np.where(rim, -0.3, 0.2))
        return ok, fc_, ar_
    for g_ in (g_out, g_in):
        elig, _, _ = on_pane()
        co, tri, uvf, kind = cut(co, tri, uvf, kind, elig, field(g_, cen, u_, v_, lo))
    elig, fc_, ar_ = on_pane()
    ins_out = field(g_out, cen, u_, v_, lo)(fc_) > 0; ins_in = field(g_in, cen, u_, v_, lo)(fc_) > 0
    kind[elig & ins_out & (kind == 0)] = 2; kind[elig & ins_in] = 1
    print(f"  glass {ar_[elig & ins_in].sum() / 2:.3f} m2, seal {ar_[elig & ins_out & ~ins_in].sum() / 2:.3f} m2", flush=True)
glass = kind == 1; seal = kind == 2; nf2 = len(tri)
print(f"glass: {int(glass.sum())} faces; seal {int(seal.sum())} faces; the body has {nf2} triangles now (was {nf})", flush=True)


m = bpy.data.materials.new("look_glass"); m.use_nodes = True; b = m.node_tree.nodes["Principled BSDF"]
t = E("TINT", 0.03); b.inputs["Base Color"].default_value = (t, t, t * 1.02, 1); b.inputs["Roughness"].default_value = E("ROUGH", 0.06)
b.inputs["Metallic"].default_value = 0.0; b.inputs["Alpha"].default_value = E("ALPHA", 0.45)
try:
    m.surface_render_method = "BLENDED"
except Exception:
    m.blend_method = "BLEND"
ms_ = bpy.data.materials.new("look_seal"); ms_.use_nodes = True; b2 = ms_.node_tree.nodes["Principled BSDF"]
b2.inputs["Base Color"].default_value = (0.012, 0.012, 0.012, 1); b2.inputs["Roughness"].default_value = 0.6; b2.inputs["Metallic"].default_value = 0.0
if os.environ.get("GLASS_DEBUG"):                      # a check picture: glass solid blue, seal solid pink
    b.inputs["Alpha"].default_value = 1.0; b.inputs["Base Color"].default_value = (0, 0.25, 1, 1); m.diffuse_color = (0, 0.25, 1, 1)
    b2.inputs["Base Color"].default_value = (1, 0, 0.6, 1); ms_.diffuse_color = (1, 0, 0.6, 1)
new_me = bpy.data.meshes.new("body"); new_me.vertices.add(len(co)); new_me.loops.add(tri.size); new_me.polygons.add(len(tri))
new_me.vertices.foreach_set("co", co.astype(np.float32).ravel())
new_me.loops.foreach_set("vertex_index", tri.astype(np.int32).ravel())
new_me.polygons.foreach_set("loop_start", np.arange(len(tri), dtype=np.int32) * 3)
try:
    new_me.polygons.foreach_set("loop_total", np.full(len(tri), 3, np.int32))
except Exception:
    pass
new_me.update(calc_edges=True)
new_me.uv_layers.new(name="UVMap").data.foreach_set("uv", uvf.astype(np.float32).ravel())
for mm_ in list(me.materials) + [m, ms_]:
    new_me.materials.append(mm_)
n0 = len(me.materials)
new_me.polygons.foreach_set("material_index", np.where(kind == 1, n0, np.where(kind == 2, n0 + 1, 0)).astype(np.int32))
new_me.shade_smooth()
try:
    new_me.set_sharp_from_angle(angle=math.radians(40))
except Exception:
    pass
body.data = new_me; bpy.data.meshes.remove(me)
bpy.ops.export_scene.gltf(filepath=OUT, export_format="GLB", export_normals=True)
print("WROTE", OUT, os.path.getsize(OUT), flush=True)
