"""Replace a car's wheels with plain steel wheels and treaded road tyres built by code. Tyre: grooves round it,
cross slots on the shoulder ribs that run over the round shoulder, thin slanted cuts on the middle ribs, a
bulging sidewall with a rim-protector rib. Wheel: rolled flange, stepped rim, deep-dished disc with a ring of
round collared holes, flat mounting face, black hub cap (longer on the front axle), chrome nuts, valve stem. For a generated car whose wheels are fused into the body: the four tyres are found where the
car touches the ground, the old wheels are cut out of the body, and the new ones go in their place.

  Blender -b --python-exit-code 1 -P kit/wheels/steel_wheels.py -- <car.glb> <out.glb>

The car must be in the game frame (metres, nose toward -Y, the car's left toward +X, tyres on z = 0).
Settings (environment):
  RIM_IN=15 TYRE_W=0.195   rim diameter (inches) and tyre width (metres); the tyre radius is the old wheel's
  RADIUS=<metres>          tyre radius, if the old wheel's is not wanted
  HOLES=10 HOLE_R=0.025    round holes in the wheel disc
  NUTS=5                   wheel nuts
  GROOVES=4 BLOCKS=96 TREAD=0.008   grooves round the tyre, tread blocks round it, tread depth (metres)
  DISH=0.055 RISE=0.032    how far the disc's outer edge sits in from the rim's edge, and how far its middle
                           (the mounting face) comes back out
  HUB_F=0.058 HUB_R=0.04   length of the hub cap on the front and rear wheels
  BODY=body                the object the old wheels are cut out of
  LIGHT=1                  game wheels: about 20,000 triangles each instead of 174,000 (coarser tread, no fine cuts)
Materials: wheel_tyre and wheel_rim take the render's wheel colours; keep_* (nuts, hub cap, drum) keep their own.
"""
import math, os, sys
import bpy, bmesh
import numpy as np
from mathutils import Matrix, Vector

SRC, OUT = sys.argv[sys.argv.index("--") + 1:][:2]
E = lambda k, d: float(os.environ.get(k, d))
RIM, TW = E("RIM_IN", 15) * 0.0254 / 2, E("TYRE_W", 0.195)
LIGHT = os.environ.get("LIGHT") == "1"          # game wheels: about a tenth of the triangles, no fine cuts
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=SRC)
sc = bpy.context.scene
body = [o for o in sc.objects if o.type == "MESH" and o.name.startswith(os.environ.get("BODY", "body"))][0]


def mat(name, col, rough, metal=0.0, spec=0.5):
    m = bpy.data.materials.new(name); m.use_nodes = True; b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*col, 1); b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal; b.inputs["Specular IOR Level"].default_value = spec
    return m


M = {"tyre": mat("wheel_tyre", (0.02, 0.02, 0.021), 0.8), "rim": mat("wheel_rim", (0.025, 0.025, 0.027), 0.45),
     "drum": mat("keep_drum", (0.012, 0.012, 0.013), 0.7), "hub": mat("keep_hub", (0.005, 0.005, 0.0055), 0.6, 0.0, 0.2), "nut": mat("keep_nut", (0.85, 0.85, 0.87), 0.18, 1.0)}
ORDER = list(M)

# the four tyres: where the car touches the ground
P = np.array([(body.matrix_world @ v.co)[:] for v in body.data.vertices])
low = P[P[:, 2] < 0.04]
wheels = []
for name, sx, sy in (("FL", 1, -1), ("FR", -1, -1), ("RL", 1, 1), ("RR", -1, 1)):
    c = low[(np.sign(low[:, 0]) == sx) & (np.sign(low[:, 1]) == sy)]
    yc = float(np.median(c[:, 1])); xin, xout = float(np.abs(c[:, 0]).min()), float(np.abs(c[:, 0]).max())
    col = P[(np.abs(P[:, 1] - yc) < 0.04) & (np.abs(P[:, 0]) > xin) & (np.abs(P[:, 0]) < xout + 0.02) & (np.sign(P[:, 0]) == sx)]
    zs = np.sort(col[:, 2]); gaps = np.where(np.diff(zs) > 0.03)[0]
    R = float(zs[gaps[0]] if len(gaps) else zs.max()) / 2
    wheels.append((name, sx, yc, xin, xout, R))
    print(f"old wheel {name}: centre y {yc:.3f}, radius {R:.3f}, tyre x {xin:.3f}..{xout:.3f}", flush=True)
ym = {s: np.mean([w[2] for w in wheels if (w[0][0] == s)]) for s in "FR"}      # one axle line per end of the car
Rm = float(np.mean([w[5] for w in wheels])) if "RADIUS" not in os.environ else E("RADIUS", 0.35)

# cut the old wheels out of the body (shading normals kept)
me = body.data
cn = np.empty(len(me.corner_normals) * 3); me.corner_normals.foreach_get("vector", cn)
me.attributes.new("keepn", "FLOAT_VECTOR", "CORNER").data.foreach_set("vector", cn)
bm = bmesh.new(); bm.from_mesh(me); kill = []
for fc in bm.faces:
    p = body.matrix_world @ fc.calc_center_median()
    for name, sx, yc, xin, xout, R in wheels:
        if p.x * sx > xin - 0.05 and p.x * sx < xout + 0.08 and math.hypot(p.y - yc, p.z - R) < R + 0.012:
            kill.append(fc); break
bmesh.ops.delete(bm, geom=kill, context="FACES"); bm.to_mesh(me); bm.free(); me.update()
kn = np.empty(len(me.loops) * 3); me.attributes["keepn"].data.foreach_get("vector", kn); kn = kn.reshape(-1, 3)
kn /= np.linalg.norm(kn, axis=1, keepdims=True) + 1e-12
me.attributes.remove(me.attributes["keepn"]); me.normals_split_custom_set([tuple(x) for x in kn])
print(f"cut {len(kill)} old wheel faces out of {body.name}", flush=True)


def revolve(bm, prof, mi, seg=96, smooth=True):
    if LIGHT:
        seg = max(16, seg * 3 // 8)
    rings = []
    for k in range(seg):
        a = 2 * math.pi * k / seg
        rings.append([bm.verts.new((x, r * math.cos(a), r * math.sin(a))) for x, r in prof])
    for k in range(seg):
        r0, r1 = rings[k], rings[(k + 1) % seg]
        for i in range(len(prof) - 1):
            f = bm.faces.new((r0[i], r0[i + 1], r1[i + 1], r1[i])); f.material_index = mi; f.smooth = smooth


def build(R, front):
    bm = bmesh.new(); o = TW / 2
    TY, RM, DR, NUT, HUB = (ORDER.index(k) for k in ("tyre", "rim", "drum", "nut", "hub"))
    # ---- tyre ----
    # profile from the bead up: the sidewall bulges to the tyre's full width (TYRE_W is the widest point, as on a real
    # tyre), then a round shoulder up to the tread's edge
    TE, CROWN, S0, AMAX = 0.80, 0.006, 0.80, math.radians(50)
    Rs = R - 0.03; r_w = RIM + (Rs - RIM) * 0.62

    def arc(ang):                                       # shoulder: ang 0 = the widest point, 90 degrees = the tread's edge
        return o * (TE + (1.0 - TE) * math.cos(ang)), r_w + (R - CROWN - r_w) * math.sin(ang)

    side = []
    n1, n2 = (12, 8) if LIGHT else (32, 24)
    for i in range(n1 + 1):                             # bead to the widest point, with a rim-protector rib low down
        t = 0.62 * i / n1; r = RIM + (Rs - RIM) * t
        x = o * (0.72 + 0.28 * math.sin(math.pi * 0.5 * t / 0.62)) + 0.0025 * math.exp(-((t - 0.10) / 0.022) ** 2)
        side.append((x, r))
    for i in range(1, n2 + 1):                          # widest point up to where the tread grid takes over
        ang = (math.pi / 2 - AMAX) * i / n2; x, r = arc(ang)
        k = 1 + 0.02 * math.exp(-((ang - math.radians(30)) / math.radians(1.3)) ** 2)         # thin raised ring below the shoulder
        side.append((x * k, r))
    revolve(bm, side, TY, 128); revolve(bm, [(-x, r) for x, r in reversed(side)], TY, 128)

    # tread: a grid round the tyre and over both shoulders, pushed in where the pattern is cut
    NB = int(E("BLOCKS", 40 if LIGHT else 96)); PER = 6 if LIGHT else 10; NA, NW = NB * PER, (28 if LIGHT else 72)
    G, depth = int(E("GROOVES", 4)), E("TREAD", 0.008)
    gx = [-0.62, -0.21, 0.21, 0.62] if G == 4 else [(-1 + 2 * (k + 1) / (G + 1)) * 0.78 for k in range(G)]

    def prof(s):                                        # s -1..1 across the tyre: tread for |s| < S0, shoulders beyond
        q = abs(s)
        if q <= S0:
            x, r = o * TE * q / S0, R - CROWN * (q / S0) ** 2.6
        else:
            x, r = arc(math.pi / 2 - (q - S0) / (1 - S0) * AMAX)
        return (x if s >= 0 else -x), r

    def cut(s, a):                                      # how deep the pattern is cut at this point
        q = abs(s); u = s / S0; turn = a * NB / (2 * math.pi)
        if q <= S0 and min(abs(u - c) for c in gx) < 0.04:
            return depth                                # grooves round the tyre
        row = sum(u > c for c in gx)
        if row in (0, G):                               # shoulder ribs: cross slots that run over the shoulder and fade out
            fade = 1.0 if q <= S0 else max(0.0, 1 - (q - S0) / (1 - S0) * 1.15)
            return depth * 0.7 * fade if (turn + 0.5 * (row > 0)) % 1.0 < 1.0 / PER else 0.0
        if LIGHT:
            return 0.0                                  # too fine for the light wheel's grid
        way = 1 if row % 2 else -1                      # middle ribs: thin slanted cuts, each rib the other way
        return depth * 0.6 if (turn / 2 + way * 1.2 * u) % 1.0 < 0.06 else 0.0

    cols = []
    for j in range(NW + 1):
        s = -1 + 2 * j / NW
        (x, r), (x1, r1), (x0, r0) = prof(s), prof(min(s + 1e-3, 1)), prof(max(s - 1e-3, -1))
        tx, tr = x1 - x0, r1 - r0; ln = math.hypot(tx, tr); cols.append((s, x, r, tr / ln, -tx / ln))   # inward normal
    rings = []
    for k in range(NA):
        a = 2 * math.pi * k / NA; ca, sa = math.cos(a), math.sin(a); ring = []
        for s, x, r, nx, nr in cols:
            d = cut(s, a); ring.append(bm.verts.new((x + nx * d, (r + nr * d) * ca, (r + nr * d) * sa)))
        rings.append(ring)
    for k in range(NA):
        r0, r1 = rings[k], rings[(k + 1) % NA]
        for j in range(NW):
            f = bm.faces.new((r0[j], r1[j], r1[j + 1], r0[j + 1])); f.material_index = TY; f.smooth = True

    # ---- steel wheel ----
    xo = o * 0.72; xd = xo - E("DISH", 0.055)           # rim edge; the disc's outer edge sits DISH further in
    # rolled flange standing proud of the tyre's bead
    revolve(bm, [(xo - 0.004, RIM - 0.003), (xo + 0.006, RIM + 0.001), (xo + 0.012, RIM + 0.008), (xo + 0.013, RIM + 0.014),
                 (xo + 0.009, RIM + 0.018), (xo + 0.002, RIM + 0.017)], RM, 128)
    # inside of the rim, stepping down to the disc (the rings seen inside a steel wheel)
    r_out = RIM - 0.042
    revolve(bm, [(xo - 0.004, RIM - 0.003), (xo - 0.016, RIM - 0.007), (xo - 0.020, RIM - 0.016), (xo - 0.036, RIM - 0.019),
                 (xo - 0.040, RIM - 0.030), (xd + 0.006, RIM - 0.034), (xd, r_out)], RM, 128)
    revolve(bm, [(-o * 0.72, RIM - 0.004), (xd, RIM - 0.03)], DR, 48)                             # barrel behind the disc
    NH, HR, hr = int(E("HOLES", 10)), E("HOLE_R", 0.025), 0.120
    r_flat, rise = 0.088, E("RISE", 0.032)

    def disc_x(r):                                      # flat mounting face in the middle, falling away to the rim
        if r <= r_flat:
            return xd + rise
        return xd + rise * (0.5 + 0.5 * math.cos(math.pi * min((r - r_flat) / (r_out - r_flat), 1)))

    ra = hr - HR - 0.004
    revolve(bm, [(disc_x(0.03 + (ra - 0.03) * i / 6), 0.03 + (ra - 0.03) * i / 6) for i in range(7)], RM, 160)
    # the band with the holes: true circles, filled between
    b2 = bmesh.new(); NT, NC = (64, 12) if LIGHT else (160, 28); loops = []
    for rr in (ra, r_out):
        loops.append([b2.verts.new((0, rr * math.cos(2 * math.pi * k / NT), rr * math.sin(2 * math.pi * k / NT))) for k in range(NT)])
    holes = []
    for h in range(NH):
        ah = 2 * math.pi * (h + 0.5) / NH; cy, cz = hr * math.cos(ah), hr * math.sin(ah)
        holes.append([(cy + HR * math.cos(2 * math.pi * k / NC), cz + HR * math.sin(2 * math.pi * k / NC)) for k in range(NC)])
        loops.append([b2.verts.new((0, y, z)) for y, z in holes[-1]])
    edges = [b2.edges.new((lp[k], lp[(k + 1) % len(lp)])) for lp in loops for k in range(len(lp))]
    fill = bmesh.ops.triangle_fill(b2, use_beauty=True, use_dissolve=False, edges=edges, normal=(1, 0, 0))
    vm = {}
    for f in [g for g in fill["geom"] if isinstance(g, bmesh.types.BMFace)]:
        c = f.calc_center_median()
        if any(math.hypot(c.y - hy, c.z - hz) < HR * 0.98 for hy, hz in [(hr * math.cos(2 * math.pi * (h + 0.5) / NH), hr * math.sin(2 * math.pi * (h + 0.5) / NH)) for h in range(NH)]):
            continue                                    # the fill also closes the holes: leave those out
        vs = []
        for v in f.verts:
            if v not in vm:
                vm[v] = bm.verts.new((disc_x(math.hypot(v.co.y, v.co.z)), v.co.y, v.co.z))
            vs.append(vm[v])
        nf = bm.faces.new(vs); nf.material_index = RM; nf.smooth = True
    b2.free()
    for hl in holes:                                    # pressed collar round each hole, turned inward
        top = [bm.verts.new((disc_x(math.hypot(y, z)), y, z)) for y, z in hl]
        cy, cz = sum(y for y, _ in hl) / NC, sum(z for _, z in hl) / NC
        bot = [bm.verts.new((disc_x(math.hypot(y, z)) - 0.012, cy + (y - cy) * 0.9, cz + (z - cz) * 0.9)) for y, z in hl]
        for k in range(NC):
            f = bm.faces.new((top[k], top[(k + 1) % NC], bot[(k + 1) % NC], bot[k])); f.material_index = RM; f.smooth = True
    revolve(bm, [(xd - 0.035, 0.0), (xd - 0.035, RIM - 0.035)], DR, 48)                           # dark drum seen through the holes
    # hub: a black cap on the mounting face (longer on the front axle), chrome nuts round it
    xm = xd + rise; Lc = E("HUB_F", 0.058) if front else E("HUB_R", 0.04)
    revolve(bm, [(xm, 0.03), (xm, 0.053), (xm + 0.007, 0.053), (xm + 0.007, 0.045), (xm + Lc - 0.005, 0.043), (xm + Lc, 0.038), (xm + Lc + 0.003, 0.02), (xm + Lc + 0.004, 0.0)], HUB, 64)
    for n in range(int(E("NUTS", 5))):
        a = 2 * math.pi * (n + 0.25) / E("NUTS", 5); rr = 0.06985
        m4 = Matrix.Translation((xm + 0.0075, rr * math.cos(a), rr * math.sin(a))) @ Matrix.Rotation(math.pi / 2, 4, "Y")
        g = bmesh.ops.create_cone(bm, cap_ends=True, segments=6, radius1=0.0105, radius2=0.0085, depth=0.015, matrix=m4)
        for f in {f for v in g["verts"] for f in v.link_faces}:
            f.material_index = NUT
    m4 = Matrix.Translation((xo - 0.02, 0, -(RIM - 0.024))) @ Matrix.Rotation(math.pi / 2, 4, "Y")   # valve stem at the bottom
    g = bmesh.ops.create_cone(bm, cap_ends=True, segments=10, radius1=0.004, radius2=0.0035, depth=0.03, matrix=m4)
    for f in {f for v in g["verts"] for f in v.link_faces}:
        f.material_index = DR
    me = bpy.data.meshes.new("wheel"); bm.to_mesh(me); bm.free()
    for m in M.values():
        me.materials.append(m)
    me.set_sharp_from_angle(angle=math.radians(32))     # crisp tread and pressed edges, smooth sidewalls and rings
    return me


for name, sx, yc, xin, xout, R in wheels:
    xc = (xin + xout) / 2
    nw = bpy.data.objects.new(f"wheel_{name}", build(Rm, name[0] == "F")); sc.collection.objects.link(nw)
    side = Matrix.Rotation(math.pi, 4, "Z") if sx < 0 else Matrix.Identity(4)       # the same wheel turned round
    nw.matrix_world = Matrix.Translation((sx * xc, ym[name[0]], Rm)) @ side
    print(f"new wheel {name}: centre ({sx * xc:.3f}, {ym[name[0]]:.3f}, {Rm:.3f}), tyre radius {Rm:.3f}, rim radius {RIM:.3f}", flush=True)
bpy.ops.export_scene.gltf(filepath=OUT, export_format="GLB", export_normals=True)
print("WROTE", OUT, flush=True)
