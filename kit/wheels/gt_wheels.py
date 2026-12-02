"""Replace a car's wheels with GT-style wheels built by code: tyre (revolved sidewall profile), satin black rim
with 10 spokes in five Y pairs dished toward the hub, polished rim lip, centre-lock nut, brake disc and caliper.
Each new wheel is placed at the old wheel's centre and sized to its radius; the car's body is untouched.

  Blender -b --python-exit-code 1 -P kit/wheels/gt_wheels.py -- <car.glb> <out.glb>

Settings (environment):
  RIM_IN=18      rim diameter in inches
  FRONT_R REAR_R tyre radius (metres); default = the old wheel's half height
  WIDTH=0.30     tyre width (metres)
  SEG=128        segments round the wheel
  SPOKE_W=0.04 SPOKE_W_RIM=0.02 SPOKE_T=0.036 SPOKE_T_RIM=0.02  spoke width and depth at the hub and at the rim
  SPLIT=18 degrees each spoke of a pair turns out by the rim; CURVE=3 degrees of swirl; HUB_IN=0.075 dish depth
  DISC_GAP=0.025 brake disc edge inside the rim; CAL_ANG=60 caliper position (degrees)
  LIP_X=1.03 LIP_W=0.018  rim lip place (share of half width) and height
Materials named keep_* (lip, nut, disc) keep their own colour in kit/match/render_studio.py.
"""
import math, os, sys
import bpy, bmesh
from mathutils import Matrix, Vector

SRC, OUT = sys.argv[sys.argv.index("--") + 1:][:2]
E = lambda k, d: float(os.environ.get(k, d))
RIM = E("RIM_IN", 18) * 0.0254 / 2
WIDTH, SEG = E("WIDTH", 0.30), int(E("SEG", 128))
SW = E("SPOKE_W", 0.017)

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=SRC)
sc = bpy.context.scene


def mat(name, col, rough, metal=0.0):
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.use_nodes = True; b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*col, 1); b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    return m


M = {"tyre": mat("wheel_tyre", (0.02, 0.02, 0.021), 0.75), "rim": mat("wheel_rim", (0.03, 0.03, 0.032), 0.35),
     "lip": mat("keep_lip", (0.8, 0.8, 0.82), 0.15, 1.0), "nut": mat("keep_nut", (0.7, 0.7, 0.72), 0.25, 1.0),
     "disc": mat("keep_disc", (0.72, 0.71, 0.69), 0.3, 1.0), "cal": mat("keep_caliper", (0.32, 0.32, 0.33), 0.35, 0.6),
     "hub": mat("keep_hub", (0.04, 0.04, 0.045), 0.3, 0.5)}
ORDER = list(M)


def revolve(bm, prof, mi, seg=SEG):
    """prof = [(x, r)] around the X axis (x = along the axle, + = outer face)."""
    rings = []
    for k in range(seg):
        a = 2 * math.pi * k / seg
        rings.append([bm.verts.new((x, r * math.cos(a), r * math.sin(a))) for x, r in prof])
    for k in range(seg):
        r0, r1 = rings[k], rings[(k + 1) % seg]
        for i in range(len(prof) - 1):
            f = bm.faces.new((r0[i], r0[i + 1], r1[i + 1], r1[i])); f.material_index = mi; f.smooth = True


def box(bm, m4, mi):
    g = bmesh.ops.create_cube(bm, size=1.0, matrix=m4)
    for f in {f for v in g["verts"] for f in v.link_faces}:
        f.material_index = mi
    return g


def build(R, W):
    bm = bmesh.new(); o = W / 2
    # tyre: bead -> sidewall bulge -> shoulder -> tread -> other side
    side = []
    for i in range(9):
        t = i / 8
        r = RIM + (R - RIM) * t
        x = o * (0.92 + 0.10 * math.sin(math.pi * min(t / 0.85, 1)))
        side.append((x, r))
    tread = [(o * 0.92 - (W * 0.84) * j / 8, R) for j in range(1, 8)]
    prof = side + [(o * 0.94, R)] + tread + [(-x, r) for x, r in reversed(side)]
    revolve(bm, prof, ORDER.index("tyre"))
    # rim barrel (inside) and polished lip at the outer edge
    revolve(bm, [(-o * 0.9, RIM - 0.004), (o * 0.86, RIM - 0.004)], ORDER.index("rim"))
    # polished lip: a flat ring just outside the tyre bead, facing out
    lx = o * E("LIP_X", 1.03)
    lip = [(lx - 0.012, RIM - 0.006), (lx, RIM - 0.004), (lx + 0.002, RIM + 0.006), (lx, RIM + E("LIP_W", 0.018)),
           (lx - 0.01, RIM + E("LIP_W", 0.018) + 0.004)]
    revolve(bm, lip, ORDER.index("lip"))
    # hub and spokes: dished, the hub sits HUB_IN in from the outer face
    hub_x = lx - E("HUB_IN", 0.075)
    revolve(bm, [(hub_x - 0.02, 0.0), (hub_x + 0.008, 0.0), (hub_x + 0.012, 0.045), (hub_x + 0.004, 0.068),
                 (hub_x - 0.025, 0.07)], ORDER.index("rim"), 60)
    SPLIT = math.radians(E("SPLIT", 18)); CURVE = math.radians(E("CURVE", 3)); N = 14
    w0, w1 = E("SPOKE_W", 0.04), E("SPOKE_W_RIM", 0.02)      # width at the hub, at the rim
    d0, d1 = E("SPOKE_T", 0.036), E("SPOKE_T_RIM", 0.02)       # depth at the hub, at the rim
    r0, r1 = 0.058, RIM - 0.004
    x0, x1 = hub_x + 0.008, lx - 0.006
    for k in range(5):                                  # five Y pairs: joined at the hub, curving apart toward the rim
        a0 = 2 * math.pi * k / 5
        for s_ in (-1, 1):
            rings = []
            for i in range(N + 1):
                t = i / N
                r = r0 + (r1 - r0) * t
                ang = a0 + s_ * (0.02 + SPLIT * math.sin(min(1.0, t * 1.15) * math.pi / 2))   # arms bow apart + CURVE * math.sin(math.pi * t)   # pair split + swirl
                x = x0 + (x1 - x0) * (1 - (1 - t) ** 2)                                    # dish: steep near the hub
                c = Vector((x, r * math.cos(ang), r * math.sin(ang)))
                tang = Vector((-math.sin(ang), math.cos(ang), 0)).normalized()   # across the spoke (in the wheel plane)
                tang = Vector((0, -math.sin(ang), math.cos(ang)))
                ax = Vector((1, 0, 0))
                w = w0 + (w1 - w0) * t; d = d0 + (d1 - d0) * t
                rings.append([bm.verts.new(c + tang * sw * w / 2 + ax * sd * d / 2) for sw, sd in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
            for i in range(N):
                for j in range(4):
                    f = bm.faces.new((rings[i][j], rings[i][(j + 1) % 4], rings[i + 1][(j + 1) % 4], rings[i + 1][j]))
                    f.material_index = ORDER.index("rim"); f.smooth = False
    # centre-lock nut: dark hub ring and a silver nut with a domed cap
    revolve(bm, [(hub_x + 0.01, 0.06), (hub_x + 0.03, 0.058), (hub_x + 0.032, 0.042)], ORDER.index("hub"), 48)
    revolve(bm, [(hub_x + 0.01, 0.042), (hub_x + 0.045, 0.040), (hub_x + 0.06, 0.03), (hub_x + 0.068, 0.012),
                 (hub_x + 0.07, 0.0)], ORDER.index("nut"), 12)
    # brake disc (large, silver) and caliper at the top rear, both seen through the spokes
    dr = RIM - E("DISC_GAP", 0.025)
    revolve(bm, [(hub_x - 0.06, 0.09), (hub_x - 0.06, dr), (hub_x - 0.092, dr), (hub_x - 0.092, 0.09)], ORDER.index("disc"), 96)
    cal_a = math.radians(E("CAL_ANG", 60))
    cy, cz = (dr - 0.03) * math.cos(cal_a), (dr - 0.03) * math.sin(cal_a)
    m4 = (Matrix.Translation((hub_x - 0.04, cy, cz)) @ Matrix.Rotation(cal_a - math.pi / 2, 4, "X")
          @ Matrix.Diagonal(Vector((0.06, 0.20, 0.07, 1))))
    box(bm, m4, ORDER.index("cal"))
    me = bpy.data.meshes.new("wheel"); bm.to_mesh(me); bm.free()
    for m in M.values():
        me.materials.append(m)
    return me


for w in [o for o in list(sc.objects) if o.type == "MESH" and o.name.startswith("wheel_")]:
    pts = [w.matrix_world @ v.co for v in w.data.vertices]
    lo = Vector([min(p[i] for p in pts) for i in range(3)]); hi = Vector([max(p[i] for p in pts) for i in range(3)])
    c = (lo + hi) / 2; R = (hi.z - lo.z) / 2
    rear = w.name[len("wheel_")] == "R"
    R = E("REAR_R", R) if rear else E("FRONT_R", R)     # Tripo's wheel groups can carry extra body parts
    c.z = R                                            # tyre standing on the ground
    me = build(R, WIDTH)
    nw = bpy.data.objects.new(w.name + "_gt", me); sc.collection.objects.link(nw)
    flip = c.x < 0                                    # right-hand wheels: outer face toward -X
    nw.matrix_world = Matrix.Translation(c) @ (Matrix.Diagonal(Vector((-1, 1, 1, 1))) if flip else Matrix.Identity(4))
    if flip:
        bm = bmesh.new(); bm.from_mesh(me); bmesh.ops.reverse_faces(bm, faces=bm.faces); bm.to_mesh(me); bm.free()
    print(w.name, "centre", tuple(round(x, 3) for x in c), "radius", round(R, 3), flush=True)
    bpy.data.objects.remove(w, do_unlink=True)
    nw.name = nw.name.replace("_gt", "")
bpy.ops.export_scene.gltf(filepath=OUT, export_format="GLB")
print("WROTE", OUT, flush=True)
