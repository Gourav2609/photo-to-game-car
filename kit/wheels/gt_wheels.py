"""Replace a car's wheels with GT-style wheels built by code: tyre (revolved sidewall profile), satin black rim
with 10 spokes in five Y pairs dished toward the hub, polished rim lip, centre-lock nut, brake disc and caliper.
Each new wheel is placed at the old wheel's centre and sized to its radius; the car's body is untouched.

  Blender -b --python-exit-code 1 -P kit/wheels/gt_wheels.py -- <car.glb> <out.glb>

Settings (environment):
  RIM_IN=18      rim diameter in inches
  FRONT_R REAR_R tyre radius (metres); default = the old wheel's half height
  WIDTH=0.30     tyre width (metres)
  SEG=128        segments round the wheel
  SPOKE_W=0.017 SPOKE_T=0.02  spoke width and depth (metres); SPLIT=15 degrees each spoke of a pair turns out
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
     "disc": mat("keep_disc", (0.55, 0.54, 0.52), 0.4, 1.0), "cal": mat("wheel_caliper", (0.02, 0.02, 0.02), 0.4)}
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
    # hub and spokes: dished, the hub sits 6 cm in from the outer face
    hub_x = lx - 0.07
    revolve(bm, [(hub_x, 0.0), (hub_x + 0.012, 0.05), (hub_x, 0.062), (hub_x - 0.03, 0.062)], ORDER.index("rim"), 48)
    SPLIT = math.radians(E("SPLIT", 15))
    for k in range(5):                                  # five Y pairs: joined at the hub, split toward the rim
        a0 = 2 * math.pi * k / 5
        for s_ in (-1, 1):
            r0, r1 = 0.05, RIM - 0.006
            x0, x1 = hub_x + 0.006, lx - 0.008
            p0 = Vector((x0, r0 * math.cos(a0 + s_ * 0.05), r0 * math.sin(a0 + s_ * 0.05)))
            p1 = Vector((x1, r1 * math.cos(a0 + s_ * SPLIT), r1 * math.sin(a0 + s_ * SPLIT)))
            d = p1 - p0; L = d.length
            rot = d.to_track_quat("Y", "X").to_matrix().to_4x4()
            m4 = Matrix.Translation((p0 + p1) / 2) @ rot @ Matrix.Diagonal(Vector((E("SPOKE_T", 0.02), L, SW, 1)))
            box(bm, m4, ORDER.index("rim"))
    # centre-lock nut (12-sided) and brake disc + caliper behind the spokes
    revolve(bm, [(hub_x + 0.005, 0.0), (hub_x + 0.045, 0.0), (hub_x + 0.045, 0.03), (hub_x + 0.005, 0.034)],
            ORDER.index("nut"), 12)
    revolve(bm, [(hub_x - 0.07, 0.07), (hub_x - 0.07, RIM - 0.04), (hub_x - 0.1, RIM - 0.04), (hub_x - 0.1, 0.07)],
            ORDER.index("disc"), 64)
    box(bm, Matrix.Translation((hub_x - 0.06, 0, RIM - 0.06)) @ Matrix.Diagonal(Vector((0.05, 0.16, 0.05, 1))), ORDER.index("cal"))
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
