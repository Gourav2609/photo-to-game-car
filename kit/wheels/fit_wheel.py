"""Replace a car's wheels with one separately generated wheel model (for example a wheel generated on its own from a
tight crop of the photo, so the generator spends all its detail on it). The wheel's axle is found from its shape
(the direction in which it is thinnest), it is scaled to each old wheel's radius, stood on the ground at the old
wheel's centre, and mirrored for the other side of the car. The car's body is untouched.

  Blender -b --python-exit-code 1 -P kit/wheels/fit_wheel.py -- <car.glb> <wheel.glb> <out.glb>

Settings (environment):
  FRONT_R REAR_R  tyre radius (metres); default = the old wheel's half height
  OUTER=auto      which end of the axle is the wheel's outer face: auto (the side that faced the picture the wheel was
                  generated from), or + / - to choose by hand if the wheels come out inside-out
  SPIN=0          degrees to turn the wheel about its axle (to put a valve or logo where the photo has it)
  ROUND=1         1 = make the wheel round if it came out oval; WIDTH=<metres> sets the tyre width (0 = as generated)
  TYRE=1          1 = keep only the made wheel's centre (spokes, hub, brake: everything inside RIM_SHARE of its
                  radius) and build a proper tyre round it; generated tyres come out too thin and too narrow.
                  RIM_SHARE=0.83 where the rim ends in the made wheel; RIM_IN=19.5 rim diameter (inches) on the car;
                  TYRE_W=0.30 tyre width (metres). 0 = use the made wheel whole (ROUND, WIDTH, FACE_OUT apply)
  FACES=150000    thin a denser wheel down to about this many faces
  FACE_OUT=0.15   how far the wheel's outer face sits from the old wheel's centre (metres); a narrower wheel is
                  moved outward to reach it, so it does not sink into the arch
  KEEP=1          1 = the wheel keeps its own colours in kit/match/render_studio.py (materials renamed keep_*)
"""
import math, os, sys
import bpy, bmesh
import numpy as np
from mathutils import Matrix, Vector

CAR, WHEEL, OUT = sys.argv[sys.argv.index("--") + 1:][:3]
E = lambda k, d: float(os.environ.get(k, d))
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=CAR)
sc = bpy.context.scene
old = [o for o in list(sc.objects) if o.type == "MESH" and o.name.startswith("wheel_")]
before = set(sc.objects)
bpy.ops.import_scene.gltf(filepath=WHEEL)
new = [o for o in sc.objects if o not in before and o.type == "MESH"]
bpy.ops.object.select_all(action="DESELECT")
for o in new:
    o.select_set(True)
bpy.context.view_layer.objects.active = new[0]
if len(new) > 1:
    bpy.ops.object.join()
src = bpy.context.view_layer.objects.active
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
for o in [o for o in sc.objects if o not in before and o is not src]:
    bpy.data.objects.remove(o, do_unlink=True)
if os.environ.get("KEEP", "1") == "1":
    for i, m in enumerate([s.material for s in src.material_slots if s.material]):
        if not m.name.startswith("keep_"):
            m.name = f"keep_wheel_made_{i}"

print("made wheel faces", len(src.data.polygons), flush=True)
if E("FACES", 150000) < len(src.data.polygons):          # a generated wheel can have a million faces: thin it out
    dm = src.modifiers.new("thin", "DECIMATE"); dm.ratio = E("FACES", 150000) / len(src.data.polygons)
    bpy.ops.object.modifier_apply(modifier="thin")
    print("thinned to", len(src.data.polygons), flush=True)
P = np.array([v.co[:] for v in src.data.vertices])
c0 = (P.max(0) + P.min(0)) / 2
w, v = np.linalg.eigh(np.cov((P - c0).T))
axle = v[:, 0] / np.linalg.norm(v[:, 0])                 # thinnest direction = the axle
mode = os.environ.get("OUTER", "auto")
if mode == "auto":
    if axle[1] > 0:                                      # a generated model faces -Y: the outer face looked that way
        axle = -axle
elif mode == "-":
    axle = -axle
up = np.array([0, 0, 1.0]); up -= axle * (up @ axle); up /= np.linalg.norm(up)
fwd = np.cross(up, axle)
# wheel frame: X = axle (outer face +X), Z = up
Rm = np.stack([axle, fwd, up])                           # rows: world -> wheel frame
Q = (P - c0) @ Rm.T
cx = (Q[:, 0].max() + Q[:, 0].min()) / 2
cf, cu = (Q[:, 1].max() + Q[:, 1].min()) / 2, (Q[:, 2].max() + Q[:, 2].min()) / 2
rf, ru = (Q[:, 1].max() - Q[:, 1].min()) / 2, (Q[:, 2].max() - Q[:, 2].min()) / 2
wid = Q[:, 0].max() - Q[:, 0].min()
rad = ru
print(f"made wheel: radius {ru:.3f} up, {rf:.3f} along (model units), width {wid:.3f}, axle {axle.round(2)}", flush=True)
to_frame = Matrix(((*Rm[0], 0), (*Rm[1], 0), (*Rm[2], 0), (0, 0, 0, 1))) @ Matrix.Translation(Vector(-c0))
to_frame = Matrix.Translation((-cx, -cf, -cu)) @ to_frame
if os.environ.get("ROUND", "1") == "1":                  # a wheel generated from an angled picture can come out oval
    to_frame = Matrix.Diagonal(Vector((1, ru / rf, 1, 1))) @ to_frame
WIDTH = E("WIDTH", 0)                                    # tyre width in metres (0 = as generated)
spin = Matrix.Rotation(math.radians(E("SPIN", 0)), 4, "X")

TYRE = os.environ.get("TYRE", "1") == "1"                # keep only the made wheel's centre and build a proper tyre round it
SHARE, RIMR, TW = E("RIM_SHARE", 0.83), E("RIM_IN", 19.5) * 0.0254 / 2, E("TYRE_W", 0.30)
if TYRE:
    src.data.transform(to_frame); to_frame = Matrix.Identity(4)
    bm = bmesh.new(); bm.from_mesh(src.data)
    rr = lambda co: math.hypot(co.y, co.z)
    bmesh.ops.delete(bm, geom=[fc for fc in bm.faces if rr(fc.calc_center_median()) > SHARE * rad], context="FACES")
    lip_x = max(v.co.x for v in bm.verts if rr(v.co) > 0.9 * SHARE * rad)      # outer face of the rim lip
    bm.to_mesh(src.data); bm.free()
    tm = bpy.data.materials.new("wheel_tyre"); tm.use_nodes = True
    tb = tm.node_tree.nodes["Principled BSDF"]; tb.inputs["Base Color"].default_value = (0.02, 0.02, 0.021, 1)
    tb.inputs["Roughness"].default_value = 0.75
    lm = bpy.data.materials.new("keep_lip"); lm.use_nodes = True
    lb = lm.node_tree.nodes["Principled BSDF"]; lb.inputs["Base Color"].default_value = (0.8, 0.8, 0.82, 1)
    lb.inputs["Roughness"].default_value = 0.15; lb.inputs["Metallic"].default_value = 1.0


def tyre_mesh(R, W, RIM, seg=128):
    """Tyre as a turned profile round the X axis: bead, bulging sidewall, shoulder, flat tread, other side."""
    o = W / 2; side = []
    for i in range(9):
        t = i / 8
        side.append((o * (0.92 + 0.10 * math.sin(math.pi * min(t / 0.85, 1))), RIM + (R - RIM) * t))
    prof = side + [(o * 0.94, R)] + [(o * 0.92 - (W * 0.84) * j / 8, R) for j in range(1, 8)] + [(-x, r) for x, r in reversed(side)]
    bm = bmesh.new(); rings = []
    for k in range(seg):
        a = 2 * math.pi * k / seg
        rings.append([bm.verts.new((x, r * math.cos(a), r * math.sin(a))) for x, r in prof])
    for k in range(seg):
        r0, r1 = rings[k], rings[(k + 1) % seg]
        for i in range(len(prof) - 1):
            bm.faces.new((r0[i], r0[i + 1], r1[i + 1], r1[i])).smooth = True
    n_tyre = len(bm.faces)
    lx = o * 1.03; lw = E("LIP_W", 0.008)                # polished ring at the rim's outer edge
    lip = [(lx - 0.012, RIM - 0.006), (lx, RIM - 0.004), (lx + 0.002, RIM + 0.004), (lx, RIM + lw), (lx - 0.01, RIM + lw + 0.004)]
    rings = []
    for k in range(seg):
        a = 2 * math.pi * k / seg
        rings.append([bm.verts.new((x, r * math.cos(a), r * math.sin(a))) for x, r in lip])
    for k in range(seg):
        r0, r1 = rings[k], rings[(k + 1) % seg]
        for i in range(len(lip) - 1):
            fc = bm.faces.new((r0[i], r0[i + 1], r1[i + 1], r1[i])); fc.smooth = True; fc.material_index = 1
    me = bpy.data.meshes.new("tyre"); bm.to_mesh(me); bm.free(); me.materials.append(tm); me.materials.append(lm)
    return me


for wo in old:
    pts = [wo.matrix_world @ vv.co for vv in wo.data.vertices]
    lo = Vector([min(p[i] for p in pts) for i in range(3)]); hi = Vector([max(p[i] for p in pts) for i in range(3)])
    c = (lo + hi) / 2; R = (hi.z - lo.z) / 2
    R = E("REAR_R", R) if wo.name[len("wheel_")] == "R" else E("FRONT_R", R)
    c.z = R
    nw = src.copy(); nw.data = src.data.copy(); sc.collection.objects.link(nw)
    # the other side of the car takes the same wheel turned round (as on a real car), not a mirror image,
    # so lettering stays readable
    side = Matrix.Rotation(math.pi, 4, "Z") if c.x < 0 else Matrix.Identity(4)
    if TYRE:
        k = RIMR / (SHARE * rad)
        shift = Matrix.Translation((TW / 2 * 1.02 - lip_x * k, 0, 0))            # rim lip at the tyre's outer face
        nw.data.transform(side @ shift @ Matrix.Scale(k, 4) @ spin)
        nw.matrix_world = Matrix.Translation(c)
        ty = bpy.data.objects.new("tyre", tyre_mesh(R, TW, RIMR)); sc.collection.objects.link(ty)
        ty.matrix_world = Matrix.Translation(c)
        bpy.ops.object.select_all(action="DESELECT"); ty.select_set(True); nw.select_set(True)
        bpy.context.view_layer.objects.active = nw; bpy.ops.object.join()
    else:
        k = R / rad
        wide = Matrix.Diagonal(Vector((WIDTH / (wid * k), 1, 1, 1))) if WIDTH > 0 else Matrix.Identity(4)
        nw.data.transform(side @ wide @ Matrix.Scale(k, 4) @ spin @ to_frame)
        half = (WIDTH if WIDTH > 0 else wid * k) / 2     # a narrower wheel is moved out so its outer face stays put
        out = max(0.0, E("FACE_OUT", 0.15) - half) * (1 if c.x > 0 else -1)
        nw.matrix_world = Matrix.Translation(c + Vector((out, 0, 0)))
    name = wo.name
    print(name, "centre", tuple(round(x, 3) for x in c), "radius", round(R, 3), flush=True)
    bpy.data.objects.remove(wo, do_unlink=True)
    nw.name = name
bpy.data.objects.remove(src, do_unlink=True)
bpy.ops.export_scene.gltf(filepath=OUT, export_format="GLB")
print("WROTE", OUT, flush=True)
