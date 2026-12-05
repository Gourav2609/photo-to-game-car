"""Make a separately generated car seat ready to stand in a car: upright, facing the nose (-Y), sized to a given
height, thinned to a game's face count, with its base on z = 0 and its middle on x = 0, y = 0. One material named
cabin_seat keeps the seat's own texture.

  Blender -b --python-exit-code 1 -P kit/rig/prep_seat.py -- <seat.glb> <out.glb>

A generated seat usually stands upright and faces along one of the two level axes; which one is found from its shape
(the cushion sticks out in front of the backrest). Settings (environment):
  HEIGHT=0.83   floor to head rest top, metres
  WIDTH=0 DEPTH=0   if given, the seat is also squeezed or stretched to this width or depth (0 = keep its own proportions)
  FACES=14000   triangles to keep
  TURN=auto     auto, or degrees to turn it about the upright axis before anything else
  DARK=1.0      multiplies the texture's brightness (a generated fabric is often lighter than the real thing)
  SAT=1.0       how much of the texture's colour is kept (0 = grey)
"""
import math, os, sys
import bpy
import numpy as np
from mathutils import Matrix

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
seat = bpy.context.view_layer.objects.active
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
me = seat.data
P = np.array([v.co[:] for v in me.vertices])
print(f"seat as made: {len(me.polygons)} faces, size {np.round(P.max(0) - P.min(0), 3).tolist()} (x, y, z)", flush=True)


def turn(deg):
    seat.data.transform(Matrix.Rotation(math.radians(deg), 4, "Z"))


if os.environ.get("TURN", "auto") != "auto":
    turn(E("TURN", 0))
else:
    # the lower third (cushion and base) lies in front of the upper third (backrest and head rest)
    z = P[:, 2]; z0, z1 = z.min(), z.max()
    lowc = P[z < z0 + (z1 - z0) * 0.4][:, :2].mean(0); upc = P[z > z0 + (z1 - z0) * 0.65][:, :2].mean(0)
    f = lowc - upc
    ang = math.degrees(math.atan2(f[1], f[0]))            # where its front points now
    snap = round(ang / 90) * 90                           # generated objects stand square to the axes
    turn(-90 - snap)                                      # front to -Y
    print(f"front found {ang:.0f} degrees round from +X (taken as {snap}); turned to face -Y", flush=True)
P = np.array([v.co[:] for v in me.vertices]); lo, hi = P.min(0), P.max(0)
k = E("HEIGHT", 0.83) / (hi[2] - lo[2]); kx = k
if E("WIDTH", 0) > 0:
    kx = E("WIDTH", 0) / (hi[0] - lo[0])
ky = E("DEPTH", 0) / (hi[1] - lo[1]) if E("DEPTH", 0) > 0 else k
c = (lo + hi) / 2
me.transform(Matrix.Diagonal((kx, ky, k, 1)) @ Matrix.Translation((-c[0], -c[1], -lo[2])))
if len(me.polygons) > E("FACES", 14000):
    bpy.ops.object.select_all(action="DESELECT"); seat.select_set(True); bpy.context.view_layer.objects.active = seat
    md = seat.modifiers.new("thin", "DECIMATE"); md.ratio = E("FACES", 14000) / sum(len(p.vertices) - 2 for p in me.polygons)
    bpy.ops.object.modifier_apply(modifier="thin")
for p in me.polygons:
    p.use_smooth = True
m = me.materials[0]; m.name = "cabin_seat"
b = m.node_tree.nodes.get("Principled BSDF")
if b:
    b.inputs["Roughness"].default_value = 0.9; b.inputs["Metallic"].default_value = 0.0
    for inp in ("Roughness", "Metallic"):
        for l in list(b.inputs[inp].links):
            m.node_tree.links.remove(l)
    # colour changes are made in the picture itself (a game file keeps only the picture, not colour nodes)
    sat = E("SAT", 1.0); dk = E("DARK", 1.0)
    if (sat != 1.0 or dk != 1.0) and b.inputs["Base Color"].links and b.inputs["Base Color"].links[0].from_node.type == "TEX_IMAGE":
        img = b.inputs["Base Color"].links[0].from_node.image
        px = np.array(img.pixels[:], np.float32).reshape(-1, 4)
        grey = px[:, :3] @ np.array([0.2126, 0.7152, 0.0722], np.float32)
        px[:, :3] = (grey[:, None] + (px[:, :3] - grey[:, None]) * sat) * dk
        img.pixels.foreach_set(px.ravel()); img.update(); img.pack()
        print(f"seat picture: colour kept {sat:.2f}, brightness x{dk:.2f}; mean now {px[:, :3].mean():.3f}", flush=True)
        dk = 1.0
    if dk != 1.0 and b.inputs["Base Color"].links:
        src = b.inputs["Base Color"].links[0].from_socket
        mx = m.node_tree.nodes.new("ShaderNodeMix"); mx.data_type = "RGBA"; mx.blend_type = "MULTIPLY"; mx.inputs[0].default_value = 1.0
        mx.inputs[7].default_value = (dk, dk, dk, 1)
        m.node_tree.links.new(src, mx.inputs[6]); m.node_tree.links.new(mx.outputs[2], b.inputs["Base Color"])
seat.name = "seat"
P = np.array([v.co[:] for v in me.vertices])
print(f"seat ready: {sum(len(p.vertices) - 2 for p in me.polygons)} triangles, size {np.round(P.max(0) - P.min(0), 3).tolist()}", flush=True)
bpy.ops.export_scene.gltf(filepath=OUT, export_format="GLB", export_normals=True, export_image_format="WEBP", export_image_quality=88)
print("WROTE", OUT, os.path.getsize(OUT), flush=True)
