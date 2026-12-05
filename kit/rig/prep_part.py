"""Make a separately generated cabin part ready to stand in a car: turned the right way, sized in metres, thinned to
a game's face count, one material, origin set. Game frame: nose toward -Y, the car's left toward +X, up +Z.

  Blender -b --python-exit-code 1 -P kit/rig/prep_part.py -- <part.glb> <out.glb>

KIND=dash    a dashboard: its long side is laid across the car (X). It ends up centred on x = 0 with its base on z = 0
             and its cabin-side edge on y = 0 (the part lies toward -Y, under the windscreen).
             TURN=0|180 which long face looks into the cabin (look at the generator's preview); MIRROR=1 swaps left and
             right (for a dashboard made for the other driving side). Sizes: WIDTH, and HEIGHT and DEPTH if given
             (each 0 = keep the part's own proportion to WIDTH).
KIND=wheel   a steering wheel: laid flat, its face toward +Z, centred on its own middle. DIAMETER=0.37. Which side is
             the face is found from its shape (the rim lies nearer the driver than the hub's back); FLIP=1 if wrong.
Common: FACES=20000  NAME=cabin_part (material name)  DARK=1.0 (multiplies the texture's brightness)
"""
import math, os, sys
import bpy
import numpy as np
from mathutils import Matrix

SRC, OUT = sys.argv[sys.argv.index("--") + 1:][:2]
E = lambda k, d: float(os.environ.get(k, d))
KIND = os.environ.get("KIND", "dash")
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
part = bpy.context.view_layer.objects.active
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
me = part.data
pts = lambda: np.array([v.co[:] for v in me.vertices])
P = pts()
print(f"part as made: {len(me.polygons)} faces, size {np.round(P.max(0) - P.min(0), 3).tolist()} (x, y, z)", flush=True)

if KIND == "wheel":
    c = (P.max(0) + P.min(0)) / 2
    w, v = np.linalg.eigh(np.cov((P - c).T))
    axis = v[:, 0] / np.linalg.norm(v[:, 0])              # thinnest direction = the axle
    r = np.linalg.norm((P - c) - np.outer((P - c) @ axis, axis), axis=1); a = (P - c) @ axis
    rim = a[r > 0.8 * r.max()].mean(); hub = a[r < 0.3 * r.max()].mean()
    if rim < hub:                                         # the rim lies on the driver's side of the hub
        axis = -axis
    if os.environ.get("FLIP") == "1":
        axis = -axis
    z = axis; x = np.cross([0, 0, 1.0], z)
    x = x / np.linalg.norm(x) if np.linalg.norm(x) > 1e-6 else np.array([1.0, 0, 0])
    y = np.cross(z, x)
    M = Matrix(np.vstack([x, y, z]).tolist()).to_4x4()    # rows: the part's new axes
    me.transform(M @ Matrix.Translation(tuple(-c)))
    P = pts(); k = E("DIAMETER", 0.37) / max(P[:, 0].max() - P[:, 0].min(), P[:, 1].max() - P[:, 1].min())
    me.transform(Matrix.Scale(k, 4))
    P = pts(); cz = (P[:, 2].max() + P[:, 2].min()) / 2
    me.transform(Matrix.Translation((0, 0, -cz)))
    # upright: the spokes' side hangs down (+Y while the wheel lies flat: it becomes down once the wheel is tilted). Mass off-centre in the rim's plane shows it
    P = pts(); inner = P[(np.hypot(P[:, 0], P[:, 1]) < 0.75 * E("DIAMETER", 0.37) / 2)]
    m2 = inner[:, :2].mean(0)
    if np.linalg.norm(m2) > 0.004:
        ang = math.atan2(m2[1], m2[0]); me.transform(Matrix.Rotation(math.pi / 2 - ang, 4, "Z"))   # to +Y: down, once tilted
        print(f"spokes' weight found {math.degrees(ang):.0f} degrees round; turned so it hangs down", flush=True)
else:
    d = P.max(0) - P.min(0)
    if d[1] > d[0]:                                       # long side across the car
        me.transform(Matrix.Rotation(math.pi / 2, 4, "Z"))
    me.transform(Matrix.Rotation(math.radians(E("TURN", 0)), 4, "Z"))
    if os.environ.get("MIRROR") == "1":
        me.transform(Matrix.Diagonal((-1, 1, 1, 1))); me.flip_normals()
    P = pts(); lo, hi = P.min(0), P.max(0); d = hi - lo
    kx = E("WIDTH", 1.25) / d[0]
    ky = E("DEPTH", 0) / d[1] if E("DEPTH", 0) > 0 else kx
    kz = E("HEIGHT", 0) / d[2] if E("HEIGHT", 0) > 0 else kx
    me.transform(Matrix.Diagonal((kx, ky, kz, 1)) @ Matrix.Translation((-(lo[0] + hi[0]) / 2, -hi[1], -lo[2])))

tris = sum(len(p.vertices) - 2 for p in me.polygons)
if tris > E("FACES", 20000):
    bpy.ops.object.select_all(action="DESELECT"); part.select_set(True); bpy.context.view_layer.objects.active = part
    md = part.modifiers.new("thin", "DECIMATE"); md.ratio = E("FACES", 20000) / tris
    bpy.ops.object.modifier_apply(modifier="thin")
for p in me.polygons:
    p.use_smooth = True
m = me.materials[0]; m.name = os.environ.get("NAME", "cabin_part")
b = m.node_tree.nodes.get("Principled BSDF")
if b:
    for inp in ("Roughness", "Metallic"):
        for l in list(b.inputs[inp].links):
            m.node_tree.links.remove(l)
    b.inputs["Roughness"].default_value = 0.75; b.inputs["Metallic"].default_value = 0.0
    dk = E("DARK", 1.0)
    if dk != 1.0 and b.inputs["Base Color"].links:
        src = b.inputs["Base Color"].links[0].from_socket
        mx = m.node_tree.nodes.new("ShaderNodeMix"); mx.data_type = "RGBA"; mx.blend_type = "MULTIPLY"; mx.inputs[0].default_value = 1.0
        mx.inputs[7].default_value = (dk, dk, dk, 1)
        m.node_tree.links.new(src, mx.inputs[6]); m.node_tree.links.new(mx.outputs[2], b.inputs["Base Color"])
part.name = "part"
P = pts()
print(f"part ready ({KIND}): {sum(len(p.vertices) - 2 for p in me.polygons)} triangles, size {np.round(P.max(0) - P.min(0), 3).tolist()}, "
      f"x {P[:, 0].min():.2f}..{P[:, 0].max():.2f}, y {P[:, 1].min():.2f}..{P[:, 1].max():.2f}, z {P[:, 2].min():.2f}..{P[:, 2].max():.2f}", flush=True)
bpy.ops.export_scene.gltf(filepath=OUT, export_format="GLB", export_normals=True, export_image_format="WEBP", export_image_quality=88)
print("WROTE", OUT, os.path.getsize(OUT), flush=True)
