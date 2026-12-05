"""Render the car's floor shadow on its own, as seen by the solved photo camera: the floor alone, with the car
casting its shadow but not drawn. Because the layer is complete under the car, it can be softened or strengthened
when laid over the plate without a pale halo round the tyres (kit/match/pair.py uses <render>_shadow.png).
The shadow has its own lighting, separate from the car's, so it can be fitted to the photo's shadow without
changing the paint.

  Blender -b --python-exit-code 1 -P kit/match/shadow_layer.py -- <car.glb> <camera.json> <out.png>

The picture's alpha is the shadow's density (0 = none, 1 = black). Settings (environment):
  WIDTH HEIGHT SAMPLES=64
  SH_WORLD=1      even light from the whole room (gives the dark patch under the car and at each tyre)
  SH_BOX=0        power of one soft box above the car (watts); 0 = none
  SH_BOX_W=4 SH_BOX_L=3   its size across and along the car (metres); SH_BOX_Z=3.5 height
  SH_BOX_X=0 SH_BOX_Y=0   its place from the car's middle (metres; +X = the car's left, +Y = toward the tail).
                          The shadow falls on the side away from the box
  SH_MIX=<0-1>            with a box: render the room light and the box separately and mix the two shadows, this
                          share from the room (the two then need no balancing of light powers)
  TRIALS=<file.json>      a list of {"name": .., and any of the settings above in lower case without sh_}: renders
                          each to <out>_<name>.png in one run (for fitting to the photo)
"""
import json, os, sys
import bpy
from mathutils import Matrix, Vector

CAR, CAM, OUT = sys.argv[sys.argv.index("--") + 1:][:3]
E = lambda k, d: float(os.environ.get(k, d))
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
bpy.ops.import_scene.gltf(filepath=CAR)
meshes = [o for o in sc.objects if o.type == "MESH"]
pts = [o.matrix_world @ v.co for o in meshes for v in list(o.data.vertices)[::20]]
lo = Vector([min(p[i] for p in pts) for i in range(3)]); hi = Vector([max(p[i] for p in pts) for i in range(3)])
C = (lo + hi) / 2
plain = bpy.data.materials.new("plain"); plain.use_nodes = True
for o in meshes:                                   # the car only blocks light here: one plain material, not drawn
    o.visible_camera = False
    o.data.materials.clear(); o.data.materials.append(plain)

fl = bpy.data.meshes.new("floor")
fl.from_pydata([(-60, -60, 0), (60, -60, 0), (60, 60, 0), (-60, 60, 0)], [], [(0, 1, 2, 3)])
fo = bpy.data.objects.new("floor", fl); sc.collection.objects.link(fo); fo.is_shadow_catcher = True
fm = bpy.data.materials.new("floor"); fm.use_nodes = True; fl.materials.append(fm)

wd = bpy.data.worlds.new("w"); sc.world = wd; wd.use_nodes = True
bg = wd.node_tree.nodes["Background"]; bg.inputs["Color"].default_value = (1, 1, 1, 1)
Lt = bpy.data.lights.new("box", "AREA"); Lt.shape = "RECTANGLE"
box = bpy.data.objects.new("box", Lt); sc.collection.objects.link(box)

c = json.load(open(CAM))
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam")); sc.collection.objects.link(cam); sc.camera = cam
cam.data.sensor_fit = "HORIZONTAL"; cam.data.sensor_width = c.get("sensor_width_mm", 36); cam.data.lens = c["lens_mm"]
M = Matrix(c["rotation_matrix"]).to_4x4(); M.translation = Vector(c["location"]); cam.matrix_world = M
cam.data.clip_end = 1000

sc.render.engine = "CYCLES"; sc.cycles.device = "CPU"; sc.cycles.samples = int(E("SAMPLES", 64)); sc.cycles.use_denoising = True
sc.render.film_transparent = True
sc.render.resolution_x, sc.render.resolution_y = int(E("WIDTH", 2048)), int(E("HEIGHT", 1152))
sc.view_settings.view_transform = "Standard"
sc.render.image_settings.color_mode = "RGBA"


def shot(s, path):
    g = lambda k, d: float(s.get(k, os.environ.get("SH_" + k.upper(), d)))
    bg.inputs["Strength"].default_value = g("world", 1)
    Lt.energy = g("box", 0); Lt.size, Lt.size_y = g("box_w", 4), g("box_l", 3)
    box.hide_render = Lt.energy <= 0
    box.location = (C.x + g("box_x", 0), C.y + g("box_y", 0), g("box_z", 3.5)); box.rotation_euler = (0, 0, 0)
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)
    print("WROTE", path, flush=True)


if os.environ.get("TRIALS"):
    for s in json.load(open(os.environ["TRIALS"])):
        shot(s, OUT[:-4] + "_" + s["name"] + ".png")
elif "SH_MIX" in os.environ and E("SH_BOX", 0) > 0:
    import numpy as np
    k = E("SH_MIX", 0.5); a = []
    for nm, s in (("room", {"box": 0}), ("box", {"world": 0})):
        shot(s, OUT[:-4] + "_" + nm + ".png")
        im = bpy.data.images.load(OUT[:-4] + "_" + nm + ".png")
        a.append(np.array(im.pixels[:]).reshape(im.size[1], im.size[0], 4)[..., 3])
    px = np.zeros(a[0].shape + (4,), np.float32); px[..., 3] = k * a[0] + (1 - k) * a[1]
    res = bpy.data.images.new("mix", a[0].shape[1], a[0].shape[0], alpha=True); res.alpha_mode = "STRAIGHT"
    res.pixels.foreach_set(px.ravel()); res.filepath_raw = OUT; res.file_format = "PNG"; res.save()
    for nm in ("room", "box"):
        os.remove(OUT[:-4] + "_" + nm + ".png")
    print("WROTE", OUT, flush=True)
else:
    shot({}, OUT)
