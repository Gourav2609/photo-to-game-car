"""Zebra test of a car surface: a mirror-grey car in a room of black and white stripes, seen from a solved photo
camera. Smooth panels show unbroken, evenly bending stripes; lumps show as wobbles and breaks. Use it to judge a
surface before lighting or paint.

  Blender -b --python-exit-code 1 -P kit/shape/zebra.py -- <model.glb> <camera.json> <out.png>

Settings (environment):
  NAMES=body   only objects whose name starts with this (comma list allowed); "all" = everything
  BANDS=36     stripes around the room   WIDTH=1024 HEIGHT=576 SAMPLES=16
  CROP=x0,y0,x1,y1  render only this part of the frame (fractions, from the top left), e.g. to zoom on panels
"""
import json, os, sys
import bpy
from mathutils import Matrix, Vector

SRC, CAM, OUT = sys.argv[sys.argv.index("--") + 1:][:3]
E = lambda k, d: float(os.environ.get(k, d))
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=SRC)
sc = bpy.context.scene
names = os.environ.get("NAMES", "body")
for o in list(sc.objects):
    if o.type == "MESH" and names != "all" and not any(o.name.startswith(n) for n in names.split(",")):
        bpy.data.objects.remove(o, do_unlink=True)
m = bpy.data.materials.new("mirror"); m.use_nodes = True
b = m.node_tree.nodes["Principled BSDF"]; b.inputs["Base Color"].default_value = (0.6, 0.6, 0.6, 1)
b.inputs["Metallic"].default_value = 1.0; b.inputs["Roughness"].default_value = 0.02
for o in sc.objects:
    if o.type == "MESH":
        o.data.materials.clear(); o.data.materials.append(m)
wd = bpy.data.worlds.new("w"); sc.world = wd; wd.use_nodes = True; nt = wd.node_tree
tc = nt.nodes.new("ShaderNodeTexCoord"); sep = nt.nodes.new("ShaderNodeSeparateXYZ")
mul = nt.nodes.new("ShaderNodeMath"); mul.operation = "MULTIPLY"; mul.inputs[1].default_value = E("BANDS", 36)
sin = nt.nodes.new("ShaderNodeMath"); sin.operation = "SINE"
gt = nt.nodes.new("ShaderNodeMath"); gt.operation = "GREATER_THAN"; gt.inputs[1].default_value = 0.0
nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"]); nt.links.new(sep.outputs["Z"], mul.inputs[0])
nt.links.new(mul.outputs[0], sin.inputs[0]); nt.links.new(sin.outputs[0], gt.inputs[0])
nt.links.new(gt.outputs[0], nt.nodes["Background"].inputs["Color"])
c = json.load(open(CAM))
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam")); sc.collection.objects.link(cam); sc.camera = cam
cam.data.sensor_fit = "HORIZONTAL"; cam.data.sensor_width = c.get("sensor_width_mm", 36); cam.data.lens = c["lens_mm"]
M = Matrix(c["rotation_matrix"]).to_4x4(); M.translation = Vector(c["location"]); cam.matrix_world = M
sc.render.engine = "CYCLES"; sc.cycles.device = "CPU"; sc.cycles.samples = int(E("SAMPLES", 16)); sc.cycles.use_denoising = True
sc.render.resolution_x, sc.render.resolution_y = int(E("WIDTH", 1024)), int(E("HEIGHT", 576))
sc.view_settings.view_transform = "Standard"
if os.environ.get("CROP"):
    x0, y0, x1, y1 = (float(v) for v in os.environ["CROP"].split(","))
    sc.render.use_border = True; sc.render.use_crop_to_border = True
    sc.render.border_min_x, sc.render.border_max_x = x0, x1
    sc.render.border_min_y, sc.render.border_max_y = 1 - y1, 1 - y0
sc.render.filepath = OUT
bpy.ops.render.render(write_still=True)
print("WROTE", OUT, flush=True)
