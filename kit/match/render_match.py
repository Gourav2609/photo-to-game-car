"""Render the 3D car from the photo's solved camera, in a plain neutral studio: a mid-grey floor, an even grey
surround and two soft lights. Nothing from the photo is put behind or onto the car, so the picture shows only
what the 3D car itself looks like from where the photo was taken.

  Blender -b -P render_match.py -- <car.glb> <camera.json> <out render.png>

Writes <out> (the car), <out>_mask.png (the car alone, white on black, from the same camera: compare.py uses it
as "our" outline) and <out>.json (the settings used).

Settings (environment):
  WIDTH=<px>       picture width (default: the photo's width, at most 1600); the height follows the photo's shape
  SAMPLES=64       Cycles samples (denoised)
  DEVICE=CPU       CPU or GPU. On a Mac with little memory the processor is the safe choice: Cycles on the
                   graphics card has needed several times more memory for the same car
  ENGINE=CYCLES    or EEVEE (faster, less exact light)
  VIEW=AgX         colour transform: AgX (photo-like, Blender's default) or Standard
  EXPOSURE=0       brighter (+1 = twice as bright) or darker (-1)
  FLOOR=1          0 = no floor (the car floats in the grey surround)
  KEY=1  TOP=1     strength of the side key light and the overhead light (1 = as set here)

The lights are placed from the car's size and the camera, so every photo gets the same kind of studio: one big
soft light overhead, one soft key light 35 degrees round from the camera and raised 35 degrees, grey all round.
That makes renders of different rounds comparable; it does not try to copy the photo's lighting.

Run it under scripts/guard.sh to stop it if it takes too much memory, e.g.
  sh scripts/guard.sh 10 out/render.log /Applications/Blender.app/Contents/MacOS/Blender -b -P \\
     kit/match/render_match.py -- car.glb out/camera.json out/render.png
"""
import json
import math
import os
import sys

import bpy
from mathutils import Matrix, Vector

a = sys.argv[sys.argv.index("--") + 1:]
CAR, CAM, OUT = a[0], a[1], a[2]
cj = json.load(open(CAM))
W0, H0 = cj["image"]["width"], cj["image"]["height"]
WIDTH = int(os.environ.get("WIDTH", min(W0, 1600)))
HEIGHT = round(H0 * WIDTH / W0)
SAMPLES = int(os.environ.get("SAMPLES", 64))
DEVICE = os.environ.get("DEVICE", "CPU")
ENGINE = os.environ.get("ENGINE", "CYCLES").upper()
VIEW = os.environ.get("VIEW", "AgX")
EXPOSURE = float(os.environ.get("EXPOSURE", 0))
FLOOR = os.environ.get("FLOOR", "1") == "1"
KEY_K = float(os.environ.get("KEY", 1))
TOP_K = float(os.environ.get("TOP", 1))
base = os.path.splitext(OUT)[0]
os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
before = set(bpy.data.objects)
bpy.ops.import_scene.gltf(filepath=CAR)
meshes = [o for o in bpy.data.objects if o not in before and o.type == "MESH"]
bpy.context.view_layer.update()
corners = [o.matrix_world @ Vector(c) for o in meshes for c in o.bound_box]
lo = Vector([min(p[i] for p in corners) for i in range(3)])
hi = Vector([max(p[i] for p in corners) for i in range(3)])
centre = (lo + hi) / 2
size = hi - lo
length = max(size.x, size.y)


def node_tree(idblock):
    """The block's node tree, switched on if needed (Blender 5 always has one; older versions need use_nodes)."""
    if getattr(idblock, "node_tree", None) is None:
        try:
            idblock.use_nodes = True
        except AttributeError:
            pass
    return idblock.node_tree


def principled(mat):
    nt = node_tree(mat)
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None:
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        out = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"), None) or nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(bsdf.outputs[0], out.inputs["Surface"])
    return bsdf


# ---- camera, exactly as solved: lens on a 36 mm wide sensor, centred
cam = bpy.data.objects.new("match_cam", bpy.data.cameras.new("match_cam"))
sc.collection.objects.link(cam)
sc.camera = cam
cam.data.sensor_fit = "HORIZONTAL"
cam.data.sensor_width = cj.get("sensor_width_mm", 36)
cam.data.lens = cj["lens_mm"]
M = Matrix(cj["rotation_matrix"]).to_4x4()
M.translation = Vector(cj["location"])
cam.matrix_world = M
dist = (Vector(cj["location"]) - centre).length
cam.data.clip_start = 0.05
cam.data.clip_end = dist * 10 + 200

# ---- studio: grey floor, grey surround, overhead light, key light
world = bpy.data.worlds.new("match_world")
sc.world = world
wnt = node_tree(world)
bg = next((n for n in wnt.nodes if n.type == "BACKGROUND"), None)
if bg is None:
    bg = wnt.nodes.new("ShaderNodeBackground")
    wout = next((n for n in wnt.nodes if n.type == "OUTPUT_WORLD"), None) or wnt.nodes.new("ShaderNodeOutputWorld")
    wnt.links.new(bg.outputs[0], wout.inputs["Surface"])
bg.inputs["Color"].default_value = (0.5, 0.5, 0.5, 1)
bg.inputs["Strength"].default_value = 0.5

floor = None
if FLOOR:
    bpy.ops.mesh.primitive_plane_add(size=max(400.0, dist * 20), location=(centre.x, centre.y, lo.z))
    floor = bpy.context.active_object
    floor.name = "match_floor"
    fm = bpy.data.materials.new("match_floor")
    b = principled(fm)
    b.inputs["Base Color"].default_value = (0.18, 0.18, 0.18, 1)
    b.inputs["Roughness"].default_value = 0.55
    floor.data.materials.append(fm)


def area_light(name, loc, aim, size_x, size_y, watts):
    ld = bpy.data.lights.new(name, "AREA")
    ld.shape = "RECTANGLE"
    ld.size, ld.size_y = size_x, size_y
    ld.energy = watts
    o = bpy.data.objects.new(name, ld)
    sc.collection.objects.link(o)
    o.location = loc
    o.rotation_euler = (aim - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    o.visible_camera = False
    return o


k = (length / 5.5) ** 2                                  # light power grows with the area to cover
area_light("match_top", centre + Vector((0, 0, size.z + 3.5)), centre, length * 1.4, length * 0.8, 1500 * k * TOP_K)
to_cam = Vector(cj["location"]) - centre
heading = math.atan2(to_cam.y, to_cam.x) + math.radians(35)
r = max(6.0, 1.3 * length)
key_loc = centre + Vector((math.cos(heading) * math.cos(math.radians(35)) * r,
                           math.sin(heading) * math.cos(math.radians(35)) * r,
                           math.sin(math.radians(35)) * r))
area_light("match_key", key_loc, centre, 3.0, 3.0, 900 * k * KEY_K)

# ---- colour render
if ENGINE == "EEVEE":
    for e in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
        try:
            sc.render.engine = e
            break
        except TypeError:
            continue
else:
    sc.render.engine = "CYCLES"
    sc.cycles.device = DEVICE
    sc.cycles.samples = SAMPLES
    sc.cycles.use_denoising = True
sc.render.resolution_x, sc.render.resolution_y = WIDTH, HEIGHT
sc.render.resolution_percentage = 100
sc.render.film_transparent = False
sc.view_settings.view_transform = VIEW
sc.view_settings.look = "None"
sc.view_settings.exposure = EXPOSURE
sc.render.image_settings.file_format = "PNG"
sc.render.image_settings.color_mode = "RGB"
sc.render.image_settings.color_depth = "8"
sc.render.filepath = os.path.abspath(OUT)
bpy.ops.render.render(write_still=True)
print("RENDER", OUT, flush=True)

# ---- the car's outline from the same camera: flat white car, black everywhere else
if floor:
    floor.hide_render = True
sc.render.engine = "BLENDER_WORKBENCH"
sc.display.shading.light = "FLAT"
sc.display.shading.color_type = "SINGLE"
sc.display.shading.single_color = (1, 1, 1)
world.color = (0, 0, 0)
sc.view_settings.view_transform = "Standard"
sc.view_settings.exposure = 0
sc.render.image_settings.color_mode = "BW"
sc.render.filepath = os.path.abspath(base + "_mask.png")
bpy.ops.render.render(write_still=True)
print("MASK", base + "_mask.png", flush=True)

with open(base + ".json", "w") as f:
    json.dump({"car": CAR, "camera": CAM, "width": WIDTH, "height": HEIGHT, "engine": ENGINE, "samples": SAMPLES,
               "device": DEVICE, "view": VIEW, "exposure": EXPOSURE, "floor": FLOOR, "key": KEY_K, "top": TOP_K,
               "blender": bpy.app.version_string}, f, indent=1)
