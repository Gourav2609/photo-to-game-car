"""Plain pictures that show a car model is real 3D geometry: one grey material, the mesh's own lines, and views from
sides no photo was taken from. For build logs and for checking shape without paint in the way.

  Blender -b --python-exit-code 1 -P kit/match/proof_views.py -- <car.glb> <camera.json> <out_dir>

Writes <out_dir>/<state>_<view>.png. Settings (environment):
  STATES=grey,wire      grey = one matte grey material; wire = grey with the mesh's edges drawn; own = the file's own
                        materials, untouched
  VIEWS=photo,rear,side,top,front   photo = the solved photo camera; the others circle the car at CIRCLE_D metres
  WIDTH=2048 HEIGHT=1584 (photo view; the others are 16:9 at WIDTH)  SAMPLES=48
  WIRE_PX=0.7           line width of the mesh's edges, pixels
  ZOOM="x0,x1,y0,y1"    also render this part of the photo view (fractions of the frame, y from the bottom) filling
                        the picture, as <state>_zoom.png: on a dense mesh the edges only read close up
  GREY=0.3 WIRE_BASE=0.55 WORLD=1.0 BOX=250 CIRCLE_D=9 LENS=70
The pictures have a clear background (the floor shows only the car's shadow): lay them over white or any colour.
"""
import json, math, os, sys
import bpy
from mathutils import Matrix, Vector

CAR, CAM, OUT = sys.argv[sys.argv.index("--") + 1:][:3]
E = lambda k, d: float(os.environ.get(k, d))
STATES = os.environ.get("STATES", "grey,wire").split(",")
VIEWS = [v for v in os.environ.get("VIEWS", "photo,rear,side,top,front").split(",") if v]
W, H = int(E("WIDTH", 2048)), int(E("HEIGHT", 1584))
os.makedirs(OUT, exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
bpy.ops.import_scene.gltf(filepath=CAR)
meshes = [o for o in sc.objects if o.type == "MESH"]
pts = [o.matrix_world @ v.co for o in meshes for v in list(o.data.vertices)[::25]]
lo = Vector([min(p[i] for p in pts) for i in range(3)]); hi = Vector([max(p[i] for p in pts) for i in range(3)])
C = (lo + hi) / 2
print("faces:", sum(len(o.data.polygons) for o in meshes), "objects:", len(meshes), flush=True)
own = {o: [s.material for s in o.material_slots] for o in meshes}


def plain(wire):
    m = bpy.data.materials.new("wire" if wire else "grey"); m.use_nodes = True
    nt = m.node_tree; b = nt.nodes["Principled BSDF"]; g = E("WIRE_BASE", 0.55) if wire else E("GREY", 0.3)
    b.inputs["Base Color"].default_value = (g, g, g, 1); b.inputs["Roughness"].default_value = 0.6
    if wire:
        wn = nt.nodes.new("ShaderNodeWireframe"); wn.use_pixel_size = True; wn.inputs["Size"].default_value = E("WIRE_PX", 0.7)
        mx = nt.nodes.new("ShaderNodeMixRGB"); mx.inputs[1].default_value = (g, g, g, 1); mx.inputs[2].default_value = (0.02, 0.03, 0.05, 1)
        nt.links.new(wn.outputs["Fac"], mx.inputs["Fac"]); nt.links.new(mx.outputs["Color"], b.inputs["Base Color"])
    return m


MATS = {"grey": plain(False), "wire": plain(True)}

fl = bpy.data.meshes.new("floor")
fl.from_pydata([(-80, -80, 0), (80, -80, 0), (80, 80, 0), (-80, 80, 0)], [], [(0, 1, 2, 3)])
fo = bpy.data.objects.new("floor", fl); sc.collection.objects.link(fo); fo.is_shadow_catcher = True
fm = bpy.data.materials.new("floor"); fm.use_nodes = True; fl.materials.append(fm)
fm.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.8, 0.8, 0.8, 1)
fm.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.7
wd = bpy.data.worlds.new("w"); sc.world = wd; wd.use_nodes = True
wd.node_tree.nodes["Background"].inputs["Color"].default_value = (1, 1, 1, 1)
wd.node_tree.nodes["Background"].inputs["Strength"].default_value = E("WORLD", 1.0)
Lt = bpy.data.lights.new("box", "AREA"); Lt.shape = "RECTANGLE"; Lt.size, Lt.size_y = 5, 4; Lt.energy = E("BOX", 250)
box = bpy.data.objects.new("box", Lt); sc.collection.objects.link(box)

cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam")); sc.collection.objects.link(cam); sc.camera = cam
cam.data.clip_end = 1000
c = json.load(open(CAM))
M0 = Matrix(c["rotation_matrix"]).to_4x4(); M0.translation = Vector(c["location"])
D = E("CIRCLE_D", 9)
# where the other cameras stand, from the car's middle: (toward the car's left, toward the tail, up), in units of D
AROUND = {"rear": (-0.62, 0.72, 0.28), "side": (1.0, 0.0, 0.12), "top": (0.35, -0.55, 0.78), "front": (0.0, -1.0, 0.1),
          "rear_left": (0.62, 0.72, 0.28), "front_right": (-0.62, -0.72, 0.2)}

sc.render.engine = "CYCLES"; sc.cycles.device = "CPU"; sc.cycles.samples = int(E("SAMPLES", 48)); sc.cycles.use_denoising = True
sc.view_settings.view_transform = "Standard"
sc.render.image_settings.file_format = "PNG"; sc.render.image_settings.color_mode = "RGBA"
sc.render.film_transparent = True              # the floor only catches the shadow: lay the picture over any backdrop


def aim(view):
    if view == "photo":
        cam.data.sensor_fit = "HORIZONTAL"; cam.data.sensor_width = c.get("sensor_width_mm", 36); cam.data.lens = c["lens_mm"]
        cam.matrix_world = M0
        sc.render.resolution_x, sc.render.resolution_y = W, H
        to_cam = (Vector(c["location"]) - C).normalized()
    else:
        d = Vector(AROUND[view]).normalized()
        at = C + d * D
        cam.data.sensor_fit = "HORIZONTAL"; cam.data.sensor_width = 36; cam.data.lens = E("LENS", 70)
        cam.location = at
        cam.rotation_euler = (C - at).to_track_quat("-Z", "Y").to_euler()
        sc.render.resolution_x, sc.render.resolution_y = W, int(W * 9 / 16)
        to_cam = d
    # one soft light above the car, a little toward the camera: gives the shape its shading
    box.location = C + Vector((to_cam.x * 2.0, to_cam.y * 2.0, 5.0)); box.rotation_euler = (0, 0, 0)


for st in STATES:
    for o in meshes:
        o.data.materials.clear()
        for m in (own[o] if st == "own" else [MATS[st]]):
            o.data.materials.append(m)
        if st != "own":
            for p in o.data.polygons:
                p.material_index = 0
    for view in VIEWS:
        aim(view)
        sc.render.filepath = os.path.join(OUT, f"{st}_{view}.png")
        bpy.ops.render.render(write_still=True); print("WROTE", sc.render.filepath, flush=True)
    if os.environ.get("ZOOM"):                     # a longer lens, shifted onto the part: same size picture, no extra memory
        x0, x1, y0, y1 = [float(t) for t in os.environ["ZOOM"].split(",")]
        aim("photo")
        k = 1 / max(x1 - x0, y1 - y0)
        cam.data.lens = c["lens_mm"] * k
        cam.data.shift_x = ((x0 + x1) / 2 - 0.5) * k; cam.data.shift_y = ((y0 + y1) / 2 - 0.5) * k * H / W
        sc.render.filepath = os.path.join(OUT, f"{st}_zoom.png")
        bpy.ops.render.render(write_still=True); print("WROTE", sc.render.filepath, flush=True)
        cam.data.shift_x = cam.data.shift_y = 0
