"""Showcase renders of a game car in a studio: garage light from a free Poly Haven HDRI (CC0), a big soft
overhead key, a warm side light, a cool rim light and a dark satin floor, with shallow focus.

  Blender -b --python-exit-code 1 -P scripts/studio_render.py -- <car.glb> <out dir>

Settings (environment):
  SHOTS=hero_front34,side,...  which stills (default: all; names below)
  SAMPLES=256 WIDTH=1920       quality and size (16:9)
  DEVICE=GPU                   render on the graphics card (Metal / CUDA / OptiX); default CPU
  TURNTABLE=150                also render a full turn around the car in this many frames (turn_0001.png ...)
  HDRI=<path.hdr>              use another light picture; by default autoshop_01 (4K, ~25 MB) is downloaded
                               once from Poly Haven into out/cache/
"""
import math, os, sys, urllib.request
from pathlib import Path
import bpy
from mathutils import Vector

a = sys.argv[sys.argv.index("--") + 1:]
CAR, OUT = a[0], Path(a[1])
SAMPLES = int(os.environ.get("SAMPLES", 256))
WIDTH = int(os.environ.get("WIDTH", 1920))
ONLY = set(os.environ["SHOTS"].split(",")) if os.environ.get("SHOTS") else None
TURN = int(os.environ.get("TURNTABLE", 0))
HDRI_URL = "https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/4k/autoshop_01_4k.hdr"

hdri = Path(os.environ["HDRI"]) if os.environ.get("HDRI") else Path("out/cache/autoshop_01_4k.hdr")
if not hdri.exists():
    hdri.parent.mkdir(parents=True, exist_ok=True)
    print("downloading", HDRI_URL, flush=True)
    urllib.request.urlretrieve(HDRI_URL, hdri)

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
bpy.ops.import_scene.gltf(filepath=CAR)
meshes = [o for o in sc.objects if o.type == "MESH"]
pts = [o.matrix_world @ Vector(c) for o in meshes for c in o.bound_box]
lo = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
k = (hi.y - lo.y) / 5.6          # shot positions below were set up on a 5.6 m car; scale them to this one

wd = bpy.data.worlds.new("w"); sc.world = wd; wd.use_nodes = True
nt = wd.node_tree
env = nt.nodes.new("ShaderNodeTexEnvironment"); env.image = bpy.data.images.load(str(hdri))
mp = nt.nodes.new("ShaderNodeMapping"); tc = nt.nodes.new("ShaderNodeTexCoord")
mp.inputs["Rotation"].default_value = (0, 0, math.radians(110))
nt.links.new(tc.outputs["Generated"], mp.inputs["Vector"]); nt.links.new(mp.outputs["Vector"], env.inputs["Vector"])
nt.links.new(env.outputs["Color"], nt.nodes["Background"].inputs["Color"])
nt.nodes["Background"].inputs["Strength"].default_value = 0.55

fl = bpy.data.meshes.new("floor")
fl.from_pydata([(-60, -60, 0), (60, -60, 0), (60, 60, 0), (-60, 60, 0)], [], [(0, 1, 2, 3)])
fo = bpy.data.objects.new("floor", fl); sc.collection.objects.link(fo)
fm = bpy.data.materials.new("floor"); fm.use_nodes = True
b = fm.node_tree.nodes["Principled BSDF"]
b.inputs["Base Color"].default_value = (0.018, 0.018, 0.02, 1); b.inputs["Roughness"].default_value = 0.55
fo.data.materials.append(fm)


def area(name, loc, target, size, energy, colour=(1, 1, 1)):
    L = bpy.data.lights.new(name, "AREA"); L.shape = "RECTANGLE"; L.size, L.size_y = size[0] * k, size[1] * k
    L.energy = energy * k * k; L.color = colour
    o = bpy.data.objects.new(name, L); sc.collection.objects.link(o)
    o.location = Vector(loc) * k; o.rotation_euler = (Vector(target) * k - o.location).to_track_quat("-Z", "Y").to_euler()


area("key", (0, -0.5, 4.2), (0, -0.3, 0), (6.5, 3.0), 1500)
area("side", (5.0, -2.0, 1.6), (0, -0.4, 0.4), (2.5, 1.5), 900, (1.0, 0.97, 0.93))
area("rim", (-4.5, 4.5, 2.2), (0, 0.5, 0.5), (3.0, 1.0), 1200, (0.9, 0.95, 1.0))

sc.render.engine = "CYCLES"; sc.cycles.samples = SAMPLES; sc.cycles.use_denoising = True
if os.environ.get("DEVICE", "CPU").upper() == "GPU":
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for backend in ("METAL", "OPTIX", "CUDA", "HIP", "ONEAPI"):
        try:
            prefs.compute_device_type = backend
            break
        except TypeError:
            continue
    prefs.get_devices()
    for d in prefs.devices:
        d.use = d.type != "CPU"
    sc.cycles.device = "GPU"
    print("rendering on", prefs.compute_device_type, flush=True)
else:
    sc.cycles.device = "CPU"
sc.render.resolution_x, sc.render.resolution_y = WIDTH, int(WIDTH * 9 / 16)
sc.view_settings.view_transform = "AgX"; sc.view_settings.look = "AgX - Medium High Contrast"
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam")); sc.collection.objects.link(cam); sc.camera = cam
cam.data.dof.use_dof = True; cam.data.dof.aperture_fstop = 5.6


def aim(loc, target, lens):
    cam.location = Vector(loc) * k
    t = Vector(target) * k
    cam.rotation_euler = (t - cam.location).to_track_quat("-Z", "Y").to_euler()
    cam.data.lens = lens
    cam.data.dof.focus_distance = (t - cam.location).length


SHOTS = {
    "hero_front34": ((4.6, -6.2, 1.05), (0.1, -0.5, 0.42), 60),
    "side": ((11.0, -0.2, 0.75), (0, -0.2, 0.45), 50),
    "rear34": ((-4.2, 5.8, 1.6), (0, 0.4, 0.5), 55),
    "front_low": ((0.9, -7.5, 0.35), (0, -1.0, 0.4), 70),
    "wheel_close": ((2.2, -3.3, 0.55), (0.82, -1.77, 0.36), 75),
    "top34": ((5.5, -5.0, 5.5), (0, 0, 0.3), 50),
}
OUT.mkdir(parents=True, exist_ok=True)
for name, (loc, target, lens) in SHOTS.items():
    if ONLY is not None and name not in ONLY:
        continue
    aim(loc, target, lens)
    sc.render.filepath = str(OUT / f"{name}.png")
    bpy.ops.render.render(write_still=True)
    print("SHOT", name, flush=True)

if TURN:
    r = math.hypot(4.6, 6.2)
    for i in range(TURN):
        ang = -math.atan2(6.2, 4.6) + 2 * math.pi * i / TURN
        aim((r * math.cos(ang), r * math.sin(ang), 1.05), (0, -0.2, 0.42), 55)
        sc.render.filepath = str(OUT / f"turn_{i + 1:04d}.png")
        bpy.ops.render.render(write_still=True)
    print("TURNTABLE", TURN, "frames", flush=True)
