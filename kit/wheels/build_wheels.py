"""Build a set of four F1-style wheels by code (tyre, rim lip, carbon cover, retaining ring, nut) as glb files:
a game set (about 3,700 triangles a wheel) and a detailed set for renders (about 40,000 a wheel).

  python3 -I kit/wheels/make_sidewall_tex.py <tex dir>
  python3 -I kit/wheels/make_wear_tex.py <tex dir> <tex dir>/tyre_side_*.png
  Blender -b -P kit/wheels/build_wheels.py -- <tex dir> <out.glb>

Writes <out.glb> (game set) and <out>_hero.glb (detailed set). Nodes wheel_FL, wheel_FR, wheel_RL, wheel_RR,
each with its pivot at the wheel centre, in the game convention (metres; in Blender nose -Y, left +X, up +Z).
The right-hand wheels are turned 180 degrees so the cover and lettering face out on both sides.

Settings (environment):
  RADIUS=0.358 RIM_IN=18 WIDTH_F=0.305 WIDTH_R=0.405   size (see wheelkit.py); use the same for the textures
  COMPOUND=soft          picks tyre_side_<compound>_used.png (or tyre_side_<compound>.png) from <tex dir>
  SIDEWALL=<png>         use this sidewall picture instead
  GAME_SEG=40 GAME_DENS=2     game set detail: segments round the wheel, points per step of the tyre's side curve
                              (40/2 = 3,724 triangles a wheel, 32/2 = 3,004; python3 kit/wheels/wheelkit.py lists more)
  HERO=1 HERO_SEG=160 HERO_DENS=7
  GAME_TEX=2048          largest picture side in the game set (bigger pictures are scaled down for it)
  WEBP=1                 store pictures as WebP (scripts/glb_webp.py, run with $PYTHON, default python3; needs Pillow)
  WHEELBASE=3.6 TRACK=1.6     only where the set stands in the file; swap_wheels.py moves the wheels onto a car
  PROOF=<dir>            render check pictures of both sets
"""
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "scripts"))
import bpy
from mathutils import Vector
import wheelkit as wk

a = sys.argv[sys.argv.index("--") + 1:]
TEX, DST = Path(a[0]), Path(a[1])
env = os.environ.get
spec = wk.Spec()
COMPOUND = env("COMPOUND", "soft")
GAME = (int(env("GAME_SEG", 40)), int(env("GAME_DENS", 2)))
HERO = (int(env("HERO_SEG", 160)), int(env("HERO_DENS", 7))) if env("HERO", "1") == "1" else None
GAME_TEX = int(env("GAME_TEX", 2048))
WHEELBASE, TRACK = float(env("WHEELBASE", 3.6)), float(env("TRACK", 1.6))
PROOF = env("PROOF")
KEYS = ("FL", "FR", "RL", "RR")


def need(name):
    p = TEX / name
    if not p.exists():
        raise SystemExit(f"missing {p}: run make_sidewall_tex.py and make_wear_tex.py into {TEX} first")
    return p


SIDEWALL = Path(env("SIDEWALL")) if env("SIDEWALL") else next(
    (TEX / n for n in (f"tyre_side_{COMPOUND}_used.png", f"tyre_side_{COMPOUND}.png") if (TEX / n).exists()), None)
if SIDEWALL is None or not SIDEWALL.exists():
    raise SystemExit(f"no sidewall picture for compound '{COMPOUND}' in {TEX} (or SIDEWALL={env('SIDEWALL')})")

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
tex_nodes = []                                        # (node, full-size picture) so the game set can use smaller ones


def material(name, rgb, rough, metal=0.0):
    m = bpy.data.materials.new(name); m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*rgb, 1); b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    return m


def texture(m, png, socket):
    nt = m.node_tree; b = nt.nodes["Principled BSDF"]
    t = nt.nodes.new("ShaderNodeTexImage"); t.image = bpy.data.images.load(str(png))
    if socket != "Base Color":
        t.image.colorspace_settings.name = "Non-Color"
    if socket == "Base Color":
        nt.links.new(t.outputs["Color"], b.inputs["Base Color"])
    elif socket == "Roughness":                   # glTF reads roughness from the green channel
        sep = nt.nodes.new("ShaderNodeSeparateColor"); nt.links.new(t.outputs["Color"], sep.inputs["Color"])
        nt.links.new(sep.outputs["Green"], b.inputs["Roughness"])
    elif socket == "Normal":
        nm = nt.nodes.new("ShaderNodeNormalMap"); nt.links.new(t.outputs["Color"], nm.inputs["Color"])
        nt.links.new(nm.outputs["Normal"], b.inputs["Normal"])
    tex_nodes.append((t, t.image))


# same order as wheelkit.MATERIALS; "tyre" is kept out of the names: some games tint materials by name
mats = {
    "rubber_sidewall": material("rubber_sidewall", (0.012, 0.012, 0.012), 0.6),
    "rubber_tread": material("rubber_tread", (0.01, 0.01, 0.01), 0.7),
    "wheel_lip": material("wheel_lip", (0.006, 0.006, 0.006), 0.18, 0.85),          # glossy black magnesium
    "wheel_cover_carbon": material("wheel_cover_carbon", (0.02, 0.02, 0.02), 0.38),
    "wheel_retainer": material("wheel_retainer", (0.036, 0.058, 0.10), 0.32, 0.85),
    "wheel_nut": material("wheel_nut", (0.10, 0.084, 0.06), 0.28, 0.92),            # gunmetal-bronze
    "wheel_bore": material("wheel_bore", (0.004, 0.004, 0.004), 0.6),
}
assert tuple(mats) == wk.MATERIALS
texture(mats["rubber_sidewall"], SIDEWALL, "Base Color")
texture(mats["rubber_tread"], need("tyre_tread_used.png"), "Base Color")
texture(mats["rubber_tread"], need("tyre_tread_rough.png"), "Roughness")
texture(mats["rubber_tread"], need("tyre_tread_normal.png"), "Normal")
texture(mats["wheel_cover_carbon"], need("wheel_cover.png"), "Base Color")
texture(mats["wheel_cover_carbon"], need("wheel_cover_normal.png"), "Normal")
texture(mats["wheel_retainer"], need("retainer.png"), "Base Color")


def use_pictures(limit, tmp):
    """limit=None: full-size pictures; else copies no bigger than limit, saved in tmp (saved files export as is)."""
    for node, full in tex_nodes:
        w, h = full.size
        if limit is None or max(w, h) <= limit:
            node.image = full; continue
        name = Path(full.filepath).stem + f"_{limit}.png"
        small = bpy.data.images.get(name)
        if small is None:
            small = bpy.data.images.load(bpy.path.abspath(full.filepath), check_existing=False)
            small.name = name
            small.colorspace_settings.name = full.colorspace_settings.name
            k = limit / max(w, h)
            small.scale(max(1, round(w * k)), max(1, round(h * k)))
            small.filepath_raw = str(Path(tmp) / name); small.file_format = "PNG"; small.save()
        node.image = small


def build(name, width, seg, dens):
    g = wk.wheel_mesh(spec, width, seg, dens)
    me = bpy.data.meshes.new(name)
    me.from_pydata(g.verts, [], g.faces)
    for m in mats.values():
        me.materials.append(m)
    for p, mi, flat in zip(me.polygons, g.mats, g.flat):
        p.material_index = mi; p.use_smooth = not flat
    ob = bpy.data.objects.new(name, me); sc.collection.objects.link(ob)
    bpy.context.view_layer.objects.active = ob
    bpy.ops.object.select_all(action="DESELECT"); ob.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.normals_make_consistent(inside=False); bpy.ops.object.mode_set(mode="OBJECT")
    layer = me.uv_layers.new(name="UVMap")
    for p in me.polygons:                             # after the winding fix, so each corner keeps its own UV
        c = tuple(p.center)
        for li in p.loop_indices:
            layer.data[li].uv = wk.uv(spec, width, tuple(me.vertices[me.loops[li].vertex_index].co), c,
                                      p.material_index)
    return ob


def make_set(prefix, seg, dens):
    made = {}
    for k in KEYS:
        w = build(f"{prefix}{k}", spec.width[k[0]], seg, dens)
        if k.endswith("R"):
            w.rotation_euler.z = math.pi
        w.location = ((TRACK / 2 if k.endswith("L") else -TRACK / 2),
                      (-WHEELBASE / 2 if k[0] == "F" else WHEELBASE / 2), spec.R)
        made[k] = w
    return made


def remove(objs):
    for o in objs:
        me = o.data; bpy.data.objects.remove(o); bpy.data.meshes.remove(me)


def export(objs, dst):
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    raw = dst.with_suffix(".raw.glb") if env("WEBP", "1") == "1" else dst
    bpy.ops.export_scene.gltf(filepath=str(raw), export_format="GLB", export_yup=True, use_selection=True,
                              export_image_format="AUTO")
    if raw != dst:
        subprocess.run([env("PYTHON", "python3"), "-I", str(REPO / "scripts" / "glb_webp.py"), str(raw), str(dst),
                        "82"], check=True)
        raw.unlink()
    tri = sum(len(p.vertices) - 2 for p in objs[0].data.polygons)
    print("WROTE", dst, round(dst.stat().st_size / 1e6, 2), "MB,", tri, "triangles per wheel", flush=True)


DST.parent.mkdir(parents=True, exist_ok=True)
outs = [(DST, GAME, GAME_TEX)]
if HERO:
    outs.append((DST.with_name(DST.stem + "_hero.glb"), HERO, None))
with tempfile.TemporaryDirectory() as tmp:
    for dst, (seg, dens), limit in outs:
        use_pictures(limit, tmp)
        made = make_set("wheel_", seg, dens)
        export(list(made.values()), dst)
        remove(made.values())
    use_pictures(None, tmp)

    if PROOF:                                         # game set in place, a detailed front wheel beside it
        Path(PROOF).mkdir(parents=True, exist_ok=True)
        import carparts as cp
        game = make_set("game_", *GAME)
        if HERO:
            hero = build("hero_FL", spec.width["F"], *HERO)
            hero.location = (TRACK / 2 + 1.2, -WHEELBASE / 2, spec.R)
        shot = cp.proof_scene(sc, PROOF)
        fl = Vector((TRACK / 2, -WHEELBASE / 2, spec.R))
        shot("set", (TRACK / 2 + 3.0, -WHEELBASE / 2 - 2.6, 1.3), (0, -0.6, 0.3), 40)
        shot("game_close", fl + Vector((1.2, -0.75, 0.25)), fl, 50)
        if HERO:
            shot("hero_close", hero.location + Vector((1.2, -0.75, 0.25)), hero.location, 50)
