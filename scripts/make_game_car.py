"""Turn a Tripo parts car into a light game car: body + four wheels with their own pivots, cut to a triangle
budget, with colour and normal pictures baked from the full-detail model.

  Blender -b --python-exit-code 1 -P scripts/make_game_car.py -- <parts.glb> <out.glb> [textured twin.glb]

<parts.glb>  the model from Tripo's "Generate in Parts" (shape only: Tripo turns textures off in parts mode).
<twin.glb>   optional: the same model after Tripo's texture step. Colours are baked from it. Without it, only
             the shape detail (normal map) is baked and the body is plain grey.

Settings (environment):
  WHEELBASE=3.6   metres between the axles; the car is scaled to it
  BODY_TRIS=24000 WHEEL_TRIS=2400   triangle budget
  BODY_TEX=4096 WHEEL_TEX=512       picture sizes
  TYRE_COLOUR=0.025   tyre colour (0 = black, 1 = white) baked over Tripo's; "keep" leaves Tripo's colour
  TURN=<deg>      force a turn about the vertical axis if the car is found sideways
  PROOF=<dir>     render check pictures (rest, front wheels steered, top view)
  WEBP=0          keep PNG pictures inside the glb (default: WebP, much smaller)
Writes <out.glb> and <out>.json (triangles, size, wheel centres and radii).
"""
import json, math, os, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bpy
from mathutils import Vector
import carparts as cp

a = sys.argv[sys.argv.index("--") + 1:]
SRC, DST = a[0], Path(a[1])
TWIN = a[2] if len(a) > 2 else None
WHEELBASE = float(os.environ.get("WHEELBASE", 3.6))
BUDGET = {"body": int(os.environ.get("BODY_TRIS", 24000)), "wheel": int(os.environ.get("WHEEL_TRIS", 2400))}
TEX = {"body": int(os.environ.get("BODY_TEX", 4096)), "wheel": int(os.environ.get("WHEEL_TEX", 512))}
TURN = float(os.environ["TURN"]) if "TURN" in os.environ else None
PROOF = os.environ.get("PROOF")

car = cp.prepare(SRC, WHEELBASE, TURN)
sc = bpy.context.scene
parts, groups, used, centres = car["parts"], car["groups"], car["used"], car["centres"]
print("wheels found:", {k: len(v) for k, v in groups.items()}, "parts:", len(parts),
      "triangles:", sum(cp.tris(o) for o in parts), flush=True)

# ---- the full-detail source to bake from: the textured twin (moved exactly like the parts), or a copy of the parts
if TWIN:
    hi = cp.import_flat(TWIN)
    for m in car["transforms"]:
        for o in hi:
            o.data.transform(m)
    # Tripo often colours tyres mid grey. The twin lists the same parts in the same order, so its tyre parts
    # can be found by position in the list and given rubber black before baking.
    if os.environ.get("TYRE_COLOUR", "0.025") != "keep" and len(hi) == len(parts):
        grey = float(os.environ.get("TYRE_COLOUR", "0.025"))
        for k, t in car["tyres"].items():
            twin = hi[parts.index(t)]
            if cp.tris(twin) != cp.tris(t):
                print("tyre", k, "does not line up with the twin; colour left as Tripo made it", flush=True)
                continue
            m = bpy.data.materials.new(f"rubber_{k}"); m.use_nodes = True
            m.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (grey, grey, grey, 1)
            twin.data.materials.clear(); twin.data.materials.append(m)
        print("tyres set to rubber black", flush=True)
else:
    hi = []
    for o in parts:
        c = o.copy(); c.data = o.data.copy(); sc.collection.objects.link(c); hi.append(c)
print("bake source:", "textured twin" if TWIN else "parts copy (shape only)", len(hi), "meshes", flush=True)


def decimate(objs, budget):
    total = sum(cp.tris(o) for o in objs)
    big = [o for o in objs if cp.tris(o) > 400]
    small = total - sum(cp.tris(o) for o in big)
    ratio = max(0.001, (budget - small) / max(1, total - small))
    for o in big:
        m = o.modifiers.new("dec", "DECIMATE"); m.ratio = ratio; m.use_collapse_triangulate = True
        bpy.context.view_layer.objects.active = o
        bpy.ops.object.modifier_apply(modifier="dec")


rest = [o for o in parts if o not in used]
decimate(rest, BUDGET["body"])
low = {"body": cp.join(rest, "body")}
for k, objs in groups.items():
    decimate(objs, BUDGET["wheel"])
    low[f"wheel_{k}"] = cp.join(objs, f"wheel_{k}", centres[k])

# ---- picture layout and bake targets
sc.render.engine = "CYCLES"; sc.cycles.device = "CPU"
bake = sc.render.bake
bake.use_selected_to_active = True
bake.cage_extrusion = 0.02
bake.max_ray_distance = 0.06
bake.margin = 4
imgs = {}
for name, o in low.items():
    o.data.materials.clear()
    for p in o.data.polygons:
        p.use_smooth = True
    bpy.ops.object.select_all(action="DESELECT"); o.select_set(True); bpy.context.view_layer.objects.active = o
    bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.select_all(action="SELECT")
    heavy = len(o.data.polygons) > 60000              # careful packing of big meshes needs 12-17 GB
    bpy.ops.uv.smart_project(angle_limit=math.radians(66), island_margin=0.0008 if heavy else 0.0)
    if not heavy:
        bpy.ops.uv.average_islands_scale()             # every piece gets the same pixels per metre
        bpy.ops.uv.pack_islands(rotate=True, margin=0.0015, shape_method="CONCAVE")
    bpy.ops.object.mode_set(mode="OBJECT")
    size = TEX["body"] if name == "body" else TEX["wheel"]
    col = bpy.data.images.new(f"{name}_color", size, size)
    nrm = bpy.data.images.new(f"{name}_normal", size, size, is_data=True)
    nrm.colorspace_settings.name = "Non-Color"
    # "tyre" is left out of the wheel material name on purpose: some games tint materials by name
    m = bpy.data.materials.new("car_paint" if name == "body" else "wheel")
    m.use_nodes = True
    tc = m.node_tree.nodes.new("ShaderNodeTexImage"); tc.image = col
    tn = m.node_tree.nodes.new("ShaderNodeTexImage"); tn.image = nrm
    o.data.materials.append(m)
    imgs[name] = (col, nrm, tc, tn, m)


def run_bake(o, node, kind):
    bpy.ops.object.select_all(action="DESELECT")
    for h in hi:
        h.select_set(True)
    o.select_set(True)
    bpy.context.view_layer.objects.active = o
    o.active_material.node_tree.nodes.active = node   # Blender bakes into the ACTIVE picture node
    if kind == "NORMAL":
        sc.cycles.samples = 1
        bpy.ops.object.bake(type="NORMAL", normal_space="TANGENT")
    else:
        sc.cycles.samples = 4
        bpy.ops.object.bake(type="DIFFUSE", pass_filter={"COLOR"})


for name, o in low.items():
    col, nrm, tc, tn, m = imgs[name]
    run_bake(o, tn, "NORMAL")
    if TWIN:
        run_bake(o, tc, "DIFFUSE")
    else:
        col.generated_color = (0.5, 0.5, 0.52, 1) if name == "body" else (0.03, 0.03, 0.03, 1)
    print("baked", name, flush=True)

for name, o in low.items():
    col, nrm, tc, tn, m = imgs[name]
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    nm = nt.nodes.new("ShaderNodeNormalMap")
    nt.links.new(tc.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(tn.outputs["Color"], nm.inputs["Color"])
    nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    bsdf.inputs["Roughness"].default_value = 0.35 if name == "body" else 0.75

for h in hi:
    bpy.data.objects.remove(h)

# ---- export
DST.parent.mkdir(parents=True, exist_ok=True)
raw = DST.with_suffix(".raw.glb")
bpy.ops.object.select_all(action="DESELECT")
for o in low.values():
    o.select_set(True)
bpy.ops.export_scene.gltf(filepath=str(raw), export_format="GLB", export_yup=True, use_selection=True,
                          export_image_format="AUTO")
if os.environ.get("WEBP", "1") == "1":
    py = os.environ.get("PYTHON", "python3")
    subprocess.run([py, "-I", str(HERE / "glb_webp.py"), str(raw), str(DST), "82"], check=True)
    raw.unlink()
else:
    raw.replace(DST)

L, W, H = car["size"]
info = {
    "glb": str(DST), "size_mb": round(DST.stat().st_size / 1e6, 2), "source": SRC, "colours_from": TWIN,
    "triangles": {n: cp.tris(o) for n, o in low.items()},
    "triangles_total": sum(cp.tris(o) for o in low.values()),
    "source_triangles_note": "see the 'wheels found' line in the log for the source count",
    "length_m": round(L, 3), "width_m": round(W, 3), "height_m": round(H, 3), "wheelbase_m": WHEELBASE,
    "wheel_radius_m": {k: round(r, 3) for k, r in car["radius"].items()},
    # glTF axes (+Y up, nose toward +Z): x, y, z = Blender x, z, -y
    "wheel_centres_gltf": {k: [round(c.x, 3), round(c.z, 3), round(-c.y, 3)] for k, c in centres.items()},
    "nodes": sorted(low),
}
DST.with_suffix(".json").write_text(json.dumps(info, indent=2) + "\n")
print("INFO", json.dumps(info), flush=True)

# ---- check pictures: rest, front wheels steered 25 degrees and every wheel spun, top view
if PROOF:
    Path(PROOF).mkdir(parents=True, exist_ok=True)
    shot = cp.proof_scene(sc, PROOF)
    view = (L * 0.8, -L * 1.0, L * 0.45)
    shot("rest", view, (0, -0.3, 0.4))
    for k in ("FL", "FR"):
        low[f"wheel_{k}"].rotation_euler.z = math.radians(25)
    for k in cp.KEYS:
        low[f"wheel_{k}"].rotation_euler.x = math.radians(40)
    shot("steer", view, (0, -0.3, 0.4))
    shot("steer_top", (0, -0.3, L * 2.0), (0, -0.3, 0), 50)
