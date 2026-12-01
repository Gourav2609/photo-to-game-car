"""Project decal pictures onto a game car's body, like slide projectors, and bake them into a decal layer on the
body's own picture layout. A projector only paints surfaces that face it and lie within its reach, so the far
side of the car is never stamped.

  blender -b -P kit/paint/decal_bake.py -- <car.glb> <decals.json> <picture dir> <out dir> [size]

  <car.glb>       a game car from scripts/make_game_car.py (a mesh named "body" with one picture layout)
  <decals.json>   the same settings file make_decals.py read (see decals.example.json)
  <picture dir>   where make_decals.py wrote the pictures (an entry's own "picture" path wins)
  [size]          layer size in pixels, default 4096; anything above 4096 is baked at 4096, because an 8K bake
                  took 10-13 GB. composite_decals.py enlarges the layer to the paint's size.

Writes <out dir>/decals_colour.png (decal colour already multiplied by its coverage, on black),
<out dir>/decals_alpha.png (coverage, 0 = no decal) and <out dir>/projectors.json (where each projector went).
The two pictures stay apart because a black decal on a black background could not be told from bare body.

Where decals go is set relative to the car's own bounding box, so one settings file fits any car:
  "place": one of PLACES below, and/or these fields, which override the place:
    "face"     side | top | front | back   which way the projector looks at the car
    "along"    0 = nose tip, 1 = tail       "height"  0 = lowest point, 1 = highest
    "across"   0 = centre line, 1 = the left edge (top/front/back faces only)
    "reach"    how deep the projector paints, as a share of the half-width (side), height (top) or length
    "sides"    both | left | right (side face); "both" on other faces mirrors a non-zero "across"
    "read_from" front | back (top face): which way up the picture is, i.e. where a reader stands
    "rotate_deg", "offset_m": [x, y, z] (car's left, toward the tail, up), "facing" (0.35: how square a surface
    must face the projector), "two_sided" (true for models whose surfaces face inward)
Sizes (width_m, height_m) are in metres: make_game_car.py scales every car to its wheelbase.

Blender frame of the game cars: nose -Y, car's left +X, up +Z, ground at z = 0.
"""
import bpy, json, sys
from pathlib import Path
import numpy as np
from mathutils import Matrix, Vector

# numbers measured on a 5.6 m F1 car (wheelbase 3.6 m) and turned into shares of its box
PLACES = {
    "nose_top":     {"face": "top",  "along": 0.12, "across": 0.0, "reach": 0.73, "read_from": "front"},
    "sidepod":      {"face": "side", "along": 0.58, "height": 0.33, "reach": 0.40},
    "engine_cover": {"face": "side", "along": 0.75, "height": 0.65, "reach": 1.00},
    "rear_wing":    {"face": "side", "along": 0.94, "height": 0.78, "reach": 0.50},
    "front_wing":   {"face": "side", "along": 0.05, "height": 0.06, "reach": 0.15},
}
MAX_BAKE = 4096

a = sys.argv[sys.argv.index("--") + 1:]
CAR, SETTINGS, PICS, OUT = a[0], Path(a[1]), Path(a[2]), Path(a[3])
SIZE = int(a[4]) if len(a) > 4 else 4096
if SIZE > MAX_BAKE:
    print(f"baking at {MAX_BAKE} instead of {SIZE}; composite_decals.py enlarges it", flush=True)
    SIZE = MAX_BAKE
OUT.mkdir(parents=True, exist_ok=True)
S = json.loads(SETTINGS.read_text())

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
bpy.ops.import_scene.gltf(filepath=CAR)
bodies = [o for o in sc.objects if o.type == "MESH" and o.name.startswith("body")]
if len(bodies) != 1:
    sys.exit(f"expected one mesh named body*, found {[o.name for o in bodies]}")
body = bodies[0]
if not body.data.uv_layers:
    sys.exit("the body has no picture layout (UV map)")

v = np.empty(len(body.data.vertices) * 3)
body.data.vertices.foreach_get("co", v)
v = v.reshape(-1, 3)
mw = np.array(body.matrix_world)
v = v @ mw[:3, :3].T + mw[:3, 3]
lo, hi = v.min(0), v.max(0)
L, HW, HT, CX = hi[1] - lo[1], (hi[0] - lo[0]) / 2, hi[2] - lo[2], (lo[0] + hi[0]) / 2
print(f"body box: length {L:.3f} m, width {2 * HW:.3f} m, height {HT:.3f} m", flush=True)


def projectors(d):
    p = dict(PLACES.get(d.get("place"), {}))
    if d.get("place") and d["place"] not in PLACES:
        sys.exit(f"unknown place {d['place']!r}; known: {sorted(PLACES)}")
    p.update({k: d[k] for k in ("face", "along", "height", "across", "reach", "sides", "read_from", "rotate_deg",
                                "offset_m", "facing", "two_sided") if k in d})
    face = p.get("face", "side")
    y = lo[1] + p.get("along", 0.5) * L
    z = lo[2] + p.get("height", 0.5) * HT
    reach = p.get("reach", 0.5)
    out = []
    if face == "side":
        signs = {"both": (1, -1), "left": (1,), "right": (-1,)}[p.get("sides", "both")]
        for s in signs:
            out.append(((CX + s * HW, y, z), Vector((s, 0, 0)), Vector((0, 0, 1)), reach * HW))
    else:
        across = p.get("across", 0.0)
        xs = (across, -across) if p.get("sides") == "both" and across else (across,)
        for ax in xs:
            x = CX + ax * HW
            if face == "top":
                up = Vector((0, 1, 0)) if p.get("read_from", "front") == "front" else Vector((0, -1, 0))
                out.append(((x, y, hi[2]), Vector((0, 0, 1)), up, reach * HT))
            elif face in ("front", "back"):
                yy, n = (lo[1], -1) if face == "front" else (hi[1], 1)
                out.append(((x, yy, z), Vector((0, n, 0)), Vector((0, 0, 1)), reach * L))
            else:
                sys.exit(f"unknown face {face!r}")
    off = Vector(p.get("offset_m", (0, 0, 0)))
    rot = p.get("rotate_deg", 0)
    return [(Vector(c) + off, n, Matrix.Rotation(float(np.radians(rot)), 3, n) @ up if rot else up, depth,
             p.get("facing", 0.35), bool(p.get("two_sided", False))) for c, n, up, depth in out]


def sock(sockets, name, kind):
    return next(s for s in sockets if s.name == name and s.type == kind)


mat = bpy.data.materials.new("decal_bake")
mat.use_nodes = True
nt = mat.node_tree
nt.nodes.clear()
N = nt.nodes.new
link = nt.links.new


def node_op(op, x, y=None):
    m = N("ShaderNodeMath"); m.operation = op
    for i, val in enumerate((x, y)):
        if val is None:
            continue
        if isinstance(val, (int, float)):
            m.inputs[i].default_value = val
        else:
            link(val, m.inputs[i])
    return m.outputs[0]


geo = N("ShaderNodeNewGeometry")
colour, cover = None, None                           # running decal colour (on black) and coverage
log = []
for d in S["decals"]:
    pic = Path(d["picture"]) if d.get("picture") else PICS / f"{d['name']}.png"
    if d.get("picture") and not pic.is_absolute():
        pic = SETTINGS.parent / pic
    if not pic.exists():
        sys.exit(f"missing decal picture {pic} (run make_decals.py first)")
    image = bpy.data.images.load(str(pic))
    w = d["width_m"]
    h = d.get("height_m", w * image.size[1] / image.size[0])
    for i, (c, look_from, up, depth, facing_min, two_sided) in enumerate(projectors(d)):
        zax = look_from.normalized()
        yax = (up - zax * up.dot(zax)).normalized()
        xax = yax.cross(zax)
        M = Matrix((xax, yax, zax)).transposed().to_4x4(); M.translation = c
        emp = bpy.data.objects.new(f"proj_{d['name']}_{i}", None); sc.collection.objects.link(emp)
        emp.matrix_world = M @ Matrix.Diagonal((w / 2, h / 2, depth, 1))
        log.append({"decal": d["name"], "centre": [round(x, 3) for x in c], "looks_from": list(zax),
                    "picture_up": [round(x, 3) for x in yax], "size_m": [w, h], "depth_m": round(depth, 3)})

        tc = N("ShaderNodeTexCoord"); tc.object = emp
        sep = N("ShaderNodeSeparateXYZ"); link(tc.outputs["Object"], sep.inputs[0])
        mp = N("ShaderNodeMapping")
        mp.inputs["Scale"].default_value = (0.5, 0.5, 1); mp.inputs["Location"].default_value = (0.5, 0.5, 0)
        link(tc.outputs["Object"], mp.inputs["Vector"])
        tex = N("ShaderNodeTexImage"); tex.image = image; tex.extension = "CLIP"
        link(mp.outputs["Vector"], tex.inputs["Vector"])
        dot = N("ShaderNodeVectorMath"); dot.operation = "DOT_PRODUCT"; dot.inputs[1].default_value = tuple(zax)
        link(geo.outputs["Normal"], dot.inputs[0])
        f = dot.outputs["Value"]
        if two_sided:
            f = node_op("ABSOLUTE", f)
        faces = node_op("GREATER_THAN", f, facing_min)
        inside = node_op("LESS_THAN", node_op("ABSOLUTE", sep.outputs["Z"]), 1.0)
        alpha = node_op("MULTIPLY", node_op("MULTIPLY", tex.outputs["Alpha"], faces), inside)

        mix = N("ShaderNodeMix"); mix.data_type = "RGBA"
        link(alpha, sock(mix.inputs, "Factor", "VALUE"))
        if colour is None:
            sock(mix.inputs, "A", "RGBA").default_value = (0, 0, 0, 1)
        else:
            link(colour, sock(mix.inputs, "A", "RGBA"))
        link(tex.outputs["Color"], sock(mix.inputs, "B", "RGBA"))
        colour = sock(mix.outputs, "Result", "RGBA")

        mixa = N("ShaderNodeMix"); mixa.data_type = "FLOAT"
        link(alpha, sock(mixa.inputs, "Factor", "VALUE"))
        if cover is not None:
            link(cover, sock(mixa.inputs, "A", "VALUE"))
        else:
            sock(mixa.inputs, "A", "VALUE").default_value = 0.0
        sock(mixa.inputs, "B", "VALUE").default_value = 1.0
        cover = sock(mixa.outputs, "Result", "VALUE")

if colour is None:
    sys.exit("no decals in the settings file")
(OUT / "projectors.json").write_text(json.dumps({"body_box_min": lo.round(3).tolist(), "body_box_max": hi.round(3).tolist(),
                                                 "projectors": log}, indent=1) + "\n")

body.data.materials.clear()
body.data.materials.append(mat)
emit = N("ShaderNodeEmission")
outn = N("ShaderNodeOutputMaterial")
link(emit.outputs["Emission"], outn.inputs["Surface"])
sc.render.engine = "CYCLES"; sc.cycles.device = "CPU"; sc.cycles.samples = 1
sc.render.bake.margin = 16; sc.render.bake.use_selected_to_active = False
bpy.ops.object.select_all(action="DESELECT"); body.select_set(True); bpy.context.view_layer.objects.active = body


def bake(name, value, data):
    img = bpy.data.images.new(name, SIZE, SIZE, alpha=False)
    if data:
        img.colorspace_settings.name = "Non-Color"
    node = N("ShaderNodeTexImage"); node.image = img
    nt.nodes.active = node                           # Blender bakes into the ACTIVE picture node
    link(value, emit.inputs["Color"])
    bpy.ops.object.bake(type="EMIT")
    img.filepath_raw = str(OUT / f"{name}.png"); img.file_format = "PNG"; img.save()
    print("WROTE", img.filepath_raw, flush=True)


bake("decals_colour", colour, False)
bake("decals_alpha", cover, True)
