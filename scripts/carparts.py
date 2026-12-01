"""Shared Blender code: load a car made of separate parts (Tripo "Generate in Parts"), turn it to the game
convention, find the four wheels and scale it to a chosen wheelbase.

Game convention: real metres, origin on the ground halfway between the axles. In Blender the nose points to -Y,
the car's left is +X, up is +Z. Exported with +Y up, that is glTF/three.js: nose toward +Z, up +Y.
"""
import math
import bpy
import numpy as np
from mathutils import Matrix, Vector

KEYS = ("FL", "FR", "RL", "RR")


def tris(o):
    return sum(len(p.vertices) - 2 for p in o.data.polygons)


def verts(o):
    v = np.empty(len(o.data.vertices) * 3)
    o.data.vertices.foreach_get("co", v)
    return v.reshape(-1, 3)


def import_flat(path):
    """Import a glb and bake every object's transform into its mesh. Returns the mesh objects."""
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=path)
    new = [o for o in bpy.data.objects if o not in before]
    meshes = [o for o in new if o.type == "MESH"]
    for o in meshes:
        if o.data.users > 1:
            o.data = o.data.copy()
        o.data.transform(o.matrix_world)
        o.parent = None
        o.matrix_world.identity()
    for o in new:
        if o.type != "MESH":
            bpy.data.objects.remove(o)
    return meshes


def prepare(path, wheelbase=3.6, turn=None):
    """Load a parts car, put it in the game convention and find its wheels.

    Returns a dict: parts, groups (wheel key -> parts), used (set of wheel parts), centres, radius,
    transforms (every matrix applied, so a twin file of the same model can follow), size (L, W, H in metres).
    """
    bpy.ops.wm.read_factory_settings(use_empty=True)
    parts = import_flat(path)
    total = []

    def apply(m):
        total.append(m.copy())
        for o in parts:
            o.data.transform(m)

    if turn is not None:
        apply(Matrix.Rotation(math.radians(turn), 4, "Z"))
    allv = np.vstack([verts(o) for o in parts])
    lo, hi = allv.min(0), allv.max(0)
    if turn is None and hi[0] - lo[0] > hi[1] - lo[1]:      # long axis onto Y
        apply(Matrix.Rotation(math.radians(90), 4, "Z"))
    allv = np.vstack([verts(o) for o in parts])
    lo, hi = allv.min(0), allv.max(0)
    L = hi[1] - lo[1]
    # the nose is the end whose highest point is lower (the rear wing stands high at the back)
    front_top = allv[allv[:, 1] < lo[1] + 0.08 * L][:, 2].max()
    back_top = allv[allv[:, 1] > hi[1] - 0.08 * L][:, 2].max()
    if back_top < front_top:
        apply(Matrix.Rotation(math.radians(180), 4, "Z"))

    boxes = []
    for o in parts:
        v = verts(o)
        boxes.append((o, v.min(0), v.max(0)))
    allv = np.vstack([verts(o) for o in parts])
    lo, hi = allv.min(0), allv.max(0)
    W, L, H = hi - lo
    cx, cy = (lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2

    # a tyre is round from the side (Y size ~ Z size), narrower than it is tall, and sits at a corner;
    # keep the biggest such part per corner
    tyres = {}
    for o, a0, a1 in boxes:
        d = a1 - a0
        c = (a0 + a1) / 2
        if d[2] < 0.25 * H or not (0.8 < d[1] / d[2] < 1.25) or d[0] > 0.9 * d[2]:
            continue
        if abs(c[0] - cx) < 0.2 * W or abs(c[1] - cy) < 0.2 * L:
            continue
        key = ("F" if c[1] < cy else "R") + ("L" if c[0] > cx else "R")
        vol = d[0] * d[1] * d[2]
        if key not in tyres or vol > tyres[key][3]:
            tyres[key] = (o, a0, a1, vol)
    if len(tyres) != 4:
        raise SystemExit(f"found {len(tyres)} tyres ({sorted(tyres)}); is this a parts model of a car? "
                         "Try TURN=90 if the car came out sideways.")

    # every part that sits inside a tyre's box (rim, cover, nut) belongs to that wheel
    groups = {k: [v[0]] for k, v in tyres.items()}
    used = {v[0] for v in tyres.values()}
    for o, a0, a1 in boxes:
        if o in used:
            continue
        for k, (t, t0, t1, _) in tyres.items():
            pad = 0.06 * (t1[2] - t0[2])
            if (a0 >= t0 - pad).all() and (a1 <= t1 + pad).all():
                groups[k].append(o)
                used.add(o)
                break

    centres = {k: (v[1] + v[2]) / 2 for k, v in tyres.items()}
    radius = {k: (v[2][2] - v[1][2]) / 2 for k, v in tyres.items()}
    wb = (centres["RL"][1] + centres["RR"][1]) / 2 - (centres["FL"][1] + centres["FR"][1]) / 2
    s = wheelbase / wb
    ground = min(v[1][2] for v in tyres.values())
    mid_y = ((centres["RL"][1] + centres["RR"][1]) / 2 + (centres["FL"][1] + centres["FR"][1]) / 2) / 2
    mid_x = sum(c[0] for c in centres.values()) / 4
    m = Matrix.Scale(s, 4) @ Matrix.Translation((-mid_x, -mid_y, -ground))
    apply(m)
    return {
        "parts": parts, "groups": groups, "used": used, "tyres": {k: v[0] for k, v in tyres.items()},
        "centres": {k: Vector(m @ Vector(c)) for k, c in centres.items()},
        "radius": {k: r * s for k, r in radius.items()},
        "transforms": total, "scale": s, "size": (float(L * s), float(W * s), float(H * s)),
    }


def join(objs, name, origin=Vector((0, 0, 0))):
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    if len(objs) > 1:
        bpy.ops.object.join()
    ob = bpy.context.view_layer.objects.active
    ob.name = ob.data.name = name
    ob.data.transform(Matrix.Translation(-origin))
    ob.location = origin
    return ob


def proof_scene(sc, out_dir):
    """Floor, sky, sun and a camera for quick check renders. Returns shot(name, location, target, lens)."""
    fl = bpy.data.meshes.new("floor")
    fl.from_pydata([(-40, -40, 0), (40, -40, 0), (40, 40, 0), (-40, 40, 0)], [], [(0, 1, 2, 3)])
    fo = bpy.data.objects.new("floor", fl); sc.collection.objects.link(fo)
    fm = bpy.data.materials.new("floor"); fm.use_nodes = True
    fm.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.32, 0.32, 0.34, 1)
    fo.data.materials.append(fm)
    w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True
    w.node_tree.nodes["Background"].inputs["Color"].default_value = (0.85, 0.88, 0.95, 1)
    w.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.8
    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN")); sun.data.energy = 4.0
    sun.data.angle = math.radians(4)
    sun.rotation_euler = (math.radians(45), math.radians(10), math.radians(-30)); sc.collection.objects.link(sun)
    sc.render.engine = "CYCLES"; sc.cycles.device = "CPU"
    sc.cycles.samples = 48; sc.cycles.use_denoising = True
    sc.render.resolution_x, sc.render.resolution_y = 1600, 900
    sc.view_settings.view_transform = "AgX"
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam")); sc.collection.objects.link(cam); sc.camera = cam

    def shot(name, loc, target, lens=50):
        cam.location = Vector(loc)
        cam.rotation_euler = (Vector(target) - cam.location).to_track_quat("-Z", "Y").to_euler()
        cam.data.lens = lens
        sc.render.filepath = f"{out_dir}/{name}.png"
        bpy.ops.render.render(write_still=True)
    return shot
