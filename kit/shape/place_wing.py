"""Put a separately generated rear wing onto a car by the car's own geometry (not by its outline in the photo: a
long thin part is poorly pinned down by one outline). The wing's long axis is laid across the car and centred, its
span, top height and fore-aft place are taken from the body's old wing, and the old wing is removed.

  Blender -b --python-exit-code 1 -P kit/shape/place_wing.py -- <car.glb> <wing.glb> <out.glb> [<camera.json> <mask.png>]

The old wing is every body face behind Y_MIN and above Z_MIN (metres; the car's nose points to -Y). Find the two
numbers by listing the body's top height along the car: the wing shows as a jump in height behind the rear deck.
With a camera and the wing's photo mask, the way round (which end is left) is chosen by which matches the photo.
Settings (environment):
  Y_MIN=1.55 Z_MIN=1.0   the old wing's region; Z_SLOPE=0 lowers Z_MIN by this much per metre behind Y_MIN, to follow
                         a rear deck that slopes down (removes the stubs of the old mounts)
  DEPTH=old              the blade's depth front to back: old = measured from the old wing, made = as generated, or metres
  SPAN TOP_Z Y_C         override what is measured from the old wing (span, top height, fore-aft centre of the blade)
  OTHER=1.0              stretch height and depth relative to span. A wing generated from an angled picture has its
                         span foreshortened by cos(the angle the generator guessed) / cos(the real angle): give the
                         inverse here (for example 1.18)
  PITCH=0                degrees nose-down tilt added to the wing
  TURN=auto              auto / 1 / -1: which end of the wing is the car's left
  NUDGE=1                with a camera and mask: fine-tune span (0.92 to 1.2 times), fore-aft place (up to 0.4 m) and height (up to 0.16 m) so the
                         outline matches the photo; the wing stays centred and level. 0 = as measured
  FACES=150000 NAME=wing
"""
import json, math, os, sys
import bpy, bmesh
import numpy as np
from mathutils import Matrix, Vector

args = sys.argv[sys.argv.index("--") + 1:]
CAR, WING, OUT = args[:3]
CAM, MASK = (args[3], args[4]) if len(args) >= 5 else (None, None)
E = lambda k, d: float(os.environ.get(k, d))
NAME = os.environ.get("NAME", "wing")
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=CAR)
sc = bpy.context.scene
bodies = [o for o in sc.objects if o.type == "MESH" and o.name.startswith("body") and not o.name.startswith("body_part_")]
before = set(sc.objects)
bpy.ops.import_scene.gltf(filepath=WING)
new = [o for o in sc.objects if o not in before and o.type == "MESH"]
bpy.ops.object.select_all(action="DESELECT")
for o in new:
    o.select_set(True)
bpy.context.view_layer.objects.active = new[0]
if len(new) > 1:
    bpy.ops.object.join()
part = bpy.context.view_layer.objects.active
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
for o in [o for o in sc.objects if o not in before and o is not part]:
    bpy.data.objects.remove(o, do_unlink=True)
if E("FACES", 150000) < len(part.data.polygons):
    dm = part.modifiers.new("thin", "DECIMATE"); dm.ratio = E("FACES", 150000) / len(part.data.polygons)
    bpy.ops.object.modifier_apply(modifier="thin")
for i, m in enumerate([s.material for s in part.material_slots if s.material]):
    if not m.name.startswith("keep_"):
        m.name = f"keep_{NAME}_{i}"

# the old wing on the body
YMIN, ZMIN = E("Y_MIN", 1.55), E("Z_MIN", 1.0)
B = np.concatenate([np.array([(b.matrix_world @ v.co)[:] for v in b.data.vertices]) for b in bodies])
old = B[(B[:, 1] > YMIN) & (B[:, 2] > ZMIN)]
if len(old) == 0:
    sys.exit("no body points behind Y_MIN and above Z_MIN: set them for this car")
span = E("SPAN", old[:, 0].max() - old[:, 0].min()); top = E("TOP_Z", old[:, 2].max())
blade = old[old[:, 2] > old[:, 2].max() - 0.12]
yc = E("Y_C", (blade[:, 1].max() + blade[:, 1].min()) / 2)
old_depth = np.percentile(blade[:, 1], 98) - np.percentile(blade[:, 1], 2)
print(f"old wing: span {span:.3f} m, top {top:.3f} m, blade centre y {yc:.3f} ({len(old)} points)", flush=True)

P = np.array([v.co[:] for v in part.data.vertices]); c0 = (P.max(0) + P.min(0)) / 2
w, v = np.linalg.eigh(np.cov((P - c0).T))
a_s = v[:, 2] / np.linalg.norm(v[:, 2])                  # longest direction = the span
a_u = np.array([0, 0, 1.0]); a_u -= a_s * (a_u @ a_s); a_u /= np.linalg.norm(a_u)
u = (P - c0) @ a_u
if (u.max() - np.median(u)) > (np.median(u) - u.min()):  # the mounts hang below the blade: the long side is down
    a_u = -a_u
a_c = np.cross(a_s, a_u)
# square the span up on the blade itself (the top of the wing): turn about the up axis until the blade is thinnest
u = (P - c0) @ a_u
bl = (P - c0)[u > u.max() - 0.3 * (u.max() - u.min())][::5]
best = (1e9, 0.0)
for th in np.radians(np.arange(-30, 30.01, 0.5)):
    ac = a_c * math.cos(th) - a_s * math.sin(th)
    d = bl @ ac; wdt = np.percentile(d, 98) - np.percentile(d, 2)
    if wdt < best[0]:
        best = (wdt, th)
th = best[1]
a_s, a_c = a_s * math.cos(th) + a_c * math.sin(th), a_c * math.cos(th) - a_s * math.sin(th)
print(f"span axis turned {math.degrees(th):+.1f} degrees to square the blade (blade depth {best[0]:.3f})", flush=True)
s, u, ch = (P - c0) @ a_s, (P - c0) @ a_u, (P - c0) @ a_c
k_s = span / (s.max() - s.min()); k_o = k_s * E("OTHER", 1.0)
# a picture from a low angle does not show how deep the blade is, and the generator guesses: take the old blade's depth
k_c = E("DEPTH", old_depth) / best[0] if os.environ.get("DEPTH", "old") != "made" else k_o
print(f"blade depth: made {best[0] * k_s:.2f} m at the span's scale, set to {best[0] * k_c:.2f} m", flush=True)
print(f"made wing: span {s.max() - s.min():.3f}, height {u.max() - u.min():.3f}, depth {ch.max() - ch.min():.3f} (model units); "
      f"span axis {a_s.round(2)}", flush=True)
pitch = math.radians(E("PITCH", 0))


def placed(g):
    X = g * s * k_s; Z = u * k_o; Y = -g * ch * k_c
    Y, Z = Y * math.cos(pitch) - Z * math.sin(pitch), Y * math.sin(pitch) + Z * math.cos(pitch)
    X -= (X.max() + X.min()) / 2; Z += top - Z.max()
    bl = Z > Z.max() - 0.12
    Y += yc - (Y[bl].max() + Y[bl].min()) / 2
    return np.stack([X, Y, Z], 1)


turn = os.environ.get("TURN", "auto")
if CAM and MASK:
    c = json.load(open(CAM)); R = np.array(c["rotation_matrix"]); O = np.array(c["location"]); f = c["lens_mm"]; sw = c.get("sensor_width_mm", 36)
    IW, IH = c["image"]["width"], c["image"]["height"]
    img = bpy.data.images.load(MASK)
    mk = np.array(img.pixels[:]).reshape(img.size[1], img.size[0], -1)[::-1, :, 0] > 0.5
    k = 8; tg = mk[:IH // k * k, :IW // k * k].reshape(IH // k, k, IW // k, k).any((1, 3))
    def match(W):
        q = (W - O) @ R; z = -q[:, 2]
        px = ((0.5 + q[:, 0] * f / z / sw) * IW / k).astype(int); py = ((0.5 - q[:, 1] * f / z / (sw * IH / IW)) * IH / k).astype(int)
        ok = (px >= 0) & (px < tg.shape[1]) & (py >= 0) & (py < tg.shape[0])
        occ = np.zeros_like(tg); occ[py[ok], px[ok]] = True
        return (occ & tg).sum() / max((occ | tg).sum(), 1)
    best = None; nudge = os.environ.get("NUDGE", "1") == "1"
    for g in ((1, -1) if turn == "auto" else (int(turn),)):
        W0 = placed(g)[::7]
        # fine-tune only fore-aft place and height against the photo; the wing stays centred, level and at full span
        grid = [(dy, dz) for dy in np.arange(-0.4, 0.401, 0.04) for dz in np.arange(-0.16, 0.161, 0.02)] if nudge else [(0.0, 0.0)]
        for kx in (np.arange(0.92, 1.2001, 0.04) if nudge else (1.0,)):   # the old wing's span is itself a guess
            for dy, dz in grid:
                iou = match(W0 * np.array([kx, 1, 1]) + np.array([0, dy, dz]))
                if best is None or iou > best[0]:
                    best = (iou, g, dy, dz, kx)
        print(f"way round {g:+d}: outline match as placed {match(W0):.3f}", flush=True)
    g, shift, kx = best[1], np.array([0, best[2], best[3]]), best[4]
    print(f"chosen way round {g:+d}, span x{kx:.2f}, moved {best[2]:+.2f} m fore-aft and {best[3]:+.2f} m in height to match the photo: outline match {best[0]:.3f}", flush=True)
else:
    g = int(turn) if turn in ("1", "-1") else 1; shift = np.zeros(3); kx = 1.0
W = placed(g) * np.array([kx, 1, 1]) + shift
part.data.vertices.foreach_set("co", W.ravel()); part.data.update()
if g < 0:                                                # turned by a half turn about the up axis: no mirroring, faces stay right
    pass
part.name = f"body_part_{NAME}"
print(f"placed: x {W[:, 0].min():.2f}..{W[:, 0].max():.2f}, y {W[:, 1].min():.2f}..{W[:, 1].max():.2f}, z {W[:, 2].min():.2f}..{W[:, 2].max():.2f}", flush=True)

for b in bodies:                                         # remove the old wing
    me = b.data
    cn = np.empty(len(me.corner_normals) * 3); me.corner_normals.foreach_get("vector", cn)
    me.attributes.new("keepn", "FLOAT_VECTOR", "CORNER").data.foreach_set("vector", cn)
    bm = bmesh.new(); bm.from_mesh(me)
    kill = []
    for fc in bm.faces:
        p = b.matrix_world @ fc.calc_center_median()
        if p.y > YMIN and p.z > ZMIN - E("Z_SLOPE", 0) * (p.y - YMIN):
            kill.append(fc)
    bmesh.ops.delete(bm, geom=kill, context="FACES")
    bm.to_mesh(me); bm.free(); me.update()
    kn = np.empty(len(me.loops) * 3); me.attributes["keepn"].data.foreach_get("vector", kn); kn = kn.reshape(-1, 3)
    kn /= np.linalg.norm(kn, axis=1, keepdims=True) + 1e-12
    me.attributes.remove(me.attributes["keepn"]); me.normals_split_custom_set([tuple(x) for x in kn])
    print(f"{b.name}: removed {len(kill)} old wing faces", flush=True)
bpy.ops.export_scene.gltf(filepath=OUT, export_format="GLB", export_normals=True)
print("WROTE", OUT, flush=True)
