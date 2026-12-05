"""Turn a car with separate wheels into a rigged car for a game: the body, four wheels with their own pivots, and a
solid axle with coil springs and dampers at each end, all as separate named parts, plus a small file of numbers a
game needs to move them (kit/threejs/rigged-car.js reads both).

  Blender -b --python-exit-code 1 -P kit/rig/rig_car.py -- <car.glb> <out.glb>

<car.glb>: game frame (metres, nose toward -Y, the car's left toward +X, up +Z, tyres on z = 0), objects named
body*, wheel_FL, wheel_FR, wheel_RL, wheel_RR (each wheel's origin at its centre). Writes <out.glb> and <out>.json.
Parts in the file: body, wheel_XX, axle_F, axle_R, spring_XX (1 m long along its own up axis from its lower end, to be
scaled to the distance between its two mounts), damper_XX_lo (tube, from the axle mount up) and damper_XX_hi (rod,
from the body mount down).
Settings (environment):
  BODY_RATIO=1       thin the body to this share of its triangles (1 = leave it)
  SPRING_X=0.43      how far from the car's middle the springs sit (metres); SPRING_L=0.24 their length at rest
  DAMPER_X=0.52 DAMPER_BACK=0.09   where the dampers stand on the axle (out from the middle, toward the car's middle)
  DIFF_F=-0.17 DIFF_R=0.0          sideways place of the differential on the front and rear axle
  CLEAR_UNDER=1      remove the body's own under-car lumps round each axle, which would poke through the moving axle
  CABIN=1            add a simple dark cabin (seats, head rests, dashboard, steering wheel, floors) as the part
                     "cabin", to be seen through see-through glass; WHEEL_SIDE=right|left; CARGO_GRID=1 adds a
                     wire partition behind the seats; SEAT_Y=0.5 seats' place along the wheelbase;
                     SEAT=<glb> a ready-made seat (kit/rig/prep_seat.py) stood twice in place of the box seats
                     (SEAT_Z=0.73 the height its base stands at, SEAT_BACK=0.08; FLOOR_Z=0.70 the floor's middle); WHEEL_Z=1.04 WHEEL_Y=0.335 the steering wheel's
                     height and place along the wheelbase (WHEEL_TILT=62 its axle, degrees above level);
                     SWHEEL=<glb> a ready-made steering wheel (kit/rig/prep_part.py KIND=wheel), kept as its own
                     part "steer_wheel" so a game can turn it; DASH=<glb> a ready-made dashboard (KIND=dash), set
                     under the windscreen's lower edge (DASH_TUCK=0.10, or DASH_Y and DASH_TOP to place it by hand); DASH_Z=0.92 the dashboard's height; GRID_COL=0.42 GRID_R=0.007
                     the partition's colour and bar radius; CABIN_SMALL=1 adds a rear-view mirror, two floor levers and a
                     low console between the seats; CARGO_GRID=2 = a fine mesh panel instead (cells CELL_W=0.025
                     x CELL_H=0.020 m with rounded corners, a see-through picture on one flat part "cabin_mesh")
  WEBP=1             pictures inside the file as WebP (smaller)
"""
import json, math, os, sys
import bpy, bmesh
import numpy as np
from mathutils import Matrix, Vector

SRC, OUT = sys.argv[sys.argv.index("--") + 1:][:2]
E = lambda k, d: float(os.environ.get(k, d))
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=SRC)
sc = bpy.context.scene
meshes = [o for o in sc.objects if o.type == "MESH"]
wheels = {o.name[6:8]: o for o in meshes if o.name.startswith("wheel_")}
assert sorted(wheels) == ["FL", "FR", "RL", "RR"], f"need wheel_FL/FR/RL/RR, found {sorted(wheels)}"
bodies = [o for o in meshes if o.name.startswith("body")]
bpy.ops.object.select_all(action="DESELECT")
for o in bodies:
    o.select_set(True)
main = max(bodies, key=lambda o: len(o.data.polygons)); bpy.context.view_layer.objects.active = main
if len(bodies) > 1:
    bpy.ops.object.join()
body = bpy.context.view_layer.objects.active
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
body.name = "body"


def mat(name, col, rough, metal=0.0):
    m = bpy.data.materials.new(name); m.use_nodes = True; b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*col, 1); b.inputs["Roughness"].default_value = rough; b.inputs["Metallic"].default_value = metal
    return m


M_AXLE, M_SPRING, M_TUBE, M_ROD = (mat("rig_axle", (0.03, 0.03, 0.032), 0.6, 0.6), mat("rig_spring", (0.05, 0.05, 0.055), 0.45, 0.8),
                                   mat("rig_damper", (0.02, 0.02, 0.022), 0.5, 0.4), mat("rig_rod", (0.16, 0.16, 0.17), 0.35, 1.0))

info = {}
for k, o in wheels.items():
    P = np.array([(o.matrix_world @ v.co)[:] for v in o.data.vertices])
    c = np.array(o.matrix_world.translation[:])
    info[k] = {"centre": c, "radius": float(P[:, 2].max() - P[:, 2].min()) / 2, "inner": float(np.abs(P[:, 0]).min())}
R = float(np.mean([w["radius"] for w in info.values()]))
track = float(np.mean([abs(w["centre"][0]) for w in info.values()]))
ax_y = {"F": float(np.mean([info["FL"]["centre"][1], info["FR"]["centre"][1]])), "R": float(np.mean([info["RL"]["centre"][1], info["RR"]["centre"][1]]))}
inner = min(w["inner"] for w in info.values())
print(f"wheels: radius {R:.3f}, track half {track:.3f}, axles at y {ax_y['F']:.3f} / {ax_y['R']:.3f}, tyre inner face {inner:.3f}", flush=True)

SX, SL = E("SPRING_X", 0.43), E("SPRING_L", 0.24)
DX, DB = E("DAMPER_X", 0.52), E("DAMPER_BACK", 0.09)
PERCH = 0.05                                             # spring seat above the axle's centre line

if os.environ.get("CLEAR_UNDER", "1") == "1":            # the generated body has fixed lumps where the axles are
    me = body.data
    cn = np.empty(len(me.corner_normals) * 3); me.corner_normals.foreach_get("vector", cn)       # keep the shading normals
    me.attributes.new("keepn", "FLOAT_VECTOR", "CORNER").data.foreach_set("vector", cn)
    bm = bmesh.new(); bm.from_mesh(me); kill = []
    for f in bm.faces:
        p = f.calc_center_median()
        for y in ax_y.values():
            if abs(p.x) < inner - 0.02 and abs(p.y - y) < 0.2 and p.z < R + 0.16:
                kill.append(f); break
    bmesh.ops.delete(bm, geom=kill, context="FACES"); bm.to_mesh(me); bm.free(); me.update()
    kn = np.empty(len(me.loops) * 3); me.attributes["keepn"].data.foreach_get("vector", kn); kn = kn.reshape(-1, 3)
    kn /= np.linalg.norm(kn, axis=1, keepdims=True) + 1e-12
    me.attributes.remove(me.attributes["keepn"]); me.normals_split_custom_set([tuple(x) for x in kn])
    print(f"removed {len(kill)} under-car faces round the axles", flush=True)

ratio = E("BODY_RATIO", 1)
if ratio < 1:
    n0 = len(body.data.polygons); dm = body.modifiers.new("thin", "DECIMATE"); dm.ratio = ratio
    bpy.context.view_layer.objects.active = body; bpy.ops.object.modifier_apply(modifier="thin")
    print(f"body thinned {n0} -> {len(body.data.polygons)} faces", flush=True)


def obj(name, bm, material, loc):
    me = bpy.data.meshes.new(name); bm.to_mesh(me); bm.free(); me.materials.append(material)
    for p in me.polygons:
        p.use_smooth = True
    me.set_sharp_from_angle(angle=math.radians(40))
    o = bpy.data.objects.new(name, me); sc.collection.objects.link(o); o.location = loc
    return o


def tube(bm, a, b, r0, r1=None, seg=14, caps=True):
    a, b = Vector(a), Vector(b); d = b - a
    m = Matrix.Translation((a + b) / 2) @ d.to_track_quat("Z", "Y").to_matrix().to_4x4()
    bmesh.ops.create_cone(bm, cap_ends=caps, segments=seg, radius1=r0, radius2=r0 if r1 is None else r1, depth=d.length, matrix=m)


def ball(bm, c, r, sx=1.0, sy=1.0, sz=1.0):
    bmesh.ops.create_uvsphere(bm, u_segments=16, v_segments=10, radius=r, matrix=Matrix.Translation(c) @ Matrix.Diagonal((sx, sy, sz, 1)))


rig = {"frame": "three.js: metres, +Y up, nose toward +Z, the car's left toward +X", "radius": round(R, 4), "track": round(track, 4), "wheels": {}, "axles": {}, "springs": {}, "dampers": {}}
T = lambda v: [round(float(v[0]), 4), round(float(v[2]), 4), round(float(-v[1]), 4)]          # game frame -> three.js frame
for k, w in info.items():
    rig["wheels"][k] = T(w["centre"])
for end, y in ax_y.items():
    inward = 1 if end == "F" else -1                     # toward the car's middle along its length (+Y is the tail)
    bm = bmesh.new(); half = inner - 0.03
    tube(bm, (-half, 0, 0), (half, 0, 0), 0.038)
    dx = E("DIFF_F", -0.17) if end == "F" else E("DIFF_R", 0.0)
    ball(bm, (dx, 0, 0), 0.115, 0.95, 1.1, 1.0)                                   # differential
    tube(bm, (dx, 0.1 * inward, 0), (dx, 0.26 * inward, 0.015), 0.05, 0.035)      # its nose, toward the gearbox
    for sgn in (1, -1):
        tube(bm, (sgn * SX, 0, 0.03), (sgn * SX, 0, PERCH), 0.07, 0.07)           # spring seat
        tube(bm, (sgn * DX, 0, 0), (sgn * DX, DB * inward, -0.02), 0.016)          # damper bracket
        if end == "F":
            ball(bm, (sgn * half, 0, 0), 0.07)                                    # steering knuckle
    obj(f"axle_{end}", bm, M_AXLE, (0, y, R))
    rig["axles"][end] = {"centre": T((0, y, R))}
    for side, sgn in (("L", 1), ("R", -1)):
        k = end + side
        # coil spring: 1 m tall along +Z from its lower end, 6.5 turns
        bm = bmesh.new(); turns, per, cr, wr = 6.5, 14, 0.056, 0.0075; ring = []
        n = int(turns * per)
        for i in range(n + 1):
            t = i / n; a = 2 * math.pi * turns * t; c = Vector((cr * math.cos(a), cr * math.sin(a), t))
            tang = Vector((-cr * math.sin(a) * 2 * math.pi * turns, cr * math.cos(a) * 2 * math.pi * turns, 1.0)).normalized()
            n1 = Vector((math.cos(a), math.sin(a), 0)); n2 = tang.cross(n1).normalized()
            # the wire is drawn for a spring 0.24 m tall: its thickness along the spring is divided by that, so that
            # scaling the part to its real length brings the wire back to round
            ring.append([bm.verts.new(c + n1 * wr * math.cos(b) + Vector((n2.x, n2.y, n2.z / SL)) * wr * math.sin(b)) for b in [2 * math.pi * j / 6 for j in range(6)]])
        for i in range(n):
            for j in range(6):
                bm.faces.new((ring[i][j], ring[i][(j + 1) % 6], ring[i + 1][(j + 1) % 6], ring[i + 1][j]))
        lower = Vector((sgn * SX, y, R + PERCH)); upper = lower + Vector((0, 0, SL))
        obj(f"spring_{k}", bm, M_SPRING, lower)
        rig["springs"][k] = {"axle": T((sgn * SX, 0, PERCH)), "body": T(upper), "rest": SL}
        d_lo = Vector((sgn * DX, y + DB * inward, R - 0.02)); d_hi = Vector((sgn * (DX - 0.08), y + DB * inward, R + 0.42))
        ln = (d_hi - d_lo).length
        bm = bmesh.new(); tube(bm, (0, 0, 0), (0, 0, 0.28), 0.022); ball(bm, (0, 0, 0), 0.02)
        lo = obj(f"damper_{k}_lo", bm, M_TUBE, d_lo)
        bm = bmesh.new(); tube(bm, (0, 0, 0), (0, 0, -0.30), 0.009);      # rod: stays inside the 0.28 m tube from full bump to full droop tube(bm, (0, 0, 0), (0, 0, -0.035), 0.026); ball(bm, (0, 0, 0), 0.02)
        hi = obj(f"damper_{k}_hi", bm, M_ROD, d_hi)
        q = (d_hi - d_lo).to_track_quat("Z", "Y"); lo.rotation_euler = q.to_euler(); hi.rotation_euler = q.to_euler()
        rig["dampers"][k] = {"axle": T((sgn * DX, DB * inward, -0.02)), "body": T(d_hi), "rest": round(ln, 4)}
        rig["axles"][end]["wheel_" + side] = T((sgn * track, 0, 0))

# A simple cabin to see through the glass: two seats with head rests, a dashboard, a steering wheel and (CARGO_GRID=1)
# the mesh partition behind the seats. Dark, plain shapes: they only have to read through tinted glass.
if os.environ.get("CABIN") == "1":
    yF, yR = ax_y["F"], ax_y["R"]; wb = yR - yF
    P_ = np.array([(body.matrix_world @ v.co)[:] for v in body.data.vertices]); top = float(P_[:, 2].max())
    k = wb / 2.33                                     # sizes below are for a 2.33 m wheelbase, scaled with the car's
    ymid = yF + wb * E("SEAT_Y", 0.50)
    side = -1 if os.environ.get("WHEEL_SIDE", "right") == "right" else 1          # steering wheel on the car's right or left
    md = mat("cabin_dark", (0.02, 0.02, 0.022), 0.85); gc_ = E("GRID_COL", 0.42); mg = mat("cabin_grid", (gc_, gc_, gc_ * 1.04), 0.5, 0.3)
    bm = bmesh.new()

    def box(c, size, rot_x=0.0):
        m4 = Matrix.Translation(c) @ Matrix.Rotation(rot_x, 4, "X") @ Matrix.Diagonal((size[0], size[1], size[2], 1))
        bmesh.ops.create_cube(bm, size=1.0, matrix=m4)

    SEAT = os.environ.get("SEAT")                    # a ready-made seat (kit/rig/prep_seat.py) in place of the box seats
    for sx in (() if SEAT else (0.33 * k, -0.33 * k)):
        box((sx, ymid - 0.02, 0.86), (0.46 * k, 0.48, 0.14))                       # cushion
        box((sx, ymid + 0.26, 1.14), (0.46 * k, 0.12, 0.56), math.radians(-14))    # back
        box((sx, ymid + 0.34, 1.47), (0.24 * k, 0.09, 0.17), math.radians(-10))    # head rest
    DASH, SWHEEL = os.environ.get("DASH"), os.environ.get("SWHEEL")   # ready-made parts (kit/rig/prep_part.py)
    dash_edge = yF + wb * 0.215 + 0.18                # the dashboard's cabin-side edge
    if not DASH:
        box((0, yF + wb * 0.215, E("DASH_Z", 0.92)), (1.22 * k, 0.36, 0.30))       # dashboard
    # floors, kept between the wheel arches (the arches are open to the cabin in a generated shell)
    wr = float(info["FL"]["radius"]); f0, f1 = yF + wr + 0.12, yR - wr - 0.12
    box((0, (ymid + 0.35 + f1) / 2, 0.80), (1.0 * k, f1 - (ymid + 0.35), 0.06))    # load floor behind the seats
    box((0, (f0 + f1) / 2, E("FLOOR_Z", 0.70)), (1.0 * k, f1 - f0, 0.06))          # floor
    def bring(path, name):
        before_ = set(sc.objects)
        bpy.ops.import_scene.gltf(filepath=path)
        o_ = next(o for o in sc.objects if o not in before_ and o.type == "MESH")
        for x_ in [o for o in sc.objects if o not in before_ and o is not o_]:
            bpy.data.objects.remove(x_, do_unlink=True)
        o_.data.transform(o_.matrix_world); o_.matrix_world = Matrix.Identity(4); o_.name = name
        return o_

    dh = None
    if DASH:
        # under the windscreen's lower edge: found from the body's own glass in front of the seats
        zb, yb = E("DASH_Z", 0.92) + 0.15, dash_edge - 0.36
        gi = [i for i, m_ in enumerate(body.data.materials) if m_ and m_.name.startswith("look_glass")]
        if gi:
            G_ = np.array([(body.matrix_world @ body.data.vertices[v_].co)[:] for p_ in body.data.polygons if p_.material_index in gi
                           for v_ in p_.vertices])
            G_ = G_[(G_[:, 1] < ymid - 0.35) & (np.abs(G_[:, 0]) < 0.35)]
            if len(G_) > 50:
                zb = float(np.percentile(G_[:, 2], 2)); yb = float(np.median(G_[G_[:, 2] < zb + 0.04][:, 1]))
        dh = bring(DASH, "dash")
        Pd = np.array([v_.co[:] for v_ in dh.data.vertices]); dd = Pd[:, 1].max() - Pd[:, 1].min(); dz = Pd[:, 2].max()
        dash_edge = E("DASH_Y", yb - E("DASH_TUCK", 0.10) + dd)                 # tucked a little under the windscreen
        top_ = E("DASH_TOP", zb - 0.01)
        dh.data.transform(Matrix.Translation((0, dash_edge, top_ - dz)))
        print(f"dashboard: windscreen's lower edge {zb:.3f} m up at y {yb:.3f}; dashboard top {top_:.3f}, cabin-side edge y {dash_edge:.3f}, "
              f"{dd:.2f} m deep, {dz:.2f} m tall", flush=True)
    # the steering wheel's axle points at the driver and upward, WHEEL_TILT degrees above level
    tl = math.radians(E("WHEEL_TILT", 62)); axle_ = Vector((0, math.cos(tl), math.sin(tl))); rx = tl - math.pi / 2
    # with a ready-made dashboard the wheel stands just behind its cabin-side edge, unless WHEEL_Y says where
    wy = yF + wb * E("WHEEL_Y", 0.335) if (dh is None or "WHEEL_Y" in os.environ) else dash_edge + E("WHEEL_GAP", 0.13)
    cw = Vector((side * 0.33 * k, wy, E("WHEEL_Z", 1.04)))
    bmesh.ops.create_cone(bm, cap_ends=True, segments=10, radius1=0.026, radius2=0.026, depth=0.34,          # the column
                          matrix=Matrix.Translation(cw - axle_ * 0.19) @ Matrix.Rotation(rx, 4, "X"))
    if os.environ.get("CABIN_SMALL", "1") == "1":     # small things a cabin looks empty without
        # rear-view mirror: hung behind the top of the windscreen (found from the body's glass, like the dashboard)
        gi_ = [i for i, m_ in enumerate(body.data.materials) if m_ and m_.name.startswith("look_glass")]
        G2 = np.array([(body.matrix_world @ body.data.vertices[v_].co)[:] for p_ in body.data.polygons if p_.material_index in gi_
                       for v_ in p_.vertices]) if gi_ else np.zeros((0, 3))
        G2 = G2[(G2[:, 1] < ymid - 0.2) & (np.abs(G2[:, 0]) < 0.3)] if len(G2) else G2
        if len(G2) > 50:
            zt = float(np.percentile(G2[:, 2], 98)); yt = float(np.median(G2[G2[:, 2] > zt - 0.04][:, 1]))
            mc = Vector((0, yt + 0.09, zt - 0.07))
            box(mc, (0.24, 0.025, 0.065), math.radians(-8))                        # the mirror's housing
            tube(bm, mc + Vector((0, -0.01, 0.02)), (0, yt + 0.02, zt - 0.005), 0.009, seg=6)   # its stalk, up to the glass
        # gear lever and the shorter four-wheel-drive lever, on the floor between the seats
        fz = E("FLOOR_Z", 0.70) + 0.03
        for lx, ly, lh, lean in ((0.0, ymid - 0.28, 0.30, 0.10), (0.03, ymid - 0.12, 0.20, 0.05)):
            top_ = Vector((lx, ly - lean, fz + lh))
            tube(bm, (lx, ly, fz), top_, 0.008, seg=6)
            bmesh.ops.create_uvsphere(bm, u_segments=10, v_segments=6, radius=0.024, matrix=Matrix.Translation(top_))
            bmesh.ops.create_cone(bm, cap_ends=True, segments=10, radius1=0.045, radius2=0.012, depth=0.07,      # the gaiter at its foot
                                  matrix=Matrix.Translation((lx, ly, fz + 0.035)))
        box((0, ymid + 0.02, fz + 0.045), (0.14, 0.34, 0.09))                      # the low console between the seats
    me_c = bpy.data.meshes.new("cabin"); bm.to_mesh(me_c); bm.free(); me_c.materials.append(md)
    cab = bpy.data.objects.new("cabin", me_c); sc.collection.objects.link(cab)
    parts_ = [cab] + ([dh] if dh else [])

    if SWHEEL:                                        # its own part, so a game can turn it: origin at its middle, local Z = axle
        sw = bring(SWHEEL, "steer_wheel"); sw.location = cw
        sw.rotation_mode = "XYZ"; sw.rotation_euler = (rx, 0, 0)       # imported objects turn by quaternion unless told
        rig["steer_wheel"] = {"centre": T(tuple(cw)), "axle": T(tuple(axle_))}
    else:
        bpy.ops.mesh.primitive_torus_add(major_radius=0.18, minor_radius=0.016, major_segments=28, minor_segments=8, location=cw,
                                         rotation=(rx, 0, 0))
        tor = bpy.context.active_object; tor.data.materials.append(md); parts_.append(tor)
    if SEAT:
        before_ = set(sc.objects)
        bpy.ops.import_scene.gltf(filepath=SEAT)
        s0 = next(o for o in sc.objects if o not in before_ and o.type == "MESH")
        for o in [o for o in sc.objects if o not in before_ and o is not s0]:
            bpy.data.objects.remove(o, do_unlink=True)
        s0.data.transform(s0.matrix_world); s0.matrix_world = Matrix.Identity(4); s0.name = "seat1"
        base_ = s0.data.copy()                           # copied before the first seat is moved
        for i_, sx in enumerate((0.33 * k, -0.33 * k)):
            so = s0 if i_ == 0 else bpy.data.objects.new("seat2", base_)
            if i_:
                sc.collection.objects.link(so)
            # the seat stands on the floor; its middle sits a little behind the seats' place (the cushion reaches forward)
            so.data.transform(Matrix.Translation((sx, ymid + E("SEAT_BACK", 0.08), E("SEAT_Z", 0.73))))
            parts_.append(so)
    if os.environ.get("CARGO_GRID") == "1":           # wire partition: a frame with bars
        bm = bmesh.new(); gy = ymid + 0.50; z0, z1 = 0.98, min(top - 0.12, 1.56); hw = 0.58 * k; r_ = E("GRID_R", 0.007)
        for i in range(15):
            x_ = -hw + 2 * hw * i / 14; tube(bm, (x_, gy, z0), (x_, gy, z1), r_, seg=6)
        for j in range(9):
            z_ = z0 + (z1 - z0) * j / 8; tube(bm, (-hw, gy, z_), (hw, gy, z_), r_, seg=6)
        me_g = bpy.data.meshes.new("cabin_grid"); bm.to_mesh(me_g); bm.free(); me_g.materials.append(mg)
        gr = bpy.data.objects.new("cabin_grid", me_g); sc.collection.objects.link(gr); parts_.append(gr)
    if os.environ.get("CARGO_GRID") == "2":
        # Mesh partition as a van has it: a fine mesh of small cells with rounded corners in a tube frame, solid below.
        # The mesh is one flat panel with a see-through picture (drawing each bar would cost thousands of faces and
        # shimmer at a distance); the part is named cabin_mesh and its material cabin_mesh.
        gy = ymid + E("GRID_Y", 0.50); zs, z0 = E("GRID_SOLID_Z", 0.86), E("GRID_Z0", 1.0); z1 = min(top - 0.10, E("GRID_Z1", 1.58))
        hw = E("GRID_HW", 0.58) * k; cw_, ch_ = E("CELL_W", 0.025), E("CELL_H", 0.020); bar = E("CELL_BAR", 0.005); rc = E("GRID_CORNER", 0.10)
        n_ = 64; yy, xx = np.mgrid[0:n_ * 4, 0:n_ * 4] / 4.0          # one cell, drawn 4 times finer and averaged
        hx, hz = (cw_ - bar) / cw_ * n_ / 2, (ch_ - bar) / ch_ * n_ / 2; rr = 0.3 * min(hx, hz)
        dx_, dz_ = np.abs(xx - n_ / 2) - (hx - rr), np.abs(yy - n_ / 2) - (hz - rr)
        dist = np.hypot(np.maximum(dx_, 0), np.maximum(dz_, 0)) + np.minimum(np.maximum(dx_, dz_), 0) - rr      # < 0 inside the hole
        al = (dist > 0).astype(np.float32).reshape(n_, 4, n_, 4).mean((1, 3))
        px = np.zeros((n_, n_, 4), np.float32); px[..., :3] = E("GRID_COL", 0.05); px[..., 3] = al
        img = bpy.data.images.new("cabin_mesh", n_, n_, alpha=True); img.pixels.foreach_set(px.ravel()); img.pack()
        mm = bpy.data.materials.new("cabin_mesh"); mm.use_nodes = True; bb = mm.node_tree.nodes["Principled BSDF"]
        tx = mm.node_tree.nodes.new("ShaderNodeTexImage"); tx.image = img
        mm.node_tree.links.new(tx.outputs["Color"], bb.inputs["Base Color"]); mm.node_tree.links.new(tx.outputs["Alpha"], bb.inputs["Alpha"])
        bb.inputs["Roughness"].default_value = 0.6; mm.blend_method = "BLEND"
        # outline: a rectangle with its two top corners rounded
        ol = [(-hw, z0), (hw, z0)]
        ol += [(hw - rc + rc * math.cos(a_), z1 - rc + rc * math.sin(a_)) for a_ in np.linspace(0, math.pi / 2, 7)]
        ol += [(-hw + rc - rc * math.sin(a_), z1 - rc + rc * math.cos(a_)) for a_ in np.linspace(0, math.pi / 2, 7)]
        bm = bmesh.new(); uvl_ = bm.loops.layers.uv.new("UVMap")
        f_ = bm.faces.new([bm.verts.new((x_, gy, z_)) for x_, z_ in ol])
        for l_ in f_.loops:
            l_[uvl_].uv = (l_.vert.co.x / cw_, l_.vert.co.z / ch_)
        bmesh.ops.triangulate(bm, faces=[f_])
        me_p = bpy.data.meshes.new("cabin_mesh"); bm.to_mesh(me_p); bm.free(); me_p.materials.append(mm)
        pn = bpy.data.objects.new("cabin_mesh", me_p); sc.collection.objects.link(pn)
        bm = bmesh.new()                                # frame tubes round the mesh, a solid panel below it
        for i_ in range(len(ol)):
            (xa, za), (xb, zb_) = ol[i_], ol[(i_ + 1) % len(ol)]
            tube(bm, (xa, gy, za), (xb, gy, zb_), 0.011, seg=8)
        bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((0, gy, (zs + z0) / 2)) @ Matrix.Diagonal((2 * hw, 0.02, z0 - zs, 1)))
        me_g = bpy.data.meshes.new("cabin_frame"); bm.to_mesh(me_g); bm.free(); me_g.materials.append(md)
        gr = bpy.data.objects.new("cabin_frame", me_g); sc.collection.objects.link(gr); parts_.append(gr)
        print(f"mesh partition: {2 * hw:.2f} m wide, {z0:.2f} to {z1:.2f} m up, cells {cw_ * 1000:.0f} x {ch_ * 1000:.0f} mm, "
              f"{(1 - al.mean()) * 100:.0f}% open", flush=True)
    bpy.ops.object.select_all(action="DESELECT")
    for o in parts_:
        o.select_set(True)
    bpy.context.view_layer.objects.active = cab; bpy.ops.object.join(); cab.name = "cabin"
    print(f"cabin built: seats at y {ymid:.2f}, steering wheel on the car's {'right' if side < 0 else 'left'}", flush=True)

for o in sc.objects:
    o.select_set(False)
tris = {o.name: sum(len(p.vertices) - 2 for p in o.data.polygons) for o in sc.objects if o.type == "MESH"}
rig["triangles"] = {"total": sum(tris.values()), "body": tris["body"], "one wheel": tris["wheel_FL"]}
kw = dict(filepath=OUT, export_format="GLB", export_normals=True)
if os.environ.get("WEBP", "1") == "1":
    kw.update(export_image_format="WEBP", export_image_quality=88)
bpy.ops.export_scene.gltf(**kw)
rig["bytes"] = os.path.getsize(OUT)
json.dump(rig, open(OUT[:-4] + ".json", "w"), indent=1)
print("triangles", rig["triangles"], "bytes", rig["bytes"], flush=True)
print("WROTE", OUT, flush=True)
