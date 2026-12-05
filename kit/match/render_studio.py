"""Render a game car with its own paint from a camera solved against a photo (kit/match camera.json), with a
see-through background and the car's shadow caught on the floor, ready to lay over the photo's background plate.

  Blender -b --python-exit-code 1 -P kit/match/render_studio.py -- <car.glb> <camera.json> <out.png>

The camera comes from kit/match (solve_camera.py + refine_camera.py). Lay the result over the photo's empty studio
with kit/match/pair.py. Every setting below is optional.

Settings (environment):
  WIDTH=2048 HEIGHT=1152 SAMPLES=128
  HDRI=<path.hdr> or plain  ENV=0.6 (its strength)  TOP=900 (big soft overhead light, W)  KEY=250 (soft front key, W)
  EXPOSURE=-0.5  CLEARCOAT=0.6 (extra gloss over painted body parts; 0 = as baked)
  VIEW=AgX or Standard (plain colour response; use with HDRI from kit/match/env_from_photo.py)
  NORMAL_K=1 (strength of the baked bump detail)  DARK=1 (multiply the baked colour)  FLAT=<0-1> (plain colour instead of the baked one)
  SPLIT_MASK=<mask png> with FLAT: two finishes seen through the camera. White in the mask = body paint (FLAT,
                BASE_R, clear coat); black = matte trim (TRIM=0.02 colour, TRIM_R=0.6 roughness, TRIM_SPEC=0.15 mirror strength): plastics, rubber
  CAR_MASK=1    also write <out>_car.png: the car without its floor shadow, so kit/match/pair.py can tell the two apart
  LINE_MASK=<mask png> with SPLIT_MASK: panel lines (door gaps, shut lines) drawn dark onto the paint where the
                mask is white; LINE_K=0.9 how dark
  TONE=lo,hi[,black,white]  stretch the baked colour: lo and darker become black (0.02), hi and brighter become
                white (0.85). For generated textures whose glass and black plastics came out grey
  PROJECT=<photo> PMASK=<mask png>  the photo seen through the camera, laid on where the mask is white
  WHEEL_FLAT WHEEL_R WHEEL_M WHEEL_SPEC  rim colour, roughness, metalness and mirror strength (0.5; lower = blacker)
  TYRE_R TYRE_SPEC  the tyres' own roughness (0.75) and mirror strength (default = WHEEL_SPEC)
  BACKDROP=<strength> BACKDROP_D=7 BACKDROP_ONLY=<name prefix>  bright back wall seen only in reflections,
                optionally lighting only some objects
  BACKDROP_SPOT=left,height,width,tall[,floor]  the wall is lit as a soft patch instead of evenly: its centre is
                <left> m to the camera's left of the car and <height> m up; it fades over <width> and <tall> m
                (measure these from the photo's empty background); <floor> = brightness far from the patch (0.05)
  EMASK=<mask png>  where white, show the photo's own pixels unlit (prints such as a windscreen banner)
  GLASS=<json> GMASK=<png> GLASS_TINT GLASS_OUT  glass panes from window outlines drawn on the photo
  LIGHTS=strips: narrow strip softboxes + black cards (TOP TOP_W TOP_L FRONT RIM WORLD CARD_D); BASE_R COAT_IOR CC_R paint
  LIGHTS=studio FRONT RIM  dark room with softboxes; SMOOTH_N (shade from a smoothed copy: made it worse on Tripo cars)
"""
import json, math, os, sys
import bpy, bmesh
from mathutils import Matrix, Vector

CAR, CAM, OUT = sys.argv[sys.argv.index("--") + 1:][:3]
E = lambda k, d: float(os.environ.get(k, d))
W, H, SAMPLES = int(E("WIDTH", 2048)), int(E("HEIGHT", 1152)), int(E("SAMPLES", 128))
HDRI = os.environ.get("HDRI", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "out", "cache", "autoshop_01_4k.hdr"))

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
bpy.ops.import_scene.gltf(filepath=CAR)
meshes = [o for o in sc.objects if o.type == "MESH"]

CC = E("CLEARCOAT", 0.6)
DARK = E("DARK", 1.0)                       # multiply the baked colour (deeper paint)
FLAT = float(os.environ["FLAT"]) if "FLAT" in os.environ else None
PROJ, PMASK = os.environ.get("PROJECT"), os.environ.get("PMASK")
pimg = bpy.data.images.load(PROJ) if PROJ else None
mimg = bpy.data.images.load(PMASK) if PMASK else None
if mimg:
    mimg.colorspace_settings.name = "Non-Color"
smimg = bpy.data.images.load(os.environ["SPLIT_MASK"]) if os.environ.get("SPLIT_MASK") else None
if smimg:
    smimg.colorspace_settings.name = "Non-Color"
lmimg = bpy.data.images.load(os.environ["LINE_MASK"]) if os.environ.get("LINE_MASK") else None
if lmimg:
    lmimg.colorspace_settings.name = "Non-Color"
emimg = bpy.data.images.load(os.environ["EMASK"]) if os.environ.get("EMASK") else None
if emimg:
    emimg.colorspace_settings.name = "Non-Color"
done = set()
for o in meshes:
    for slot in o.material_slots:
        m = slot.material
        if not m or not m.use_nodes or m.name in done:
            continue
        done.add(m.name)
        if m.name.startswith("keep_"):                 # code-built metal parts keep their own finish
            continue
        nt = m.node_tree
        b = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if not b:
            continue
        wheel = o.name.startswith("wheel")
        for n in nt.nodes:
            if n.type == "NORMAL_MAP":
                n.inputs["Strength"].default_value = E("NORMAL_K", 1.0)
        if "Coat Weight" in b.inputs and not wheel:
            b.inputs["Coat Weight"].default_value = CC
            b.inputs["Coat Roughness"].default_value = E("CC_R", 0.06)
        src = b.inputs["Base Color"].links[0].from_socket if b.inputs["Base Color"].is_linked else None
        mul = nt.nodes.new("ShaderNodeMix"); mul.data_type = "RGBA"; mul.blend_type = "MULTIPLY"
        mul.inputs["Factor"].default_value = 1.0
        if src:
            nt.links.new(src, mul.inputs[6])
        else:
            mul.inputs[6].default_value = b.inputs["Base Color"].default_value
        d = DARK if not wheel else 1.0
        mul.inputs[7].default_value = (d, d, d, 1)
        out = mul.outputs[2]
        if os.environ.get("TONE") and not wheel:       # stretch the baked colour: "lo,hi[,black,white]"
            tn = [float(v) for v in os.environ["TONE"].split(",")] + [0.02, 0.85]
            cv = nt.nodes.new("ShaderNodeRGBCurve"); cv.mapping.extend = "HORIZONTAL"; cm = cv.mapping.curves[3]
            cm.points[0].location = (tn[0], tn[2]); cm.points[1].location = (tn[1], tn[3]); cv.mapping.update()
            nt.links.new(out, cv.inputs["Color"]); out = cv.outputs["Color"]
        if FLAT is not None:                # one plain colour under the projected livery
            fv = E("WHEEL_FLAT", FLAT) if wheel else FLAT
            if m.name.startswith("wheel_tyre"):
                fv = E("TYRE_FLAT", 0.018)
            rgb = nt.nodes.new("ShaderNodeRGB"); rgb.outputs[0].default_value = (fv, fv, fv * 1.05, 1)
            out = rgb.outputs[0]
            for k in ("Roughness", "Metallic"):
                for l in list(b.inputs[k].links):
                    nt.links.remove(l)
            b.inputs["Metallic"].default_value = E("WHEEL_M", 0.0) if wheel and not m.name.startswith("wheel_tyre") else 0.0
            b.inputs["Roughness"].default_value = E("WHEEL_R", 0.6) if wheel else E("BASE_R", 0.32)
            if m.name.startswith("wheel_tyre"):
                b.inputs["Roughness"].default_value = E("TYRE_R", 0.75)
            if wheel and "Specular IOR Level" in b.inputs:      # how strongly rubber and rims mirror the room
                ws = E("WHEEL_SPEC", 0.5)
                b.inputs["Specular IOR Level"].default_value = E("TYRE_SPEC", ws) if m.name.startswith("wheel_tyre") else ws
            if not wheel and "Coat IOR" in b.inputs:
                b.inputs["Coat IOR"].default_value = E("COAT_IOR", 1.5)
            if smimg and not wheel:             # two finishes: body paint where the mask is white, matte trim elsewhere
                tcs = nt.nodes.new("ShaderNodeTexCoord")
                ts = nt.nodes.new("ShaderNodeTexImage"); ts.image = smimg; ts.extension = "EXTEND"
                nt.links.new(tcs.outputs["Window"], ts.inputs["Vector"])
                tv = E("TRIM", 0.02)
                mc = nt.nodes.new("ShaderNodeMix"); mc.data_type = "RGBA"
                nt.links.new(ts.outputs["Color"], mc.inputs["Factor"])
                mc.inputs[6].default_value = (tv, tv, tv, 1); nt.links.new(out, mc.inputs[7]); out = mc.outputs[2]
                if lmimg:                       # panel lines seen in the photo, drawn dark onto the paint
                    tl = nt.nodes.new("ShaderNodeTexImage"); tl.image = lmimg; tl.extension = "EXTEND"
                    nt.links.new(tcs.outputs["Window"], tl.inputs["Vector"])
                    lk = nt.nodes.new("ShaderNodeMath"); lk.operation = "MULTIPLY"; lk.inputs[1].default_value = E("LINE_K", 0.9)
                    nt.links.new(tl.outputs["Color"], lk.inputs[0])
                    ml = nt.nodes.new("ShaderNodeMix"); ml.data_type = "RGBA"
                    nt.links.new(lk.outputs[0], ml.inputs["Factor"])
                    nt.links.new(out, ml.inputs[6]); ml.inputs[7].default_value = (0.04, 0.04, 0.045, 1); out = ml.outputs[2]
                mrg = nt.nodes.new("ShaderNodeMix"); mrg.data_type = "FLOAT"
                nt.links.new(ts.outputs["Color"], mrg.inputs[0])
                mrg.inputs[2].default_value = E("TRIM_R", 0.6); mrg.inputs[3].default_value = E("BASE_R", 0.32)
                nt.links.new(mrg.outputs[0], b.inputs["Roughness"])
                if "Specular IOR Level" in b.inputs:     # matte trim mirrors the room far less than paint does
                    msp = nt.nodes.new("ShaderNodeMix"); msp.data_type = "FLOAT"
                    nt.links.new(ts.outputs["Color"], msp.inputs[0])
                    msp.inputs[2].default_value = E("TRIM_SPEC", 0.15); msp.inputs[3].default_value = 0.5
                    nt.links.new(msp.outputs[0], b.inputs["Specular IOR Level"])
                if "Coat Weight" in b.inputs:
                    cw = nt.nodes.new("ShaderNodeMath"); cw.operation = "MULTIPLY"; cw.inputs[1].default_value = CC
                    nt.links.new(ts.outputs["Color"], cw.inputs[0]); nt.links.new(cw.outputs[0], b.inputs["Coat Weight"])
        if pimg:
            tc = nt.nodes.new("ShaderNodeTexCoord")
            ti = nt.nodes.new("ShaderNodeTexImage"); ti.image = pimg; ti.extension = "CLIP"
            tm = nt.nodes.new("ShaderNodeTexImage"); tm.image = mimg; tm.extension = "CLIP"
            nt.links.new(tc.outputs["Window"], ti.inputs["Vector"]); nt.links.new(tc.outputs["Window"], tm.inputs["Vector"])
            mix = nt.nodes.new("ShaderNodeMix"); mix.data_type = "RGBA"
            nt.links.new(tm.outputs["Color"], mix.inputs["Factor"])
            nt.links.new(out, mix.inputs[6]); nt.links.new(ti.outputs["Color"], mix.inputs[7])
            out = mix.outputs[2]
        nt.links.new(out, b.inputs["Base Color"])
        if pimg and os.environ.get("EMASK"):        # prints shown exactly as photographed (no gloss on them)
            te = nt.nodes.new("ShaderNodeTexImage"); te.image = emimg; te.extension = "CLIP"
            nt.links.new(tc.outputs["Window"], te.inputs["Vector"])
            em = nt.nodes.new("ShaderNodeEmission"); nt.links.new(ti.outputs["Color"], em.inputs["Color"])
            em.inputs["Strength"].default_value = E("EMIT", 1.0)
            mo = nt.nodes["Material Output"]; prev = mo.inputs["Surface"].links[0].from_socket
            ms = nt.nodes.new("ShaderNodeMixShader"); nt.links.new(te.outputs["Color"], ms.inputs["Fac"])
            nt.links.new(prev, ms.inputs[1]); nt.links.new(em.outputs["Emission"], ms.inputs[2])
            nt.links.new(ms.outputs["Shader"], mo.inputs["Surface"])

pts = [o.matrix_world @ v.co for o in meshes for v in o.data.vertices]
lo = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
C = (lo + hi) / 2
L = max(hi.x - lo.x, hi.y - lo.y)

fl = bpy.data.meshes.new("floor")
fl.from_pydata([(-60, -60, lo.z), (60, -60, lo.z), (60, 60, lo.z), (-60, 60, lo.z)], [], [(0, 1, 2, 3)])
fo = bpy.data.objects.new("floor", fl); sc.collection.objects.link(fo); fo.is_shadow_catcher = True
fmat = bpy.data.materials.new("floor"); fmat.use_nodes = True          # what reflections see: dark matte floor
fmat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (E("FLOOR", 0.035),) * 3 + (1,)
fmat.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = E("FLOOR_R", 0.6)
fl.materials.append(fmat)

wd = bpy.data.worlds.new("w"); sc.world = wd; wd.use_nodes = True
bg = wd.node_tree.nodes["Background"]; bg.inputs["Strength"].default_value = E("ENV", 0.6)
if HDRI != "plain":
    env = wd.node_tree.nodes.new("ShaderNodeTexEnvironment"); env.image = bpy.data.images.load(HDRI)
    wd.node_tree.links.new(env.outputs["Color"], bg.inputs["Color"])
else:                                        # plain studio: even grey all round
    bg.inputs["Color"].default_value = (0.5, 0.5, 0.5, 1)


def area(name, loc, size, energy):
    Lt = bpy.data.lights.new(name, "AREA"); Lt.shape = "RECTANGLE"; Lt.size, Lt.size_y = size; Lt.energy = energy
    ob = bpy.data.objects.new(name, Lt); sc.collection.objects.link(ob); ob.location = loc
    ob.rotation_euler = (C - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    return ob


if os.environ.get("LIGHTS") != "strips":
    area("top", (C.x, C.y, C.z + 4.5), (L * 1.1, L * 0.6), E("TOP", 900))

c = json.load(open(CAM))
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam")); sc.collection.objects.link(cam); sc.camera = cam
cam.data.sensor_fit = "HORIZONTAL"; cam.data.sensor_width = c.get("sensor_width_mm", 36); cam.data.lens = c["lens_mm"]
M = Matrix(c["rotation_matrix"]).to_4x4(); M.translation = Vector(c["location"]); cam.matrix_world = M
cam.data.clip_end = 1000
to_cam = (cam.location - C); to_cam.z = 0; to_cam.normalize()
area("key", C + to_cam * (L * 1.2) + Vector((0, 0, 2.5)), (3, 2), E("KEY", 250))

dg = bpy.context.evaluated_depsgraph_get()

# Smooth reflections: shade the body from a smoothed copy of itself (outline and detail stay, lumps stop
# breaking up the reflections).
SM = int(E("SMOOTH_N", 0))
if SM:
    for o in [o for o in meshes if o.name.startswith("body")]:
        cp = o.copy(); cp.data = o.data.copy(); cp.name = o.name + "_smooth"; sc.collection.objects.link(cp)
        import bmesh
        bw = bmesh.new(); bw.from_mesh(cp.data)          # the file is split at texture seams: weld first
        bmesh.ops.remove_doubles(bw, verts=bw.verts, dist=E("WELD", 0.002)); bw.to_mesh(cp.data); bw.free()
        md = cp.modifiers.new("ls", "LAPLACIANSMOOTH"); md.iterations = SM; md.lambda_factor = E("SMOOTH_L", 0.8)
        md.use_volume_preserve = True; md.use_normalized = True
        bpy.context.view_layer.update()
        ev = cp.evaluated_get(bpy.context.evaluated_depsgraph_get())
        cp.data = bpy.data.meshes.new_from_object(ev); cp.modifiers.clear()
        cp.hide_render = True; cp.hide_viewport = False
        dt = o.modifiers.new("dt", "DATA_TRANSFER"); dt.object = cp
        dt.use_loop_data = True; dt.data_types_loops = {"CUSTOM_NORMAL"}; dt.loop_mapping = "POLYINTERP_NEAREST"
        dt.mix_factor = E("SMOOTH_MIX", 1.0)
    dg = bpy.context.evaluated_depsgraph_get()

# Clean surface: shade the body from Tripo's retopologised copy (smooth quads), only where the copy lies
# within RETOPO_D metres of the body, so openings and sharp parts keep their own shading.
RT = os.environ.get("RETOPO")
if RT:
    before = set(sc.objects)
    bpy.ops.import_scene.gltf(filepath=RT)
    rts = [o for o in sc.objects if o not in before and o.type == "MESH"]
    for r in rts:
        sd = r.modifiers.new("sd", "SUBSURF"); sd.levels = sd.render_levels = int(E("RETOPO_SUB", 2))
        r.hide_render = True
    bpy.context.view_layer.update()
    rlo = Vector((1e9,) * 3); rhi = Vector((-1e9,) * 3)
    for r in rts:
        for v in r.data.vertices:
            p = r.matrix_world @ v.co; rlo = Vector(map(min, rlo, p)); rhi = Vector(map(max, rhi, p))
    print("retopo box", tuple(round(x, 3) for x in rlo), tuple(round(x, 3) for x in rhi), "car box", tuple(round(x, 3) for x in lo), tuple(round(x, 3) for x in hi), flush=True)
    zmin = E("RETOPO_ZMIN", -1.0)                   # only the upper body (bonnet, wings, roof, doors)
    for o in [o for o in meshes if o.name.startswith("body")]:
        vg = o.vertex_groups.new(name="clean")
        up = [v.index for v in o.data.vertices if (o.matrix_world @ v.co).z >= zmin]
        vg.add(up, 1.0, "REPLACE")
        for r in rts:
            dt = o.modifiers.new("rt", "DATA_TRANSFER"); dt.object = r; dt.vertex_group = "clean"
            dt.use_loop_data = True; dt.data_types_loops = {"CUSTOM_NORMAL"}; dt.loop_mapping = "POLYINTERP_NEAREST"
            dt.use_max_distance = True; dt.max_distance = E("RETOPO_D", 0.015)
    dg = bpy.context.evaluated_depsgraph_get()

# Glass: panes across the window openings, from outlines drawn on the photo (pixel polygons, photo size).
GLASS = os.environ.get("GLASS")
if GLASS:
    gj = json.load(open(GLASS)); PW, PH = gj["width"], gj["height"]
    R = cam.matrix_world.to_3x3(); O = cam.matrix_world.translation
    sw = cam.data.sensor_width; f = cam.data.lens
    gm = bpy.data.materials.new("glass"); gm.use_nodes = True; nt = gm.node_tree
    gb = nt.nodes["Principled BSDF"]
    t_ = E("GLASS_TINT", 0.5); gb.inputs["Base Color"].default_value = (t_, t_ * 1.02, t_ * 1.06, 1); gb.inputs["Roughness"].default_value = 0.0
    gb.inputs["Transmission Weight"].default_value = 1.0; gb.inputs["IOR"].default_value = 1.5
    if pimg:                                   # stickers on the glass (the windscreen banner) from the photo
        tc = nt.nodes.new("ShaderNodeTexCoord")
        ti = nt.nodes.new("ShaderNodeTexImage"); ti.image = pimg; ti.extension = "CLIP"
        tk = nt.nodes.new("ShaderNodeTexImage"); tk.image = bpy.data.images.load(os.environ["GMASK"]); tk.extension = "CLIP"
        tk.image.colorspace_settings.name = "Non-Color"
        for t in (ti, tk):
            nt.links.new(tc.outputs["Window"], t.inputs["Vector"])
        st = nt.nodes.new("ShaderNodeEmission"); nt.links.new(ti.outputs["Color"], st.inputs["Color"])
        st.inputs["Strength"].default_value = E("STICKER", 0.9)
        ms = nt.nodes.new("ShaderNodeMixShader"); nt.links.new(tk.outputs["Color"], ms.inputs["Fac"])
        nt.links.new(gb.outputs["BSDF"], ms.inputs[1]); nt.links.new(st.outputs["Emission"], ms.inputs[2])
        nt.links.new(ms.outputs["Shader"], nt.nodes["Material Output"].inputs["Surface"])
    import bmesh
    for name, poly in gj["panes"].items():
        pts = []
        for i in range(len(poly)):
            (u0, v0), (u1, v1) = poly[i], poly[(i + 1) % len(poly)]
            n = max(1, int(math.hypot(u1 - u0, v1 - v0) / 12))
            for k in range(n):
                u = u0 + (u1 - u0) * k / n; v = v0 + (v1 - v0) * k / n
                d = R @ Vector(((u / PW - 0.5) * sw, -(v / PH - 0.5) * sw * PH / PW, -f))
                hit, loc, nrm, *_ = sc.ray_cast(dg, O, d.normalized())
                if hit:
                    pts.append(loc - d.normalized() * E("GLASS_OUT", 0.004))
        if len(pts) < 3:
            print("glass pane", name, "found no frame"); continue
        bm = bmesh.new(); vs = [bm.verts.new(p) for p in pts]
        fc = bm.faces.new(vs); bmesh.ops.triangulate(bm, faces=[fc], quad_method="BEAUTY", ngon_method="BEAUTY")
        bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=2, use_grid_fill=True)
        inner = [v for v in bm.verts if not v.is_boundary]          # smooth the pane, keep its edge on the frame
        for _ in range(int(E("GLASS_SMOOTH", 30))):
            bmesh.ops.smooth_vert(bm, verts=inner, factor=0.5, use_axis_x=True, use_axis_y=True, use_axis_z=True)
        for gf in bm.faces:
            gf.smooth = True
        me = bpy.data.meshes.new("glass_" + name); bm.to_mesh(me); bm.free()
        go = bpy.data.objects.new("glass_" + name, me); sc.collection.objects.link(go); me.materials.append(gm)
        if "glass" not in bpy.data.collections:
            gcol = bpy.data.collections.new("glass"); sc.collection.children.link(gcol)
        bpy.data.collections["glass"].objects.link(go)
        print("glass pane", name, len(pts), "points", flush=True)

if os.environ.get("LIGHTS") == "strips":      # dark room, narrow strip softboxes and black cards (Gemini's lookdev notes)
    bg.inputs["Color"].default_value = (E("WORLD", 0.005),) * 3 + (1,)
    if "HORIZON" in os.environ:                # room bright at car height, darker overhead (WORLD = overhead)
        wn = wd.node_tree; tcw = wn.nodes.new("ShaderNodeTexCoord"); sep = wn.nodes.new("ShaderNodeSeparateXYZ")
        mr = wn.nodes.new("ShaderNodeMapRange"); mr.inputs["From Min"].default_value = 0.0
        mr.inputs["From Max"].default_value = E("HORIZON_SPAN", 0.5)
        mr.inputs["To Min"].default_value = E("HORIZON", 0.4); mr.inputs["To Max"].default_value = E("WORLD", 0.05)
        wn.links.new(tcw.outputs["Generated"], sep.inputs["Vector"]); wn.links.new(sep.outputs["Z"], mr.inputs["Value"])
        wn.links.new(mr.outputs["Result"], bg.inputs["Color"])
    to_cam3 = (cam.location - C); to_cam3.z = 0; to_cam3.normalize()
    side = to_cam3.cross(Vector((0, 0, 1))).normalized()          # camera-left
    t = area("top", (C.x, C.y, C.z + 4.0), (E("TOP_W", 1.2), E("TOP_L", 6.0)), E("TOP", 500))
    t.rotation_euler = (0, 0, 0)                                  # straight down, long side along the car
    t.location += to_cam3 * E("TOP_TOWARD", 0.6); t.location.y += E("TOP_Y", 0)      # TOP_Y: slide it along the car (metres)
    area("front_box", C + to_cam3 * (L * E("FRONT_DIST", 1.1)) + side * E("FRONT_SIDE", 2.5) + Vector((0, 0, E("FRONT_Z", 1.2))),
         (E("FRONT_W", 2.5), E("FRONT_H", 0.8)), E("FRONT", 60))
    area("rim_strip", C - to_cam3 * (L * 0.7) + Vector((0, 0, E("RIM_Z", 1.0))), (E("RIM_W", L * 0.9), E("RIM_H", 0.4)), E("RIM", 280))
    if E("SIDE", 0) > 0:                       # big low soft box on the camera's side of the car, parallel to the flank
        flank = Vector((1 if cam.location.x > C.x else -1, 0, 0))
        sb = area("side_box", C + flank * E("SIDE_D", 4.5) + Vector((0, E("SIDE_Y", 0), E("SIDE_Z", 1.3) - C.z)),
                  (E("SIDE_W", 6.0), E("SIDE_H", 2.2)), E("SIDE", 140))
        sb.rotation_euler = (-flank).to_track_quat("-Z", "Z").to_euler()
        sb.rotation_euler.rotate_axis("X", math.radians(-E("SIDE_TILT", 10)) * (1 if flank.x > 0 else -1))
    if os.environ.get("SOFT") == "1":          # soft boxes with feathered edges: emissive planes instead of hard-edged lamps
        bpy.context.view_layer.update()
        for o in [o for o in sc.objects if o.type == "LIGHT" and o.data.type == "AREA" and o.data.energy > 0]:
            w, h = o.data.size, o.data.size_y; mw_ = o.matrix_world.copy(); nm, pw = o.name, o.data.energy
            bpy.data.objects.remove(o, do_unlink=True)
            me_ = bpy.data.meshes.new(nm)
            me_.from_pydata([(-w / 2, -h / 2, 0), (w / 2, -h / 2, 0), (w / 2, h / 2, 0), (-w / 2, h / 2, 0)], [], [(0, 1, 2, 3)])
            uv = me_.uv_layers.new(); [setattr(uv.data[i], "uv", c_) for i, c_ in enumerate(((0, 0), (1, 0), (1, 1), (0, 1)))]
            ob_ = bpy.data.objects.new(nm, me_); sc.collection.objects.link(ob_); ob_.matrix_world = mw_
            bm2 = bmesh.new(); bm2.from_mesh(me_); bmesh.ops.reverse_faces(bm2, faces=bm2.faces); bm2.to_mesh(me_); bm2.free()
            mt = bpy.data.materials.new(nm + "_soft"); mt.use_nodes = True; nn = mt.node_tree.nodes; ln = mt.node_tree.links
            nn.remove(nn["Principled BSDF"]); em = nn.new("ShaderNodeEmission")
            tc_ = nn.new("ShaderNodeTexCoord"); sp = nn.new("ShaderNodeSeparateXYZ"); ln.new(tc_.outputs["UV"], sp.inputs["Vector"])
            fe = E("FEATHER", 0.25); prod = None
            for ax in ("X", "Y"):
                a_ = nn.new("ShaderNodeMapRange"); a_.interpolation_type = "SMOOTHSTEP"; a_.inputs["From Max"].default_value = fe
                b_ = nn.new("ShaderNodeMapRange"); b_.interpolation_type = "SMOOTHSTEP"
                b_.inputs["From Min"].default_value = 1.0; b_.inputs["From Max"].default_value = 1.0 - fe
                ln.new(sp.outputs[ax], a_.inputs["Value"]); ln.new(sp.outputs[ax], b_.inputs["Value"])
                mu = nn.new("ShaderNodeMath"); mu.operation = "MULTIPLY"; ln.new(a_.outputs[0], mu.inputs[0]); ln.new(b_.outputs[0], mu.inputs[1])
                if prod is None:
                    prod = mu
                else:
                    m2 = nn.new("ShaderNodeMath"); m2.operation = "MULTIPLY"; ln.new(prod.outputs[0], m2.inputs[0]); ln.new(mu.outputs[0], m2.inputs[1]); prod = m2
            k = nn.new("ShaderNodeMath"); k.operation = "MULTIPLY"
            k.inputs[1].default_value = pw / (w * h * math.pi) / (1 - fe) ** 2      # about the lamp's power, spread with the feather
            ln.new(prod.outputs[0], k.inputs[0]); ln.new(k.outputs[0], em.inputs["Strength"])
            ln.new(em.outputs["Emission"], nn["Material Output"].inputs["Surface"])
            me_.materials.append(mt); ob_.visible_camera = False; ob_.visible_shadow = False

    def card(name, loc, size, normal):
        me = bpy.data.meshes.new(name); w, h = size
        me.from_pydata([(-w / 2, 0, -h / 2), (w / 2, 0, -h / 2), (w / 2, 0, h / 2), (-w / 2, 0, h / 2)], [], [(0, 1, 2, 3)])
        ob = bpy.data.objects.new(name, me); sc.collection.objects.link(ob); ob.location = loc
        ob.rotation_euler = Vector(normal).to_track_quat("-Y", "Z").to_euler()
        mt = bpy.data.materials.new(name); mt.use_nodes = True
        pb = mt.node_tree.nodes["Principled BSDF"]; pb.inputs["Base Color"].default_value = (0, 0, 0, 1)
        pb.inputs["Roughness"].default_value = 1.0; pb.inputs["Specular IOR Level"].default_value = 0.0
        me.materials.append(mt); ob.visible_camera = False; ob.visible_shadow = False
    # flank card: between camera and the near side of the car, only seen in reflections
    if os.environ.get("CARDS", "1") == "1": card("card_flank", C + to_cam3 * E("CARD_D", 3.2) + Vector((0, 0, 0.9)), (9.0, 2.4), -to_cam3)
    fwd = Vector((0, -1, 0))                                       # nose points to -Y
    if "BACKDROP" in os.environ:               # the studio's bright back wall, seen only in reflections
        bw = bpy.data.meshes.new("backdrop"); ww, hh = 30.0, 9.0
        bw.from_pydata([(-ww / 2, 0, 0), (ww / 2, 0, 0), (ww / 2, 0, hh), (-ww / 2, 0, hh)], [], [(0, 1, 2, 3)])
        bo = bpy.data.objects.new("backdrop", bw); sc.collection.objects.link(bo)
        bo.location = C - to_cam3 * E("BACKDROP_D", 7.0); bo.location.z = lo.z
        bo.rotation_euler = (to_cam3).to_track_quat("-Y", "Z").to_euler()
        bm_ = bpy.data.materials.new("backdrop"); bm_.use_nodes = True; bn = bm_.node_tree.nodes
        em_ = bn.new("ShaderNodeEmission"); em_.inputs["Strength"].default_value = E("BACKDROP", 1.0)
        bm_.node_tree.links.new(em_.outputs["Emission"], bn["Material Output"].inputs["Surface"])
        if os.environ.get("BACKDROP_SPOT"):        # a lit patch on the wall, fading out: "left,height,width,tall[,floor]" (metres)
            sp_ = [float(v) for v in os.environ["BACKDROP_SPOT"].split(",")]
            cx_, cz_, sx_, sz_ = sp_[:4]; amb_ = sp_[4] if len(sp_) > 4 else 0.05
            bl_ = bm_.node_tree.links; geo_ = bn.new("ShaderNodeNewGeometry")
            def axis_(vec, centre, sigma):
                d_ = bn.new("ShaderNodeVectorMath"); d_.operation = "DOT_PRODUCT"; d_.inputs[1].default_value = vec
                bl_.new(geo_.outputs["Position"], d_.inputs[0])
                a_ = bn.new("ShaderNodeMath"); a_.operation = "SUBTRACT"; a_.inputs[1].default_value = centre; bl_.new(d_.outputs["Value"], a_.inputs[0])
                q_ = bn.new("ShaderNodeMath"); q_.operation = "POWER"; q_.inputs[1].default_value = 2.0; bl_.new(a_.outputs[0], q_.inputs[0])
                r_ = bn.new("ShaderNodeMath"); r_.operation = "DIVIDE"; r_.inputs[1].default_value = 2 * sigma * sigma; bl_.new(q_.outputs[0], r_.inputs[0])
                return r_
            ax_ = axis_(tuple(side), float(Vector(C).dot(side)) + cx_, sx_); az_ = axis_((0, 0, 1), lo.z + cz_, sz_)
            su_ = bn.new("ShaderNodeMath"); su_.operation = "ADD"; bl_.new(ax_.outputs[0], su_.inputs[0]); bl_.new(az_.outputs[0], su_.inputs[1])
            ng_ = bn.new("ShaderNodeMath"); ng_.operation = "MULTIPLY"; ng_.inputs[1].default_value = -1.0; bl_.new(su_.outputs[0], ng_.inputs[0])
            ex_ = bn.new("ShaderNodeMath"); ex_.operation = "EXPONENT"; bl_.new(ng_.outputs[0], ex_.inputs[0])
            mr_ = bn.new("ShaderNodeMapRange"); mr_.inputs["To Min"].default_value = amb_ * E("BACKDROP", 1.0)
            mr_.inputs["To Max"].default_value = E("BACKDROP", 1.0); bl_.new(ex_.outputs[0], mr_.inputs["Value"])
            bl_.new(mr_.outputs["Result"], em_.inputs["Strength"])
        bw.materials.append(bm_); bo.visible_camera = False; bo.visible_shadow = False
        if os.environ.get("BACKDROP_ONLY"):        # light only objects whose name starts with this (e.g. a rebuilt sill)
            bpy.context.view_layer.update()
            rc = bpy.data.collections.new("backdrop_recv"); bo.light_linking.receiver_collection = rc
            for o_ in sc.objects:
                if o_.type == "MESH" and o_.name.startswith(os.environ["BACKDROP_ONLY"]):
                    rc.objects.link(o_)
    if os.environ.get("CARDS", "1") == "1": card("card_front", C + fwd * (L * 0.5 + 2.5) + Vector((0, 0, 0.5)), (4.0, 1.2), -fwd)

if os.environ.get("LIGHTS") == "studio":      # dark room, big softboxes that show in the paint
    bg.inputs["Color"].default_value = (0.03, 0.03, 0.032, 1)
    to_cam3 = (cam.location - C).normalized()
    side = to_cam3.cross(Vector((0, 0, 1))).normalized()
    area("front_box", C + to_cam3 * (L * 1.0) + Vector((0, 0, 3.2)) - side * 1.5, (4.5, 2.2), E("FRONT", 600))
    area("rim_strip", C - to_cam3 * (L * 0.8) + Vector((0, 0, 2.6)), (L * 1.2, 0.6), E("RIM", 400))

if "glass" in bpy.data.collections and os.environ.get("GLASS_NO_TOP", "1") == "1":   # keep the big softboxes out of the glass
    for o in sc.objects:
        if o.type in ("LIGHT", "MESH") and o.name in ("top", "front_box"):
            o.light_linking.receiver_collection = bpy.data.collections.new(o.name + "_recv")
            rc = o.light_linking.receiver_collection
            rc.children.link(bpy.data.collections["glass"])
            rc.collection_children[0].light_linking.link_state = "EXCLUDE"
            for ob in sc.objects:
                if ob.type == "MESH" and not ob.name.startswith("glass"):
                    rc.objects.link(ob)

sc.render.engine = "CYCLES"; sc.cycles.device = "CPU"; sc.cycles.samples = SAMPLES; sc.cycles.use_denoising = True
sc.render.film_transparent = True
sc.render.resolution_x, sc.render.resolution_y = W, H
if os.environ.get("VIEW", "AgX") == "Standard":   # plain response: use with a light map rebuilt by env_from_photo.py
    sc.view_settings.view_transform = "Standard"; sc.view_settings.look = "None"
else:
    sc.view_settings.view_transform = "AgX"; sc.view_settings.look = "AgX - Medium High Contrast"
sc.view_settings.exposure = E("EXPOSURE", -0.5)
sc.render.image_settings.color_mode = "RGBA"
sc.render.filepath = OUT
if os.environ.get("SAVE_BLEND"):                 # save the scene to open in Blender instead of rendering
    bpy.ops.wm.save_as_mainfile(filepath=os.environ["SAVE_BLEND"])
    print("SAVED", os.environ["SAVE_BLEND"], flush=True); sys.exit(0)
bpy.ops.render.render(write_still=True)
print("WROTE", OUT, flush=True)
if os.environ.get("CAR_MASK") == "1":            # the car alone, without its floor shadow: <out>_car.png (its alpha = the car)
    fo.hide_render = True; sc.cycles.samples = 8
    sc.render.filepath = OUT[:-4] + "_car.png"
    bpy.ops.render.render(write_still=True)
    print("WROTE", sc.render.filepath, flush=True)
