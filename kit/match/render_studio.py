"""Render a game car with its own paint from a camera solved against a photo (kit/match camera.json), with a
see-through background and the car's shadow caught on the floor, ready to lay over the photo's background plate.

  Blender -b --python-exit-code 1 -P kit/match/render_studio.py -- <car.glb> <camera.json> <out.png>

The camera comes from kit/match (solve_camera.py + refine_camera.py). Lay the result over the photo's empty studio
with kit/match/pair.py. Every setting below is optional.

Settings (environment):
  WIDTH=2048 HEIGHT=1152 SAMPLES=128
  HDRI=<path.hdr> or plain  ENV=0.6 (its strength)  TOP=900 (big soft overhead light, W)  KEY=250 (soft front key, W)
  EXPOSURE=-0.5  CLEARCOAT=0.6 (extra gloss over painted body parts; 0 = as baked)
  NORMAL_K=1 (strength of the baked bump detail)  DARK=1 (multiply the baked colour)  FLAT=<0-1> (plain colour instead of the baked one)
  PROJECT=<photo> PMASK=<mask png>  the photo seen through the camera, laid on where the mask is white
  EMASK=<mask png>  where white, show the photo's own pixels unlit (prints such as a windscreen banner)
  GLASS=<json> GMASK=<png> GLASS_TINT GLASS_OUT  glass panes from window outlines drawn on the photo
  LIGHTS=strips: narrow strip softboxes + black cards (TOP TOP_W TOP_L FRONT RIM WORLD CARD_D); BASE_R COAT_IOR CC_R paint
  LIGHTS=studio FRONT RIM  dark room with softboxes; SMOOTH_N (shade from a smoothed copy: made it worse on Tripo cars)
"""
import json, math, os, sys
import bpy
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
        if FLAT is not None:                # one plain colour under the projected livery
            fv = E("WHEEL_FLAT", FLAT) if wheel else FLAT
            if m.name.startswith("wheel_tyre"):
                fv = E("TYRE_FLAT", 0.018)
            rgb = nt.nodes.new("ShaderNodeRGB"); rgb.outputs[0].default_value = (fv, fv, fv * 1.05, 1)
            out = rgb.outputs[0]
            for k in ("Roughness", "Metallic"):
                for l in list(b.inputs[k].links):
                    nt.links.remove(l)
            b.inputs["Metallic"].default_value = 0.0
            b.inputs["Roughness"].default_value = E("WHEEL_R", 0.6) if wheel else E("BASE_R", 0.32)
            if m.name.startswith("wheel_tyre"):
                b.inputs["Roughness"].default_value = 0.75
            if not wheel and "Coat IOR" in b.inputs:
                b.inputs["Coat IOR"].default_value = E("COAT_IOR", 1.5)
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
    t.location += to_cam3 * E("TOP_TOWARD", 0.6)
    area("front_box", C + to_cam3 * (L * E("FRONT_DIST", 1.1)) + side * E("FRONT_SIDE", 2.5) + Vector((0, 0, E("FRONT_Z", 1.2))),
         (E("FRONT_W", 2.5), E("FRONT_H", 0.8)), E("FRONT", 60))
    area("rim_strip", C - to_cam3 * (L * 0.7) + Vector((0, 0, 1.0)), (L * 0.9, 0.4), E("RIM", 280))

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
        bw.materials.append(bm_); bo.visible_camera = False; bo.visible_shadow = False
    if os.environ.get("CARDS", "1") == "1": card("card_front", C + fwd * (L * 0.5 + 2.5) + Vector((0, 0, 0.5)), (4.0, 1.2), -fwd)

if os.environ.get("LIGHTS") == "studio":      # dark room, big softboxes that show in the paint
    bg.inputs["Color"].default_value = (0.03, 0.03, 0.032, 1)
    to_cam3 = (cam.location - C).normalized()
    side = to_cam3.cross(Vector((0, 0, 1))).normalized()
    area("front_box", C + to_cam3 * (L * 1.0) + Vector((0, 0, 3.2)) - side * 1.5, (4.5, 2.2), E("FRONT", 600))
    area("rim_strip", C - to_cam3 * (L * 0.8) + Vector((0, 0, 2.6)), (L * 1.2, 0.6), E("RIM", 400))

if "glass" in bpy.data.collections and os.environ.get("GLASS_NO_TOP", "1") == "1":   # keep the big softboxes out of the glass
    for o in sc.objects:
        if o.type == "LIGHT" and o.name in ("top", "front_box"):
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
sc.view_settings.view_transform = "AgX"; sc.view_settings.look = "AgX - Medium High Contrast"
sc.view_settings.exposure = E("EXPOSURE", -0.5)
sc.render.image_settings.color_mode = "RGBA"
sc.render.filepath = OUT
if os.environ.get("SAVE_BLEND"):                 # save the scene to open in Blender instead of rendering
    bpy.ops.wm.save_as_mainfile(filepath=os.environ["SAVE_BLEND"])
    print("SAVED", os.environ["SAVE_BLEND"], flush=True); sys.exit(0)
bpy.ops.render.render(write_still=True)
print("WROTE", OUT, flush=True)
