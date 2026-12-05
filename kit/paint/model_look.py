"""Give a generated car a clean all-round look for a game, without relying on its own blurred texture:
  - the body is welded (generated bodies come as thousands of loose pieces, which breaks the shading);
  - paint, trim and glass become plain materials whose edges are CUT INTO THE MESH, so they stay sharp at any
    distance. Paint against trim is read from the model's own colours; glass from a mask drawn on the photo;
  - parts taken from the photo (grille, lights, plate, handles) keep the photo's full sharpness: their faces get
    texture coordinates straight from the solved photo camera, and the photo itself is the texture;
  - the side the photo does not show takes the same from the mirrored point (cars are symmetric).

  Blender -b --python-exit-code 1 -P kit/paint/model_look.py -- <car.glb> <camera.json> <photo.jpg> <out.glb>

Game frame: metres, nose toward -Y, the car's left toward +X, up +Z. Masks are pictures the size of the photo
(white = on), given by environment. Give them a soft edge (brightness = distance to the edge, 0.5 on it, over some
40 pixels each side): the mesh is cut where a mask crosses 0.5, and a hard edge gives a staircase:
  LIT=<png>     parts printed from the photo and lit by the game's lights (grille panel, handles, ...)
  ASIS=<png>    parts shown exactly as photographed, unlit (lamp lenses, number plate)
  GLASS=<png>   glass for certain (inside a window and dark in the photo)
  GLASS_POLY=<png>  whole window outlines: inside these, the model's dark faces and small bright patches (baked
                reflections) also become glass
Other settings:
  WZONE=0.08    how far outside a window outline the photo decides (soft-mask level: 0.5 = on the outline, 0 = 40 px out)
  FLARE=0.008   metres a point over a wheel must stand out of the body side to count as arch flare; FLARES=0 turns this off
  LOOSE=0.1     loose pieces of the body smaller than this (m2) are removed
  LUM_EVEN_END=0  the same evening once more after the shape rules, leaving alone what the photo, the sill line and the
                window surrounds decided
  LUM_EVEN=0    evens the paint/trim answer along the mesh this many times (10 clears torn bits a few centimetres across;
                thin lines such as a roof gutter go too)
  SILL=1        sets the paint's lower edge under the doors as one level line per side (SILL_REACH=0.09 m either side of it)
  LAMP_PATCH=0.02  a pale patch smaller than this (m2) surrounded by a lamp keeps the lamp's own picture
  SPLIT=0.3     colour level (0-1) of the model's own texture that separates paint (lighter) from trim (darker)
  KEEP_SAT=0.35 faces whose own colour is at least this saturated keep the model's texture (tail lamps, indicators)
  PAINT=0.85 PAINT_R=0.3 COAT=0.6   paint colour, roughness, clear coat;  TRIM=0.012 TRIM_R=0.65
  GLASS_ALPHA=0.45 GLASS_TINT=0.03 GLASS_R=0.06   glass: how solid (1 = opaque), its colour, roughness; FLATTEN=1 moves each pane onto one plane (tears where a pane patch runs onto a pillar)
  PAINT_MASK=<png>  the photo's paint mask (white = body paint; soft-edged like the others): where the photo or its mirror
                image sees a point squarely (PAINT_FACING=0.2), it decides paint against trim instead of the model's
                own colours. FLARE_PHOTO=0 switches the arch-flare shape rule off for those points.
                PAINT_VALID=<png> (white = the photo may decide: the car's outline pulled in a little, since the model's
                outline differs slightly); PAINT_EDGE_PX=80 PAINT_EDGE_D=0.3: a point within
                this many photo pixels of a step in the model's depth (metres, seen from the photo) is left to the
                model's own colours; PAINT_RINGS=10 PAINT_BLEND=30 even the model's colours toward the photo
                beside it; PAINT_ISLAND=0.03 m2: smaller photo-made patches the model's own colours contradict go back
  LIT_R=0.85 LIT_SPEC=0.2 ASIS_R=0.9   roughness and specular level of the printed parts, and roughness of the as-photographed ones
  PART_GROW=12  rings of points the photo did not see, next to a photo part, that take their own place in the photo
                (fills grille slots); 0 = off
  PLATE="x,y x,y x,y x,y"   the number plate's corners in the photo (outer edge; top left, top right, bottom right,
                bottom left, photo pixels): the plate is built new as a flat rectangle with the photo on it, and the
                model's own plate under it becomes trim. PLATE_REAR=1 puts a copy on the back (PLATE_REAR_Z = its
                height if the model's own back plate is not found); PLATE_Y = the plate's depth if the photo is head-on.
                PLATE_ON=model (the plate stands on the model's bumper) or photo (at the depth the photo gives, which
                floats where the model's bumper is flatter than the real one); PLATE_THICK=0.012
  BODY=body     name of the body object
"""
import json, os, sys
import bpy, bmesh
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

CAR, CAM, PHOTO, OUT = sys.argv[sys.argv.index("--") + 1:][:4]
E = lambda k, d: float(os.environ.get(k, d))
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=CAR)
sc = bpy.context.scene
body = next(o for o in sc.objects if o.type == "MESH" and o.name == os.environ.get("BODY", "body"))
me = body.data; me.transform(body.matrix_world); body.matrix_world.identity()
old_mat = me.materials[0]
tex = next(n for n in old_mat.node_tree.nodes if n.type == "TEX_IMAGE" and n.outputs["Color"].links and
           n.outputs["Color"].links[0].to_socket.name == "Base Color").image
tw, th = tex.size
px = np.array(tex.pixels[:], np.float32).reshape(th, tw, 4)[..., :3]

# the model's own colour at every face corner
uv = np.empty(len(me.loops) * 2, np.float32); me.uv_layers.active.data.foreach_get("uv", uv); uv = uv.reshape(-1, 2)
ix = np.clip((uv[:, 0] * tw).astype(int), 0, tw - 1); iy = np.clip((uv[:, 1] * th).astype(int), 0, th - 1)
rgb = px[iy, ix]
lum_l = rgb @ np.array([0.2126, 0.7152, 0.0722], np.float32)
sat_l = rgb.max(1) - rgb.min(1)

bm = bmesh.new(); bm.from_mesh(me)
L_lum, L_sat = bm.loops.layers.float.new("lum"), bm.loops.layers.float.new("sat")
i = 0
for f in bm.faces:
    for l in f.loops:
        l[L_lum] = lum_l[i]; l[L_sat] = sat_l[i]; i += 1
n0 = len(bm.verts)
bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
bm.verts.ensure_lookup_table(); bm.normal_update()
print(f"welded {n0} -> {len(bm.verts)} points", flush=True)
# Loose pieces. A generated body often carries stray bits that hang free (a flap behind a wheel, a speck in mid-air).
# Once welded, anything not joined to the body and smaller than LOOSE square metres is removed.
done_ = set(); gone = []
for f0 in bm.faces:
    if f0 in done_:
        continue
    comp_ = [f0]; done_.add(f0); st_ = [f0]
    while st_:
        x_ = st_.pop()
        for e_ in x_.edges:
            for g_ in e_.link_faces:
                if g_ not in done_:
                    done_.add(g_); comp_.append(g_); st_.append(g_)
    a_ = sum(f.calc_area() for f in comp_)
    if a_ < E("LOOSE", 0.1):
        c_ = sum((f.calc_center_median() for f in comp_), Vector()) / len(comp_)
        gone.append((a_, len(comp_), c_)); bmesh.ops.delete(bm, geom=comp_, context="FACES")
for a_, n_, c_ in gone:
    print(f"loose piece removed: {a_:.4f} m2, {n_} faces, round ({c_.x:.2f}, {c_.y:.2f}, {c_.z:.2f})", flush=True)
bm.verts.ensure_lookup_table(); bm.faces.ensure_lookup_table(); bm.verts.index_update(); bm.faces.index_update(); bm.normal_update()

SPLIT_ = E("SPLIT", 0.3)
V = {k: bm.verts.layers.float.new(k) for k in ("lum", "sat", "lit", "asis", "glass", "gpoly", "u", "v", "src", "pm", "own", "pane", "lamp")}
for v in bm.verts:
    ls = v.link_loops
    if ls:
        v[V["lum"]] = sum(l[L_lum] for l in ls) / len(ls); v[V["sat"]] = sum(l[L_sat] for l in ls) / len(ls)
for _ in range(int(E("LUM_SMOOTH", 5))):             # smoothing along the mesh (never in the texture): evens ragged edges
    new = {}
    for v in bm.verts:
        nb = [e.other_vert(v) for e in v.link_edges]
        if nb:
            new[v] = 0.5 * v[V["lum"]] + 0.5 * sum(o[V["lum"]] for o in nb) / len(nb)
    for v, x in new.items():
        v[V["lum"]] = x

# Torn edges. The model's own colours put the paint/trim edge in roughly the right place but ragged, with bits a few
# centimetres across on the wrong side. So the answer itself is smoothed, not the colour: every point is marked paint
# or trim, the marks are averaged along the mesh LUM_EVEN times, and the edge is where the average passes one half.
# Bits smaller than the reach of the averaging vanish and the edge straightens, without drifting to one side
# (smoothing the colour instead moves the edge toward the dark side, because the split level is not midway).
n_even = int(E("LUM_EVEN", 0))
if n_even:
    mark = {v: (1.0 if v[V["lum"]] > SPLIT_ else 0.0) for v in bm.verts}; before_ = dict(mark)
    for _ in range(n_even):
        new = {}
        for v in bm.verts:
            nb = [e.other_vert(v) for e in v.link_edges]
            new[v] = 0.5 * mark[v] + 0.5 * sum(mark[o] for o in nb) / len(nb) if nb else mark[v]
        mark = new
    for v in bm.verts:
        v[V["lum"]] = SPLIT_ + (mark[v] - 0.5)
    print(f"paint/trim marks evened {n_even} times: {sum(1 for v in mark if (mark[v] > 0.5) != (before_[v] > 0.5))} points changed side", flush=True)

def stage(name):
    """With DEBUG_STAGE="x0,x1,y0,y1,z0,z1": how many points in that box are pale (paint) after this rule."""
    if os.environ.get("DEBUG_STAGE"):
        b_ = [float(t) for t in os.environ["DEBUG_STAGE"].split(",")]
        vs_ = [v for v in bm.verts if b_[0] < v.co.x < b_[1] and b_[2] < v.co.y < b_[3] and b_[4] < v.co.z < b_[5]]
        print(f"STAGE {name}: {sum(1 for v in vs_ if v[V['lum']] > SPLIT_)} pale of {len(vs_)} points in the box", flush=True)
        if "LAMPV" in globals() and name.startswith("after the last"):
            sv_ = sorted(v[V["sat"]] for v in vs_)
            print(f"STAGE   of these, marked as lamp: {sum(1 for v in vs_ if v.index in LAMPV)}; colour strength: middle {sv_[len(sv_) // 2]:.2f}, top tenth from {sv_[int(len(sv_) * 0.9)]:.2f}, most {sv_[-1]:.2f}", flush=True)


stage("after the first evening")
ymax = max(v.co.y for v in bm.verts)
rear = [v for v in bm.verts if v.co.y > ymax - 0.45 and v.co.z > 0.9]; rs = set(rear)
for _ in range(int(E("REAR_SMOOTH", 0))):           # the back has no photo: its window edge comes from the model's own
    new = {}                                         # colours alone, so they are evened out more there
    for v in rear:
        nb = [e.other_vert(v) for e in v.link_edges]; nb = [o for o in nb if o in rs]
        if nb:
            new[v] = 0.5 * v[V["lum"]] + 0.5 * sum(o[V["lum"]] for o in nb) / len(nb)
    for v, x in new.items():
        v[V["lum"]] = x

# what the photo's camera sees: every point is projected; a ray test says whether anything is in the way
c = json.load(open(CAM)); R = np.array(c["rotation_matrix"]); O = np.array(c["location"]); f_px = c["f_px"]
IW, IH = c["image"]["width"], c["image"]["height"]
allbm = bmesh.new()
for o in [o for o in sc.objects if o.type == "MESH"]:
    tmp = o.data.copy(); tmp.transform(o.matrix_world); allbm.from_mesh(tmp); bpy.data.meshes.remove(tmp)
tree = BVHTree.FromBMesh(allbm); Ov = Vector(O)


def mask(path):
    if not path:
        return np.zeros((IH, IW), np.float32)
    im = bpy.data.images.load(path); a = np.array(im.pixels[:], np.float32).reshape(im.size[1], im.size[0], -1)[::-1, :, 0]
    assert a.shape == (IH, IW), f"{path} must be the photo's size"
    return a


M = {k: mask(os.environ.get(e)) for k, e in (("lit", "LIT"), ("asis", "ASIS"), ("glass", "GLASS"), ("gpoly", "GLASS_POLY"))}
# Paint against trim from the photo. The model's own colours give a torn edge; the photo's is clean. Where the photo
# (or its mirror image, for the far side) looks at a point squarely enough, the photo's paint mask decides; elsewhere
# (the back, the roof and bonnet tops) the model's own colours still do.
PM = mask(os.environ["PAINT_MASK"]) if os.environ.get("PAINT_MASK") else None
PVAL = mask(os.environ["PAINT_VALID"]) if os.environ.get("PAINT_VALID") else None   # white = the photo may decide here
for v in bm.verts:
    v[V["pm"]] = -1.0


def seen(p, n, slack):
    """(state, photo pixel) of a point. state: "seen"; "hidden" = faces the camera but something stands well in
    front of it (a mirror, a wiper); None = the camera cannot see its side of the car."""
    d = p - Ov; dist = d.length; d /= dist
    facing = n.dot(-d)
    q = (np.array(p) - O) @ R
    x, y = IW / 2 + f_px * q[0] / -q[2], IH / 2 - f_px * q[1] / -q[2]
    if not (1 <= x < IW - 2 and 1 <= y < IH - 2):
        return None, None
    hit = tree.ray_cast(Ov, d, dist + 1.0)
    if hit[0] is None or hit[3] < dist - max(slack, E("NEAR", 0.12)):
        # more than NEAR metres behind what the camera sees. "hidden" only if the thing in front is close (a mirror, a
        # wiper): a point behind the whole car body is simply on the far side
        near_thing = hit[0] is not None and hit[3] > dist - E("HIDE_REACH", 0.6)
        return ("hidden" if facing >= 0.12 and near_thing else None), (x, y)
    if facing < -0.3:
        return None, None
    return "seen", (x, y)                            # on or just behind the seen surface (a grille slot's wall, under a lip)


def read(m, x, y):                                   # between pixels: the masks change smoothly across their edges
    x0, y0 = int(x), int(y); fx, fy = x - x0, y - y0
    return float((m[y0, x0] * (1 - fx) + m[y0, x0 + 1] * fx) * (1 - fy) + (m[y0 + 1, x0] * (1 - fx) + m[y0 + 1, x0 + 1] * fx) * fy)


def by_depth_edge(p, x, y):
    """True if, seen from the photo's camera, the model has a step in depth close to this point (a mirror's outline,
    the car's own outline, a rear corner with the spare wheel behind it). The photo and the model never line up
    exactly, so near such a step the photo's pixel may belong to the other thing."""
    dist = (p - Ov).length; r_ = E("PAINT_EDGE_PX", 80); lim = E("PAINT_EDGE_D", 0.3)
    for k_ in (1.0, 0.5):
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (0.7, 0.7), (-0.7, 0.7), (0.7, -0.7), (-0.7, -0.7)):
            d_ = Vector(R @ np.array([(x + dx * r_ * k_ - IW / 2) / f_px, -(y + dy * r_ * k_ - IH / 2) / f_px, -1.0])).normalized()
            hit = tree.ray_cast(Ov, d_, dist + 3.0)
            if hit[0] is None or abs(hit[3] - dist) > lim:
                return True
    return False


cnt = [0, 0, 0]; n_edge = 0
for v in bm.verts:
    pp, nn = v.co, v.normal
    st, xy = seen(pp, nn, 0.015); src = 1
    if st is None and v.co.x * O[0] < 0:             # the far side of the car takes the mirrored point's values
        pp, nn = Vector((-v.co.x, v.co.y, v.co.z)), Vector((-v.normal.x, v.normal.y, v.normal.z))
        st, xy = seen(pp, nn, 0.05); src = 2
    if st is None:
        continue
    x, y = xy
    if st == "hidden":                               # behind a mirror or wiper: the pane rule below decides
        cnt[2] += 1
        continue
    cnt[src - 1] += 1
    v[V["src"]] = src; v[V["u"]] = x / IW; v[V["v"]] = 1 - y / IH
    for k in M:
        v[V[k]] = read(M[k], x, y)
    if PM is not None and nn.dot((Ov - pp).normalized()) > E("PAINT_FACING", 0.2) and (PVAL is None or PVAL[int(y), int(x)] > 0.5):
        if by_depth_edge(pp, x, y):
            n_edge += 1
        else:
            v[V["pm"]] = read(PM, x, y)
print(f"points seen by the photo: {cnt[0]} directly, {cnt[1]} by mirror, {cnt[2]} hidden behind something, of {len(bm.verts)}", flush=True)

for v in bm.verts:
    v[V["own"]] = v[V["lum"]]                        # the model's own colour, kept: small photo-made patches are checked against it
if PM is not None:
    SP = E("SPLIT", 0.3); n_pm = 0; own_kind = {}
    for v in bm.verts:
        if v[V["pm"]] >= 0:
            own_kind[v] = v[V["lum"]] > SP
            v[V["lum"]] = SP + (v[V["pm"]] - 0.5); n_pm += 1      # the mask's 0.5 (its edge) sits on the paint/trim level
    changed = sum(1 for v, k in own_kind.items() if (v[V["lum"]] > SP) != k)
    # where a point decided by the photo meets one decided by the model's colours and they disagree, a new edge appears
    seam = sum(1 for e in bm.edges if (e.verts[0][V["pm"]] >= 0) != (e.verts[1][V["pm"]] >= 0)
               and (e.verts[0][V["lum"]] > SP) != (e.verts[1][V["lum"]] > SP))
    print(f"paint against trim from the photo: {n_pm} points ({changed} changed kind; {n_edge} more left to the model's colours, "
          f"being close to a step in depth); {seam} mesh edges join a photo point to a model-colour point of the other kind", flush=True)
    # Next to what the photo decided, the model's own colours are evened out toward it: points the photo could not
    # judge (a bumper's top, seen edge-on) within PAINT_RINGS points of one it could take the average of their
    # neighbours, PAINT_BLEND times, with the photo's points held fixed. Torn bits a few centimetres across vanish;
    # the edge that is left runs smoothly between the photo's areas.
    ring = {v: 0 for v in bm.verts if v[V["pm"]] >= 0}; front = list(ring); band = []
    for r_ in range(1, int(E("PAINT_RINGS", 10)) + 1):
        nxt = []
        for v in front:
            for e in v.link_edges:
                o = e.other_vert(v)
                if o not in ring:
                    ring[o] = r_; nxt.append(o); band.append(o)
        front = nxt
    for _ in range(int(E("PAINT_BLEND", 30))):
        new = {}
        for v in band:
            nb = [e.other_vert(v) for e in v.link_edges]
            new[v] = sum(o[V["lum"]] for o in nb) / len(nb)
        for v, x in new.items():
            v[V["lum"]] = x
    seam2 = sum(1 for e in bm.edges if (e.verts[0][V["pm"]] >= 0) != (e.verts[1][V["pm"]] >= 0)
                and (e.verts[0][V["lum"]] > SP) != (e.verts[1][V["lum"]] > SP))
    print(f"model colours evened toward the photo on {len(band)} points beside it; such edges now: {seam2}", flush=True)

# Photo parts reach into recesses. A grille slot's walls, the gap round a number plate: the camera did not see those
# points, so they got nothing and would show as blotches of plain trim inside the part. A point the camera did not
# see, next to one it did see inside a photo part, takes its OWN place in the photo (what stands in front of it
# there is the part itself). One ring beyond the part's edge is filled too, so the edge is cut in the right place.
def place(p):
    q = (np.array(p) - O) @ R
    return IW / 2 + f_px * q[0] / -q[2], IH / 2 - f_px * q[1] / -q[2]


frontier = [v for v in bm.verts if v[V["src"]] != 0 and max(v[V["lit"]], v[V["asis"]]) > 0.5]; grown = 0
for _ in range(int(E("PART_GROW", 12))):
    nxt = []
    for v in frontier:
        s_ = v[V["src"]]
        for e in v.link_edges:
            o = e.other_vert(v)
            if o[V["src"]] != 0:
                continue
            x, y = place(o.co if s_ == 1 else Vector((-o.co.x, o.co.y, o.co.z)))
            if not (1 <= x < IW - 2 and 1 <= y < IH - 2):
                continue
            if read(M["gpoly"], x, y) > 0.5:           # windows are settled by their own rules below
                continue
            o[V["src"]] = s_; o[V["u"]] = x / IW; o[V["v"]] = 1 - y / IH
            for k in ("lit", "asis"):
                o[V[k]] = read(M[k], x, y)
            grown += 1
            if max(o[V["lit"]], o[V["asis"]]) > 0.5:  # still inside the part: carry on from here
                nxt.append(o)
    frontier = nxt
    if not nxt:
        break
print(f"points in recesses of photo parts given their place in the photo: {grown}", flush=True)

# Window panes in 3D. A window is flat: the points the photo does show as glass inside one drawn outline give that
# window's plane. Every point lying on the plane whose place in the photo falls inside the same outline is glass too,
# whether or not the camera could see it (behind the door mirror, or on the far side of the car, where the mirrored
# plane is used). This is what fills the mirror's shadow on the door window.
G8 = M["gpoly"][::8, ::8] > 0.5; lab8 = np.zeros(G8.shape, np.int32); n_lab = 0
for sy, sx in zip(*np.where(G8)):
    if lab8[sy, sx]:
        continue
    n_lab += 1; st_ = [(sy, sx)]; lab8[sy, sx] = n_lab
    while st_:
        y_, x_ = st_.pop()
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            yy, xx = y_ + dy, x_ + dx
            if 0 <= yy < G8.shape[0] and 0 <= xx < G8.shape[1] and G8[yy, xx] and not lab8[yy, xx]:
                lab8[yy, xx] = n_lab; st_.append((yy, xx))
allv = list(bm.verts); CO = np.array([v.co[:] for v in allv]); NO = np.array([v.normal[:] for v in allv])
SRC = np.array([v[V["src"]] for v in allv]); GL = np.array([v[V["glass"]] for v in allv])
UU = np.array([v[V["u"]] for v in allv]) * IW; VV = (1 - np.array([v[V["v"]] for v in allv])) * IH
own = np.where(SRC == 1, lab8[np.clip((VV / 8).astype(int), 0, G8.shape[0] - 1), np.clip((UU / 8).astype(int), 0, G8.shape[1] - 1)], 0)
lab8w = lab8.copy()                                  # the outlines grown by about 50 px, for the band just outside a window
for _ in range(6):
    for sh in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        r_ = np.roll(lab8w, sh, (0, 1)); lab8w = np.where(lab8w == 0, r_, lab8w)


def readv(m, xs, ys):                                # read() for many points at once
    xs = np.clip(xs, 0, IW - 2.001); ys = np.clip(ys, 0, IH - 2.001)
    x0 = xs.astype(int); y0 = ys.astype(int); fx = xs - x0; fy = ys - y0
    return (m[y0, x0] * (1 - fx) + m[y0, x0 + 1] * fx) * (1 - fy) + (m[y0 + 1, x0] * (1 - fx) + m[y0 + 1, x0 + 1] * fx) * fy


def pane_px(P, cc, nn, flip, at):
    """Where points fall in the photo, and how far each stands in front of the pane's plane. With `at` given, each
    point is first carried straight along the pane's facing onto the plane standing `at` metres in front of the pane:
    its place on the window, whatever lumps or hollows the surface has. With at = None the point's own place is used."""
    dpl = (P - cc) @ nn
    Q = ((P if at is None else P - np.outer(dpl - at, nn)) * flip - O) @ R
    return IW / 2 + f_px * Q[:, 0] / -Q[:, 2], IH / 2 - f_px * Q[:, 1] / -Q[:, 2], dpl


# PANE_RULE=plane (the default). The photo's camera looks along the car's side at a low angle, so a point sunk one
# centimetre into a window lands two centimetres along the car in the photo: judged by where each point itself falls
# in the photo, a window's edge follows every lump of the surface and comes out torn. A window's edge really lies on
# one plane. So every point on a window's slab (on the pane, sunk behind it, or on the frame round it) is carried
# straight onto one plane and judged by where THAT place falls in the photo's window outline: inside is glass, a band
# round it is paint. The plane is the one fitted through the model's glass points the photo shows as glass, so on
# average the outline lands where those points are. PANE_AT=<metres> moves it in front of (+) or behind (-) that plane,
# which slides the outline along the car. (Tried and dropped: the depth of the frame round the window, which is
# meaningless for a leaning pane; and the depth at which the outline best covers the model's own dark window area,
# which is not reliably dark: the overlap was 0.2 to 0.3 at every depth.)
# PANE_RULE=photo is the older rule: each point by its own place in the photo, and the plane only for points the
# photo could not see.
PANE_RULE = os.environ.get("PANE_RULE", "plane"); WZ = E("WZONE", 0.08); REACH = E("PANE_REACH", 0.04)
GP = np.array([v[V["gpoly"]] for v in allv])     # the window outlines' soft mask at each point's own place in the photo
cell = lambda lab, px_, py_: lab[np.clip((py_ / 8).astype(int), 0, G8.shape[0] - 1), np.clip((px_ / 8).astype(int), 0, G8.shape[1] - 1)]
own_w = np.where(SRC == 1, cell(lab8w, UU, VV), 0)
n_pane = 0; n_band = 0; PLANES = []                  # (point on the pane, its facing, how far in front, how far behind, window, mirror, depth of the outline's plane)
# Door mirrors are found first, by shape (see the mirror rule further down for what is done with them), and kept out of
# the window rules: a housing hangs in front of the door window and inside its outline, and was being judged as glass
# or as window frame.
MIRR = np.zeros(len(allv), bool)
wh_ = [o for o in sc.objects if o.type == "MESH" and o.name.startswith("wheel_")]
if wh_ and os.environ.get("MIRRORS", "1") == "1":
    yw_ = sorted(o.matrix_world.translation.y for o in wh_); yF0, yR0 = yw_[0], yw_[-1]; z0m = E("MIRROR_Z", 0.93)
    for sg in (1, -1):
        sd_ = CO[:, 0] * sg
        dr_ = np.abs(CO[:, 0])[(sd_ > 0.5) & (CO[:, 2] > 0.7) & (CO[:, 2] < 1.0) & (CO[:, 1] > yF0 + 0.55) & (CO[:, 1] < yR0 - 0.55) & (np.abs(NO[:, 0]) > 0.9)]
        if len(dr_) < 50:
            continue
        out_m = np.abs(CO[:, 0]) - float(np.median(dr_))
        zn_ = (sd_ > 0.4) & (CO[:, 2] > z0m - 0.12) & (CO[:, 1] > yF0 + 0.25) & (CO[:, 1] < (yF0 + yR0) / 2)
        hs_ = zn_ & (out_m > E("MIRROR_OUT", 0.035)) & (CO[:, 2] > z0m)
        if hs_.sum() < 30:
            continue
        lo_m, hi_m = CO[hs_].min(0), CO[hs_].max(0)
        ft_ = (zn_ & (out_m > E("MIRROR_FOOT", 0.012)) & (CO[:, 2] > z0m) & (CO[:, 1] > lo_m[1] - 0.03) & (CO[:, 1] < hi_m[1] + 0.03)
               & (CO[:, 2] > lo_m[2] - 0.08) & (CO[:, 2] < hi_m[2] + 0.03))
        MIRR |= hs_ | ft_
GACC = np.full(len(allv), -1.0); NEAR = np.zeros(len(allv), bool); DPL = np.zeros(len(allv)); WINX = np.ones(len(allv)); FRAME = np.zeros(len(allv), bool)
NSM = NO.copy()                                      # normals evened along the mesh (PANE_NORMAL_RINGS times)
nbv = [[e.other_vert(v).index for e in v.link_edges] for v in allv]
for _ in range(int(E("PANE_NORMAL_RINGS", 3))):
    acc = NSM.copy()
    for i_, nb_ in enumerate(nbv):
        if nb_:
            acc[i_] = 0.5 * NSM[i_] + 0.5 * NSM[nb_].mean(0)
    NSM = acc / np.maximum(np.linalg.norm(acc, axis=1), 1e-9)[:, None]
for L in range(1, n_lab + 1):
    sel = (own == L) & (GL > 0.5)
    if sel.sum() < 200:
        continue
    c0 = CO[sel].mean(0); _, _, vt = np.linalg.svd(CO[sel] - c0, full_matrices=False); n0 = vt[2]
    if n0 @ NO[sel].mean(0) < 0:
        n0 = -n0
    at = E("PANE_AT", 0.0) if PANE_RULE == "plane" else None; note = ""
    if PANE_RULE == "plane":
        # The plane that matters is the one through the window's RIM (the strip of surface along its outline, as far as
        # the photo sees it): that is where the edge will be drawn. The glass inside may be sunk or lean differently,
        # and a plane a few degrees off slides the outline many centimetres along the car.
        rim = (SRC == 1) & (own_w == L) & (GP > 0.15) & (GP < 0.85) & ((NO @ n0) > 0.3)
        if rim.sum() >= 150:
            for _ in range(3):
                cr = CO[rim].mean(0); _, _, vt = np.linalg.svd(CO[rim] - cr, full_matrices=False); nr = vt[2]
                if nr @ n0 < 0:
                    nr = -nr
                rim = rim & (np.abs((CO - cr) @ nr) < 0.03)
            turn_ = np.degrees(np.arccos(np.clip(nr @ n0, -1, 1)))
            note = (f"; plane taken through its rim instead ({int(rim.sum())} points), facing ({nr[0]:.2f}, {nr[1]:.2f}, {nr[2]:.2f}): "
                    f"{turn_:.0f} degrees from the glass's, and the glass lies {np.median((CO[sel] - cr) @ nr) * 1000:+.0f} mm from it")
            c0, n0 = cr, nr
    tol = E("PANE_TOL", 0.04) + (max(at, 0.0) if at else 0.0)
    if PANE_RULE == "plane":                         # a big pane bulges: the slab reaches as far forward as its own glass does
        d_ = ((CO - c0) @ n0)[sel & ~MIRR & ((NSM @ n0) > 0.8)]; d_ = d_[d_ < 0.08]   # (a mirror housing seen against the window is not glass bulging)
        bulge = min(float(np.percentile(d_, 99)) if len(d_) else 0.0, E("PANE_BULGE_MAX", 0.065))
        tol = max(tol, bulge + 0.015); note += f"; its glass bulges up to {bulge * 1000:.0f} mm in front of the plane"
    for sg in (1, -1):                               # the pane itself, then its mirror image on the far side
        flip = np.array([sg, 1, 1.0]); cc, nn = c0 * flip, n0 * flip
        PLANES.append((cc, nn, tol, E("PANE_DEEP", 0.25), L, flip, at))
        px_, py_, dpl = pane_px(CO, cc, nn, flip, at)
        ok = (px_ >= 1) & (px_ < IW - 2) & (py_ >= 1) & (py_ < IH - 2)
        if PANE_RULE == "plane":
            on = (dpl < tol) & (dpl > -E("PANE_DEEP", 0.25)) & ((NO @ nn) > E("PANE_FACE", 0.0)) & ok & ~MIRR
            idx = np.where(on)[0]
            idx = idx[cell(lab8w, px_[idx], py_[idx]) == L]
            g = readv(M["gpoly"], px_[idx], py_[idx])
            # A side window's frame. A pane faces one way; a point inside the outline and near the plane whose surface
            # (normals evened over the neighbourhood, so lumps do not count) does not face that way is the window's
            # frame or a pillar crossing the outline, not glass. Without this the front upright of a door window came
            # out as strips of glass and paint side by side. Side windows only (PANE_FRAME=0 = off): on a windscreen the
            # same test catches the wipers and the cowl's lumps.
            # (Tried and dropped: calling everything more than 6 cm behind a pane "cabin" and making it dark. A pillar's
            # base also lies behind the windscreen's plane and inside its outline, and came out black.)
            fr_ = ((g >= 0.5) & ((NSM[idx] @ nn) < E("PANE_GLASS_FACE", 0.6)) & (dpl[idx] > -E("PANE_FRAME_DEEP", 0.05))
                   & (abs(n0[0]) > 0.5) & (E("PANE_FRAME", 1) > 0))
            FRAME[idx[fr_]] = True
            idx = idx[~fr_]; g = g[~fr_]
            near = np.zeros(len(idx), bool)          # within PANE_REACH metres (measured on the pane) of the outline
            if REACH > 0:
                a_ = np.cross(nn, [0, 0, 1.0]); a_ /= np.linalg.norm(a_); b_ = np.cross(nn, a_)
                for k_ in range(8):
                    dv = np.cos(k_ * np.pi / 4) * a_ + np.sin(k_ * np.pi / 4) * b_
                    qx, qy, _ = pane_px(CO[idx] + REACH * dv, cc, nn, flip, at)
                    near |= readv(M["gpoly"], qx, qy) > 0.5
            upd = g > GACC[idx]; DPL[idx[upd]] = dpl[idx[upd]]; WINX[idx[upd]] = abs(n0[0])
            GACC[idx] = np.maximum(GACC[idx], g); NEAR[idx] |= near      # a point two windows claim: glass if either says so
        else:
            # on the plane, or up to PANE_DEEP behind it: generated models often sink the window area into the cabin
            on = (dpl < E("PANE_TOL", 0.04)) & (dpl > -E("PANE_DEEP", 0.25)) & ((NO @ nn) > 0.3)
            idx = np.where(on & ok)[0]
            same = lab8[np.clip((py_[idx] / 8).astype(int), 0, G8.shape[0] - 1), np.clip((px_[idx] / 8).astype(int), 0, G8.shape[1] - 1)] == L
            for i in idx[same]:
                v = allv[i]
                if v[V["src"]] == 0:                  # only points the photo gave nothing for
                    g = read(M["gpoly"], px_[i], py_[i]); v[V["gpoly"]] = g; v[V["glass"]] = g; n_pane += 1
    print(f"window {L}: plane through ({c0[0]:.2f}, {c0[1]:.2f}, {c0[2]:.2f}), facing ({n0[0]:.2f}, {n0[1]:.2f}, {n0[2]:.2f}), from {int(sel.sum())} points{note}", flush=True)
if PANE_RULE == "plane" and PLANES:
    # A point that lies on no window's slab is not window: a pillar's side, a mirror, a wiper. (Seen from the photo
    # such a point can fall inside a window's outline, and it was marked glass by its own place in the photo.)
    planed = {pl[4] for pl in PLANES}; lab_own = np.where(SRC > 0, cell(lab8w, UU, VV), 0); n_un = 0
    for i in np.where((GACC < 0) & np.isin(lab_own, list(planed)))[0]:
        v = allv[i]
        if v[V["glass"]] > 0 or v[V["gpoly"]] > 0:
            v[V["glass"]] = 0.0; v[V["gpoly"]] = 0.0; n_un += 1
    print(f"points inside a window's outline in the photo but not on its pane (pillar sides, mirrors, wipers): {n_un} unmarked", flush=True)
# Things lying on a windscreen or on the cowl under it (wiper arms and blades). They are close to the pane's plane, so
# the rule above calls them glass where they cross the window and paint in the band round it (the wipers came out as
# faint lumps in the glass and white lumps on the cowl). On a pane that faces along the car, a point the model's own
# colours show as dark, standing more than PANE_PROUD metres proud of the surface round it (the level of its
# neighbourhood, found by evening the depths along the mesh), is a thing on the glass: trim. PANE_PROUD=0 = off.
# PANE_PROUD_ANY=<metres> does the same whatever the colour for points standing that far proud; off by default (1.0),
# because at 14 mm it turned lumps of the glass itself black on a generated windscreen and door windows.
PROUD = E("PANE_PROUD", 0.008); n_proud = 0
if PANE_RULE == "plane" and PROUD > 0:
    gl_ = [int(i) for i in np.where((GACC >= 0) & (WINX < 0.5))[0]]; isg = set(gl_); base = {i: DPL[i] for i in gl_}
    nbs = {i: [e.other_vert(allv[i]).index for e in allv[i].link_edges if e.other_vert(allv[i]).index in isg] for i in gl_}
    for _ in range(int(E("PANE_PROUD_RINGS", 25))):
        base = {i: (0.5 * base[i] + 0.5 * sum(base[j] for j in nbs[i]) / len(nbs[i]) if nbs[i] else base[i]) for i in gl_}
    for i in gl_:
        if DPL[i] - base[i] > PROUD and (allv[i][V["own"]] < SPLIT_ or DPL[i] - base[i] > E("PANE_PROUD_ANY", 1.0)):
            GACC[i] = -2.0; n_proud += 1
    print(f"dark points standing proud of a windscreen or the surface round it (wipers), kept as trim: {n_proud}", flush=True)
n_fr = [0, 0]
for i in np.where(FRAME & (GACC < 0.5))[0]:         # frame points no window claimed as glass: paint where the model's own
    v = allv[i]; v[V["gpoly"]] = 0.0; v[V["glass"]] = 0.0; v[V["pane"]] = 1.0; GACC[i] = -3.0      # colour is pale; dark ones keep it (seals)
    if v[V["own"]] > SPLIT_:
        v[V["lum"]] = 1.0; n_fr[0] += 1
    else:
        n_fr[1] += 1
print(f"points inside a side window's outline that do not face the pane's way (frame, pillars): {n_fr[0]} pale set to paint, {n_fr[1]} dark left as trim", flush=True)
for i in np.where(GACC == -2.0)[0]:
    v = allv[i]; v[V["gpoly"]] = 0.0; v[V["glass"]] = 0.0; v[V["pane"]] = 1.0; v[V["lum"]] = SPLIT_ - 0.3
for i in np.where(GACC >= 0)[0]:
    v = allv[i]; gi = float(GACC[i]); v[V["gpoly"]] = gi; v[V["glass"]] = gi
    if gi >= 0.5:
        v[V["pane"]] = 1.0; n_pane += 1
    elif gi > WZ or NEAR[i]:                         # the band round the window: paint, whatever the model's colours say
        v[V["pane"]] = 1.0; v[V["lum"]] = 1.0; n_band += 1
print(f"points given their window by the pane's plane: {n_pane} glass, {n_band} paint round the windows ({PANE_RULE} rule)", flush=True)
bm.verts.index_update()


def on_pane(P, N, facing, labels=None):
    """Which of the points P (normals N) lie on, or sunk behind, a window's pane AND fall inside that window's own
    outline in the photo. A plane has no edges; the outline is what stops a mirror that happens to lie in the
    windscreen's plane from counting as windscreen."""
    out = np.zeros(len(P), bool)
    for cc, nn, tol, deep, L, flip, at in PLANES:
        dpl = (P - cc) @ nn; m = (dpl < tol) & (dpl > -deep) & ((N @ nn) > facing)
        if L is None:                                # the back window: no photo, bounded by the door instead
            out |= m
            continue
        px_, py_, _ = pane_px(P[m], cc, nn, flip, at)
        inside = (px_ >= 0) & (px_ < IW) & (py_ >= 0) & (py_ < IH)
        lab = np.zeros(len(px_), np.int32)
        lab[inside] = (lab8 if labels is None else labels)[(py_[inside] / 8).astype(int).clip(0, G8.shape[0] - 1), (px_[inside] / 8).astype(int).clip(0, G8.shape[1] - 1)]
        idx = np.where(m)[0]; out[idx[lab == L]] = True
    return out


if PANE_RULE != "plane":
    ONP = on_pane(CO, NO, 0.0, lab8w)                       # points that lie on (or sunk behind) some window's pane
    # Round a window the photo's outline alone decides the edge. The model's own colours are rough there, and two edges
    # that nearly coincide give a ragged one. So near a window (within WZONE of its outline), whatever the photo does not
    # show as glass is paint.
    n_w = 0
    for v in bm.verts:
        if v[V["gpoly"]] > WZ and v[V["glass"]] < 0.5 and ONP[v.index]:      # not things standing in front of the pane (a mirror)
            v[V["lum"]] = 1.0; n_w += 1
    print(f"points round the windows set to paint by the photo's outline: {n_w}", flush=True)

# The back window: no photo shows it and the model's own colours give it a ragged edge. A car's back window is close to
# a rectangle on a flat door, so one is fitted to the dark points on the back door's plane and used as its outline.
if os.environ.get("REAR_WINDOW", "1") == "1":
    WAIST_ = E("WAIST", 0.98)
    back = [v for v in bm.verts if v.normal.y > 0.7 and v.co.z > WAIST_ - 0.1]
    plane = [v.co.y for v in back if v[V["lum"]] > 0.5 and v.co.z > WAIST_]
    print(f"back window search: {len(back)} points face back, {len(plane)} of them light and above the waist", flush=True)
    if len(plane) > 200:
        yb = float(np.median(plane))
        on = [v for v in back if yb - 0.12 < v.co.y < yb + 0.10]      # the door leans, so a slab, not a thin plane; the spare wheel stands further back
        pts = np.array([(v.co.x, v.co.z, v[V["lum"]] < SPLIT_) for v in on if v.co.z > WAIST_ - 0.05])

        def band(vals, isdark, lo, hi, step=0.03, need=0.25):
            """Longest run of `step`-wide slices in which at least `need` of the points are dark."""
            edges = np.arange(lo, hi + step, step); best = (0, lo, lo); start = None
            for a_, b_ in zip(edges[:-1], edges[1:]):
                m = (vals >= a_) & (vals < b_)
                ok = m.sum() >= 5 and isdark[m].mean() >= need
                if ok and start is None:
                    start = a_
                if (not ok or b_ >= edges[-1]) and start is not None:
                    end = b_ if ok else a_
                    if end - start > best[0]:
                        best = (end - start, start, end)
                    start = None
            return best[1], best[2]

        prof = [float((pts[(pts[:, 1] >= a_) & (pts[:, 1] < a_ + 0.06), 2] > 0).mean()) if ((pts[:, 1] >= a_) & (pts[:, 1] < a_ + 0.06)).sum() else -1 for a_ in np.arange(WAIST_ - 0.05, pts[:, 1].max(), 0.06)]
        print("  dark share by height, 6 cm steps from the waist up:", " ".join(f"{x:.2f}" for x in prof), flush=True)
        z0, z1 = band(pts[:, 1], pts[:, 2] > 0, WAIST_ - 0.05, pts[:, 1].max())
        rows = (pts[:, 1] >= z0) & (pts[:, 1] <= z1)
        dx_ = pts[rows & (pts[:, 2] > 0), 0]          # across the car the glass is streaked with baked reflections,
        x0, x1 = (np.percentile(dx_, [3, 97]) if len(dx_) > 50 else (0, 0))      # so take the dark points' spread, evened left to right
        hw = (x1 - x0) / 2; x0, x1 = -hw, hw
        print(f"  door plane y = {yb:.2f}: {len(on)} points on it; dark band found {z1 - z0:.2f} m tall, {x1 - x0:.2f} m wide", flush=True)
        if z1 - z0 > 0.2 and x1 - x0 > 0.4:
            rr = 0.03
            for v in on:
                dx = max(x0 + rr - v.co.x, v.co.x - (x1 - rr), 0.0); dz = max(z0 + rr - v.co.z, v.co.z - (z1 - rr), 0.0)
                sd = (dx * dx + dz * dz) ** 0.5 - rr if (dx > 0 or dz > 0) else -min(v.co.x - x0, x1 - v.co.x, v.co.z - z0, z1 - v.co.z)
                v[V["glass"]] = v[V["gpoly"]] = min(1.0, max(0.0, 0.5 - sd / 0.06))
                if 0 < sd < 0.07:
                    v[V["lum"]] = 1.0                # a clean band of paint round it
            PLANES.append((np.array([0.0, yb, 0.0]), np.array([0.0, 1.0, 0.0]), 0.13, 0.13, None, None, None))
            print(f"back window: x {x0:.2f} to {x1:.2f}, height {z0:.2f} to {z1:.2f} m on the door plane y = {yb:.2f}", flush=True)

stage("before the flare rule")
# Arch flares: they stand proud of the body side, so their edge is taken from the model's shape, not its colours.
# Per side, the body side is the plane of the door; a point over a wheel that stands out more than FLARE metres is
# flare (trim), one that lies in the plane is paint.
wheels_ = [o for o in sc.objects if o.type == "MESH" and o.name.startswith("wheel_")]
FLG = {}                                             # per point over a wheel: the highest paint/trim level its shape allows
# Lamps (coloured lenses and the clear parts inside them) are left alone by the wheel-arch rules below: a rear lamp sits in
# the bumper's end, inside the ring round the wheel where those rules work, and one of them blacked out a lamp.
from mathutils.kdtree import KDTree as _KD
bm.verts.index_update()
lens_ = [v for v in bm.verts if v[V["sat"]] > E("LAMP_SAT", 0.15)]
LAMPV = {v.index for v in lens_}                     # by index: a set of the points themselves did not match them again later
if lens_:                                            # by distance, not by rings of points: a lamp's mesh can be very fine
    kl_ = _KD(len(lens_))
    for i_, v in enumerate(lens_):
        kl_.insert(v.co, i_)
    kl_.balance(); lr_ = E("LAMP_REACH", 0.08)
    LAMPV |= {v.index for v in bm.verts if kl_.find(v.co)[2] < lr_}
for v in bm.verts:                                   # also kept as a per-point value, which the cuts carry to new points
    v[V["lamp"]] = 1.0 if v.index in LAMPV else 0.0
print(f"points in or beside a lamp, left alone by the wheel-arch rules: {len(LAMPV)}", flush=True)
if wheels_ and os.environ.get("FLARES", "1") == "1":
    PAINT_TOO = os.environ.get("FLARE_PAINT", "0") == "1"   # also force paint where the side lies flush: wrong where a flare is shallow
    OUTL = bm.verts.layers.float.new("out"); ABOVE = bm.verts.layers.float.new("above"); FL = E("FLARE", 0.008); n_f = 0; n_in = 0
    ys = sorted(o.matrix_world.translation.y for o in wheels_); yF, yR = ys[0], ys[-1]
    for sg in (1, -1):
        door = [abs(v.co.x) for v in bm.verts if v.co.x * sg > 0.5 and 0.7 < v.co.z < 1.0 and yF + 0.55 < v.co.y < yR - 0.55
                and abs(v.normal.x) > 0.9 and v[V["lum"]] > 0.4]
        if len(door) < 50:
            continue
        xb = float(np.median(door)); zone = []
        # The body is not as wide everywhere as at the doors: it narrows toward the nose and the tail, and there a flare's
        # end stands out of the body beside it without standing out of the door's plane. So the body's half-width is
        # taken per 4 cm along the car, from the side-facing points in a band just above the flares (BODY_Z0 to BODY_Z1).
        # FLARE_LOCAL=1 switches this on. Off by default: on the Jimny the body leans in above the flares toward the tail,
        # so the band gave a width 5 to 8 cm too small there and whole body panels over the rear arches came out black.
        z0b, z1b = E("BODY_Z0", 0.88), E("BODY_Z1", 0.97); stepb = 0.04
        bp = np.array([(v.co.y, abs(v.co.x)) for v in bm.verts if v.co.x * sg > 0.4 and z0b < v.co.z < z1b and abs(v.normal.x) > 0.85])
        ymin_, ymax_ = min(v.co.y for v in bm.verts), max(v.co.y for v in bm.verts); nb_ = int((ymax_ - ymin_) / stepb) + 1
        wid = np.full(nb_, np.nan)
        if os.environ.get("FLARE_LOCAL", "0") == "1" and len(bp):
            bi = ((bp[:, 0] - ymin_) / stepb).astype(int)
            for k_ in range(nb_):
                m_ = bi == k_
                if m_.sum() >= 8:
                    wid[k_] = np.median(bp[m_, 1])
            ok_ = np.where(~np.isnan(wid))[0]
            if len(ok_) >= 5:
                wid = np.interp(np.arange(nb_), ok_, wid[ok_])               # gaps and the two ends take their neighbours'
                wid = np.array([np.median(wid[max(0, k_ - 1):k_ + 2]) for k_ in range(nb_)])
                wid = np.minimum(wid, xb + 0.01)                             # never wider than the doors (a handle, a mirror foot)
                print(f"body half-width on the car's {'left' if sg > 0 else 'right'} (doors {xb:.3f} m): " + ", ".join(
                    f"{ymin_ + (k_ + 0.5) * stepb:+.2f}: {wid[k_]:.3f}" for k_ in range(0, nb_, max(1, nb_ // 12))), flush=True)
            else:
                wid[:] = xb
        else:
            wid[:] = xb
        xb_at = lambda y_: float(wid[min(nb_ - 1, max(0, int((y_ - ymin_) / stepb)))])
        for o in [o for o in wheels_ if o.matrix_world.translation.x * sg > 0]:
            c = o.matrix_world.translation; rad = max((o.matrix_world @ w.co).z for w in o.data.vertices) - c.z
            for v in bm.verts:
                d = ((v.co.y - c.y) ** 2 + (v.co.z - c.z) ** 2) ** 0.5
                if (v.co.x * sg > 0.45 and rad + 0.02 < d < rad + 0.36 and v.co.z > c.z + 0.02 and abs(v.co.y - c.y) < 0.55
                        and (abs(v.normal.x) > 0.3 or abs(v.co.x) - xb_at(v.co.y) > FL + E("FLARE_LIP", 0.002))):   # a flare's top lip faces up, but stands out
                    v[OUTL] = abs(v.co.x) - xb_at(v.co.y); zone.append(v)
                    # over the top of the wheel only: at the flare's two ends the bumper corners lie flush and are trim
                    v[ABOVE] = 1.0 if (v.co.z > c.z + rad * 0.95 and abs(v.co.y - c.y) < E("FLARE_TOP", 0.2)) else 0.0
        zs = set(zone)
        for _ in range(int(E("FLARE_SMOOTH", 12))):  # even out the model's own colours over the wheels: where a flare is
            new = {}                                 # too shallow for the shape rule, its edge is then at least smooth
            for v in zone:
                if v[V["pm"]] >= 0:                  # the photo's edge is already clean: leave it sharp
                    continue
                nb = [e.other_vert(v) for e in v.link_edges]; nb = [o for o in nb if o in zs]
                if nb:
                    new[v] = 0.5 * v[V["lum"]] + 0.5 * sum(o[V["lum"]] for o in nb) / len(nb)
            for v, x in new.items():
                v[V["lum"]] = x
        for _ in range(3):                           # even out the surface's small lumps
            new = {}
            for v in zone:
                nb = [e.other_vert(v) for e in v.link_edges]; nb = [o for o in nb if o in zs]
                if nb:
                    new[v] = 0.5 * v[OUTL] + 0.5 * sum(o[OUTL] for o in nb) / len(nb)
            for v, x in new.items():
                v[OUTL] = x
        for v in zone:
            if v[V["pm"]] >= 0 and not E("FLARE_PHOTO", 1):       # FLARE_PHOTO=0: where the photo decides, shape does not
                continue
            out = v[OUTL]
            g = SPLIT_ + (FL - out) / 0.006          # below SPLIT = flare
            FLG[v] = g
            if g < v[V["lum"]]:                      # standing out: flare, whatever its colour says
                v[V["lum"]] = max(0.0, g); n_f += 1
            elif PAINT_TOO and out > -0.012 and v[ABOVE] > 0.5 and abs(v.normal.x) > 0.85:
                # flat body side above the flare (not the bumper corners or sills, which lie flush and are trim)
                v[V["lum"]] = min(1.0, g); n_f += 1
        # Inside a wheel arch nothing is body paint (liner, suspension, the body's own pale lumps there show as white
        # blobs over the tyres). ARCH_INSIDE=0 switches this off.
        if os.environ.get("ARCH_INSIDE", "1") == "1":
            for o in [o for o in wheels_ if o.matrix_world.translation.x * sg > 0]:
                c = o.matrix_world.translation; rad = max((o.matrix_world @ w.co).z for w in o.data.vertices) - c.z
                for v in bm.verts:
                    if (v.co.x * sg > 0.15 and abs(v.co.x) < xb_at(v.co.y) - E("ARCH_IN", 0.05) and v[V["lum"]] > SPLIT_ - 0.25
                            and ((v.co.y - c.y) ** 2 + (v.co.z - c.z) ** 2) ** 0.5 < rad + E("ARCH_REACH", 0.22)
                            and abs(v.co.y - c.y) < rad + 0.12 and v.index not in LAMPV):      # (not a lamp in the bumper's end: it lost its clear part)
                        v[V["lum"]] = SPLIT_ - 0.3; n_in += 1
    print(f"points over the wheels classed by how far they stand out: {n_f}; pale points inside the wheel arches set to trim: {n_in}", flush=True)
stage("after the flare and wheel-arch rules")
# The far side's arches. The side the photo shows has the cleaner answer round the wheels (the photo steers it there);
# the model's own colours on the other side differ (a flare painted half white), and so does its shape by a few
# centimetres, which defeats the flare rule there. A car's two sides look the same from the side, so round the wheels
# each far-side point takes the answer of the photo-side point nearest to it in the side view (same distance along
# the car, same height), a difference in depth counting only ARCH_SYMM_X = 0.3 as much, within ARCH_SYMM_D metres.
# Such a point is then free again for the last evening, which smooths the copied edge (copied answers step from
# point to point, and a stepped answer cuts as a staircase).
# ARCH_SYMM=0 switches this off.
if wheels_ and os.environ.get("ARCH_SYMM", "1") == "1":
    from mathutils.kdtree import KDTree
    side_ = 1.0 if O[0] > 0 else -1.0; wy_ = sorted({round(o.matrix_world.translation.y, 2) for o in wheels_})
    in_zone = lambda v: abs(v.co.x) > 0.45 and v.co.z < E("ARCH_SYMM_Z", 0.95) and min(abs(v.co.y - y_) for y_ in wy_) < E("ARCH_SYMM_Y", 0.75)
    src_ = [v for v in bm.verts if v.co.x * side_ > 0 and in_zone(v)]
    KX = E("ARCH_SYMM_X", 0.3)                       # how much a difference in depth counts against one along the car or in height
    kd = KDTree(len(src_))
    for i_, v in enumerate(src_):
        kd.insert((-v.co.x * KX, v.co.y, v.co.z), i_)
    kd.balance(); n_sy = [0, 0, 0]
    kd3 = KDTree(len(src_))                          # lamps: the plain mirrored point (a lamp is the same on both sides and its
    for i_, v in enumerate(src_):                    # clear part is small: matched loosely it took the bumper's answer and went black)
        kd3.insert((-v.co.x, v.co.y, v.co.z), i_)
    kd3.balance()
    for v in bm.verts:
        if v.co.x * side_ < 0 and in_zone(v) and v.index in LAMPV:
            _, i_, d_ = kd3.find(v.co)
            if d_ < 0.04:
                v[V["lum"]] = src_[i_][V["lum"]]
    for v in bm.verts:
        if v.co.x * side_ < 0 and in_zone(v) and v.index not in LAMPV:
            _, i_, d_ = kd.find((v.co.x * KX, v.co.y, v.co.z))
            if d_ > E("ARCH_SYMM_D", 0.04):
                n_sy[2] += 1
                continue
            o_ = src_[i_]
            n_sy[0] += 1; n_sy[1] += (o_[V["lum"]] > SPLIT_) != (v[V["lum"]] > SPLIT_)
            v[V["lum"]] = o_[V["lum"]]; v[V["pm"]] = -1.0
    stage("after the far side copy")
    n_again = 0                                      # what stands out is flare on this side too, whatever the other side says
    FLF = E("FLARE_FAR", 0.003)                      # a lower bar than FLARE: this side's flares are shallower, and its colours no help
    for v, g in FLG.items():
        g = g + (FLF - E("FLARE", 0.008)) / 0.006
        if v.co.x * side_ < 0 and g < v[V["lum"]]:
            v[V["lum"]] = max(0.0, g); n_again += 1
    stage("after the far side stand-out rule")
    # A flare's lip (its top face and its end faces) does not face sideways, so neither the side view nor the flare rule
    # judges it well, and on this side the model's colours leave it pale: white bits along the flare's rim. A pale point
    # here that does not face sideways and touches trim becomes trim, FLARE_LIP_GROW rings deep. The body side itself
    # faces sideways, so the growth stops at the crease where the flare meets it.
    wc_ = [(o.matrix_world.translation.y, o.matrix_world.translation.z, max((o.matrix_world @ w.co).z for w in o.data.vertices) - o.matrix_world.translation.z)
           for o in wheels_ if o.matrix_world.translation.x * side_ < 0]
    by_flare = lambda v: any(abs(v.co.y - y_) < 0.55 and v.co.z > z_ + 0.02 and r_ + 0.02 < ((v.co.y - y_) ** 2 + (v.co.z - z_) ** 2) ** 0.5 < r_ + 0.36 for y_, z_, r_ in wc_)
    # (only in the ring round each wheel where a flare can be: a lamp in the bumper beside it lost its clear part otherwise)
    # (and only above the bumpers, FLARE_LIP_Z: the rear lamps sit lower, and marking lamps by their colour did not keep this rule off them)
    far_ = [v for v in bm.verts if v.co.x * side_ < 0 and in_zone(v) and by_flare(v) and abs(v.normal.x) < E("FLARE_LIP_FACE", 0.85)
            and v.index not in LAMPV and v.co.z > E("FLARE_LIP_Z", 0.6)]; n_lip = 0
    for _ in range(int(E("FLARE_LIP_GROW", 5))):
        add = [v for v in far_ if v[V["lum"]] > SPLIT_ and any(e.other_vert(v)[V["lum"]] < SPLIT_ - 0.05 and e.other_vert(v)[V["sat"]] < 0.15 for e in v.link_edges)]   # (a lamp's red lens is dark too, but is not trim)
        for v in add:
            v[V["lum"]] = SPLIT_ - 0.3
        n_lip += len(add)
    print(f"far side: {n_again} points that stand out of the body side kept as flare; {n_lip} pale lip points beside trim set to trim", flush=True)
    print(f"far side round the wheels: {n_sy[0]} points took the photo side's answer ({n_sy[1]} changed kind); {n_sy[2]} had no matching point", flush=True)
stage("after the lip rule")
# Door mirrors. A mirror housing is one black part standing well out of the door; the model's own colours leave pale
# patches on it, and its baked shadow leaves dark blots on the door round its foot. By shape: above the waist and
# between the front wheel and the middle of the car, a point standing more than MIRROR_OUT metres out of the door's
# plane is mirror (trim); a point of the door skin within MIRROR_ROUND metres of the mirror, lying in the plane, is paint.
# MIRRORS=0 switches this off.
LOCK = bm.verts.layers.float.new("lock")
if wheels_ and os.environ.get("MIRRORS", "1") == "1":
    ys_ = sorted(o.matrix_world.translation.y for o in wheels_); yF_, yR_ = ys_[0], ys_[-1]
    n_mi = [0, 0]
    for sg in (1, -1):
        door = [abs(v.co.x) for v in bm.verts if v.co.x * sg > 0.5 and 0.7 < v.co.z < 1.0 and yF_ + 0.55 < v.co.y < yR_ - 0.55 and abs(v.normal.x) > 0.9]
        if len(door) < 50:
            continue
        xb = float(np.median(door)); z0_ = E("MIRROR_Z", 0.93)
        zone = [v for v in bm.verts if v.co.x * sg > 0.4 and v.co.z > z0_ - 0.12 and yF_ + 0.25 < v.co.y < (yF_ + yR_) / 2]
        mir = [v for v in zone if abs(v.co.x) - xb > E("MIRROR_OUT", 0.035) and v.co.z > z0_]
        if len(mir) < 30:
            continue
        P_ = np.array([v.co[:] for v in mir]); lo_, hi_ = P_.min(0), P_.max(0); rd = E("MIRROR_ROUND", 0.07)
        print(f"mirror on the car's {'left' if sg > 0 else 'right'}: {len(mir)} points, y {lo_[1]:.2f} to {hi_[1]:.2f}, {lo_[2]:.2f} to {hi_[2]:.2f} m up, "
              f"stands out up to {(np.abs(P_[:, 0]).max() - xb) * 100:.0f} cm; pale points on it {sum(1 for v in mir if v[V['lum']] > SPLIT_)}", flush=True)
        ms0 = set(mir)                               # its foot and arm stand out less: taken inside the housing's own box
        mir += [v for v in zone if v not in ms0 and abs(v.co.x) - xb > E("MIRROR_FOOT", 0.012) and v.co.z > z0_
                and lo_[1] - 0.03 < v.co.y < hi_[1] + 0.03 and lo_[2] - 0.08 < v.co.z < hi_[2] + 0.03]
        for v in mir:
            v[V["lum"]] = SPLIT_ - 0.3; v[V["glass"]] = 0.0; v[V["gpoly"]] = 0.0; v[V["pane"]] = 0.0; v[V["pm"]] = -1.0; v[LOCK] = 1.0; n_mi[0] += 1
        ms_ = set(mir)
        for v in zone:
            if v in ms_ or v[V["glass"]] > 0.3 or v[V["pane"]] > 0.5 or max(v[V["lit"]], v[V["asis"]]) > 0.3:
                continue
            out_ = abs(v.co.x) - xb
            if (lo_[1] - rd < v.co.y < hi_[1] + rd and lo_[2] - rd < v.co.z < hi_[2] + rd and -0.03 < out_ < 0.008 and abs(v.normal.x) > 0.6):
                if v[V["lum"]] < SPLIT_ + 0.3:
                    n_mi[1] += 1
                v[V["lum"]] = 1.0; v[LOCK] = 1.0
    print(f"mirrors: {n_mi[0]} points set to trim, {n_mi[1]} dark points of the door skin round them set to paint", flush=True)
# The sill: under the doors the body's paint ends in one level line, and the model's own colours make it a torn band.
# Per side, between the wheels, the height where the body side turns from trim to paint is found from the model's
# colours taken together (per centimetre of height, the share of side-facing points that are paint), and the edge is
# then set as one straight level line at that height.
if wheels_ and os.environ.get("SILL", "1") == "1":
    wr_ = max((o.matrix_world @ w.co).z for o in wheels_[:1] for w in o.data.vertices) / 2
    ys = sorted(o.matrix_world.translation.y for o in wheels_); yF, yR = ys[0], ys[-1]
    sill_lines = []
    for sg in (1, -1):
        y0_, y1_ = yF + wr_ + 0.12, yR - wr_ - 0.12
        band = [v for v in bm.verts if v.co.x * sg > 0.45 and y0_ < v.co.y < y1_ and 0.30 < v.co.z < 0.85]
        flat = [v for v in band if abs(v.normal.x) > 0.8]
        if len(flat) < 200:
            continue
        zs_ = np.array([v.co.z for v in flat]); pk_ = np.array([v[V["lum"]] > SPLIT_ for v in flat], float)
        edges_ = np.arange(0.30, 0.851, 0.01); frac = []
        for a_, b_ in zip(edges_[:-1], edges_[1:]):
            m_ = (zs_ >= a_) & (zs_ < b_); frac.append(pk_[m_].mean() if m_.sum() >= 8 else np.nan)
        frac = np.array(frac); line = None
        for i_ in range(len(frac) - 6):
            if np.all(np.nan_to_num(frac[i_:i_ + 6], nan=0.0) > 0.5):          # paint from here up, for 6 cm at least
                line = float(edges_[i_]); break
        if line is None:
            continue
        n_s = 0
        for v in band:
            if abs(v.co.z - line) < E("SILL_REACH", 0.09) and v[V["pm"]] < 0:
                v[V["lum"]] = SPLIT_ + max(-0.3, min(0.5, (v.co.z - line) / 0.02)); n_s += 1; v[LOCK] = 1.0
        # right beside the wheels the line carries on, but only downward: whatever lies under it is trim (the flare
        # ends stand above it and keep their own edge)
        for v in bm.verts:
            if (v.co.x * sg > 0.45 and (yF + wr_ - 0.02 < v.co.y <= y0_ or y1_ <= v.co.y < yR - wr_ + 0.02)
                    and 0.30 < v.co.z < line and v[V["pm"]] < 0):
                v[V["lum"]] = min(v[V["lum"]], SPLIT_ + max(-0.3, (v.co.z - line) / 0.02)); n_s += 1
        sill_lines.append(line)
        print(f"sill on the car's {'left' if sg > 0 else 'right'}: paint ends {line:.3f} m up; {n_s} points set to one level line", flush=True)
    # Nothing below the sills is body paint (bumper undersides, the floor, mud flaps): the model's own colours leave pale
    # shards there. PAINT_FLOOR=<metres> sets the height by hand; 0 switches this off.
    floor_ = E("PAINT_FLOOR", min(sill_lines) - 0.03 if sill_lines else 0)
    if floor_ > 0:
        n_fl = 0
        for v in bm.verts:
            if v.co.z < floor_ and v[V["lum"]] > SPLIT_ - 0.25:
                v[V["lum"]] = SPLIT_ - 0.3; v[LOCK] = 1.0; n_fl += 1
        print(f"points below {floor_:.2f} m (under the sills) set to trim: {n_fl}", flush=True)
stage("after mirrors and sills")
# A last evening of the answer, after the shape rules (flares) have had their say: their edges follow a lumpy surface
# and come out ragged too. Points whose edge is already clean stay as they are and steer their neighbours: those the
# photo decided, the sill's level line, and the surrounds of the windows.
n_end = int(E("LUM_EVEN_END", 0))
if n_end:
    WZ_ = E("WZONE", 0.08)
    fixed = {v for v in bm.verts if v[V["pm"]] >= 0 or v[LOCK] > 0.5 or v[V["gpoly"]] > WZ_ or v[V["glass"]] > 0.5 or v[V["pane"]] > 0.5 or v.index in LAMPV}   # (a lamp's small clear part is evened away once the pale points beside it are gone)
    mark = {v: (1.0 if v[V["lum"]] > SPLIT_ else 0.0) for v in bm.verts}; before_ = dict(mark); free_ = [v for v in bm.verts if v not in fixed]
    for _ in range(n_end):
        new = {}
        for v in free_:
            nb = [e.other_vert(v) for e in v.link_edges]
            new[v] = 0.5 * mark[v] + 0.5 * sum(mark[o] for o in nb) / len(nb) if nb else mark[v]
        mark.update(new)
    for v in free_:
        v[V["lum"]] = SPLIT_ + (mark[v] - 0.5)
    print(f"paint/trim answer evened {n_end} more times at the end: {sum(1 for v in free_ if (mark[v] > 0.5) != (before_[v] > 0.5))} points changed side "
          f"({len(fixed)} points with a clean edge already were left as they are)", flush=True)
stage("after the last evening")
allbm.free()


def cut(key, thr):
    """Split every triangle the level `thr` of a per-point value passes through, along that level."""
    lay = V[key]; new = set(); ts = []
    for e in list(bm.edges):
        a, b = e.verts; fa, fb = a[lay], b[lay]
        if (fa - thr) * (fb - thr) < 0:
            t = (thr - fa) / (fb - fa); ts.append(t)
            vals = {k: a[l] + t * (b[l] - a[l]) for k, l in V.items()}
            if a[V["src"]] != b[V["src"]]:
                vals["src"] = 0
            _, nv = bmesh.utils.edge_split(e, a, t)
            for k, l in V.items():
                nv[l] = vals[k]
            nv[lay] = thr; new.add(nv)
    n = 0
    for f in {f for v in new for f in v.link_faces}:
        vs = [v for v in f.verts if v in new]
        if len(vs) == 2 and not any(vs[1] in e.verts for e in vs[0].link_edges):
            try:
                bmesh.utils.face_split(f, vs[0], vs[1]); n += 1
            except Exception:
                pass
    mid = float(np.mean(np.abs(np.array(ts) - 0.5) < 0.05)) if ts else 0
    print(f"cut along {key} = {thr}: {len(new)} new points, {n} faces split; share of cuts at the middle of an edge {mid:.2f} "
          f"(about 0.10 is even; near 1 means the value jumps between points and the edge will be a staircase)", flush=True)


SPLIT = SPLIT_
cut("lit", 0.5); cut("asis", 0.5); cut("glass", 0.5); cut("lum", SPLIT)
bm.faces.index_update()
bm.normal_update()


def mat(name, col, rough, coat=0.0, spec=0.5):
    m = bpy.data.materials.new(name); m.use_nodes = True; b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (col, col, col * 1.02, 1); b.inputs["Roughness"].default_value = rough
    b.inputs["Coat Weight"].default_value = coat; b.inputs["Coat Roughness"].default_value = 0.06
    b.inputs["Specular IOR Level"].default_value = spec
    return m


photo = bpy.data.images.load(PHOTO)
m_paint = mat("look_paint", E("PAINT", 0.85), E("PAINT_R", 0.3), E("COAT", 0.6))
m_trim = mat("look_trim", E("TRIM", 0.012), E("TRIM_R", 0.65), 0, 0.3)
m_glass = mat("look_glass", E("GLASS_TINT", 0.03), E("GLASS_R", 0.06), 0, 0.6)
ga = E("GLASS_ALPHA", 0.45)                          # below 1 = see-through glass (needs something inside: kit/rig/rig_car.py CABIN=1)
if ga < 1:
    m_glass.node_tree.nodes["Principled BSDF"].inputs["Alpha"].default_value = ga
    if hasattr(m_glass, "surface_render_method"):
        m_glass.surface_render_method = "BLENDED"
    else:
        m_glass.blend_method = "BLEND"
m_lit = mat("look_photo", 0.5, E("LIT_R", 0.85), spec=E("LIT_SPEC", 0.2))   # matte: a shiny finish greys dark printed parts
t1 = m_lit.node_tree.nodes.new("ShaderNodeTexImage"); t1.image = photo
m_lit.node_tree.links.new(t1.outputs["Color"], m_lit.node_tree.nodes["Principled BSDF"].inputs["Base Color"])
m_asis = mat("look_photo_asis", 0.0, E("ASIS_R", 0.9))   # matte: on a lumpy generated surface a shiny finish glints white
t2 = m_asis.node_tree.nodes.new("ShaderNodeTexImage"); t2.image = photo
b2 = m_asis.node_tree.nodes["Principled BSDF"]
m_asis.node_tree.links.new(t2.outputs["Color"], b2.inputs["Emission Color"]); b2.inputs["Emission Strength"].default_value = 1.0
m_alloy = mat("look_alloy", 0.55, 0.35); m_alloy.node_tree.nodes["Principled BSDF"].inputs["Metallic"].default_value = 0.8
m_keep = old_mat; m_keep.name = "look_keep"
kb = next(n for n in m_keep.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
for k in ("Normal", "Roughness", "Metallic"):        # the model's own relief and gloss maps are part of the rough look
    for l in list(kb.inputs[k].links):
        m_keep.node_tree.links.remove(l)
kb.inputs["Roughness"].default_value = 0.45; kb.inputs["Metallic"].default_value = 0.0
MATS = [m_paint, m_trim, m_glass, m_lit, m_asis, m_keep, m_alloy]            # same order as the kinds below

uvl = bm.loops.layers.uv.active
KEEP_SAT = E("KEEP_SAT", 0.35)
bm.faces.ensure_lookup_table()
PAINT, TRIM, GLASSY, LIT, ASIS, OWN, ALLOY = range(7)
dropped = 0
cls = np.zeros(len(bm.faces), np.int8); in_glass = np.zeros(len(bm.faces), bool); area = np.zeros(len(bm.faces)); pane_f = np.zeros(len(bm.faces), bool); lamp_f = np.zeros(len(bm.faces), bool)
for f in bm.faces:
    f.smooth = True
    vs = f.verts; n = len(vs)
    av = lambda k: sum(v[V[k]] for v in vs) / n
    srcs = {round(v[V["src"]]) for v in vs}
    one = len(srcs) == 1 and 0 not in srcs
    in_glass[f.index] = av("gpoly") > 0.5; area[f.index] = f.calc_area(); sure_glass = av("glass") > 0.5; pane_f[f.index] = av("pane") > 0.5; lamp_f[f.index] = av("lamp") > 0.5
    if not one and (av("asis") > 0.5 or av("lit") > 0.5):
        dropped += 1
    if one and (av("asis") > 0.5 or av("lit") > 0.5):
        cls[f.index] = ASIS if av("asis") > 0.5 else LIT
        for l in f.loops:
            l[uvl].uv = (l.vert[V["u"]], l.vert[V["v"]])
    elif sure_glass:
        cls[f.index] = GLASSY
    elif sum(l[L_sat] for l in f.loops) / n > KEEP_SAT:
        cls[f.index] = OWN
    else:
        cls[f.index] = PAINT if av("lum") > SPLIT else TRIM


print(f"faces inside the photo-part areas left out (their points did not all come from the same view): {dropped}", flush=True)


def islands(kind):
    """Connected patches of faces of one kind: (area, [face indices])."""
    done = np.zeros(len(bm.faces), bool); out = []
    for f in bm.faces:
        if done[f.index] or cls[f.index] != kind:
            continue
        comp = [f.index]; done[f.index] = True; st = [f]
        while st:
            x = st.pop()
            for e in x.edges:
                for g in e.link_faces:
                    if not done[g.index] and cls[g.index] == kind:
                        done[g.index] = True; comp.append(g.index); st.append(g)
        out.append((float(area[comp].sum()), comp))
    return out


# Number plate. A plate is flat, and a generated model's plate is not: the photo's letters laid over its lumps smear
# as soon as the car is seen from another side. So the plate is built new: a flat rectangle standing upright across
# the car, whose corners are the plate's four corners in the photo (PLATE, outer edge, photo pixels). How far forward
# it stands is fixed by symmetry: the depth at which its middle is on the car's centre line. The model's own plate
# under it becomes trim. The back of the car gets a copy (PLATE_REAR=0 for none), placed on the model's own back plate.
PLATES = []
if os.environ.get("PLATE"):
    C4 = np.array([[float(a) for a in q.split(",")] for q in os.environ["PLATE"].split()])
    def ray(x, y):
        d_ = R @ np.array([(x - IW / 2) / f_px, -(y - IH / 2) / f_px, -1.0]); return d_ / np.linalg.norm(d_)
    RAYS = [ray(x, y) for x, y in C4]
    on_plane = lambda y_: np.array([O + r_ * ((y_ - O[1]) / r_[1]) for r_ in RAYS])
    fcen = np.array([f.calc_center_median()[:] for f in bm.faces]); fnor = np.array([f.normal[:] for f in bm.faces])
    sgn = -1.0 if O[1] < 0 else 1.0                      # which end the photo shows: -1 = the nose
    end = fcen[:, 1].min() if sgn < 0 else fcen[:, 1].max()
    if "PLATE_Y" in os.environ:
        y0 = E("PLATE_Y", 0)
    else:
        if abs(RAYS[0][0]) < 0.08:
            print("WARNING: the photo looks almost straight along the car, so the plate's depth is poorly fixed; give PLATE_Y", flush=True)
        y0 = min(np.arange(end - 0.1, end - sgn * 0.6, -sgn * 0.001), key=lambda y_: abs(on_plane(y_)[:, 0].mean()))
    P4 = on_plane(y0); pc = P4.mean(0)
    pw = (np.linalg.norm(P4[1] - P4[0]) + np.linalg.norm(P4[2] - P4[3])) / 2
    ph = (np.linalg.norm(P4[3] - P4[0]) + np.linalg.norm(P4[2] - P4[1])) / 2
    print(f"number plate from the photo: {pw * 1000:.0f} x {ph * 1000:.0f} mm, middle {pc[2]:.3f} m up, at y {y0:.3f} "
          f"(a UK plate is 520 x 111 mm)", flush=True)
    UV4 = [(x / IW, 1 - y / IH) for x, y in C4]
    mg = E("PLATE_MARGIN", 0.02)

    def column(cx, cz, s_, mgx, mgz):
        """Faces of the model behind a plate-sized window at this end (s_ = -1 nose, +1 tail), facing outwards."""
        ends = (fcen[:, 1] * s_).max() * s_
        return ((np.abs(fcen[:, 0] - cx) < pw / 2 + mgx) & (np.abs(fcen[:, 2] - cz) < ph / 2 + mgz)
                & (fnor[:, 1] * s_ > 0.3) & ((ends - fcen[:, 1]) * s_ < 0.5))

    def surface(col, s_):
        """How far out the model's surface stands in a column (nearly its outermost face: the plate must not be buried)."""
        v_ = fcen[col, 1] * s_
        print(f"  surface under the plate: outermost {v_.max() * s_:.3f}, 99% {np.percentile(v_, 99) * s_:.3f}, 90% {np.percentile(v_, 90) * s_:.3f}, middle {np.median(v_) * s_:.3f}", flush=True)
        return float(np.percentile(v_, 99) * s_)

    # The plate stands on the MODEL's bumper, centred, at the size and height the photo gives. Where the photo's plate
    # is further out than the model's bumper (a generated bumper is flatter than the real one), following the photo
    # exactly would leave the plate floating in the air; PLATE_ON=photo does that anyway.
    col = column(0.0, pc[2], sgn, 0.0, 0.0)
    ys = surface(col, sgn) if col.any() else y0
    gap = (ys - y0) * sgn * -1
    on_model = os.environ.get("PLATE_ON", "model") == "model" and col.any()
    y_draw = ys + sgn * 0.004 if on_model or gap < 0.004 else y0
    Pd = on_plane(y_draw)
    if on_model:
        Pd[:, 0] -= Pd[:, 0].mean()
    wide = column(0.0, pc[2], sgn, mg, mg)
    box = wide & ((ys - fcen[:, 1]) * sgn < 0.1) & np.isin(cls, (PAINT, TRIM, LIT, ASIS))
    cls[box] = TRIM
    print(f"front plate: stands on the model's bumper, which is {gap * 1000:+.0f} mm further in than the photo puts the plate"
          if on_model else f"front plate: at the photo's own depth, {gap * 1000:+.0f} mm in front of the model's bumper", flush=True)
    print(f"front plate: {int(box.sum())} faces of the model's own plate set to trim", flush=True)
    PLATES.append(([tuple(q) for q in Pd], sgn))
    if E("PLATE_REAR", 1):
        # looked for at about the front plate's height: the model's own letters and plate, drawn pale on the dark bumper
        s2 = -sgn
        win = column(0.0, pc[2], s2, 0.1, 0.12)
        win &= (fcen[:, 2] > E("PLATE_REAR_Z0", 0)) & (fcen[:, 2] < E("PLATE_REAR_Z1", 9))
        marks = win & (cls == PAINT)
        if marks.any():                                  # only those on the surface the marks are on
            marks &= np.abs(fcen[:, 1] - np.median(fcen[marks, 1])) < 0.06
        if "PLATE_REAR_Z" in os.environ:
            zc = E("PLATE_REAR_Z", 0.5)
        elif area[marks].sum() > 0.002:
            zc = float((fcen[marks, 2] * area[marks]).sum() / area[marks].sum())
        else:
            zc = float(pc[2])
        col2 = column(0.0, zc, s2, 0.0, 0.0)
        if marks.any():                                  # stand on the marks' surface, not on a spare wheel hanging over it
            col2 &= np.abs(fcen[:, 1] - np.median(fcen[marks, 1])) < 0.08
        y2 = (surface(col2, s2) if col2.any() else (fcen[:, 1] * s2).max() * s2) + s2 * 0.004
        kill = column(0.0, zc, s2, 0.06, 0.06) & (cls == PAINT) & (np.abs(fcen[:, 1] - y2) < 0.1)
        cls[kill] = TRIM
        print(f"rear plate (a copy of the front one): middle {zc:.3f} m up, at y {y2:.3f}; {int(kill.sum())} pale faces of the model's own plate set to trim "
              f"(its marks covered {area[marks].sum() * 1e4:.0f} cm2)", flush=True)
        PLATES.append(([(-(q[0] - Pd[:, 0].mean()), y2, zc + q[2] - Pd[:, 2].mean()) for q in Pd], s2))


def share(comp, kind):
    """How much of a patch's rim borders faces of this kind (0 to 1)."""
    inside = set(comp); n_ = k_ = 0
    for i in comp:
        for e in bm.faces[i].edges:
            for g in e.link_faces:
                if g.index not in inside:
                    n_ += 1; k_ += cls[g.index] == kind
    return k_ / max(n_, 1)


def around(comp):
    """The kind most of a patch's neighbouring faces have."""
    inside = set(comp); count = {}
    for i in comp:
        for e in bm.faces[i].edges:
            for g in e.link_faces:
                if g.index not in inside:
                    count[int(cls[g.index])] = count.get(int(cls[g.index]), 0) + 1
    return max(count, key=count.get) if count else TRIM


# Clean-up along the mesh. The model's own colours have bright flecks in the windows (baked reflections) and stray
# specks along edges: small patches take the kind of what surrounds them.
n_g = n_t = n_p = n_l = 0
for a, comp in islands(PAINT):
    inside = in_glass[comp].mean() > 0.6
    if inside and a < E("GLASS_FLECK", 0.08):          # bright patch inside a window: glass
        cls[comp] = GLASSY; n_g += 1
    elif (a < E("LAMP_PATCH", 0.02) and share(comp, OWN) > 0.25) or (a < E("LAMP_CLEAR", 0.05) and lamp_f[comp].mean() > 0.8):
        cls[comp] = OWN; n_l += 1                      # a pale patch inside a lamp (its clear part): the lamp's own picture
    elif a < E("SPECK", 0.004):                        # stray pale speck: takes the kind that surrounds it
        k_ = around(comp) if E("SPECK_AROUND", 1) else TRIM
        if k_ != PAINT:
            cls[comp] = k_ if k_ in (TRIM, GLASSY) else TRIM; n_t += 1
for a, comp in islands(TRIM):
    if a < E("LAMP_PATCH", 0.02) and share(comp, OWN) > 0.25 and in_glass[comp].mean() < 0.5:
        cls[comp] = OWN; n_l += 1; continue            # a dark notch inside a lamp: the lamp's own picture too
    if a < E("SPECK_DARK", 0.0015) and in_glass[comp].mean() < 0.5 and (not E("SPECK_AROUND", 1) or around(comp) == PAINT):      # stray dark speck on paint
        cls[comp] = PAINT; n_p += 1
if PM is not None:
    # The photo and the model do not line up exactly (a mirror sits a little off), so the photo can lay a patch of
    # paint on a thing the model's own colours show as dark all over, or the reverse. A small patch that the model's
    # own colours contradict goes back.
    own_f = np.array([sum(v[V["own"]] for v in f.verts) / len(f.verts) for f in bm.faces]); lim = E("PAINT_ISLAND", 0.03); n_v = [0, 0]
    by_photo = np.array([sum(v[V["pm"]] >= 0 for v in f.verts) * 2 > len(f.verts) for f in bm.faces])
    for a, comp in islands(PAINT):
        if a < lim and by_photo[comp].mean() > 0.5 and (own_f[comp] * area[comp]).sum() / max(a, 1e-9) < SPLIT:
            cls[comp] = TRIM; n_v[0] += 1
    for a, comp in islands(TRIM):
        if (a < lim and by_photo[comp].mean() > 0.5 and in_glass[comp].mean() < 0.2 and around(comp) == PAINT
                and (own_f[comp] * area[comp]).sum() / max(a, 1e-9) > SPLIT):
            cls[comp] = PAINT; n_v[1] += 1
    print(f"small photo-made patches the model's own colours contradict: {n_v[0]} paint -> trim, {n_v[1]} trim -> paint", flush=True)
cls[(cls == TRIM) & in_glass] = GLASSY                 # dark faces inside a window outline are the glass
# a pane is flat: a patch of "glass" whose faces point every which way is a solid thing in front of a window (a mirror)
fn = np.array([f.normal[:] for f in bm.faces]); n_m = 0; off = 0
# glass given by a window outline must lie on that window's pane: a mirror housing or wiper arm stands in front of it
fc = np.array([f.calc_center_median()[:] for f in bm.faces]); onp = on_pane(fc, fn, 0.3)
stand = (cls == GLASSY) & in_glass & ~onp & ~pane_f
cls[stand] = TRIM
print(f"glass faces standing in front of their pane (mirror housings, wiper arms), set to trim: {int(stand.sum())}", flush=True)
for a, comp in islands(GLASSY):
    comp = np.array(comp)
    mean = (fn[comp] * area[comp][:, None]).sum(0); flatness = np.linalg.norm(mean) / max(area[comp].sum(), 1e-9)
    if area[comp].sum() > 0.02:
        print(f"  glass patch {area[comp].sum():.3f} m2 round ({fc[comp][:, 0].mean():+.2f}, {fc[comp][:, 1].mean():+.2f}, {fc[comp][:, 2].mean():.2f}): "
              f"flatness {flatness:.2f}, share placed by a pane's plane {pane_f[comp].mean():.2f}", flush=True)
    if flatness < E("PANE_FLAT", 0.9) and pane_f[comp].mean() < 0.7:
        cls[comp] = TRIM; n_m += 1
        continue
print(f"glass patches that are not flat panes, turned back to trim: {n_m}", flush=True)
# Windows the photo does not show (the back, and any the mirror could not reach): a large dark patch that lies wholly
# above the waist line can only be a window. Bright patches enclosed in it follow.
zc = np.array([f.calc_center_median().z for f in bm.faces]); n_w = 0
WAIST = E("WAIST", 0.98)
fn0 = np.array([f.normal[:] for f in bm.faces])
for a, comp in islands(TRIM):
    if a > 0.08 and zc[comp].min() > WAIST:
        comp = np.array(comp)
        flat0 = np.linalg.norm((fn0[comp] * area[comp][:, None]).sum(0)) / max(area[comp].sum(), 1e-9)
        if flat0 > 0.9:                               # a window is flat; a mirror housing joined to pillar trim is not
            cls[comp] = GLASSY; n_w += 1
# the spare wheel on the back door: its bright faces are the wheel, not paint
ys = np.array([f.calc_center_median().y for f in bm.faces]); xs = np.array([f.calc_center_median().x for f in bm.faces])
back = ys > ys.max() - 0.10
if os.environ.get("SPARE", "1") == "1" and back.sum() > 50:
    cx, cz = xs[back].mean(), zc[back].mean(); r = np.hypot(xs[back] - cx, zc[back] - cz).max()
    spare = (np.hypot(xs - cx, zc - cz) < r * 0.80) & (ys > ys.max() - 0.26) & (cls == PAINT)
    cls[spare] = ALLOY
    print(f"spare wheel at x {cx:.2f} z {cz:.2f} radius {r:.2f}: {int(spare.sum())} bright faces -> alloy", flush=True)
print(f"windows found by shape: {n_w}", flush=True)
print(f"clean-up: {n_g} bright patches in windows -> glass, {n_t} pale specks -> trim, {n_p} dark specks -> paint, {n_l} patches inside lamps -> the lamp's own picture", flush=True)
if os.environ.get("DEBUG_BOX"):                      # "x0,x1,y0,y1,z0,z1[;...]": what the faces in each box were classed as, and why
    names = ["paint", "trim", "glass", "photo", "as-is", "own", "alloy"]
    for bx_ in os.environ["DEBUG_BOX"].split(";"):
        bx = [float(t) for t in bx_.split(",")]; rows = {}
        for f in bm.faces:
            c = f.calc_center_median()
            if bx[0] < c.x < bx[1] and bx[2] < c.y < bx[3] and bx[4] < c.z < bx[5]:
                r = rows.setdefault(int(cls[f.index]), [])
                r.append([sum(v[V[k]] for v in f.verts) / len(f.verts) for k in ("lum", "glass", "gpoly", "src", "own", "pane")] + [area[f.index], f.normal.x, c.x,
                         sum(v[V["pm"]] >= 0 for v in f.verts) / len(f.verts), sum(round(v[V["src"]]) == 1 for v in f.verts) / len(f.verts), sum(round(v[V["src"]]) == 2 for v in f.verts) / len(f.verts)])
        print(f"DEBUG box {bx_}", flush=True)
        for k, r in sorted(rows.items()):
            r = np.array(r)
            print(f"DEBUG {names[k]:6s}: {len(r):5d} faces, {r[:, 6].sum():.3f} m2; final level {r[:, 0].mean():.2f}, model's own colour {r[:, 4].mean():.2f}, glass {r[:, 1].mean():.2f}, outline {r[:, 2].mean():.2f}, "
                  f"pane {r[:, 5].mean():.2f}; decided by the photo's paint mask {r[:, 9].mean():.2f}; seen directly {r[:, 10].mean():.2f}, by mirror {r[:, 11].mean():.2f}; facing-out {r[:, 7].mean():+.2f}, x {r[:, 8].min():.2f}..{r[:, 8].max():.2f}", flush=True)
# Flat panes: generated models sink and dimple their windows. Each pane's points are moved onto one plane (set at the
# front of the dimpled surface, so the frame round it hardly moves), which see-through glass needs.
if os.environ.get("FLATTEN", "0") == "1":      # off: on real generated bodies the pane patches run onto pillars and tear
    n_flat = 0
    for a, comp in islands(GLASSY):
        if a < 0.03:
            continue
        comp = np.array(comp); mean = (fn[comp] * area[comp][:, None]).sum(0); mean /= np.linalg.norm(mean) + 1e-12
        vs = list({v for i in comp for v in bm.faces[i].verts})
        P = np.array([v.co[:] for v in vs]); d = P @ mean
        VN = np.array([v.normal[:] for v in vs]) @ mean
        # the pane's level: the middle of the points that squarely face its way (not the patch's edges, which can run
        # onto a pillar or the roof and would push the whole pane outward)
        front = np.median(d[VN > 0.9]) if (VN > 0.9).sum() > 20 else np.median(d)
        inside = set(int(i) for i in comp)
        for v, dv in zip(vs, d):
            # a point shared with the frame round the pane may move only a little, or the frame's faces stretch into
            # shards; points wholly inside the pane go all the way
            edge = any(f.index not in inside for f in v.link_faces)
            move = front - dv
            if edge:
                move = max(-0.015, min(0.015, move))
            # only points that face the pane's way: a patch can run round a pillar, and those points belong to
            # another surface (pulled onto this plane they stick out as a sheet)
            if abs(move) < E("FLAT_REACH", 0.12) and np.array(v.normal[:]) @ mean > 0.75:
                v.co = v.co + Vector(mean * move)
        n_flat += 1
    bm.normal_update()
    print(f"panes flattened: {n_flat}", flush=True)
for f in bm.faces:
    f.material_index = int(cls[f.index])
NXP, NYP = 8, 2
for corners, s_ in PLATES:
    c_ = [Vector(q) for q in corners]; n_out = Vector((0, s_, 0)); back = -n_out * E("PLATE_THICK", 0.012)
    grid = {}
    for i in range(NXP + 1):
        for j in range(NYP + 1):
            a, b_ = i / NXP, j / NYP
            top = c_[0].lerp(c_[1], a); bot = c_[3].lerp(c_[2], a)
            ut = np.array(UV4[0]) * (1 - a) + np.array(UV4[1]) * a; ub = np.array(UV4[3]) * (1 - a) + np.array(UV4[2]) * a
            grid[i, j] = (bm.verts.new(top.lerp(bot, b_)), tuple(ut * (1 - b_) + ub * b_))
    made = []
    for i in range(NXP):
        for j in range(NYP):
            q = [grid[i, j], grid[i + 1, j], grid[i + 1, j + 1], grid[i, j + 1]]
            f = bm.faces.new([v for v, _ in q]); f.normal_update()
            if f.normal.dot(n_out) < 0:
                f.normal_flip()
            uvs = {v: uv for v, uv in q}
            for l in f.loops:
                l[uvl].uv = uvs[l.vert]
            f.material_index = ASIS; f.smooth = False; made.append(f)
    rim = [grid[i, 0][0] for i in range(NXP + 1)] + [grid[NXP, j][0] for j in range(1, NYP + 1)] + \
          [grid[i, NYP][0] for i in range(NXP - 1, -1, -1)] + [grid[0, j][0] for j in range(NYP - 1, 0, -1)]
    mid = sum((v.co for v in rim), Vector()) / len(rim)
    rear = [bm.verts.new(v.co + back) for v in rim]
    for k_ in range(len(rim)):                          # the plate's edge: a thin dark rim
        k2 = (k_ + 1) % len(rim)
        f = bm.faces.new([rim[k_], rim[k2], rear[k2], rear[k_]]); f.normal_update()
        if f.normal.dot(f.calc_center_median() - mid) < 0:
            f.normal_flip()
        f.material_index = TRIM; f.smooth = False
if PLATES:
    print(f"plates built: {len(PLATES)}", flush=True)
me.materials.clear()                                 # before the faces are written back: clearing resets every face's material
for m in MATS:
    me.materials.append(m)
bm.to_mesh(me); bm.free()
me.update()
idx = np.empty(len(me.polygons), np.int32); me.polygons.foreach_get("material_index", idx)
print("faces per material:", {m.name: int((idx == i).sum()) for i, m in enumerate(MATS)}, flush=True)
bpy.ops.export_scene.gltf(filepath=OUT, export_format="GLB", export_normals=True, export_image_format="WEBP", export_image_quality=92)
print("WROTE", OUT, os.path.getsize(OUT), "bytes", flush=True)
