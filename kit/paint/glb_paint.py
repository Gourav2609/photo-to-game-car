"""Take the body's paint pictures out of a game car glb, and put clean paint (+ decals) back in. No Blender needed.

  python3 -I kit/paint/glb_paint.py extract <car.glb> <out dir>
      writes body_color.png and body_normal.png (and body_orm.png if the body has a roughness/metal picture)

  python3 -I kit/paint/glb_paint.py apply <car.glb> <out.glb> [--paint clean.png] [--orm clean_orm.png]
                                          [--decals <decal dir>] [--max-size 4096] [--quality 82] [--png]
      --paint     the new body colour picture (default: the one already in the glb)
      --orm       roughness/metal picture from clean_paint.py (G = roughness, B = metal); without it the body
                  keeps its single roughness number
      --decals    folder with decals_colour.png + decals_alpha.png from decal_bake.py, laid over the paint
      --max-size  shrink the pictures to at most this many pixels a side (2048 is plenty for a game at 1080p)
      --quality   WebP quality (scripts/glb_webp.py); --png keeps PNG inside the glb (much bigger)
      Writes <out.glb>, and <out>_body_color.png so the final flat paint can be looked at.

The glb must come from scripts/make_game_car.py (a node named "body"). Only the body's material changes; its
old pictures are dropped from the file.
"""
import argparse, io, json, struct, subprocess, sys
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from composite_decals import composite  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
WEBP = HERE.parent.parent / "scripts" / "glb_webp.py"


def read_glb(path):
    data = Path(path).read_bytes()
    magic, _, _ = struct.unpack_from("<III", data, 0)
    if magic != 0x46546C67:
        sys.exit(f"{path} is not a glb")
    jlen = struct.unpack_from("<I", data, 12)[0]
    gltf = json.loads(data[20:20 + jlen])
    blen = struct.unpack_from("<I", data, 20 + jlen)[0]
    binary = data[28 + jlen:28 + jlen + blen]
    chunks = [binary[v.get("byteOffset", 0):v.get("byteOffset", 0) + v["byteLength"]] for v in gltf["bufferViews"]]
    return gltf, chunks


def write_glb(path, gltf, chunks):
    out_bin = bytearray()
    for v, c in zip(gltf["bufferViews"], chunks):
        while len(out_bin) % 4:
            out_bin.append(0)
        v["byteOffset"] = len(out_bin); v["byteLength"] = len(c); v["buffer"] = 0
        out_bin += c
    while len(out_bin) % 4:
        out_bin.append(0)
    gltf["buffers"] = [{"byteLength": len(out_bin)}]
    js = json.dumps(gltf, separators=(",", ":")).encode()
    js += b" " * ((4 - len(js) % 4) % 4)
    with open(path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(out_bin)))
        f.write(struct.pack("<II", len(js), 0x4E4F534A)); f.write(js)
        f.write(struct.pack("<II", len(out_bin), 0x004E4942)); f.write(out_bin)


def tex_source(tex):
    return tex.get("source", tex.get("extensions", {}).get("EXT_texture_webp", {}).get("source"))


def body_materials(gltf):
    nodes = [n for n in gltf["nodes"] if n.get("name", "").startswith("body") and "mesh" in n]
    if len(nodes) != 1:
        sys.exit(f"expected one node named body*, found {[n.get('name') for n in nodes]}")
    mesh = nodes[0]["mesh"]
    prims = gltf["meshes"][mesh]["primitives"]
    others = {p.get("material") for i, m in enumerate(gltf["meshes"]) if i != mesh for p in m["primitives"]}
    mats = []
    for p in prims:
        if "material" not in p:
            continue
        if p["material"] in others:                   # shared with a wheel: give the body its own copy
            gltf["materials"].append(json.loads(json.dumps(gltf["materials"][p["material"]])))
            p["material"] = len(gltf["materials"]) - 1
        if p["material"] not in mats:
            mats.append(p["material"])
    if not mats:
        sys.exit("the body has no material")
    return mats


def image_of(gltf, chunks, info):
    if not info:
        return None
    img = gltf["images"][tex_source(gltf["textures"][info["index"]])]
    return Image.open(io.BytesIO(chunks[img["bufferView"]]))


def add_texture(gltf, chunks, pil, name, like):
    buf = io.BytesIO(); pil.save(buf, "PNG")
    chunks.append(buf.getvalue())
    gltf["bufferViews"].append({"buffer": 0, "byteLength": len(chunks[-1])})
    gltf.setdefault("images", []).append({"name": name, "mimeType": "image/png", "bufferView": len(gltf["bufferViews"]) - 1})
    tex = {"source": len(gltf["images"]) - 1}
    if like and "sampler" in gltf["textures"][like["index"]]:
        tex["sampler"] = gltf["textures"][like["index"]]["sampler"]
    gltf.setdefault("textures", []).append(tex)
    info = {k: v for k, v in (like or {}).items() if k not in ("index", "scale", "strength")}
    info["index"] = len(gltf["textures"]) - 1
    return info


def prune(gltf, chunks):
    """Drop pictures nobody points at any more, and their data."""
    used_tex = set()

    def walk(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if k.endswith("Texture") and isinstance(v, dict) and "index" in v:
                    used_tex.add(v["index"])
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    walk(gltf.get("materials", []))
    tex_map = {old: new for new, old in enumerate(sorted(used_tex))}
    gltf["textures"] = [gltf["textures"][i] for i in sorted(used_tex)]

    def remap(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if k.endswith("Texture") and isinstance(v, dict) and "index" in v:
                    v["index"] = tex_map[v["index"]]
                remap(v)
        elif isinstance(o, list):
            for v in o:
                remap(v)
    remap(gltf.get("materials", []))

    used_img = sorted({tex_source(t) for t in gltf["textures"]} - {None})
    img_map = {old: new for new, old in enumerate(used_img)}
    gltf["images"] = [gltf["images"][i] for i in used_img]
    for t in gltf["textures"]:
        if "source" in t:
            t["source"] = img_map[t["source"]]
        ext = t.get("extensions", {}).get("EXT_texture_webp")
        if ext:
            ext["source"] = img_map[ext["source"]]

    used_bv = {a["bufferView"] for a in gltf.get("accessors", []) if "bufferView" in a}
    for a in gltf.get("accessors", []):
        sp = a.get("sparse")
        if sp:
            used_bv |= {sp["indices"]["bufferView"], sp["values"]["bufferView"]}
    used_bv |= {i["bufferView"] for i in gltf["images"] if "bufferView" in i}
    keep = sorted(used_bv)
    bv_map = {old: new for new, old in enumerate(keep)}
    gltf["bufferViews"] = [gltf["bufferViews"][i] for i in keep]
    chunks[:] = [chunks[i] for i in keep]
    for a in gltf.get("accessors", []):
        if "bufferView" in a:
            a["bufferView"] = bv_map[a["bufferView"]]
        sp = a.get("sparse")
        if sp:
            sp["indices"]["bufferView"] = bv_map[sp["indices"]["bufferView"]]
            sp["values"]["bufferView"] = bv_map[sp["values"]["bufferView"]]
    for i in gltf["images"]:
        if "bufferView" in i:
            i["bufferView"] = bv_map[i["bufferView"]]
    if not any("EXT_texture_webp" in t.get("extensions", {}) for t in gltf["textures"]):
        for key in ("extensionsUsed", "extensionsRequired"):
            if key in gltf:
                gltf[key] = [e for e in gltf[key] if e != "EXT_texture_webp"]
                if not gltf[key]:
                    del gltf[key]


def shrink(im, most):
    if most and max(im.size) > most:
        f = most / max(im.size)
        return im.resize((round(im.size[0] * f), round(im.size[1] * f)), Image.LANCZOS)
    return im


def extract(args):
    gltf, chunks = read_glb(args.glb)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    m = gltf["materials"][body_materials(gltf)[0]]
    pbr = m.get("pbrMetallicRoughness", {})
    for name, info in (("body_color", pbr.get("baseColorTexture")), ("body_normal", m.get("normalTexture")),
                       ("body_orm", pbr.get("metallicRoughnessTexture"))):
        im = image_of(gltf, chunks, info)
        if im is not None:
            im.save(out / f"{name}.png")
            print("wrote", out / f"{name}.png", im.size)


def apply(args):
    gltf, chunks = read_glb(args.glb)
    mats = body_materials(gltf)
    pbr0 = gltf["materials"][mats[0]].setdefault("pbrMetallicRoughness", {})
    paint = Image.open(args.paint).convert("RGB") if args.paint else image_of(gltf, chunks, pbr0.get("baseColorTexture"))
    if paint is None:
        sys.exit("no --paint given and the body has no colour picture")
    paint = paint.convert("RGB")
    if args.decals:
        paint, share = composite(paint, args.decals)
        print(f"decals cover {share * 100:.2f}% of the picture")
    paint = shrink(paint, args.max_size)
    out = Path(args.out)
    paint.save(out.with_name(out.stem + "_body_color.png"))
    colour_info = add_texture(gltf, chunks, paint, "body_color", pbr0.get("baseColorTexture"))
    orm_info = None
    if args.orm:
        orm = shrink(Image.open(args.orm).convert("RGB"), args.max_size)
        orm_info = add_texture(gltf, chunks, orm, "body_orm", pbr0.get("baseColorTexture"))
    for i in mats:
        pbr = gltf["materials"][i].setdefault("pbrMetallicRoughness", {})
        pbr["baseColorTexture"] = dict(colour_info)
        if orm_info:
            pbr["metallicRoughnessTexture"] = dict(orm_info)
            pbr["metallicFactor"] = 1.0; pbr["roughnessFactor"] = 1.0
    prune(gltf, chunks)
    if args.png:
        write_glb(out, gltf, chunks)
    else:
        raw = out.with_suffix(".raw.glb")
        write_glb(raw, gltf, chunks)
        subprocess.run([sys.executable, "-I", str(WEBP), str(raw), str(out), str(args.quality)], check=True)
        raw.unlink()
    print("WROTE", out, f"{out.stat().st_size / 1e6:.2f} MB")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract"); e.add_argument("glb"); e.add_argument("out")
    p = sub.add_parser("apply"); p.add_argument("glb"); p.add_argument("out")
    p.add_argument("--paint"); p.add_argument("--orm"); p.add_argument("--decals")
    p.add_argument("--max-size", type=int, default=0); p.add_argument("--quality", type=int, default=82)
    p.add_argument("--png", action="store_true")
    args = ap.parse_args()
    extract(args) if args.cmd == "extract" else apply(args)


if __name__ == "__main__":
    main()
