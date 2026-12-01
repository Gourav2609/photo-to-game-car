"""Re-encode every texture inside a .glb as WebP (EXT_texture_webp) to make the file small.

  /opt/homebrew/bin/python3.13 -I tools/glb_webp.py <in.glb> <out.glb> [quality]

Images with transparency keep it. Needs Pillow.
"""
import io, json, struct, sys
from PIL import Image

src, dst = sys.argv[1], sys.argv[2]
quality = int(sys.argv[3]) if len(sys.argv) > 3 else 82
data = open(src, "rb").read()
magic, version, _ = struct.unpack_from("<III", data, 0)
assert magic == 0x46546C67, "not a glb"
jlen, jtype = struct.unpack_from("<II", data, 12)
gltf = json.loads(data[20:20 + jlen])
blen, btype = struct.unpack_from("<II", data, 20 + jlen)
binary = data[28 + jlen:28 + jlen + blen]

views = gltf["bufferViews"]
chunks = [binary[v.get("byteOffset", 0):v.get("byteOffset", 0) + v["byteLength"]] for v in views]
for img in gltf.get("images", []):
    if "bufferView" not in img or img.get("mimeType") == "image/webp":
        continue
    im = Image.open(io.BytesIO(chunks[img["bufferView"]]))
    has_alpha = im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info)
    im = im.convert("RGBA" if has_alpha else "RGB")
    if has_alpha and im.getchannel("A").getextrema()[0] >= 250:
        im = im.convert("RGB")
    out = io.BytesIO()
    im.save(out, "WEBP", quality=quality, method=6)
    chunks[img["bufferView"]] = out.getvalue()
    img["mimeType"] = "image/webp"
for tex in gltf.get("textures", []):
    if "source" in tex:
        tex.setdefault("extensions", {})["EXT_texture_webp"] = {"source": tex.pop("source")}
for key in ("extensionsUsed", "extensionsRequired"):
    lst = gltf.setdefault(key, [])
    if "EXT_texture_webp" not in lst:
        lst.append("EXT_texture_webp")

# repack the binary chunk (4-byte aligned)
out_bin = bytearray()
for v, c in zip(views, chunks):
    while len(out_bin) % 4:
        out_bin.append(0)
    v["byteOffset"] = len(out_bin); v["byteLength"] = len(c)
    out_bin += c
while len(out_bin) % 4:
    out_bin.append(0)
gltf["buffers"][0]["byteLength"] = len(out_bin)
js = json.dumps(gltf, separators=(",", ":")).encode()
js += b" " * ((4 - len(js) % 4) % 4)
total = 12 + 8 + len(js) + 8 + len(out_bin)
with open(dst, "wb") as f:
    f.write(struct.pack("<III", 0x46546C67, 2, total))
    f.write(struct.pack("<II", len(js), 0x4E4F534A)); f.write(js)
    f.write(struct.pack("<II", len(out_bin), 0x004E4942)); f.write(out_bin)
print(f"WEBP {src} -> {dst}: {len(data) / 1e6:.2f} MB -> {total / 1e6:.2f} MB")
