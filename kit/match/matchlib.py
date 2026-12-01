"""Shared code for the photo-matching kit (kit/match): read a car .glb without Blender, load photos, project
3D points through a solved camera and draw the car's silhouette.

Needs Python 3 with numpy, Pillow and OpenCV (opencv-python). Not run on its own.

Frames and units
- 3D points are in the game convention as Blender shows it: metres, nose toward -Y, the car's left toward +X,
  up +Z. A .glb stores +Y up with the nose toward +Z; read_car() turns it round the same way Blender's importer
  does: (x, y, z) in the file -> (x, -z, y).
- Picture points are in pixels of the full-size photo, measured from the top-left CORNER of the picture
  (the centre of the top-left pixel is 0.5, 0.5). They scale exactly when a picture is resized.
- A camera (camera.json) is stored twice: OpenCV terms (rvec, tvec, f_px, principal point at the picture's
  centre) and Blender terms (location, rotation_matrix, lens_mm on a 36 mm wide sensor).
"""
import json
import re
import struct

import numpy as np

WHEELS = ("FL", "FR", "RL", "RR")
WHEEL_RE = re.compile(r"wheel[\s_.-]*(FL|FR|RL|RR)(?![A-Za-z])", re.I)
SENSOR_MM = 36.0

# ---------------------------------------------------------------- reading a .glb

_COMP = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
_NORM = {5120: 127.0, 5121: 255.0, 5122: 32767.0, 5123: 65535.0}


def _read_glb(path):
    data = open(path, "rb").read()
    if data[:4] != b"glTF":
        raise SystemExit(f"{path}: not a .glb file (a .gltf with a separate .bin is not supported; "
                         "export as .glb)")
    length = struct.unpack_from("<I", data, 8)[0]
    off, js, binc = 12, None, b""
    while off < length:
        clen, ctype = struct.unpack_from("<I4s", data, off)
        chunk = data[off + 8: off + 8 + clen]
        if ctype == b"JSON":
            js = json.loads(chunk)
        elif ctype == b"BIN\x00":
            binc = chunk
        off += 8 + clen
    return js, binc


def _accessor(js, binc, i):
    a = js["accessors"][i]
    if "sparse" in a or "bufferView" not in a:
        raise SystemExit("this .glb uses sparse accessors, which the kit does not read")
    bv = js["bufferViews"][a["bufferView"]]
    if bv.get("extensions"):
        raise SystemExit("this .glb has compressed geometry (" + ", ".join(bv["extensions"]) + "). Save an "
                         "uncompressed copy first, e.g. npx @gltf-transform/cli copy in.glb out.glb, or "
                         "re-export from Blender.")
    dt = np.dtype(_COMP[a["componentType"]])
    n = _NCOMP[a["type"]]
    start = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
    stride = bv.get("byteStride") or dt.itemsize * n
    arr = np.ndarray((a["count"], n), dtype=dt, buffer=binc, offset=start, strides=(stride, dt.itemsize))
    if dt.kind == "f":
        return arr.astype(np.float64)
    if a.get("normalized"):
        return np.maximum(arr.astype(np.float64) / _NORM[a["componentType"]], -1.0)
    return arr.astype(np.int64)


def _quat_matrix(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _local(node):
    if "matrix" in node:
        return np.array(node["matrix"], np.float64).reshape(4, 4).T
    M = np.eye(4)
    M[:3, :3] = _quat_matrix(node.get("rotation", [0, 0, 0, 1])) * np.array(node.get("scale", [1, 1, 1]))
    M[:3, 3] = node.get("translation", [0, 0, 0])
    return M


def read_car(path):
    """Every triangle mesh in the .glb's scene, in the Blender game frame.

    Returns {"V": (n, 3) points, "T": (m, 3) triangle corner indices into V, "parts": [{"name", "chain", "wheel",
    "start", "end"}]}. A part is one mesh node; "chain" is its name and its parents' names, "wheel" is FL/FR/RL/RR
    if any of those names reads like wheel_FL (else None). Skinned meshes are taken in their rest pose.
    """
    js, binc = _read_glb(path)
    for mesh in js.get("meshes", []):
        for prim in mesh["primitives"]:
            if "KHR_draco_mesh_compression" in prim.get("extensions", {}):
                raise SystemExit("this .glb uses Draco compression; save an uncompressed copy first")
    to_blender = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], np.float64)
    V, T, parts = [], [], []
    count = 0

    def walk(i, parent_M, chain):
        nonlocal count
        node = js["nodes"][i]
        M = parent_M @ _local(node)
        name = node.get("name", f"node{i}")
        chain = chain + [name]
        if "mesh" in node:
            mesh = js["meshes"][node["mesh"]]
            names = chain + [mesh.get("name", "")]
            m = next((WHEEL_RE.search(n) for n in reversed(names) if WHEEL_RE.search(n)), None)
            start = count
            for prim in mesh["primitives"]:
                if prim.get("mode", 4) != 4 or "POSITION" not in prim["attributes"]:
                    continue
                p = _accessor(js, binc, prim["attributes"]["POSITION"])
                idx = (_accessor(js, binc, prim["indices"]).ravel() if "indices" in prim
                       else np.arange(len(p)))
                p = p @ M[:3, :3].T + M[:3, 3]
                V.append(p @ to_blender.T)
                T.append(idx.reshape(-1, 3) + count)
                count += len(p)
            if count > start:
                parts.append({"name": name, "chain": chain, "wheel": m.group(1).upper() if m else None,
                              "start": start, "end": count})
        for c in node.get("children", []):
            walk(c, M, chain)

    scene = js["scenes"][js.get("scene", 0)] if js.get("scenes") else {"nodes": list(range(len(js["nodes"])))}
    for i in scene["nodes"]:
        walk(i, np.eye(4), [])
    if not V:
        raise SystemExit(f"{path}: no triangle meshes found")
    return {"V": np.vstack(V), "T": np.vstack(T), "parts": parts}


def wheel_points(car):
    """{"FL": points of that wheel, ...} for the wheels found by name, and the points of everything else."""
    wheels, other = {}, np.ones(len(car["V"]), bool)
    for p in car["parts"]:
        if p["wheel"]:
            wheels.setdefault(p["wheel"], []).append(car["V"][p["start"]:p["end"]])
            other[p["start"]:p["end"]] = False
    return {k: np.vstack(v) for k, v in wheels.items()}, car["V"][other]


# ---------------------------------------------------------------- pictures

def load_image(path):
    """A photo or render as a BGR uint8 array, turned upright the way phones mark it (EXIF), as browsers do."""
    import cv2
    from PIL import Image, ImageOps
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)


def load_mask(path, size=None):
    """A white-on-black PNG as a bool array, resized to size=(w, h) if given."""
    import cv2
    m = load_image(path)[..., 1]
    if size and (m.shape[1], m.shape[0]) != tuple(size):
        m = cv2.resize(m, tuple(size), interpolation=cv2.INTER_LINEAR)
    return m > 127


def fit_width(w, h, most):
    """Width and height after shrinking to at most `most` pixels wide (never enlarges)."""
    if w <= most:
        return w, h
    return most, max(1, round(h * most / w))


# ---------------------------------------------------------------- cameras

def camera_from_cv(rvec, tvec, f_px, width, height):
    """camera.json contents from an OpenCV pose (world = Blender game frame) and focal length in pixels."""
    import cv2
    R, _ = cv2.Rodrigues(np.asarray(rvec, np.float64).reshape(3, 1))
    t = np.asarray(tvec, np.float64).ravel()
    C = -R.T @ t
    Rb = np.diag([1.0, -1.0, -1.0]) @ R          # OpenCV camera axes (x right, y down, z ahead) -> Blender's
    return {"image": {"width": int(width), "height": int(height)},
            "f_px": float(f_px), "lens_mm": float(f_px * SENSOR_MM / width), "sensor_width_mm": SENSOR_MM,
            "location": C.tolist(), "rotation_matrix": Rb.T.tolist(),
            "rvec": np.asarray(rvec, np.float64).ravel().tolist(), "tvec": t.tolist()}


def camera_cv(cam, width=None):
    """(R, t, K) for drawing at `width` pixels wide (default: the photo's own size)."""
    import cv2
    W, H = cam["image"]["width"], cam["image"]["height"]
    s = (width or W) / W
    R, _ = cv2.Rodrigues(np.asarray(cam["rvec"], np.float64).reshape(3, 1))
    K = np.array([[cam["f_px"] * s, 0, W * s / 2], [0, cam["f_px"] * s, H * s / 2], [0, 0, 1]])
    return R, np.asarray(cam["tvec"], np.float64), K


def project(P, R, t, K):
    """3D points -> (picture points (n, 2), depth along the view (n,))."""
    c = P @ R.T + t
    z = c[:, 2]
    uv = c[:, :2] / np.where(np.abs(z) < 1e-9, 1e-9, z)[:, None] * K[0, 0] + K[:2, 2]
    return uv, z


def silhouette(car, R, t, K, w, h):
    """The car's outline as a bool (h, w) picture: every triangle filled, nothing shaded.

    Draws one triangle at a time: cv2.fillPoly with many shapes at once cancels out where they overlap.
    """
    import cv2
    uv, z = project(car["V"], R, t, K)
    tri = car["T"]
    ok = (z[tri] > 1e-3).all(1)
    p = uv[tri[ok]]
    lo, hi = p.min(1), p.max(1)
    inside = (hi[:, 0] >= 0) & (lo[:, 0] <= w) & (hi[:, 1] >= 0) & (lo[:, 1] <= h)
    p = p[inside]
    # 4 bits of sub-pixel precision; -0.5 because OpenCV puts pixel centres on whole numbers
    q = np.clip(np.round((p - 0.5) * 16), -2 ** 28, 2 ** 28).astype(np.int32)
    m = np.zeros((h, w), np.uint8)
    for tr in q:
        cv2.fillConvexPoly(m, tr, 255, cv2.LINE_8, 4)
    return m > 0


def outline(mask, thickness=2):
    """Edge pixels of a bool mask, for drawing an outline over a picture."""
    import cv2
    m = mask.astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * thickness + 1, 2 * thickness + 1))
    return (cv2.dilate(m, k) > 0) & ~(cv2.erode(m, k) > 0)


def lab(img, blur=1.5):
    """CIE Lab (L 0-100) of a BGR picture after a light blur, so one-pixel noise doesn't count as difference."""
    import cv2
    if blur:
        img = cv2.GaussianBlur(img, (0, 0), blur)
    return cv2.cvtColor(img.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)


def load_json(path):
    with open(path) as f:
        return json.load(f)


def save_json(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)
        f.write("\n")
