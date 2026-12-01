"""Lay the decal layer from decal_bake.py over a paint picture of any size (e.g. 4K decals over 8K clean paint).

  python3 -I kit/paint/composite_decals.py <paint picture> <decal dir> <out.png>

<decal dir> holds decals_colour.png and decals_alpha.png. The layer is enlarged (or shrunk) to the paint's size
before mixing; both pictures are scaled with the decal colour still multiplied by its coverage, so letter edges
stay smooth with no coloured fringe. Mixing is done in linear light, as Blender's own mix would.
An 8K paint with a 4K decal layer takes ~15 s and 3.4 GB of memory.
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None


def srgb_to_linear(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def resized(a, size):
    """Scale a float picture (H, W, C) to size (W, H), channel by channel."""
    if a.shape[1::-1] == tuple(size):
        return a
    return np.stack([np.asarray(Image.fromarray(np.ascontiguousarray(a[..., i], np.float32)).resize(size, Image.BILINEAR)) for i in range(a.shape[2])], -1)


def load(path, mode):
    a = np.asarray(Image.open(path).convert(mode)).astype(np.float32) / 255
    return a[..., None] if a.ndim == 2 else a


def composite(paint, decal_dir):
    """paint: PIL image. Returns the painted PIL image (RGB) and the share of texels under a decal."""
    size = paint.size
    d = Path(decal_dir)
    alpha = np.clip(resized(load(d / "decals_alpha.png", "L"), size), 0, 1)
    colour = resized(srgb_to_linear(load(d / "decals_colour.png", "RGB")), size)   # already times coverage
    base = srgb_to_linear(np.asarray(paint.convert("RGB")).astype(np.float32) / 255)
    out = base * (1 - alpha) + colour
    return Image.fromarray((linear_to_srgb(out) * 255 + 0.5).astype(np.uint8)), float((alpha > 0.5).mean())


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    im, share = composite(Image.open(sys.argv[1]), sys.argv[2])
    im.save(sys.argv[3])
    print("WROTE", sys.argv[3], im.size, f"under decals {share * 100:.2f}% of the picture")
