"""Draw sharp transparent decal pictures (sponsor names, race number) from a decal settings file.

  python3 -I kit/paint/make_decals.py <decals.json> <out dir>

Each entry with "text" becomes <out dir>/<name>.png, sized width_m x height_m at px_per_m pixels a metre (default
1400), so the picture has the same shape as the patch it covers on the car. The text is as large as fits with a
small margin. Entries with "picture" (your own transparent PNG) are skipped here; decal_bake.py uses them as they are.

Fields per entry: name, text, colour ("#ffffff"), width_m, height_m, slant (italic lean, e.g. 0.18), font,
outline ("#000000", optional) and outline_px. "font" is a folder name under kit/fonts (e.g. "archivoblack"),
a .ttf/.otf path, or left out for the first font found in kit/fonts. Use OFL or similar fonts only, and names
you own or invented: never real brands.
"""
import json, sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageFilter

KIT = Path(__file__).resolve().parent.parent
FONTS = KIT / "fonts"


def hex_rgb(h):
    h = h.lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def find_font(spec):
    if spec:
        p = Path(spec)
        if p.suffix.lower() in (".ttf", ".otf") and p.exists():
            return p
        hits = sorted((FONTS / spec).glob("*.[to]tf")) if (FONTS / spec).is_dir() else []
        if not hits:
            hits = sorted(q for q in FONTS.rglob("*.[to]tf") if spec.lower() in q.stem.lower())
    else:
        hits = sorted(FONTS.rglob("*.[to]tf"))
    if not hits:
        sys.exit(f"no font for {spec!r} under {FONTS}")
    return hits[0]


def fit(path, text, W, H):
    """Largest font size whose text fits in 92% of the width and 86% of the height."""
    lo, hi = 4, max(8, H * 2)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        b = ImageFont.truetype(str(path), mid).getbbox(text)
        if b[2] - b[0] <= W * 0.92 and b[3] - b[1] <= H * 0.86:
            lo = mid
        else:
            hi = mid
    return ImageFont.truetype(str(path), lo)


def draw(d, px_per_m):
    W, H = round(d["width_m"] * px_per_m), round(d["height_m"] * px_per_m)
    f = fit(find_font(d.get("font")), d["text"], W, H)
    # draw the shape as a grey mask and give the whole picture one colour: drawing coloured text straight onto a
    # transparent picture leaves dark half-transparent edge pixels that show as a fringe on the car
    mask = Image.new("L", (W, H), 0)
    b = f.getbbox(d["text"])
    ImageDraw.Draw(mask).text(((W - (b[2] - b[0])) / 2 - b[0], (H - (b[3] - b[1])) / 2 - b[1]), d["text"],
                              font=f, fill=255)
    slant = float(d.get("slant", 0))
    if slant:
        mask = mask.transform(mask.size, Image.AFFINE, (1, slant, -slant * H / 2, 0, 1, 0), Image.BICUBIC)
    im = Image.new("RGBA", (W, H), (*hex_rgb(d.get("colour", "#ffffff")), 0))
    if d.get("outline"):
        r = int(d.get("outline_px", max(2, H // 40)))
        ring = mask.filter(ImageFilter.MaxFilter(2 * r + 1))
        im = Image.new("RGBA", (W, H), (*hex_rgb(d["outline"]), 0))
        im.putalpha(ring)
        top = Image.new("RGBA", (W, H), (*hex_rgb(d.get("colour", "#ffffff")), 0))
        top.putalpha(mask)
        im = Image.alpha_composite(im, top)
    else:
        im.putalpha(mask)
    return im


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    S = json.loads(Path(sys.argv[1]).read_text())
    out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    px = float(S.get("px_per_m", 1400))
    for d in S["decals"]:
        if "text" not in d:
            continue
        im = draw(d, px)
        im.save(out / f"{d['name']}.png")
        print("wrote", d["name"], im.size, repr(d["text"]))


if __name__ == "__main__":
    main()
