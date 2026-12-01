"""Sidewall lettering strips for the kit's tyre, one PNG per compound: tyre_side_<compound>.png.
u = round the tyre (0..1), v = bead (bottom row) to shoulder (top row). The brand is invented; set your own.

  python3 -I kit/wheels/make_sidewall_tex.py <out dir>          (needs Pillow)

Then run make_wear_tex.py on the same folder to get the worn versions (tyre_side_<compound>_used.png).

Settings (environment):
  BRAND=NOVA  MODEL=P-ONE     the two words in the compound colour
  SIZE_TEXT=                  small size marking; default from RADIUS / RIM_IN / WIDTH_F (see wheelkit.py)
  COMPOUNDS=soft,medium,hard,inter,wet
  FONT_BIG= FONT_TEXT=        .ttf files; default the OFL fonts in kit/fonts (Archivo Black, Barlow Condensed Bold)
  TEX_W=4096 TEX_H=384        picture size
The letters are squashed sideways to cancel the texture's stretch round the tyre, using the sizes in wheelkit.py:
build the textures with the same RADIUS / RIM_IN as the wheels.
"""
import os
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from wheelkit import Spec

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
env = os.environ.get
spec = Spec()
W, H = int(env("TEX_W", 4096)), int(env("TEX_H", 384))
y_ = lambda v: round(v * H / 384)                     # rows below were placed on a 384-row strip
r_mid, side = spec.sidewall_mid_and_height()
squash = (H / side) / (W / (2 * 3.14159265 * r_mid))  # u texels are this much longer than v texels on the tyre
BRAND, MODEL = env("BRAND", "NOVA"), env("MODEL", "P-ONE")
SIZE_TEXT = env("SIZE_TEXT", spec.size_text())
ALL = {"soft": (214, 30, 36), "medium": (236, 196, 30), "hard": (235, 235, 235),
       "inter": (40, 170, 70), "wet": (30, 110, 210)}
names = env("COMPOUNDS", ",".join(ALL)).split(",")
unknown = [n for n in names if n not in ALL]
if unknown:
    raise SystemExit(f"unknown compound(s) {unknown}; choose from {list(ALL)}")
FONTS = HERE.parent / "fonts"
BIG = ImageFont.truetype(env("FONT_BIG", str(FONTS / "archivoblack" / "ArchivoBlack-Regular.ttf")), y_(230))
TEXT = env("FONT_TEXT", str(FONTS / "barlowcondensed" / "BarlowCondensed-Bold.ttf"))
MID, SMALL = ImageFont.truetype(TEXT, y_(150)), ImageFont.truetype(TEXT, y_(54))
RUBBER = (21, 21, 22)                                 # race rubber is near-black


def word(text, font, colour):
    box = font.getbbox(text)
    im = Image.new("RGBA", (box[2] - box[0] + 8, box[3] - box[1] + 8), (0, 0, 0, 0))
    ImageDraw.Draw(im).text((4 - box[0], 4 - box[1]), text, font=font, fill=colour)
    return im.resize((max(1, int(im.width / squash)), im.height), Image.LANCZOS)


def paste_centre(base, im, u, y):
    x, top = int(u * W - im.width / 2), int(y - im.height / 2)
    for dx in (-W, 0, W):                             # wrap across the seam
        base.paste(im, (x + dx, top), im)


rng = random.Random(7)
for name in names:
    col = ALL[name]
    img = Image.new("RGBA", (W, H), (*RUBBER, 255))
    d = ImageDraw.Draw(img)
    for _ in range(int(9000 * W * H / (4096 * 384))):  # moulded-rubber speckle so the sidewall isn't flat
        g = rng.randint(-6, 6)
        d.point((rng.randrange(W), rng.randrange(H)), fill=tuple(max(0, c + g) for c in RUBBER) + (255,))
    d.rectangle((0, y_(352), W, y_(370)), fill=(*col, 255))     # compound ring near the rim (bottom rows)
    d.rectangle((0, y_(326), W, y_(331)), fill=(40, 40, 42, 255))   # moulded line
    for u in (0.0, 0.5):
        paste_centre(img, word(BRAND, BIG, (*col, 255)), u + 0.08, y_(196))
        paste_centre(img, word(MODEL, MID, (*col, 255)), u + 0.25, y_(196))
        paste_centre(img, word(name.upper(), MID, (210, 210, 210, 255)), u + 0.36, y_(196))
        paste_centre(img, word(SIZE_TEXT, SMALL, (95, 95, 98, 255)), u + 0.44, y_(262))
    img = img.convert("RGB").filter(ImageFilter.GaussianBlur(0.6))
    img.save(OUT / f"tyre_side_{name}.png")
    print("wrote", OUT / f"tyre_side_{name}.png")
