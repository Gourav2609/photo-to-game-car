"""Sizes and shape of the kit's F1-style wheel, shared by the texture makers and the Blender scripts.
Plain Python + numpy (no Blender), so triangle counts and texture proportions can be checked without Blender:

  python3 kit/wheels/wheelkit.py          prints the triangle count per wheel for a few detail levels

Settings (environment), metres unless said:
  RADIUS=0.358                tyre outer radius
  RIM_IN=18                   rim diameter in inches
  WIDTH_F=0.305 WIDTH_R=0.405 tyre widths, front and rear

The shape was drawn for an 18 inch rim and a 0.358 m tyre. Other sizes stretch it: the tyre's side profile is
spread between the bead and the tread, and the rim lip, cover, retaining ring and nut grow with the rim.

Wheel axis = X, the wheel's outer face = +X (the car's left side), up = +Z, centre at the origin.
"""
import math
import os

import numpy as np

# the reference wheel the profile numbers below were measured on
R0, RIM0, BEAD0, SHOULDER0 = 0.358, 0.2286, 0.240, 0.345

MATERIALS = ("rubber_sidewall", "rubber_tread", "wheel_lip", "wheel_cover_carbon", "wheel_retainer",
             "wheel_nut", "wheel_bore")
SIDE, TREAD, LIP, COVER, RETAINER, NUT, BORE = range(len(MATERIALS))

# half the tyre's cross-section: (x as a share of half the width, radius on the reference wheel), bead -> crown
TYRE_HALF = [(0.80, BEAD0 - 0.004), (0.95, 0.258), (1.035, 0.290), (1.03, 0.318), (0.97, 0.336),
             (0.86, 0.350), (0.70, R0 - 0.002), (0.40, R0), (0.0, R0 + 0.0015)]


class Spec:
    def __init__(self, radius=None, rim_in=None, width_f=None, width_r=None):
        env = os.environ.get
        self.R = float(radius if radius is not None else env("RADIUS", 0.358))
        self.rim_in = float(rim_in if rim_in is not None else env("RIM_IN", 18))
        self.RIM = self.rim_in * 0.0254 / 2
        self.width = {"F": float(width_f if width_f is not None else env("WIDTH_F", 0.305)),
                      "R": float(width_r if width_r is not None else env("WIDTH_R", 0.405))}
        self.k = self.RIM / RIM0                          # rim parts scale with the rim
        self.bead = self.RIM + (BEAD0 - RIM0) * self.k
        if self.R < self.bead + 0.05:
            raise ValueError(f"tyre radius {self.R} m leaves no sidewall over a {self.rim_in} inch rim")
        self.shoulder = self.tyre_r(SHOULDER0)
        self.retainer_edge = 0.075 * self.k               # radius at the edge of the retaining-ring picture

    def tyre_r(self, r_ref):
        """A radius on the reference tyre, moved onto this tyre (bead and tread stay put, the sidewall stretches)."""
        return self.bead + (r_ref - BEAD0) * (self.R - self.bead) / (R0 - BEAD0)

    def sidewall_mid_and_height(self):
        return (self.bead + self.shoulder) / 2, self.shoulder - self.bead

    def size_text(self):
        return f"{round(self.width['F'] * 1000)}/{round(self.R * 2000)} R{self.rim_in:g}"


def spline(pts, n):
    """Catmull-Rom through pts, n points per span."""
    p = np.array(pts, float)
    p = np.vstack([p[0], p, p[-1]])
    out = []
    for i in range(1, len(p) - 2):
        p0, p1, p2, p3 = p[i - 1], p[i], p[i + 1], p[i + 2]
        for t in np.linspace(0, 1, n, endpoint=False):
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t
                              + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    out.append(p[-2])
    return np.array(out)


class Mesh:
    def __init__(self):
        self.verts, self.faces, self.mats, self.flat = [], [], [], []

    def add_face(self, idx, mat, flat=False):
        self.faces.append(tuple(idx)); self.mats.append(mat); self.flat.append(flat)

    def ring(self, profile, seg, mat):
        """Spin a profile [(x, r), ...] round the X axis."""
        start, n = len(self.verts), len(profile)
        for k in range(seg):
            a = 2 * math.pi * k / seg
            c, s = math.cos(a), math.sin(a)
            self.verts.extend((x, r * c, r * s) for x, r in profile)
        first = len(self.faces)
        for k in range(seg):
            A, B = start + k * n, start + ((k + 1) % seg) * n
            for i in range(n - 1):
                self.add_face((A + i, A + i + 1, B + i + 1, B + i), mat)
        return range(first, len(self.faces))

    def star_nut(self, x0, x1, r_out, r_in, points, mat):
        pts = []
        for k in range(points * 2):
            a = math.pi * k / points
            rr = r_out if k % 2 == 0 else r_in
            pts.append((math.cos(a) * rr, math.sin(a) * rr))
        m, lo = len(pts), len(self.verts)
        self.verts.extend((x0, y, z) for y, z in pts)
        hi = len(self.verts)
        self.verts.extend((x1, y, z) for y, z in pts)
        for i in range(m):
            self.add_face((lo + i, lo + (i + 1) % m, hi + (i + 1) % m, hi + i), mat, True)
        self.add_face([hi + i for i in range(m)], mat, True)
        self.add_face([lo + i for i in reversed(range(m))], mat, True)

    def centre(self, f):
        return np.mean([self.verts[i] for i in self.faces[f]], axis=0)

    def triangles(self):
        return sum(len(f) - 2 for f in self.faces)


def wheel_mesh(spec, width, seg, dens):
    """One wheel. seg = segments round the wheel, dens = points per step of the tyre's side curve.
    Face winding is not made consistent here; build_wheels.py does that in Blender."""
    h, k, RIM = width / 2, spec.k, spec.RIM
    half = [(f * h, spec.tyre_r(r)) for f, r in TYRE_HALF]
    prof = spline(half + [(-x, r) for x, r in reversed(half[:-1])], dens)
    m = Mesh()
    tyre = m.ring([tuple(p) for p in prof], seg, TREAD)
    for f in tyre:                                        # sidewall = outer part of each side, below the shoulder
        c = m.centre(f)
        if abs(c[0]) > h * 0.78 and math.hypot(c[1], c[2]) < spec.shoulder + 0.004 * k:
            m.mats[f] = SIDE
    lip_x = h * 0.80
    face_x = min(h * 0.55, 0.095 * k)
    d = lambda v: v * k
    m.ring([(lip_x, RIM), (-lip_x, RIM)], seg, LIP)                                       # barrel
    m.ring([(lip_x + d(0.004), RIM + d(0.010)), (lip_x + d(0.006), RIM - d(0.002)),
            (lip_x - d(0.004), RIM - d(0.012))], seg, LIP)
    # carbon cover: raised outer ring, flat face, then a deep bowl down to the hub
    m.ring([(lip_x - d(0.004), RIM - d(0.012)), (face_x + d(0.004), RIM - d(0.030)), (face_x, RIM - d(0.046)),
            (face_x - d(0.004), d(0.140)), (face_x - d(0.020), d(0.105)), (face_x - d(0.035), d(0.087)),
            (face_x - d(0.040), d(0.080))], seg, COVER)
    m.ring([(face_x - d(0.040), d(0.080)), (face_x - d(0.050), d(0.074)), (face_x - d(0.052), d(0.060))], seg, BORE)
    m.ring([(face_x - d(0.052), d(0.072)), (face_x - d(0.052), d(0.044))], seg, RETAINER)   # cut-outs are in its picture
    m.star_nut(face_x - d(0.066), face_x - d(0.050), d(0.042), d(0.0385), 16, NUT)
    m.ring([(face_x - d(0.0498), d(0.016)), (face_x - d(0.064), d(0.016)), (face_x - d(0.064), d(0.0005))],
           max(16, seg // 2), BORE)
    return m


def uv(spec, width, co, centre, mat):
    """Texture position of one face corner. co = the corner, centre = its face's centre (for the seam)."""
    x, y, z = co
    if mat == RETAINER:
        e = 2 * spec.retainer_edge
        return 0.5 + y / e, 0.5 + z / e
    if mat == COVER:                                      # flat projection, picture edge = rim radius
        return 0.5 + y / (2 * spec.RIM), 0.5 + z / (2 * spec.RIM)
    if mat not in (SIDE, TREAD):
        return 0.5, 0.5
    ang_c = math.atan2(centre[2], centre[1]) / (2 * math.pi) % 1.0
    u = math.atan2(z, y) / (2 * math.pi) % 1.0
    if u - ang_c > 0.5:
        u -= 1
    if ang_c - u > 0.5:
        u += 1
    if mat == TREAD:                                      # u round the tyre, v across it
        return u, min(max(x / width + 0.5, 0.0), 1.0)
    if x > 0:                                             # mirrored so the lettering reads right on both sides
        u = -u
    rr = (math.hypot(y, z) - spec.bead) / (spec.shoulder - spec.bead)
    return u, min(max(rr, 0.0), 1.0)


if __name__ == "__main__":
    s = Spec()
    print(f"radius {s.R} m, rim {s.rim_in:g} in, widths {s.width}, sidewall text '{s.size_text()}'")
    for seg, dens in ((24, 2), (32, 2), (40, 2), (160, 7)):
        print(f"SEG={seg} DENS={dens}:", {a: wheel_mesh(s, w, seg, dens).triangles() for a, w in s.width.items()},
              "triangles per wheel")
