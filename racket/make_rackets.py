"""Makes the rackets: the meshes of the head shapes and the textures of the designs, after photos of the real ones.

Meshes (<game>/assets/models/racket/<shape>.obj, two surfaces: Strings, Frame), one per head shape in SHAPES: the
hoop, whose bottom is the bridge, the two arms, the shaft, the handle and the grommets, in the place and size the
hand holds it (see SWEET_SPOT, racket.tscn).

The frame texture (4096 x 1024) unrolls these parts, so that paint and letters are drawn straight:
  hoop     along: the angle clockwise from the bottom (-180 to 180 degrees, 0 at the top, seen from the front);
           down: around the profile, from the middle of the outer wall over the front, the inner wall and the back
  arms     the same, the left one from the shaft up to the hoop, the right one from the hoop down to the shaft
  shaft, handle   along: from the hoop to the butt; and the butt cap
A design paints the front half (rows 0 to 0.5) of the hoop and the arms; the back is the same turned by 180 degrees,
so it reads the right way round there, too. The alpha is how metallic the paint is.

Run:  python make_rackets.py [--textures] [design ...]     (--textures: not the meshes)
"""

import os
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
GAME = Path(os.environ.get("PELOTA_GAME", HERE.parents[1] / "pelota"))
MODELS = GAME / "assets/models/racket"
OUT_DIR = MODELS / "textures/designs"
FONT = str(GAME / "assets/fonts/Lato-Black.ttf")

## The sweet spot marker of racket.tscn: columns are across the racket, to the tip, off the strings; then its origin
SWEET_SPOT = np.array([[0.467805, -0.854353, 0.226362], [0.867289, 0.394417, -0.30372], [0.170203, 0.338403, 0.925481]])
SWEET_ORIGIN = np.array([-0.13126, 0.065617, 0.05207])

W, H = 4096, 1024
# Regions of the frame texture: left, top, right, bottom
HOOP = (0, 0, 4096, 480)
LEFT_ARM, RIGHT_ARM = (0, 490, 2040, 730), (2056, 490, 4096, 730)
SHAFT, HANDLE = (0, 742, 600, 1002), (612, 742, 3300, 1002)
CAP, PEGS = (3330, 742, 3590, 1002), (3640, 762, 3700, 822)

## Half widths (m) of the head's middle line and its height, how square it is (2: an ellipse) at the top and the
## bottom, how much narrower the bottom is, half the beam's width across and off the strings, how boxy its profile is
SHAPES = {
    "box": dict(a=0.1235, b=0.1655, top=2.10, bottom=2.10, egg=0.035, w=0.0060, d=0.0106, boxy=3.6),
    "aero": dict(a=0.1255, b=0.1660, top=2.10, bottom=2.15, egg=0.030, w=0.0066, d=0.0126, boxy=2.5),
    "isometric": dict(a=0.1255, b=0.1640, top=2.75, bottom=2.25, egg=0.060, w=0.0062, d=0.0116, boxy=2.9),
}
MIDDLE_Y = 0.0045
ARM_ANGLE = 131.0
SHAFT_TOP, GRIP_TOP, BUTT = -0.258, -0.300, -0.4955
HOOP_STEPS, ARM_STEPS, SIDES = 132, 26, 20
## The strings' texture covers this much (m) around the middle of the head
STRINGS_WIDTH, STRINGS_HEIGHT = 0.262, 0.346


# --- Meshes -------------------------------------------------------------------------------------


def head_line(shape, degrees):
    """The middle line of the head at angles clockwise from the top."""
    t = np.radians(degrees)
    up = (np.cos(t) + 1.0) / 2.0
    n = shape["bottom"] + (shape["top"] - shape["bottom"]) * up * up * (3 - 2 * up)
    x = np.sign(np.sin(t)) * np.abs(np.sin(t)) ** (2.0 / n) * shape["a"] * (1 - shape["egg"] * (1 - up) * 2)
    y = np.sign(np.cos(t)) * np.abs(np.cos(t)) ** (2.0 / n) * shape["b"]
    return np.stack([x, y + MIDDLE_Y], -1)


def even_angles(shape, start, end, count):
    """Angles whose points on the head are evenly far apart."""
    fine = np.linspace(start, end, 4000)
    line = head_line(shape, fine)
    length = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
    return np.interp(np.linspace(0, length[-1], count), length, fine)


def profile(w, d, boxy, sides=SIDES):
    """Points around the beam (outward, off the strings), evenly spaced: from the outside over the front."""
    fine = np.linspace(0, 2 * np.pi, 2000)
    out = np.sign(np.cos(fine)) * np.abs(np.cos(fine)) ** (2 / boxy) * w
    off = np.sign(np.sin(fine)) * np.abs(np.sin(fine)) ** (2 / boxy) * d
    length = np.concatenate([[0], np.cumsum(np.hypot(np.diff(out), np.diff(off)))])
    at = np.linspace(0, length[-1], sides + 1)
    return np.stack([np.interp(at, length, out), np.interp(at, length, off)], -1)


class Mesh:
    def __init__(self):
        self.vertices, self.normals, self.uvs, self.faces = [], [], [], []
        self.count = 0

    def grid(self, points, uvs, closed=False):
        """A sheet of points (rows, columns, 3); its normals point to the right of a row going down the rows."""
        rows, columns = points.shape[:2]
        along = np.gradient(points, axis=0)
        if closed:
            along[0] = along[-1] = points[1] - points[-2]
        ring = points[:, :-1]
        across = np.roll(ring, -1, 1) - np.roll(ring, 1, 1)
        across = np.concatenate([across, across[:, :1]], 1)
        normals = np.cross(across, along)
        normals /= np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-12)
        middle = points[:, :-1].mean(1, keepdims=True)
        if ((points - middle) * normals).sum() < 0:
            normals = -normals
        index = self.count + np.arange(rows * columns).reshape(rows, columns)
        a, b, c, d = index[:-1, :-1].ravel(), index[1:, :-1].ravel(), index[1:, 1:].ravel(), index[:-1, 1:].ravel()
        faces = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
        self.add(points.reshape(-1, 3), normals.reshape(-1, 3), uvs.reshape(-1, 2), faces)

    def add(self, vertices, normals, uvs, faces):
        """Adds triangles, turned so that they face their normals."""
        local = faces - self.count
        corners = vertices[local]
        facing = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        wrong = (facing * normals[local].mean(1)).sum(1) < 0
        faces = faces.copy()
        faces[wrong] = faces[wrong][:, ::-1]
        self.vertices.append(vertices), self.normals.append(normals), self.uvs.append(uvs), self.faces.append(faces)
        self.count += len(vertices)


def beam(line, outward, section, scale=None):
    """The beam along `line` (n, 2) with the profile `section`, `outward` (n, 2) being its outside."""
    scale = np.ones((len(line), 2)) if scale is None else scale
    out, off = section[:, 0], section[:, 1]
    points = np.zeros((len(line), len(section), 3))
    points[..., :2] = line[:, None] + outward[:, None] * (out[None, :, None] * scale[:, None, :1])
    points[..., 2] = off[None] * scale[:, 1:]
    return points


def region_uvs(region, rows, columns):
    """UVs of a grid whose rows run along the region's width and whose columns run down its height."""
    left, top, right, bottom = region
    u, v = np.meshgrid(np.asarray(rows), np.linspace(0, 1, columns), indexing="ij")
    return np.stack([(left + u * (right - left)) / W, 1.0 - (top + v * (bottom - top)) / H], -1)


def normals_2d(line, closed=False):
    along = np.gradient(line, axis=0)
    if closed:
        along[0] = along[-1] = line[1] - line[-2]
    along /= np.linalg.norm(along, axis=1, keepdims=True)
    return np.stack([-along[:, 1], along[:, 0]], -1)


def arm_line(shape, sign, steps=ARM_STEPS):
    start = head_line(shape, np.array([ARM_ANGLE * sign, (ARM_ANGLE - 1.0) * sign]))
    along = start[0] - start[1]
    along /= np.linalg.norm(along)
    end = np.array([0.0088 * sign, SHAFT_TOP - 0.004])
    a, b = start[0] + along * 0.052, end + np.array([0.0095 * sign, 0.062])
    t = np.linspace(0, 1, steps)[:, None]
    return (1 - t) ** 3 * start[0] + 3 * (1 - t) ** 2 * t * a + 3 * (1 - t) * t * t * b + t**3 * end


def string_places():
    """Where the 16 mains and 19 crosses run (m), closer together in the middle."""
    mains = np.arange(16) - 7.5
    mains = np.sign(mains) * (np.abs(mains) * 0.0133 + np.maximum(np.abs(mains) - 4, 0) ** 2 * 0.00055)
    crosses = np.arange(19) - 9.0
    crosses = np.sign(crosses) * (np.abs(crosses) * 0.0146 + np.maximum(np.abs(crosses) - 5, 0) ** 2 * 0.0010) + MIDDLE_Y
    return mains, crosses


def make_mesh(name, shape):
    frame, strings = Mesh(), Mesh()
    section = profile(shape["w"], shape["d"], shape["boxy"])
    angles = even_angles(shape, -180, 180, HOOP_STEPS + 1)
    line = head_line(shape, angles)
    outward = normals_2d(line, True)
    scale = np.ones((len(line), 2))
    # The bridge is slimmer, the beam a little thinner at the tip
    low = np.clip((np.abs(angles) - 125) / 25, 0, 1)
    scale[:, 0] -= 0.12 * low
    scale[:, 1] -= 0.16 * low + 0.10 * np.clip(1 - np.abs(angles) / 60, 0, 1)
    points = beam(line, outward, section, scale)
    # The bumper stands out a little
    bumper = np.clip((62 - np.abs(angles)) / 8, 0, 1)[:, None] * np.clip((0.0062 - np.abs(section[:, 1])) / 0.002, 0, 1)[None] * (section[:, 0] > 0)
    points[..., :2] += outward[:, None] * (0.0012 * bumper)[..., None]
    frame.grid(points, region_uvs(HOOP, (angles + 180) / 360, SIDES + 1), closed=True)
    for sign, region in ((-1, LEFT_ARM), (1, RIGHT_ARM)):
        arm = arm_line(shape, sign)
        if sign < 0:
            arm = arm[::-1]
        out = normals_2d(arm)
        t = np.linspace(0, 1, len(arm)) if sign > 0 else np.linspace(1, 0, len(arm))
        size = np.stack([1.0 + 0.32 * t**3, 0.94 - 0.08 * t], -1)
        frame.grid(beam(arm, out, section, size), region_uvs(region, np.linspace(0, 1, len(arm)), SIDES + 1))
    # The shaft goes over from the arms' profile to the handle's; the handle has eight sides under its grip
    ring = np.linspace(0, 2 * np.pi, SIDES + 1)

    def tube(ys, widths, depths, boxy, region, spans):
        rows = []
        for y, w, d, n in zip(ys, widths, depths, boxy):
            x = np.sign(np.sin(ring)) * np.abs(np.sin(ring)) ** (2 / n) * w
            z = np.sign(np.cos(ring)) * np.abs(np.cos(ring)) ** (2 / n) * d
            rows.append(np.stack([x, np.full_like(x, y), z], -1))
        frame.grid(np.array(rows), region_uvs(region, spans, SIDES + 1))

    ys = np.array([SHAFT_TOP + 0.016, SHAFT_TOP + 0.012, SHAFT_TOP, -0.275, GRIP_TOP - 0.004])
    tube(ys, [0.010, 0.0145, 0.0172, 0.0168, 0.0165], [0.004, 0.0085, 0.0100, 0.0112, 0.0130], [2.4, 2.6, 3, 3, 3], SHAFT, np.linspace(0, 1, 5))
    ys = np.concatenate([[GRIP_TOP, GRIP_TOP - 0.0015], np.linspace(GRIP_TOP - 0.008, -0.470, 12), [-0.478, -0.486, BUTT + 0.001, BUTT]])
    wide = np.interp(-ys, [0.300, 0.3015, 0.330, 0.465, 0.480, 0.489, 0.4945, 0.4955], [0.0168, 0.0182, 0.0186, 0.0190, 0.0212, 0.0226, 0.0224, 0.0205])
    deep = np.interp(-ys, [0.300, 0.3015, 0.330, 0.465, 0.480, 0.489, 0.4945, 0.4955], [0.0135, 0.0152, 0.0156, 0.0160, 0.0184, 0.0198, 0.0196, 0.0178])
    tube(ys, wide, deep, np.full(len(ys), 2.7), HANDLE, (GRIP_TOP - ys) / (GRIP_TOP - BUTT))
    rim = np.stack([np.sign(np.sin(ring)) * np.abs(np.sin(ring)) ** (2 / 2.7), np.sign(np.cos(ring)) * np.abs(np.cos(ring)) ** (2 / 2.7)], -1)
    cap = np.concatenate([[[0, BUTT - 0.0008, 0]], np.stack([rim[:, 0] * wide[-1], np.full(SIDES + 1, BUTT), rim[:, 1] * deep[-1]], -1)])
    left, top, right, bottom = CAP
    flat = np.concatenate([[[0.0, 0.0]], rim]) * 0.5 + 0.5
    uvs = np.stack([(left + flat[:, 0] * (right - left)) / W, 1 - (top + (1 - flat[:, 1]) * (bottom - top)) / H], -1)
    fan = frame.count + np.array([[0, i, i + 1] for i in range(1, SIDES + 1)])
    frame.add(cap, np.tile([0.0, -1.0, 0.0], (len(cap), 1)), uvs, fan)

    # Grommets where the strings go through the hoop, seen on its inside
    inner = line - outward * (shape["w"] * scale[:, :1])
    mains, crosses = string_places()
    left, top, right, bottom = PEGS
    peg_uv = np.array([(left + right) / 2 / W, 1 - (top + bottom) / 2 / H])
    places = [(np.array([x, 0]), 0) for x in mains] + [(np.array([0, y]), 1) for y in crosses]
    for place, axis in places:
        for side in (1, -1):
            other = inner[:, 1 - axis]
            on_side = (other - (MIDDLE_Y if axis == 0 else 0)) * side > 0
            near = np.where(on_side, np.abs(inner[:, axis] - place[axis]), 1.0)
            k = int(near.argmin())
            if near[k] > 0.006:
                continue
            foot = inner[k].copy()
            foot[axis] = place[axis]
            direction = np.zeros(2)
            direction[1 - axis] = -side
            turn = np.linspace(0, 2 * np.pi, 6)
            across = np.zeros(2)
            across[axis] = 1
            rows = []
            for length, radius in ((-0.002, 0.0020), (0.0030, 0.0017), (0.0034, 0.0008)):
                circle = np.zeros((6, 3))
                circle[:, :2] = foot + direction * length + across * (np.cos(turn) * radius)[:, None]
                circle[:, 2] = np.sin(turn) * radius
                rows.append(circle)
            frame.grid(np.array(rows), np.tile(peg_uv, (3, 6, 1)))

    # The strings: a flat sheet inside the hoop
    rim = inner[:-1] + outward[:-1] * 0.002
    sheet = np.concatenate([[[0.0, MIDDLE_Y]], rim])
    uvs = np.stack([sheet[:, 0] / STRINGS_WIDTH + 0.5, (sheet[:, 1] - MIDDLE_Y) / STRINGS_HEIGHT + 0.5], -1)
    fan = np.array([[0, i, i % len(rim) + 1] for i in range(1, len(rim) + 1)])
    strings.add(np.column_stack([sheet, np.zeros(len(sheet))]), np.tile([0.0, 0.0, 1.0], (len(sheet), 1)), uvs, fan)

    MODELS.mkdir(parents=True, exist_ok=True)
    start = 1
    with open(MODELS / (name + ".obj"), "w") as file:
        file.write("# made by pelota-files/racket/make_rackets.py\no Racket\n")
        for part, mesh in (("Strings", strings), ("Frame", frame)):
            vertices = np.concatenate(mesh.vertices) @ SWEET_SPOT.T + SWEET_ORIGIN
            normals = np.concatenate(mesh.normals) @ SWEET_SPOT.T
            file.writelines("v %.6f %.6f %.6f\n" % tuple(v) for v in vertices)
            file.writelines("vt %.5f %.5f\n" % tuple(v) for v in np.concatenate(mesh.uvs))
            file.writelines("vn %.4f %.4f %.4f\n" % tuple(v) for v in normals)
            file.write("usemtl %s\n" % part)
            # Godot's OBJ importer takes counterclockwise fronts
            file.writelines("f %d/%d/%d %d/%d/%d %d/%d/%d\n" % tuple(np.repeat(f + start, 3)) for f in np.concatenate(mesh.faces))
            start += mesh.count
    print("mesh", name, frame.count, "vertices", sum(map(len, frame.faces)), "triangles")


# --- Paint --------------------------------------------------------------------------------------


def rgb(color):
    color = color.lstrip("#")
    return np.array([int(color[i : i + 2], 16) for i in (0, 2, 4)], np.float32)


class Part:
    """The front half of a part being painted: colors and how metallic they are. `along` runs from `start` to `end`,
    `down` from 0 (the outer wall's middle) to 0.5 (the inner wall's)."""

    def __init__(self, region, start, end):
        left, top, right, bottom = region
        self.width, self.height = right - left, (bottom - top) // 2
        self.start, self.end = start, end
        self.color = np.zeros((self.height, self.width, 3), np.float32)
        self.metal = np.zeros((self.height, self.width), np.float32)
        self.along = np.tile(np.linspace(start, end, self.width, dtype=np.float32), (self.height, 1))
        self.down = np.tile(np.linspace(0, 0.5, self.height, dtype=np.float32)[:, None], (1, self.width))

    def px(self, along):
        return (along - self.start) / (self.end - self.start) * self.width

    def fill(self, color, metal=0.2):
        self.zone(self.start, self.end, color, metal=metal, soft=0)

    def zone(self, start, end, color, down=(0.0, 0.5), slant=0.0, metal=None, soft=0.0, opacity=1.0):
        """Paints from `start` to `end` (either may be a fade "from>to"), its ends leaning by `slant` over the profile."""
        place = self.along + slant * (self.down - 0.25) * 4.0
        pixel = (self.end - self.start) / self.width
        edge = max(soft, pixel * 1.5)
        cover = np.clip((place - start) / edge + 0.5, 0, 1) * np.clip((end - place) / edge + 0.5, 0, 1)
        if start <= self.start:
            cover = np.clip((end - place) / edge + 0.5, 0, 1)
        if end >= self.end:
            cover = cover if start > self.start else np.ones_like(cover)
            if start > self.start:
                cover = np.clip((place - start) / edge + 0.5, 0, 1)
        across = 0.5 / self.height
        cover = cover * np.clip((self.down - down[0]) / across + 0.5, 0, 1) * np.clip((down[1] - self.down) / across + 0.5, 0, 1) * opacity
        first, _, last = color.partition(">")
        blend = np.clip((place - start) / max(end - start, 1e-6), 0, 1)[..., None]
        paint = rgb(first) * (1 - blend) + rgb(last or first) * blend
        self.color += (paint - self.color) * cover[..., None]
        if metal is not None:
            self.metal += (metal - self.metal) * cover

    def stamp(self, mask, color, metal=None):
        self.color += (rgb(color) - self.color) * mask[..., None]
        if metal is not None:
            self.metal += (metal - self.metal) * mask

    def text(self, text, start, end, color, down=(0.16, 0.34), flip=False, shear=0.0, spacing=0.0, metal=None, logo=None):
        """Letters from `start` to `end`, their tops toward the outside, or toward the inside with `flip` (they then
        read the other way). `logo` is drawn before the text (a function of a drawing and its size)."""
        size = 200
        font = ImageFont.truetype(FONT, size)
        gap = int(size * spacing)
        boxes = [font.getbbox(c) for c in text]
        advance = [int(font.getlength(c)) + gap for c in text]
        extra = int(size * 1.5) if logo else 0
        image = Image.new("L", (sum(advance) + extra + 80, int(size * 1.3)), 0)
        draw = ImageDraw.Draw(image)
        if logo:
            logo(draw, 10, int(size * 0.28), int(size * 0.75))
        x = extra + 10
        for c, step in zip(text, advance):
            draw.text((x, 0), c, font=font, fill=255)
            x += step
        letters = np.asarray(image)
        ys, xs = np.nonzero(letters > 20)
        letters = letters[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
        if shear:
            h, w = letters.shape
            letters = cv2.warpAffine(letters, np.float32([[1, -shear, shear * h], [0, 1, 0]]), (int(w + shear * h), h))
        x0, x1 = sorted((self.px(start), self.px(end)))
        y0, y1 = (d / 0.5 * self.height for d in down)
        w, h = max(int(x1 - x0), 2), max(int(y1 - y0), 2)
        letters = cv2.resize(letters, (w, h), interpolation=cv2.INTER_AREA)
        if flip:
            letters = letters[::-1, ::-1]
        mask = np.zeros((self.height, self.width), np.float32)
        px, py = int(x0), int(y0)
        ax, ay, bx, by = max(px, 0), max(py, 0), min(px + w, self.width), min(py + h, self.height)
        mask[ay:by, ax:bx] = letters[ay - py : by - py, ax - px : bx - px] / 255.0
        self.stamp(mask, color, metal)


def yonex_mark(draw, x, y, s):
    r = s * 0.22
    for cy in (0.24, 0.76):
        draw.ellipse((x, y + cy * s - r, x + 2 * r, y + cy * s + r), fill=255)
    for a, b, c in ((0.36, 0.0, 0.42), (0.64, 0.58, 1.0)):
        draw.polygon([(x + 0.52 * s, y + a * s), (x + 1.15 * s, y + b * s), (x + 1.15 * s, y + c * s)], fill=255)


class Racket:
    def __init__(self):
        self.hoop = Part(HOOP, -180.0, 180.0)
        # From the shaft (0) up to the hoop (1), and from the hoop (0) down to the shaft (1)
        self.left, self.right = Part(LEFT_ARM, 0.0, 1.0), Part(RIGHT_ARM, 0.0, 1.0)
        self.shaft, self.shaft_metal, self.mark = "#202020", 0.2, None
        self.bumper = "#141416"
        self.grip, self.grip_text = "#17181a", None
        self.cap, self.cap_mark = "#17181a", "#e8e8e8"
        self.strings, self.stencil = "#2a2a2c", "#f0f0ee"

    def all(self, color, metal=0.25):
        for part in (self.hoop, self.left, self.right):
            part.fill(color, metal)
        self.shaft, self.shaft_metal = color.partition(">")[0], metal


## Dark, near and far ends of the arms: 0 is always the end named first in Racket
def head_common(r):
    r.mark = "head"


def head_speed(r):
    r.all("#2b2f3a", 0.35)
    r.hoop.zone(38, 97, "#f2f1ee", slant=4, metal=0.0)
    r.hoop.text("HEAD", -138, -82, "#f2f1ee", down=(-0.05, 0.17))
    r.hoop.text("SPEED", 104, 122, "#6d7280", down=(0.05, 0.14))
    r.left.zone(0, 0.20, "#f2f1ee", slant=0.05, metal=0.0)
    r.right.zone(0.80, 1, "#f2f1ee", slant=-0.05, metal=0.0)
    r.right.text("SPEED", 0.30, 0.62, "#7b8090", down=(0.03, 0.14), spacing=0.15)
    r.shaft, r.grip, r.cap, r.cap_mark = "#f2f1ee", "#efeeea", "#f2f1ee", "#2b2f3a"
    r.mark_color = "#20232b"
    r.strings, r.stencil = "#d9d6cc", "#1c1d20"
    head_common(r)


def head_radical(r):
    r.all("#f0545a", 0.15)
    r.hoop.zone(48, 180, "#dd1e38", metal=0.25)
    r.hoop.zone(-180, -104, "#dd1e38", metal=0.25)
    r.left.zone(0.42, 1, "#dd1e38", slant=0.03, metal=0.25)
    r.right.zone(0, 0.22, "#dd1e38", metal=0.25)
    r.hoop.text("HEAD", -80, -16, "#1b1718", down=(0.0, 0.32), shear=0.1)
    r.right.text("RADICAL", 0.34, 0.86, "#3a1b20", down=(0.05, 0.17), spacing=0.35)
    r.grip, r.cap = "#ee5a5c", "#ee5a5c"
    r.mark_color = "#1b1718"
    head_common(r)


def head_extreme(r):
    r.all("#a4d92e", 0.3)
    r.hoop.zone(34, 92, "#15170f", down=(0.0, 0.34), slant=5, metal=0.1)
    r.hoop.text("EXTREME", 55, 86, "#8dbd2a", down=(0.08, 0.15), spacing=0.3)
    r.hoop.text("HEAD", -142, -86, "#15170f", down=(0.0, 0.33), shear=0.1)
    r.right.text("EXTREME", 0.24, 0.72, "#33420f", down=(0.05, 0.16), spacing=0.4)
    r.left.zone(0, 0.10, "#15170f", slant=0.04, metal=0.1)
    r.right.zone(0.93, 1, "#15170f", slant=-0.04, metal=0.1)
    r.shaft = "#15170f"
    r.mark_color = "#a4d92e"
    head_common(r)


def head_gravity(r):
    r.all("#16171c", 0.3)
    r.hoop.zone(-66, -4, "#4f8fb0>#2f5f83", down=(0.13, 0.36), slant=3, metal=0.75)
    r.hoop.zone(4, 104, "#2f5f83>#4a9cc0", down=(0.13, 0.36), slant=3, metal=0.75)
    r.hoop.text("HEAD", -140, -80, "#2b2f38", down=(0.0, 0.16))
    r.left.zone(0, 0.62, "#5a86c0>#2f4a78", slant=0.08, metal=0.75)
    r.right.zone(0.55, 1, "#2f4a78>#5a86c0", slant=-0.08, metal=0.75)
    r.right.text("GRAVITY", 0.16, 0.5, "#6f7683", down=(0.05, 0.15), spacing=0.3)
    r.shaft, r.shaft_metal = "#56709c", 0.7
    r.mark_color = "#cfe0ee"
    head_common(r)


def head_prestige(r):
    r.all("#1b1b1e", 0.3)
    r.hoop.zone(58, 180, "#5a2028>#93404a", down=(0.10, 0.5), metal=0.7, soft=18)
    r.hoop.zone(-180, -112, "#93404a>#5a2028", down=(0.10, 0.5), slant=4, metal=0.7)
    r.hoop.text("HEAD", -100, -34, "#434347", down=(0.02, 0.32))
    r.left.zone(0.42, 1, "#8a3540>#93404a", slant=0.05, metal=0.7)
    r.right.zone(0, 0.10, "#7a2f38", metal=0.7)
    r.right.zone(0.10, 1, "#333337", metal=0.35)
    r.left.zone(0, 0.42, "#333337", slant=0.05, metal=0.35)
    r.right.text("PRESTIGE", 0.24, 0.80, "#8d5a5e", down=(0.05, 0.16), spacing=0.4)
    r.shaft = "#2b2b2f"
    r.mark_color = "#d9d9dc"
    head_common(r)


def head_boom(r):
    r.all("#63e2c4", 0.25)
    r.hoop.zone(-108, 60, "#151719", metal=0.2)
    r.hoop.text("HEAD", -82, -12, "#63e2c4", down=(0.0, 0.33))
    r.left.zone(0, 0.55, "#151719", slant=0.03, metal=0.2)
    r.right.zone(0.36, 1, "#151719", slant=-0.03, metal=0.2)
    r.right.text("BOOM", 0.42, 0.86, "#e9f5f1", down=(0.06, 0.17), spacing=0.5)
    r.shaft = "#151719"
    r.mark_color = "#e9f5f1"
    head_common(r)


def babolat_pure_aero(r):
    r.all("#4a636b", 0.45)
    r.hoop.zone(-60, 60, "#30434a>#3d555d", metal=0.4, soft=30)
    for a, b in ((92, 112), (120, 141)):
        r.hoop.zone(a, b, "#c2f21f", metal=0.05)
        r.hoop.zone(-b, -a, "#c2f21f", metal=0.05)
    r.hoop.text("BABOLAT", 14, 84, "#c5ced1", down=(0.18, 0.44), flip=True, shear=0.15, metal=0.3)
    r.hoop.zone(-44, -22, "#c2f21f", down=(0.10, 0.14), slant=2)
    r.hoop.text("PURE", -84, -72, "#c2f21f", down=(0.05, 0.12))
    r.left.zone(0, 1, "#7f9ca3>#57727a", metal=0.45)
    r.right.zone(0, 1, "#3b5159>#6b878f", metal=0.45)
    r.right.text("AERO", 0.10, 0.92, "#c2f21f", down=(0.0, 0.22), flip=True, shear=0.25)
    r.left.text("AERO", 0.08, 0.90, "#c2f21f", down=(-0.06, 0.12), shear=0.25)
    r.shaft = "#7f9ca3"
    r.cap_mark = "#c2f21f"
    r.strings, r.stencil = "#2c2d2f", "#f3f3f0"
    r.mark = None


def babolat_pure_drive(r):
    r.all("#2f86cf", 0.5)
    r.hoop.zone(-72, 72, "#16365e>#1d4a80", metal=0.5, soft=6)
    r.hoop.zone(-124, -100, "#101f38", slant=4, metal=0.3)
    r.hoop.zone(100, 124, "#101f38", slant=-4, metal=0.3)
    r.hoop.text("BABOLAT", 14, 78, "#dcebf7", down=(0.18, 0.42), flip=True, shear=0.15)
    r.hoop.text("PURE DRIVE", -72, -26, "#dcebf7", down=(0.17, 0.33), shear=0.15)
    r.left.zone(0, 0.6, "#5fb0ea>#2f86cf", metal=0.5)
    r.right.zone(0.4, 1, "#2f86cf>#5fb0ea", metal=0.5)
    r.right.text("DRIVE", 0.14, 0.88, "#101f38", down=(0.0, 0.2), flip=True, shear=0.25)
    r.left.text("DRIVE", 0.10, 0.84, "#101f38", down=(-0.06, 0.12), shear=0.25)
    r.shaft = "#5fb0ea"
    r.grip, r.cap = "#17181a", "#101f38"
    r.strings, r.stencil = "#e6e4da", "#141414"


def babolat_pure_strike(r):
    r.all("#e6e5e2", 0.05)
    r.hoop.zone(-64, 64, "#3c3d40>#4d4f53", metal=0.3, slant=0)
    r.hoop.zone(100, 142, "#f0402e", slant=5, metal=0.1)
    r.hoop.zone(-142, -100, "#f0402e", slant=-5, metal=0.1)
    r.hoop.text("BABOLAT", 12, 60, "#eeeeec", down=(0.18, 0.40), flip=True, shear=0.15)
    r.hoop.text("PURE STRIKE", -60, -12, "#eeeeec", down=(0.17, 0.33), shear=0.15)
    r.right.text("STRIKE", 0.12, 0.88, "#2a2a2c", down=(0.0, 0.2), flip=True, shear=0.25)
    r.left.text("STRIKE", 0.10, 0.86, "#2a2a2c", down=(-0.06, 0.12), shear=0.25)
    r.cap_mark = "#f0402e"
    r.strings, r.stencil = "#e2e0d8", "#141414"


def wilson_blade(r):
    r.all("#128a63", 0.8)
    r.hoop.zone(-95, 40, "#0b5f49>#0a4f3e", metal=0.75, soft=30)
    r.hoop.zone(114, 118, "#ff5a2a", down=(0.10, 0.5), slant=6, metal=0.0)
    r.hoop.text("BLADE", 62, 88, "#0a4637", down=(0.18, 0.31), spacing=0.2)
    r.left.zone(0, 1, "#0d5a47>#0d6b50", metal=0.7)
    r.left.text("Wilson", 0.10, 0.97, "#a6f3d5", down=(-0.05, 0.24), flip=True)
    r.right.zone(0, 1, "#169a70>#0f6f53", metal=0.85)
    r.right.text("BLADE", 0.35, 0.62, "#0a4637", down=(0.18, 0.31), spacing=0.3)
    r.shaft, r.shaft_metal = "#0d5a47", 0.7
    r.grip, r.cap, r.cap_mark = "#12463b", "#0d3b31", "#a6f3d5"
    r.strings, r.stencil = "#dcdcd6", "#c2203c"


def wilson_defyer(r):
    r.all("#ff2d1e", 0.35)
    r.hoop.zone(40, 150, "#ff3d2a>#f01c18", metal=0.4, soft=30)
    r.hoop.text("DEFYER", 66, 96, "#a3140f", down=(0.18, 0.31), spacing=0.2)
    r.left.zone(0.28, 0.97, "#4d0d12>#7a1518", down=(0.0, 0.34), slant=0.05, metal=0.2)
    r.left.text("Wilson", 0.24, 0.93, "#ff2d1e", down=(-0.05, 0.24), flip=True)
    r.right.zone(0.06, 0.13, "#ffffff", slant=0.01, metal=0.0)
    r.hoop.zone(-62, -48, "#ffffff", down=(0.0, 0.13), slant=2, metal=0.0)
    r.shaft = "#ff2d1e"
    r.grip, r.cap = "#1b1c20", "#1b1c20"
    r.strings, r.stencil = "#d2333a", "#f4f0ee"


def wilson_ultra(r):
    r.all("#1457ea", 0.8)
    r.hoop.zone(-150, -40, "#0c3fc4>#1b86ff", metal=0.85, soft=20)
    r.hoop.zone(40, 150, "#1b86ff>#0c3fc4", metal=0.85, soft=20)
    r.hoop.text("ULTRA", 62, 88, "#0a2f96", down=(0.18, 0.31), spacing=0.2)
    r.left.zone(0, 0.6, "#0a35b0>#1457ea", metal=0.8)
    r.left.text("Wilson", 0.12, 0.96, "#d7f4f6", down=(-0.05, 0.20), flip=True)
    r.right.zone(0.4, 1, "#1457ea>#0a35b0", metal=0.8)
    r.shaft, r.shaft_metal = "#0b38b8", 0.8
    r.strings, r.stencil = "#e2e3e2", "#c2203c"
    r.cap_mark = "#4fa0ff"


def wilson_pro_staff(r):
    r.all("#1b1a1b", 0.35)
    r.hoop.zone(96, 180, "#7b4a2b>#a96e43", slant=6, metal=0.85)
    r.hoop.zone(-180, -96, "#a96e43>#7b4a2b", slant=-6, metal=0.85)
    r.hoop.text("PRO STAFF", -84, -36, "#c08a58", down=(0.17, 0.33), spacing=0.1)
    r.hoop.text("PRO STAFF", 36, 84, "#c08a58", down=(0.17, 0.33), flip=True, spacing=0.1)
    r.left.zone(0.4, 1, "#a96e43", slant=0.05, metal=0.85)
    r.right.zone(0, 0.6, "#a96e43", slant=0.05, metal=0.85)
    r.left.text("Wilson", 0.12, 0.90, "#eadfd4", down=(-0.05, 0.22), flip=True)
    r.cap_mark = "#c08a58"
    r.strings, r.stencil = "#e6dcc2", "#b2262f"


def yonex_vcore(r):
    r.all("#c41c2e", 0.65)
    r.hoop.zone(-50, 50, "#a81426>#a81426", metal=0.6, soft=40)
    r.hoop.text("YONEX", -100, -52, "#dfc07a", down=(0.05, 0.26), flip=True, logo=yonex_mark, metal=0.6)
    r.hoop.text("VCORE", 74, 104, "#dfc07a", down=(0.10, 0.22), flip=False, metal=0.6)
    r.hoop.zone(112, 126, "#aab4b8", down=(0.02, 0.10), slant=4, metal=0.6)
    r.right.text("VCORE", 0.2, 0.6, "#dfc07a", down=(0.04, 0.18), shear=0.15, metal=0.6)
    r.left.zone(0, 0.5, "#8f0f20>#c41c2e", metal=0.6)
    r.right.zone(0.7, 1, "#c41c2e>#8f0f20", metal=0.6)
    r.shaft = "#8f0f20"
    r.grip, r.cap, r.cap_mark, r.mark = "#eceeee", "#eceeee", "#c41c2e", "yonex"
    r.strings, r.stencil = "#e2e1da", "#b8202f"


def yonex_ezone(r):
    r.all("#2743bd", 0.55)
    r.hoop.zone(20, 150, "#2f55d8>#1b2f96", metal=0.6, soft=30)
    r.hoop.zone(-128, -88, "#7a4fd0>#3a5fe0", metal=0.5, soft=14)
    r.hoop.zone(-128, -114, "#35dcb4", down=(0.0, 0.28), slant=9, metal=0.2)
    r.hoop.zone(-112, -105, "#35dcb4", down=(0.0, 0.24), slant=9, metal=0.2)
    r.hoop.text("YONEX", -98, -44, "#eef2fb", down=(0.03, 0.27), flip=True, logo=yonex_mark)
    r.hoop.text("ISOMETRIC", -14, 14, "#8aa0ea", down=(0.19, 0.27), spacing=0.2)
    r.left.zone(0, 1, "#1f37a5>#3350c8", metal=0.55)
    r.right.text("EZONE", 0.14, 0.62, "#35dcb4", down=(0.03, 0.20), shear=0.15)
    r.shaft = "#1f37a5"
    r.grip, r.cap, r.cap_mark, r.mark = "#f1f1ef", "#f1f1ef", "#2743bd", "yonex"
    r.strings, r.stencil = "#e6e6e2", "#c2263a"


def yonex_percept(r):
    r.all("#6aa98a", 0.3)
    r.hoop.zone(-180, -30, "#3b6f5b>#8fc4a6", metal=0.3)
    r.hoop.zone(-130, -40, "#17352c", down=(0.0, 0.12), slant=6, metal=0.2)
    for a, b, color in ((52, 70, "#17744f"), (70, 94, "#12a469"), (94, 104, "#17744f"), (108, 116, "#17744f")):
        r.hoop.zone(a, b, color, slant=8, metal=0.2)
    r.hoop.text("P", 88, 95, "#f03a3a", down=(0.14, 0.32))
    r.left.zone(0.72, 1, "#17352c", slant=0.05, metal=0.2)
    r.left.text("YONEX", 0.10, 0.72, "#e8324a", down=(-0.02, 0.24), flip=True, logo=yonex_mark)
    r.right.text("PERCEPT", 0.24, 0.62, "#2b5a48", down=(0.06, 0.17), spacing=0.15)
    r.shaft, r.mark = "#6aa98a", "yonex"
    r.mark_color = "#17241f"
    r.strings, r.stencil = "#e8e8e4", "#e07a44"


def tecnifibre_tfight(r):
    r.all("#f3f4f6", 0.0)
    for a, b, color in ((82, 92, "#e3262f"), (95, 105, "#2136d6")):
        r.hoop.zone(a, b, color, down=(0.0, 0.30), slant=4)
    for a in (-128, -44, 44, 128):
        r.hoop.zone(a - 2, a + 2, "#1a1b1e", down=(0.30, 0.5))
    r.hoop.text("T-FIGHT", 168, 192, "#1a1b1e", down=(0.18, 0.32), flip=True)
    r.hoop.text("T-FIGHT", -192, -168, "#1a1b1e", down=(0.18, 0.32), flip=True)
    r.left.zone(0.84, 0.93, "#2136d6", slant=0.03)
    r.left.zone(0.64, 0.78, "#e3262f", down=(0.0, 0.32), slant=0.05)
    r.right.text("TECNIFIBRE", 0.20, 0.72, "#1a1b1e", down=(0.02, 0.15), spacing=0.05)
    r.shaft, r.bumper, r.mark = "#f3f4f6", "#e4e5e8", "tecnifibre"
    r.grip, r.cap, r.cap_mark, r.grip_text = "#f1f1f1", "#f1f1f1", "#1a1b1e", ("tecnifibre", "#1a1b1e")
    r.strings, r.stencil = "#efefec", "#1a1a1a"


def tecnifibre_tf40(r):
    r.all("#f1f1ef", 0.0)
    r.hoop.zone(-46, 40, "#1c1d1f", slant=5, metal=0.2)
    r.hoop.zone(-52, -46, "#f0752a", slant=5)
    r.hoop.zone(40, 46, "#f0752a", slant=5)
    r.hoop.zone(136, 152, "#1c1d1f", slant=5)
    r.hoop.text("TF40", -100, -68, "#1c1d1f", down=(0.10, 0.31))
    r.hoop.text("TECNIFIBRE", 66, 112, "#1c1d1f", down=(0.17, 0.30))
    r.right.text("TF40", 0.24, 0.62, "#1c1d1f", down=(0.02, 0.22))
    r.shaft, r.mark = "#f1f1ef", "tecnifibre"
    r.grip, r.cap, r.cap_mark, r.grip_text = "#f1f1f1", "#f1f1f1", "#1a1b1e", ("tecnifibre", "#1a1b1e")
    r.strings, r.stencil = "#e6dfc8", "#1a1a1a"


def dunlop_cx(r):
    r.all("#c01f27", 0.6)
    r.hoop.zone(-52, 92, "#1d2021", slant=6, metal=0.3)
    r.hoop.text("DUNLOP", -122, -62, "#f4f4f2", down=(0.16, 0.34), shear=0.1)
    r.hoop.text("CX 200", 100, 130, "#f4f4f2", down=(0.17, 0.32), shear=0.1)
    r.left.zone(0, 0.45, "#1d2021", slant=0.06, metal=0.3)
    r.right.zone(0.55, 1, "#1d2021", slant=-0.06, metal=0.3)
    r.right.text("CX", 0.18, 0.42, "#f4f4f2", down=(0.02, 0.22), shear=0.1)
    r.shaft, r.cap_mark = "#1d2021", "#d8262e"
    r.strings, r.stencil = "#d8d8d2", "#1a1a1a"


def diadem_nova(r):
    r.all("#1b1d20", 0.4)
    r.hoop.zone(-96, -72, "#22b8cc>#1a7fa0", slant=6, metal=0.6)
    r.hoop.zone(120, 150, "#1a7fa0>#22b8cc", slant=6, metal=0.6)
    r.hoop.text("DIADEM", -66, -22, "#22b8cc", down=(0.16, 0.33), spacing=0.1)
    r.hoop.text("NOVA", 60, 92, "#d8dcdf", down=(0.17, 0.32), spacing=0.2)
    r.left.zone(0.5, 1, "#1a7fa0>#22b8cc", slant=0.06, metal=0.6)
    r.right.text("NOVA", 0.3, 0.7, "#22b8cc", down=(0.02, 0.2), spacing=0.2)
    r.cap_mark = "#22b8cc"
    r.strings, r.stencil = "#e6e2d0", "#1a1a1a"


DESIGNS = {
    f.__name__: (f, shape)
    for shape, functions in {
        "box": (head_speed, head_radical, head_gravity, head_prestige, wilson_blade, wilson_pro_staff, tecnifibre_tfight,
                tecnifibre_tf40, dunlop_cx, babolat_pure_strike),
        "aero": (head_extreme, head_boom, babolat_pure_aero, babolat_pure_drive, wilson_ultra, wilson_defyer, diadem_nova),
        "isometric": (yonex_vcore, yonex_ezone, yonex_percept),
    }.items()
    for f in functions
}


# --- Logos on the strings, in the bed's coordinates (0 to 1 across and down) ---------------------


def curve(points, count=60):
    """A smooth line through `points`."""
    points = np.array(points, float)
    t = np.linspace(0, len(points) - 1, count)
    padded = np.vstack([2 * points[0] - points[1], points, 2 * points[-1] - points[-2]])
    out = []
    for value in t:
        i = min(int(value), len(points) - 2)
        f = value - i
        a, b, c, d = padded[i : i + 4]
        out.append(0.5 * (2 * b + (c - a) * f + (2 * a - 5 * b + 4 * c - d) * f * f + (3 * b - a - 3 * c + d) * f**3))
    return np.array(out)


def stencil_shapes(brand):
    """Polygons and discs (x, y, radius) of the logo."""
    if brand == "head":
        # The ski tip: an arch, its left leg long, over a disc
        outer = curve([(0.16, 0.70), (0.19, 0.50), (0.27, 0.31), (0.40, 0.18), (0.53, 0.14), (0.67, 0.17), (0.79, 0.28), (0.86, 0.42)])
        inner = curve([(0.70, 0.44), (0.65, 0.34), (0.58, 0.28), (0.51, 0.265), (0.43, 0.29), (0.35, 0.38), (0.30, 0.52), (0.29, 0.65)])
        return [np.vstack([outer, inner])], [(0.51, 0.40, 0.062)]
    if brand == "babolat":
        return [np.array(p) for p in ([(0.42, 0.64), (0.55, 0.52), (0.92, 0.52), (0.90, 0.64)], [(0.20, 0.82), (0.34, 0.68), (0.86, 0.68), (0.76, 0.82)])], []
    if brand == "wilson":
        half = [(0.18, 0.27), (0.36, 0.27), (0.36, 0.33), (0.345, 0.335), (0.355, 0.56), (0.385, 0.625), (0.425, 0.60), (0.43, 0.335), (0.41, 0.33), (0.41, 0.27)]
        right = [(1 - x, y) for x, y in half[::-1]]
        bottom = curve([(0.77, 0.60), (0.72, 0.69), (0.63, 0.715), (0.5, 0.69), (0.37, 0.715), (0.28, 0.69), (0.23, 0.60)])
        return [np.vstack([half, right, [(0.80, 0.33)], bottom, [(0.20, 0.33)]])], []
    if brand == "yonex":
        triangles = [[(0.45, 0.33), (0.80, 0.21), (0.80, 0.44)], [(0.45, 0.56), (0.80, 0.50), (0.80, 0.74)]]
        return [np.array(t) for t in triangles], [(0.32, 0.30, 0.125), (0.32, 0.55, 0.125)]
    if brand == "tecnifibre":
        return [np.array(p) for p in ([(0.10, 0.29), (0.90, 0.29), (0.87, 0.38), (0.13, 0.38)], [(0.40, 0.38), (0.58, 0.38), (0.40, 0.60), (0.26, 0.60)],
                                      [(0.55, 0.46), (0.82, 0.46), (0.76, 0.55), (0.62, 0.55), (0.47, 0.76), (0.38, 0.70)])], []
    if brand == "dunlop":
        arc = curve([(0.36, 0.28), (0.60, 0.30), (0.74, 0.40), (0.78, 0.50), (0.72, 0.62), (0.58, 0.71), (0.36, 0.72)])
        back = curve([(0.36, 0.63), (0.54, 0.62), (0.63, 0.55), (0.65, 0.49), (0.61, 0.43), (0.52, 0.38), (0.36, 0.37)])
        return [np.vstack([arc, back]), np.array([(0.16, 0.45), (0.50, 0.45), (0.50, 0.39), (0.66, 0.50), (0.50, 0.61), (0.50, 0.55), (0.16, 0.55)])], []
    return [np.array([(x, y - r), (x + r, y), (x, y + r), (x - r, y)]) for x, y, r in ((0.5, 0.5, 0.17), (0.2, 0.55, 0.09), (0.8, 0.55, 0.09))], []


def paint_strings(racket, brand):
    """The strings (1024 square) with the logo on them: over and under each other, round by their shade."""
    size, scale = 1024, 2
    n = size * scale
    x = ((np.arange(n) + 0.5) / n - 0.5) * STRINGS_WIDTH
    y = (0.5 - (np.arange(n) + 0.5) / n) * STRINGS_HEIGHT + MIDDLE_Y
    mains, crosses = string_places()
    radius = 0.00072
    off_main = x[None] - mains[np.abs(x[:, None] - mains).argmin(1)][None]
    off_cross = y[:, None] - crosses[np.abs(y[:, None] - crosses).argmin(1)][:, None]
    main_of, cross_of = np.abs(x[:, None] - mains).argmin(1), np.abs(y[:, None] - crosses).argmin(1)
    is_main, is_cross = np.abs(off_main) < radius, np.abs(off_cross) < radius
    over = (main_of[None] + cross_of[:, None]) % 2 == 0
    is_main, is_cross, off_main, off_cross = np.broadcast_arrays(is_main, is_cross, off_main, off_cross)
    top_main = is_main & (~is_cross | over)
    round_main, round_cross = (np.sqrt(np.clip(1 - (o / radius) ** 2, 0, 1)) for o in (off_main, off_cross))
    shade = np.where(top_main, round_main, round_cross)
    # Where one goes under, it is in the shade of the other
    under = np.where(top_main, np.clip(1 - np.abs(off_cross) / (3 * radius), 0, 1) * over * -0.0, 0)
    shadow = np.where(top_main & ~over, np.clip(1.6 - np.abs(off_cross) / (1.6 * radius), 0, 1), 0) + np.where(is_cross & ~top_main & over, np.clip(1.6 - np.abs(off_main) / (1.6 * radius), 0, 1), 0)
    shade = (0.62 + 0.38 * shade) * (1 - 0.35 * np.clip(shadow, 0, 1)) + under
    polygons, discs = stencil_shapes(brand)
    mask = np.zeros((n, n), np.uint8)
    # The bed the logos are drawn on, in the texture
    bed = 0.93
    place = lambda p: ((np.asarray(p, float) - 0.5) * bed + 0.5) * n
    for polygon in polygons:
        cv2.fillPoly(mask, [np.round(place(polygon)).astype(np.int32)], 1)
    for dx, dy, r in discs:
        cx, cy = place((dx, dy))
        cv2.ellipse(mask, (int(cx), int(cy)), (int(r * bed * n), int(r * bed * n * STRINGS_WIDTH / STRINGS_HEIGHT)), 0, 0, 360, 1, -1)
    # Ink does not take on every string the same
    ink = mask * (0.86 + 0.10 * np.random.default_rng(4).random((n // 16, n // 16)).repeat(16, 0).repeat(16, 1))
    color = (rgb(racket.strings) * (1 - ink[..., None]) + rgb(racket.stencil) * ink[..., None]) * shade[..., None]
    alpha = (is_main | is_cross).astype(np.float32)
    small = lambda i: cv2.resize(i.astype(np.float32), (size, size), interpolation=cv2.INTER_AREA)
    cover = small(alpha)
    color = small(color * alpha[..., None]) / np.maximum(cover, 1e-4)[..., None]
    plain = (rgb(racket.strings) * (1 - mask[..., None]) + rgb(racket.stencil) * mask[..., None]) * 0.85
    color = np.where(cover[..., None] > 0.01, color, small(plain))
    return np.dstack([color, cover * 255]).clip(0, 255).astype(np.uint8)


# --- The frame ----------------------------------------------------------------------------------


def paint_frame(racket, brand):
    canvas = np.zeros((H, W, 4), np.float32)
    canvas[..., :3] = rgb(racket.shaft)

    def put(region, front, back):
        """The front half of a part, and the back: that of `back` turned around."""
        left, top, right, bottom = region
        half = front.height
        for part, rows, turn in ((front, slice(top, top + half), 1), (back, slice(top + half, top + 2 * half), -1)):
            canvas[rows, left:right, :3] = part.color[::turn, ::turn]
            canvas[rows, left:right, 3] = part.metal[::turn, ::turn]

    hoop = racket.hoop
    # The string channel on the outer wall, with the grommets in it, and the bumper
    hoop.zone(-150, 150, "#101113", down=(0.0, 0.040), metal=0.0)
    hoop.zone(-62, 62, racket.bumper, down=(0.0, 0.105), metal=0.0)
    hoop.zone(-62, 62, "#050505", down=(0.0, 0.018), metal=0.0, opacity=0.7)
    for start in np.arange(-146, 147, 5.6):
        hoop.zone(start - 0.9, start + 0.9, "#050506", down=(0.0, 0.026), metal=0.0)
    put(HOOP, hoop, hoop)
    put(LEFT_ARM, racket.left, racket.right)
    put(RIGHT_ARM, racket.right, racket.left)
    left, top, right, bottom = SHAFT
    canvas[top - 6 : bottom + 6, left:right + 6, 3] = racket.shaft_metal

    mark_color = getattr(racket, "mark_color", None) or ("#f2f2f2" if rgb(racket.shaft).mean() < 128 else "#1a1b1e")

    def mark(name, size):
        image = Image.new("L", (size * 4, size * 4), 0)
        draw = ImageDraw.Draw(image)
        if name in ("yonex",):
            yonex_mark(draw, size * 0.5, size * 0.8, size * 2.4)
        else:
            polygons, discs = stencil_shapes(name)
            for p in polygons:
                draw.polygon([(x * size * 4, y * size * 4) for x, y in p], fill=255)
            for x, y, r in discs:
                draw.ellipse([(x - r) * size * 4, (y - r) * size * 4, (x + r) * size * 4, (y + r) * size * 4], fill=255)
        return np.asarray(image.resize((size, size), Image.LANCZOS), np.float32) / 255

    def stamp(picture, x, y, color):
        h, w = picture.shape
        canvas[y : y + h, x : x + w, :3] += (rgb(color) - canvas[y : y + h, x : x + w, :3]) * picture[..., None]

    if racket.mark:
        # Upright on the shaft's front (the middle of its rows is the back), along the texture is down the racket
        logo = np.rot90(mark(racket.mark, 72), 1)
        logo = cv2.resize(logo, (190, 60))
        wrapped = np.zeros((bottom - top, logo.shape[1]), np.float32)
        wrapped[: logo.shape[0]] = logo
        wrapped = np.roll(wrapped, -logo.shape[0] // 2, 0)
        half = (bottom - top) // 2
        wrapped = np.maximum(wrapped, np.roll(wrapped[:, ::1], half, 0))
        stamp(wrapped, 290, top, mark_color)

    # The grip: a band wound around the handle, with holes in it, dark at its seams, and a collar at the top
    left, top, right, bottom = HANDLE
    y, x = np.mgrid[0 : bottom - top, 0 : right - left].astype(np.float32)
    mm = 195.5 / (right - left)
    turn = (x * mm / 27.0 - y / (bottom - top)) % 1.0
    shade = np.where(turn < 0.035, 0.72 + 0.28 * turn / 0.035, 1.03 - 0.07 * turn)
    holes = (np.hypot((x % 26) - 13, ((y + (x // 26 % 2) * 6.5) % 13 - 6.5) * 2) < 4.2) & (turn > 0.12) & (turn < 0.92)
    shade = shade * (1 - 0.13 * holes)
    shade *= 1 + cv2.GaussianBlur(np.random.default_rng(5).normal(0, 1, shade.shape).astype(np.float32), (0, 0), 5) * 0.25
    grip = rgb(racket.grip) * shade[..., None]
    if rgb(racket.grip).mean() < 60:
        grip += 9 * (shade[..., None] - 0.8)
    collar = x * mm < 7
    grip[collar] = 20 + 8 * (np.sin(x[collar] * mm * 2) > 0.8)[:, None]
    canvas[top - 6 : bottom + 6, left - 6 : right + 20, 3] = 0
    canvas[top:bottom, left:right, :3] = grip
    canvas[bottom : bottom + 6, left:right, :3] = grip[:6]
    canvas[top - 6 : top, left:right, :3] = grip[-6:]
    if racket.grip_text:
        part = Part((left, top, right, bottom), 0, 1)
        text, color = racket.grip_text
        part.text(text, 0.86, 0.96, color, down=(0.05, 0.30))
        canvas[top : top + part.height, left:right, :3] = np.where(part.color.any(-1, keepdims=True), part.color, canvas[top : top + part.height, left:right, :3])
    left, top, right, bottom = CAP
    canvas[top - 6 : bottom + 6, left - 6 : right + 6] = (*rgb(racket.cap), 0)
    stamp(mark(brand, 170), left + 45, top + 45, racket.cap_mark)
    left, top, right, bottom = PEGS
    canvas[top - 15 : bottom + 15, left - 15 : right + 15] = (*rgb("#dadada" if rgb(racket.bumper).mean() > 160 else "#141416"), 0)
    canvas[..., 3] *= 255
    return canvas.clip(0, 255).astype(np.uint8)


def paint_relief():
    """The normal map all frames share: the seams of the grip, the string channel, the bumper."""
    height = np.zeros((H, W), np.float32)
    left, top, right, bottom = HANDLE
    y, x = np.mgrid[0 : bottom - top, 0 : right - left].astype(np.float32)
    mm = 195.5 / (right - left)
    turn = (x * mm / 27.0 - y / (bottom - top)) % 1.0
    grip = np.where(turn < 0.05, turn / 0.05, 1.0 - 0.25 * (turn - 0.05)) * 5.0
    holes = np.hypot((x % 26) - 13, ((y + (x // 26 % 2) * 6.5) % 13 - 6.5) * 2) < 4.2
    height[top:bottom, left:right] = grip - 0.8 * holes * (turn > 0.12) * (turn < 0.92)
    rows = np.abs((np.arange(480) / 480 + 0.5) % 1.0 - 0.5)
    angle = np.linspace(-180, 180, W)
    channel = -3.0 * (rows < 0.040)[:, None] * (np.abs(angle) < 150)[None]
    bumper = 3.0 * (rows < 0.105)[:, None] * (np.abs(angle) < 62)[None]
    grooves = -2.5 * (rows < 0.03)[:, None] * ((angle + 146) % 5.6 < 1.9)[None]
    height[:480] = channel * (1 - (bumper > 0)) + bumper + grooves
    height = cv2.GaussianBlur(height, (0, 0), 1.6)
    dx, dy = cv2.Sobel(height, cv2.CV_32F, 1, 0, ksize=3) / 8, cv2.Sobel(height, cv2.CV_32F, 0, 1, ksize=3) / 8
    normal = np.stack([-dx, dy, np.ones_like(dx)], -1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    picture = ((normal * 0.5 + 0.5) * 255).round().astype(np.uint8)
    cv2.imwrite(str(MODELS / "textures/frame_normal.png"), cv2.resize(picture, (2048, 512), interpolation=cv2.INTER_AREA)[..., ::-1])


def main():
    args = sys.argv[1:]
    only_textures = "--textures" in args
    names = [a for a in args if not a.startswith("--")] or list(DESIGNS)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not only_textures:
        for name, shape in SHAPES.items():
            make_mesh(name, shape)
        paint_relief()
    for name in names:
        paint, _ = DESIGNS[name]
        racket = Racket()
        paint(racket)
        brand = name.partition("_")[0]
        Image.fromarray(paint_frame(racket, brand), "RGBA").save(OUT_DIR / (name + "_frame.png"))
        Image.fromarray(paint_strings(racket, brand), "RGBA").save(OUT_DIR / (name + "_strings.png"))
        print("painted", name, flush=True)


if __name__ == "__main__":
    main()
