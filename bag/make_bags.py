"""Makes the tennis bags of the players' benches: a racket bag as the tour players carry it, high and round where the
rackets' heads are and lower at their handles, with three compartments side by side, zips around their edges, a side
pocket, a handle on top and backpack straps along the back; and its paint for the racket lines, after the bags the
brands sell with them.

Mesh: <game>/assets/models/bag/tennis_bag.obj. It stands on its long edge at the origin, its length along X with the
heads to +X, its front to +Z. Textures (2048 square): <design>.png per design in DESIGNS, and bag_normal.png and
bag_shade.png all share (the seams, zips and creases). From the top they have the front side, the back side (as seen
from behind, so it reads the right way round), the band around the edge between them (across: once around, from the
middle of the bottom towards the heads; up: from the back to the front), and rows of the webbing, zip pullers and grip.

Run:  python make_bags.py [--textures] [design ...]     (--textures: not the mesh)
"""

import os
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "racket"))
from make_rackets import stencil_shapes  # noqa: E402

GAME = Path(os.environ.get("PELOTA_GAME", Path(__file__).resolve().parents[2] / "pelota"))
OUT = GAME / "assets/models/bag"
FONT = str(GAME / "assets/fonts/Lato-Black.ttf")
SIZE = 2048
## Pixels per meter while painting the sides, and the width and height (m) of their pictures
SCALE = 2400
WIDE, HIGH_SIDE = 0.84, 0.40
## Rows of the texture: the front, the back and the band around the edge
FRONT, BACK, BAND = (0, 700), (700, 1400), (1400, 1960)
## Colors of the lowest rows: webbing, zip pullers, the grip around the handles
WEBBING, PULLER, GRIP = 1975, 2002, 2030
## The outline from the side: its corners (m) and how round they are; the heads are at +x
CORNERS = [((-0.385, 0.0), 0.055), ((0.385, 0.0), 0.115), ((0.392, 0.350), 0.150), ((-0.385, 0.232), 0.075)]
STEPS = 192
## The axis the sides are drawn together to
AXIS = np.array([[-0.265, 0.118], [0.215, 0.168]])
## Thickness (m) at the handles and at the heads, how round the edge is, and how far the compartments bulge
THIN, THICK, EDGE, BULGE = 0.225, 0.300, 0.030, 0.015
POCKET = (-0.235, 0.185, 0.040, 0.190)
smooth = lambda e: np.clip(e, 0, 1) ** 2 * (3 - 2 * np.clip(e, 0, 1))


def make_outline():
    """The outline from the middle of the bottom towards the heads, its outward directions and the way along it (m)."""
    points = []
    corners = [np.array(c, float) for c, _ in CORNERS]
    for i, (_, radius) in enumerate(CORNERS):
        corner, before, after = corners[i], corners[i - 1], corners[(i + 1) % 4]
        a, b = (before - corner) / np.linalg.norm(before - corner), (after - corner) / np.linalg.norm(after - corner)
        half = np.arccos(np.clip(a @ b, -1, 1)) / 2
        start, end = corner + a * radius / np.tan(half), corner + b * radius / np.tan(half)
        middle = corner + (a + b) / np.linalg.norm(a + b) * radius / np.sin(half)
        first, last = (np.arctan2(*(p - middle)[::-1]) for p in (start, end))
        turn = (last - first + np.pi) % (2 * np.pi) - np.pi
        points += [middle + radius * np.array([np.cos(t), np.sin(t)]) for t in np.linspace(first, first + turn, 40)]
    points = np.array(points)
    # Filled with rackets, the long edges are not straight; the bottom is flat
    closed = np.vstack([points, points[:1]])
    way = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1))])
    fine = np.linspace(0, way[-1], 4001)[:-1]
    line = np.stack([np.interp(fine, way, closed[:, i]) for i in (0, 1)], -1)
    line[:, 1] += 0.012 * np.cos(np.pi * np.clip(line[:, 0] / 0.36, -1, 1) / 2) * (line[:, 1] > 0.1)
    start = np.argmin(np.abs(line[:, 0]) + 10 * (line[:, 1] > 0.05))
    line = np.roll(line, -start, 0)
    closed = np.vstack([line, line[:1]])
    way = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1))])
    even = np.linspace(0, way[-1], STEPS + 1)
    line = np.stack([np.interp(even, way, closed[:, i]) for i in (0, 1)], -1)
    along = np.roll(line[:-1], -1, 0) - np.roll(line[:-1], 1, 0)
    along /= np.linalg.norm(along, axis=1, keepdims=True)
    out = np.stack([along[:, 1], -along[:, 0]], -1)
    return line, np.vstack([out, out[:1]]), way[-1]


OUTLINE, OUTWARD, AROUND = make_outline()


def thickness(x):
    return THIN + (THICK - THIN) * smooth((x + 0.40) / 0.70)


def to_axis(points):
    a, b = AXIS
    t = np.clip(((points - a) @ (b - a)) / ((b - a) @ (b - a)), 0, 1)
    return a + t[..., None] * (b - a)


def side_depth(points, inset, sign):
    """How far a side is from the bag's middle at `points` (x, y), `inset` (m) from its edge."""
    x, y = points[..., 0], points[..., 1]
    roll = EDGE * (1 - np.sqrt(np.clip(1 - np.clip(1 - inset / EDGE, 0, 1) ** 2, 0, 1)))
    puff = 0.016 * smooth(inset / 0.13)
    x0, x1, y0, y1 = POCKET
    pocket = smooth(np.minimum(np.minimum(x - x0, x1 - x), np.minimum(y - y0, y1 - y)) / 0.022 + 0.3) * (0.022 if sign > 0 else 0.0)
    crumple = 0.0022 * smooth(inset / 0.05) * (np.sin(x * 41 + y * 17) * np.sin(y * 37 + 1.3) + 0.8 * np.sin(x * 23 - y * 51 + sign))
    return thickness(x) / 2 - roll + puff + pocket + crumple


def on_side(x, y, sign, out=0.0):
    """A point on the front (sign 1) or the back (-1)."""
    points = np.stack(np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float)), -1)
    inset = np.linalg.norm(points[..., None, :] - OUTLINE[:-1], axis=-1).min(-1)
    return np.concatenate([points, (sign * (side_depth(points, inset, sign) + out))[..., None]], -1)


def on_band(place, across, out=0.0):
    """A point on the band: `place` around it (0 to 1), `across` from the back (-1) to the front (1)."""
    at = np.asarray(place) * STEPS % STEPS
    line, outward = (np.stack([np.interp(at, np.arange(STEPS + 1), a[:, i]) for i in (0, 1)], -1) for a in (OUTLINE, OUTWARD))
    across = np.broadcast_to(across, at.shape)
    # Three compartments: each bulges, not where the bag stands on them
    lobes = np.abs(np.cos(across * 1.5 * np.pi)) ** 0.6 * np.where(np.abs(across) > 0.999, 0, 1)
    lobes = np.where(np.abs(across) < 1 / 3, lobes, np.abs(np.sin((np.abs(across) - 1 / 3) * 1.5 * np.pi)) ** 0.6)
    rise = BULGE * lobes * smooth(line[:, 1] / 0.10) + out
    xy = line + outward * rise[:, None]
    return np.concatenate([xy, (across * (thickness(line[:, 0]) / 2 - EDGE))[:, None]], -1)


class Mesh:
    def __init__(self):
        self.vertices, self.uvs, self.faces, self.count = [], [], [], 0

    def grid(self, points, uvs):
        rows, columns = points.shape[:2]
        index = np.arange(rows * columns).reshape(rows, columns) + self.count
        a, b, c, d = index[:-1, :-1], index[1:, :-1], index[1:, 1:], index[:-1, 1:]
        self.faces.append(np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)]))
        self.vertices.append(points.reshape(-1, 3))
        self.uvs.append(uvs.reshape(-1, 2))
        self.count += rows * columns

    def band(self, path, up, width, thick, row):
        """A strap along `path`, its flat side to `up`, in the color of texture row `row`."""
        along = np.gradient(path, axis=0)
        along /= np.linalg.norm(along, axis=1, keepdims=True)
        across = np.cross(along, up)
        across /= np.linalg.norm(across, axis=1, keepdims=True)
        up = np.cross(across, along)
        ring = [(-1, -1), (-1, 0.6), (-0.8, 1), (0.8, 1), (1, 0.6), (1, -1), (-1, -1)]
        points = np.stack([path + across * a * width / 2 + up * b * thick / 2 for a, b in ring], 1)
        way = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
        uvs = np.zeros((len(path), len(ring), 2))
        uvs[..., 0] = (way / 1.0)[:, None] % 1.0 * 0 + np.minimum(way, 1.0)[:, None]
        uvs[..., 1] = 1.0 - (row + np.linspace(-9, 9, len(ring))) / SIZE
        # Both ends closed
        ends = [np.repeat(points[i].mean(0)[None, None], len(ring), 1) for i in (0, -1)]
        self.grid(np.concatenate([ends[0], points, ends[1]])[:, ::-1], np.concatenate([uvs[:1], uvs, uvs[-1:]])[:, ::-1])


def turn_out(mesh_points, faces):
    corners = mesh_points[faces]
    return np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])


def region(rows, u, v):
    """Texture coordinates in `rows`: `u` and `v` (up) from 0 to 1."""
    return np.stack([u, 1 - (rows[1] - v * (rows[1] - rows[0])) / SIZE], -1)


def make_mesh():
    mesh = Mesh()
    # The sides: from the edge to the axis in steps that are small where it bends
    steps = np.concatenate([[0, 0.02, 0.05, 0.10, 0.16, 0.22], np.linspace(0.28, 1.0, 22)])
    middle = to_axis(OUTLINE)
    for sign, rows in ((1, FRONT), (-1, BACK)):
        xy = OUTLINE[None] + (middle - OUTLINE)[None] * steps[:, None, None]
        inset = np.linalg.norm(xy[:, :, None] - OUTLINE[None, None, :-1], axis=-1).min(-1)
        points = np.concatenate([xy, (sign * side_depth(xy, inset, sign))[..., None]], -1)
        grid = region(rows, 0.5 + sign * xy[..., 0] / WIDE, xy[..., 1] / HIGH_SIDE)
        mesh.grid(points[:, ::-sign] if sign < 0 else points[:, ::-1], grid[:, ::-sign] if sign < 0 else grid[:, ::-1])
    across = np.linspace(-1, 1, 31)
    place = np.linspace(0, 1, STEPS + 1)
    points = np.stack([on_band(place, a) for a in across])
    points[:, -1] = points[:, 0]
    mesh.grid(points, region(BAND, np.broadcast_to(place, points.shape[:2]), np.broadcast_to((across[:, None] + 1) / 2, points.shape[:2])))
    body = len(mesh.faces)

    top = lambda x: float(np.interp(x, *OUTLINE[(OUTLINE[:, 1] > 0.15)][::-1].T))
    # The handle: two straps from the seams over the top, held together by the grip
    x0, x1 = -0.145, 0.075
    for sign in (1, -1):
        t = np.linspace(-1, 1, 25)
        x = (x0 + x1) / 2 + t * (x1 - x0) / 2
        foot = on_side(x, np.array([top(v) - 0.012 for v in x]), sign, 0.005)
        rise = np.clip(1 - np.abs(t) ** 2.4, 0, 1) ** 0.55
        peak = np.stack([(x0 + x1) / 2 + t * 0.075, np.full(25, top(-0.03) + 0.062), np.full(25, sign * 0.012)], -1)
        path = foot * (1 - rise[:, None]) + peak * rise[:, None]
        # Over the edge, not through it
        over = np.array([top(v) for v in path[:, 0]]) + (BULGE + 0.006) * smooth((thickness(path[:, 0]) / 2 + 0.004 - np.abs(path[:, 2])) / 0.030)
        path[:, 1] = np.where(np.abs(path[:, 2]) < thickness(path[:, 0]) / 2 - 0.002, np.maximum(path[:, 1], over), path[:, 1])
        down = np.linspace(0.075, 0.018, 7)
        path = np.concatenate([on_side(np.full(7, x0), top(x0) - down, sign, 0.003), path, on_side(np.full(7, x1), top(x1) - down[::-1], sign, 0.003)])
        rise = np.concatenate([np.zeros(7), rise, np.zeros(7)])
        mesh.band(path, np.stack([0 * rise, 0.15 + 0.85 * rise, sign * (1 - 0.6 * rise)], -1), 0.028, 0.0035, WEBBING)
    grip = np.stack([np.linspace(-0.085, 0.015, 9), np.full(9, top(-0.03) + 0.062), np.zeros(9)], -1)
    mesh.band(grip, np.tile([0.0, 1.0, 0.0], (9, 1)), 0.042, 0.018, GRIP)
    # Two padded backpack straps along the back, webbing below them
    for y0, y1, bend in ((0.225, 0.150, 0.035), (0.120, 0.075, -0.030)):
        t = np.linspace(0, 1, 36)
        x, y = 0.265 - 0.40 * t, y0 + (y1 - y0) * t + bend * np.sin(t * np.pi)
        lift = 0.006 + 0.016 * np.sin(t * np.pi)
        mesh.band(on_side(x, y, -1, lift), np.tile([0.0, 0.0, -1.0], (36, 1)), 0.060, 0.012, WEBBING)
        x, y = np.linspace(-0.130, -0.315, 16), np.linspace(y1, y1 - 0.012, 16)
        mesh.band(on_side(x, y, -1, 0.004), np.tile([0.0, 0.0, -1.0], (16, 1)), 0.024, 0.003, WEBBING)
    # Loops at both ends
    for end in (1, -1):
        i = int(np.argmax(OUTLINE[:, 0] * end - np.abs(OUTLINE[:, 1] - 0.16)))
        t = np.linspace(0, np.pi, 17)
        base = on_band(np.array([i / STEPS]), 0.0)[0]
        loop = np.stack([base[0] - end * 0.004 + end * 0.030 * np.sin(t), np.full(17, base[1]), 0.048 * np.cos(t)], -1)
        mesh.band(loop, np.tile([0.0, 1.0, 0.0], (17, 1)), 0.024, 0.004, WEBBING)
    # The pullers of the zips
    for across_at, start in ((-2 / 3, 0.285), (0.0, 0.30), (2 / 3, 0.275)):
        place = start + np.linspace(0, 0.022, 5)
        path = on_band(place, across_at, 0.005)
        mesh.band(path, on_band(place, across_at, 0.05) - path, 0.010, 0.0035, PULLER)
    path = on_side(np.linspace(0.105, 0.145, 5), np.full(5, POCKET_ZIP - 0.004), 1, 0.006)
    mesh.band(path, np.tile([0.0, 0.0, 1.0], (5, 1)), 0.010, 0.0035, PULLER)

    vertices, uvs = np.concatenate(mesh.vertices), np.concatenate(mesh.uvs)
    for k in range(body):
        # Away from the bag's middle
        corners = vertices[mesh.faces[k]].mean(1)
        away = corners - np.column_stack([to_axis(corners[:, :2]), np.zeros(len(corners))])
        if (turn_out(vertices, mesh.faces[k]) * away).sum() < 0:
            mesh.faces[k] = mesh.faces[k][:, ::-1]
    faces = np.concatenate(mesh.faces)
    faces = faces[np.linalg.norm(turn_out(vertices, faces), axis=1) > 1e-12]
    normals = np.zeros_like(vertices)
    flat = turn_out(vertices, faces)
    for i in range(3):
        np.add.at(normals, faces[:, i], flat)
    # Smooth where the parts of the bag meet
    parts = sum(len(v) for v in mesh.vertices[:body])
    _, same = np.unique(vertices[:parts].round(5), axis=0, return_inverse=True)
    same = same.reshape(-1)
    total = np.zeros((same.max() + 1, 3))
    np.add.at(total, same, normals[:parts])
    normals[:parts] = total[same]
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "tennis_bag.obj", "w") as file:
        file.write("# made by pelota-files/bag/make_bags.py\no TennisBag\n")
        file.writelines("v %.5f %.5f %.5f\n" % tuple(p) for p in vertices)
        file.writelines("vt %.5f %.5f\n" % tuple(p) for p in uvs)
        file.writelines("vn %.4f %.4f %.4f\n" % tuple(p) for p in normals)
        file.write("usemtl Bag\n")
        file.writelines("f %d/%d/%d %d/%d/%d %d/%d/%d\n" % tuple(np.repeat(f + 1, 3)) for f in faces)
    print("mesh", len(vertices), "vertices", len(faces), "triangles")


# --- Paint --------------------------------------------------------------------------------------

## Where the pocket's zip is, and heights of the lettering
POCKET_ZIP = POCKET[3] - 0.012
PANEL_BOTTOM, PANEL_TOP = 0.0, 0.40
MIDDLE, HIGH, LOW = 0.165, 0.222, 0.108
HALF_WAY = WIDE / 2


def rgb(color):
    return tuple(int(color[i : i + 2], 16) for i in (1, 3, 5))


class Canvas:
    """A side of the bag being painted, in meters: x along it from the middle, the heads at +x, v up from the ground.
    For the `back` the blocks are the other way around, while letters stay as they are."""

    def __init__(self, color):
        self.back = Canvas.painting_back
        self.width, self.height = round(WIDE * SCALE), round(HIGH_SIDE * SCALE)
        self.image = Image.new("RGB", (self.width, self.height), rgb(color))
        self.draw = ImageDraw.Draw(self.image)

    # Which side is painted, and whether its letters are
    painting_back, lettered = False, True

    def px(self, x, v):
        return (((-x if self.back else x) + HALF_WAY) * SCALE, self.height - v * SCALE)

    def area(self, points, color):
        self.draw.polygon([self.px(*p) for p in points], fill=rgb(color))

    def slab(self, x0, x1, color, v0=0.0, v1=HIGH_SIDE, lean=0.0):
        """A block from x0 to x1 whose ends lean by `lean` (m to the right per m up)."""
        shift = lambda v: (v - MIDDLE) * lean
        self.area([(x0 + shift(v0), v0), (x1 + shift(v0), v0), (x1 + shift(v1), v1), (x0 + shift(v1), v1)], color)

    def fade(self, first, last):
        t = np.linspace(0, 1, self.width)[None, :, None]
        colors = np.array(rgb(first)) * (1 - t) + np.array(rgb(last)) * t
        colors = colors[:, ::-1] if self.back else colors
        self.image.paste(Image.fromarray(np.broadcast_to(colors, (self.height, self.width, 3)).astype(np.uint8)))

    def text(self, text, x, v, height, color, spacing=0.06, lean=0.0, width=1.0, most=1.0, beside=None):
        """Letters `height` high with their middle at (x, v); at most `most` wide; returns how wide they are."""
        size = 400
        font = ImageFont.truetype(FONT, size)
        gap = size * spacing
        wide = int(sum(font.getlength(c) + gap for c in text)) + 200
        letters = Image.new("L", (wide, size * 2), 0)
        draw, at = ImageDraw.Draw(letters), 100.0
        for c in text:
            draw.text((at, size * 0.3), c, font=font, fill=255)
            at += font.getlength(c) + gap
        if lean:
            letters = letters.transform((wide, size * 2), Image.AFFINE, (1, lean, -lean * size, 0, 1, 0), Image.BICUBIC)
        letters = letters.crop(letters.getbbox())
        h = round(height * SCALE)
        w = round(letters.width * h / letters.height * width)
        if w > most * SCALE:
            w, h = round(most * SCALE), round(h * most * SCALE / w)
        self.stamp(letters.resize((w, h), Image.LANCZOS), x, v, color, beside)
        return w / SCALE

    def logo(self, brand, x, v, size, color, beside=None):
        n = 1200
        image = Image.new("L", (n, n), 0)
        draw = ImageDraw.Draw(image)
        polygons, discs = stencil_shapes(brand)
        for polygon in polygons:
            draw.polygon([(a * n, b * n) for a, b in polygon], fill=255)
        for a, b, r in discs:
            draw.ellipse([(a - r) * n, (b - r) * n, (a + r) * n, (b + r) * n], fill=255)
        image = image.crop(image.getbbox())
        h = round(size * SCALE)
        self.stamp(image.resize((round(image.width * h / image.height), h), Image.LANCZOS), x, v, color, beside)

    def stamp(self, mask, x, v, color, beside=None):
        """Around (x, v); what stands `beside` a place stays on its side of it on the back, too."""
        if not Canvas.lettered:
            return
        if self.back and beside is not None:
            x = 2 * beside - x
        a, b = self.px(x, v)
        self.image.paste(Image.new("RGB", mask.size, rgb(color)), (round(a - mask.width / 2), round(b - mask.height / 2)), mask)


def head(base, panel, letters, model, accent):
    c = Canvas(base)
    c.slab(-0.27, 0.25, panel, lean=0.45)
    c.slab(0.25, 0.275, accent, lean=0.45)
    w = c.text("HEAD", 0.0, LOW, 0.098, letters, spacing=0.03, width=1.05)
    c.logo("head", -w / 2 - 0.050, LOW, 0.084, letters, beside=0.0)
    c.text(model, -0.03, HIGH, 0.017, accent, spacing=0.3, most=0.20)
    return c


def babolat(base, second, stripe, letters, model):
    c = Canvas(base)
    c.slab(-0.5, -0.245, second, lean=-0.6)
    # The two lines of the brand, large at the heads
    c.slab(0.150, 0.310, stripe, MIDDLE + 0.012, 0.262, lean=0.8)
    c.slab(0.125, 0.355, stripe, 0.062, MIDDLE - 0.010, lean=0.8)
    c.text("BABOLAT", -0.055, LOW, 0.056, letters, spacing=0.05, lean=0.12, most=0.27)
    c.text(model, -0.03, HIGH, 0.018, letters, spacing=0.25, most=0.17)
    return c


def wilson(base, second, letters, model, accent):
    c = Canvas(base)
    c.slab(0.185, 0.6, second, lean=0.25)
    c.slab(0.170, 0.185, accent, lean=0.25)
    c.slab(-0.6, -0.300, second, lean=0.25)
    c.logo("wilson", 0.290, MIDDLE + 0.005, 0.120, letters)
    c.text("Wilson", -0.050, LOW, 0.082, letters, spacing=-0.02, lean=0.28, width=1.05, most=0.33)
    c.text(model, -0.035, HIGH, 0.019, accent, spacing=0.30, most=0.17)
    return c


def yonex(first, last, dark, letters, model):
    c = Canvas(first)
    c.fade(first, last)
    c.slab(0.270, 0.6, dark, lean=-0.5)
    c.slab(-0.6, -0.310, dark, lean=-0.5)
    w = c.text("YONEX", 0.035, LOW, 0.072, letters, spacing=0.04, width=1.0)
    c.logo("yonex", 0.035 - w / 2 - 0.045, LOW, 0.072, letters, beside=0.0)
    c.text(model, -0.035, HIGH, 0.020, letters, spacing=0.4)
    return c


def tecnifibre(base, panel, letters, model):
    c = Canvas(base)
    c.slab(-0.6, -0.310, panel, lean=0.45)
    for x, color in ((-0.297, "#2f62d8"), (-0.276, "#f3f3f1"), (-0.255, "#e5483f")):
        c.slab(x, x + 0.016, color, lean=0.45)
    c.slab(0.270, 0.6, panel, lean=0.45)
    c.text("Tecnifibre", 0.0, LOW, 0.064, letters, spacing=0.0, width=1.0, most=0.38)
    c.logo("tecnifibre", 0.180, 0.245, 0.050, letters)
    c.text(model, -0.035, HIGH, 0.017, letters, spacing=0.2, most=0.17)
    return c


def dunlop():
    c = Canvas("#17181a")
    c.slab(0.160, 0.330, "#c8202c", lean=0.6)
    c.slab(0.345, 0.360, "#c8202c", lean=0.6)
    c.logo("dunlop", 0.250, MIDDLE + 0.012, 0.100, "#f4f4f2")
    c.text("DUNLOP", -0.075, LOW, 0.062, "#f4f4f2", spacing=0.02, lean=0.15, width=1.05, most=0.33)
    c.text("CX PERFORMANCE", -0.035, HIGH, 0.017, "#d8434c", spacing=0.2, most=0.17)
    return c


def diadem():
    c = Canvas("#14161a")
    c.slab(0.170, 0.360, "#1696cf", lean=0.5)
    c.slab(0.150, 0.160, "#6fd0f2", lean=0.5)
    c.logo("diadem", 0.268, MIDDLE + 0.010, 0.080, "#f5f5f5")
    c.text("DIADEM", -0.070, LOW, 0.060, "#f5f5f5", spacing=0.12, most=0.33)
    c.text("TOUR 12 PACK", -0.035, HIGH, 0.017, "#6fd0f2", spacing=0.25, most=0.17)
    return c


## Per design its paint, and the colors of the webbing, the zip pullers and the grip
DESIGNS = {
    "head_tour": (lambda: head("#17181b", "#202227", "#f3f2ef", "TOUR RACQUET BAG", "#c9c8c4"), "#141518", "#e8e8e6", "#26282d"),
    "head_pro": (lambda: head("#1a1b1f", "#efeeea", "#17181b", "PRO RACQUET BAG", "#8b8d94"), "#15161a", "#f0f0ee", "#26282d"),
    "babolat_aero": (lambda: babolat("#5c7078", "#2c363b", "#d9e34c", "#f2f3ee", "PURE AERO"), "#1b2023", "#d9e34c", "#2c363b"),
    "babolat_drive": (lambda: babolat("#1c57b4", "#131c33", "#f4f5f5", "#f4f5f5", "PURE DRIVE"), "#12161f", "#f4f5f5", "#131c33"),
    "babolat_strike": (lambda: babolat("#ecebe7", "#1b1c1f", "#d63a2c", "#1b1c1f", "PURE STRIKE"), "#17181a", "#d63a2c", "#1b1c1f"),
    "wilson_blade": (lambda: wilson("#1f6a4e", "#123d30", "#f1f2ec", "BLADE V9", "#f0875a"), "#10201b", "#f0875a", "#123d30"),
    "wilson_tour": (lambda: wilson("#b9141f", "#17181a", "#f6f5f2", "TOUR SUPER", "#f6f5f2"), "#141416", "#f6f5f2", "#17181a"),
    "yonex_blue": (lambda: yonex("#1d4fb8", "#2f86e0", "#10203f", "#f5f6f8", "PRO"), "#0f1626", "#f5f6f8", "#10203f"),
    "yonex_red": (lambda: yonex("#8f101d", "#d3222c", "#17171a", "#f7f5f4", "PRO"), "#151517", "#f7f5f4", "#1b1a1c"),
    "tecnifibre_tour": (lambda: tecnifibre("#f1f0ed", "#1b2340", "#1b2340", "TOUR ENDURANCE"), "#1a1e2b", "#e5483f", "#1b2340"),
    "dunlop_cx": (dunlop, "#131416", "#c8202c", "#232427"),
    "diadem_tour": (diadem, "#121417", "#6fd0f2", "#1b1e23"),
}


def paint(name):
    painter, webbing, puller, grip = DESIGNS[name]
    image = np.zeros((SIZE, SIZE, 3), np.uint8)
    sides = []
    for back, rows in ((False, FRONT), (True, BACK)):
        Canvas.painting_back = back
        for Canvas.lettered in (False, True):
            canvas = painter()
            # The tough bottom
            canvas.slab(-1, 1, webbing, 0.0, 0.024)
            side = np.asarray(canvas.image)
            if not Canvas.lettered:
                sides.append(side)
        image[slice(*rows)] = cv2.resize(side, (SIZE, rows[1] - rows[0]), interpolation=cv2.INTER_AREA)
    # The band goes on in the colors of the sides at its edge, black where it stands and between the compartments
    height = BAND[1] - BAND[0]
    at = (np.arange(SIZE) + 0.5) / SIZE * STEPS
    line, outward = (np.stack([np.interp(at, np.arange(STEPS + 1), a[:, i]) for i in (0, 1)], -1) for a in (OUTLINE, OUTWARD))
    line = line - outward * 0.005
    across = np.linspace(1, -1, height)
    for row, a in enumerate(across):
        side, x = (sides[0], line[:, 0]) if a > 0 else (sides[1], -line[:, 0])
        columns = np.clip((x / WIDE + 0.5) * side.shape[1], 0, side.shape[1] - 1).astype(int)
        lines = np.clip((1 - line[:, 1] / HIGH_SIDE) * side.shape[0], 0, side.shape[0] - 1).astype(int)
        image[BAND[0] + row] = side[lines, columns]
        if abs(abs(a) - 1 / 3) < 0.03:
            image[BAND[0] + row] = rgb(webbing)
    for row, color in ((WEBBING, webbing), (PULLER, puller), (GRIP, grip)):
        image[row - 14 : row + 18] = rgb(color)
    cv2.imwrite(str(OUT / (name + ".png")), image[..., ::-1])
    print("bag", name)


ramp = lambda a, w: np.clip(1 - np.abs(a) / w, 0, 1)
stretch = np.random.default_rng(3)


def noise(shape, sx, sy):
    out = cv2.GaussianBlur(stretch.normal(0, 1, shape).astype(np.float32), (0, 0), sigmaX=sx, sigmaY=sy)
    return out / out.std()


def zip_line(height, shade, across, inside, along):
    """A zip where `across` (m) is 0, as far as `inside` (0 to 1): its tape, teeth and stitches."""
    tape = np.clip((0.011 - np.abs(across)) / 0.0015, 0, 1) * inside
    teeth = np.clip((0.003 - np.abs(across)) / 0.001, 0, 1) * inside
    notch = 0.5 + 0.5 * np.sign(np.sin(along * 2 * np.pi / 0.0045))
    height += -0.0010 * tape + teeth * (0.0011 + 0.0006 * notch)
    shade *= (1 - tape * 0.62) * (1 + teeth * (0.55 * notch - 0.1))
    for side in (-0.0135, 0.0135):
        height += -0.0006 * ramp(across - side, 0.003) * inside
        shade *= 1 - 0.25 * ramp(across - side, 0.0010) * inside * (np.sin(along * 2 * np.pi / 0.005) > -0.3)


def piping(height, shade, distance):
    height += 0.0016 * np.sqrt(ramp(distance, 0.0032))
    shade *= 1 - 0.42 * ramp(np.abs(distance) - 0.0045, 0.003)


def paint_relief():
    """The normal map and the shade: zips with their teeth, seams with piping, the pocket, creases and the weave."""
    normals = np.zeros((SIZE, SIZE, 3), np.float32) + np.float32((0.5, 0.5, 1.0))
    shades = np.zeros((SIZE, SIZE), np.float32) + 1 / 1.5

    def put(rows, height, shade, pixel):
        weave = np.sin(np.arange(height.shape[1]) * np.pi / 2)[None] + np.sin(np.arange(height.shape[0]) * np.pi / 2)[:, None]
        height = height + 0.00004 * weave
        gx, gy = np.gradient(height, axis=1) / pixel[0], np.gradient(height, axis=0) / pixel[1]
        normal = np.dstack([-gx, gy, np.ones_like(gx)])
        normals[slice(*rows)] = normal / np.linalg.norm(normal, axis=-1, keepdims=True) * 0.5 + 0.5
        shades[slice(*rows)] = shade / 1.5

    rows = FRONT[1] - FRONT[0]
    x = ((np.arange(SIZE) + 0.5) / SIZE - 0.5) * WIDE * np.ones((rows, 1))
    y = (1 - (np.arange(rows) + 0.5) / rows)[:, None] * HIGH_SIDE * np.ones((1, SIZE))
    for back, place in ((False, FRONT), (True, BACK)):
        own_x = -x if back else x
        mask = np.zeros((960, 2016), np.uint8)
        dots = np.stack([(OUTLINE[:, 0] / WIDE + 0.5) * 2016, (1 - OUTLINE[:, 1] / HIGH_SIDE) * 960], -1)
        cv2.fillPoly(mask, [dots.round().astype(np.int32)], 1)
        inset = cv2.resize(cv2.distanceTransform(mask, cv2.DIST_L2, 5), (SIZE, rows)) / 2400
        inset = inset[:, ::-1] if back else inset
        height, shade = np.zeros_like(x), np.ones_like(x)
        # Piping where the sides meet the band, a seam around the head's end
        piping(height, shade, inset - 0.012)
        piping(height, shade, own_x - 0.262 - 0.25 * (y - MIDDLE))
        piping(height, shade, y - 0.026)
        if not back:
            x0, x1, y0, y1 = POCKET
            piping(height, shade, np.maximum(np.maximum(x0 - x, x - x1), np.maximum(y0 - y, y - y1)))
            zip_line(height, shade, y - POCKET_ZIP, np.clip(((x1 - x0) / 2 - 0.02 - np.abs(x - (x0 + x1) / 2)) / 0.002, 0, 1), x)
        height -= 0.0010 * np.abs(noise(x.shape, 70, 12)) + 0.0006 * noise(x.shape, 24, 40) + 0.0004 * noise(x.shape, 12, 9)
        shade *= 1 - 0.05 * np.clip(noise(x.shape, 70, 12), -1.5, 1.5)
        shade *= 0.66 + 0.34 * np.clip(y / 0.08, 0, 1) ** 0.7
        put(place, height, shade, (WIDE / SIZE, HIGH_SIDE / rows))
    rows = BAND[1] - BAND[0]
    around = (np.arange(SIZE) + 0.5) / SIZE * np.ones((rows, 1))
    across = np.linspace(1, -1, rows)[:, None] * np.ones((1, SIZE))
    line_y = np.interp(around * STEPS, np.arange(STEPS + 1), OUTLINE[:, 1])
    half = thickness(np.interp(around * STEPS, np.arange(STEPS + 1), OUTLINE[:, 0])) / 2 - EDGE
    height, shade = np.zeros_like(around), np.ones_like(around)
    # The zips go around both ends, not over the bottom
    inside = np.clip((line_y - 0.085) / 0.003, 0, 1)
    for place in (-2 / 3, 0.0, 2 / 3):
        zip_line(height, shade, (across - place) * half, inside, around * AROUND)
    for place in (-1 / 3, 1 / 3):
        shade *= 1 - 0.55 * np.exp(-(((across - place) * half / 0.007) ** 2))
    height -= 0.0008 * np.abs(noise(around.shape, 14, 50)) + 0.0004 * noise(around.shape, 12, 12)
    shade *= 0.60 + 0.40 * np.clip(line_y / 0.10, 0, 1) ** 0.7
    put(BAND, height, shade, (AROUND / SIZE, 0.22 / rows))
    # Ribbed webbing
    normals[BAND[1] + 1 :, :, 0] += (np.sin(np.arange(SIZE) * 2 * np.pi / 6) * 0.12)[None]
    for picture, name in ((normals, "bag_normal"), (np.dstack([shades] * 3), "bag_shade")):
        cv2.imwrite(str(OUT / (name + ".png")), (picture[..., ::-1] * 255).clip(0, 255).round().astype(np.uint8))


if __name__ == "__main__":
    names = [a for a in sys.argv[1:] if not a.startswith("-")]
    OUT.mkdir(parents=True, exist_ok=True)
    if "--textures" not in sys.argv:
        make_mesh()
    if not names:
        paint_relief()
    for design in names or DESIGNS:
        paint(design)
