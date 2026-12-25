# Builds the players' tennis shoes on the feet of a body: an outsole and a midsole, an upper lofted from
# the sole's outline to its opening (the collar around the ankle and the throat the laces cross), its
# lining, a tongue and laces tied in a bow. make_player_kit.py saves them as the garment "shoes";
# make_shoe_textures.py paints them on the layout below.
#
# Along the shoe, s runs from the heel (0) to the toe (1); across it, side is +1 at the outside (little
# toe) and -1 at the inside. Lengths are in meters.

import math

import bmesh
import bpy
from mathutils import Vector

UP = Vector((0.0, 0.0, 1.0))
## Points around the outline and rows of the upper from the midsole to the opening
AROUND = 52
UPPER_ROWS = 9
WIDTH = 0.103
## Room for the toes and behind the heel
TOE_ROOM, HEEL_ROOM = 0.012, 0.007
## Half the width of the sole (shares of WIDTH) and its middle (to the outside), by s
HALF_WIDTH = {0.0: 0.335, 0.12: 0.345, 0.30: 0.355, 0.45: 0.40, 0.62: 0.485, 0.74: 0.50, 1.0: 0.47}
MIDDLE = {0.0: -0.01, 0.35: 0.035, 0.65: 0.02, 0.85: -0.03, 1.0: -0.07}
## Where the outline rounds off to the heel and to the toe
HEEL_ROUND, TOE_ROUND = 0.13, 0.30
## Height above the ground of the sole's underside and of the midsole's upper edge
UNDERSIDE = {0.0: 0.004, 0.10: 0.0, 0.72: 0.0, 1.0: 0.013}
MIDSOLE = {0.0: 0.037, 0.12: 0.033, 0.45: 0.029, 0.72: 0.026, 0.92: 0.029, 1.0: 0.035}
## The opening: half its width and its height above the ground, and which s of it a point of the outline
## at s leads up to
OPENING_WIDTH = {0.0: 0.005, 0.02: 0.015, 0.07: 0.028, 0.16: 0.035, 0.28: 0.033, 0.36: 0.020, 0.42: 0.0145, 0.60: 0.0115, 0.66: 0.006}
OPENING_HEIGHT = {0.0: 0.112, 0.05: 0.110, 0.16: 0.088, 0.26: 0.094, 0.35: 0.116, 0.45: 0.105, 0.55: 0.087, 0.66: 0.070}
OPENING_FROM = {0.0: 0.0, 0.02: 0.02, 0.12: 0.11, 0.30: 0.29, 0.45: 0.41, 0.70: 0.57, 0.90: 0.645, 1.0: 0.66}
## The least the upper stands off the skin (and the sock on it)
SKIN_GAP = 0.0055
LACE_ROWS = 6
LACE_WIDTH = 0.0065
## Layout of the textures (u_min, u_max, v_min, v_max); u runs around the shoe from the back of the heel
## along its outside in the first two
UV_UPPER = (0.0, 1.0, 0.0, 0.46)
UV_MIDSOLE = (0.0, 1.0, 0.48, 0.62)
UV_TONGUE = (0.01, 0.19, 0.66, 0.99)
UV_LACES = (0.22, 0.27, 0.66, 0.99)
UV_LINING = (0.30, 0.48, 0.66, 0.99)
UV_OUTSOLE = (0.52, 0.99, 0.66, 0.99)


def curve(keys, value):
    """The value of the smooth curve through `keys` ({position: value}) at `value`."""
    at = sorted(keys)
    value = max(at[0], min(at[-1], value))
    index = max(i for i, position in enumerate(at[:-1]) if position <= value)

    def slope(i):
        a, b = max(i - 1, 0), min(i + 1, len(at) - 1)
        return (keys[at[b]] - keys[at[a]]) / (at[b] - at[a])

    span = at[index + 1] - at[index]
    t = (value - at[index]) / span
    t2, t3 = t * t, t * t * t
    return (
        (2 * t3 - 3 * t2 + 1) * keys[at[index]] + (t3 - 2 * t2 + t) * span * slope(index)
        + (3 * t2 - 2 * t3) * keys[at[index + 1]] + (t3 - t2) * span * slope(index + 1)
    )


class Shoe:
    """The shoe on one foot: `side` 1.0 for the left (at positive x), -1.0 for the right."""

    def __init__(self, bm, uv, tree, points, side):
        self.bm, self.uv, self.tree, self.side = bm, uv, tree, side
        points = [Vector((p.x * side, p.y, p.z)) for p in points]
        # The foot's direction: from the middle of the heel to the middle of the ball
        back, front = max(p.y for p in points), min(p.y for p in points)

        def middle(low, high):
            part = [p.x for p in points if low <= (back - p.y) / (back - front) <= high]
            return (min(part) + max(part)) / 2.0

        heel, ball = middle(0.05, 0.2), middle(0.62, 0.78)
        self.ahead = Vector((ball - heel, -(back - front) * 0.575, 0.0)).normalized()
        self.across = Vector((-self.ahead.y, self.ahead.x, 0.0))
        along = [p.dot(self.ahead) for p in points]
        self.length = max(along) - min(along) + TOE_ROOM + HEEL_ROOM
        sideways = [p.dot(self.across) for p in points if (back - p.y) / (back - front) < 0.2]
        ground = min(p.z for p in points) - 0.017
        self.origin = self.ahead * (min(along) - HEEL_ROOM) + self.across * ((min(sideways) + max(sideways)) / 2.0) + UP * ground
        # Points around: from the heel along the outside to the toe and back along the inside. None lies at
        # the very ends, so that the faces across the shoe are quads there, too.
        half = AROUND // 2
        shares = [(1.0 - math.cos(math.pi * (i + 0.5) / half)) / 2.0 for i in range(half)]
        self.around = [(s, 1.0) for s in shares] + [(s, -1.0) for s in reversed(shares)]

    def place(self, s, across, height):
        """The point at `s` along the shoe, `across` (m, to the outside) and `height` above the ground."""
        return self.origin + self.ahead * (s * self.length) + self.across * across + UP * height

    def outline(self, s, side, grow=0.0):
        """How far across the outline of the sole is at `s`."""
        half = curve(HALF_WIDTH, s) * WIDTH
        if s < HEEL_ROUND:
            half *= max(1.0 - ((HEEL_ROUND - s) / HEEL_ROUND) ** 2.0, 0.0) ** 0.5
        if s > 1.0 - TOE_ROUND:
            half *= max(1.0 - ((s - 1.0 + TOE_ROUND) / TOE_ROUND) ** 2.3, 0.0) ** (1.0 / 2.0)
        return curve(MIDDLE, s) * WIDTH + side * (half + grow)

    def outline_point(self, index, height, grow=0.0):
        """The point `index` of the outline, moved out by `grow` along its normal."""
        s, side = self.around[index]
        point = self.place(s, self.outline(s, side), height)
        before, after = (self.around[(index + d) % AROUND] for d in (-1, 1))
        tangent = self.place(after[0], self.outline(*after), 0.0) - self.place(before[0], self.outline(*before), 0.0)
        return point + tangent.cross(UP).normalized() * -grow if tangent.length > 0.0 else point

    def opening(self, s, side, wider=0.0):
        """The edge of the opening at `s`."""
        across = curve(MIDDLE, s) * WIDTH * 0.5 + side * (curve(OPENING_WIDTH, s) + wider)
        # The outside of the collar runs lower than the inside, under the ankle bone
        lower = 0.005 * side * math.exp(-(((s - 0.17) / 0.09) ** 2))
        return self.place(s, across, curve(OPENING_HEIGHT, s) - lower)

    def clear(self, point, gap=SKIN_GAP):
        """`point` moved out of the foot, to `gap` off the skin."""
        location, normal, _, distance = self.tree.find_nearest(Vector((point.x * self.side, point.y, point.z)))
        if location is None or distance > 0.05:
            return point
        location, normal = (Vector((v.x * self.side, v.y, v.z)) for v in (location, normal))
        height = (point - location).dot(normal)
        return point + normal * (gap - height) if height < gap else point

    # Building ---------------------------------------------------------------------------------------

    def vertices(self, points):
        return [self.bm.verts.new((p.x * self.side, p.y, p.z)) for p in points]

    def face(self, corners, uvs):
        """A quad, facing out on both feet."""
        if self.side < 0.0:
            corners, uvs = corners[::-1], uvs[::-1]
        face = self.bm.faces.new(corners)
        face.smooth = True
        for loop, at in zip(face.loops, uvs):
            loop[self.uv].uv = at

    def rings(self, rings, area, shares=None):
        """Faces between closed rings of points, laid out over `area` from its lower to its upper edge."""
        u0, u1, v0, v1 = area
        count = len(rings[0])
        shares = shares or [i / (len(rings) - 1) for i in range(len(rings))]
        for row in range(len(rings) - 1):
            low, high = (v0 + (v1 - v0) * shares[row + d] for d in (0, 1))
            for i in range(count):
                n = (i + 1) % count
                left, right = (u0 + (u1 - u0) * (i + d) / count for d in (0, 1))
                self.face([rings[row][i], rings[row + 1][i], rings[row + 1][n], rings[row][n]], [(left, low), (left, high), (right, high), (right, low)])

    def strip(self, rows, area):
        """Faces of a strip of `rows` of points, across `area` and along it."""
        u0, u1, v0, v1 = area
        for r in range(len(rows) - 1):
            low, high = (v0 + (v1 - v0) * (r + d) / (len(rows) - 1) for d in (0, 1))
            for c in range(len(rows[r]) - 1):
                left, right = (u0 + (u1 - u0) * (c + d) / (len(rows[r]) - 1) for d in (0, 1))
                self.face([rows[r][c], rows[r + 1][c], rows[r + 1][c + 1], rows[r][c + 1]], [(left, low), (left, high), (right, high), (right, low)])

    def build(self):
        self._sole()
        self._upper()
        self._tongue()
        self._laces()

    def _sole(self):
        # The wall: share of its height, how far it stands out from the upper
        profile = [(0.0, -0.0035), (0.05, 0.0010), (0.22, 0.0030), (0.32, 0.0022), (0.62, 0.0042), (0.92, 0.0030), (1.0, 0.0014), (1.0, -0.0030)]
        rings = []
        for share, grow in profile:
            ring = []
            for index, (s, _) in enumerate(self.around):
                low, high = curve(UNDERSIDE, s), curve(MIDSOLE, s)
                flare = 0.0025 * (1.0 - share) * (1.0 if s < 0.3 else 0.5)
                ring.append(self.outline_point(index, low + (high - low) * share, grow + flare))
            rings.append(self.vertices(ring))
        self.rings(rings, UV_MIDSOLE, [0.0, 0.08, 0.24, 0.32, 0.62, 0.90, 0.97, 1.0])
        # The underside, across from the outside to the inside
        u0, u1, v0, v1 = UV_OUTSOLE
        half = AROUND // 2
        for i in range(half - 1):
            corners = [i, i + 1, AROUND - 2 - i, AROUND - 1 - i]
            uvs = []
            for corner in corners:
                s, side = self.around[corner]
                uvs.append((u0 + (u1 - u0) * s, (v0 + v1) / 2.0 + (v1 - v0) * 0.9 * self.outline(s, side) / WIDTH))
            self.face([rings[0][c] for c in corners], uvs)

    def _upper(self):
        rings = []
        for row in range(UPPER_ROWS):
            share = row / (UPPER_ROWS - 1)
            ring = []
            for index, (s, side) in enumerate(self.around):
                foot = self.outline_point(index, curve(MIDSOLE, s) - 0.003, -0.0015)
                top = self.opening(curve(OPENING_FROM, s), side)
                # Up the wall first, then over the foot: steeply at the toe, more slanted at the instep
                angle = share * math.pi / 2.0
                slanted = 0.45 * math.exp(-(((s - 0.5) / 0.2) ** 2))
                inward = (1.0 - math.cos(angle)) * (1.0 - slanted) + share * slanted
                upward = math.sin(angle) * (1.0 - slanted) + share * slanted
                point = foot.lerp(top, inward)
                point.z = foot.z + (top.z - foot.z) * upward
                if s < 0.3:
                    # The heel bulges around the heel bone and draws in at the collar
                    out = (foot - self.place(0.16, 0.0, 0.0)) * Vector((1.0, 1.0, 0.0))
                    point += out.normalized() * 0.0045 * math.sin(math.pi * min(share * 1.25, 1.0)) * (1.0 - s / 0.3)
                ring.append(self.clear(point))
            rings.append(ring)
        for _ in range(2):
            rings[1:-1] = [
                [ring[i] * 0.5 + (ring[i - 1] + ring[(i + 1) % AROUND] + below[i] + above[i]) * 0.125 for i in range(AROUND)]
                for below, ring, above in zip(rings, rings[1:-1], rings[2:])
            ]
        self.edge = rings[-1]
        # The padded edge rolls over into the lining
        self.middle = [self.place(s, curve(MIDDLE, s) * WIDTH * 0.5, 0.0) for s in (curve(OPENING_FROM, a) for a, _ in self.around)]
        lining = []
        for inside, down in ((0.0018, -0.0016), (0.0042, 0.0004), (0.0050, 0.016)):
            ring = []
            for point, middle in zip(self.edge, self.middle):
                inward = Vector((middle.x - point.x, middle.y - point.y, 0.0))
                ring.append(point + inward.normalized() * min(inside, inward.length * 0.6) - UP * down)
            lining.append(ring)
        made = [self.vertices(ring) for ring in rings]
        self.rings(made, UV_UPPER)
        self.rings([made[-1]] + [self.vertices(ring) for ring in lining], UV_LINING)

    def _throat(self, s, across, lift):
        """A point over the throat at `s`, `across` (share of half its width) and `lift` above its edges."""
        left, right = self.opening(s, 1.0), self.opening(s, -1.0)
        point = right.lerp(left, (across + 1.0) / 2.0)
        point.z += lift + 0.0035 * (1.0 - min(abs(across), 1.0) ** 2)
        return point

    def _tongue(self):
        rows = []
        for row in range(10):
            share = row / 9.0
            line = []
            for column in range(7):
                across = column / 3.0 - 1.0
                if share < 0.75:
                    s = 0.675 + (0.36 - 0.675) * share / 0.75
                    point = self._throat(s, across * 1.12, -0.0030)
                else:
                    # Its end stands up in front of the shin
                    up = (share - 0.75) / 0.25
                    base = self._throat(0.36, 0.0, -0.0030)
                    half = 0.0245 * (1.0 - 0.18 * up ** 3)
                    point = base + self.across * (across * half) + UP * (0.026 * up - 0.004 * across ** 2 * (0.5 + up)) - self.ahead * (0.013 * up + 0.006 * across ** 2)
                line.append(self.clear(point, 0.004))
            rows.append(line)
        made = [self.vertices(line) for line in rows]
        self.strip([line[::-1] for line in made], UV_TONGUE)

    def _ribbon(self, points, normals, width):
        """A lace along `points`, lying flat across `normals`."""
        rows = []
        for i, point in enumerate(points):
            tangent = (points[min(i + 1, len(points) - 1)] - points[max(i - 1, 0)]).normalized()
            across = tangent.cross(normals[i]).normalized()
            up = across.cross(tangent).normalized()
            rows.append(self.vertices([point + across * (width / 2.0 * c) + up * (0.0011 * (1.0 - c * c)) for c in (-1.0, -0.45, 0.45, 1.0)]))
        self.strip(rows, UV_LACES)

    def _laces(self):
        normal = (self.ahead * 0.5 + UP).normalized()
        places = [0.625 + (0.385 - 0.625) * i / (LACE_ROWS - 1) for i in range(LACE_ROWS)]
        step = places[1] - places[0]
        for row, s in enumerate(places):
            # The lowest lace runs straight across, the others cross on their way up
            for lead in ((1.0,) if row == 0 else (1.0, -1.0)):
                points = []
                for i in range(9):
                    t = i / 8.0 * 2.0 - 1.0
                    at = s if row == 0 else s - step * (0.5 - 0.5 * t)
                    half = curve(OPENING_WIDTH, at)
                    reach = t * lead * (1.0 + 0.0065 / half)
                    # Down into the eyelets at its ends, over the other lace in the middle
                    lift = 0.0030 - 0.0045 * abs(t) ** 6 + (0.0014 if lead > 0.0 else 0.0) * (1.0 - t * t)
                    points.append(self._throat(at, reach, lift))
                self._ribbon(points, [normal] * len(points), LACE_WIDTH)
        # The bow: a knot, two loops and two ends, falling to the sides
        knot = self._throat(places[-1] + 0.004, 0.0, 0.0065)
        wrap = [knot + self.ahead * (0.0045 * math.cos(a)) + UP * (0.0030 * math.sin(a)) for a in (math.pi * (1.15 - 1.3 * i / 5.0) for i in range(6))]
        self._ribbon(wrap, [self.ahead * math.cos(a) + UP * math.sin(a) for a in (math.pi * (1.15 - 1.3 * i / 5.0) for i in range(6))], 0.0075)
        for side in (1.0, -1.0):
            loop, end = [], []
            for i in range(13):
                angle = i / 12.0 * 2.0 * math.pi
                out = 0.019 * (1.0 - math.cos(angle))
                loop.append(knot + self.across * (side * out) + self.ahead * (0.0085 * math.sin(angle) + out * 0.25) + UP * (0.0015 - 0.62 * out * (out / 0.03) + 0.0012 * math.cos(angle)))
            for i in range(8):
                t = i / 7.0
                end.append(knot + self.across * (side * 0.030 * t) + self.ahead * (0.026 * t + 0.004 * math.sin(t * 5.0)) + UP * (0.001 - 0.021 * t * t))
            for points in (loop, end):
                points = [self._above_upper(p) for p in points]
                self._ribbon(points, [normal] * len(points), LACE_WIDTH * 0.85)

    def _above_upper(self, point):
        """`point` kept 2 mm above the upper beside the throat."""
        return self.clear(point, SKIN_GAP + 0.0065)


def tennis_shoes(tree, points):
    """The pair of shoes on the feet, whose skin is `tree` (a BVH tree) with the `points` of the feet up to
    the ankles, as an object."""
    bm = bmesh.new()
    uv = bm.loops.layers.uv.new("UVMap")
    for side in (1.0, -1.0):
        Shoe(bm, uv, tree, [p for p in points if p.x * side > 0.0], side).build()
    bm.normal_update()
    mesh = bpy.data.meshes.new("shoes")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("shoes", mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj
