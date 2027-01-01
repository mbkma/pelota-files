# Makes what players are recognized by on a generated body (see generate_players.py): hair, eyebrows and
# beards of strand cards (strips of painted strands, see make_hair_textures.py), caps, headbands and chains.
# What each player gets is in the tables of player_looks.py.
#
# Everything on the head is placed in head coordinates around the middle of the skull at the height of the
# brows: the azimuth (degrees: 0 the face, 90 the ears, 180 the back of the head; positive to the player's
# left) and the elevation (degrees above that height). Lengths are in meters on a head of average size.

import math
import random

import bmesh
import bpy
from mathutils import Matrix, Vector, noise
from mathutils.bvhtree import BVHTree

UP = Vector((0.0, 0.0, 1.0))
## Height (m) from the mouth to the eyes of an average head, which the lengths are made for
MOUTH_TO_EYES = 0.075
## The hairline: elevation by azimuth (both sides alike). The dip at 74 are the sideburns, the rise after
## it leaves the ears free.
HAIRLINE = {0: 36, 20: 37, 38: 36, 52: 28, 62: 16, 70: -12, 76: -20, 82: -2, 100: 0, 112: -16, 130: -34, 180: -42}
## Resolution of the scalp shell (around, up)
SHELL_GRID = (140, 26)
## How much of the height of the hair the shell fills, under the locks
SHELL_SHARE = 0.72
LOCK_RINGS = 6
## How many more locks than a style asks for
LOCK_DENSITY = 1.7
## Columns of the strand texture (see make_hair_textures.py), and those of the kinds of hair
STRAND_COLUMNS = 8
STRAIGHT, WAVY, FRIZZY, SOLID = (0, 1, 1, 2, 3), (4, 4, 5, 2), (5, 6, 6), 7
## The headband: elevation of its middle at the face and at the back of the head, its width and thickness (m)
BAND = {"front": 30.0, "back": -14.0, "width": 0.050, "thickness": 0.0035}
## The cap: elevation of its rim at the face and at the back, how far it stands off the hair (m)
CAP = {"front": 30.0, "back": -8.0, "offset": 0.005}
## Points around the crown of the cap and up to its top, and the room (m) between its top and the hair
CROWN_GRID = (180, 30)
CROWN_ROOM = 0.023
## The brim: how far it reaches out (m), how far it goes down on the way (m per m) and at its sides (m), and the
## angle from its middle to where it ends at the crown (degrees)
BRIM_LENGTH = 0.079
BRIM_SLOPE = 0.20
BRIM_CURVE = 0.034
BRIM_HALF_ANGLE = 62.0
## Beard cards per square meter of skin fully covered by the beard, and brow cards per brow
BEARD_CARDS = 130000
BROW_CARDS = 210
## The opening above the strap at the back of the cap: half its width (degrees), where it starts and its
## height (shares of the way from the rim to the top)
CAP_OPENING = {"half_angle": 27.0, "start": 0.17, "height": 0.34}


def smoothstep(value, low, high):
    share = max(0.0, min(1.0, (value - low) / (high - low)))
    return share * share * (3.0 - 2.0 * share)


def interpolate(keys, value):
    """The value at `value` of the curve through `keys` ({position: value}), eased between them."""
    positions = sorted(keys)
    if value <= positions[0]:
        return keys[positions[0]]
    for a, b in zip(positions, positions[1:]):
        if value <= b:
            return keys[a] + (keys[b] - keys[a]) * smoothstep(value, a, b)
    return keys[positions[-1]]


class Head:
    """The head of the basemesh `body` with its shape, before anything is hidden under clothes."""

    def __init__(self, body):
        shown = {modifier: modifier.show_viewport for modifier in body.modifiers}
        for modifier in body.modifiers:
            modifier.show_viewport = False
        depsgraph = bpy.context.evaluated_depsgraph_get()
        mesh = bpy.data.meshes.new_from_object(body.evaluated_get(depsgraph))
        for modifier, visible in shown.items():
            modifier.show_viewport = visible
        self.points = [vertex.co.copy() for vertex in mesh.vertices]
        self.members = {}
        for vertex in body.data.vertices:
            for element in vertex.groups:
                if element.weight > 0.5:
                    self.members.setdefault(body.vertex_groups[element.group].name, set()).add(vertex.index)
        skin = self.members["body"]
        ears = self.members["ears"]
        faces = [tuple(p.vertices) for p in mesh.polygons if all(v in skin for v in p.vertices)]
        self.skin = BVHTree.FromPolygons(self.points, faces)
        ## The skin without the ears, which the hair and the headband lie on
        self.skull = BVHTree.FromPolygons(self.points, [f for f in faces if not any(v in ears for v in f)])
        self.eyes = [self.middle("helper-r-eye"), self.middle("helper-l-eye")]
        self.mouth = self.middle("lips")
        self.ear_height = self.middle("ears").z
        self.neck = self.middle("joint-neck")
        self.neck_base = self.middle("joint-head")
        self.jaw = self.middle("joint-jaw")
        eye_height = (self.eyes[0].z + self.eyes[1].z) / 2.0
        self.scale = (eye_height - self.mouth.z) / MOUTH_TO_EYES
        self.center = Vector((0.0, self.middle("ears").y - 0.01, eye_height + 0.03 * self.scale))

    def middle(self, group):
        points = [self.points[i] for i in self.members[group]]
        return sum(points, Vector()) / len(points)

    def direction(self, azimuth, elevation):
        a, e = math.radians(azimuth), math.radians(elevation)
        return Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)))

    def angles(self, point):
        d = point - self.center
        return math.degrees(math.atan2(d.x, -d.y)), math.degrees(math.atan2(d.z, math.hypot(d.x, d.y)))

    def radius(self, azimuth, elevation):
        direction = self.direction(azimuth, elevation)
        hit = self.skull.ray_cast(self.center + direction * 0.4, -direction)[0]
        # Through the hole the ear leaves the ray hits the far side
        if hit is None or (hit - self.center).dot(direction) < 0.04:
            return None
        return (hit - self.center).length

    def surface(self, azimuth, elevation):
        """The point on the head in that direction; over the ears between the skin around them."""
        radius = self.radius(azimuth, elevation)
        if radius is None:
            around = [self.radius(azimuth + s, elevation + t) for s in (-24, -14, 14, 24) for t in (0, 8)]
            around = [r for r in around if r is not None]
            radius = sum(around) / len(around) if around else 0.085
        return self.center + self.direction(azimuth, elevation) * radius


class Shape:
    """Collects the vertices and faces of a mesh, with each vertex's shade (vertex color), and the UV and normal
    where given."""

    def __init__(self):
        self.vertices, self.faces, self.shades, self.uvs, self.normals = [], [], [], [], []

    def add(self, point, shade=1.0, uv=(0.0, 0.0), normal=None):
        self.vertices.append(point)
        self.shades.append(shade)
        self.uvs.append(uv)
        self.normals.append(normal)
        return len(self.vertices) - 1

    def bridge(self, a, b, closed=True):
        count = len(a)
        for i in range(count if closed else count - 1):
            n = (i + 1) % count
            self.faces.append((a[i], a[n], b[n], b[i]))

    def card(self, rows, column, tone, rng):
        """A strip of strands: `rows` of (left, right, normal, shade) from the root to the tip, showing a
        `column` of the texture (strands.png, or hairs.png for brows and beards)."""
        left, right = (column + 0.03) / STRAND_COLUMNS, (column + 0.97) / STRAND_COLUMNS
        if rng.random() < 0.5:
            left, right = right, left
        previous = None
        for index, (a, b, normal, shade) in enumerate(rows):
            v = 0.01 + 0.98 * index / (len(rows) - 1)
            color = (shade, 1.0, tone)
            current = (self.add(a, color, (left, v), normal), self.add(b, color, (right, v), normal))
            if previous:
                self.faces.append((previous[0], previous[1], current[1], current[0]))
            previous = current

    def to_object(self, name, rig, bone="head"):
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata([tuple(v) for v in self.vertices], [], self.faces)
        mesh.shade_smooth()
        layer = mesh.uv_layers.new(name="UVMap")
        for loop in mesh.loops:
            layer.data[loop.index].uv = self.uvs[loop.vertex_index]
        colors = mesh.color_attributes.new("Color", "FLOAT_COLOR", "POINT")
        for index, shade in enumerate(self.shades):
            value = shade if isinstance(shade, tuple) else (shade, 1.0, 0.5)
            colors.data[index].color = (*value, 1.0)
        if any(n is not None for n in self.normals):
            own = [tuple(vertex.normal) for vertex in mesh.vertices]
            mesh.normals_split_custom_set_from_vertices([tuple(n) if n is not None else own[i] for i, n in enumerate(self.normals)])
        obj = bpy.data.objects.new(name, mesh)
        bpy.context.scene.collection.objects.link(obj)
        obj.vertex_groups.new(name=bone).add(range(len(mesh.vertices)), 1.0, "REPLACE")
        obj.parent = rig
        obj.modifiers.new("Armature", "ARMATURE").object = rig
        return obj


# Hair ----------------------------------------------------------------------------------------------


class Hair:
    """The hair of a `style` (see player_looks.py) on `head`, under the headband or cap worn over it."""

    def __init__(self, head, style, band=None, cap=None, seed=1):
        self.head, self.style = head, style
        self.band, self.cap = band, cap
        self.random = random.Random(seed)
        self.hairline = dict(HAIRLINE)
        self.hairline.update(style.get("hairline", {}))
        self.shape = Shape()
        ## Where the tail of a ponytail runs, from the tie to its tip, and how far down it (0 to 1) each of its
        ## vertices lies
        self.tail_way, self.tail_shares = [], {}

    def build(self):
        if "shaved" in self.style:
            return None
        self._shell()
        for layer in self.style.get("locks", ()):
            self._locks(layer)
        if "bun" in self.style:
            self._bun(self.style["bun"])
        if "tail" in self.style:
            self._tail(self.style["tail"])
        if "hoop" in self.style:
            self._hoop(self.style["hoop"])
        return self.shape

    def line(self, azimuth):
        """Where the hair starts that is more than shaved: the hairline, or the upper end of a fade."""
        return max(self._hairline(azimuth), self.style.get("fade", -90.0))

    def _hairline(self, azimuth):
        return interpolate(self.hairline, abs((azimuth + 180.0) % 360.0 - 180.0))

    def stubble(self, point):
        """Density of the hair cut to the skin at a point of the scalp: growing up a fade, and full under the
        hair, so no skin shows through it."""
        azimuth, elevation = self.head.angles(point)
        start = self._hairline(azimuth)
        density = smoothstep(elevation, start - 3.0, start + 3.0)
        # Above the forehead the hairline is higher than the fade: all of it is under the hair.
        if start < self.style.get("fade", -90.0):
            density *= 0.30 + 0.70 * smoothstep(elevation, start, self.style["fade"])
        return density * self.style.get("shaved", 1.0)

    def thickness(self, azimuth, elevation):
        """How far (m) the shell stands off the scalp: the style's thickness on top and at the sides,
        running out to the hairline, held down by a headband or cap."""
        top, side = self.style.get("top", 0.012), self.style.get("sides", 0.006)
        front = 1.0 - smoothstep(abs((azimuth + 180.0) % 360.0 - 180.0), 30.0, 110.0)
        value = side + (top - side) * smoothstep(elevation, 18.0, 52.0)
        value += self.style.get("quiff", 0.0) * front * smoothstep(elevation, 30.0, 55.0) * (1.0 - smoothstep(elevation, 60.0, 90.0))
        edge = smoothstep(elevation - self.line(azimuth), -2.0, self.style.get("edge", 14.0))
        value *= 0.12 + 0.88 * edge
        pressed = self.pressed(azimuth, elevation)
        return (value * (1.0 - pressed) + min(value, 0.003) * pressed) * self.head.scale

    def pressed(self, azimuth, elevation):
        if self.cap:
            return smoothstep(elevation - rim(self.cap, azimuth), -10.0, 0.0)
        if self.band:
            return 1.0 - smoothstep(abs(elevation - rim(self.band, azimuth)), 9.0, 20.0)
        return 0.0

    def _shell(self):
        around, rows = SHELL_GRID
        strands, depth = self.style.get("strands", 26), self.style.get("strand_depth", 0.75)
        comb = self.style.get("comb", {"crown": 1.0})
        rings = []
        for row in range(rows):
            ring = []
            for i in range(around):
                azimuth = i * 360.0 / around
                line = self.line(azimuth)
                share = row / (rows - 1)
                elevation = line + (88.0 - line) * share
                base = self.head.surface(azimuth, elevation)
                normal = (base - self.head.center).normalized()
                # Grooves along the direction the hair is combed in
                across = self._comb(base, normal, comb).cross(normal)
                position = base - self.head.center
                wave = noise.noise(across.normalized() * position.dot(across.normalized()) * strands * 4.0 + position * 9.0)
                groove = 1.0 + depth * wave
                bumps = self.style.get("bumps", 0.0)
                if bumps:
                    groove += bumps * noise.noise(position * 130.0)
                height = self.thickness(azimuth, elevation) * max(groove, 0.1) * SHELL_SHARE
                # The strands run up the scalp, mirrored back and forth over the texture's solid column
                across_column = abs((i / 5.0) % 2.0 - 1.0)
                uv = ((SOLID + 0.03 + 0.94 * across_column) / STRAND_COLUMNS, share * 0.9)
                # Thinning out into the hairline
                density = smoothstep(row, 0.0, 3.5) if row else 0.0
                shade = self.style.get("root", 0.55) + 0.15 * wave
                ring.append(self.shape.add(base + normal * (height + 0.0006), (shade, density, 0.5), uv))
            rings.append(ring)
        for a, b in zip(rings, rings[1:]):
            self.shape.bridge(a, b)
        self.shape.faces.append(tuple(rings[-1]))

    def _comb(self, point, normal, comb):
        """The direction hair at `point` is combed in, along the scalp: the weighted sum of directions."""
        crown = self.head.center + Vector((0.0, 0.03, 0.09))
        side = 1.0 if point.x >= self.style.get("part", 0.0) else -1.0
        directions = {
            "forward": Vector((0.0, -1.0, 0.0)), "back": Vector((0.0, 1.0, 0.0)), "down": Vector((0.0, 0.0, -1.0)),
            "up": UP, "left": Vector((1.0, 0.0, 0.0)), "right": Vector((-1.0, 0.0, 0.0)),
            "crown": (point - crown).normalized(), "part": Vector((side, 0.0, 0.0)),
        }
        if "tail" in self.style:
            directions["tie"] = (self._tie() - point).normalized()
        # At the crown itself, where the directions part, all hair lies the same way
        whorl = 1.0 - smoothstep((point - crown).length, 0.015, 0.045)
        total = sum((directions[name] * weight for name, weight in comb.items()), Vector())
        total = total.normalized() * (1.0 - whorl) + Vector((0.5, 0.6, -0.1)) * whorl if total.length > 1e-4 else Vector((0.5, 0.6, 0.0))
        total -= normal * total.dot(normal)
        return total.normalized() if total.length > 1e-4 else normal.orthogonal().normalized()

    def _locks(self, layer):
        """Locks, each of a few cards of strands, growing from a region of the scalp (see player_looks.py)."""
        low, high = layer.get("elevation", (-60.0, 90.0))
        near, far = layer.get("azimuth", (0.0, 180.0))
        count, placed, index = int(layer["count"] * LOCK_DENSITY), 0, 0
        roots = []
        while placed < count and index < count * 30:
            # Evenly spread over the sphere
            index += 1
            z = 1.0 - 2.0 * ((index * 0.6180339887) % 1.0)
            azimuth = self.random.uniform(-180.0, 180.0)
            elevation = math.degrees(math.asin(z))
            limit = max(low, self.line(azimuth) + layer.get("inset", 3.0))
            if not (limit <= elevation <= high and near <= abs(azimuth) <= far):
                continue
            if "hoop" in layer and (self._tilt(azimuth, elevation) > self.style["hoop"]["elevation"]) != (layer["hoop"] == "behind"):
                continue
            if self.cap:
                # Under the brim more room, as it lies close to the head
                aside = abs((azimuth + self.cap["turn"] + 180.0) % 360.0 - 180.0)
                if elevation > rim(self.cap, azimuth) - (12.0 if aside < BRIM_HALF_ANGLE + 8.0 else 5.0):
                    continue
            if self.band:
                # At the face the hair above the band must not fall over it
                above = elevation - rim(self.band, azimuth)
                if abs(above) < 11.0 or (0.0 < above < 26.0 and abs(azimuth) < 80.0):
                    continue
            spacing = layer.get("spacing", 0.0) * LOCK_DENSITY ** -0.5
            root = self.head.surface(azimuth, elevation)
            if any((root - other).length < spacing for other in roots):
                continue
            roots.append(root)
            placed += 1
            self._lock(root, azimuth, elevation, layer)

    def _lock(self, root, azimuth, elevation, layer):
        rng, scale = self.random, self.head.scale
        normal = (root - self.head.center).normalized()
        direction = self._comb(root, normal, layer.get("comb", self.style.get("comb", {"crown": 1.0})))
        turn = math.radians(rng.gauss(0.0, layer.get("mess", 12.0)))
        direction = Matrix.Rotation(turn, 3, normal) @ direction
        lift = layer.get("lift", 0.2) * rng.uniform(0.7, 1.3)
        heading = (direction * (1.0 - lift) + normal * lift).normalized()
        length = layer["length"] * rng.uniform(0.75, 1.2) * scale
        width = layer.get("width", 0.014) * rng.uniform(0.8, 1.2) * scale
        flat = layer.get("flat", 0.45)
        gravity, curl, hug = layer.get("gravity", 0.0), layer.get("curl", 0.0), layer.get("hug", 0.0)
        wave, wave_size = layer.get("waves", 0.0), layer.get("wave_size", 0.008) * scale
        phase, spin = rng.uniform(0.0, 6.28), rng.choice((-1.0, 1.0))
        rings_count = max(layer.get("rings", LOCK_RINGS), 2)
        point = root + normal * self.thickness(azimuth, elevation) * layer.get("sink", 0.55)
        # Even hair: the locks differ little and are shaded as one surface
        even = self.style.get("even", 0.0)
        shade, tone = 1.0 + (rng.uniform(0.86, 1.08) - 1.0) * (1.0 - even), rng.random()
        cards = [self._strip(layer, width, rng) for _ in range(layer.get("cards", 4))]
        for ring in range(rings_count):
            share = ring / (rings_count - 1)
            location, skin_normal, _, _ = self.head.skull.find_nearest(point)
            outward = (point - self.head.center).normalized()
            if skin_normal.dot(outward) < 0.2:
                skin_normal = outward
            across = heading.cross(skin_normal)
            across = across.normalized() if across.length > 1e-3 else heading.orthogonal().normalized()
            upward = across.cross(heading).normalized()
            offset = Vector()
            if wave:
                angle = phase + share * wave * 6.283
                offset = (across * math.cos(angle) * spin + upward * math.sin(angle) * 0.7) * wave_size * smoothstep(share, 0.0, 0.3)
            # A lock gathers toward its tip
            spread = 1.0 - layer.get("gather", 0.45) * share
            outside = (skin_normal * 0.55 + upward * 0.6 * (1.0 - even) + outward * 0.35).normalized()
            for strip in cards:
                middle = point + offset * strip["wave"] + across * strip["across"] * spread + upward * (strip["up"] * (0.4 + share))
                middle += (across * math.sin(phase + strip["turn"] + share * 4.0) + upward * math.cos(strip["turn"] * 2.0 + share * 3.0)) * layer.get("frizz", 0.0015) * share * scale
                tilt = across * math.cos(strip["tilt"]) + upward * math.sin(strip["tilt"])
                half = strip["half"] * (0.75 + 0.25 * smoothstep(share, 0.0, 0.3))
                normal_here = (outside + across * 0.35 * (1.0 - even) * strip["across"] / width).normalized()
                strip["rows"].append((middle - tilt * half, middle + tilt * half, normal_here, shade * (1.0 + (strip["shade"] - 1.0) * (1.0 - even)) * (1.0 - 0.38 * (1.0 - 0.6 * even) * (1.0 - smoothstep(share, 0.0, 0.55)))))
            # On to the next ring: along the scalp, down with the gravity, around with the curl
            step = length / (rings_count - 1)
            heading = (heading - UP * gravity * 0.3).normalized()
            if curl:
                heading = Matrix.Rotation(-curl * step / 0.02 * 0.35, 3, across) @ heading
            point = point + heading * step
            location, skin_normal, _, _ = self.head.skull.find_nearest(point)
            if location is not None:
                # Above the shell, by the layer's clearance
                below = self.head.angles(point)
                clearance = layer.get("clearance", 0.003) * scale
                if below[1] > self.line(below[0]):
                    clearance += self.thickness(*below)
                height = (point - location).dot(skin_normal)
                if height < clearance:
                    point += skin_normal * (clearance - height)
                elif hug:
                    point -= skin_normal * (height - clearance) * hug
        for strip in cards:
            self.shape.card(strip["rows"], rng.choice(self.style.get("strand", STRAIGHT)), tone, rng)

    @staticmethod
    def _strip(layer, width, rng):
        """How one of the cards of a lock lies in it."""
        return {
            "rows": [], "across": rng.uniform(-0.5, 0.5) * width, "up": rng.uniform(-0.12, 0.22) * width,
            "half": rng.uniform(0.32, 0.55) * width, "tilt": rng.gauss(0.0, layer.get("tilt", 0.35)),
            "wave": rng.uniform(0.7, 1.25), "turn": rng.uniform(0.0, 6.28), "shade": rng.uniform(0.85, 1.12),
        }

    def _tilt(self, azimuth, elevation):
        """How far (degrees) a place on the head is turned back from the face, over the top of it."""
        out = self.head.direction(azimuth, elevation)
        return math.degrees(math.atan2(out.z, -out.y)) % 360.0

    def _hoop(self, spec):
        """A thin band over the top of the head from ear to ear, that holds the hair back."""
        front, half = self.head.direction(0.0, spec["elevation"]), spec["width"] * 0.5 * self.head.scale
        rows = []
        for step in range(41):
            angle = math.radians(spec["ends"] + (180.0 - 2.0 * spec["ends"]) * step / 40.0)
            out = Vector((math.cos(angle), 0.0, 0.0)) + front * math.sin(angle)
            azimuth, elevation = self.head.angles(self.head.center + out)
            middle = self.head.surface(azimuth, elevation) + out * (self.thickness(azimuth, elevation) + spec["height"] * self.head.scale)
            along = Vector((-math.sin(angle), 0.0, 0.0)) + front * math.cos(angle)
            across = along.cross(out).normalized()
            uv = ((SOLID + 0.5) / STRAND_COLUMNS, 0.3)
            rows.append([self.shape.add(middle + across * side * half + out * rise, (spec["shade"], 1.0, 0.5), uv)
                for side, rise in ((-1.0, -0.004), (-0.8, 0.0006), (0.8, 0.0006), (1.0, -0.004))])
        for a, b in zip(rows, rows[1:]):
            for i in range(3):
                self.shape.faces.append((a[i], a[i + 1], b[i + 1], b[i]))

    def _bun(self, spec):
        """Long hair tied together at the back of the head: strands wound around a knot."""
        rng, scale = self.random, self.head.scale
        out = self.head.direction(180.0, spec["elevation"])
        center = self.head.surface(180.0, spec["elevation"]) + out * (spec["size"] * 0.75 + self.style.get("top", 0.01)) * scale
        for _ in range(spec.get("cards", 130)):
            axis = Vector([rng.gauss(0.0, 1.0) for _ in range(3)]).normalized()
            side = axis.orthogonal().normalized()
            forward = axis.cross(side)
            radius, start = spec["size"] * rng.uniform(0.55, 1.0) * scale, rng.uniform(0.0, 6.28)
            loose = rng.uniform(0.0, 0.35)
            rows = []
            for ring in range(8):
                share = ring / 7.0
                angle = start + share * 3.6
                normal = side * math.cos(angle) + forward * math.sin(angle)
                middle = center + normal * radius * (1.0 + loose * share) + axis * 0.004 * math.sin(share * 5.0)
                rows.append((middle - axis * 0.006 * scale, middle + axis * 0.006 * scale, normal, 0.7 + 0.35 * rng.random()))
            self.shape.card(rows, rng.choice(self.style.get("strand", STRAIGHT)), rng.random(), rng)


    def _tie(self):
        """Where the hair of a ponytail is tied together."""
        elevation = self.style["tail"]["elevation"]
        return self.head.surface(180.0, elevation) + self.head.direction(180.0, elevation) * 0.016 * self.head.scale

    def _tail(self, spec):
        """The tail of a ponytail: strands falling from the tie in an arc, which the game swings (see cloth_fit.hang_tail)."""
        rng, scale = self.random, self.head.scale
        heading = (self.head.direction(180.0, spec["elevation"]) + UP * 0.15).normalized()
        point, rings = self._tie(), 12
        step = spec["length"] * scale / (rings - 1)
        for _ in range(rings):
            self.tail_way.append(point.copy())
            heading = (heading - UP * spec.get("gravity", 0.42)).normalized()
            point = point + heading * step
        side = Vector((1.0, 0.0, 0.0))
        for _ in range(spec.get("cards", 170)):
            # Where in the round of the tail the strands lie, how long they are and how they wave
            angle, out = rng.uniform(0.0, 6.283), math.sqrt(rng.random())
            reach, phase = rng.uniform(0.72, 1.0), rng.uniform(0.0, 6.283)
            rows, shares = [], []
            for ring in range(rings):
                share = reach * ring / (rings - 1)
                place = share * (rings - 1)
                index = min(int(place), rings - 2)
                middle = self.tail_way[index].lerp(self.tail_way[index + 1], place - index)
                along = (self.tail_way[index + 1] - self.tail_way[index]).normalized()
                up = side.cross(along).normalized()
                # Tight at the tie, full below it and thin at the tip
                size = spec["size"] * scale * (0.34 + 0.66 * smoothstep(share, 0.0, 0.3)) * (1.0 - 0.72 * smoothstep(share, 0.45, 1.0))
                normal = side * math.cos(angle) + up * math.sin(angle)
                wave = spec.get("waves", 0.0) * 0.006 * math.sin(phase * 0.3 + share * 11.0) * scale * smoothstep(share, 0.05, 0.4)
                middle = middle + normal * size * out + side * wave + up * wave * 0.5
                across = along.cross(normal).normalized() * 0.0065 * scale
                rows.append((middle - across, middle + across, normal, (0.62 + 0.38 * out) * rng.uniform(0.95, 1.05)))
                shares += [share, share]
            first = len(self.shape.vertices)
            self.shape.card(rows, rng.choice(self.style.get("strand", STRAIGHT)), rng.random(), rng)
            self.tail_shares.update({first + i: share for i, share in enumerate(shares)})
        self._hair_tie(spec)

    def _hair_tie(self, spec):
        """The elastic around the root of the tail."""
        along = (self.tail_way[1] - self.tail_way[0]).normalized()
        side = Vector((1.0, 0.0, 0.0))
        up, radius, thick = side.cross(along).normalized(), spec["size"] * 0.42 * self.head.scale, 0.0035 * self.head.scale
        rows = []
        for i in range(16):
            out = side * math.cos(i * math.pi / 8.0) + up * math.sin(i * math.pi / 8.0)
            middle = self.tail_way[0] + along * 0.003 + out * radius
            rows.append([self.shape.add(middle + (out * math.cos(t) + along * math.sin(t)) * thick, (0.25, 1.0, 0.5), ((SOLID + 0.5) / STRAND_COLUMNS, 0.3))
                for t in (k * math.pi / 4.0 for k in range(8))])
        for a, b in zip(rows, rows[1:] + rows[:1]):
            self.shape.bridge(a, b)


# Headwear ------------------------------------------------------------------------------------------


def rim(spec, azimuth):
    """Elevation of the headband's middle or the cap's rim at an azimuth; a cap worn backward turns."""
    share = (1.0 - math.cos(math.radians(azimuth + spec.get("turn", 0.0)))) / 2.0
    return spec["front"] + (spec["back"] - spec["front"]) * share


def _smooth(values, passes):
    count = len(values)
    for _ in range(passes):
        values = [values[i] * 0.5 + (values[i - 1] + values[(i + 1) % count]) * 0.25 for i in range(count)]
    return values


def headband(head, hair, spec, tails=False):
    """A band around the head over the hair; with `tails` tied into a knot with two loose ends at the back."""
    shape, around = Shape(), 72
    width, thickness = spec["width"] * head.scale, spec["thickness"] * head.scale
    profile = [(-0.5, 0.0), (-0.5, 0.7), (-0.25, 1.0), (0.25, 1.0), (0.5, 0.7), (0.5, 0.0)]
    rows = []
    for across, height in profile:
        radii, directions = [], []
        for i in range(around):
            azimuth = i * 360.0 / around
            elevation = rim(spec, azimuth) + math.degrees(across * width / 0.1)
            under = hair.thickness(azimuth, elevation) if hair and elevation > hair.line(azimuth) else 0.0
            radii.append((head.surface(azimuth, elevation) - head.center).length + under)
            directions.append(head.direction(azimuth, elevation))
        radii = _smooth(radii, 5)
        rows.append([shape.add(head.center + d * (r + 0.001 + thickness * height), 1.0, _cloth_uv(i, around, across * width)) for i, (d, r) in enumerate(zip(directions, radii))])
    for a, b in zip(rows, rows[1:]):
        shape.bridge(a, b)
    if tails:
        back = head.surface(180.0, rim(spec, 180.0)) + Vector((0.0, 0.012, 0.0))
        _ellipsoid(shape, back, (0.013, 0.010, 0.013))
        for side, length in ((-1.0, 0.13), (1.0, 0.11)):
            _ribbon(shape, back, Vector((side * 0.35, 0.45, -0.8)), length, width * 0.75, side)
    return shape


def _cloth_uv(index, around, height):
    """UV of the cloth on the head, in about the size it has on the shirt; mirrored at the back, unseen."""
    return (0.6 * abs(index / around - 0.5), height)


def _ellipsoid(shape, center, radii, around=12, rows=7):
    rings = []
    for row in range(rows):
        e = math.pi * (row / (rows - 1) - 0.5)
        rings.append([
            shape.add(center + Vector((math.cos(e) * math.cos(a) * radii[0], math.cos(e) * math.sin(a) * radii[1], math.sin(e) * radii[2])))
            for a in (6.283185 * i / around for i in range(around))
        ])
    for a, b in zip(rings, rings[1:]):
        shape.bridge(a, b)


def _ribbon(shape, start, heading, length, width, side):
    heading = heading.normalized()
    rows, point = [], start.copy()
    for ring in range(8):
        share = ring / 7.0
        across = heading.cross(Vector((0.0, 1.0, 0.0))).normalized()
        out = heading.cross(across).normalized()
        w = width * (0.35 + 0.65 * smoothstep(share, 0.0, 0.4)) * 0.5
        rows.append([shape.add(point + across * w * s + out * t) for s, t in ((-1, 0), (1, 0), (1, 0.0025), (-1, 0.0025))])
        heading = (heading + Vector((side * 0.05 * math.sin(share * 9.0), 0.08 * math.sin(share * 7.0) - 0.10, -0.25))).normalized()
        point = point + heading * length / 7.0
    for a, b in zip(rows, rows[1:]):
        shape.bridge(a, b)
    shape.faces.append(tuple(rows[-1]))


def cap(head, hair, spec):
    """A cap of six panels: a round crown over the hair with the opening and the strap at its back, and a curved brim on
    the side the cap is turned to."""
    shape = Shape()
    dome = _crown(head, hair, spec)
    around, rows = len(dome[0]), len(dome)
    opening = {}
    rings = []
    # The edge of the cloth is turned in
    for row in range(-1, rows):
        ring = []
        for i in range(around):
            share, azimuth = max(row, 0) / (rows - 1), i * 360.0 / around
            # Points near the edge of the opening are moved onto it
            behind = (azimuth + spec.get("turn", 0.0)) % 360.0 - 180.0
            x = behind / CAP_OPENING["half_angle"]
            y = (share - CAP_OPENING["start"]) / CAP_OPENING["height"]
            distance = math.hypot(x, y)
            if -0.08 < y < 0.08 and abs(x) < 1.0:
                share, distance = CAP_OPENING["start"], 1.0
            elif y > 0.0 and 0.88 < distance < 1.12:
                azimuth += behind / distance - behind
                share, distance = CAP_OPENING["start"] + y / distance * CAP_OPENING["height"], 1.0
            opening[(row + 1, i)] = y > -0.08 and distance <= 1.0
            point = _on_crown(dome, azimuth, share)
            out = (point - head.center).normalized()
            # The seams between the panels: a groove between two rows of stitches that pull the cloth in
            beside = abs((azimuth + 30.0) % 60.0 - 30.0) * math.cos(share * math.pi / 2.0) * 0.0017
            seam = 0.0009 * math.exp(-((beside / 0.0011) ** 2)) - 0.0004 * math.exp(-(((beside - 0.0035) / 0.0018) ** 2))
            point -= out * (seam * head.scale if share < 0.97 else 0.0)
            if row < 0:
                point -= out * 0.004 * head.scale
            ring.append(shape.add(point, 1.0, _crown_uv(azimuth, share, head.scale)))
        rings.append(ring)
    for row, (low, high) in enumerate(zip(rings, rings[1:])):
        for i in range(around):
            n = (i + 1) % around
            if not all(opening[corner] for corner in ((row, i), (row, n), (row + 1, i), (row + 1, n))):
                shape.faces.append((low[i], low[n], high[n], high[i]))
    top = sum((shape.vertices[v] for v in rings[-1]), Vector()) / around
    tip = shape.add(top, 1.0, _crown_uv(0.0, 1.0, head.scale))
    for i in range(around):
        shape.faces.append((rings[-1][i], rings[-1][(i + 1) % around], tip))
    _ellipsoid(shape, top, (0.0065 * head.scale, 0.0065 * head.scale, 0.0028 * head.scale))
    _brim(shape, head, spec, dome)
    return shape


def _crown(head, hair, spec):
    """The points of the crown, in rings from its rim up to its top: a dome that goes up steeply over the forehead and
    falls off roundly behind, nowhere nearer to the hair than spec["offset"]."""
    around, rows = CROWN_GRID
    k = head.scale
    turn = spec.get("turn", 0.0)
    clear = spec["offset"] * k

    def off_head(azimuth, elevation):
        under = hair.thickness(azimuth, elevation) if hair and elevation > hair.line(azimuth) else 0.0
        return (head.surface(azimuth, elevation) - head.center).length + under + clear

    azimuths = [i * 360.0 / around for i in range(around)]
    radii = _smooth([off_head(a, rim(spec, a)) for a in azimuths], 10)
    rims = [head.center + head.direction(a, rim(spec, a)) * r for a, r in zip(azimuths, radii)]
    height = max(off_head(a, 88.0) for a in (0.0, 90.0, 180.0, 270.0)) + CROWN_ROOM * k
    ahead = head.direction(-turn, 0.0)
    top = head.center + UP * height + ahead * 0.008 * k
    rings = []
    for row in range(rows):
        up = row / (rows - 1) * math.pi / 2.0
        ring = []
        for azimuth, low in zip(azimuths, rims):
            toward = 0.5 + 0.5 * math.cos(math.radians(azimuth + turn))
            # The larger the power, the squarer: the front panels stand up
            power = 2.0 / (2.15 + 0.35 * toward)
            flat, high = max(math.cos(up), 0.0) ** power, math.sin(up) ** power
            ring.append(Vector((top.x + (low.x - top.x) * flat, top.y + (low.y - top.y) * flat, low.z + (top.z - low.z) * high)))
        rings.append(ring)
    # Out over the head where it is wider than the dome
    lift = []
    for ring in rings[:-1]:
        row = []
        for point in ring:
            azimuth, elevation = head.angles(point)
            row.append(max(0.0, off_head(azimuth, min(elevation, 88.0)) - (point - head.center).length))
        lift.append(row)
    for _ in range(6):
        lift = [[
            max(value, (row[i - 1] + row[(i + 1) % around] + lift[max(j - 1, 0)][i] + lift[min(j + 1, len(lift) - 1)][i]) * 0.25)
            for i, value in enumerate(row)
        ] for j, row in enumerate(lift)]
    for ring, row in zip(rings, lift):
        for i, value in enumerate(row):
            ring[i] += (ring[i] - head.center).normalized() * value
    return rings


def _on_crown(dome, azimuth, share):
    """The point of the crown at `azimuth`, at the `share` of its way from the rim to the top."""
    around, rows = len(dome[0]), len(dome)
    column, row = azimuth % 360.0 / 360.0 * around, share * (rows - 1)
    i, j = int(column) % around, min(int(row), rows - 2)
    across, up = column - int(column), row - j
    low = dome[j][i].lerp(dome[j][(i + 1) % around], across)
    return low.lerp(dome[j + 1][i].lerp(dome[j + 1][(i + 1) % around], across), up)


def _crown_uv(azimuth, share, scale):
    """UV of the crown as seen from above, unrolled to about the size the cloth has on the shirt: the weave runs on across
    the top instead of closing up in it."""
    away = (1.0 - share) * 0.15 * scale + 0.004 * scale
    return 0.5 + math.sin(math.radians(azimuth)) * away, 0.5 + math.cos(math.radians(azimuth)) * away


def _brim(shape, head, spec, dome):
    """The brim: it follows the rim of the crown, reaches out in a round line and curves down at its sides."""
    k, front = head.scale, -spec.get("turn", 0.0)
    columns, rows = 49, 22
    outward = head.direction(front, 0.0)
    side = head.direction(front + 90.0, 0.0)
    upper, lower = [], []
    for row in range(rows):
        share = row / (rows - 1)
        above, under = [], []
        for column in range(columns):
            t = column / (columns - 1) * 2.0 - 1.0
            base = _on_crown(dome, front + t * BRIM_HALF_ANGLE, 0.012)
            reach = BRIM_LENGTH * k * max(1.0 - abs(t) ** 2.4, 0.0) ** 0.62
            # It starts under the cloth of the crown
            point = base + outward * (reach * share - 0.003 * k)
            point -= UP * (BRIM_SLOPE * reach * share + BRIM_CURVE * k * t * t * math.sin(share * math.pi / 2.0) * (1.0 - t * t * 0.45))
            uv = (0.2 + (point - head.center).dot(side), 0.8 + reach * share)
            # Rows of stitches around it, and the edge bound with cloth
            stitched = 0.0005 if row % 3 == 2 and row < rows - 2 else 0.0
            thick = 0.0016 * (0.55 if row == rows - 1 else 1.0)
            above.append(shape.add(point + UP * (thick - stitched) * k, 1.0, uv))
            under.append(shape.add(point - UP * thick * k, 0.7, uv))
        upper.append(above)
        lower.append(under)
    for sheet in (upper, lower):
        for a, b in zip(sheet, sheet[1:]):
            shape.bridge(a, b, closed=False)
    shape.bridge(upper[-1], lower[-1], closed=False)


# Face ----------------------------------------------------------------------------------------------


def eyebrows(head, spec):
    """The brows, of short cards of a few hairs each (see player_looks.py BROWS)."""
    shape, scale, rng = Shape(), head.scale, random.Random(3)
    for side, eye in zip((-1.0, 1.0), head.eyes):
        for index in range(BROW_CARDS):
            share = (index + rng.random()) / BROW_CARDS
            place = share * 0.93
            width = spec["thick"] * (0.75 + 0.25 * smoothstep(share, 0.0, 0.25)) * (1.0 - 0.72 * smoothstep(share, 0.5, 1.0))
            over = max(-0.5, min(0.5, rng.gauss(0.0, 0.24)))
            point = _on_brow(head, spec, side, eye, place, over * width)
            ahead = _on_brow(head, spec, side, eye, place + 0.07, over * width * 0.8)
            if point is None or ahead is None:
                continue
            normal = head.skin.find_nearest(point)[1]
            along = (ahead - point).normalized()
            # At the inner end the hairs stand up, farther out they lie along the brow, meeting in its middle
            up = 1.5 * (1.0 - smoothstep(share, 0.0, 0.22)) - over * 0.9 + rng.gauss(0.0, 0.12)
            heading = (along + UP * up).normalized()
            length = rng.uniform(0.0075, 0.0105) * scale * (1.0 - 0.3 * share)
            across = heading.cross(normal).normalized() * 0.0015 * scale
            rows = []
            for ring in range(3):
                s = ring / 2.0
                middle = point + heading * length * (s - 0.25)
                near, n = head.skin.find_nearest(middle)[:2]
                middle = near + n * (0.0004 + spec["raise"] * math.sin(s * 2.2) * rng.uniform(0.5, 1.0)) * scale
                heading = (heading + along * 0.35 - UP * 0.10).normalized()
                rows.append((middle - across, middle + across, n, 0.75 + 0.25 * s))
            shape.card(rows, rng.randrange(STRAND_COLUMNS), rng.random(), rng)
    return shape


def _on_brow(head, spec, side, eye, share, over):
    """The point of the skin at `share` of a brow's length, `over` (m) above its middle."""
    x = spec["gap"] + spec["length"] * share
    arch = spec["arch"] * math.sin(math.pi * min(share * 1.15, 1.0) ** 1.4)
    height = spec["height"] + math.tan(math.radians(spec["angle"])) * (x - spec["gap"]) + arch + over
    start = Vector((side * x * head.scale, head.center.y - 0.3, eye.z + height * head.scale))
    return head.skin.ray_cast(start, Vector((0.0, 1.0, 0.0)))[0]


class Beard:
    """Where the beard grows: its density at a point of the skin, for the parts of `spec` (see
    player_looks.py BEARDS)."""

    def __init__(self, head, spec):
        self.head, self.spec = head, spec

    def density(self, point, index=None):
        spec, head, k = self.spec, self.head, self.head.scale
        if not spec or (index is not None and (index in head.members["lips"] or index in head.members["ears"])):
            return 0.0
        side, up = abs(point.x) / k, (point.z - head.mouth.z) / k
        back = (point.y - head.mouth.y) / k
        if back > 0.115 or up > 0.075 or up < -0.085:
            return 0.0
        soft = 0.006
        # Clear of the lips, all around the mouth
        clear = smoothstep((side / 0.0275) ** 2 + ((up + 0.002) / 0.0112) ** 2, 0.85, 1.2) if back < 0.03 else 1.0
        # The mustache: lower and thinner toward its ends, with a dip under the nose
        out = (side / 0.034) ** 2
        lip_top = 0.0215 - 0.013 * out - 0.003 * (1.0 - smoothstep(side, 0.0, 0.006))
        lip = smoothstep(up, -0.004 - 0.008 * out, 0.004) * (1.0 - smoothstep(up, lip_top - 0.004, lip_top)) * (1.0 - smoothstep(side, 0.029, 0.039)) * clear
        # Below the mouth: the chin and along the jaw, up to a line from the mouth's corners to the ears
        cheek = -0.002 + spec.get("cheek", 0.0) + 0.62 * max(back - 0.018, 0.0) + 0.012 * smoothstep(side, 0.030, 0.040)
        below = 1.0 - smoothstep(up, cheek - soft, cheek + soft)
        throat = -0.052 + 0.36 * max(back - 0.02, 0.0)
        above = smoothstep(up, throat - 0.012, throat)
        front = 1.0 - smoothstep(side, 0.026, 0.036)
        jaw = below * above * clear
        chin = jaw * front * (1.0 - smoothstep(back, 0.035, 0.050))
        burns = smoothstep(back, 0.075, 0.085) * (1.0 - smoothstep(back, 0.100, 0.110)) * smoothstep(up, 0.0, 0.02)
        value = max(lip * spec.get("mustache", 0.0), chin * spec.get("chin", 0.0), jaw * spec.get("jaw", 0.0), burns * spec.get("jaw", 0.0))
        return min(value, 1.0)

    def hairs(self, faces, normals):
        """The hairs of a beard longer than stubble, as short cards all over where it grows."""
        length = self.spec.get("length", 0.0) if self.spec else 0.0
        if length <= 0.0:
            return None
        shape, rng, scale = Shape(), random.Random(7), self.head.scale
        for face in faces:
            if len(face) != 4 or max(self.density(self.head.points[i], i) for i in face) < 0.05:
                continue
            corners = [self.head.points[i] for i in face]
            area = ((corners[2] - corners[0]).cross(corners[3] - corners[1])).length / 2.0
            wanted = area * BEARD_CARDS
            for _ in range(int(wanted) + (rng.random() < wanted % 1.0)):
                u, v = rng.random(), rng.random()
                weights = ((1 - u) * (1 - v), u * (1 - v), u * v, (1 - u) * v)
                point = sum((c * w for c, w in zip(corners, weights)), Vector())
                normal = sum((normals[i] * w for i, w in zip(face, weights)), Vector()).normalized()
                density = self.density(point)
                if rng.random() > density:
                    continue
                # Down and a little back, on the upper lip out to the sides
                side = math.copysign(1.0, point.x) * smoothstep(abs(point.x), 0.0, 0.006)
                lip = point.z > self.head.mouth.z and abs(point.x) < 0.034 * scale
                grow = Vector((side * (0.9 if lip else 0.12), 0.0 if lip else 0.18, -0.9))
                heading = grow - normal * grow.dot(normal) + normal * 0.45
                heading = (heading.normalized() + Vector([rng.gauss(0.0, 0.16) for _ in range(3)])).normalized()
                reach = (0.0035 + length) * rng.uniform(0.7, 1.2) * (0.55 + 0.45 * density) * scale
                across = heading.cross(normal).normalized() * 0.0017 * scale
                rows, middle = [], point - normal * 0.0004
                for ring in range(3):
                    rows.append((middle - across, middle + across, (normal + heading * 0.2).normalized(), 0.6 + 0.4 * ring / 2.0))
                    middle = middle + heading * reach / 2.0
                    heading = (heading - normal * 0.30 - UP * 0.15).normalized()
                shape.card(rows, rng.randrange(STRAND_COLUMNS), rng.random(), rng)
        return shape if shape.faces else None


def necklace(head):
    """A chain lying around the base of the neck."""
    shape, around, sides = Shape(), 96, 6
    center = head.neck + Vector((0.0, -0.004, 0.012))
    points = []
    for i in range(around):
        a = 6.283185 * i / around
        direction = Vector((math.sin(a), -math.cos(a), -0.30 * (1.0 + math.cos(a)) / 2.0)).normalized()
        hit = head.skin.ray_cast(center + direction * 0.25, -direction)[0]
        points.append((hit - center).length + 0.003)
    points = _smooth(points, 6)
    rings = []
    for i in range(around):
        a = 6.283185 * i / around
        direction = Vector((math.sin(a), -math.cos(a), -0.30 * (1.0 + math.cos(a)) / 2.0)).normalized()
        middle = center + direction * points[i]
        size = 0.0030 if i % 2 else 0.0018
        rings.append([shape.add(middle + (direction * math.cos(b) + UP * math.sin(b)) * size) for b in (6.283185 * s / sides for s in range(sides))])
    for a, b in zip(rings, rings[1:] + rings[:1]):
        shape.bridge(a, b)
    return shape


def collar(head, shirt):
    """The collar and the button placket of a polo shirt, on the neckline of the mesh `shirt`."""
    shape, around = Shape(), 64
    bm = bmesh.new()
    bm.from_mesh(shirt.data)
    edge = [v.co.copy() for v in bm.verts if v.is_boundary and (v.co - head.neck).length < 0.14 * head.scale]
    surface = BVHTree.FromBMesh(bm)
    bm.free()
    center = sum(edge, Vector()) / len(edge)
    angles = sorted((math.atan2(p.x - center.x, -(p.y - center.y)), p) for p in edge)
    gap = math.radians(4.0)
    rows = []
    for i in range(around + 1):
        # From the front opening all the way around to it again
        angle = (gap + (2.0 * math.pi - 2.0 * gap) * i / around + math.pi) % (2.0 * math.pi) - math.pi
        near = [(math.exp(-((((angle - a + math.pi) % (2.0 * math.pi)) - math.pi) / 0.12) ** 2), p) for a, p in angles]
        total = sum(w for w, _ in near)
        base = sum((p * w for w, p in near), Vector()) / total
        out = Vector((math.sin(angle), -math.cos(angle), 0.0))
        front = smoothstep(math.cos(angle), 0.45, 0.95)
        stand = 0.026 - 0.010 * front
        points = [base - UP * 0.004, base + UP * stand * 0.6 + out * 0.001, base + UP * stand + out * 0.004, base + UP * stand * 0.9 + out * 0.009]
        # The leaf falls over the shirt, longest at its two points in front
        length = 0.036 + 0.026 * front
        for share in (0.35, 0.7, 1.0):
            point = base + UP * stand * (1.0 - share) + out * (0.010 + length * 0.62 * share) - UP * length * 0.55 * share
            point += Vector((math.copysign(0.016, math.sin(angle)), 0.0, 0.0)) * front * share
            hit, normal = surface.find_nearest(point)[:2]
            if normal.dot(out + UP * 0.6) < 0.0:
                normal = -normal
            points.append(hit + normal * max((point - hit).dot(normal), 0.004))
        rows.append(points)
    # Smooth along the neckline, which follows the coarse mesh of the shirt
    for _ in range(3):
        rows = [rows[0]] + [[(a + b * 2.0 + c) / 4.0 for a, b, c in zip(*rows[i - 1 : i + 2])] for i in range(1, around)] + [rows[-1]]
    rows = [[shape.add(p, 1.0, (0.15 * i / around, 0.012 * k)) for k, p in enumerate(points)] for i, points in enumerate(rows)]
    for a, b in zip(rows, rows[1:]):
        shape.bridge(a, b, closed=False)
    # The placket: a strip down the front with its buttons
    top = sum((p for a, p in angles if abs(a) < 0.25), Vector()) / max(sum(1 for a, _ in angles if abs(a) < 0.25), 1)
    strip = []
    for ring in range(9):
        z = top.z + 0.004 - 0.135 * ring / 8.0
        line = []
        for x, raised in ((-0.0145, 0.0), (-0.014, 0.0018), (0.014, 0.0018), (0.0145, 0.0)):
            hit = surface.ray_cast(Vector((x, top.y - 0.2, z)), Vector((0.0, 1.0, 0.0)))[0]
            point = (hit if hit else Vector((x, top.y, z))) - Vector((0.0, raised + 0.0008, 0.0))
            line.append(shape.add(point, 1.0, (x, 0.02 * ring)))
        strip.append(line[::-1])
        if ring in (2, 5):
            middle = (shape.vertices[line[1]] + shape.vertices[line[2]]) / 2.0
            _ellipsoid(shape, middle, (0.0050, 0.0022, 0.0050))
    for a, b in zip(strip, strip[1:]):
        shape.bridge(a, b, closed=False)
    return shape
