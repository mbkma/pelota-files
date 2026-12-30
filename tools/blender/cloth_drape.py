# Lets the garments of the kit fall over the body like cloth (Blender's cloth solver): a finer mesh, cut a little wider
# than it hangs, sinks onto the skin and the garments already worn and lies in folds where it has too much cloth.

import heapq
import math

import bpy
import numpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree

FRAMES_PER_SECOND = 24
## How far (m) the cloth stays off what it lies on
SKIN_DISTANCE = 0.004
## Nothing of the hips lies farther than this (m) from the middle of the body, and no hand nearer
WAIST_REACH = 0.26
## Directions around the body the cloth is looked at in
DIRECTIONS = 48
## The seat is measured on a grid this fine (m); cloth on it spans hollows about this wide (m), and falls in so much (m
## per m) below its fullest point
SEAT_GRID = 0.006
SEAT_SPANS = 0.012
## Half as wide (m) as the cloth drawn into the hollow of the seat
HOLLOW = 0.04
## So far (m) from the middle of the body the legs of the shorts are held together at the crotch
JOINED_WITHIN = 0.04
SEAT_FALLS_IN = 0.30


def refined(obj, levels):
    """Subdivides `obj` (its UV layout keeps its shape, so the textures still fit)."""
    modifier = obj.modifiers.new("Subdivision", "SUBSURF")
    modifier.levels = levels
    modifier.uv_smooth = "NONE"
    depsgraph = bpy.context.evaluated_depsgraph_get()
    obj.data = bpy.data.meshes.new_from_object(obj.evaluated_get(depsgraph))
    obj.modifiers.clear()


def open_edges(obj):
    """The open edges of the cloth (hem, sleeves, collar, legs, waist) as loops of vertex indices."""
    uses = {}
    for polygon in obj.data.polygons:
        for key in polygon.edge_keys:
            uses[key] = uses.get(key, 0) + 1
    beside = {}
    for (a, b), count in uses.items():
        if count == 1:
            beside.setdefault(a, []).append(b)
            beside.setdefault(b, []).append(a)
    loops, left = [], set(beside)
    while left:
        loop = [left.pop()]
        while True:
            following = [v for v in beside[loop[-1]] if v in left]
            if not following:
                break
            loop.append(following[0])
            left.discard(following[0])
        loops.append(loop)
    return loops


def edge_distances(obj, loops, reach):
    """Way (m) along the cloth to the nearest of `loops`, by vertex index, up to `reach`."""
    beside = {}
    for edge in obj.data.edges:
        a, b = edge.vertices
        length = (obj.data.vertices[a].co - obj.data.vertices[b].co).length
        beside.setdefault(a, []).append((b, length))
        beside.setdefault(b, []).append((a, length))
    distances = {v: 0.0 for loop in loops for v in loop}
    queue = [(0.0, v) for v in distances]
    heapq.heapify(queue)
    while queue:
        distance, vertex = heapq.heappop(queue)
        if distance > distances[vertex]:
            continue
        for other, length in beside[vertex]:
            way = distance + length
            if way < reach and way < distances.get(other, reach):
                distances[other] = way
                heapq.heappush(queue, (way, other))
    return distances


def straightened(obj, loop, reach, height, low):
    """Irons the cloth within `reach` (m) of the open edge `loop` flat: lays the edge evenly around an oval as wide as it
    is, lets the cloth above it follow, and stretches it, from `low` down, to reach the `height`."""
    vertices = obj.data.vertices
    count = len(loop)
    ring = [vertices[v].co.copy() for v in loop]
    center = sum(ring, Vector()) / count
    level = center.z
    wide, deep = (max(abs(p[axis] - center[axis]) for p in ring) for axis in (0, 1))
    angles = [math.atan2((p.y - center.y) / deep, (p.x - center.x) / wide) for p in ring]
    # Which way around the loop runs, and where it starts
    turned = sum((angles[i] - angles[i - 1] + math.pi) % (2.0 * math.pi) - math.pi for i in range(count))
    step = math.copysign(2.0 * math.pi / count, turned)
    start = math.atan2(sum(math.sin(a - i * step) for i, a in enumerate(angles)), sum(math.cos(a - i * step) for i, a in enumerate(angles)))
    for i, v in enumerate(loop):
        angle = start + i * step
        vertices[v].co = Vector((center.x + wide * math.cos(angle), center.y + deep * math.sin(angle), level))
    distances = edge_distances(obj, [loop], reach)
    fixed = set(loop)
    beside = neighbors(obj)
    for _ in range(200):
        moved_to = {}
        for v, distance in distances.items():
            if v not in fixed:
                mean = sum((vertices[o].co for o in beside[v]), Vector()) / len(beside[v])
                moved_to[v] = vertices[v].co.lerp(mean, 0.6 * min(1.0, (reach - distance) / (reach * 0.4)))
        for v, point in moved_to.items():
            vertices[v].co = point
    stretch = (low - height) / (low - level)
    for vertex in vertices:
        if vertex.co.z < low:
            vertex.co.z = low - (low - vertex.co.z) * stretch


def evened(obj, loop, reach, passes):
    """Takes the creases out of the cloth within `reach` (m) of the open edge `loop`, the more the nearer."""
    vertices = obj.data.vertices
    distances = edge_distances(obj, [loop], reach)
    beside = neighbors(obj)
    for i, v in enumerate(loop):
        # The edge goes along itself, not up into the cloth
        beside[v] = [loop[i - 1], loop[(i + 1) % len(loop)]]
    for _ in range(passes):
        means = {v: sum((vertices[o].co for o in beside[v]), Vector()) / len(beside[v]) for v in distances}
        for v, mean in means.items():
            vertices[v].co = vertices[v].co.lerp(mean, 0.6 * (1.0 - distances[v] / reach))


def raised(obj, tree, low, amount, band):
    """Lengthens the shorts above the height `low` for their waistband, `band` (m) high, to run level all around, `amount`
    (m) over its highest point, and lays it close around the waist there (the BVHTree `tree`)."""
    vertices = obj.data.vertices
    edge = [vertices[v].co.copy() for v in max(open_edges(obj), key=lambda loop: height_of(obj, loop))]
    top = max(p.z for p in edge)
    middle = sum(p.y for p in edge) / len(edge)
    around = numpy.array([math.atan2(p.y - middle, p.x) for p in edge])
    heights = numpy.array([p.z for p in edge])
    for vertex in vertices:
        if vertex.co.z > low:
            apart = (around - math.atan2(vertex.co.y - middle, vertex.co.x) + math.pi) % (2.0 * math.pi) - math.pi
            near = numpy.exp(-((apart / 0.12) ** 2)) + 1e-12
            here = float((heights * near).sum() / near.sum())
            vertex.co.z = low + (vertex.co.z - low) / (here - low) * (top + amount - low)
    for vertex in vertices:
        ease = min(1.0, max(0.0, (vertex.co.z - (top + amount - band * 2.5)) / band))
        if ease > 0.0:
            point, normal, _index, _away = tree.find_nearest(vertex.co)
            vertex.co = vertex.co.lerp(point + normal * (SKIN_DISTANCE + 0.002), ease)


def unfolded(obj, top, passes=80):
    """Irons out the folds of the cloth under the height `top` that lie over themselves, as where it was drawn into the
    hollow between the two sides of the seat."""
    vertices = obj.data.vertices
    beside = neighbors(obj)
    edges = {v for loop in open_edges(obj) for v in loop}
    trunk = [v.index for v in vertices if v.co.z < top and abs(v.co.x) < WAIST_REACH and v.index not in edges]
    for _ in range(passes):
        obj.data.update()
        folded = set()
        for v in trunk:
            out = Vector((vertices[v].co.x * 0.5, vertices[v].co.y, 0.0)).normalized()
            if vertices[v].normal.dot(out) < 0.55:
                folded.add(v)
        if not folded:
            break
        for _ring in range(3):
            folded |= {o for v in folded for o in beside[v]}
        moved_to = {v: sum((vertices[o].co for o in beside[v]), Vector()) / len(beside[v]) for v in folded if v not in edges}
        for v, point in moved_to.items():
            vertices[v].co = vertices[v].co.lerp(point, 0.6)
    print("UNFOLDED", obj.name, "left", len(folded))


def stretched(obj, share, passes):
    """Pulls the cloth taut by `share` (0 to 1, by the place), so that it spans what is around it without a fold."""
    vertices = obj.data.vertices
    places = numpy.array([v.co[:] for v in vertices])
    taut = numpy.array([[share(v.co)] for v in vertices])
    for loop in open_edges(obj):
        taut[loop] = 0.0
    a, b = numpy.array([e.vertices[:] for e in obj.data.edges]).T
    beside = numpy.maximum(numpy.bincount(a, minlength=len(vertices)) + numpy.bincount(b, minlength=len(vertices)), 1)
    for _ in range(passes):
        total = numpy.zeros_like(places)
        numpy.add.at(total, a, places[b])
        numpy.add.at(total, b, places[a])
        places += (total / beside[:, None] - places) * taut
    for vertex in vertices:
        vertex.co = places[vertex.index]
    obj.data.update()


def neighbors(obj):
    """The vertices beside each vertex."""
    beside = {vertex.index: [] for vertex in obj.data.vertices}
    for edge in obj.data.edges:
        a, b = edge.vertices
        beside[a].append(b)
        beside[b].append(a)
    return beside


def spread(lift, beside, passes=12):
    """The heights `lift` by vertex, evened out without any getting less."""
    for _ in range(passes):
        lift = {v: max(l, sum(lift.get(o, 0.0) for o in beside[v]) / max(len(beside[v]), 1)) for v, l in lift.items()}
    return lift


def pushed_out(obj, tree, distance, reach=0.06, evened=0):
    """Lifts the cloth where it is inside the body (the BVHTree `tree`) or closer to it than `distance`, in directions
    `evened` out so many times, for it to span the hollows of the body."""
    lift = {}
    directions = {}
    for vertex in obj.data.vertices:
        lift[vertex.index] = 0.0
        directions[vertex.index] = vertex.normal.copy()
        point, normal, _index, away = tree.find_nearest(vertex.co, reach)
        if point is None:
            continue
        height = (vertex.co - point).dot(normal)
        if height < distance and (height > 0.0 or away < reach * 0.6):
            lift[vertex.index] = distance - height
            directions[vertex.index] = normal
    beside = neighbors(obj)
    directions = evened_directions(directions, beside, evened)
    for v, l in spread(lift, beside).items():
        obj.data.vertices[v].co += directions[v] * l


def evened_directions(directions, beside, passes):
    """The `directions` by vertex, each turned toward those beside it `passes` times."""
    for _ in range(passes):
        directions = {v: (d + sum((directions[o] for o in beside[v]), Vector())).normalized() for v, d in directions.items()}
    return directions


def height_of(obj, loop):
    return sum(obj.data.vertices[v].co.z for v in loop) / len(loop)


def hung_straight(obj, trees, top, distance, folds):
    """Lets the cloth under the height `top` hang straight down to its lowest edge, as a shirt does that is cut straight:
    in at neither the waist nor out over the hips. It ends `distance` (m) off what the hips wear (BVHTrees `trees`), and
    keeps the share `folds` of how it lay before."""
    vertices = obj.data.vertices
    low = height_of(obj, min(open_edges(obj), key=lambda loop: height_of(obj, loop)))
    hanging = [v for v in vertices if v.co.z < top + 0.02 and abs(v.co.x) < WAIST_REACH]
    chest = [v.co for v in hanging if v.co.z > top - 0.03]
    middle = (min(p.y for p in chest) + max(p.y for p in chest)) * 0.5

    def around(point):
        return math.atan2(point.y - middle, point.x), math.hypot(point.x, point.y - middle)

    upper = [around(p) for p in chest]
    tops, lows = [], []
    for step in range(DIRECTIONS):
        angle = 2.0 * math.pi * step / DIRECTIONS
        shares = [(math.exp(-((((a - angle + math.pi) % (2.0 * math.pi) - math.pi) / 0.15) ** 2)) + 1e-12, r) for a, r in upper]
        tops.append(sum(s * r for s, r in shares) / sum(s for s, _r in shares))
        out = Vector((math.cos(angle), math.sin(angle), 0.0))
        reached = 0.0
        for above in range(6):
            axis = Vector((0.0, middle, low + 0.02 * above))
            for tree in trees:
                hit = tree.ray_cast(axis + out * WAIST_REACH, -out, WAIST_REACH)[0]
                if hit is not None:
                    reached = max(reached, (hit - axis).length)
        lows.append(reached + distance)
    # The hem is one even line around the hips
    for _ in range(4):
        lows = [max(l, (lows[i - 1] + lows[(i + 1) % DIRECTIONS]) * 0.5) for i, l in enumerate(lows)]

    def at(radii, angle):
        step = angle % (2.0 * math.pi) / (2.0 * math.pi) * DIRECTIONS
        first = int(step) % DIRECTIONS
        return radii[first] + (radii[(first + 1) % DIRECTIONS] - radii[first]) * (step - int(step))

    for vertex in hanging:
        angle, radius = around(vertex.co)
        down = min(1.0, max(0.0, (top - vertex.co.z) / (top - low)))
        straight = at(tops, angle) + (at(lows, angle) - at(tops, angle)) * down
        ease = min(1.0, max(0.0, (top - vertex.co.z) / 0.08))
        wanted = radius + (straight + (radius - straight) * folds - radius) * ease
        vertex.co = Vector((math.cos(angle) * wanted, middle + math.sin(angle) * wanted, vertex.co.z))


def tailored(obj, tree, share, distance):
    """Takes the cloth in to the body (the BVHTree `tree` of the skin): it keeps the `share` of its way to the skin beyond
    `distance` (m). It moves evenly, so its folds stay."""
    beside = neighbors(obj)
    taken_in = {}
    for vertex in obj.data.vertices:
        point, normal, _index, away = tree.find_nearest(vertex.co)
        over = (vertex.co - point).dot(normal) > 0.0 and away > distance
        taken_in[vertex.index] = (point - vertex.co) * ((away - distance) / away * (1.0 - share)) if over else Vector()
    for _ in range(10):
        taken_in = {v: (t + sum((taken_in[o] for o in beside[v]), Vector())) / (1 + len(beside[v])) for v, t in taken_in.items()}
    for v, way in taken_in.items():
        obj.data.vertices[v].co += way
    obj.data.update()


def rested_on_seat(obj, tree, low, crotch, high, distance, folds):
    """Lays the back of the shorts between the heights `low` and `high` onto the seat (the BVHTree `tree` of the skin), as
    their weight does: `distance` (m) off it, over the hollow between its two sides, and from its fullest point falling
    nearly straight down. Keeps the share `folds` of the small folds. The cloth that was drawn into the hollow, above the
    height `crotch`, is ironed out."""
    vertices = obj.data.vertices
    beside = neighbors(obj)
    middle = min(p.y for p in (v.co for v in vertices)) * 0.5 + max(v.co.y for v in vertices) * 0.5
    drawn_in = {}
    for v in vertices:
        ease = min(1.0, 2.0 - abs(v.co.x) / HOLLOW, (v.co.z - crotch) / 0.03, (high - v.co.z) / 0.03, (v.co.y - middle) / 0.02)
        if ease > 0.0:
            drawn_in[v.index] = ease * 0.6
    for _ in range(60):
        means = {v: sum((vertices[o].co for o in beside[v]), Vector()) / len(beside[v]) for v in drawn_in}
        for v, mean in means.items():
            vertices[v].co = vertices[v].co.lerp(mean, drawn_in[v])
    obj.data.update()
    columns = int(WAIST_REACH * 2.0 / SEAT_GRID) + 1
    rows = int((high - low) / SEAT_GRID) + 1
    skin = numpy.full((rows, columns), numpy.nan)
    for row in range(rows):
        for column in range(columns):
            start = Vector((column * SEAT_GRID - WAIST_REACH, 0.6, high - row * SEAT_GRID))
            hit = tree.ray_cast(start, Vector((0.0, -1.0, 0.0)), 0.62)[0]
            if hit is not None:
                skin[row, column] = hit.y
    known = ~numpy.isnan(skin)
    # Tight across the hollow between the two sides, though it still shows
    cloth = _blurred(numpy.where(known, skin, 0.0), known, SEAT_SPANS / SEAT_GRID)
    cloth = numpy.where(known, numpy.maximum(cloth, skin), numpy.nan)
    for row in range(1, rows):
        cloth[row] = numpy.fmax(cloth[row], cloth[row - 1] - SEAT_FALLS_IN * SEAT_GRID)
    known = ~numpy.isnan(cloth)
    cloth = _blurred(numpy.where(known, cloth, 0.0), known, 1.0)
    smooth = {v.index: v.co.copy() for v in vertices}
    facing = evened_directions({v.index: v.normal.copy() for v in vertices}, beside, 12)
    for _ in range(10):
        smooth = {v: (p + sum((smooth[o] for o in beside[v]), Vector())) / (1 + len(beside[v])) for v, p in smooth.items()}
    shares, wanted = {}, {}
    for vertex in vertices:
        v, point = vertex.index, vertex.co
        row, column = (high - point.z) / SEAT_GRID, (point.x + WAIST_REACH) / SEAT_GRID
        shares[v], wanted[v] = 0.0, point.y
        if not (0.0 <= row < rows - 1 and 0.0 <= column < columns - 1):
            continue
        r, c = int(row), int(column)
        if not known[r : r + 2, c : c + 2].all():
            continue
        above = cloth[r, c] * (1.0 - column + c) + cloth[r, c + 1] * (column - c)
        below = cloth[r + 1, c] * (1.0 - column + c) + cloth[r + 1, c + 1] * (column - c)
        wanted[v] = above * (1.0 - row + r) + below * (row - r) + distance + (point.y - smooth[v].y) * folds
        shares[v] = min(1.0, max(0.0, (facing[v].y - 0.25) / 0.4)) * min(1.0, (high - point.z) / 0.04, (point.z - low) / 0.05)
    for _ in range(4):
        shares = {v: (s + sum(shares[o] for o in beside[v])) / (1 + len(beside[v])) for v, s in shares.items()}
    for vertex in vertices:
        vertex.co.y += (wanted[vertex.index] - vertex.co.y) * shares[vertex.index]


def _blurred(values, known, width):
    """`values` (a grid) evened out over `width` cells, where they are `known`."""
    reach = int(width * 2.5) + 1
    kernel = numpy.exp(-((numpy.arange(-reach, reach + 1) / width) ** 2) * 0.5)
    total, weight = values * known, known.astype(float)
    for axis in (0, 1):
        total = numpy.apply_along_axis(numpy.convolve, axis, numpy.pad(total, [(reach, reach) if a == axis else (0, 0) for a in (0, 1)]), kernel, "valid")
        weight = numpy.apply_along_axis(numpy.convolve, axis, numpy.pad(weight, [(reach, reach) if a == axis else (0, 0) for a in (0, 1)]), kernel, "valid")
    return total / numpy.maximum(weight, 1e-9)


def leg_cut(obj, tree, hip, knee, crotch, length, ease, folds):
    """Cuts the leg of the shorts around the thigh from `hip` to `knee`: it ends at the share `length` of that way and is
    `ease` (m) wider than the thigh (the BVHTree `tree`) at its hem. Above the height `crotch` it stays as it is, and where
    both legs hang together they are not drawn apart. Keeps
    the share `folds` of how it lay before."""
    axis = (knee - hip).normalized()
    side = 1.0 if hip.x > 0.0 else -1.0
    vertices = obj.data.vertices
    crossing = [[vertices[v].co for v in edge.vertices] for edge in obj.data.edges]
    joined = min([crotch] + [min(a.z, b.z) for a, b in crossing if a.x * b.x <= 0.0])
    leg = [v for v in vertices if v.co.x * side > 0.0 and v.co.z < crotch]
    begins = (crotch - hip.z) / axis.z
    ends = max((v.co - hip).dot(axis) for v in leg)
    shorter = ((knee - hip).length * length - begins) / (ends - begins)
    print("LEG", obj.name, "ended at %.2f of the thigh" % (ends / (knee - hip).length))
    for vertex in leg:
        along = (vertex.co - hip).dot(axis)
        down = min(1.0, max(0.0, (along - begins) / (ends - begins)))
        out = vertex.co - hip - axis * along
        if along > begins:
            along = begins + (along - begins) * shorter
        center = hip + axis * along
        hit = tree.ray_cast(center, out.normalized(), 0.2)[0]
        radius = out.length
        if hit is not None:
            cut = (hit - center).length + ease
            share = min(1.0, down * 2.0)
            radius += (cut + (radius - cut) * folds - radius) * share * share * (3.0 - 2.0 * share)
        cut_to = center + out.normalized() * radius
        apart = max(abs(vertex.co.x) / JOINED_WITHIN, (joined - vertex.co.z) / 0.02)
        if apart < 1.0:
            apart = max(0.0, apart)
            cut_to.x = vertex.co.x + (cut_to.x - vertex.co.x) * apart * apart * (3.0 - 2.0 * apart)
        vertex.co = cut_to


def drape(obj, colliders, pinned, spec):
    """Simulates `obj` falling onto `colliders` for spec["frames"] frames. `pinned`: weight (0..1) by vertex index of the
    cloth held in place, as by the elastic of a waistband."""
    for collider in colliders:
        if "Collision" not in collider.modifiers:
            collider.modifiers.new("Collision", "COLLISION")
        collider.collision.thickness_outer = SKIN_DISTANCE
        collider.collision.cloth_friction = spec["friction"]
        collider.collision.use_culling = False
    group = obj.vertex_groups.new(name="pinned")
    for index, weight in pinned.items():
        group.add([index], weight, "REPLACE")
    modifier = obj.modifiers.new("Cloth", "CLOTH")
    settings = modifier.settings
    settings.quality = 7
    settings.mass = spec["mass"]
    settings.air_damping = 2.0
    settings.tension_stiffness = settings.compression_stiffness = spec["stiffness"]
    settings.shear_stiffness = spec["stiffness"] * 0.35
    settings.bending_model = "ANGULAR"
    settings.bending_stiffness = spec["bending"]
    settings.tension_damping = settings.compression_damping = settings.shear_damping = 8.0
    settings.bending_damping = 0.8
    # Negative: the cloth is that much wider than the shape it starts from
    settings.shrink_min = -spec["extra"]
    # The hems are sewn double: stiffer, and not wider than they look
    hems = obj.vertex_groups.new(name="hems")
    for index, distance in edge_distances(obj, open_edges(obj), spec["hem"]).items():
        hems.add([index], 1.0 - 0.8 * (distance / spec["hem"]) ** 2, "REPLACE")
    settings.vertex_group_shrink = settings.vertex_group_bending = "hems"
    settings.shrink_max = -spec["extra"] * 0.25
    settings.bending_stiffness_max = spec["bending"] * 25.0
    if pinned:
        settings.vertex_group_mass = "pinned"
        settings.pin_stiffness = 2.0
    collision = modifier.collision_settings
    collision.collision_quality = 2
    collision.distance_min = SKIN_DISTANCE
    collision.use_self_collision = False
    collision.self_distance_min = 0.003
    modifier.point_cache.frame_start = 1
    modifier.point_cache.frame_end = spec["frames"]
    scene = bpy.context.scene
    scene.render.fps = FRAMES_PER_SECOND
    scene.frame_start, scene.frame_end = 1, spec["frames"]
    for frame in range(1, spec["frames"] + 1):
        scene.frame_set(frame)
    depsgraph = bpy.context.evaluated_depsgraph_get()
    mesh = bpy.data.meshes.new_from_object(obj.evaluated_get(depsgraph))
    obj.modifiers.clear()
    obj.data = mesh
    obj.vertex_groups.clear()
    scene.frame_set(1)


def bvh(obj):
    return BVHTree.FromObject(obj, bpy.context.evaluated_depsgraph_get())
