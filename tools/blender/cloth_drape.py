# Lets the garments of the kit fall over the body like cloth (Blender's cloth solver): a finer mesh, cut a little wider
# than it hangs, sinks onto the skin and the garments already worn and lies in folds where it has too much cloth.

import heapq
import math

import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree

FRAMES_PER_SECOND = 24
## How far (m) the cloth stays off what it lies on
SKIN_DISTANCE = 0.004
## Nothing of the hips lies farther than this (m) from the middle of the body, and no hand nearer
WAIST_REACH = 0.26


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


def pushed_out(obj, tree, distance, reach=0.06):
    """Lifts the cloth where it is inside the body (the BVHTree `tree`) or closer to it than `distance`."""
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
    for v, l in spread(lift, neighbors(obj)).items():
        obj.data.vertices[v].co += directions[v] * l


def height_of(obj, loop):
    return sum(obj.data.vertices[v].co.z for v in loop) / len(loop)


def widened(obj, trees, below, distance):
    """Hangs the cloth under the height `below` clear around what the hips wear (BVHTrees `trees`): at least `distance`
    outside it, as seen from the middle of the body."""
    vertices = obj.data.vertices
    lift = {}
    for vertex in vertices:
        point = vertex.co
        if point.z > below:
            continue
        out = Vector((point.x, point.y, 0.0))
        radius = out.length
        out.normalize()
        axis = Vector((0.0, 0.0, point.z))
        hits = [tree.ray_cast(axis + out * WAIST_REACH, -out, WAIST_REACH)[0] for tree in trees]
        outer = max(((hit - axis).dot(out) for hit in hits if hit is not None), default=0.0)
        ease = min(1.0, (below - point.z) / 0.06)
        lift[vertex.index] = max(0.0, outer + distance - radius) * ease
    lift = spread(lift, neighbors(obj))
    for v, l in lift.items():
        point = vertices[v].co
        vertices[v].co = point + Vector((point.x, point.y, 0.0)).normalized() * l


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
