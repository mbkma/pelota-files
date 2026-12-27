"""Refines the crowd's spectators: low-detail levels, caps, parts and how they sit.

The game's crowd shows most spectators a few dozen pixels tall. Godot's automatic levels of detail
tear their faces and clothes apart below some 7000 triangles, because the baked meshes are split
along every texture and normal seam. This closes those seams first, lets Blender reduce the whole
person at once (the head less than the rest), and gives the result the normals, bone weights and
parts of the full mesh. In the lowest levels hair made of many loose cards becomes the part of the
head it grows on.

It also
- tells the clothes of spectators apart whose model is a single part, so the game can color them;
- puts a cap on every head, which the crowd shader shows on some spectators only;
- moves every clip so that the spectator sits on the seat, with the back at the seat's back and the
  feet on the floor (the clips were captured on different chairs).

It is run between the two steps of the game's crowd_refiner.gd, which writes the files it reads and
stores what it makes (the steps are described there):

    blender -b -P make_crowd_levels.py -- <work folder> <character number>...
"""

import json
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.interpolate import poly_3d_calc
from mathutils.kdtree import KDTree

# Most triangles of each level
LEVELS = (6000, 3000, 1500, 900, 500)
# How strongly the head is kept, and the weights (0 to 1) of the head and of the rest
HEAD_FACTOR = 1.0
HEAD_WEIGHT, BODY_WEIGHT, LEG_WEIGHT = 0.95, 0.35, 0.1
# Below this many triangles loose hair cards (at least so many pieces) become part of the head, for
# the skin nearer (m) to them than HAIR_REACH; it is raised by HAIR_THICKNESS
LOOSE_HAIR_TRIANGLES = 1000
LOOSE_HAIR_PIECES = 40
# A head with more pieces than MANY_HAIR_PIECES gets that in every level but the nearest.
MANY_HAIR_PIECES = 1000
HAIR_REACH = 0.022
HAIR_THICKNESS = 0.012
# Loose pieces of fewer faces on the head are hair cards; pieces smaller (m) than SMALL_PIECE_SIZE
# are left out below LOOSE_HAIR_TRIANGLES
SMALL_PIECE_FACES = 200
SMALL_PIECE_SIZE = 0.09
# Parts, as in CrowdBaker.Part
SKIN, TOP, BOTTOM, SHOES, HAIR, CAP = range(6)
# Bones of the skeleton all spectators share
HIPS, SPINE, HEAD = 0, (0, 1, 2), 5
THIGHS, SHINS_AND_FEET, FEET = (55, 60), (56, 57, 58, 59, 61, 62, 63, 64), (57, 58, 62, 63)
LEGS = THIGHS + SHINS_AND_FEET
HANDS = tuple(range(10, 31)) + tuple(range(34, 55))
BONES = 65
# How a spectator sits, relative to the seat (see ArthurAsheBuilder): height of the seat, and where
# (z) its back begins
SEAT_HEIGHT, SEAT_BACK = 0.43, -0.16
# Cap: how far (m) below the top of the head its edge is, its distance from the head, the length of
# its visor, and its facets around and up
CAP_DEPTH, CAP_GAP, VISOR = 0.082, 0.006, 0.07
CAP_SIDES, CAP_RINGS = 12, 4
# Rays to tell how open a face of the head lies, and the share of them for skin that is plainly seen
SEEN_RAYS = 48
OPEN_SHARE = 0.3
# Characters who wear a hat already
WEARS_HAT = (3,)
# Columns and type of the arrays in the game's file, in its order
ARRAYS = (("v", 3, "f4"), ("n", 3, "f4"), ("uv", 2, "f4"), ("uv2", 2, "f4"),
          ("bones", 4, "f4"), ("weights", 4, "f4"), ("faces", 3, "i4"),
          ("near_faces", 3, "i4"), ("bone_rows", 4, "f4"))
LEVEL_ARRAYS = ARRAYS[:7]


def read(path):
    data, offset, arrays = path.read_bytes(), 0, {}
    for name, columns, kind in ARRAYS:
        size = int(np.frombuffer(data, "<i8", 1, offset)[0])
        offset += 8
        arrays[name] = np.frombuffer(data, "<" + kind, size // 4, offset).reshape(-1, columns)
        offset += size
    return arrays


def strongest_bones(source):
    rows = np.arange(len(source["v"]))
    return (source["bones"][rows, source["weights"].argmax(axis=1)] + 0.5).astype(int)


def atlas_colors(path, uvs):
    image = bpy.data.images.load(str(path))
    width, height = image.size
    pixels = np.array(image.pixels[:], np.float32).reshape(height, width, 4)
    x = np.clip((uvs[:, 0] * width).astype(int), 0, width - 1)
    y = np.clip(((1.0 - uvs[:, 1]) * height).astype(int), 0, height - 1)
    return pixels[y, x, :3]


def solid_spot(color):
    """Where in the atlas (loaded last) it is about `color` and not cut out all around."""
    image = bpy.data.images[0]
    width, height = image.size
    pixels = np.array(image.pixels[:], np.float32).reshape(height, width, 4)[::-1]
    solid = np.ones((height, width), bool)
    solid[:8], solid[-8:], solid[:, :8], solid[:, -8:] = False, False, False, False
    for x in (-6, 0, 6):
        for y in (-6, 0, 6):
            solid &= np.roll(pixels[..., 3], (y, x), (0, 1)) > 0.95
    distance = np.abs(pixels[..., :3] - color).sum(axis=2) + np.where(solid, 0.0, 10.0)
    y, x = np.unravel_index(distance.argmin(), distance.shape)
    return np.array([(x + 0.5) / width, (y + 0.5) / height], np.float32)


def tell_clothes(source, colors):
    """Parts of a spectator who is one single part: what is not skin on the body is a top, on the legs
    trousers."""
    bones = strongest_bones(source)
    red, blue = colors[:, 0], colors[:, 2]
    skin = (red > blue * 1.3) & (red > 0.25)
    parts = np.zeros(len(bones), int)
    on_legs = np.isin(bones, LEGS) & ~np.isin(bones, FEET)
    parts[on_legs & ~skin] = BOTTOM
    parts[~np.isin(bones, LEGS + HANDS + (HEAD,)) & ~skin] = TOP
    source["uv2"] = np.c_[parts, source["uv2"][:, 1]].astype(np.float32)


def linear(colors):
    return np.where(colors <= 0.04045, colors / 12.92, ((colors + 0.055) / 1.055) ** 2.4)


def pieces(faces, count):
    """The loose piece each of the `faces` belongs to, numbered from 0."""
    root = np.arange(count)
    while True:
        lowest = root[faces].min(axis=1)
        merged = root.copy()
        for corner in range(3):
            np.minimum.at(merged, faces[:, corner], lowest)
        if (merged == root).all():
            return np.unique(root[faces[:, 0]], return_inverse=True)[1]
        root = merged


def joined_faces(source):
    """The faces with their corners joined across the seams, and the number of corners."""
    _, joined = np.unique(np.round(source["v"], 5), axis=0, return_inverse=True)
    joined = joined.reshape(-1)
    return joined[source["faces"]], joined.max() + 1


def tell_hair(source):
    """Loose cards on the head of a spectator who is one single part are hair."""
    piece = pieces(*joined_faces(source))
    faces_of = np.bincount(piece)
    on_head = source["uv2"][source["faces"][:, 0], 1] > 0.9
    cards = on_head & (faces_of[piece] < SMALL_PIECE_FACES)
    if len(np.unique(piece[cards])) >= LOOSE_HAIR_PIECES:
        source["uv2"][source["faces"][cards].reshape(-1), 0] = HAIR


def without_small_pieces(source):
    """`source` without the lashes, laces and buttons, which are not seen in the lowest levels."""
    piece = pieces(*joined_faces(source))
    corners = source["v"][source["faces"]]
    low, high = np.full((piece.max() + 1, 3), np.inf), np.full((piece.max() + 1, 3), -np.inf)
    np.minimum.at(low, piece, corners.min(axis=1))
    np.maximum.at(high, piece, corners.max(axis=1))
    large = np.linalg.norm(high - low, axis=1) > SMALL_PIECE_SIZE
    return {**source, "faces": source["faces"][large[piece]]}


def seen_share(source):
    """How much of the outside each face on the head sees, 0 to 1: little in the mouth and the nostrils.
    Faces elsewhere get 1."""
    faces, share = source["faces"], np.ones(len(source["faces"]))
    parts = (source["uv2"][faces[:, 0], 0] + 0.5).astype(int)
    on_head = (source["uv2"][faces[:, 0], 1] > 0.5) & (parts == SKIN)
    tree = BVHTree.FromPolygons(source["v"].tolist(), faces[parts != HAIR].tolist())
    # Even directions on a sphere
    steps = np.arange(SEEN_RAYS) + 0.5
    up, around = 1.0 - 2.0 * steps / SEEN_RAYS, steps * np.pi * (1.0 + 5.0 ** 0.5)
    flat = np.sqrt(1.0 - up * up)
    directions = np.c_[np.cos(around) * flat, np.sin(around) * flat, up]
    for index in np.nonzero(on_head)[0]:
        normal = source["n"][faces[index]].mean(axis=0)
        start = source["v"][faces[index]].mean(axis=0) + normal * 0.0005
        ahead = directions[directions @ normal > 0.15]
        free = sum(tree.ray_cast(start.tolist(), way.tolist(), 0.5)[0] is None for way in ahead)
        share[index] = free / max(len(ahead), 1)
    return share


def without_hidden(source):
    """`source` without the inside of the head and the lashes, and with the faces of the head to take the
    texture from."""
    share = seen_share(source)
    piece = pieces(*joined_faces(source))
    corners = source["v"][source["faces"]]
    low, high = np.full((piece.max() + 1, 3), np.inf), np.full((piece.max() + 1, 3), -np.inf)
    np.minimum.at(low, piece, corners.min(axis=1))
    np.maximum.at(high, piece, corners.max(axis=1))
    parts = source["uv2"][source["faces"][:, 0]]
    # An eyeball is as deep as it is wide, lashes and tear lines are thin
    size = np.sort(high - low, axis=1)
    lash = (size[:, 2] < 0.05) & (size[:, 0] < size[:, 2] * 0.6)
    lash = lash[piece] & (parts[:, 1] > 0.9) & ((parts[:, 0] + 0.5).astype(int) == SKIN)
    kept = (share > 0.03) & ~lash
    seen = (share > OPEN_SHARE) & ~lash & (parts[:, 1] > 0.5) & ((parts[:, 0] + 0.5).astype(int) == SKIN)
    return {**source, "faces": source["faces"][kept], "seen": source["faces"][seen]}


def with_clean_face(source, positions, uvs, parts):
    """The `uvs` with those of the head from the nearest skin that is seen from outside, all three corners
    of a face from one patch of the texture. The reduced faces reach across the seams of the texture and
    into the nostrils, which gives dark smears."""
    seen = source["seen"]
    if len(seen) == 0:
        return uvs
    patch = pieces(source["faces"], len(source["v"]))
    patch_of = np.zeros(len(source["v"]), int)
    patch_of[source["faces"]] = patch[:, None]
    patches = patch_of[seen[:, 0]]
    whole = BVHTree.FromPolygons(source["v"].tolist(), seen.tolist())
    trees, uvs = {}, uvs.copy()
    head_bottom = source["v"][seen][..., 1].min()
    for first in range(0, len(positions), 3):
        if parts[first] != SKIN or positions[first:first + 3, 1].min() < head_bottom:
            continue
        middle = positions[first:first + 3].mean(axis=0)
        _, _, index, distance = whole.find_nearest(middle.tolist())
        if distance > 0.02:
            continue
        number = patches[index]
        if number not in trees:
            faces = seen[patches == number]
            trees[number] = BVHTree.FromPolygons(source["v"].tolist(), faces.tolist()), faces
        tree, faces = trees[number]
        for corner in range(first, first + 3):
            place, _, index, _ = tree.find_nearest(positions[corner].tolist())
            a, b, c = (Vector(source["v"][vertex].tolist()) for vertex in faces[index])
            shares = np.array(poly_3d_calc([a, b, c], place))
            uvs[corner] = shares @ source["uv"][faces[index]]
    return uvs


def with_plain_eyes(source):
    """`source` with eyes in the color of their middle: with few triangles the red around the eyeball in
    the texture would show."""
    piece = pieces(*joined_faces(source))
    faces_of = np.bincount(piece)
    corners = source["v"][source["faces"]]
    plain = {**source, "uv": source["uv"].copy()}
    for number in np.nonzero((faces_of >= SMALL_PIECE_FACES) & (faces_of < 2000))[0]:
        vertices = np.unique(source["faces"][piece == number])
        size = np.ptp(source["v"][vertices], axis=0)
        if source["uv2"][vertices, 1].min() < 0.9 or size.max() > 0.04 or size.min() < 0.008:
            continue
        places = source["v"][vertices]
        middle = (places.min(axis=0) + places.max(axis=0)) * 0.5
        front = places[:, 2] > middle[2]
        # On the iris, beside the pupil
        off = np.abs(np.hypot(*(places - middle)[:, :2].T) - 0.0035) + np.where(front, 0.0, 1.0)
        plain["uv"][vertices] = source["uv"][vertices[off.argmin()]]
    return plain


def loose_hair_pieces(source):
    hair = source["uv2"][source["faces"][:, 0], 0] == HAIR
    if not hair.any():
        return 0
    corners, count = joined_faces(source)
    return pieces(corners[hair], count).max() + 1


def with_solid_hair(source):
    """`source` with its loose hair cards replaced by the part of the head they grow on."""
    parts = (source["uv2"][:, 0] + 0.5).astype(int)
    face_parts = parts[source["faces"][:, 0]]
    if loose_hair_pieces(source) < LOOSE_HAIR_PIECES:
        return source
    hair = np.nonzero(parts == HAIR)[0]
    tree = KDTree(len(hair))
    for index in hair:
        tree.insert(source["v"][index], index)
    tree.balance()
    solid = {name: np.array(array) for name, array in source.items()}
    on_head = (parts == SKIN) & (source["uv2"][:, 1] > 0.5)
    # Not over the face: a beard would become a mask
    head = source["v"][on_head]
    brow = head[:, 1].max() - 0.085
    middle = (head[:, 2].max() + head[:, 2].min()) * 0.5
    face = (source["v"][:, 1] < brow) & (source["v"][:, 2] > middle)
    skin = np.nonzero(on_head & ~face)[0]
    covered = np.zeros(len(parts), bool)
    for index in skin:
        _, nearest, distance = tree.find(source["v"][index])
        if distance < HAIR_REACH:
            covered[index] = True
            solid["uv"][index] = source["hair_uv"]
    solid["v"][covered] += source["n"][covered] * HAIR_THICKNESS
    haired = covered[source["faces"]].all(axis=1)
    # Corners are not shared between hair and skin
    offset = len(parts)
    faces = source["faces"].copy()
    faces[haired] += offset
    for name in ("v", "n", "uv", "uv2", "bones", "weights"):
        solid[name] = np.concatenate([source[name], solid[name]])
    solid["uv2"][offset:, 0] = HAIR
    solid["faces"] = np.concatenate([faces[(face_parts != HAIR) & ~haired], faces[haired]])
    return solid


def cap(source):
    """A cap on the head as a mesh, and the middle and half size of the ellipsoid it is."""
    parts = (source["uv2"][:, 0] + 0.5).astype(int)
    on_head = (strongest_bones(source) == HEAD) & (parts == SKIN)
    head = source["v"][on_head]
    top = head[:, 1].max()
    edge = top - CAP_DEPTH
    ring = head[np.abs(head[:, 1] - edge) < 0.02]
    middle = np.array([0.0, edge, (ring[:, 2].max() + ring[:, 2].min()) * 0.5])
    size = np.array([np.abs(ring[:, 0]).max(), CAP_DEPTH, np.ptp(ring[:, 2]) * 0.5]) + CAP_GAP
    size[1] += 0.008
    points, normals, faces = [], [], []
    for ring_index in range(CAP_RINGS):
        up = np.pi * 0.5 * ring_index / CAP_RINGS
        for side in range(CAP_SIDES):
            around = 2.0 * np.pi * side / CAP_SIDES
            unit = np.array([np.sin(around) * np.cos(up), np.sin(up), np.cos(around) * np.cos(up)])
            points.append(middle + unit * size)
            normals.append(unit)
            if ring_index < CAP_RINGS - 1:
                a = ring_index * CAP_SIDES + side
                b = ring_index * CAP_SIDES + (side + 1) % CAP_SIDES
                faces += [(a, b, b + CAP_SIDES), (a, b + CAP_SIDES, a + CAP_SIDES)]
            else:
                a = ring_index * CAP_SIDES
                faces.append((a + side, a + (side + 1) % CAP_SIDES, CAP_RINGS * CAP_SIDES))
    points.append(middle + np.array([0.0, size[1], 0.0]))
    normals.append(np.array([0.0, 1.0, 0.0]))
    # The visor, from the front of the edge forward and a little down, seen from both sides
    for normal in (1.0, -1.0):
        start = len(points)
        steps = 5
        for step in range(steps):
            around = np.radians(-58.0 + 116.0 * step / (steps - 1))
            inner = middle + np.array([np.sin(around) * size[0], 0.004, np.cos(around) * size[2]])
            reach = VISOR * np.cos(around * 1.35) ** 0.5
            points += [inner, inner + np.array([0.0, -0.014, reach])]
            normals += [np.array([0.0, normal, 0.25])] * 2
            if step:
                a, b, c, d = start + step * 2 - 2, start + step * 2, start + step * 2 + 1, start + step * 2 - 1
                faces += [(a, b, c), (a, c, d)]
    points, normals, faces = np.array(points), np.array(normals), np.array(faces)
    # Faces wound the way the game's are: clockwise seen from the front
    a, b, c = (points[faces[:, i]] for i in range(3))
    inside = np.einsum("ij,ij->i", np.cross(c - a, b - a), normals[faces].mean(axis=1)) < 0.0
    faces[inside] = faces[inside][:, ::-1]
    count = len(points)
    mesh = {"v": points, "n": normals / np.linalg.norm(normals, axis=1, keepdims=True),
            "uv": np.tile(source["hair_uv"], (count, 1)),
            "uv2": np.tile([CAP, 1.0], (count, 1)), "bones": np.tile([HEAD, 0, 0, 0], (count, 1)),
            "weights": np.tile([1.0, 0, 0, 0], (count, 1)), "faces": faces}
    return mesh, middle, size


def joined_meshes(first, second):
    result = {name: np.concatenate([first[name], second[name]])
              for name in ("v", "n", "uv", "uv2", "bones", "weights")}
    result["faces"] = np.concatenate([first["faces"], second["faces"] + len(first["v"])])
    return result


def used_only(mesh, faces):
    """`mesh` with `faces` only, and only the vertices they use."""
    used, renumbered = np.unique(faces, return_inverse=True)
    result = {name: mesh[name][used] for name in ("v", "n", "uv", "uv2", "bones", "weights")}
    result["faces"] = renumbered.reshape(-1, 3)
    return result


def posed(source, rows, vertices):
    """Where the `vertices` are in a frame, whose skinning matrices are `rows`."""
    matrices = rows[(source["bones"][vertices] + 0.5).astype(int)]
    matrix = (matrices * source["weights"][vertices][:, :, None, None]).sum(axis=1)
    points = np.c_[source["v"][vertices], np.ones(len(vertices))]
    return np.einsum("nij,nj->ni", matrix, points)


def seat(source, clips):
    """Moves each of the `clips` (first frame, frames) onto the seat; returns how far (y, z)."""
    frames = source["bone_rows"].reshape(-1, BONES, 3, 4).copy()
    bones, height = strongest_bones(source), source["v"][:, 1]
    seated = np.nonzero(((bones == HIPS) | (np.isin(bones, THIGHS) & (height > 0.72)))
                        & (source["v"][:, 2] < 0.02))[0]
    back = np.nonzero(np.isin(bones, SPINE))[0]
    knees = np.nonzero(np.isin(bones, LEGS) & (np.abs(height - 0.48) < 0.05))[0]
    moves = []
    for start, count in clips:
        clip = frames[start:start + count]
        samples = clip[::max(1, count // 8)]
        lift = SEAT_HEIGHT - np.mean([np.percentile(posed(source, f, seated)[:, 1], 2) for f in samples])
        shift = SEAT_BACK - np.mean([np.percentile(posed(source, f, back)[:, 2], 2) for f in samples])
        knee = np.mean([posed(source, f, knees)[:, 1].mean() for f in samples])
        # The lower legs get longer or shorter by the lift, so the feet stay on the floor.
        lower = np.isin(np.arange(BONES), SHINS_AND_FEET)
        clip[:, lower, 1] *= 1.0 + lift / knee
        clip[:, ~lower, 1, 3] += lift
        clip[:, :, 2, 3] += shift
        moves.append((round(float(lift), 3), round(float(shift), 3)))
    source["bone_rows"] = frames.reshape(-1, 4)
    return moves


def closed_mesh(source):
    """The person as a Blender object, its vertices joined across the seams."""
    keys = np.round(source["v"], 5)
    _, first, joined = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    joined = joined.reshape(-1)
    faces = joined[source["faces"]]
    whole = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
    # Two faces with the same corners (an outside and an inside) cannot share them
    _, single = np.unique(np.sort(faces, axis=1), axis=0, return_index=True)
    kept = np.zeros(len(faces), bool)
    kept[single] = True
    kept &= whole
    mesh = bpy.data.meshes.new("person")
    mesh.from_pydata(source["v"][first].tolist(), [], faces[kept].tolist())
    corners = source["faces"][kept].reshape(-1)
    layer = mesh.uv_layers.new(name="uv")
    layer.data.foreach_set("uv", source["uv"][corners].reshape(-1))
    parts = mesh.attributes.new("part", "INT", "FACE")
    parts.data.foreach_set(
        "value", (source["uv2"][source["faces"][kept][:, 0], 0] + 0.5).astype(np.int32)
    )
    person = bpy.data.objects.new("person", mesh)
    bpy.context.collection.objects.link(person)
    head = source["uv2"][first, 1]
    height = source["v"][first, 1]
    weights = np.where(height < 0.75, LEG_WEIGHT, BODY_WEIGHT)
    weights = weights + (HEAD_WEIGHT - weights) * head
    group = person.vertex_groups.new(name="keep")
    for i, weight in enumerate(weights):
        group.add([i], float(weight), "REPLACE")
    return person


def reduced(person, triangles):
    """The person's corners (position, texture place, part) with at most `triangles`."""
    modifier = person.modifiers.new("reduce", "DECIMATE")
    modifier.ratio = triangles / len(person.data.polygons)
    modifier.vertex_group = "keep"
    modifier.vertex_group_factor = HEAD_FACTOR
    evaluated = person.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = evaluated.to_mesh()
    mesh.calc_loop_triangles()
    count = len(mesh.loop_triangles)
    loops = np.empty(count * 3, np.int32)
    mesh.loop_triangles.foreach_get("loops", loops)
    corners = np.empty(count * 3, np.int32)
    mesh.loop_triangles.foreach_get("vertices", corners)
    polygons = np.empty(count, np.int32)
    mesh.loop_triangles.foreach_get("polygon_index", polygons)
    positions = np.empty(len(mesh.vertices) * 3, np.float32)
    mesh.vertices.foreach_get("co", positions)
    uvs = np.empty(len(mesh.loops) * 2, np.float32)
    mesh.uv_layers["uv"].data.foreach_get("uv", uvs)
    parts = np.empty(len(mesh.polygons), np.int32)
    mesh.attributes["part"].data.foreach_get("value", parts)
    evaluated.to_mesh_clear()
    person.modifiers.remove(modifier)
    return (positions.reshape(-1, 3)[corners], uvs.reshape(-1, 2)[loops],
            np.repeat(parts[polygons], 3))


def with_details(source, trees, positions, uvs, parts):
    """The corners as an indexed mesh with what the full mesh has around each of them."""
    rows = np.c_[np.round(positions, 5), np.round(uvs, 5), parts].astype(np.float32)
    _, first, faces = np.unique(rows, axis=0, return_index=True, return_inverse=True)
    level = {"v": positions[first], "uv": uvs[first], "faces": faces.reshape(-1, 3)}
    count = len(first)
    normals, uv2 = np.empty((count, 3)), np.empty((count, 2))
    bones, weights = np.empty((count, 4)), np.empty((count, 4))
    # The side a corner shows, so a coat does not take the normal of its lining
    a, b, c = (positions.reshape(-1, 3, 3)[:, i] for i in range(3))
    flat = np.repeat(np.cross(c - a, b - a), 3, axis=0)
    for i, corner in enumerate(first):
        near = [index for _, index, _ in trees[parts[corner]].find_n(positions[corner], 6)]
        facing = source["n"][near] @ flat[corner]
        near_facing = np.array(near)[facing >= 0.0] if (facing >= 0.0).any() else np.array(near)
        normal = source["n"][near_facing].mean(axis=0)
        normals[i] = normal / max(np.linalg.norm(normal), 1e-6)
        uv2[i] = parts[corner], source["uv2"][near[0], 1]
        bones[i], weights[i] = source["bones"][near[0]], source["weights"][near[0]]
    level.update(n=normals, uv2=uv2, bones=bones, weights=weights)
    return level


def write(file, mesh):
    for name, _, kind in LEVEL_ARRAYS:
        data = np.asarray(mesh[name]).astype("<" + kind).tobytes()
        file.write(np.int64(len(data)).tobytes() + data)


def refine(folder, number):
    source = read(folder / f"c{number}.bin")
    info = json.loads((folder / f"c{number}.json").read_text())
    bpy.ops.wm.read_factory_settings(use_empty=True)
    colors = atlas_colors(folder / f"c{number}.png", source["uv"])
    parts = (source["uv2"][:, 0] + 0.5).astype(int)
    if not parts.any():
        tell_clothes(source, colors)
        tell_hair(source)
        parts = (source["uv2"][:, 0] + 0.5).astype(int)
    luminance = linear(colors) @ np.array([0.299, 0.587, 0.114])
    hair = parts == HAIR if (parts == HAIR).any() else parts == SKIN
    source["hair_uv"] = solid_spot(np.median(colors[hair], axis=0))
    cap_mesh, cap_middle, cap_size = cap(source)

    near = joined_meshes(used_only(source, source["near_faces"]), cap_mesh)
    levels = [near]
    source = without_hidden(with_plain_eyes(source))
    many = loose_hair_pieces(source) > MANY_HAIR_PIECES
    solid_source = with_solid_hair(source)
    small_source = without_small_pieces(solid_source)
    for triangles in LEVELS:
        shape = solid_source if many else source
        if triangles < LOOSE_HAIR_TRIANGLES:
            shape = small_source
        person = closed_mesh(shape)
        shape_parts = (shape["uv2"][:, 0] + 0.5).astype(int)
        trees = {}
        for part in np.unique(shape_parts):
            members = np.nonzero(shape_parts == part)[0]
            trees[part] = KDTree(len(members))
            for index in members:
                trees[part].insert(shape["v"][index], index)
            trees[part].balance()
        positions, uvs, corner_parts = reduced(person, triangles)
        uvs = with_clean_face(shape, positions, uvs, corner_parts)
        levels.append(joined_meshes(with_details(shape, trees, positions, uvs, corner_parts), cap_mesh))
    moves = seat(source, info["clips"])
    with open(folder / f"levels{number}.bin", "wb") as file:
        for level in levels:
            write(file, level)
    source["bone_rows"].astype("<f4").tofile(folder / f"bones{number}.bin")
    brightness = [float(luminance[parts == part].mean()) if (parts == part).any() else 0.2
                  for part in (TOP, BOTTOM, HAIR)]
    (folder / f"levels{number}.json").write_text(json.dumps({
        "levels": len(levels), "brightness": brightness, "cap_middle": cap_middle.tolist(),
        "cap_size": cap_size.tolist(), "can_wear_cap": number not in WEARS_HAT}))
    print(f"character {number}: triangles", [len(level["faces"]) for level in levels],
          "vertices", [len(level["v"]) for level in levels], "moved", moves)


def main():
    folder, *numbers = sys.argv[sys.argv.index("--") + 1:]
    for number in numbers:
        refine(Path(folder), int(number))


main()
