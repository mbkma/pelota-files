# Lets the shirt and the shorts of a player lie on the body as cloth (see generate_players.py): they get the weights of
# the skin under them, evened out as cloth evens out what it covers, and bones of their own along the loose hems, which
# the game swings and lays on the body (see cloth_bones.gd). The body under them is whole: its vertex colors say how deep
# it lies under each garment, and the skin's shader hides it while the garment is worn. The vertex colors of the garments
# say where the skin is under them, for wet cloth to stick to it.
#
# A cloth bone is named cloth_<part>_<chain>_<joint>.<side>: the chains run down to the hem side by side around the limb,
# their last joint lies on the hem.

import math

import bpy
import cloth_drape
import numpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

## Chains per side, how far (m) above the hem their joints lie, how far (m) the cloth takes to bend from one to the next
## and to go over from moving with the skin
SHIRT = {"part": "shirt", "chains": 6, "joints": (0.24, 0.16, 0.08, 0.0), "fade": 0.06, "begins_over": 0.15}
SHORTS = {"part": "shorts", "chains": 8, "joints": (0.12, 0.06, 0.0), "fade": 0.05, "begins_over": 0.05}
SLEEVE = {"part": "sleeve", "chains": 5, "joints": (0.08, 0.0), "fade": 0.04, "begins_over": 0.04}
## Joints of the chain a ponytail swings on
TAIL_JOINTS = 4
## The bones the chains hang from
HIPS, RIBS, THIGH, SHIN, SHOULDER, ELBOW = "root", "spine03", "upperleg01.", "lowerleg01.", "upperarm01.", "lowerarm01."
## The chains of the shirt hang from these, from the middle of the front to that of the back: leaning forward the front
## hangs down from the waist, instead of folding up between chest and hips, and the back stays on the seat
SHIRT_PARENTS = ("spine05", "spine05", HIPS, HIPS, HIPS, HIPS)
## Directions around a limb the course of a hem is kept in
HEM_STEPS = 48
## Passes the weights of the cloth are evened out in (over the edges of its mesh, about 1 cm long): fully where it hangs
## farther than LOOSE[1] (m) off the skin, not at all where it lies nearer than LOOSE[0]
WEIGHT_PASSES = 16
LOOSE = (0.008, 0.035)
## Most bones a vertex of the cloth moves with: those of the body and those of the cloth
BODY_BONES = 4
CLOTH_BONES = 4
## Distance (m) kept from the skin and, by the shirt, from the shorts
CLEAR_OF_SKIN = 0.005
CLEAR_OF_SHORTS = 0.009
## Passes the directions the cloth lies off the body in are evened out in, for it to span the hollows, as between the two
## sides of the seat
EVENED = 12
## How far (m) over the skin its cloth may lie, and the depth under a garment (m, from its nearest edge) that is a full
## vertex color
SKIN_REACH = 0.09
FULL_DEPTH = 0.1
## Skin this deep (m) under a garment is surely covered by it
DEEP = 0.03
## The distance (m) between cloth and skin that is a full vertex color, and how near wet cloth comes to the skin and, as
## a shirt, to the shorts
FULL_GAP = 0.03
STUCK_TO_SKIN = 0.003
STUCK_TO_SHORTS = 0.006
## Wet cloth does not move farther (m) than about this: it bridges the hollows of the body
STUCK_WAY = 0.018
## The shorts are tucked in under the shirt from this far (m) below its hem on, all the way so far above it
TUCKED_FROM = 0.03
TUCKED_AT = 0.01
## So far (m) above its hem the creases of the shirt are ironed out
EVEN_HEM = 0.12
## The shirt hangs straight from this far (m) over the bone of the lower ribs, so far (m) off the hips
HANGS_FROM = 0.10
## This share of its way to the skin is left when the shirt is taken in to the body
SHIRT_EASE = 0.4
OFF_THE_HIPS = 0.012

## The legs of the shorts begin this far (m) below the hip joints, end at this share of the thigh and are so much (m)
## wider than it
CROTCH_BELOW = 0.07
LEG_LENGTH = 0.56
LEG_EASE = 0.018
## Between the legs, this near (m, fully and at all) to the middle of the body, the cloth goes along with both of them
## alike: with the nearer one, the sides would cross when the legs part
GUSSET = (0.025, 0.07)
GUSSET_PASSES = 60
## The shorts rest on the seat from this far (m) below the hip joints to this far above
SEAT_REACH = (0.20, 0.12)


def fit(rig, body, skin, shirt, shorts, sleeveless):
    """Fits the baked `shirt` and `shorts` to the baked `body` of `rig`. `skin`: the whole skin of the body, with its
    weights. Returns how deep (m) the vertices of the body lie under the shirt and under the shorts."""
    tree = cloth_drape.bvh(skin)
    # Where MPFB laid the cloth into this body, unlike the default one, it goes back out
    cloth_drape.pushed_out(shorts, tree, CLEAR_OF_SKIN, evened=EVENED)
    hip = _bone(rig, THIGH + "L").z
    for side in ("L", "R"):
        cloth_drape.leg_cut(
            shorts, tree, _bone(rig, THIGH + side), _bone(rig, SHIN + side), hip - CROTCH_BELOW, LEG_LENGTH, LEG_EASE, 0.2
        )
    cloth_drape.rested_on_seat(
        shorts, tree, hip - SEAT_REACH[0], hip - CROTCH_BELOW - 0.015, hip + SEAT_REACH[1], CLEAR_OF_SKIN, 0.15
    )
    cloth_drape.pushed_out(shorts, tree, CLEAR_OF_SKIN, evened=EVENED)
    # Cut and pushed around, the cloth between the legs lies in crossing folds
    cloth_drape.stretched(shorts, lambda co: _between_legs(co, hip), GUSSET_PASSES * 5)
    cloth_drape.pushed_out(shorts, tree, CLEAR_OF_SKIN, evened=EVENED)
    cloth_drape.hung_straight(shirt, [tree, cloth_drape.bvh(shorts)], _bone(rig, RIBS).z + HANGS_FROM, OFF_THE_HIPS, 0.2)
    hem = min(cloth_drape.open_edges(shirt), key=lambda loop: cloth_drape.height_of(shirt, loop))
    cloth_drape.unfolded(shirt, _bone(rig, RIBS).z)
    cloth_drape.tailored(shirt, tree, SHIRT_EASE, CLEAR_OF_SKIN)
    cloth_drape.evened(shirt, hem, EVEN_HEM, 24)
    cloth_drape.pushed_out(shirt, tree, CLEAR_OF_SKIN, evened=EVENED)
    cloth_drape.pushed_out(shirt, cloth_drape.bvh(shorts), CLEAR_OF_SHORTS, 0.03, EVENED)
    cloth_drape.evened(shirt, hem, EVEN_HEM, 6)
    depths = {}
    for garment in (shirt, shorts):
        depths[garment] = cloth_drape.edge_distances(garment, cloth_drape.open_edges(garment), 1.0)
    chains = {shirt: hem_chains(rig, shirt), shorts: leg_chains(rig, shorts)}
    if not sleeveless:
        chains[shirt] += sleeve_chains(rig, shirt)
    add_bones(rig, chains[shirt] + chains[shorts])
    for garment in (shirt, shorts):
        weigh(rig, garment, skin, chains[garment], sleeveless and garment is shirt)
    note_skin_under(shorts, [(tree, STUCK_TO_SKIN)], tucked_under(shorts, shirt, hem, depths[shirt]))
    note_skin_under(shirt, [(tree, STUCK_TO_SKIN), (cloth_drape.bvh(shorts), STUCK_TO_SHORTS)], {})
    return depths_under(body, shirt, depths[shirt]), depths_under(body, shorts, depths[shorts])


class Limb:
    """The part of the body the chains of a garment hang around: its axis, from `top` down to `bottom`, and how far
    along it the hem runs."""

    def __init__(self, spec, side, parent, top, bottom, garment, loop):
        self.spec, self.side, self.parent = spec, side, parent
        self.top = top
        self.axis = (bottom - top).normalized()
        # Angle 0 points away from the middle of the body, so the chains of both sides mirror each other
        out = Vector((1.0 if side == "L" else -1.0, 0.0, 0.0))
        self.x = (out - self.axis * out.dot(self.axis)).normalized()
        self.y = Vector((0.0, 1.0, 0.0))
        self.y = (self.y - self.axis * self.y.dot(self.axis) - self.x * self.y.dot(self.x)).normalized()
        ## The cloth hanging from this limb: its vertices up to the first joints, with their way (m) to the hem
        self.cloth = cloth_drape.edge_distances(garment, [loop], spec["joints"][0] * 1.5)
        edge = [garment.data.vertices[v].co for v in loop]
        angles = numpy.array([self.angle(p) for p in edge])
        along = numpy.array([self.along(p) for p in edge])
        ## How far along the axis the hem runs, by the angle around it (in steps of a turn)
        self.hems = []
        for step in range(HEM_STEPS):
            apart = (angles - 2.0 * math.pi * step / HEM_STEPS + math.pi) % (2.0 * math.pi) - math.pi
            near = numpy.exp(-((apart / 0.25) ** 2)) + 1e-12
            self.hems.append(float((along * near).sum() / near.sum()))

    def hem(self, angle):
        step = angle % (2.0 * math.pi) / (2.0 * math.pi) * HEM_STEPS
        low = int(step) % HEM_STEPS
        return self.hems[low] + (self.hems[(low + 1) % HEM_STEPS] - self.hems[low]) * (step - int(step))

    def along(self, point):
        return (point - self.top).dot(self.axis)

    def angle(self, point):
        away = point - self.top
        return math.atan2(away.dot(self.y), away.dot(self.x))

    def chain_points(self, tree, angle, reach):
        """Joints of the chain at `angle` around the axis, on the cloth."""
        out = self.x * math.cos(angle) + self.y * math.sin(angle)
        points = []
        radius = None
        for above in reversed(self.spec["joints"]):
            # Just above the hem, where there still is cloth to hit
            center = self.top + self.axis * (self.hem(angle) - max(above, 0.012))
            hit = tree.ray_cast(center, out, reach)[0]
            assert hit is not None or radius is not None, "No cloth around the %s" % self.spec["part"]
            # Between the legs there is none above the crotch
            if hit is not None and (radius is None or (hit - center).length < radius * 1.4):
                radius = (hit - center).length
            points.insert(0, center + out * radius + self.axis * (max(above, 0.012) - above))
        return points


def _bone(rig, name):
    return rig.data.bones[name].head_local.copy()


def _between_legs(point, hip):
    """How much (0 to 1) the cloth at `point` spans from leg to leg, around the crotch. `hip`: height of the hip joints."""
    aside = _ease((abs(point.x) - GUSSET[0]) / (GUSSET[1] - GUSSET[0]))
    crotch = hip - CROTCH_BELOW
    return (1.0 - aside) * _ease((hip + 0.03 - point.z) / 0.05) * _ease((point.z - crotch + 0.10) / 0.05)


def _hem_near(garment, point):
    loops = cloth_drape.open_edges(garment)
    vertices = garment.data.vertices
    return min(loops, key=lambda loop: (sum((vertices[v].co for v in loop), Vector()) / len(loop) - point).length)


def _chains(limb, angles, garment, reach):
    tree = cloth_drape.bvh(garment)
    return [
        {"limb": limb, "angle": angle, "index": index, "parent": limb.parent, "points": limb.chain_points(tree, angle, reach)}
        for index, angle in enumerate(angles)
    ]


def hem_chains(rig, shirt):
    """Around the lower part of the shirt (see SHIRT_PARENTS)."""
    hem = min(cloth_drape.open_edges(shirt), key=lambda loop: cloth_drape.height_of(shirt, loop))
    vertices = shirt.data.vertices
    center = sum((vertices[v].co for v in hem), Vector()) / len(hem)
    chains = []
    count = SHIRT["chains"]
    for side in ("L", "R"):
        limb = Limb(SHIRT, side, HIPS, center + Vector((0.0, 0.0, 0.5)), center, shirt, hem)
        chains += _chains(limb, [math.pi * ((i + 0.5) / count - 0.5) for i in range(count)], shirt, 0.4)
    for chain in chains:
        chain["parent"] = SHIRT_PARENTS[chain["index"]]
    return chains


def leg_chains(rig, shorts):
    chains = []
    count = SHORTS["chains"]
    for side in ("L", "R"):
        hip, knee = _bone(rig, THIGH + side), _bone(rig, SHIN + side)
        limb = Limb(SHORTS, side, THIGH + side, hip, knee, shorts, _hem_near(shorts, hip.lerp(knee, 0.6)))
        chains += _chains(limb, [2.0 * math.pi * i / count for i in range(count)], shorts, 0.25)
    return chains


def sleeve_chains(rig, shirt):
    chains = []
    count = SLEEVE["chains"]
    for side in ("L", "R"):
        shoulder, elbow = _bone(rig, SHOULDER + side), _bone(rig, ELBOW + side)
        limb = Limb(SLEEVE, side, SHOULDER + side, shoulder, elbow, shirt, _hem_near(shirt, shoulder.lerp(elbow, 0.6)))
        chains += _chains(limb, [2.0 * math.pi * i / count for i in range(count)], shirt, 0.2)
    return chains


def bone_name(chain, joint):
    return "cloth_%s_%d_%d.%s" % (chain["limb"].spec["part"], chain["index"], joint, chain["limb"].side)


def add_bones(rig, chains):
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")
    bones = rig.data.edit_bones
    for chain in chains:
        points = chain["points"]
        parent = bones[chain["parent"]]
        for joint, point in enumerate(points):
            bone = bones.new(bone_name(chain, joint))
            bone.head = point
            following = points[joint + 1] if joint + 1 < len(points) else point + (point - points[joint - 1]) * 0.3
            bone.tail = following
            bone.parent = parent
            bone.use_connect = False
            parent = bone
    bpy.ops.object.mode_set(mode="OBJECT")


def hang_tail(rig, hair, way, shares):
    """Gives the tail of a ponytail, which runs along `way`, a chain of bones to swing on, named as the cloth's are: the
    vertices of `hair` in `shares` move with it, each lying that far (0 to 1) down the tail."""
    joints = [way[round(i * (len(way) - 1) / (TAIL_JOINTS - 1))] for i in range(TAIL_JOINTS)]
    names = ["cloth_tail_0_%d.L" % joint for joint in range(TAIL_JOINTS)]
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")
    parent = rig.data.edit_bones["head"]
    for joint, name in enumerate(names):
        bone = rig.data.edit_bones.new(name)
        bone.head = joints[joint]
        bone.tail = joints[joint + 1] if joint + 1 < TAIL_JOINTS else joints[joint] + (joints[joint] - joints[joint - 1]) * 0.3
        bone.parent, bone.use_connect = parent, False
        parent = bone
    bpy.ops.object.mode_set(mode="OBJECT")
    groups = [hair.vertex_groups["head"]] + [hair.vertex_groups.new(name=name) for name in names[:-1]]
    for vertex, share in shares.items():
        # A bone turns what lies below its joint: smoothly from one to the next
        place = min(share * (TAIL_JOINTS - 1) + 0.5, TAIL_JOINTS - 1.0)
        low = min(int(place), TAIL_JOINTS - 2)
        groups[0].remove([vertex])
        groups[low].add([vertex], 1.0 - (place - low), "ADD")
        groups[low + 1].add([vertex], place - low, "ADD")


def _skin_weights(rig, skin):
    """The bones the skin moves with and the weights (vertices x bones), and a tree of its vertices."""
    bones = [bone.name for bone in rig.data.bones if bone.use_deform and not bone.name.startswith("cloth_")]
    column = {name: i for i, name in enumerate(bones)}
    columns = {g.index: column[g.name] for g in skin.vertex_groups if g.name in column}
    weights = numpy.zeros((len(skin.data.vertices), len(bones)))
    tree = KDTree(len(skin.data.vertices))
    for vertex in skin.data.vertices:
        tree.insert(vertex.co, vertex.index)
        for element in vertex.groups:
            if element.group in columns:
                weights[vertex.index, columns[element.group]] = element.weight
    tree.balance()
    return bones, weights / numpy.maximum(weights.sum(axis=1, keepdims=True), 1e-9), tree


def weigh(rig, garment, skin, chains, sleeveless):
    """Weights every vertex of the garment: with the skin under it, and near the loose hems with the bones there."""
    bones, skin_weights, tree = _skin_weights(rig, skin)
    vertices = garment.data.vertices
    weights = numpy.zeros((len(vertices), len(bones)))
    surface = cloth_drape.bvh(skin)
    loose = numpy.zeros((len(vertices), 1))
    for vertex in vertices:
        off = surface.find_nearest(vertex.co)[3]
        loose[vertex.index] = 0.1 + 0.8 * _ease((off - LOOSE[0]) / (LOOSE[1] - LOOSE[0]))
        found = tree.find_n(vertex.co, 6)
        shares = numpy.array([1.0 / (distance + 0.002) ** 2 for _co, _i, distance in found])
        weights[vertex.index] = (skin_weights[[i for _co, i, _d in found]] * shares[:, None]).sum(axis=0) / shares.sum()
    a, b = numpy.array([e.vertices[:] for e in garment.data.edges]).T
    beside = numpy.maximum(numpy.bincount(a, minlength=len(vertices)) + numpy.bincount(b, minlength=len(vertices)), 1)
    under = weights
    for _ in range(WEIGHT_PASSES):
        total = numpy.zeros_like(weights)
        numpy.add.at(total, a, weights[b])
        numpy.add.at(total, b, weights[a])
        weights = under * (1.0 - loose) + total / beside[:, None] * loose
    if garment.name.startswith("Shorts"):
        hip = _bone(rig, THIGH + "L").z
        shared = numpy.array([[_between_legs(v.co, hip)] for v in vertices])
        under = weights
        for _ in range(GUSSET_PASSES):
            total = numpy.zeros_like(weights)
            numpy.add.at(total, a, weights[b])
            numpy.add.at(total, b, weights[a])
            weights = under * (1.0 - shared) + total / beside[:, None] * shared
    if garment.name.startswith("Shirt"):
        # The shirt hangs over the hips: it does not go along with the thighs, they push it (see cloth_bones.gd)
        hips = bones.index(HIPS)
        for i, name in enumerate(bones):
            if name.startswith("upperleg"):
                weights[:, hips] += weights[:, i]
                weights[:, i] = 0.0
    if sleeveless:
        # The armholes lie on the ribs, they do not go up with the arms
        arms = [i for i, name in enumerate(bones) if name.startswith(("upperarm", "lowerarm"))]
        shoulder = _bone(rig, SHOULDER + "L").z
        for vertex in vertices:
            weights[vertex.index, arms] *= 1.0 - 0.85 * _ease((shoulder - vertex.co.z - 0.02) / 0.08)
    weights = _strongest(weights, BODY_BONES)
    cloth = [{} for _ in vertices]
    limbs = {}
    for chain in chains:
        limbs.setdefault(chain["limb"].spec["part"], []).append(chain)
    for part, around in limbs.items():
        near = {}
        for chain in around:
            for index, way in chain["limb"].cloth.items():
                # In the crotch the cloth belongs to the leg whose hem is nearer
                if index not in near or way < near[index][0]:
                    near[index] = (way, chain["limb"])
        for index, (_way, limb) in near.items():
            # The shirt's hem is one ring made of both sides
            chosen = around if part == "shirt" else [chain for chain in around if chain["limb"] is limb]
            cloth[index].update(_chain_weights(vertices[index].co, chosen, part))
    garment.vertex_groups.clear()
    groups = {}

    def add(index, name, weight):
        if weight > 0.004:
            if name not in groups:
                groups[name] = garment.vertex_groups.new(name=name)
            groups[name].add([index], float(weight), "REPLACE")

    for index in range(len(vertices)):
        left = 1.0 - sum(cloth[index].values())
        for column in numpy.nonzero(weights[index])[0]:
            add(index, bones[column], weights[index, column] * left)
        for name, weight in cloth[index].items():
            add(index, name, weight)


def _strongest(weights, count):
    weakest = numpy.sort(weights, axis=1)[:, -count][:, None]
    weights = numpy.where(weights >= weakest, weights, 0.0)
    return weights / weights.sum(axis=1, keepdims=True)


def _chain_weights(point, chains, part):
    """Weights of the cloth bones for the cloth at `point`: of the two chains next to it, down their joints."""
    limb = chains[0]["limb"]
    above = limb.hem(limb.angle(point)) - limb.along(point)
    joints = limb.spec["joints"]
    top = joints[0]
    if above > top:
        return {}
    reached = _ease((top - above) / limb.spec["begins_over"])
    if reached <= 0.0:
        return {}
    # Angles all around: those of the right side of the shirt are mirrored
    here = _around(limb, point)
    placed = sorted((_around(limb, chain["points"][-1] if part != "shirt" else chain["points"][0]), i) for i, chain in enumerate(chains))
    after = next((k for k, (angle, _i) in enumerate(placed) if angle >= here), 0)
    before = after - 1
    span = (placed[after][0] - placed[before][0]) % (2.0 * math.pi)
    share = ((here - placed[before][0]) % (2.0 * math.pi)) / span
    weights = {}
    for k, part_share in ((before, 1.0 - share), (after, share)):
        chain = chains[placed[k][1]]
        lower = 1.0
        for joint in range(len(joints) - 2, -1, -1):
            # Half a fade above the joint to half a fade below it the bend goes over from the bone above
            taken = lower if joint == 0 else lower * _ease((joints[joint] - above) / limb.spec["fade"] + 0.5)
            weights[bone_name(chain, joint)] = weights.get(bone_name(chain, joint), 0.0) + part_share * reached * taken
            lower -= taken
    return weights


def _around(limb, point):
    return limb.angle(point) % (2.0 * math.pi)


def _ease(value):
    value = min(1.0, max(0.0, value))
    return value * value * (3.0 - 2.0 * value)


def depths_under(obj, garment, depths):
    """How far (m) under `garment` the vertices of `obj` lie that it covers: the way to its nearest open edge (`depths`, by
    the vertices of the garment)."""
    mesh = garment.data
    faces = [tuple(p.vertices) for p in mesh.polygons]
    tree = BVHTree.FromPolygons([v.co for v in mesh.vertices], faces)
    under = {}
    for vertex in obj.data.vertices:
        normal = vertex.normal
        _hit, _normal, face, _distance = tree.ray_cast(vertex.co - normal * 0.008, normal, SKIN_REACH)
        if face is not None:
            under[vertex.index] = min(depths.get(v, 1.0) for v in faces[face])
    # Where a fold of the skin looks past the cloth, it is as deep under it as the skin around it
    beside = cloth_drape.neighbors(obj)
    for _ in range(4):
        missed = {}
        for v, others in beside.items():
            around = [under[o] for o in others if o in under]
            if v not in under and len(around) * 2 >= len(others) and min(around) > DEEP:
                missed[v] = min(around)
        under.update(missed)
    return under


def tucked_under(shorts, shirt, hem, depths):
    """How far (0 to 1) the vertices of the shorts are tucked in under the shirt, whose lower edge is `hem`."""
    tucked = {v: _ease((under + TUCKED_FROM) / (TUCKED_FROM + TUCKED_AT)) for v, under in depths_under(shorts, shirt, depths).items()}
    edge = KDTree(len(hem))
    for v in hem:
        edge.insert(shirt.data.vertices[v].co, v)
    edge.balance()
    for vertex in shorts.data.vertices:
        if vertex.index not in tucked:
            away = edge.find(vertex.co)[2]
            tucked[vertex.index] = _ease((TUCKED_FROM - away) / (TUCKED_FROM + TUCKED_AT))
    return tucked


def note_skin_under(garment, surfaces, tucked):
    """Colors the vertices of `garment` with the way to the nearest of the `surfaces` (BVHTrees, and how near wet cloth
    comes to each): red and green its direction (an octahedral map, away from the surface), blue its length. Alpha: how
    far (0 to 1) it is `tucked` in under another garment."""
    colors = garment.data.color_attributes.new("Color", "FLOAT_COLOR", "POINT")
    garment.data.color_attributes.active_color = colors
    gaps, directions = {}, {}
    for vertex in garment.data.vertices:
        gap, away = 1.0, vertex.normal
        for tree, kept in surfaces:
            point, normal, _face, _distance = tree.find_nearest(vertex.co)
            height = (vertex.co - point).length - kept
            if height < gap:
                gap = height
                away = normal if (vertex.co - point).dot(normal) <= 0.002 else (vertex.co - point).normalized()
        gap = max(0.0, gap)
        # Where the skin nearby faces elsewhere, as in the armpits, the cloth stays off it
        gaps[vertex.index] = STUCK_WAY * math.tanh(gap / STUCK_WAY) * _ease((away.dot(vertex.normal) - 0.55) / 0.35)
        directions[vertex.index] = away
    beside = cloth_drape.neighbors(garment)
    directions = cloth_drape.evened_directions(directions, beside, EVENED)
    for _ in range(6):
        gaps = {v: min(gap, (gap + sum(gaps[o] for o in beside[v])) / (1 + len(beside[v]))) for v, gap in gaps.items()}
    for index, gap in gaps.items():
        colors.data[index].color = (*octahedral(directions[index]), min(1.0, gap / FULL_GAP), tucked.get(index, 0.0))


def octahedral(direction):
    """`direction` as two numbers from 0 to 1, in the axes of the game (y up, z to the front)."""
    x, y, z = direction.x, direction.z, -direction.y
    size = abs(x) + abs(y) + abs(z)
    x, y = x / size, y / size
    if z < 0.0:
        x, y = (1.0 - abs(y)) * math.copysign(1.0, x), (1.0 - abs(x)) * math.copysign(1.0, y)
    return x * 0.5 + 0.5, y * 0.5 + 0.5
