# Lets the shirt and the shorts of a player lie on the body as cloth (see generate_players.py): they get the weights of
# the skin under them, evened out as cloth evens out what it covers, and bones of their own along the loose hems, which
# the game swings and lays on the legs and the arms (see cloth_bones.gd). The skin under the cloth is taken away, and
# drawn in toward the hems, so that it never shows through.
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

## Chains per side, and how far (m) above the hem their joints lie
SHIRT = {"part": "shirt", "chains": 6, "joints": (0.20, 0.13, 0.065, 0.0), "fade": 0.05}
SHORTS = {"part": "shorts", "chains": 8, "joints": (0.15, 0.075, 0.0), "fade": 0.05}
SLEEVE = {"part": "sleeve", "chains": 5, "joints": (0.08, 0.0), "fade": 0.04}
## The bones the chains hang from
HIPS, THIGH, SHIN, SHOULDER, ELBOW = "root", "upperleg01.", "lowerleg01.", "upperarm01.", "lowerarm01."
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
CLEAR_OF_SHORTS = 0.006
## Skin farther (m) under the cloth than this is taken away; nearer to a hem it is drawn in by up to so much
SKIN_KEPT = 0.085
SKIN_DRAWN_IN = 0.015
SKIN_REACH = 0.09
## How far (m) under the hem the skin is drawn in all the way
DRAWN_IN_OVER = 0.025
## How far (m) the shorts are drawn in under the shirt
SHORTS_DRAWN_IN = 0.014


def fit(rig, body, skin, shirt, shorts, sleeveless):
    """Fits the baked `shirt` and `shorts` to the baked `body` of `rig`. `skin`: the whole skin of the body, with its
    weights."""
    tree = cloth_drape.bvh(skin)
    # Where MPFB laid the cloth into this body, unlike the default one, it goes back out
    cloth_drape.pushed_out(shorts, tree, CLEAR_OF_SKIN)
    cloth_drape.pushed_out(shirt, tree, CLEAR_OF_SKIN)
    cloth_drape.pushed_out(shirt, cloth_drape.bvh(shorts), CLEAR_OF_SHORTS, 0.03)
    depths = {}
    for garment in (shirt, shorts):
        depths[garment] = cloth_drape.edge_distances(garment, cloth_drape.open_edges(garment), 1.0)
    chains = {shirt: hem_chains(rig, shirt), shorts: leg_chains(rig, shorts)}
    if not sleeveless:
        chains[shirt] += sleeve_chains(rig, shirt)
    add_bones(rig, chains[shirt] + chains[shorts])
    for garment in (shirt, shorts):
        weigh(rig, garment, skin, chains[garment], sleeveless and garment is shirt)
    draw_in(shorts, [(shirt, depths[shirt])], SHORTS_DRAWN_IN, 0.010, None)
    draw_in(body, [(shirt, depths[shirt]), (shorts, depths[shorts])], SKIN_DRAWN_IN, DRAWN_IN_OVER, SKIN_KEPT)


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


def _hem_near(garment, point):
    loops = cloth_drape.open_edges(garment)
    vertices = garment.data.vertices
    return min(loops, key=lambda loop: (sum((vertices[v].co for v in loop), Vector()) / len(loop) - point).length)


def _chains(limb, angles, garment, reach):
    tree = cloth_drape.bvh(garment)
    return [
        {"limb": limb, "angle": angle, "index": index, "points": limb.chain_points(tree, angle, reach)}
        for index, angle in enumerate(angles)
    ]


def hem_chains(rig, shirt):
    """Around the lower edge of the shirt, hanging from the hips."""
    hem = min(cloth_drape.open_edges(shirt), key=lambda loop: cloth_drape.height_of(shirt, loop))
    vertices = shirt.data.vertices
    center = sum((vertices[v].co for v in hem), Vector()) / len(hem)
    chains = []
    count = SHIRT["chains"]
    for side in ("L", "R"):
        limb = Limb(SHIRT, side, HIPS, center + Vector((0.0, 0.0, 0.5)), center, shirt, hem)
        chains += _chains(limb, [math.pi * ((i + 0.5) / count - 0.5) for i in range(count)], shirt, 0.4)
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
        parent = bones[chain["limb"].parent]
        for joint, point in enumerate(points):
            bone = bones.new(bone_name(chain, joint))
            bone.head = point
            following = points[joint + 1] if joint + 1 < len(points) else point + (point - points[joint - 1]) * 0.3
            bone.tail = following
            bone.parent = parent
            bone.use_connect = False
            parent = bone
    bpy.ops.object.mode_set(mode="OBJECT")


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
    reached = _ease((top - above) / limb.spec["fade"])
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


def draw_in(obj, garments, amount, over, kept):
    """Draws `obj` in where it lies under the `garments` (with how far their cloth is from its open edges), by
    `amount` (m) from `over` (m) under them on, and removes it farther than `kept` (m) under them."""
    trees = []
    for garment, depths in garments:
        mesh = garment.data
        faces = [tuple(p.vertices) for p in mesh.polygons]
        trees.append((BVHTree.FromPolygons([v.co for v in mesh.vertices], faces), faces, depths))
    depth = {}
    normals = [v.normal.copy() for v in obj.data.vertices]
    for vertex in obj.data.vertices:
        deepest = 0.0
        for tree, faces, depths in trees:
            _hit, _normal, face, _distance = tree.ray_cast(vertex.co - normals[vertex.index] * 0.008, normals[vertex.index], SKIN_REACH)
            if face is not None:
                deepest = max(deepest, min(depths.get(v, 1.0) for v in faces[face]))
        if deepest > 0.0:
            depth[vertex.index] = deepest
    for index, under in depth.items():
        obj.data.vertices[index].co -= normals[index] * amount * _ease(under / over)
    if kept is None:
        return
    hidden = {v for v, under in depth.items() if under > kept}
    import bmesh

    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.delete(bm, geom=[f for f in bm.faces if all(v.index in hidden for v in f.verts)], context="FACES")
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
    bm.to_mesh(obj.data)
    bm.free()
