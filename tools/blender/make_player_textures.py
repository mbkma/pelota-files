# Makes the textures of the player materials (scenes/player/materials/) in
# assets/textures/players/:
#   skin/    the skin tones (MakeHuman's skin textures, CC0) and a tiling pore normal map
#   eyes/    the eye colors (MakeHuman's eye textures, CC0)
#   kit/     the kit pattern masks every kit design picks from (red: the main color, green: the
#            second color, blue: the trim color; see KitDesign), a tiling knit normal map, the
#            shirt's and the shorts' fold normal maps (from their source assets) and the shoes'
#            mask and detail
#
# A garment's patterns are worked out per texel from where the texel lies on the default body:
# its position, its normal and how far it is from each of the garment's edges (collar, sleeves,
# hem, ...), all baked into the garment's UV layout. A new pattern is a new entry in PATTERNS.
#
# Usage (from anywhere, after make_player_kit.py):
#   blender -b --python tools/blender/make_player_textures.py [-- --kit | --cloth]
#
#   --kit    only the kit and the detail maps, not the skins and eyes
#   --cloth  only the folds, seams and stitches of the shirt and the shorts (cloth_details.py)

import heapq
import os
import shutil
import sys

import bpy
import numpy

sys.path.insert(0, os.path.dirname(__file__))
import cloth_details  # noqa: E402
import mpfb_setup  # noqa: E402

OUTPUT = os.path.join(mpfb_setup.PROJECT_ROOT, "assets", "textures", "players")
## Skin tones by name: their MakeHuman skin; darker ones are a tint over these (see PlayerAppearance)
SKINS = {
    "light": "young_caucasian_male",
    "light_2": "young_caucasian_male2",
    "light_mature": "middleage_caucasian_male",
    "olive": "young_asian_male",
    "olive_mature": "middleage_asian_male",
}
EYES = ["brown", "brownlight", "blue", "lightblue", "green", "grey", "bluegreen"]
# Eyes as muted as in photos, by the mean color of the iris
NATURAL_IRISES = {"greyblue": (0.44, 0.50, 0.54), "hazel": (0.44, 0.33, 0.25)}
## The trunk on the skins: left, right, top and bottom (shares of the picture, from its top left corner)
KID_TRUNK = (0.10, 0.655, 0.20, 0.66)
## The cheeks and the lips on the part of the skin the face is painted on (see FACE_RECT in skin.gdshader)
KID_CHEEKS = ((0.63, 0.315), (0.63, 0.615))
KID_LIPS = (0.70, 0.465)
MASK_SIZE = 1024
## Width (m) of the trims along the garments' edges
TRIM = 0.016


def main():
    mpfb_setup.empty_scene()
    mpfb_setup.enable_mpfb()
    for directory in ("skin", "eyes", "kit"):
        os.makedirs(os.path.join(OUTPUT, directory), exist_ok=True)
    if "--cloth" in sys.argv:
        make_kit_masks()
        return
    if "--kit" not in sys.argv:
        copy_skins_and_eyes()
    save_png(os.path.join(OUTPUT, "skin", "pores_normal.png"), normal_from_height(pore_height(512), 2.0))
    save_png(os.path.join(OUTPUT, "kit", "knit_normal.png"), normal_from_height(knit_height(256), 1.2))
    make_kit_masks()


def asset_file(subdir, name, filename):
    from bl_ext.blender_org.mpfb.services.locationservice import LocationService

    path = os.path.join(LocationService.get_user_data(subdir), name, filename)
    assert os.path.exists(path), "%s is missing: install the MakeHuman asset packs in MPFB" % path
    return path


def copy_skins_and_eyes():
    for tone, skin in SKINS.items():
        directory = os.path.dirname(asset_file("skins", skin, skin + ".mhmat"))
        texture = next(f for f in os.listdir(directory) if f.endswith("_diffuse.png") or "diffuse" in f)
        shutil.copy(os.path.join(directory, texture), os.path.join(OUTPUT, "skin", tone + ".png"))
    make_kid_skin()
    make_kid_face()
    for eye in EYES:
        shutil.copy(asset_file("eyes", "materials", eye + "_eye.png"), os.path.join(OUTPUT, "eyes", eye + ".png"))
    natural_brown(os.path.join(OUTPUT, "eyes", "brown.png"))
    for eye, color in NATURAL_IRISES.items():
        natural_iris(eye, color)


def make_kid_skin():
    """The light skin for the ball kids, plain where their clothes are."""
    image = bpy.data.images.load(os.path.join(OUTPUT, "skin", "light.png"))
    width, height = image.size
    pixels = numpy.array(image.pixels[:], dtype=numpy.float32).reshape(height, width, 4)
    left, right, top, bottom = KID_TRUNK
    y, x = numpy.mgrid[0:height, 0:width]
    x, y = x / width, 1.0 - y / height
    inside = numpy.minimum(numpy.minimum(x - left, right - x), numpy.minimum(y - top, bottom - y))
    share = numpy.clip(inside / 0.03, 0.0, 1.0)[:, :, None]
    plain = numpy.median(pixels[share[:, :, 0] > 0.9][:, :3], axis=0)
    pixels[:, :, :3] += (plain - pixels[:, :, :3]) * share
    bpy.data.images.remove(image)
    save_png(os.path.join(OUTPUT, "skin", "kid.png"), pixels)


def make_kid_face():
    """The face of the ball kids, in place of one painted from photos (see PlayerAppearance.plain_face_texture): rosy
    cheeks and paler lips, stored as half of how light they are against the skin."""
    size = 256
    y, x = numpy.mgrid[0:size, 0:size] / size
    y = 1.0 - y
    blush = sum(numpy.exp(-(((x - across) / 0.055) ** 2 + ((y - down) / 0.07) ** 2)) for across, down in KID_CHEEKS)
    pixels = numpy.ones((size, size, 4))
    pixels[:, :, :3] = (numpy.array((1.0, 0.72, 0.70)) * 0.5) ** (1.0 / 2.2)
    pixels[:, :, 3] = numpy.clip(blush, 0.0, 1.0) * 0.55
    across, down = KID_LIPS
    lips = numpy.clip(1.6 - numpy.hypot((x - across) / 0.045, (y - down) / 0.065), 0.0, 1.0)
    pixels[lips > 0.0, :3] = (numpy.array((1.12, 1.22, 1.18)) * 0.5) ** (1.0 / 2.2)
    pixels[:, :, 3] = numpy.maximum(pixels[:, :, 3], lips)
    save_png(os.path.join(OUTPUT, "faces", "plain", "kid.png"), pixels)


def natural_iris(eye, color):
    """Paints the eyes `eye`, with irises of the soft `color` in the pattern of MakeHuman's blue ones."""
    image = bpy.data.images.load(os.path.join(OUTPUT, "eyes", "blue.png"))
    width, height = image.size
    pixels = numpy.array(image.pixels[:], dtype=numpy.float32).reshape(height, width, 4)
    iris = numpy.clip((pixels[:, :, 2] - pixels[:, :, 0]) / 0.08, 0.0, 1.0)
    light = pixels[:, :, :3].mean(2)
    light = light / light[iris > 0.99].mean()
    painted = light[:, :, None] * numpy.array(color, dtype=numpy.float32)
    pixels[:, :, :3] += (numpy.clip(painted, 0.0, 1.0) - pixels[:, :, :3]) * iris[:, :, None]
    bpy.data.images.remove(image)
    save_png(os.path.join(OUTPUT, "eyes", eye + ".png"), pixels)


def natural_brown(path):
    """Turns the red irises of MakeHuman's brown eyes into brown ones."""
    image = bpy.data.images.load(path)
    width, height = image.size
    pixels = numpy.array(image.pixels[:], dtype=numpy.float32).reshape(height, width, 4)
    red, green = pixels[:, :, 0], pixels[:, :, 1]
    share = numpy.clip((red - green * 1.5) / 0.06, 0.0, 1.0)[:, :, None]
    brown = numpy.dstack((red * 0.95, red * 0.56, red * 0.30))
    pixels[:, :, :3] = pixels[:, :, :3] * (1.0 - share) + brown * share
    bpy.data.images.remove(image)
    save_png(path, pixels)


# Tiling detail maps ------------------------------------------------------------------------------


def tiling_noise(size, cells, seed):
    """Smooth tiling value noise in [0, 1] with `cells` cells across."""
    random = numpy.random.default_rng(seed)
    grid = random.random((cells, cells))
    coordinates = numpy.arange(size) * cells / size
    i0 = numpy.floor(coordinates).astype(int)
    f = coordinates - i0
    f = f * f * (3 - 2 * f)
    i1 = (i0 + 1) % cells
    rows = grid[i0][:, i0] * (1 - f)[None, :] + grid[i0][:, i1] * f[None, :]
    rows_next = grid[i1][:, i0] * (1 - f)[None, :] + grid[i1][:, i1] * f[None, :]
    return rows * (1 - f)[:, None] + rows_next * f[:, None]


def pore_height(size):
    """Skin: fine pores and soft unevenness."""
    pores = sum(tiling_noise(size, cells, seed) * weight for cells, seed, weight in ((128, 1, 0.6), (64, 2, 0.3), (16, 3, 0.1)))
    return 1.0 - numpy.clip((pores - 0.35) * 3.0, 0.0, 1.0) ** 2


def knit_height(size):
    """Jersey knit: rows of V-shaped loops."""
    y, x = numpy.mgrid[0:size, 0:size] / size
    columns, rows = 32, 40
    u = (x * columns) % 1.0
    v = (y * rows + numpy.abs(u - 0.5)) % 1.0
    loops = numpy.sin(u * numpy.pi) * numpy.sin(v * numpy.pi)
    return loops * 0.8 + tiling_noise(size, 32, 4) * 0.2


def normal_from_height(height, strength):
    dx = (numpy.roll(height, -1, axis=1) - numpy.roll(height, 1, axis=1)) * strength
    dy = (numpy.roll(height, -1, axis=0) - numpy.roll(height, 1, axis=0)) * strength
    normal = numpy.dstack((-dx, dy, numpy.ones_like(height)))
    normal /= numpy.linalg.norm(normal, axis=2, keepdims=True)
    return numpy.dstack((normal * 0.5 + 0.5, numpy.ones_like(height)))


# Kit pattern masks -------------------------------------------------------------------------------


def make_kit_masks():
    from bl_ext.blender_org.mpfb.services.humanservice import HumanService

    sys.path.insert(0, os.path.dirname(__file__))
    import make_player_kit

    basemesh = HumanService.create_human(macro_detail_dict=make_player_kit.AUTHOR_MACROS)
    mesh = make_player_kit.evaluated_body(basemesh)
    joints = make_player_kit.Landmarks(basemesh, mesh)
    bpy.context.scene.render.engine = "CYCLES"
    bpy.context.scene.cycles.samples = 1
    bpy.context.scene.cycles.device = "CPU"
    for garment, patterns in PATTERNS.items():
        path = os.path.join(mpfb_setup.KIT_DIR, garment, garment + ".mhclo")
        obj = HumanService.add_mhclo_asset(path, basemesh, asset_type="Clothes", subdiv_levels=0, set_up_rigging=False)
        edges = edge_distances(obj, EDGES[garment], joints)
        covered = bake(obj, "coverage")[:, :, 0] > 0.5
        surface = Surface(bake(obj, "position"), bake(obj, "normal"), {name: bake(obj, name) for name in edges}, joints, covered)
        for pattern, function in patterns.items():
            green, blue = function(surface)
            # Outside the garment the main color, which its edges blend into from afar
            outside = numpy.isnan(surface.x)
            green, blue = numpy.where(outside, 0.0, green), numpy.where(outside, 0.0, blue)
            mask = numpy.dstack((1.0 - numpy.maximum(green, blue), green, blue, numpy.ones_like(green)))
            if "--cloth" not in sys.argv:
                save_png(os.path.join(OUTPUT, "kit", "%s_%s.png" % (garment, pattern)), mask)
        if garment in cloth_details.FOLDS:
            make_cloth(obj, garment, edges, joints)
        bpy.data.objects.remove(obj)


## The fold normal map each source asset comes with, in its folder of player/kit/
SOURCE_FOLDS = "source_folds.png"


def make_cloth(obj, garment, edges, joints):
    """The garment's normal map (the source asset's folds with the folds, seams and stitches of cloth_details.py)
    and its detail (the shade in the folds and the stitches, as brightness around 0.5)."""
    size = cloth_details.SIZE
    covered = bake(obj, "coverage", size)[:, :, 0] > 0.5
    surface = Surface(bake(obj, "position", size), bake(obj, "normal", size), {name: bake(obj, name, size) for name in edges}, joints, covered)
    image = bpy.data.images.load(os.path.join(mpfb_setup.KIT_DIR, garment, SOURCE_FOLDS))
    image.scale(size, size)
    folds = numpy.array(image.pixels[:], dtype=numpy.float32).reshape(size, size, 4)[:, :, :3]
    bpy.data.images.remove(image)
    if "--dump" in sys.argv:
        # What cloth_details.make needs, to try folds without baking again
        numpy.savez(
            os.path.join(sys.argv[sys.argv.index("--dump") + 1], garment + ".npz"), x=surface.x, y=surface.y, z=surface.z,
            covered=covered, folds=folds, **{"edge_" + key: value for key, value in surface.edges.items()},
            **{"joint_" + key: numpy.array(value) for key, value in joints.joints.items()},
        )  # fmt: skip
    normal, detail = cloth_details.make(garment, surface, covered, folds)
    save_png(os.path.join(OUTPUT, "kit", garment + "_normal.png"), normal)
    save_png(os.path.join(OUTPUT, "kit", garment + "_detail.png"), detail)


## Edges of each garment the patterns measure from, by name: the garment's open edge (where it
## may be folded inside) within a radius (m) of the joints (e.g. the collar around the neck).
EDGES = {
    "shirt": {"collar": (("neck",), 0.15), "hem": (("pelvis",), 0.3), "sleeves": (("l-elbow", "r-elbow"), 0.16)},
    "shorts": {"waist": (("pelvis",), 0.25), "legs": (("l-knee", "r-knee"), 0.22)},
    "socks": {"cuffs": (("l-knee", "r-knee"), 0.32)},
}


def edge_distances(obj, wanted, joints):
    """Stores, for each wanted edge, every vertex's distance (m, along the mesh) to it as a
    color attribute of the same name."""
    import bmesh

    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.transform(obj.matrix_world)
    for name, (around, radius) in wanted.items():
        sources = [
            v for v in bm.verts
            if v.is_boundary and min((v.co - joints[joint]).length for joint in around) < radius
        ]
        assert sources, "%s: no %s edge" % (obj.name, name)
        distance = dijkstra(bm, sources)
        attribute = obj.data.color_attributes.new(name, "FLOAT_COLOR", "POINT")
        for index, value in enumerate(distance):
            attribute.data[index].color = (value, value, value, 1.0)
    bm.free()
    return list(wanted)


def dijkstra(bm, sources):
    bm.verts.ensure_lookup_table()
    distance = [1.0] * len(bm.verts)
    queue = [(0.0, v.index) for v in sources]
    for _, index in queue:
        distance[index] = 0.0
    heapq.heapify(queue)
    while queue:
        d, index = heapq.heappop(queue)
        if d > distance[index]:
            continue
        vertex = bm.verts[index]
        for edge in vertex.link_edges:
            other = edge.other_vert(vertex)
            nd = d + edge.calc_length()
            if nd < distance[other.index]:
                distance[other.index] = nd
                heapq.heappush(queue, (nd, other.index))
    return distance


def bake(obj, quantity, size=MASK_SIZE):
    """`quantity` ("coverage": 1 on the garment, "position", "normal" or a color attribute) of the
    default body's garment in every texel of its UV layout: an array (size, size, 3)."""
    material = bpy.data.materials.new("Bake")
    material.use_nodes = True
    nodes, links = material.node_tree.nodes, material.node_tree.links
    nodes.clear()
    output = nodes.new("ShaderNodeOutputMaterial")
    emission = nodes.new("ShaderNodeEmission")
    links.new(emission.outputs[0], output.inputs[0])
    if quantity == "coverage":
        emission.inputs[0].default_value = (1.0, 1.0, 1.0, 1.0)
    elif quantity in ("position", "normal"):
        geometry = nodes.new("ShaderNodeNewGeometry")
        links.new(geometry.outputs["Position" if quantity == "position" else "Normal"], emission.inputs[0])
    else:
        attribute = nodes.new("ShaderNodeAttribute")
        attribute.attribute_name = quantity
        links.new(attribute.outputs["Color"], emission.inputs[0])
    image = bpy.data.images.new("Bake", size, size, alpha=True, float_buffer=True)
    image.generated_color = (0.0, 0.0, 0.0, 1.0)
    texture = nodes.new("ShaderNodeTexImage")
    texture.image = image
    nodes.active = texture
    obj.data.materials.clear()
    obj.data.materials.append(material)
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.bake(type="EMIT", margin=8, use_clear=True)
    pixels = numpy.array(image.pixels[:], dtype=numpy.float32).reshape(size, size, 4)
    values = pixels[:, :, :3].copy()
    bpy.data.images.remove(image)
    bpy.data.materials.remove(material)
    return values


class Surface:
    """Where the garment's texels lie on the default body (see bake), with helpers for patterns:
    all in meters, x to the body's left, y to its back, z up."""

    def __init__(self, position, normal, edges, joints, covered):
        position = numpy.where(covered[:, :, None], position, numpy.nan)
        self.x, self.y, self.z = (position[:, :, i] for i in range(3))
        self.normal = normal
        self.edges = {name: numpy.where(covered, values[:, :, 0], numpy.nan) for name, values in edges.items()}
        self.joints = joints

    def near(self, edge, width=TRIM):
        return soft(width - self.edges[edge])

    def band(self, value, low, high):
        return soft(value - low) * soft(high - value)

    def zeros(self):
        return numpy.zeros_like(self.x)


def soft(value, width=0.002):
    """1 where `value` is above 0, fading over `width` (m), with no hard pixel steps."""
    return numpy.nan_to_num(numpy.clip(value / width + 0.5, 0.0, 1.0))


def smoothed(mask, radius=8):
    """`mask` with smooth, clean edges instead of the jitter of the mesh it was worked out on."""
    return numpy.clip((box_blur(numpy.nan_to_num(mask), radius) - 0.5) * 4.0 + 0.5, 0.0, 1.0)


def shirt_trims(s):
    return numpy.maximum(s.near("collar"), s.near("sleeves"))


def side_seams(s, width):
    """1 within `width` (m) of the seams down the sides of the shorts: the outer edges of their front and back panels in
    the UV layout. Measured along the cloth, so the folds do not tear it."""
    covered = ~numpy.isnan(s.x)
    steps = numpy.zeros_like(s.x)
    for axis in (s.x, s.y, s.z):
        steps[:, 1:] += numpy.nan_to_num(numpy.diff(axis, axis=1)) ** 2
    steps = numpy.sqrt(steps)
    # Texels on either side of a gap lie on different parts of the cloth
    steps[steps > 0.01] = 0.0
    from_left = numpy.cumsum(steps, axis=1)
    away = numpy.minimum(from_left, from_left[:, -1:] - from_left)
    # Not where a slanting hem ends a row on the inside of the leg
    return smoothed(soft(width - numpy.where(covered, away, numpy.nan)) * soft(numpy.abs(s.x) - 0.10), 3)


def segment_distance(s, a, b):
    """Distance (m) of every texel from the bone segment between joints `a` and `b`."""
    a, b = numpy.array(s.joints[a]), numpy.array(s.joints[b])
    points = numpy.dstack((s.x, s.y, s.z))
    axis = b - a
    t = numpy.clip(((points - a) @ axis) / (axis @ axis), 0.0, 1.0)
    return numpy.linalg.norm(points - (a + t[:, :, None] * axis), axis=2)


def shirt_shoulders(s):
    """1 on top of the shoulders and along the upper side of the sleeves: above a line that runs level over the chest and
    then down the arms. By the place on the body, as the cloth faces another way in every wrinkle."""
    shoulder, elbow = s.joints["l-shoulder"], s.joints["l-elbow"]
    out = numpy.abs(s.x)
    down = (elbow.z - shoulder.z) / (abs(elbow.x) - abs(shoulder.x))
    arm = shoulder.z + numpy.maximum(out - abs(shoulder.x), 0.0) * down
    return soft(s.z - arm + 0.045, 0.003)


def shirt_sleeves(s):
    """1 on the sleeves: nearer an upper arm than the spine."""
    spine = numpy.minimum(segment_distance(s, "pelvis", "spine-1"), segment_distance(s, "spine-1", "neck"))
    arms = numpy.minimum(*(segment_distance(s, side + "-shoulder", side + "-elbow") for side in ("l", "r")))
    return smoothed(soft(spine - arms - 0.02, 0.01), 3)


def torso_sides(s, low, high):
    """1 on the sides of the torso: between `low` and `high` degrees around the spine from the
    front (the body faces -y)."""
    center_y = (s.joints["spine-2"].y + s.joints["l-shoulder"].y) / 2
    angle = numpy.degrees(numpy.arctan2(numpy.abs(s.x), -(s.y - center_y)))
    return smoothed(s.band(angle, low, high) * 1.0, 3)


def cells(s, size, seed, stretch=(1.0, 1.0)):
    """For every texel the number of the randomly placed cell it is in and its distance (m) to the border of
    the cell, front and back of the garment alike: a base for prints."""
    rng = numpy.random.default_rng(seed)
    x, z = numpy.nan_to_num(s.x), numpy.nan_to_num(s.z)
    flip = numpy.nan_to_num(s.y) > s.joints["l-shoulder"].y
    u, v = numpy.where(flip, x + 5.0, x) / (size * stretch[0]), z / (size * stretch[1])
    iu, iv = numpy.floor(u).astype(int), numpy.floor(v).astype(int)
    jitter = rng.random((64, 64, 2))
    first, second = numpy.full_like(u, 9.0), numpy.full_like(u, 9.0)
    owner = numpy.zeros(u.shape, dtype=int)
    for du in (-1, 0, 1):
        for dv in (-1, 0, 1):
            cu, cv = iu + du, iv + dv
            offset = jitter[cu % 64, cv % 64]
            distance = numpy.hypot(cu + offset[..., 0] - u, cv + offset[..., 1] - v)
            closer = distance < first
            second = numpy.where(closer, first, numpy.minimum(second, distance))
            owner = numpy.where(closer, (cu % 64) * 64 + cv % 64, owner)
            first = numpy.where(closer, distance, first)
    return owner, (second - first) * size / 2.0


def shards(s, size, seed, stretch=(1.0, 1.0)):
    """A print of irregular shapes in the main, the second and the trim color."""
    owner, border = cells(s, size, seed, stretch)
    kind = numpy.random.default_rng(seed + 1).random(64 * 64)[owner]
    inside = soft(border - 0.001)
    return (kind > 0.45) * (kind < 0.78) * inside, (kind >= 0.78) * inside


def lines(value, spacing, width):
    """Lines of `width` (m) every `spacing` (m) of `value`."""
    return soft(width / 2.0 - numpy.abs((numpy.nan_to_num(value) + spacing / 2.0) % spacing - spacing / 2.0), 0.0012)


def heather(s):
    """Melange yarn: fine flecks of the second color, denser in clouds."""
    fine = tiling_noise(MASK_SIZE, 256, 21) * 0.5 + tiling_noise(MASK_SIZE, 128, 22) * 0.5
    clouds = tiling_noise(MASK_SIZE, 20, 23)
    return numpy.clip((fine - 0.62 + clouds * 0.25) * 4.0, 0.0, 0.85)


PATTERNS = {
    "shirt": {
        "trims": lambda s: (s.zeros(), shirt_trims(s)),
        "sleeves": lambda s: (shirt_sleeves(s), s.near("collar")),
        "yoke": lambda s: (soft(s.z - (s.joints["l-shoulder"].z - 0.09), 0.006), shirt_trims(s)),
        "block": lambda s: (
            numpy.maximum(soft(s.z - (s.joints["l-shoulder"].z - 0.17), 0.003), shirt_sleeves(s)), s.near("collar", 0.010),
        ),
        "chest_band": lambda s: (
            s.band(s.z, s.joints["l-shoulder"].z - 0.17, s.joints["l-shoulder"].z - 0.10),
            numpy.maximum(shirt_trims(s), s.band(numpy.abs(s.z - (s.joints["l-shoulder"].z - 0.135)), 0.035, 0.043)),
        ),
        "side_panels": lambda s: (
            torso_sides(s, 62.0, 118.0) * (1.0 - shirt_sleeves(s)) * soft(s.joints["l-shoulder"].z - 0.12 - s.z, 0.02),
            shirt_trims(s),
        ),
        "sash": lambda s: (s.band(s.z + s.x * 0.9, s.joints["pelvis"].z + 0.25, s.joints["pelvis"].z + 0.36), shirt_trims(s)),
        "fade": lambda s: (numpy.nan_to_num(numpy.clip(1.0 - s.edges["hem"] / 0.35, 0.0, 1.0)) ** 1.5, shirt_trims(s)),
        "shards": lambda s: shards(s, 0.055, 31, (1.0, 0.7)),
        "camo": lambda s: shards(s, 0.050, 47, (1.9, 0.6)),
        "grid": lambda s: (numpy.maximum(lines(s.x + 0.006 * numpy.sin(numpy.nan_to_num(s.z) * 60.0), 0.045, 0.005), lines(s.z + 0.006 * numpy.sin(numpy.nan_to_num(s.x) * 60.0), 0.045, 0.005)), s.zeros()),
        "pinstripes": lambda s: (lines(s.x, 0.022, 0.0016), s.near("collar", 0.008)),
        "heather": lambda s: (heather(s), shirt_trims(s)),
        "diagonals": lambda s: (numpy.maximum(lines(s.z + s.x * 1.6, 0.16, 0.004), lines(s.z - s.x * 2.2 + 0.03, 0.21, 0.004)), s.near("collar")),
        "shoulders": lambda s: (shirt_shoulders(s), s.near("collar", 0.010)),
        "collar": lambda s: (s.zeros(), s.near("collar", 0.012)),
    },
    "shorts": {
        "side_stripe": lambda s: (s.zeros(), side_seams(s, 0.016)),
        "waistband": lambda s: (s.near("waist", 0.035), s.near("legs")),
        "side_panels": lambda s: (side_seams(s, 0.045), s.near("legs")),
    },
    "socks": {
        "stripes": lambda s: (s.zeros(), numpy.maximum(s.band(s.edges["cuffs"], 0.018, 0.026), s.band(s.edges["cuffs"], 0.034, 0.042))),
    },
}


def box_blur(values, radius):
    result = values.copy()
    for axis in (0, 1):
        result = sum(numpy.roll(result, shift, axis=axis) for shift in range(-radius, radius + 1)) / (2 * radius + 1)
    return result


def save_png(path, rgba):
    """Saves an array (height, width, 4) with values in [0, 1], rows from the bottom, as PNG."""
    height, width = rgba.shape[:2]
    image = bpy.data.images.new(os.path.basename(path), width, height, alpha=True)
    image.pixels[:] = numpy.clip(numpy.nan_to_num(rgba), 0.0, 1.0).astype(numpy.float32).ravel()
    image.filepath_raw = path
    image.file_format = "PNG"
    image.save()
    bpy.data.images.remove(image)
    print("SAVED", path)


if __name__ == "__main__":
    main()
