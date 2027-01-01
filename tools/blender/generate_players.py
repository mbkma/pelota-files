# Generates the player bodies: for every MPFB human preset in pelota-files/player/presets/, the
# human with the game's rig, dressed in the tennis kit (see make_player_kit.py), exported as
# assets/models/players/<name>/<name>.glb for the player body importer
# (scenes/player/rig/player_body_import.gd).
#
# A preset is MPFB's own human format: shape it in MPFB (New human, Model) and save it with
# Presets > Save human preset, then copy the .json here. Only the shape and the eyelashes are used: the
# hair, the brows, the beard and the headwear are made by head_sculptor.py as player_looks.py says for
# the player's name, the rig, the clothes and all materials are the game's (skin, eye and hair colors are
# set in the player's appearance in Godot).
#
# Usage (from anywhere):
#   blender -b --python tools/blender/generate_players.py [-- [--preview DIR] name ...]
#
#   name           generates only the listed presets (default: all)
#   --preview DIR  also renders a front and a face view of each player into DIR

import json
import math
import os
import sys

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.kdtree import KDTree

sys.path.insert(0, os.path.dirname(__file__))
import cloth_fit  # noqa: E402
import head_sculptor as sculptor  # noqa: E402
import mpfb_setup  # noqa: E402
import player_looks  # noqa: E402

RIG = "default_no_toes"
## Kit garments every body wears, by mesh slot (see make_player_kit.py)
KIT = {
    "Shirt": "shirt",
    "Shorts": "shorts",
    "Socks": "socks",
    "Shoes": "shoes",
    "WristbandLeft": "wristband_left",
    "WristbandRight": "wristband_right",
}
## Body parts of the preset that are exported, by mesh slot (their MPFB object type)
BODY_PARTS = {"Eyes": "Eyes", "Eyelashes": "Eyelashes"}
## Slots exported with their MakeHuman texture (strands as alpha), which the game's hair material
## takes; the other slots get their materials in the game.
TEXTURED_SLOTS = ("Eyelashes",)
LASH_TEXTURE_SIZE = 512
## A beard shorter than this (m) needs no hairs of its own on a face painted from photos
PAINTED_BEARD_LENGTH = 0.003
## A sleeveless shirt ends this far (m) outside the shoulder joint, and that much further out per meter down
ARMHOLE_OUT = -0.016
ARMHOLE_SLOPE = 0.10
## The racket grip bone: a child of the right palm (metacarpal2.R), placed in the frame the hand spans (x from
## the wrist to the middle knuckle, z the back of the hand, y toward the thumb side; offsets in
## hand lengths) as the racket in scenes/player/model.tscn expects it.
GRIP_BONE = "racket_grip.R"
GRIP_PARENT = "metacarpal2.R"
GRIP_OFFSET = Vector((0.1367, -0.4096, -0.5144))
GRIP_ROTATION = Matrix(((-0.4269, 0.7694, 0.4751), (0.5028, 0.6387, -0.5825), (-0.7516, -0.0098, -0.6595)))
OUTPUT = os.path.join(mpfb_setup.PROJECT_ROOT, "assets", "models", "players")


def main():
    args = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    preview_dir = None
    if "--preview" in args:
        index = args.index("--preview")
        preview_dir = args[index + 1]
        del args[index : index + 2]
    presets = sorted(f[:-5] for f in os.listdir(mpfb_setup.PRESETS_DIR) if f.endswith(".json"))
    for name in args or presets:
        assert name in presets, "No preset %s in %s" % (name, mpfb_setup.PRESETS_DIR)
        mpfb_setup.empty_scene()
        mpfb_setup.enable_mpfb()
        rig, meshes = build(name)
        baked = dress(name, rig, meshes)
        export(name, rig, baked)
        if preview_dir:
            render_preview(os.path.join(preview_dir, name))


def build(name):
    """The human of preset `name` with the rig and the kit: its armature and meshes by slot."""
    from bl_ext.blender_org.mpfb.services.humanservice import HumanService
    from bl_ext.blender_org.mpfb.services.objectservice import ObjectService

    with open(os.path.join(mpfb_setup.PRESETS_DIR, name + ".json")) as preset_file:
        preset = json.load(preset_file)
    if photo_fit(name) is not None:
        preset = mpfb_setup.with_plain_face(preset)
    for part in ("teeth", "tongue", "proxy", "hair", "eyebrows"):
        preset[part] = ""
    preset["clothes"] = []
    preset["targets"] = preset["targets"] + player_looks.build_of(name)
    preset["eyes"] = preset.get("eyes") or "high-poly/high-poly.mhclo"
    settings = HumanService.get_default_deserialization_settings()
    settings["subdiv_levels"] = 0
    settings["override_rig"] = RIG
    settings["override_skin_model"] = "MAKESKIN"
    basemesh = HumanService.deserialize_from_dict(preset, settings)
    rig = basemesh.parent
    fit_to_photos(name, basemesh)
    for slot, garment in KIT.items():
        path = os.path.join(mpfb_setup.KIT_DIR, garment, garment + ".mhclo")
        assert os.path.exists(path), "%s is missing: run make_player_kit.py" % path
        HumanService.add_mhclo_asset(path, basemesh, asset_type="Clothes", subdiv_levels=0)
    meshes = {"Body": basemesh}
    for child in rig.children:
        object_type = ObjectService.get_object_type(child)
        for slot, part_type in BODY_PARTS.items():
            if object_type == part_type:
                meshes[slot] = child
        source = _asset_name(child)
        for slot, garment in KIT.items():
            if source == garment:
                meshes[slot] = child
    required = set(KIT) | {"Eyes"}
    missing = required - set(meshes)
    assert not missing, "%s: no %s (are the MPFB system assets installed?)" % (name, missing)
    add_grip_bone(rig)
    hang_thumbs_off_palms(rig)
    return rig, meshes


def photo_fit(name):
    """How the head moves to look like the player's photos (see tools/faces/photo_faces.py), None without any."""
    path = os.path.join(mpfb_setup.PLAYER_FILES, "faces", name + ".npz")
    return np.load(path) if os.path.exists(path) else None


def fit_to_photos(name, basemesh):
    fit = photo_fit(name)
    if fit is None:
        return
    from bl_ext.blender_org.mpfb.services.objectservice import ObjectService

    if not basemesh.data.shape_keys:
        basemesh.shape_key_add(name="Basis")
    key = basemesh.shape_key_add(name="photo_fit", from_mix=False)
    moves = fit["move"]
    assert len(moves) == len(key.data), "%s: the photo fit is of another basemesh" % name
    for point, move in zip(key.data, moves):
        if move.any():
            point.co += Vector(move.tolist())
    key.value = 1.0
    # The eyeballs go along whole, the lashes with the lids
    skin = KDTree(len(basemesh.data.vertices))
    for index, point in enumerate(sculptor.Head(basemesh).points):
        skin.insert(point - Vector(moves[index].tolist()), index)
    skin.balance()
    for child in basemesh.parent.children:
        part = ObjectService.get_object_type(child)
        if part not in BODY_PARTS.values():
            continue
        for block in [child.data.shape_keys.key_blocks[0].data] if child.data.shape_keys else [child.data.vertices]:
            for vertex in block:
                if part == "Eyes":
                    vertex.co += Vector(fit["eyes"][0 if vertex.co.x < 0.0 else 1].tolist())
                else:
                    vertex.co += Vector(moves[skin.find(vertex.co)[1]].tolist())


def _asset_name(obj):
    from bl_ext.blender_org.mpfb.entities.objectproperties import GeneralObjectProperties

    source = GeneralObjectProperties.get_value("asset_source", entity_reference=obj) or ""
    return os.path.splitext(os.path.basename(source))[0]


def add_grip_bone(rig):
    """Adds the racket grip bone to the right hand (see GRIP_OFFSET)."""
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")
    bones = rig.data.edit_bones
    wrist = bones["wrist.R"]
    knuckles = bones["finger3-1.R"].head
    index, pinky = bones["finger2-1.R"].head, bones["finger5-1.R"].head
    x = knuckles - wrist.head
    length = x.length
    x.normalize()
    z = x.cross(index - pinky).normalized()
    y = z.cross(x)
    frame = Matrix((x, y, z)).transposed()
    grip = bones.new(GRIP_BONE)
    grip.parent = bones[GRIP_PARENT]
    grip.use_deform = False
    head = wrist.head + frame @ (GRIP_OFFSET * length)
    rotation = frame @ GRIP_ROTATION
    grip.head = head
    grip.tail = head + rotation.col[1] * 0.1
    grip.align_roll(rotation.col[2])
    bpy.ops.object.mode_set(mode="OBJECT")


def hang_thumbs_off_palms(rig):
    """Parents each thumb to the index finger's metacarpal, as in the rig the animations were made
    on, where the thumb moves with it (see mpfb_bone_map.tres)."""
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")
    bones = rig.data.edit_bones
    for side in ("L", "R"):
        bones["finger1-1." + side].parent = bones["metacarpal1." + side]
    bpy.ops.object.mode_set(mode="OBJECT")


def dress(name, rig, meshes):
    """The plain meshes of the player, by slot: the body and the kit, and the hair, the brows, the beard and
    the headwear of the player's look (see head_sculptor.py)."""
    look = player_looks.look_of(name)
    body = meshes["Body"]
    head = sculptor.Head(body)
    if look.get("sleeveless"):
        cut_sleeves(rig, meshes["Shirt"])
    skin = whole_skin(body, rig)
    # What the clothes hide of the skin is worked out on how they lie on this body (see cloth_fit.py)
    for garment in ("shirt", "shorts"):
        for modifier in [m for m in body.modifiers if m.type == "MASK" and m.vertex_group == "Delete." + garment]:
            body.modifiers.remove(modifier)
    baked = {}
    for slot, obj in meshes.items():
        texture = _texture(obj) if slot in TEXTURED_SLOTS else None
        baked[slot] = _baked(obj, slot, rig)
        if texture:
            texture.scale(LASH_TEXTURE_SIZE, LASH_TEXTURE_SIZE)
            baked[slot].data.materials.append(_textured_material(slot, texture))
    under_shirt, under_shorts = cloth_fit.fit(rig, baked["Body"], skin, baked["Shirt"], baked["Shorts"], look.get("sleeveless", False))
    bpy.data.objects.remove(skin)
    headwear = look["headwear"]
    fit = photo_fit(name)
    if fit is not None:
        # A short beard is in the painted face
        if look["beard"] and look["beard"].get("length", 0.0) < PAINTED_BEARD_LENGTH:
            look["beard"] = {**look["beard"], "length": 0.0}
        # Under a cap or a band the photo shows its rim, not the hair
        lowest = 26.0 if headwear else 12.0
        look["hair"] = {**look["hair"], "hairline": lowered_hairline(look["hair"], max(lowest, float(fit["hairline"])))}
    band = sculptor.BAND if headwear in ("headband", "bandana") else None
    cap = None
    if headwear in ("cap", "cap_backward"):
        cap = {**sculptor.CAP, "turn": 180.0 if headwear == "cap_backward" else 0.0}
    hair = sculptor.Hair(head, look["hair"], band, cap)
    beard = sculptor.Beard(head, look["beard"])
    shapes = {"Hair": hair.build(), "Beard": _beard_hairs(head, beard, body)}
    # A face painted from photos has its brows
    if fit is None:
        shapes["Eyebrows"] = sculptor.eyebrows(head, look["brows"])
    # Every body has a headband, which a player's kit may show
    shapes["Headband"] = sculptor.headband(head, hair, sculptor.BAND, tails=headwear == "bandana")
    if cap:
        shapes["Cap"] = sculptor.cap(head, hair, cap)
    if look.get("necklace"):
        shapes["Necklace"] = sculptor.necklace(head)
    if look.get("polo"):
        shapes["Collar"] = sculptor.collar(head, baked["Shirt"])
    for slot, shape in shapes.items():
        if shape:
            baked[slot] = shape.to_object(slot, rig, "neck01" if slot == "Necklace" else "head")
    if hair.tail_way:
        cloth_fit.hang_tail(rig, baked["Hair"], hair.tail_way, hair.tail_shares)
    if "Collar" in baked:
        copy_weights(baked["Shirt"], baked["Collar"])
    paint_body(baked["Body"], head, beard, hair, under_shirt, under_shorts)
    return baked


def lowered_hairline(hair, elevation):
    """The hairline of the style `hair` moved to `elevation` over the face, as before at the sides."""
    line = {**sculptor.HAIRLINE, **hair.get("hairline", {})}
    shift = max(12.0, min(42.0, elevation)) - line[0]
    return {azimuth: height + shift * (1.0 - sculptor.smoothstep(azimuth, 36.0, 68.0)) for azimuth, height in line.items()}


def copy_weights(source, target):
    """Lets every vertex of `target` move with the nearest one of `source`."""
    tree = KDTree(len(source.data.vertices))
    for vertex in source.data.vertices:
        tree.insert(vertex.co, vertex.index)
    tree.balance()
    target.vertex_groups.clear()
    names = [group.name for group in source.vertex_groups]
    for vertex in target.data.vertices:
        for element in source.data.vertices[tree.find(vertex.co)[1]].groups:
            name = names[element.group]
            group = target.vertex_groups.get(name) or target.vertex_groups.new(name=name)
            group.add([vertex.index], element.weight, "REPLACE")


def _beard_hairs(head, beard, body):
    if not beard.spec:
        return None
    skin = head.members["body"]
    faces = [tuple(p.vertices) for p in body.data.polygons if all(v in skin for v in p.vertices)]
    normals = {}
    for face in faces:
        a, b, c = (head.points[i] for i in face[:3])
        normal = (b - a).cross(c - a)
        for i in face:
            normals[i] = normals.get(i, Vector()) + normal
    return beard.hairs(faces, {i: n.normalized() for i, n in normals.items()})


def paint_body(body, head, beard, hair, under_shirt, under_shorts):
    """Colors the vertices of the body for the skin shader: red the density of the beard and of hair cut to
    the skin, green the lips, blue and alpha how deep it lies under the shirt and the shorts."""
    tree = KDTree(len(head.points))
    for index, point in enumerate(head.points):
        tree.insert(point, index)
    tree.balance()
    colors = body.data.color_attributes.new("Color", "FLOAT_COLOR", "POINT")
    body.data.color_attributes.active_color = colors
    for vertex in body.data.vertices:
        point = vertex.co
        density = lips = 0.0
        if point.z > head.neck.z - 0.02:
            index = tree.find(point)[1]
            density = max(beard.density(point, index), hair.stubble(point) if index not in head.members["ears"] else 0.0)
            lips = 1.0 if index in head.members["lips"] else 0.0
        colors.data[vertex.index].color = (density, lips, *(min(1.0, under.get(vertex.index, 0.0) / cloth_fit.FULL_DEPTH) for under in (under_shirt, under_shorts)))


def whole_skin(body, rig):
    """The skin of `body` with nothing hidden, as a plain mesh with its weights."""
    skin = _baked(body, "Skin", rig, [m for m in body.modifiers if m.type == "MASK" and m.vertex_group.startswith("Delete.")])
    body.hide_set(False)
    skin.modifiers.clear()
    skin.parent = None
    return skin


def cut_sleeves(rig, shirt):
    """Cuts the sleeves off the shirt at the shoulders."""
    planes = []
    for side in ("L", "R"):
        shoulder = rig.data.bones["upperarm01." + side].head_local
        # The armhole runs down a little outward, clear of the chest's side
        normal = Vector((math.copysign(1.0, shoulder.x), 0.0, ARMHOLE_SLOPE)).normalized()
        planes.append((shoulder * 1.0 + Vector((math.copysign(ARMHOLE_OUT, shoulder.x), 0.0, 0.0)), normal))
    # The shirt follows the body through its shape, so it is cut as it lies on it
    depsgraph = bpy.context.evaluated_depsgraph_get()
    for modifier in shirt.modifiers:
        modifier.show_viewport = modifier.type != "ARMATURE"
    mesh = bpy.data.meshes.new_from_object(shirt.evaluated_get(depsgraph), preserve_all_data_layers=True, depsgraph=depsgraph)
    shirt.shape_key_clear() if shirt.data.shape_keys else None
    shirt.data = mesh
    bm = bmesh.new()
    bm.from_mesh(mesh)
    for point, normal in planes:
        geometry = [g for g in bm.verts[:] + bm.edges[:] + bm.faces[:]]
        bmesh.ops.bisect_plane(bm, geom=geometry, plane_co=point, plane_no=normal, clear_outer=True)
    bm.to_mesh(mesh)
    bm.free()


def export(name, rig, exported):
    """Exports the rig and the meshes (named by slot) in the rest pose."""
    for slot, obj in exported.items():
        if slot not in ("Shirt", "Shorts") and len(obj.vertex_groups) > 4:
            limit_bones(obj, rig, 4)
    exported = list(exported.values())
    rig.name = "Rig"
    rig.data.pose_position = "REST"
    directory = os.path.join(OUTPUT, name)
    os.makedirs(directory, exist_ok=True)
    bpy.ops.object.select_all(action="DESELECT")
    for obj in [rig] + exported:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.export_scene.gltf(
        filepath=os.path.join(directory, name + ".glb"),
        use_selection=True,
        export_format="GLB",
        export_yup=True,
        export_apply=True,
        export_animations=False,
        export_materials="EXPORT",
        export_vertex_color="ACTIVE",
        export_all_vertex_colors=True,
        export_image_format="AUTO",
        export_morph=False,
        export_skins=True,
        export_all_influences=True,
        export_def_bones=False,
        export_extras=False,
    )
    copy_import_settings(name)
    print("EXPORTED", name, {o.name: len(o.data.polygons) for o in exported})


def limit_bones(obj, rig, count):
    """Leaves every vertex the `count` bones it moves with most; only the cloth has more."""
    for group in [g for g in obj.vertex_groups if g.name not in rig.data.bones]:
        obj.vertex_groups.remove(group)
    for vertex in obj.data.vertices:
        elements = sorted(((g.weight, g.group) for g in vertex.groups), reverse=True)
        total = sum(weight for weight, _group in elements[:count])
        for rank, (weight, group) in enumerate(elements):
            if rank < count:
                obj.vertex_groups[group].add([vertex.index], weight / total if total else 0.0, "REPLACE")
            else:
                obj.vertex_groups[group].remove([vertex.index])


def copy_import_settings(name):
    """Gives a new body the Godot import settings (retargeting, post-import script) of the default one; Godot
    fills in the rest when it imports the file."""
    path = os.path.join(OUTPUT, name, name + ".glb.import")
    template = os.path.join(OUTPUT, "default", "default.glb.import")
    if os.path.exists(path) or not os.path.exists(template):
        return
    with open(template) as settings:
        params = settings.read().split("[params]", 1)[1]
    with open(path, "w") as settings:
        settings.write('[remap]\n\nimporter="scene"\nimporter_version=1\ntype="PackedScene"\n\n[params]' + params)


def _texture(obj):
    """The image the MakeHuman material of `obj` takes its color (and alpha) from."""
    for slot in obj.material_slots:
        trees = [slot.material.node_tree]
        while trees:
            tree = trees.pop()
            for node in tree.nodes:
                if node.type == "TEX_IMAGE" and node.image and "normal" not in node.image.name.lower():
                    return node.image
                if node.type == "GROUP":
                    trees.append(node.node_tree)
    raise AssertionError("%s has no texture" % obj.name)


def _textured_material(name, image):
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    shader = material.node_tree.nodes["Principled BSDF"]
    texture = material.node_tree.nodes.new("ShaderNodeTexImage")
    texture.image = image
    material.node_tree.links.new(texture.outputs["Color"], shader.inputs["Base Color"])
    material.node_tree.links.new(texture.outputs["Alpha"], shader.inputs["Alpha"])
    material.blend_method = "HASHED"
    return material


def _baked(obj, slot, rig, left_out=()):
    """`obj` as a plain mesh named `slot`: its shape (shape keys) and the parts hidden under the
    clothes (mask modifiers) applied, but for the modifiers `left_out`, skinned to `rig`."""
    for modifier in obj.modifiers:
        modifier.show_viewport = modifier.type != "ARMATURE" and modifier not in left_out
    depsgraph = bpy.context.evaluated_depsgraph_get()
    mesh = bpy.data.meshes.new_from_object(obj.evaluated_get(depsgraph), preserve_all_data_layers=True, depsgraph=depsgraph)
    mesh.materials.clear()
    baked = bpy.data.objects.new(slot, mesh)
    bpy.context.scene.collection.objects.link(baked)
    for group in obj.vertex_groups:
        baked.vertex_groups.new(name=group.name)
    baked.parent = rig
    baked.modifiers.new("Armature", "ARMATURE").object = rig
    obj.hide_set(True)
    obj.hide_render = True
    return baked


def render_preview(path):
    """Renders the player from the front and the face, in plain materials."""
    scene = bpy.context.scene
    skin = _preview_material("Skin", (0.75, 0.55, 0.45, 1.0), 0.5)
    hair = _preview_material("Hair", (0.08, 0.05, 0.03, 1.0), 0.6)
    shorts = _preview_material("Shorts", (0.1, 0.12, 0.3, 1.0), 0.9)
    cloth = _preview_material("Cloth", (0.85, 0.85, 0.88, 1.0), 0.9)
    materials = {"Body": skin, "Eyes": skin, "Hair": hair, "Eyebrows": hair, "Eyelashes": hair, "Beard": hair, "Shorts": shorts}
    for obj in scene.objects:
        if obj.type == "MESH" and not obj.hide_render:
            obj.data.materials.clear()
            obj.data.materials.append(materials.get(obj.name, cloth))
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x, scene.render.resolution_y = 700, 1000
    camera = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
    scene.collection.objects.link(camera)
    scene.camera = camera
    camera.data.lens = 70
    sun = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", "SUN"))
    sun.data.energy = 3.5
    sun.rotation_euler = (0.7, 0.3, 0.4)
    scene.collection.objects.link(sun)
    world = bpy.data.worlds.new("World")
    scene.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[1].default_value = 0.7
    head = bpy.data.objects["Rig"].data.bones["head"].head_local
    for view, location, target in (
        ("front", Vector((0.8, -4.6, 1.1)), Vector((0.0, 0.0, 1.0))),
        ("face", head + Vector((0.25, -0.8, 0.1)), head + Vector((0.0, 0.0, 0.08))),
    ):
        camera.location = location
        camera.rotation_euler = (target - location).to_track_quat("-Z", "Y").to_euler()
        scene.render.filepath = "%s_%s.png" % (path, view)
        bpy.ops.render.render(write_still=True)


def _preview_material(name, color, roughness):
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    shader = material.node_tree.nodes["Principled BSDF"]
    shader.inputs["Base Color"].default_value = color
    shader.inputs["Roughness"].default_value = roughness
    return material


if __name__ == "__main__":
    main()
