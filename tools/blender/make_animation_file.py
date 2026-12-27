# Starts a small .blend for an animation set of its own: the game rig of player_djokovic.blend with the poses the build
# scripts begin from, and a body to look at. The big file holds hundreds of baked actions and takes 6 GB to open; this
# one takes a tenth of it. Its animations are built into it and exported from it (see player_assets.json).
#
# Usage: blender -b --factory-startup --python tools/blender/make_animation_file.py -- player/between_points.blend

import os
import sys

import bpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_footwork_animations as footwork  # noqa: E402
import motion_rig as mr  # noqa: E402

SOURCE = "player/player_djokovic.blend"
ARMATURE = "Human.rigify.002"
ACTIONS = (
    footwork.IDLE_ACTION,
    footwork.mocap.GRIP_ACTION,
    *(stroke["reference"] for stroke in footwork.mocap.STROKES.values()),
)
MESHES = {"base": "Body", "shoes05": "Shoes", "male_casualsuit06": "Shirt", "m_swimming_trunks_01": "Shorts"}
# Vertices of the body that are skin: the rest helps MakeHuman to fit clothes
SKIN_GROUP = "body"
# Frames per second of the source's scene
SCENE_RATE = 30


def main():
    output = os.path.join(footwork.FILES_ROOT, sys.argv[sys.argv.index("--") + 1])
    assert not os.path.exists(output), "%s exists already" % output
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    with bpy.data.libraries.load(os.path.join(footwork.FILES_ROOT, SOURCE)) as (_, wanted):
        wanted.armatures = [ARMATURE]
        wanted.meshes = list(MESHES)
        wanted.actions = sorted(set(ACTIONS))
    scene = bpy.context.scene
    scene.render.fps = SCENE_RATE
    rig = bpy.data.objects.new(mr.RIG_NAME, wanted.armatures[0])
    scene.collection.objects.link(rig)
    rig.animation_data_create()
    bpy.context.view_layer.update()
    for bone in rig.pose.bones:
        bone.rotation_mode = "QUATERNION"
    for action in wanted.actions:
        action.use_fake_user = True
    for mesh, name in zip(wanted.meshes, MESHES.values()):
        body = bpy.data.objects.new(name, mesh)
        scene.collection.objects.link(body)
        body.parent = rig
        for slot in body.material_slots:
            for node in [node for node in slot.material.node_tree.nodes if node.type == "TEX_IMAGE"]:
                slot.material.node_tree.nodes.remove(node)
        if SKIN_GROUP in body.vertex_groups:
            body.modifiers.new("Skin", "MASK").vertex_group = SKIN_GROUP
        body.modifiers.new("Armature", "ARMATURE").object = rig
        print(name, len(mesh.vertices), "vertices", len(body.vertex_groups), "groups")
    bpy.ops.outliner.orphans_purge(do_recursive=True)
    bpy.ops.wm.save_as_mainfile(filepath=output, compress=True)


if __name__ == "__main__":
    main()
