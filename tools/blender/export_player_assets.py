# Exports the player animation sets listed in player_assets.json from their Blender files into the
# Godot project as glTF binaries, ready for the importer to pick up (see
# scenes/player/rig/player_animations_import.gd). The .blend files are only read, never saved.
# (The player bodies are generated, see generate_players.py.)
#
# Usage (from anywhere; in player_assets.json, "blend" is relative to the pelota-files root and
# "output" to the game's project root, ../pelota or $PELOTA_GAME):
#   blender -b --python tools/blender/export_player_assets.py [-- name ...]
#
#   name    exports only the listed animation sets (default: all)
#
# An animation set is the rig with one glTF animation per NLA track listed in its "animations" (the
# track names have the set's prefix in front, which is dropped from the animation name). The tracks hold baked actions: the
# rig's bone constraints (e.g. copying a control rig) are muted for the export. A one-triangle mesh skinned to the
# rig ("SkinProxy") is exported along, so that Godot imports the bones as a skeleton; the
# importer removes it again.

import json
import os
import sys

import bpy

FILES_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", ".."))
PROJECT_ROOT = os.path.normpath(os.environ.get("PELOTA_GAME", os.path.join(FILES_ROOT, "..", "pelota")))
CONFIG = os.path.join(os.path.dirname(__file__), "player_assets.json")
# Frames per second the animations are sampled at: a forward swing takes 0.12 s, too short for the scene's 30
EXPORT_RATE = 60
RIG_NAME = "Rig"
SKIN_PROXY_NAME = "SkinProxy"


def main():
    names = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    with open(CONFIG) as config_file:
        config = json.load(config_file)
    for name, animation_set in config["animation_sets"].items():
        if not names or name in names:
            _open(animation_set["blend"])
            export_animation_set(animation_set)


def export_animation_set(animation_set):
    rig = _rig(animation_set["rig"])
    prefix = animation_set["prefix"]
    # Only what the game plays; nothing else in the file has to be evaluated along.
    wanted = {prefix + name for name in animation_set["animations"]}
    tracks = rig.animation_data.nla_tracks
    missing = wanted - {track.name for track in tracks}
    assert not missing, "No animations %s" % sorted(missing)
    for track in list(tracks):
        if track.name not in wanted:
            tracks.remove(track)
            continue
        track.mute = False
        track.name = track.name[len(prefix) :]
    for obj in [obj for obj in bpy.data.objects if obj != rig]:
        bpy.data.objects.remove(obj)
    rig.animation_data.action = None
    # The other animations of the file take gigabytes along.
    kept = {strip.action for track in tracks for strip in track.strips}
    bpy.data.batch_remove([action for action in bpy.data.actions if action not in kept])
    _set_export_rate(rig)
    for pose_bone in rig.pose.bones:
        for constraint in pose_bone.constraints:
            constraint.mute = True
    rig.name = RIG_NAME
    _select([rig, _skin_proxy(rig)])
    _export(animation_set["output"], animations=True)


# Stretches the strips to EXPORT_RATE frames per second and starts them at frame 0, so that a time in the
# exported animation is the time since the clip's first pose.
def _set_export_rate(rig):
    render = bpy.context.scene.render
    scale = EXPORT_RATE / render.fps
    render.fps = EXPORT_RATE
    for track in rig.animation_data.nla_tracks:
        for strip in track.strips:
            length = strip.action_frame_end - strip.action_frame_start
            strip.scale = scale
            strip.frame_start_ui = 0.0
            assert abs(strip.frame_end - length * scale) < 0.01, "%s: %s" % (track.name, strip.frame_end)


def _open(blend):
    bpy.ops.wm.open_mainfile(filepath=os.path.join(FILES_ROOT, blend), load_ui=False)


def _rig(name):
    rig = bpy.data.objects[name]
    assert rig.type == "ARMATURE", "%s is not an armature" % name
    return rig


# A single triangle skinned to the rig, so the bones are exported as a glTF skin.
def _skin_proxy(rig):
    mesh = bpy.data.meshes.new(SKIN_PROXY_NAME)
    mesh.from_pydata([(0, 0, 0), (0.01, 0, 0), (0, 0.01, 0)], [], [(0, 1, 2)])
    proxy = bpy.data.objects.new(SKIN_PROXY_NAME, mesh)
    bpy.context.scene.collection.objects.link(proxy)
    proxy.parent = rig
    root = next(bone for bone in rig.data.bones if bone.parent is None and bone.use_deform)
    group = proxy.vertex_groups.new(name=root.name)
    group.add([0, 1, 2], 1.0, "REPLACE")
    proxy.modifiers.new("Armature", "ARMATURE").object = rig
    return proxy


def _select(objects):
    bpy.context.view_layer.update()
    for obj in bpy.context.view_layer.objects:
        obj.select_set(False)
    for obj in objects:
        obj.hide_viewport = False
        obj.hide_set(False)
        obj.select_set(True)
    bpy.context.view_layer.objects.active = objects[0]


def _export(output, animations):
    path = os.path.join(PROJECT_ROOT, output)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=path,
        export_format="GLB",
        use_selection=True,
        export_apply=True,
        export_yup=True,
        export_skins=True,
        export_def_bones=False,
        export_rest_position_armature=True,
        export_animations=animations,
        export_animation_mode="NLA_TRACKS",
        export_force_sampling=True,
        export_frame_step=1,
        export_anim_single_armature=True,
        export_reset_pose_bones=True,
        export_optimize_animation_size=False,
        export_morph=False,
        export_extras=False,
    )
    print("Exported %s" % path)


main()
