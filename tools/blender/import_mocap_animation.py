# Retargets a motion captured from video (a .npz written by tools/mocap/gvhmr_to_npz.py) onto the
# player's game rig and stores it as a baked action in its own NLA track, like the other animations of
# the set, so export_player_assets.py exports it along.
#
# Usage (from the project root):
#   blender -b player/player_djokovic.blend --python tools/blender/import_mocap_animation.py -- \
#       serve.npz g_serve_mocap [--stroke serve] [--start N] [--end N] [--reference g_serve] [--save]
#
#   serve.npz            motion file
#   g_serve_mocap        name of the new action and NLA track (an existing one is replaced)
#   --stroke             what the clip shows: serve (default), forehand, backhand (two-handed),
#                        slice (one-handed backhand), forehand_volley or backhand_volley
#   --start/--end        first/last frame of the clip to use (0-based frames of the motion, default: all)
#   --reference          hand-made action of the stroke the clip is fitted to (default: the stroke's,
#                        see STROKES), see below
#   --swing/--hit        times (s into the clip) of the markers, instead of the detected ones (e.g. when
#                        a tracking glitch throws the detection off)
#   --save               saves the .blend; without it the file is left untouched (dry run)
#
# The retarget is rotation based: every mapped bone turns its rest direction onto the direction of the
# corresponding SMPL body segment and then follows that segment's rotation, so the A-pose rest of the game
# rig and the T-pose of SMPL need no manual correction. Bones without an SMPL counterpart (the rigify
# .001 segments, pelvis and shoulder helpers) keep their rest pose relative to their parent. The root
# motion goes onto DEF-spine, scaled by the hip height ratio between the rig and the filmed subject.
# The motion plays at its real speed: it is resampled from its capture frame rate (the .npz's fps) to
# BAKE_RATE (the action's keys lie between the scene's frames).
#
# The reference stroke fits the clip into the game: the clip starts on the same spot as the reference,
# facing the same way, and the face and the other hand's fingers keep the reference's first pose.
#
# The video does not show the racket hand well enough, so it is keyed by hand: the racket hand and the
# bones under it (fingers, palm, racket attachment) hold the racket like the idle animation does
# (GRIP_ACTION's first pose), with the idle's wrist, throughout the clip. In the take-back before the
# toss and around contact the wrist bends the racket toward the line of the forearm, by
# WRIST_BEND_KEYS (keyed against the video): shares of the bend that would put the racket in line with
# the forearm, at times relative to the clip's start or markers. The markers
# are detected in the captured motion: `hit` where the racket wrist is highest, `toss` where the
# tossing wrist first reaches its highest point before that, `swing` at the racket drop shortly before
# `hit`, where the racket wrist is lowest relative to its shoulder.
# A groundstroke's markers: `hit` where the racket wrist moves fastest, `swing` at the start of the
# forward swing, where the racket wrist is farthest back (against its direction at `hit`) shortly
# before it. Its racket only follows the forearm here: the swing of the racket itself (lag, drop,
# contact, finish), the clips for other contact heights, the two-handed grip and the returns are made by
# build_player_animations.py, which uses capture_poses() of this script.
# The game markers of the new clip then follow from where its racket actually is (see the animation
# viewer, scenes/tools/animation_viewer).

import argparse
import os
import sys

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import motion_rig  # noqa: E402

RIG_NAME = "game-rig"
ROOT_BONE = "DEF-spine"
# game rig bone -> (SMPL joint, SMPL child joint giving the segment direction). A child of None marks a
# leaf (head, hands, toes), aligned to the segment from the SMPL parent joint to its joint instead.
BONE_MAP = {
    "DEF-spine": (0, 3),
    "DEF-spine.001": (3, 6),
    "DEF-spine.002": (6, 9),
    "DEF-spine.003": (9, 12),
    "DEF-spine.005": (12, 15),
    "DEF-spine.006": (15, None),
}
for side, smpl_side in (("L", 0), ("R", 1)):
    BONE_MAP.update(
        {
            "DEF-thigh.%s" % side: (1 + smpl_side, 4 + smpl_side),
            "DEF-shin.%s" % side: (4 + smpl_side, 7 + smpl_side),
            "DEF-foot.%s" % side: (7 + smpl_side, 10 + smpl_side),
            "DEF-toe.%s" % side: (10 + smpl_side, None),
            "DEF-shoulder.%s" % side: (13 + smpl_side, 16 + smpl_side),
            "DEF-upper_arm.%s" % side: (16 + smpl_side, 18 + smpl_side),
            "DEF-forearm.%s" % side: (18 + smpl_side, 20 + smpl_side),
            "DEF-hand.%s" % side: (20 + smpl_side, None),
        }
    )
# The racket hand and the action whose first pose gives its grip (see above). The racket lies along the
# racket attachment bone (its y axis), its head center RACKET_HEAD_DISTANCE (m) from it.
RACKET_HAND = "DEF-hand.R"
RACKET_ATTACHMENT = "DEF-attachment.hand.R"
RACKET_HEAD_DISTANCE = 0.4
GRIP_ACTION = "g_idle-loop"
# Wrist bend keys: (marker or "start", seconds after it, share of the bend that puts the racket in line
# with the forearm); linear in between. The take-back carries the racket down and out in line with the
# arm, the trophy position holds it upright, the swing brings it in line again for contact.
SERVE_WRIST_BEND_KEYS = (
    ("start", 0.0, 0.0),
    ("toss", -0.35, 0.8),
    ("toss", -0.15, 1.0),
    ("toss", 0.0, 0.4),
    ("toss", 0.2, 0.0),
    ("swing", -0.1, 0.0),
    ("hit", 0.0, 0.8),
    ("hit", 0.25, 0.0),
)
# Per stroke (volleys start facing the net, like the forehand's reference): the hand-made reference action, the wrist bend keys (see above; groundstrokes keep the
# idle's grip, the wrist following the forearm) and whether the clip ends where it started (see
# _return_to_start). Bones under FIRST_POSE_ROOTS keep the reference's first pose (the other hand's
# fingers, the face).
STROKES = {
    "serve": {"reference": "g_serve", "wrist_bend_keys": SERVE_WRIST_BEND_KEYS, "return_to_start": False},
    "forehand": {"reference": "g_forehand", "wrist_bend_keys": (("start", 0.0, 0.0),), "return_to_start": True},
    "backhand": {"reference": "g_backhand", "wrist_bend_keys": (("start", 0.0, 0.0),), "return_to_start": True},
    "slice": {"reference": "g_backhand_slice", "wrist_bend_keys": (("start", 0.0, 0.0),), "return_to_start": True},
    "forehand_volley": {"reference": "g_forehand", "wrist_bend_keys": (("start", 0.0, 0.0),), "return_to_start": True},
    "backhand_volley": {"reference": "g_forehand", "wrist_bend_keys": (("start", 0.0, 0.0),), "return_to_start": True},
    "footwork": {"reference": "g_forehand", "wrist_bend_keys": (("start", 0.0, 0.0),), "return_to_start": False},
}
FIRST_POSE_ROOTS = ("DEF-hand.L", "DEF-spine.006")
# Poses per second a clip is baked at: a forward swing takes 0.12 s, too short for 30
BAKE_RATE = 60
SMPL_LEFT_HIP, SMPL_RIGHT_HIP = 1, 2
SMPL_TOSS_WRIST, SMPL_RACKET_WRIST, SMPL_RACKET_SHOULDER = 20, 21, 17
# The tossing wrist counts as at its highest within this distance (m) of it.
TOSS_HEIGHT_TOLERANCE = 0.03
# The racket drop is searched for within this time (s) before the hit.
RACKET_DROP_SEARCH_TIME = 0.2
# A groundstroke's forward swing is searched for within this time (s) before the hit, and the racket
# wrist's speed is taken over this many frames of the motion (central difference).
FORWARD_SWING_SEARCH_TIME = 0.35
SPEED_FRAMES = 1


def main():
    args = _parse_args()
    rig = bpy.data.objects[RIG_NAME]
    poses, _ = capture_poses(
        rig, args.motion, args.stroke, args.start, args.end, args.swing, args.hit, args.reference
    )
    motion_rig.Rig(rig).clip_from_poses(poses).store(args.name, BAKE_RATE)
    print("retargeted %d poses into %s" % (len(poses), args.name))
    if args.save:
        bpy.ops.wm.save_mainfile()


# Poses ({bone name: matrix_basis}, BAKE_RATE per second) of the rig following the motion file, and the
# clip's marker times (s): `swing` and `hit` where given, otherwise detected.
# With `come_back` off, a stroke that would end where it started (see STROKES) keeps its travel.
def capture_poses(
    rig, motion_path, stroke_name, start=0, end=None, swing=None, hit=None, reference_name=None, come_back=True
):
    motion = np.load(motion_path)
    constraints = [c for pb in rig.pose.bones for c in pb.constraints if not c.mute]
    for constraint in constraints:
        constraint.mute = True

    end = end or len(motion["pelvis"])
    clip_rots = motion["global_rots"][start:end]
    clip_pelvis = motion["pelvis"][start:end]
    motion_fps = float(motion["fps"])
    stroke = STROKES[stroke_name]
    detect = _detect_serve_markers if stroke_name == "serve" else _detect_groundstroke_markers
    markers = detect(motion["rest_joints"], motion["parents"], clip_rots, clip_pelvis, motion_fps)
    if swing is not None:
        markers["swing"] = swing
    if hit is not None:
        markers["hit"] = hit
    print("clip markers (s): " + "  ".join("%s %.3f" % item for item in markers.items()))
    sample_frames = np.arange(0.0, len(clip_pelvis) - 1 + 1e-6, motion_fps / BAKE_RATE)
    global_rots, pelvis = _sample(clip_rots, clip_pelvis, sample_frames)
    if stroke["return_to_start"] and come_back:
        _return_to_start(pelvis, int(round(markers["hit"] * BAKE_RATE)))

    reference = bpy.data.actions[reference_name or stroke["reference"]]
    reference_first_pose = _evaluate(rig, reference, reference.frame_range[0])
    grip = bpy.data.actions[GRIP_ACTION]
    grip_pose = _evaluate(rig, grip, grip.frame_range[0])
    marker_times = {"start": 0.0, **markers}
    key_times = [marker_times[marker] + offset for marker, offset, _ in stroke["wrist_bend_keys"]]
    key_shares = [share for _, _, share in stroke["wrist_bend_keys"]]
    wrist_bends = [np.interp(index / BAKE_RATE, key_times, key_shares) for index in range(len(pelvis))]
    poses = retarget(
        rig,
        motion["rest_joints"],
        motion["parents"],
        global_rots,
        pelvis,
        reference_first_pose,
        grip_pose,
        wrist_bends,
    )
    for constraint in constraints:
        constraint.mute = False
    return poses, markers


def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("motion")
    parser.add_argument("name")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=None)
    parser.add_argument("--stroke", choices=sorted(STROKES), default="serve")
    parser.add_argument("--reference", default=None)
    parser.add_argument("--swing", type=float, default=None)
    parser.add_argument("--hit", type=float, default=None)
    parser.add_argument("--save", action="store_true")
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])


# The game plays a groundstroke in place and fades back to locomotion at the player's position, so
# the clip has to end where it started: after `hit_frame` the pelvis's net travel over the ground is
# taken out, smoothly (smoothstep) until the last frame. Up to the hit (the step into the ball, the
# contact point) the motion is unchanged.
def _return_to_start(pelvis, hit_frame):
    travel = pelvis[-1, :2] - pelvis[0, :2]
    count = len(pelvis) - 1 - hit_frame
    if count <= 0:
        return
    share = np.clip((np.arange(len(pelvis)) - hit_frame) / count, 0.0, 1.0)
    pelvis[:, :2] -= (share * share * (3.0 - 2.0 * share))[:, None] * travel
    print("took out %.2f m of travel after the hit" % np.linalg.norm(travel))


# Joint rotations (slerped) and pelvis positions (lerped) at fractional frames.
def _sample(global_rots, pelvis, frames):
    rots = np.empty((len(frames),) + global_rots.shape[1:])
    positions = np.empty((len(frames), 3))
    for index, frame in enumerate(frames):
        before = int(np.floor(frame))
        after = min(before + 1, len(pelvis) - 1)
        share = frame - before
        positions[index] = pelvis[before] * (1.0 - share) + pelvis[after] * share
        for joint in range(global_rots.shape[1]):
            a = Matrix(global_rots[before, joint].tolist()).to_quaternion()
            b = Matrix(global_rots[after, joint].tolist()).to_quaternion()
            rots[index, joint] = np.array(a.slerp(b, share).to_matrix())
    return rots, positions


# Times (s) of the toss, the swing and the hit of a serve in the captured motion (see the description
# above).
def _detect_serve_markers(rest_joints, parents, global_rots, pelvis, fps):
    positions = _joint_positions(rest_joints, parents, global_rots, pelvis)
    racket_wrist = positions[:, SMPL_RACKET_WRIST, 2]
    toss_wrist = positions[:, SMPL_TOSS_WRIST, 2]
    hit = int(np.argmax(racket_wrist))
    toss = int(np.argmax(toss_wrist[:hit] >= toss_wrist[:hit].max() - TOSS_HEIGHT_TOLERANCE))
    over_shoulder = racket_wrist - positions[:, SMPL_RACKET_SHOULDER, 2]
    search_start = max(toss, hit - int(round(RACKET_DROP_SEARCH_TIME * fps)))
    swing = search_start + int(np.argmin(over_shoulder[search_start:hit]))
    return {"toss": toss / fps, "swing": swing / fps, "hit": hit / fps}


# Times (s) of the swing and the hit of a groundstroke in the captured motion (see the description
# above).
def _detect_groundstroke_markers(rest_joints, parents, global_rots, pelvis, fps):
    wrist = _joint_positions(rest_joints, parents, global_rots, pelvis)[:, SMPL_RACKET_WRIST]
    velocity = np.zeros_like(wrist)
    velocity[SPEED_FRAMES:-SPEED_FRAMES] = (wrist[2 * SPEED_FRAMES :] - wrist[: -2 * SPEED_FRAMES]) * (
        fps / (2 * SPEED_FRAMES)
    )
    speed = np.linalg.norm(velocity, axis=1)
    hit = int(np.argmax(speed))
    direction = velocity[hit] / speed[hit]
    search_start = max(0, hit - int(round(FORWARD_SWING_SEARCH_TIME * fps)))
    swing = search_start + int(np.argmin((wrist[search_start:hit] - wrist[hit]) @ direction))
    print("racket wrist top speed %.1f m/s" % speed[hit])
    return {"swing": swing / fps, "hit": hit / fps}


def _joint_positions(rest_joints, parents, global_rots, pelvis):
    positions = np.empty(global_rots.shape[:2] + (3,))
    positions[:, 0] = pelvis
    for joint in range(1, len(parents)):
        parent = parents[joint]
        offset = rest_joints[joint] - rest_joints[parent]
        positions[:, joint] = positions[:, parent] + np.einsum("fij,j->fi", global_rots[:, parent], offset)
    return positions


# Returns {bone name: matrix_basis} of the rig posed by `action` at (fractional) `frame`, and under
# "__world__" the bones' armature space matrices.
def _evaluate(rig, action, frame):
    rig.animation_data.action = action
    bpy.context.scene.frame_set(int(frame), subframe=float(frame) - int(frame))
    pose = {pb.name: pb.matrix_basis.copy() for pb in rig.pose.bones}
    pose["__world__"] = {pb.name: pb.matrix.copy() for pb in rig.pose.bones}
    rig.animation_data.action = None
    return pose


def retarget(
    rig,
    rest_joints,
    smpl_parents,
    global_rots,
    pelvis,
    reference_first_pose,
    grip_pose,
    wrist_bends,
):
    bones = rig.data.bones
    rest = {bone.name: bone.matrix_local.copy() for bone in bones}
    smpl_rest = [Vector(joint) for joint in rest_joints]

    # Rest alignment: the rotation that turns each bone's rest direction onto its SMPL segment's.
    alignment = {}
    for name, (joint, child) in BONE_MAP.items():
        bone_direction = Vector(bones[name].tail_local) - Vector(bones[name].head_local)
        if child is None:
            segment = smpl_rest[joint] - smpl_rest[int(smpl_parents[joint])]
        else:
            segment = smpl_rest[child] - smpl_rest[joint]
        alignment[name] = bone_direction.rotation_difference(segment).to_matrix()

    # Place and turn the clip like the reference's first frame.
    reference_world = reference_first_pose["__world__"]
    yaw = Matrix.Rotation(_clip_yaw(rest_joints, global_rots[0, 0], reference_world), 3, "Z")

    hip_height_rig = rest["DEF-thigh.L"].to_translation().z
    hip_height_smpl = (smpl_rest[SMPL_LEFT_HIP].z + smpl_rest[SMPL_RIGHT_HIP].z) / 2.0
    scale = hip_height_rig / hip_height_smpl
    root_offset = rest[ROOT_BONE].to_translation() - smpl_rest[0] * scale
    start = reference_world[ROOT_BONE].to_translation()
    start.z = 0.0

    racket_hand = {name for name in rest if _has_ancestor(bones[name], (RACKET_HAND,))}
    full_wrist_bend = _full_wrist_bend(bones, rest, grip_pose)
    first_pose = {name for name in rest if _has_ancestor(bones[name], FIRST_POSE_ROOTS)}
    ordered = _hierarchy_order(bones)

    poses = []
    for frame in range(global_rots.shape[0]):
        world_rotation = {}
        basis = {}
        for name in ordered:
            bone = bones[name]
            rest_rotation = rest[name].to_3x3()
            if bone.parent is None:
                world_rotation[name] = (
                    yaw @ Matrix(global_rots[frame, BONE_MAP[name][0]].tolist()) @ alignment[name] @ rest_rotation
                )
                position = yaw @ (Vector(pelvis[frame]) * scale + Matrix(global_rots[frame, 0].tolist()) @ root_offset)
                position += start
                world = Matrix.Translation(position) @ world_rotation[name].to_4x4()
                basis[name] = rest[name].inverted() @ world
                continue
            parent = bone.parent.name
            relative_rest = rest[parent].to_3x3().inverted() @ rest_rotation
            if name == RACKET_HAND:
                bend = Quaternion().slerp(full_wrist_bend, wrist_bends[frame])
                basis[name] = grip_pose[name] @ bend.to_matrix().to_4x4()
            elif name in racket_hand:
                basis[name] = grip_pose[name].copy()
            elif name in BONE_MAP:
                joint = BONE_MAP[name][0]
                world_rotation[name] = (
                    yaw @ Matrix(global_rots[frame, joint].tolist()) @ alignment[name] @ rest_rotation
                )
                local = relative_rest.inverted() @ world_rotation[parent].inverted() @ world_rotation[name]
                basis[name] = local.to_4x4()
                continue
            elif name in first_pose:
                basis[name] = reference_first_pose[name].copy()
            else:
                basis[name] = Matrix.Identity(4)
            world_rotation[name] = world_rotation[parent] @ relative_rest @ basis[name].to_3x3()
        poses.append(basis)
    return poses


# Rotation (in the racket hand's space, after its grip pose) that turns the racket into the line of the
# forearm.
def _full_wrist_bend(bones, rest, grip_pose):
    racket = _racket_head_in_hand(bones, rest, grip_pose).normalized()
    hand = rest[bones[RACKET_HAND].parent.name].to_3x3().inverted() @ rest[RACKET_HAND].to_3x3()
    hand = hand @ grip_pose[RACKET_HAND].to_3x3()
    forearm = hand.inverted() @ Vector((0.0, 1.0, 0.0))
    return racket.rotation_difference(forearm)


# Racket head center relative to the racket hand (in its bone space), with the hand's bones posed
# by `pose`.
def _racket_head_in_hand(bones, rest, pose):
    point = Vector((0.0, RACKET_HEAD_DISTANCE, 0.0, 1.0))
    bone = bones[RACKET_ATTACHMENT]
    while bone.name != RACKET_HAND:
        parent = bone.parent.name
        point = rest[parent].inverted() @ rest[bone.name] @ pose[bone.name] @ point
        bone = bone.parent
    return point.to_3d()


# Angle (rad) a clip beginning with the pelvis rotation `first_root` is turned by to begin like the reference.
def _clip_yaw(rest_joints, first_root, reference_world):
    reference_left = reference_world["DEF-thigh.L"].to_translation() - reference_world["DEF-thigh.R"].to_translation()
    clip_left = Matrix(first_root.tolist()) @ (Vector(rest_joints[SMPL_LEFT_HIP]) - Vector(rest_joints[SMPL_RIGHT_HIP]))
    return _yaw(reference_left) - _yaw(clip_left)


# The same angle for a motion file captured from a stroke (see capture_poses).
def capture_yaw(rig, motion_path, stroke_name, start=0):
    motion = np.load(motion_path)
    reference = bpy.data.actions[STROKES[stroke_name]["reference"]]
    world = _evaluate(rig, reference, reference.frame_range[0])["__world__"]
    return _clip_yaw(motion["rest_joints"], motion["global_rots"][start, 0], world)


def _yaw(vector):
    return np.arctan2(vector.y, vector.x)


def _has_ancestor(bone, names):
    bone = bone.parent
    while bone is not None:
        if bone.name in names:
            return True
        bone = bone.parent
    return False


def _hierarchy_order(bones):
    ordered = []

    def visit(bone):
        ordered.append(bone.name)
        for child in bone.children:
            visit(child)

    for bone in bones:
        if bone.parent is None:
            visit(bone)
    return ordered


if __name__ == "__main__":
    main()
