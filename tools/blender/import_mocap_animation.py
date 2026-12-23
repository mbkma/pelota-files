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
#   --stroke             what the clip shows: serve (default), forehand, backhand (two-handed) or
#                        slice (one-handed backhand)
#   --start/--end        first/last frame of the clip to use (0-based frames of the motion, default: all)
#   --reference          hand-made action of the stroke the clip is fitted to (default: the stroke's,
#                        see STROKES), see below
#   --contact-height     m to raise (or, negative, lower) the racket hand at contact: makes the
#                        clips of the same stroke for higher and lower balls (see
#                        _shift_contact_height)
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
# the scene's.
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
# before it. A two-handed backhand's left hand holds the racket above the right throughout: it is put
# where it is relative to the right hand at the reference's contact (`grip_time`), with that pose's
# fingers, the arm reaching it by IK.
# The game markers of the new clip then follow from where its racket actually is (see the animation
# viewer, scenes/tools/animation_viewer).

import argparse
import sys

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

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
# Per stroke: the hand-made reference action, the wrist bend keys (see above; groundstrokes keep the
# idle's grip, the wrist following the forearm), whether the left hand holds the racket too and
# whether the clip ends where it started (see _return_to_start).
# The video shows neither the forearm's twist nor the wrist, so around a groundstroke's contact the
# racket hand turns to the orientation the reference's racket hand has at the reference's hit
# (`reference_hit`, s; it meets the game's ball squarely): by CONTACT_KEYS, (marker, seconds after it,
# share of the turn), linear in between and slerped. Bones
# under FIRST_POSE_ROOTS keep the reference's first pose (the other hand's fingers, the face).
STROKES = {
    "serve": {
        "reference": "g_serve",
        "wrist_bend_keys": SERVE_WRIST_BEND_KEYS,
        "two_handed": False,
        "return_to_start": False,
        "reference_hit": None,
    },
    "forehand": {
        "reference": "g_forehand",
        "wrist_bend_keys": (("start", 0.0, 0.0),),
        "two_handed": False,
        "return_to_start": True,
        "reference_hit": 1.033,
    },
    "backhand": {
        "reference": "g_backhand",
        "wrist_bend_keys": (("start", 0.0, 0.0),),
        "two_handed": True,
        "return_to_start": True,
        "reference_hit": 1.59,
        # Seconds into the reference where both hands hold the handle (its hit)
        "grip_time": 1.59,
    },
    "slice": {
        "reference": "g_backhand_slice",
        "wrist_bend_keys": (("start", 0.0, 0.0),),
        "two_handed": False,
        "return_to_start": True,
        "reference_hit": 0.233,
    },
}
FIRST_POSE_ROOTS = ("DEF-hand.L", "DEF-spine.006")
CONTACT_KEYS = (("swing", -0.1, 0.0), ("hit", -0.05, 1.0), ("hit", 0.08, 1.0), ("hit", 0.4, 0.0))
# A contact height shift (--contact-height) eases in before the forward swing and out in the follow-
# through: (marker, seconds after it, share), linear in between and smoothstepped. Of a lowering, the
# pelvis takes PELVIS_SHARE (at most MAX_PELVIS_DROP m, the knees bending), the racket arm the rest.
HEIGHT_KEYS = (("swing", -0.4, 0.0), ("swing", 0.0, 1.0), ("hit", 0.05, 1.0), ("hit", 0.45, 0.0))
PELVIS_SHARE = 0.45
MAX_PELVIS_DROP = 0.3
LEGS = (("DEF-shin.L", "DEF-foot.L"), ("DEF-shin.R", "DEF-foot.R"))
OTHER_HAND = "DEF-hand.L"
# Passes of the two-handed grip (see _hold_racket_with_other_hand)
GRIP_PASSES = 3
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
    motion = np.load(args.motion)
    scene_fps = bpy.context.scene.render.fps
    rig = bpy.data.objects[RIG_NAME]
    constraints = [c for pb in rig.pose.bones for c in pb.constraints if not c.mute]
    for constraint in constraints:
        constraint.mute = True

    end = args.end or len(motion["pelvis"])
    clip_rots = motion["global_rots"][args.start : end]
    clip_pelvis = motion["pelvis"][args.start : end]
    motion_fps = float(motion["fps"])
    stroke = STROKES[args.stroke]
    detect = _detect_serve_markers if args.stroke == "serve" else _detect_groundstroke_markers
    clip_markers = detect(motion["rest_joints"], motion["parents"], clip_rots, clip_pelvis, motion_fps)
    for marker in ("swing", "hit"):
        if getattr(args, marker) is not None:
            clip_markers[marker] = getattr(args, marker)
    print("clip markers (s): " + "  ".join("%s %.3f" % item for item in clip_markers.items()))
    step = motion_fps / scene_fps
    sample_frames = np.arange(0.0, len(clip_pelvis) - 1 + 1e-6, step)
    global_rots, pelvis = _sample(clip_rots, clip_pelvis, sample_frames)
    if stroke["return_to_start"]:
        _return_to_start(pelvis, int(round(clip_markers["hit"] * scene_fps)))

    reference = bpy.data.actions[args.reference or stroke["reference"]]
    reference_first_pose = _evaluate(rig, reference, reference.frame_range[0])
    grip = bpy.data.actions[GRIP_ACTION]
    grip_pose = _evaluate(rig, grip, grip.frame_range[0])
    marker_times = {"start": 0.0, **clip_markers}
    wrist_bend_keys = stroke["wrist_bend_keys"]
    key_times = [marker_times[marker] + offset for marker, offset, _ in wrist_bend_keys]
    key_shares = [share for _, _, share in wrist_bend_keys]
    wrist_bends = [np.interp(index / scene_fps, key_times, key_shares) for index in range(len(pelvis))]

    racket_contact = None
    contact_turns = [0.0] * len(pelvis)
    if stroke["reference_hit"] is not None:
        hit_frame = reference.frame_range[0] + stroke["reference_hit"] * scene_fps
        racket_contact = _evaluate(rig, reference, hit_frame)["__world__"][RACKET_HAND].to_quaternion()
        times = [marker_times[marker] + offset for marker, offset, _ in CONTACT_KEYS]
        shares = [share for _, _, share in CONTACT_KEYS]
        contact_turns = [np.interp(index / scene_fps, times, shares) for index in range(len(pelvis))]

    poses = retarget(
        rig,
        motion["rest_joints"],
        motion["parents"],
        global_rots,
        pelvis,
        reference_first_pose,
        grip_pose,
        wrist_bends,
        racket_contact,
        contact_turns,
    )
    if args.contact_height:
        times = [marker_times[marker] + offset for marker, offset, _ in HEIGHT_KEYS]
        shares = [share for _, _, share in HEIGHT_KEYS]
        weights = [_smoothstep(np.interp(index / scene_fps, times, shares)) for index in range(len(poses))]
        _shift_contact_height(rig, poses, weights, args.contact_height)
    if stroke["two_handed"]:
        grip_frame = reference.frame_range[0] + stroke["grip_time"] * scene_fps
        _hold_racket_with_other_hand(rig, poses, _evaluate(rig, reference, grip_frame))
    reference_track = next(t for t in rig.animation_data.nla_tracks if t.name == reference.name)
    _store(rig, args.name, poses, reference_track.mute)

    for constraint in constraints:
        constraint.mute = False
    print("retargeted %d frames into %s" % (len(poses), args.name))
    if args.save:
        bpy.ops.wm.save_mainfile()


def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("motion")
    parser.add_argument("name")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=None)
    parser.add_argument("--stroke", choices=sorted(STROKES), default="serve")
    parser.add_argument("--reference", default=None)
    parser.add_argument("--contact-height", type=float, default=0.0)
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
    racket_contact=None,
    contact_turns=None,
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
    reference_left = reference_world["DEF-thigh.L"].to_translation() - reference_world["DEF-thigh.R"].to_translation()
    first_root = Matrix(global_rots[0, 0].tolist())
    clip_left = first_root @ (smpl_rest[SMPL_LEFT_HIP] - smpl_rest[SMPL_RIGHT_HIP])
    yaw = Matrix.Rotation(_yaw(reference_left) - _yaw(clip_left), 3, "Z")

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
                if racket_contact is not None and contact_turns[frame] > 0.0:
                    parent_rotation = world_rotation[parent] @ relative_rest
                    current = (parent_rotation @ basis[name].to_3x3()).to_quaternion()
                    turned = current.slerp(racket_contact, contact_turns[frame]).to_matrix()
                    basis[name] = (parent_rotation.inverted() @ turned).to_4x4()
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


# Puts the other hand on the racket in every pose, where it is relative to the racket hand in
# `grip_pose` (a pose of the reference holding the racket with both hands), with that pose's fingers.
# The video puts the two hands apart by up to arm's length (each wrist is tracked on its own), so both
# give way: the racket hand moves half the way toward where the other hand's grip needs it, keeping
# its orientation, and the other hand takes the grip from there. Each arm reaches its hand by IK
# (Blender's IK constraint, evaluated per frame).
def _hold_racket_with_other_hand(rig, poses, grip_pose):
    world = grip_pose["__world__"]
    fingers = [bone.name for bone in rig.data.bones if _has_ancestor(bone, (OTHER_HAND,))]
    grip = world[RACKET_HAND].inverted() @ world[OTHER_HAND]
    hands = {RACKET_HAND: rig.pose.bones[RACKET_HAND], OTHER_HAND: rig.pose.bones[OTHER_HAND]}
    targets = {}
    constraints = []
    for name, hand in hands.items():
        target = bpy.data.objects.new(name + "_target", None)
        bpy.context.scene.collection.objects.link(target)
        targets[name] = target
        ik = hand.parent.constraints.new("IK")
        ik.target = target
        ik.chain_count = 2
        ik.use_tail = True
        copy = hand.constraints.new("COPY_ROTATION")
        copy.target = target
        constraints += [(hand.parent, ik), (hand, copy)]
    arms = [bone for hand in hands.values() for bone in (hand.parent.parent, hand.parent, hand)]
    misses = []
    # Only the poses set here move the rig.
    use_nla = rig.animation_data.use_nla
    rig.animation_data.use_nla = False
    for basis in poses:
        for name in fingers:
            basis[name] = grip_pose[name].copy()
        for name, matrix in basis.items():
            rig.pose.bones[name].matrix_basis = matrix
        for _, constraint in constraints:
            constraint.mute = True
        bpy.context.view_layer.update()
        racket_hand = hands[RACKET_HAND].matrix.copy()
        # The IK reaches with the forearm's tail, the wrist: aim it where the hand's head goes.
        gap = hands[OTHER_HAND].matrix.to_translation() - (racket_hand @ grip).to_translation()
        racket_hand = Matrix.Translation(gap / 2.0) @ racket_hand
        for _, constraint in constraints:
            constraint.mute = False
        # Where the other arm falls short, the racket hand follows it (a few passes).
        for _ in range(GRIP_PASSES):
            targets[RACKET_HAND].matrix_world = rig.matrix_world @ racket_hand
            targets[OTHER_HAND].matrix_world = rig.matrix_world @ racket_hand @ grip
            bpy.context.view_layer.update()
            short = hands[OTHER_HAND].head - (racket_hand @ grip).to_translation()
            racket_hand = Matrix.Translation(short) @ racket_hand
        targets[RACKET_HAND].matrix_world = rig.matrix_world @ racket_hand
        targets[OTHER_HAND].matrix_world = rig.matrix_world @ racket_hand @ grip
        bpy.context.view_layer.update()
        visual = {bone.name: bone.matrix.copy() for bone in arms}
        misses.append(
            max((targets[name].matrix_world.to_translation() - rig.matrix_world @ hand.head).length for name, hand in hands.items())
        )
        for bone in arms:
            parent = bone.parent
            relative_rest = parent.bone.matrix_local.inverted() @ bone.bone.matrix_local
            parent_matrix = visual[parent.name] if parent.name in visual else parent.matrix
            basis[bone.name] = relative_rest.inverted() @ parent_matrix.inverted() @ visual[bone.name]
    rig.animation_data.use_nla = use_nla
    print("two-handed grip: largest miss %.3f m (frame %d)" % (max(misses), int(np.argmax(misses)) + 1))
    for bone, constraint in constraints:
        bone.constraints.remove(constraint)
    for target in targets.values():
        bpy.data.objects.remove(target)


def _smoothstep(share):
    return share * share * (3.0 - 2.0 * share)


# Raises (or lowers) the racket hand by `height` (m) by the `weights` of the frames, keeping its
# orientation: a lowering first drops the pelvis (PELVIS_SHARE of it, the feet staying where they are,
# the knees bending), the racket arm reaches the rest. Each limb follows its target by IK (Blender's
# IK constraint on the chain's two bones, the end bone copying the target's rotation, evaluated per
# frame).
def _shift_contact_height(rig, poses, weights, height):
    pelvis_drop = min(MAX_PELVIS_DROP, -height * PELVIS_SHARE) if height < 0.0 else 0.0
    limbs = [(rig.pose.bones[end], rig.pose.bones[middle]) for middle, end in LEGS]
    racket_hand = rig.pose.bones[RACKET_HAND]
    limbs.append((racket_hand, racket_hand.parent))
    targets, constraints = {}, []
    for end, middle in limbs:
        target = bpy.data.objects.new(end.name + "_target", None)
        bpy.context.scene.collection.objects.link(target)
        targets[end.name] = target
        ik = middle.constraints.new("IK")
        ik.target = target
        ik.chain_count = 2
        ik.use_tail = True
        copy = end.constraints.new("COPY_ROTATION")
        copy.target = target
        constraints += [(middle, ik), (end, copy)]
    chain = [bone for end, middle in limbs for bone in (middle.parent, middle, end)]
    use_nla = rig.animation_data.use_nla
    rig.animation_data.use_nla = False
    for basis, weight in zip(poses, weights):
        if weight <= 0.0:
            continue
        for name, matrix in basis.items():
            rig.pose.bones[name].matrix_basis = matrix
        for _, constraint in constraints:
            constraint.mute = True
        bpy.context.view_layer.update()
        goals = {end.name: end.matrix.copy() for end, _ in limbs}
        goals[RACKET_HAND] = Matrix.Translation((0.0, 0.0, height * weight)) @ goals[RACKET_HAND]
        root = rig.pose.bones[ROOT_BONE]
        lowered = Matrix.Translation((0.0, 0.0, -pelvis_drop * weight)) @ root.matrix
        basis[ROOT_BONE] = root.bone.matrix_local.inverted() @ lowered
        root.matrix_basis = basis[ROOT_BONE]
        for name, goal in goals.items():
            targets[name].matrix_world = rig.matrix_world @ goal
        for _, constraint in constraints:
            constraint.mute = False
        bpy.context.view_layer.update()
        visual = {bone.name: bone.matrix.copy() for bone in chain}
        for bone in chain:
            parent = bone.parent
            relative_rest = parent.bone.matrix_local.inverted() @ bone.bone.matrix_local
            parent_matrix = visual[parent.name] if parent.name in visual else parent.matrix
            basis[bone.name] = relative_rest.inverted() @ parent_matrix.inverted() @ visual[bone.name]
    rig.animation_data.use_nla = use_nla
    for bone, constraint in constraints:
        bone.constraints.remove(constraint)
    for target in targets.values():
        bpy.data.objects.remove(target)
    print("contact height shift %+.2f m (pelvis %.2f m)" % (height, -pelvis_drop))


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


# Keys the poses into a new action (replacing one of the same name) in an NLA track of that name.
def _store(rig, name, poses, reference_track_mute):
    old = bpy.data.actions.get(name)
    if old is not None:
        bpy.data.actions.remove(old)
    for track in list(rig.animation_data.nla_tracks):
        if track.name == name:
            rig.animation_data.nla_tracks.remove(track)

    action = bpy.data.actions.new(name)
    action.use_fake_user = True
    rig.animation_data.action = action
    previous = {}
    for index, basis in enumerate(poses):
        frame = 1 + index
        for bone_name, matrix in basis.items():
            pose_bone = rig.pose.bones[bone_name]
            location, rotation, _ = matrix.decompose()
            if bone_name in previous and previous[bone_name].dot(rotation) < 0.0:
                rotation = -rotation  # stay on the same hemisphere so interpolation takes the short way
            previous[bone_name] = rotation
            pose_bone.rotation_quaternion = rotation
            pose_bone.keyframe_insert("rotation_quaternion", frame=frame, group=bone_name)
            if bone_name == ROOT_BONE:
                pose_bone.location = location
                pose_bone.keyframe_insert("location", frame=frame, group=bone_name)
    rig.animation_data.action = None

    track = rig.animation_data.nla_tracks.new()
    track.name = name
    strip = track.strips.new(name, int(action.frame_range[0]), action)
    strip.name = name
    track.mute = reference_track_mute


if __name__ == "__main__":
    main()
