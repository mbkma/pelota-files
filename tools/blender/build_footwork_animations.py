# Builds the player's footwork as actions (NLA tracks) of the game rig: the walk, the jog, the run and the steps back from
# strides recorded in a motion capture studio (gait_strides.py), the side shuffle and the crossover step from the motion
# captured from match play (player/mocap/*.npz).
#
# Usage (from the project root; the straight gaits are in player/between_points.blend, the others in
# player/player_djokovic.blend):
#   blender -b --factory-startup player/between_points.blend \
#       --python tools/blender/build_footwork_animations.py -- [--save] name ...
#
#   name     the gaits to build (GAITS, STRAIGHT_GAITS)
#   --save   saves the .blend; without it the file is left untouched (dry run)
#
# Then export them (export_player_assets.py). The printed cycle time and speed of a gait go into the game's import
# settings (scenes/player/animations/*_import.tres): the game plays the cycles as fast as the player runs.
#
# A gait captured from match play is one cycle of a capture, from touchdown to touchdown of the left foot. The cycle is
# closed (the difference between the last and the first pose is spread over it), brought to CYCLE_LENGTH, and the feet are
# put still on the ground while they carry the player. The travel is taken out.

import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gait_strides  # noqa: E402
import import_mocap_animation as mocap  # noqa: E402
import motion_rig as mr  # noqa: E402

FILES_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
RATE = mocap.BAKE_RATE
# The hands at ease
IDLE_ACTION = "g_idle_built"
# Length (s) every cycle is stored at; all of them start with the left foot's touchdown
CYCLE_LENGTH = 1.0
# Smoothing of the captured motion (frames at RATE)
CAPTURE_SMOOTHING = 1.5
FEET = {"L": mr.LEFT_LEG, "R": mr.RIGHT_LEG}
# The captured gaits: motion file, whether it is mirrored, the touchdowns of the left foot (s in the motion) that
# begin and end the cycle, the direction it travels in relative to where the player faces (degrees clockwise from
# the net), its speed (m/s), and the shares of the cycle each foot is on the ground at (`contacts`), read from the
# video. "upright" straightens the trunk, "side_upright" takes out some of its lean to where it goes (degrees).
SHUFFLE = {
    "file": "djokovic_rally_1.npz",
    "touchdowns": (1.817, 2.157),
    "contacts": {"L": (0.0, 0.45), "R": (0.68, 1.10)},
    "speed": 2.3,
    "upright": 10.0,
}
CROSSOVER = {
    "file": "djokovic_rally_1.npz",
    "touchdowns": (1.433, 1.817),
    "contacts": {"L": (0.0, 0.56), "R": (0.63, 1.10)},
    "speed": 3.2,
    "upright": 12.0,
    "side_upright": 14.0,
}
GAITS = {
    "shuffle_left": {**SHUFFLE, "heading": -90.0},
    "shuffle_right": {**SHUFFLE, "heading": 90.0, "mirror": True},
    "crossover_left": {**CROSSOVER, "heading": -90.0},
    "crossover_right": {**CROSSOVER, "heading": 90.0, "mirror": True},
}

# The gaits straight ahead and back, of the CMU database: motion file, its strides (s, from one step of the left foot to
# its next), what the arms do ("walk" and "run" swing them and carry the racket by CARRY, "ready" holds it in front, moving
# along a little (READY_ARMS)), and the posture and direction (see gait_strides.build)
STRAIGHT_GAITS = {
    "walk": ("cmu_35_01.npz", ((0.05, 1.183), (1.183, 2.300)), "walk", {
        "lean": 2.0, "look_down": 3.0, "neck": 14.0, "apart": 0.1, "arms_out": 5.0, "arms_hang": True, "arm_swing": 2.0,
        "elbows": 8.0, "taller": 0.022,
    }),
    "jog": ("cmu_16_36.npz", ((0.642, 1.442),), "run", {"lean": 6.0, "apart": 0.1, "arms_out": 12.0}),
    "run": ("cmu_16_55.npz", ((0.842, 1.442),), "run", {"lean": 11.0, "apart": 0.095, "arms_out": 12.0}),
    "walk_backward": (
        "cmu_143_39.npz", ((2.400, 3.033), (3.033, 3.633)), "ready", {"lean": 9.0, "apart": 0.1, "backward": True},
    ),
    "run_backward": (
        "cmu_141_31.npz", ((0.350, 0.850), (0.850, 1.342), (3.625, 4.125)), "ready",
        {"lean": 9.0, "apart": 0.1, "backward": True},
    ),
}  # fmt: skip

# How far a carrying foot is turned from the captured pitch, which is the least certain, to standing flat
FOOT_FLATTENING = 0.7
# How the racket is carried: the wrist straight and the hand turned as it falls, the handle at an angle (degrees) to the
# forearm, and to which side of the forearm the head is (game space)
CARRY = {"walk": (26.0, (0.12, 0.0, -1.0)), "run": (52.0, (0.10, 1.0, -0.45))}
HAND_BACK = (-0.92, 0.0, -0.38)
HAND_CLOSED = 0.45
# Bones of the arms, and the share of their captured movement they keep in the ready stance's pose
ARM_BONES = ("DEF-shoulder", "DEF-upper_arm", "DEF-forearm")
READY_ARMS = 0.35

def main():
    args = sys.argv[sys.argv.index("--") + 1 :]
    wanted = [arg for arg in args if arg in GAITS or arg in STRAIGHT_GAITS]
    rig_object = bpy.data.objects[mr.RIG_NAME]
    for bone in rig_object.pose.bones:
        for constraint in bone.constraints:
            constraint.mute = True
    rig = mr.Rig(rig_object)
    for name, gait in GAITS.items():
        if name in wanted:
            build(rig, name, **gait).store("g_%s_built" % name, RATE)
    for name, gait in STRAIGHT_GAITS.items():
        if name in wanted:
            print("GAIT %s" % name)
            build_straight(rig, *gait).store("g_%s_built" % name, RATE)
    if "--dump" in args:
        dump(rig, args[args.index("--dump") + 1], wanted)
    if "--save" in args:
        bpy.ops.wm.save_mainfile(compress=True)


# Joint positions of the gaits as .npy, for a quick look without the game.
def dump(rig, path, names):
    data = {}
    for name in names:
        clip = rig.clip_from_action("g_%s_built" % name, 1.0 + np.arange(61) * bpy.context.scene.render.fps / RATE)
        data[name] = mr.to_game(clip.world()[1])
    np.savez(path, names=rig.names, **data)


# The captured motion of a file at RATE.
def capture(rig, file):
    path = os.path.join(FILES_ROOT, "player", "mocap", file)
    poses, _ = mocap.capture_poses(rig.object, path, "footwork")
    clip = rig.clip_from_poses(poses)
    clip.smooth(CAPTURE_SMOOTHING)
    return clip


def build_straight(rig, file, strides, arms, posture):
    strides = [(first * RATE, last * RATE) for first, last in strides]
    cycle, cycle_frames, length = gait_strides.build(
        capture(rig, file), strides, int(round(CYCLE_LENGTH * RATE)) + 1, **posture
    )
    print("  cycle_time %.3f s  travel_speed %.2f m/s" % (cycle_frames / RATE, length * RATE / cycle_frames))
    if arms == "ready":
        _ready_arms(rig, cycle)
    else:
        _relax_left_hand(rig, cycle)
        if arms == "walk":
            _hang_left_hand(rig, cycle)
        _carry_racket(cycle, *CARRY[arms])
    return cycle


def build(
    rig, name, file, heading, contacts, speed, touchdowns, mirror=False, upright=0.0, side_upright=0.0
):
    clip = capture(rig, file)
    if mirror:
        clip = clip.mirrored()
        contacts = {"L": contacts["R"], "R": contacts["L"]}
    wanted = mr.to_blender([np.sin(np.radians(heading)), 0.0, -np.cos(np.radians(heading))])
    first, last = (time * RATE for time in touchdowns)
    travel = _root_at(clip, last) - _root_at(clip, first)
    # Turned so that it travels where it should.
    clip.turn_around(np.arctan2(wanted[1], wanted[0]) - np.arctan2(travel[1], travel[0]))
    cycle = _cycle(clip, first, last)
    cycle_time = touchdowns[1] - touchdowns[0]
    print("  captured speed %.2f m/s" % (np.linalg.norm(travel[:2]) / cycle_time))
    touchdown = _plant_feet(cycle, wanted * speed * cycle_time, contacts)
    cycle = gait_strides.starting_at(cycle, touchdown)
    cycle.align_knees()
    back = np.full(len(cycle), np.radians(side_upright / 2.0) * np.sign(wanted[0]))
    for bone in ("DEF-spine.001", "DEF-spine.003"):
        _tilt_back(cycle, bone, upright / 2.0)
        cycle.turn(bone, mr.axis_rotation(np.broadcast_to([0.0, -1.0, 0.0], (len(cycle), 3)), back))
    _ready_arms(rig, cycle)
    print("GAIT %-16s cycle_time %.3f s  travel_speed %.2f m/s" % (name, cycle_time, speed))
    return cycle


# Gives the free hand the fingers of the idle, in line with the forearm.
def _relax_left_hand(rig, cycle):
    idle = rig.clip_from_action(IDLE_ACTION, [1.0])
    for i, name in enumerate(rig.names):
        parent = rig.parents[i]
        while parent != -1 and rig.names[parent] != "DEF-hand.L":
            parent = rig.parents[parent]
        if parent != -1:
            cycle.basis[:, i] = idle.basis[:1, i]


# The free hand hangs from the forearm, its back outward and a little ahead (HAND_BACK, game space), the fingers
# loosely bent: the share HAND_CLOSED of the way from the idle's open hand to one closed like the hand on the racket.
def _hang_left_hand(rig, cycle):
    place = {name: rig.rest[rig.index["DEF-%s.L" % name]][:3, 3] for name in ("hand", "f_middle.01", "f_index.01", "f_pinky.01")}
    fingers = mr.normalized(place["f_middle.01"] - place["hand"])
    back = mr.normalized(np.cross(place["f_index.01"] - place["f_pinky.01"], fingers))
    forearm = mr.normalized(cycle.position("DEF-hand.L") - cycle.position(mr.FOREARM_TWIST["DEF-hand.L"]))
    outward = np.broadcast_to(mr.to_blender(HAND_BACK), forearm.shape)
    outward = mr.normalized(outward - np.sum(outward * forearm, axis=1, keepdims=True) * forearm)
    rest = rig.rest[rig.index["DEF-hand.L"]][:3, :3]
    cycle.set_rotation("DEF-hand.L", mr.frame(forearm, outward) @ mr.frame(fingers, back).T @ rest)
    cycle.spread_forearm_twist("DEF-hand.L")
    closed = rig.clip_from_action(IDLE_ACTION, [1.0]).mirrored()
    for i, name in enumerate(rig.names):
        if name.startswith(("DEF-f_", "DEF-thumb")) and name.endswith(".L"):
            pose = np.broadcast_to(closed.basis[:1, i], cycle.basis[:, i].shape)
            cycle.basis[:, i] = mr.slerp(cycle.basis[:, i], pose, HAND_CLOSED)


# Turns a bone of the trunk back by `angle` (degrees).
def _tilt_back(cycle, bone, angle):
    side = mr.normalized(cycle.position("DEF-upper_arm.L") - cycle.position("DEF-upper_arm.R"))
    cycle.turn(bone, mr.axis_rotation(side, np.full(len(cycle), -np.radians(angle))))


def _root_at(clip, frame):
    return clip.sampled([frame]).position(mr.ROOT)[0]


# The cycle between two frames, in place, its last pose the same as the first.
def _cycle(clip, first, last):
    share = np.linspace(0.0, 1.0, int(round(CYCLE_LENGTH * RATE)) + 1)
    cycle = clip.sampled(first + share * (last - first))
    positions, rotations = cycle.position(mr.ROOT), cycle.rotation(mr.ROOT)
    positions = positions - (positions[-1] - positions[0]) * share[:, None]
    middle = clip.rig.rest[clip.rig.index[mr.ROOT]][:2, 3]
    positions[:, :2] += middle - positions[:-1, :2].mean(axis=0)
    cycle.place_root(positions, rotations)
    cycle.close()
    return cycle


# Keeps a foot still on the ground (moving back at the player's speed, the travel being taken out) while it
# carries the player (`contacts`), and off the ground otherwise.
# `stride` is the travel (m) of a cycle. Returns the frame of the left foot's touchdown.
def _plant_feet(cycle, stride, contacts):
    period = len(cycle) - 1
    flat = contacts
    rest_height = cycle.rig.rest[cycle.rig.index["DEF-toe.L"]][2, 3]
    contacts = {side: tuple(int(round(share * period)) for share in contacts[side]) for side in FEET}
    # The capture drifts up and down: the body goes where the carrying foot stands on the ground.
    heights = [cycle.position("DEF-toe." + side)[:-1, 2] for side in FEET]
    frames = [np.arange(a, b) % period for a, b in contacts.values()]
    height = np.concatenate([values[at] for values, at in zip(heights, frames)]).mean() - rest_height
    cycle.move_root(np.array([0.0, 0.0, -height]))
    for side, leg in FEET.items():
        frames, weight = [], np.zeros(3 * period)
        a, b = contacts[side]
        for k in range(-1, 3):
            span = np.arange(max(a + k * period, 0), min(b + k * period, 3 * period))
            frames.extend(span)
            a_flat, b_flat = (int(round(share * period)) + k * period for share in flat[side])
            weight[max(a_flat, 0) : max(min(b_flat, 3 * period), 0)] = 1.0
        weight = mr.smoothed(weight, 0.05 * period)[period : 2 * period + 1]
        _flatten_foot(cycle, side, weight * FOOT_FLATTENING)
        toe = cycle.position("DEF-toe." + side)
        share = np.arange(3 * period) / period - 1.0
        path = np.tile(toe[:-1], (3, 1)) + share[:, None] * stride
        frames = np.unique(frames)
        offsets = np.empty((len(frames), 3))
        for span in np.split(np.arange(len(frames)), np.flatnonzero(np.diff(frames) > 1) + 1):
            spot = path[frames[span]].mean(axis=0)
            spot[2] = rest_height
            offsets[span] = spot - path[frames[span]]
        # Between two contacts the correction passes over smoothly.
        everywhere = np.arange(3 * period)
        offset = np.stack([np.interp(everywhere, frames, offsets[:, k]) for k in range(3)], axis=1)
        offset = mr.smoothed(offset, 1.5)[period : 2 * period + 1]
        offset[:, 2] = np.maximum(toe[:, 2] + offset[:, 2], rest_height) - toe[:, 2]
        cycle.reach(leg, cycle.position(leg[2]) + offset)
    return contacts["L"][0]


# The bones from those named `root` + side on.
def _bones_under(rig, root):
    indices = []
    for i in range(len(rig.names)):
        parent = i
        while parent != -1 and not rig.names[parent].startswith(root):
            parent = rig.parents[parent]
        if parent != -1:
            indices.append(i)
    return indices


# Turns a foot toward standing flat by `weight` (per frame).
def _flatten_foot(cycle, side, weight):
    foot, toe = "DEF-foot." + side, "DEF-toe." + side
    rest = [cycle.rig.rest[cycle.rig.index[name]][:3, 3] for name in (foot, toe)]
    slope = np.arctan2(rest[1][2] - rest[0][2], np.linalg.norm(rest[1][:2] - rest[0][:2]))
    along = cycle.position(toe) - cycle.position(foot)
    level = np.linalg.norm(along[:, :2], axis=1)
    pitch = np.arctan2(along[:, 2], level) - slope
    axis = mr.normalized(np.cross(along, [0.0, 0.0, 1.0]))
    toes = cycle.rotation(toe)
    turn = mr.axis_rotation(axis, -pitch * weight)
    cycle.turn(foot, turn)
    cycle.set_rotation(toe, turn @ toes)


# Holds the racket in front like in the ready stance, the arms moving along with the steps.
def _ready_arms(rig, cycle):
    ready = rig.clip_from_action(mocap.GRIP_ACTION, [1.0])
    for i in _bones_under(rig, "DEF-shoulder"):
        name = rig.names[i]
        pose = np.broadcast_to(ready.basis[:1, i], cycle.basis[:, i].shape)
        if name[:-2] in ARM_BONES:
            captured = cycle.basis[:, i]
            mean = mr.orthonormalized(captured[:-1].mean(axis=0))
            pose = mr.slerp(pose, pose @ mean.T @ captured, READY_ARMS)
        cycle.basis[:, i] = pose


# Holds the racket in a straight wrist at `angle` (degrees) to the forearm, its head on the side `toward` of it (see CARRY).
# In such a grip the strings are in one plane with the forearm.
def _carry_racket(cycle, angle, toward):
    forearm = mr.normalized(cycle.position("DEF-hand.R") - cycle.position(mr.FOREARM_TWIST["DEF-hand.R"]))
    toward = np.broadcast_to(mr.to_blender(toward), forearm.shape)
    aside = mr.normalized(toward - np.sum(toward * forearm, axis=1, keepdims=True) * forearm)
    shaft = np.cos(np.radians(angle)) * forearm + np.sin(np.radians(angle)) * aside
    held = mr.frame(shaft, np.cross(shaft, forearm)) @ mr.frame(mr.RACKET_SHAFT, mr.RACKET_NORMAL).T
    cycle.set_rotation("DEF-hand.R", held)
    cycle.spread_forearm_twist("DEF-hand.R")


# Turns the wrist so that the racket points in `direction` on average, its face upright, and swings along with
# `share` of the forearm's swing.
def point_racket(cycle, direction, share):
    forearm = cycle.rotation("DEF-forearm.R")
    mean = mr.orthonormalized(forearm[:-1].mean(axis=0))
    swing = mr.slerp(np.broadcast_to(np.eye(3), forearm.shape), forearm @ mean.T, share)
    _, normal = cycle.racket()
    side = np.sign(normal[:, 0].mean()) or 1.0
    held = mr.frame(mr.to_blender(direction), mr.to_blender([side, 0.0, 0.0]))
    cycle.set_rotation("DEF-hand.R", swing @ held @ mr.frame(mr.RACKET_SHAFT, mr.RACKET_NORMAL).T)
    cycle.limit_wrist()
    cycle.spread_forearm_twist("DEF-hand.R")


if __name__ == "__main__":
    main()
