# Builds the player's footwork as actions (NLA tracks) of the game rig, from the motions captured from match
# play (player/mocap/*.npz): the walk, the run, the side shuffle and the crossover step.
#
# Usage (from the project root):
#   blender -b --factory-startup player/player_djokovic.blend \
#       --python tools/blender/build_footwork_animations.py -- [--save] [name ...]
#
#   name     builds only the listed gaits (GAITS)
#   --save   saves the .blend; without it the file is left untouched (dry run)
#
# Then export them (export_player_assets.py). The printed cycle time and speed of a gait go into the game's
# scenes/player/animations/base_animations_import.tres: the game plays the cycles as fast as the player runs.
#
# A gait is one or more cycles of a capture, from touchdown to touchdown of the left foot. The cycles are
# averaged, closed (the difference between the last and the first pose is spread over the cycle), brought to
# CYCLE_LENGTH, and the feet are put still on the ground while they carry the player. The travel is taken out.

import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import import_mocap_animation as mocap  # noqa: E402
import motion_rig as mr  # noqa: E402

FILES_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
RATE = mocap.BAKE_RATE
# Length (s) every cycle is stored at; all of them start with the left foot's touchdown
CYCLE_LENGTH = 1.0
# Smoothing of the captured motion (frames at RATE)
CAPTURE_SMOOTHING = 1.5
FEET = {"L": mr.LEFT_LEG, "R": mr.RIGHT_LEG}
# The gaits: motion file, whether it is mirrored, the touchdowns of the left foot (s in the motion) that begin
# and end its cycles, the direction it travels in relative to where the player faces (degrees clockwise from
# the net), its speed (m/s; default: the captured one), and what the arms do: "walk" moves them as
# captured and carries the racket by CARRY, "ready" holds it in front, moving along a little (READY_ARMS),
# "run" swings them from there (ARM_SWING, CARRY).
# "backward" plays the gait in reverse, "head_up" raises the head (degrees). "half" takes the
# time between the touchdowns for a single step and adds its mirror image, "cycle_time" (s) overrides the
# captured time of a cycle. "upright" straightens the trunk (degrees), "taller" lifts the hips (m), and the
# knees point at most "knees_out" (degrees) out of the toes.
# Quick steps come with their `contacts`, read from the video: the shares of the cycle each foot is on the
# ground at. The slower gaits' are found in the capture.
SHUFFLE = {
    "file": "djokovic_rally_1.npz",
    "touchdowns": (1.817, 2.157),
    "contacts": {"L": (0.0, 0.45), "R": (0.68, 1.10)},
    "speed": 2.3,
}
CROSSOVER = {
    "file": "djokovic_rally_1.npz",
    "touchdowns": (1.433, 1.817),
    "contacts": {"L": (0.0, 0.56), "R": (0.63, 1.10)},
    "speed": 3.2,
}
WALK = {"file": "djokovic_walk_1.npz", "touchdowns": (1.367, 2.5), "heading": 0.0, "head_up": 17.0, "knees_out": 9.0}
# The capture confuses the legs from 1.23 s on: the run is the step before and its mirror image.
RUN = {
    "file": "sinner_run_1.npz",
    "touchdowns": (0.917, 1.215),
    "contacts": {"L": (0.0, 0.40), "R": (0.5, 0.90)},
    "heading": 0.0,
    "speed": 3.9,
    "cycle_time": 0.68,
    "half": True,
}
GAITS = {
    "walk": {**WALK, "arms": "walk"},
    "walk_backward": {**WALK, "arms": "ready", "backward": True},
    "run": {**RUN, "arms": "run", "upright": 16.0, "taller": 0.05, "head_up": 6.0, "knees_out": 8.0},
    "run_backward": {**WALK, "speed": 2.4, "cycle_time": 0.72, "arms": "ready", "backward": True, "taller": -0.05},
    "shuffle_left": {**SHUFFLE, "heading": -90.0},
    "shuffle_right": {**SHUFFLE, "heading": 90.0, "mirror": True},
    "crossover_left": {**CROSSOVER, "heading": -90.0},
    "crossover_right": {**CROSSOVER, "heading": 90.0, "mirror": True},
}

# A foot carries the player while its toes are at most CONTACT_HEIGHT (m) above their lowest point of the cycle
# and move slower over the ground than CONTACT_SPEED times the player
CONTACT_HEIGHT = 0.045
CONTACT_SPEED = 0.45
CONTACT_MIN = 0.12
# How far a carrying foot is turned from the captured pitch, which is the least certain, to standing flat
FOOT_FLATTENING = 0.7
# Direction the racket points while it is carried (game space), and the share of the forearm's swing it follows
CARRY = {"walk": ((0.12, -0.50, -0.86), 0.7), "run": ((0.25, 0.30, -0.92), 0.6)}
# Bones of the arms, and the share of their captured movement they keep in the ready stance's pose
ARM_BONES = ("DEF-shoulder", "DEF-upper_arm", "DEF-forearm")
READY_ARMS = 0.35
# Running, the captured player holds the racket in both hands. Between the balls the arms swing instead: how
# far they hang back from the ready stance's pose, their swing with the feet, and how far they open to their
# side, so that the free hand passes the racket (degrees)
ARM_SWING = {
    "DEF-upper_arm.L": (14.0, 26.0, 14.0),
    "DEF-forearm.L": (0.0, 8.0, 30.0),
    "DEF-upper_arm.R": (14.0, -16.0, 12.0),
    "DEF-forearm.R": (0.0, 0.0, 34.0),
}
# Running and walking ahead, how far the knees may point inward and outward of the way (degrees)
LEGS_AHEAD = (3.0, 9.0)
# The capture shrugs: share the shoulders are let down by
SHOULDER_DROP = 0.6


def main():
    args = sys.argv[sys.argv.index("--") + 1 :]
    wanted = [arg for arg in args if arg in GAITS]
    rig_object = bpy.data.objects[mr.RIG_NAME]
    for bone in rig_object.pose.bones:
        for constraint in bone.constraints:
            constraint.mute = True
    rig = mr.Rig(rig_object)
    for name, gait in GAITS.items():
        if not wanted or name in wanted:
            build(rig, name, **gait).store("g_%s_built" % name, RATE)
    if "--dump" in args:
        dump(rig, args[args.index("--dump") + 1], list(wanted or GAITS))
    if "--save" in args:
        bpy.ops.wm.save_mainfile(compress=True)


# Joint positions of the gaits as .npy, for a quick look without the game.
def dump(rig, path, names):
    data = {}
    for name in names:
        clip = rig.clip_from_action("g_%s_built" % name, 1.0 + np.arange(61) * bpy.context.scene.render.fps / RATE)
        data[name] = mr.to_game(clip.world()[1])
    np.savez(path, names=rig.names, **data)


# The captured motion of a file at RATE, up to `end` (s).
def capture(rig, file, end=None):
    path = os.path.join(FILES_ROOT, "player", "mocap", file)
    poses, _ = mocap.capture_poses(rig.object, path, "footwork")
    clip = rig.clip_from_poses(poses[: end and int(np.ceil(end * RATE)) + 1])
    clip.smooth(CAPTURE_SMOOTHING)
    return clip


def build(
    rig, name, file, touchdowns, heading, mirror=False, speed=None, cycle_time=None, half=False, arms="ready",
    contacts=None, backward=False, upright=0.0, taller=0.0, head_up=0.0, knees_out=22.0
):  # fmt: skip
    clip = capture(rig, file, touchdowns[-1] if half else None)
    if mirror:
        clip = clip.mirrored()
        contacts = contacts and {"L": contacts["R"], "R": contacts["L"]}
    first, last = touchdowns[0] * RATE, touchdowns[-1] * RATE
    travel = _root_at(clip, last) - _root_at(clip, first)
    # Turned so that it travels where it should.
    wanted = mr.to_blender([np.sin(np.radians(heading)), 0.0, -np.cos(np.radians(heading))])
    clip.turn_around(np.arctan2(wanted[1], wanted[0]) - np.arctan2(travel[1], travel[0]))
    cycles = [_cycle(clip, a * RATE, b * RATE, half) for a, b in zip(touchdowns, touchdowns[1:])]
    captured_time = (touchdowns[-1] - touchdowns[0]) / (len(touchdowns) - 1) * (2 if half else 1)
    cycle_time = cycle_time or captured_time
    captured_speed = np.linalg.norm(travel[:2]) / (touchdowns[-1] - touchdowns[0])
    result = cycles[0]
    for i, other in enumerate(cycles[1:]):
        result = result.blended(other, 1.0 / (i + 2))
    stride = wanted * (speed or captured_speed) * cycle_time
    if "--raw" not in sys.argv:
        if heading == 0.0:
            result.align_knees(*LEGS_AHEAD, np.broadcast_to(wanted, (len(result), 3)))
        touchdown, lift_off = _plant_feet(result, stride, wanted * captured_speed * captured_time, contacts)
        result = _starting_at(result, lift_off, -1) if backward else _starting_at(result, touchdown)
        print("  knees", [np.round(np.degrees(result.knee_angle(leg))[::10]).astype(int).tolist() for leg in FEET.values()])
        if taller:
            _stand_taller(result, taller)
        result.align_knees(outward=knees_out)
    if upright:
        for bone in ("DEF-spine.001", "DEF-spine.003"):
            _tilt_back(result, bone, upright / 2.0)
    if arms == "ready":
        _ready_arms(rig, result)
    elif arms == "run":
        _ready_arms(rig, result)
        _swing_arms(result)
        _carry_racket(result, *CARRY[arms])
    else:
        _relax_shoulders(rig, result)
        _carry_racket(result, *CARRY[arms])
    if head_up:
        _tilt_back(result, "DEF-spine.006", head_up)
    left = result.position("DEF-thigh.L") - result.position("DEF-thigh.R")
    print("  hips yaw", np.round(np.degrees(np.arctan2(left[:, 1], left[:, 0]))[::10]).tolist())
    print("GAIT %-16s cycle_time %.3f s  travel_speed %.2f m/s (captured %.2f)" % (
        name, cycle_time, speed or captured_speed, captured_speed))
    return result


# Turns a bone of the trunk back by `angle` (degrees).
def _tilt_back(cycle, bone, angle):
    side = mr.normalized(cycle.position("DEF-upper_arm.L") - cycle.position("DEF-upper_arm.R"))
    cycle.turn(bone, mr.axis_rotation(side, np.full(len(cycle), -np.radians(angle))))


# Lifts the hips by `height` (m), the feet staying where they are.
def _stand_taller(cycle, height):
    feet = {leg: cycle.position(leg[2]) for leg in FEET.values()}
    cycle.move_root(np.array([0.0, 0.0, height]))
    for leg, foot in feet.items():
        cycle.reach(leg, foot)


# Swings the arms against the legs (ARM_SWING), as far as the feet are apart.
def _swing_arms(cycle):
    apart = cycle.position("DEF-foot.L")[:, 1] - cycle.position("DEF-foot.R")[:, 1]
    apart = np.tile(apart[:-1], 3)
    period = len(cycle) - 1
    apart = mr.smoothed(apart, 3.0)[period : 2 * period + 1] / np.abs(apart).max()
    side = mr.normalized(cycle.position("DEF-upper_arm.L") - cycle.position("DEF-upper_arm.R"))
    for name, (middle, swing, opening) in ARM_SWING.items():
        up = np.broadcast_to([0.0, 0.0, 1.0 if name.endswith(".L") else -1.0], (len(cycle), 3))
        cycle.turn(name, mr.axis_rotation(up, np.full(len(cycle), np.radians(opening))))
        cycle.turn(name, mr.axis_rotation(side, np.radians(middle + swing * apart)))


def _root_at(clip, frame):
    return clip.sampled([frame]).position(mr.ROOT)[0]


# The cycle between two frames, in place, its last pose the same as the first; from a single step (`half`) the
# step followed by its mirror image.
def _cycle(clip, first, last, half=False):
    count = int(round(CYCLE_LENGTH * RATE)) // (2 if half else 1) + 1
    share = np.linspace(0.0, 1.0, count)
    cycle = clip.sampled(first + share * (last - first))
    if half:
        # On average the body faces where it runs: turned to the ball it would limp once mirrored.
        left = cycle.position("DEF-thigh.L") - cycle.position("DEF-thigh.R")
        yaw = np.arctan2(left[:, 1], left[:, 0])
        cycle.turn_around(-(yaw[0] + yaw[-1]) / 2.0)
    positions, rotations = cycle.position(mr.ROOT), cycle.rotation(mr.ROOT)
    travel = positions[-1] - positions[0]
    positions = positions - travel * share[:, None]
    middle = clip.rig.rest[clip.rig.index[mr.ROOT]][:2, 3]
    positions[:, :2] += middle - positions[:-1, :2].mean(axis=0)
    cycle.place_root(positions, rotations)
    end = cycle.mirrored() if half else cycle
    vectors = mr.rotation_vectors(np.swapaxes(end.basis[0], -1, -2) @ cycle.basis[-1])
    mirrored = mr.rotation_vectors(np.swapaxes(cycle.basis[0], -1, -2) @ end.basis[-1])
    # The difference is spread over the cycle: half of it is taken out at either end.
    for difference, part in ((mirrored, np.minimum(share - 0.5, 0.0)), (vectors, np.maximum(share - 0.5, 0.0))):
        angles = np.linalg.norm(difference, axis=-1)
        cycle.basis = cycle.basis @ mr.axis_rotation(mr.normalized(difference)[None], -angles[None] * part[:, None])
    if half:
        other = cycle.mirrored()
        cycle = mr.Clip(clip.rig, np.concatenate([cycle.basis, other.basis[1:]]), np.concatenate([cycle.root, other.root[1:]]))
    return cycle


# Keeps a foot still on the ground (moving back at the player's speed, the travel being taken out) while it
# carries the player, and off the ground otherwise. `stride` is the travel (m) of a cycle, `captured_stride` the
# one of the capture. Returns the frames of the left foot's touchdown and lift-off.
def _plant_feet(cycle, stride, captured_stride, given):
    period = len(cycle) - 1
    rest_height = cycle.rig.rest[cycle.rig.index["DEF-toe.L"]][2, 3]
    contacts = {side: _contacts(cycle, side, captured_stride, given) for side in FEET}
    for side, spans in contacts.items():
        print("  %s carries " % side + ", ".join("%.2f-%.2f" % (a / period, b / period) for a, b in spans))
    # The capture drifts up and down: the body goes where the carrying foot stands on the ground.
    heights = [cycle.position("DEF-toe." + side)[:-1, 2] for side in FEET]
    frames = [np.concatenate([np.arange(a, b) % period for a, b in spans]) for spans in contacts.values()]
    height = np.concatenate([values[at] for values, at in zip(heights, frames)]).mean() - rest_height
    cycle.move_root(np.array([0.0, 0.0, -height]))
    for side, leg in FEET.items():
        frames, weight = [], np.zeros(3 * period)
        for a, b in contacts[side]:
            for k in range(-1, 3):
                span = np.arange(max(a + k * period, 0), min(b + k * period, 3 * period))
                frames.extend(span)
                weight[span] = 1.0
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


# The spans of frames a foot carries the player in: (first, after the last), beginning within the cycle.
def _contacts(cycle, side, stride, given):
    period = len(cycle) - 1
    if given:
        return [tuple(int(round(share * period)) for share in given[side])]
    toe = cycle.position("DEF-toe." + side)
    path = np.tile(toe[:-1], (3, 1)) + (np.arange(3 * period) / period - 1.0)[:, None] * stride
    speed = mr.smoothed(np.linalg.norm(np.gradient(path, axis=0)[:, :2], axis=1), 1.0)
    slow = speed < CONTACT_SPEED * np.linalg.norm(stride) / period
    low = path[:, 2] < path[:, 2].min() + CONTACT_HEIGHT
    spans = _intervals(slow & low, int(CONTACT_MIN * period))
    # Contacts split by a flicker of the capture belong together.
    for i in range(len(spans) - 1, 0, -1):
        if spans[i][0] - spans[i - 1][1] < CONTACT_MIN * period:
            spans[i - 1 : i + 1] = [(spans[i - 1][0], spans[i][1])]
    spans = [(a - period, b - period) for a, b in spans if period <= a < 2 * period]
    return sorted(spans, key=lambda span: span[0] - span[1])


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


# The cycle beginning at `frame`, forward (`step` 1) or in reverse (-1).
def _starting_at(cycle, frame, step=1):
    period = len(cycle) - 1
    return cycle.sampled((np.arange(period + 1) * step + frame) % period)


# Holds the racket in front like in the ready stance, the arms moving along with the steps.
def _ready_arms(rig, cycle):
    ready = rig.clip_from_action(mocap.GRIP_ACTION, [1.0])
    for i, name in enumerate(rig.names):
        parent, in_arm = i, False
        while parent != -1 and not in_arm:
            in_arm = rig.names[parent].startswith("DEF-shoulder")
            parent = rig.parents[parent]
        if not in_arm:
            continue
        pose = np.broadcast_to(ready.basis[:1, i], cycle.basis[:, i].shape)
        if name[:-2] in ARM_BONES:
            captured = cycle.basis[:, i]
            mean = mr.orthonormalized(captured[:-1].mean(axis=0))
            pose = mr.slerp(pose, pose @ mean.T @ captured, READY_ARMS)
        cycle.basis[:, i] = pose


def _relax_shoulders(rig, cycle):
    idle = rig.clip_from_action(mocap.GRIP_ACTION, [1.0])
    for side in ("L", "R"):
        arm = cycle.rotation("DEF-upper_arm." + side)
        i = rig.index["DEF-shoulder." + side]
        captured = cycle.basis[:, i]
        cycle.basis[:, i] = mr.slerp(captured, np.broadcast_to(idle.basis[:1, i], captured.shape), SHOULDER_DROP)
        cycle.set_rotation("DEF-upper_arm." + side, arm)


# Turns the wrist so that the racket points in `direction` on average, its face upright, and swings along with
# `share` of the forearm's swing.
def _carry_racket(cycle, direction, share):
    forearm = cycle.rotation("DEF-forearm.R")
    mean = mr.orthonormalized(forearm[:-1].mean(axis=0))
    swing = mr.slerp(np.broadcast_to(np.eye(3), forearm.shape), forearm @ mean.T, share)
    _, normal = cycle.racket()
    side = np.sign(normal[:, 0].mean()) or 1.0
    held = mr.frame(mr.to_blender(direction), mr.to_blender([side, 0.0, 0.0]))
    cycle.set_rotation("DEF-hand.R", swing @ held @ mr.frame(mr.RACKET_SHAFT, mr.RACKET_NORMAL).T)
    cycle.limit_wrist()
    cycle.spread_forearm_twist("DEF-hand.R")


# Runs of true values at least `least` long, as (first, after the last).
def _intervals(values, least):
    edges = np.flatnonzero(np.diff(np.concatenate([[0], values.astype(int), [0]])))
    return [(a, b) for a, b in zip(edges[::2], edges[1::2]) if b - a >= least]


if __name__ == "__main__":
    main()
