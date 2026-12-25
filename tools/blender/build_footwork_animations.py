# Builds the player's footwork as actions (NLA tracks) of the game rig: the jog, the run and the steps back from
# measured joint angles (gait_curves.py), the side shuffle and the crossover step from the motion captured from match
# play (player/mocap/*.npz), and so is the walk.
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
# A captured gait is one cycle of a capture, from touchdown to touchdown of the left foot. The cycle is closed (the
# difference between the last and the first pose is spread over it), brought to CYCLE_LENGTH, and the feet are
# put still on the ground while they carry the player. The travel is taken out.

import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gait_curves  # noqa: E402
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
# The walk between the points: Medvedev strolling back with the racket hanging. The video shows one whole step (from the
# touchdown of the right foot to that of the left, `step`, s), so the cycle is that step and its mirror image; the arms
# swing on by themselves, the one with the racket less. `flat` are the shares of the cycle a foot is flat on the ground.
# The hips ride on the standing leg, its knee bent by the keys `knees`. "free_arm" hangs the arm without the racket
# farther back and straightens its elbow (degrees): in the video it is just coming down from the stroke.
WALK = {
    "file": "medvedev_walk_1.npz",
    "step": (1.067, 1.683),
    "arm_swing": (0.95, 1.967),
    "contacts": {"R": (0.0, 0.62), "L": (0.5, 1.12)},
    "flat": {"R": (0.08, 0.36), "L": (0.58, 0.86)},
    "speed": 1.12,
    "upright": 8.0,
    "arms": "walk",
    "free_arm": (12.0, 28.0),
    "knees": gait_curves.WALK_LEG["knee"],
}
GAITS = {
    "walk": {**WALK, "heading": 0.0},
    "shuffle_left": {**SHUFFLE, "heading": -90.0},
    "shuffle_right": {**SHUFFLE, "heading": 90.0, "mirror": True},
    "crossover_left": {**CROSSOVER, "heading": -90.0},
    "crossover_right": {**CROSSOVER, "heading": 90.0, "mirror": True},
}

# The gaits straight ahead and back: what the arms do ("walk" and "run" swing them and carry the racket by CARRY,
# "ready" holds it in front, moving along a little (READY_ARMS)), and whether the gait is played in reverse
STRAIGHT_GAITS = {
    "jog": (gait_curves.JOG, "run", False),
    "run": (gait_curves.RUN, "run", False),
    "walk_backward": (gait_curves.BACKPEDAL, "ready", True),
    "run_backward": (gait_curves.FAST_BACKPEDAL, "ready", True),
}

# How far a carrying foot is turned from the captured pitch, which is the least certain, to standing flat
FOOT_FLATTENING = 0.7
# Direction the racket points while it is carried (game space), and the share of the forearm's swing it follows
CARRY = {"walk": ((0.10, -0.80, -0.60), 0.85), "run": ((0.25, 0.30, -0.92), 0.6)}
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
        if not wanted or name in wanted:
            build(rig, name, **gait).store("g_%s_built" % name, RATE)
    for name, gait in STRAIGHT_GAITS.items():
        if not wanted or name in wanted:
            build_straight(rig, name, *gait).store("g_%s_built" % name, RATE)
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


# The captured motion of a file at RATE.
def capture(rig, file):
    path = os.path.join(FILES_ROOT, "player", "mocap", file)
    poses, _ = mocap.capture_poses(rig.object, path, "footwork")
    clip = rig.clip_from_poses(poses)
    clip.smooth(CAPTURE_SMOOTHING)
    return clip


def build_straight(rig, name, gait, arms, backward):
    print("GAIT %-16s cycle_time %.3f s  travel_speed %.2f m/s" % (name, gait.cycle_time, gait.speed))
    cycle = gait_curves.build(rig, gait, int(round(CYCLE_LENGTH * RATE)) + 1, rig.clip_from_action(IDLE_ACTION, [1.0]))
    if backward:
        cycle = _starting_at(cycle, int(round(gait.duty * CYCLE_LENGTH * RATE)), -1)
    if arms == "ready":
        _ready_arms(rig, cycle)
    else:
        _carry_racket(cycle, *CARRY[arms])
    return cycle


def build(
    rig, name, file, heading, contacts, speed, touchdowns=None, step=None, arm_swing=None, mirror=False, upright=0.0,
    side_upright=0.0, flat=None, arms="ready", free_arm=None, knees=None,
):  # fmt: skip
    clip = capture(rig, file)
    if mirror:
        clip = clip.mirrored()
        contacts = {"L": contacts["R"], "R": contacts["L"]}
    wanted = mr.to_blender([np.sin(np.radians(heading)), 0.0, -np.cos(np.radians(heading))])
    if step:
        cycle = _cycle_of_step(clip, step, arm_swing, wanted)
        cycle_time = 2.0 * (step[1] - step[0])
    else:
        first, last = (time * RATE for time in touchdowns)
        travel = _root_at(clip, last) - _root_at(clip, first)
        # Turned so that it travels where it should.
        clip.turn_around(np.arctan2(wanted[1], wanted[0]) - np.arctan2(travel[1], travel[0]))
        cycle = _cycle(clip, first, last)
        cycle_time = touchdowns[1] - touchdowns[0]
    touchdown = _plant_feet(cycle, wanted * speed * cycle_time, contacts, flat)
    if knees:
        _ride_on_legs(cycle, contacts, knees)
    cycle = _starting_at(cycle, touchdown)
    cycle.align_knees()
    back = np.full(len(cycle), np.radians(side_upright / 2.0) * np.sign(wanted[0]))
    for bone in ("DEF-spine.001", "DEF-spine.003"):
        _tilt_back(cycle, bone, upright / 2.0)
        cycle.turn(bone, mr.axis_rotation(np.broadcast_to([0.0, -1.0, 0.0], (len(cycle), 3)), back))
    if arms == "ready":
        _ready_arms(rig, cycle)
    else:
        cycle.hang_shoulders()
        _relax_left_hand(rig, cycle)
        if free_arm:
            side = np.broadcast_to(mr.to_blender([1.0, 0.0, 0.0]), (len(cycle), 3))
            cycle.turn("DEF-upper_arm.L", mr.axis_rotation(side, np.full(len(cycle), -np.radians(free_arm[0]))))
            cycle.turn("DEF-forearm.L", mr.axis_rotation(side, np.full(len(cycle), -np.radians(free_arm[1]))))
        _carry_racket(cycle, *CARRY[arms])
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


# The cycle, in place, of the captured `step` (s) and its mirror image, the player turned to face `wanted`. The arms
# swing evenly (one wave a cycle) as they do in the capture from `arm_swing[0]` to `arm_swing[1]` (s).
def _cycle_of_step(clip, step, arm_swing, wanted):
    rig, half = clip.rig, int(round(CYCLE_LENGTH * RATE)) // 2
    share = np.linspace(0.0, 1.0, half + 1)
    frames = (step[0] + share * (step[1] - step[0])) * RATE
    part = clip.sampled(frames)
    left = part.position("DEF-thigh.L").mean(axis=0) - part.position("DEF-thigh.R").mean(axis=0)
    turn = np.arctan2(wanted[1], wanted[0]) - (np.arctan2(left[1], left[0]) - np.pi / 2.0)
    clip.turn_around(turn)
    part = clip.sampled(frames)
    positions = part.position(mr.ROOT)
    travel = np.polyfit(share, positions[:, :2], 1)[0]
    positions[:, :2] -= positions[:, :2].mean(axis=0) + (share[:, None] - 0.5) * travel
    positions[:, :2] += rig.rest[rig.index[mr.ROOT]][:2, 3]
    part.place_root(positions, part.rotation(mr.ROOT))
    # Either end meets the other end's mirror image halfway.
    other = part.mirrored()
    start = mr.rotation_vectors(np.swapaxes(part.basis[0], -1, -2) @ other.basis[-1]) * 0.5
    end = mr.rotation_vectors(np.swapaxes(part.basis[-1], -1, -2) @ other.basis[0]) * 0.5
    for vectors, weight in ((start, 1.0 - share), (end, share)):
        angles = np.linalg.norm(vectors, axis=-1)
        part.basis = part.basis @ mr.axis_rotation(mr.normalized(vectors)[None], angles[None] * weight[:, None])
    gap = (other.root[-1] - part.root[0]) * 0.5, (other.root[0] - part.root[-1]) * 0.5
    part.root = part.root + gap[0] * (1.0 - share)[:, None] + gap[1] * share[:, None]
    other = part.mirrored()
    cycle = mr.Clip(
        rig, np.concatenate([part.basis, other.basis[1:]]), np.concatenate([part.root, other.root[1:]])
    )
    # The wave of every arm bone about its mean pose
    period = 2.0 * (step[1] - step[0])
    times = np.arange(arm_swing[0] * RATE, arm_swing[1] * RATE) / RATE
    waves = [
        np.stack([np.ones_like(phase), np.cos(phase), np.sin(phase)], axis=1)
        for phase in (2.0 * np.pi * (times - step[0]) / period, np.linspace(0.0, 2.0 * np.pi, len(cycle)))
    ]
    captured = clip.sampled(times * RATE)
    for i in _bones_under(rig, "DEF-shoulder"):
        mean = mr.orthonormalized(captured.basis[:, i].mean(axis=0))
        vectors = mr.rotation_vectors(mean.T @ captured.basis[:, i])
        vectors = waves[1] @ np.linalg.lstsq(waves[0], vectors, rcond=None)[0]
        angles = np.linalg.norm(vectors, axis=-1)
        cycle.basis[:, i] = mean @ mr.axis_rotation(mr.normalized(vectors), angles)
    return cycle


# Keeps a foot still on the ground (moving back at the player's speed, the travel being taken out) while it
# carries the player (`contacts`), flat during `flat` (all the time without it), and off the ground otherwise.
# `stride` is the travel (m) of a cycle. Returns the frame of the left foot's touchdown.
def _plant_feet(cycle, stride, contacts, flat=None):
    period = len(cycle) - 1
    flat = flat or contacts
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


# Carries the hips as high as the standing leg puts them with its knee bent by `knees` (keys over the cycle of a leg,
# see gait_curves.py): put on the ground a capture bends the knees too much, and the player would creep along.
def _ride_on_legs(cycle, contacts, knees):
    period = len(cycle) - 1
    share = np.arange(period + 1) / period
    keys = np.array(knees)
    phases = np.concatenate([keys[:, 0] - 1.0, keys[:, 0], keys[:, 0] + 1.0])
    bends = np.tile(keys[:, 1], 3)
    lift, load = np.zeros(period + 1), np.zeros(period + 1)
    ankles = {}
    for side, leg in FEET.items():
        start, end = contacts[side]
        phase = (share - start) % 1.0
        carried = end - start
        weight = mr.smoothstep(phase / 0.12) * mr.smoothstep((carried - phase) / 0.12)
        hip, knee, ankle = (cycle.position(name) for name in leg)
        # Only the foot on the ground stays; the other one goes along with the hips.
        swinging = mr.smoothstep((phase - carried) / 0.12) * mr.smoothstep((1.0 - phase) / 0.12)
        ankles[side] = ankle, swinging
        upper, lower = np.linalg.norm(knee[0] - hip[0]), np.linalg.norm(ankle[0] - knee[0])
        bend = np.radians(mr.curve(phases, bends, phase))
        length = np.sqrt(upper**2 + lower**2 + 2.0 * upper * lower * np.cos(bend))
        aside = np.linalg.norm((ankle - hip)[:, :2], axis=1)
        height = ankle[:, 2] + np.sqrt(np.maximum(length**2 - aside**2, 0.0))
        lift += weight * (height - hip[:, 2])
        load += weight
    lift = np.tile((lift / np.maximum(load, 1e-3))[:-1], 3)
    lift = mr.smoothed(lift, 0.04 * period)[period : 2 * period + 1]
    cycle.move_root(lift[:, None] * [0.0, 0.0, 1.0])
    for side, leg in FEET.items():
        ankle, swinging = ankles[side]
        cycle.reach(leg, ankle + (lift * swinging)[:, None] * [0.0, 0.0, 1.0])
    print("  hips raised by %.3f to %.3f m" % (lift.min(), lift.max()))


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


# The cycle beginning at `frame`, forward (`step` 1) or in reverse (-1).
def _starting_at(cycle, frame, step=1):
    period = len(cycle) - 1
    return cycle.sampled((np.arange(period + 1) * step + frame) % period)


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


if __name__ == "__main__":
    main()
