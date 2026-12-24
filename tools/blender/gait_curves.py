# Walking and running straight ahead, made from the joint angles measured in gait laboratories (the textbook
# curves of D. Winter for walking and T. Novacheck for running) rather than from a capture: a few captured steps
# always carry a limp, a lean and noise, which show at once in a cycle that repeats.
#
# A gait is described by keys over the cycle of a leg, which begins with its touchdown; the other leg is half a
# cycle later, so left and right are the same. The feet stand still on the ground while they carry the player: they
# roll from the heel over the flat foot to the ball, and the hips ride on them.

import numpy as np

import motion_rig as mr

SIDES = {"L": (mr.LEFT_LEG, 1.0, 0.0), "R": (mr.RIGHT_LEG, -1.0, 0.5)}
TRUNK = ("DEF-spine.001", "DEF-spine.002", "DEF-spine.003", "DEF-spine.004")
NECK, HEAD = "DEF-spine.005", "DEF-spine.006"
# How far (m) the heel stands behind the ankle
HEEL_BEHIND = 0.045
# Least height (m) of a swinging foot over the ground, reached within CLEARANCE_TIME (share of the cycle)
CLEARANCE = 0.022
CLEARANCE_TIME = 0.08
# How far (degrees) the toes bend up under a lifting heel
TOE_BEND = 45.0
GRAVITY = 9.8

# Keys as (share of the cycle, degrees): the thigh ahead of the vertical, the knee's bend, the foot with its toes up
WALK_LEG = {
    "thigh": ((0.0, 24), (0.1, 20), (0.2, 11), (0.3, 1), (0.4, -9), (0.5, -17), (0.57, -15), (0.62, -8), (0.7, 8),
              (0.8, 22), (0.87, 26), (0.95, 25)),
    "knee": ((0.0, 5), (0.07, 12), (0.14, 17), (0.25, 11), (0.4, 6), (0.5, 12), (0.62, 38), (0.72, 60), (0.8, 50),
             (0.9, 18), (0.97, 5)),
    "foot": ((0.0, 20), (0.08, 3), (0.12, 0), (0.35, 0), (0.42, -6), (0.5, -20), (0.6, -52), (0.65, -60),
             (0.73, -45), (0.82, -10), (0.9, 12), (0.96, 19)),
}  # fmt: skip
RUN_LEG = {
    "thigh": ((0.0, 30), (0.1, 22), (0.2, 6), (0.3, -12), (0.38, -21), (0.45, -19), (0.55, 0), (0.65, 26),
              (0.75, 44), (0.82, 47), (0.91, 40)),
    "knee": ((0.0, 20), (0.08, 33), (0.16, 42), (0.26, 31), (0.37, 18), (0.45, 45), (0.54, 86), (0.62, 100),
             (0.71, 90), (0.81, 54), (0.91, 20)),
    "foot": ((0.0, 7), (0.05, 1), (0.1, 0), (0.18, 0), (0.26, -14), (0.37, -50), (0.45, -74), (0.54, -92),
             (0.62, -92), (0.72, -58), (0.82, -14), (0.92, 8)),
}  # fmt: skip
# A jog: the feet are longer on the ground and the heels do not come up as high
JOG_LEG = {
    "thigh": ((0.0, 26), (0.1, 21), (0.21, 8), (0.32, -8), (0.42, -18), (0.5, -14), (0.59, 4), (0.69, 22),
              (0.78, 34), (0.86, 35), (0.94, 30)),
    "knee": ((0.0, 17), (0.08, 28), (0.18, 36), (0.3, 26), (0.42, 20), (0.5, 46), (0.58, 72), (0.65, 80),
             (0.74, 68), (0.84, 38), (0.93, 17)),
    "foot": ((0.0, 9), (0.06, 1), (0.11, 0), (0.22, 0), (0.31, -14), (0.42, -46), (0.5, -66), (0.58, -76),
             (0.66, -70), (0.75, -42), (0.85, -6), (0.94, 10)),
}  # fmt: skip


# What a gait is made of. `duty` is the share of the cycle a foot is on the ground, `crouch` (degrees) bends the
# knees more, `track` (m) is the distance of the feet from the middle. The hips turn (`yaw`), drop to the free side
# (`roll`, degrees) and sway over the standing foot (`sway`, m); the trunk leans ahead (`lean`), the shoulders turn
# against the hips (`shoulders`). `arms`: how far the upper arms hang ahead on average, how far they swing, how far
# they are off the body, the bend of the elbows and how far the forearms point inward (degrees).
class Gait:
    def __init__(self, leg, duty, speed, cycle_time, track, yaw, roll, sway, lean, shoulders, arms, crouch=0.0):
        self.leg, self.duty, self.speed, self.cycle_time = leg, duty, speed, cycle_time
        self.track, self.yaw, self.roll, self.sway = track, yaw, roll, sway
        self.lean, self.shoulders, self.arms, self.crouch = lean, shoulders, arms, crouch


WALK = Gait(WALK_LEG, 0.62, 1.45, 1.0, 0.075, 5.0, 3.0, 0.018, 4.0, 6.0, (2.0, 17.0, 9.0, 22.0, 8.0))
JOG = Gait(JOG_LEG, 0.43, 2.6, 0.74, 0.065, 6.0, 3.0, 0.010, 9.0, 8.0, (-2.0, 20.0, 14.0, 78.0, 22.0))
RUN = Gait(RUN_LEG, 0.36, 4.4, 0.64, 0.05, 8.0, 3.5, 0.008, 12.0, 11.0, (-4.0, 28.0, 15.0, 84.0, 22.0))
BACKPEDAL = Gait(WALK_LEG, 0.62, 1.45, 0.9, 0.09, 3.0, 2.0, 0.012, 14.0, 2.0, (2.0, 8.0, 9.0, 22.0, 8.0), 16.0)
FAST_BACKPEDAL = Gait(JOG_LEG, 0.5, 2.6, 0.62, 0.09, 4.0, 2.0, 0.008, 15.0, 2.0, (2.0, 8.0, 9.0, 22.0, 8.0), 12.0)


# Values at `phases` of the smooth periodic curve (a cubic spline) through `keys`.
def periodic(keys, phases):
    x, y = (np.array(values, dtype=float) for values in zip(*keys))
    count = len(x)
    h = np.diff(np.append(x, x[0] + 1.0))
    slope = np.diff(np.append(y, y[0])) / h
    system, right = np.zeros((count, count)), np.zeros(count)
    for i in range(count):
        system[i, i - 1] += h[i - 1]
        system[i, i] += 2.0 * (h[i - 1] + h[i])
        system[i, (i + 1) % count] += h[i]
        right[i] = 6.0 * (slope[i] - slope[i - 1])
    m = np.linalg.solve(system, right)
    phases = (np.asarray(phases, dtype=float) - x[0]) % 1.0 + x[0]
    i = np.clip(np.searchsorted(x, phases, side="right") - 1, 0, count - 1)
    t, following = phases - x[i], (i + 1) % count
    return (
        y[i]
        + t * (slope[i] - h[i] * (2.0 * m[i] + m[following]) / 6.0)
        + t**2 * m[i] / 2.0
        + t**3 * (m[following] - m[i]) / (6.0 * h[i])
    )


def _about_x(angles):
    return mr.axis_rotation(np.broadcast_to([1.0, 0.0, 0.0], (len(angles), 3)), angles)


def _about(axis, degrees):
    return mr.axis_rotation(np.broadcast_to(np.asarray(axis, dtype=float), (len(degrees), 3)), np.radians(degrees))


# Smooths a closed cycle (its last frame is its first).
def _smoothed_cycle(values, sigma):
    period = len(values) - 1
    return mr.smoothed(np.concatenate([values[:-1]] * 3), sigma)[period : 2 * period + 1]


# The cycle of `gait` with `frames` frames, the last one the same as the first, beginning with the left foot's
# touchdown. The hands hold what they hold in `pose` (a clip of one frame).
def build(rig, gait, frames, pose):
    phase = np.linspace(0.0, 1.0, frames)
    cycle = mr.Clip(rig, np.repeat(np.eye(3)[None, None], frames, 0).repeat(len(rig.names), 1), np.zeros((frames, 3)))
    for i, name in enumerate(rig.names):
        parent = i
        while parent != -1 and not rig.names[parent].startswith("DEF-shoulder"):
            parent = rig.parents[parent]
        if parent != -1:
            cycle.basis[:, i] = pose.basis[0, i]
    wave = np.cos(2.0 * np.pi * phase)
    _set_trunk(rig, cycle, gait, wave)
    legs = {side: _leg_angles(rig, gait, (phase - shift) % 1.0, leg) for side, (leg, _, shift) in SIDES.items()}
    feet = {side: _foot_path(rig, gait, (phase - SIDES[side][2]) % 1.0, side, legs[side]) for side in SIDES}
    _place_hips(rig, cycle, gait, phase, feet)
    for side, (leg, sign, _) in SIDES.items():
        thigh, knee, foot, toes = legs[side]
        for bone, angle in ((leg[0], thigh), (leg[1], thigh - knee)):
            cycle.set_rotation(bone, _about_x(-(angle - _rest_angle(rig, bone))) @ _rest(rig, bone))
        for bone in (leg[0] + ".001", leg[1] + ".001"):
            cycle.basis[:, rig.index[bone]] = np.eye(3)
        cycle.reach(leg, feet[side]["ankle"])
        cycle.align_knees(1.0, 3.0, np.broadcast_to([0.0, -1.0, 0.0], (frames, 3)))
        cycle.reach(leg, feet[side]["ankle"])
        cycle.set_rotation(leg[2], _about_x(-foot) @ _rest(rig, leg[2]))
        cycle.set_rotation(leg[2].replace("foot", "toe"), _about_x(-toes) @ _rest(rig, leg[2].replace("foot", "toe")))
    _swing_arms(cycle, gait, wave)
    return cycle


def _rest(rig, bone):
    return rig.rest[rig.index[bone]][:3, :3]


# Angle (rad) a leg bone of the rest pose is ahead of the vertical.
def _rest_angle(rig, bone):
    along = _rest(rig, bone)[:, 1]
    return np.arctan2(-along[1], -along[2])


def _set_trunk(rig, cycle, gait, wave):
    count = len(wave)
    middle = np.sin(np.linspace(0.0, 2.0 * np.pi, count))
    sideways, up, ahead = [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]
    # At the left touchdown the left hip is ahead; standing on the left foot the right hip hangs lower.
    hips = _about(up, -gait.yaw * wave) @ _about(sideways, -gait.roll * middle)
    hips = hips @ _about(ahead, np.full(count, gait.lean * 0.4)) @ _rest(rig, mr.ROOT)
    cycle.place_root(np.broadcast_to(rig.rest[rig.index[mr.ROOT]][:3, 3], (count, 3)), hips)
    for k, bone in enumerate(TRUNK):
        share = (k + 1) / len(TRUNK)
        yaw = (-gait.yaw * (1.0 - share) + gait.shoulders * share) * wave
        roll = -gait.roll * middle * (1.0 - share) * 0.6
        lean = np.full(count, gait.lean * (0.4 + 0.6 * share))
        cycle.set_rotation(bone, _about(up, yaw) @ _about(sideways, roll) @ _about(ahead, lean) @ _rest(rig, bone))
    # The head looks ahead, quiet.
    for bone, share in ((NECK, 0.5), (HEAD, 0.0)):
        yaw, lean = gait.shoulders * share * 0.5 * wave, np.full(count, gait.lean * share)
        cycle.set_rotation(bone, _about(up, yaw) @ _about(ahead, lean) @ _rest(rig, bone))


# Angles (rad) of thigh, knee, foot and toes over the `phase` of a leg. The thigh swings as far as the stride takes.
def _leg_angles(rig, gait, phase, leg):
    thigh, knee, foot = (periodic(gait.leg[name], phase) for name in ("thigh", "knee", "foot"))
    knee, thigh = knee + gait.crouch * (1.0 - knee / 130.0), thigh + gait.crouch * 0.5
    dense = np.linspace(0.05, gait.duty - 0.04, 40)
    joints = [rig.rest[rig.index[name]][:3, 3] for name in leg]
    lengths = [np.linalg.norm(b - a) for a, b in zip(joints, joints[1:])]
    whole = periodic(gait.leg["thigh"], np.linspace(0.0, 1.0, 200))
    middle = whole.mean()

    def travel(scale):
        t = np.radians(middle + (periodic(gait.leg["thigh"], dense) - middle) * scale + gait.crouch * 0.5)
        k = periodic(gait.leg["knee"], dense)
        k = np.radians(k + gait.crouch * (1.0 - k / 130.0))
        f = np.radians(periodic(gait.leg["foot"], dense))
        ahead = np.sin(t) * lengths[0] + np.sin(t - k) * lengths[1]
        # Over the ball of the foot
        ahead += 0.14 * np.cos(f) - 0.07 * np.sin(np.minimum(f, 0.0))
        return ahead[0] - ahead[-1]

    wanted = gait.speed * gait.cycle_time * (dense[-1] - dense[0])
    low, high = 0.3, 2.0
    for _ in range(40):
        scale = (low + high) / 2.0
        low, high = (scale, high) if travel(scale) < wanted else (low, scale)
    print("  thigh swings %.2f times the measured one" % scale)
    thigh = middle + gait.crouch * 0.5 + (thigh - gait.crouch * 0.5 - middle) * scale
    # The toes stay flat while the heel comes up, and straighten in the air.
    bent = mr.smoothstep((phase - gait.duty) / 0.12)
    bending = np.maximum(np.minimum(foot, 0.0), -TOE_BEND)
    toes = foot - bending * (1.0 - bent)
    return tuple(np.radians(values) for values in (thigh, knee, foot, toes))


# Where the ankle of a foot is over the ground, relative to the hips' middle: `ankle` (m; z over the ground, only
# certain while `carries`), and `below`, how far the ankle is below the hip by the leg's angles.
def _foot_path(rig, gait, phase, side, angles):
    leg, sign, _ = SIDES[side]
    hip, knee, ankle = (rig.rest[rig.index[name]][:3, 3] for name in leg)
    ball = rig.rest[rig.index[leg[2].replace("foot", "toe")]][:3, 3]
    thigh_length, shin_length = np.linalg.norm(knee - hip), np.linalg.norm(ankle - knee)
    thigh, bend, foot, _ = angles
    shin = thigh - bend
    # y points backward
    behind = -(np.sin(thigh) * thigh_length + np.sin(shin) * shin_length)
    below = np.cos(thigh) * thigh_length + np.cos(shin) * shin_length
    turn = _about_x(-foot)
    heel_to_ankle = np.array([0.0, -HEEL_BEHIND, ankle[2]])
    ball_to_ankle = np.array([0.0, ankle[1] - ball[1], ankle[2] - ball[2]])
    heel = np.array([0.0, HEEL_BEHIND, 0.0])
    # The ankle over a foot standing where its ankle would be at 0: rolling over the heel, then over the ball
    rolling = np.where(
        (foot > 0.0)[:, None],
        heel + turn @ heel_to_ankle,
        np.array([0.0, ball[1] - ankle[1], ball[2]]) + turn @ ball_to_ankle,
    )
    carries = (phase < gait.duty) | (phase > 1.0 - 1e-6)
    stands_at = gait.speed * gait.cycle_time * np.where(phase > 1.0 - 1e-6, 0.0, phase)
    planted = rolling + np.stack([np.zeros(len(phase)), stands_at, np.zeros(len(phase))], axis=1)
    planted[:, 1] += (behind - planted[:, 1])[carries].mean()
    return {
        "planted": planted, "carries": carries, "phase": phase, "behind": behind, "below": below, "foot": foot,
        "rolling": rolling, "x": sign * gait.track, "ankle": None,
    }  # fmt: skip


# Puts the hips over the feet that carry them, and the swinging feet on their way.
def _place_hips(rig, cycle, gait, phase, feet):
    count, period = len(phase), len(phase) - 1
    rest_root = rig.rest[rig.index[mr.ROOT]][:3, 3]
    hip_height = rig.rest[rig.index["DEF-thigh.L"]][2, 3]
    total, weights = np.zeros(count), np.zeros(count)
    for foot in feet.values():
        weight = np.where(foot["carries"], np.sin(np.pi * np.clip(foot["phase"] % 1.0 / gait.duty, 0.02, 0.98)), 0.0)
        total += weight * (foot["planted"][:, 2] + foot["below"])
        weights += weight
    height = np.where(weights > 0.0, total / np.maximum(weights, 1e-6), np.nan)
    known = np.flatnonzero(~np.isnan(height[:-1]))
    extended = np.concatenate([known - period, known, known + period])
    height = np.interp(np.arange(count), extended, np.tile(height[known], 3))
    # In the air the hips fly.
    flight = max(0.5 - gait.duty, 0.0) * gait.cycle_time
    since = (phase % 0.5 - gait.duty) * gait.cycle_time
    height += np.where((since > 0.0) & (flight > 0.0), GRAVITY / 2.0 * since * (flight - since), 0.0)
    height = _smoothed_cycle(height, 2.5)
    root = np.zeros((count, 3))
    root[:, 0] = gait.sway * np.sin(2.0 * np.pi * phase)
    root[:, 1] = rest_root[1]
    root[:, 2] = height + rest_root[2] - hip_height
    cycle.place_root(root, cycle.rotation(mr.ROOT))
    print("  hips %.3f to %.3f m over the ground (standing %.3f)" % (height.min(), height.max(), hip_height))
    hip_y = rig.rest[rig.index["DEF-thigh.L"]][1, 3]
    for foot in feet.values():
        free = np.stack([np.zeros(count), foot["behind"], height - foot["below"]], axis=1)
        offset = foot["planted"] - free
        ankle = np.where(foot["carries"][:, None], foot["planted"], 0.0)
        at = foot["phase"] % 1.0
        swinging = ~foot["carries"]
        # What the leg's angles miss the ground by passes over from the lift-off to the next touchdown.
        carrying = np.flatnonzero(foot["carries"][:-1])
        order = carrying[np.argsort(at[carrying])]
        share = mr.smoothstep((at - gait.duty) / (1.0 - gait.duty))[:, None]
        swing = free + offset[order[-1]] * (1.0 - share) + offset[order[0]] * share
        sole = swing[:, 2] - foot["rolling"][:, 2]
        least = CLEARANCE * np.minimum(np.minimum(at - gait.duty, 1.0 - at) / CLEARANCE_TIME, 1.0)
        swing[:, 2] += np.maximum(least - sole, 0.0)
        ankle = np.where(swinging[:, None], swing, ankle)
        smooth = _smoothed_cycle(ankle, 1.2)
        blend = mr.smoothstep(np.minimum(at - gait.duty, 1.0 - at) / 0.05)[:, None]
        ankle = np.where(swinging[:, None], ankle + (smooth - ankle) * blend, ankle)
        ankle[:, 0] = foot["x"]
        ankle[:, 1] += hip_y
        ankle[-1] = ankle[0]
        foot["ankle"] = ankle


def _swing_arms(cycle, gait, wave):
    hang, swing, off_body, elbow, inward = gait.arms
    for side, (_, sign, _) in SIDES.items():
        # Against the leg of the same side: at the left touchdown the left arm is back.
        ahead = -sign * wave
        flex = np.radians(hang + swing * ahead)
        bend = np.radians(elbow * (1.0 + 0.18 * ahead))
        limb = mr.LEFT_ARM if side == "L" else mr.RIGHT_ARM
        for bone, end, angle, out in (
            (limb[0], limb[1], flex, np.radians(off_body)),
            (limb[1], limb[2], flex + bend, -np.radians(inward)),
        ):
            level = np.cos(out)
            wanted = np.stack(
                [np.full(len(angle), sign * np.sin(out)), -np.sin(angle) * level, -np.cos(angle) * level], axis=1
            )
            cycle.turn(bone, mr.rotation_between(cycle.position(end) - cycle.position(bone), wanted))
