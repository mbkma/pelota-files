# Walking and running straight ahead or back, from the strides of people in a motion capture studio (the CMU database,
# optical markers). Several strides of a motion are averaged, and with them their mirror images half a cycle later: what
# is left is how the person really moves, without the limp, the drift and the noise a single stride repeats for ever.
#
# The people hold themselves differently, so the posture is set: how far the trunk leans and the feet are apart on average;
# the movement around it stays. The feet are then planted: where the sole is on the ground is measured on the retargeted
# foot, the foot is brought to lie flat in the middle of its stance, and its little slides and gaps to the ground are taken
# out by the leg. How far a stride goes follows from the feet as well: as far as the standing foot goes back.

import numpy as np

import motion_rig as mr

FEET = {"L": mr.LEFT_LEG, "R": mr.RIGHT_LEG}
# How far (m) the heel stands behind the ankle, and the tip of the shoe ahead of the ball of the foot
HEEL_BEHIND = 0.045
TIP_AHEAD = 0.07
# A point of the sole is on the ground lower than this (m) over its lowest, and slower than this share of the travel
CONTACT_HEIGHT = 0.035
CONTACT_SLIDE = 0.4
# How far (degrees) the toes bend up under a lifting heel
TOE_BEND = 45.0
# How far (degrees) the feet point outward, and the share of the captured turning and rolling of the foot that is taken out:
# the markers on a shoe do not tell well how it is turned, and the sole has to come down flat
TOE_OUT = 6.0
FOOT_SQUARING = 0.9
# Bones the lean of the trunk is spread over, and the head's share the neck takes over to keep it level
TRUNK = ("DEF-spine.001", "DEF-spine.002", "DEF-spine.003")
NECK, HEAD = "DEF-spine.005", "DEF-spine.006"
ARMS = ("DEF-upper_arm.L", "DEF-forearm.L", "DEF-hand.L", "DEF-upper_arm.R", "DEF-forearm.R", "DEF-hand.R")
# Smoothing of the corrections of the feet (share of the cycle)
CORRECTION_SMOOTHING = 0.02


# The cycle, in place, of the `strides` (start and end in frames, from one step of the left foot to its next) of `clip`,
# traveling ahead or, with `backward`, back, with `frames` frames, the last one the same as the first. It begins at the left
# foot's touchdown. `lean` is how far (degrees) the trunk leans ahead, `look_down` the head, `apart` how far (m) the
# ankles are from the middle while they carry the player, and `arms_out` how far (degrees) the arms are held off the body
# more than captured. Returns the cycle with its cycle time (frames) and stride (m).
# Further: `neck` is how far (degrees) the neck leans ahead, `arms_hang` whether the arms keep hanging as captured however
# the trunk is straightened, `arm_swing` how many times farther than captured they swing, `elbows` how far (degrees) the
# elbows are straightened, and `taller` how much (m) higher the hips are carried, which straightens the legs.
# `contact_height` is the height (m) a foot is on the ground below: a walk rolls over the tip of the shoe, which dips lower than
# the standing sole.
def build(
    clip, strides, frames, backward=False, lean=5.0, look_down=0.0, apart=0.06, arms_out=0.0, neck=None,
    arms_hang=False, arm_swing=1.0, elbows=0.0, taller=0.0,
    contact_height=CONTACT_HEIGHT,
):  # fmt: skip
    wanted = np.array([0.0, 1.0 if backward else -1.0, 0.0])
    share = np.linspace(0.0, 1.0, frames)
    cycles, lengths, times = [], [], []
    for first, last in strides:
        ends = clip.sampled([first, last]).position(mr.ROOT)
        travel = (ends[1] - ends[0])[:2]
        turned = clip.copy()
        turned.turn_around(np.arctan2(wanted[1], wanted[0]) - np.arctan2(travel[1], travel[0]))
        cycle = turned.sampled(first + share * (last - first))
        positions, rotations = cycle.position(mr.ROOT), cycle.rotation(mr.ROOT)
        positions = positions - (positions[-1] - positions[0]) * share[:, None]
        positions[:, :2] += clip.rig.rest[clip.rig.index[mr.ROOT]][:2, 3] - positions[:-1, :2].mean(axis=0)
        cycle.place_root(positions, rotations)
        cycle.close()
        cycles += [cycle, starting_at(cycle.mirrored(), (frames - 1) // 2)]
        lengths.append(np.linalg.norm(travel))
        times.append(last - first)
    cycle = mr.Clip(
        clip.rig,
        mr.orthonormalized(np.mean([c.basis for c in cycles], axis=0)),
        np.mean([c.root for c in cycles], axis=0),
    )
    cycle.hang_shoulders()
    arms = {name: cycle.rotation(name) for name in ARMS}
    _hold_upright(cycle, lean, look_down, neck)
    if arms_hang:
        for name in ARMS:
            cycle.set_rotation(name, arms[name])
    _swing_arms(cycle, arm_swing, elbows)
    _hold_arms_out(cycle, arms_out)
    _place_apart(cycle, apart)
    contacts, length = _plant_feet(cycle, wanted, np.mean(lengths), taller, contact_height)
    return starting_at(cycle, _touchdown(contacts["L"])), np.mean(times), length


# The cycle beginning at `frame`.
def starting_at(cycle, frame):
    period = len(cycle) - 1
    return cycle.sampled((np.arange(period + 1) + frame) % period)


# Gives the trunk its lean, the neck its own and the head its level (degrees) on average.
def _hold_upright(cycle, lean, look_down, neck):
    rig, side = cycle.rig, np.broadcast_to([-1.0, 0.0, 0.0], (len(cycle), 3))

    def turn(bones, angle):
        for bone in bones:
            cycle.turn(bone, mr.axis_rotation(side, np.full(len(cycle), np.radians(-angle / len(bones)))))

    trunk = cycle.position(NECK) - cycle.position(TRUNK[0])
    rest = rig.rest[rig.index[NECK]][:3, 3] - rig.rest[rig.index[TRUNK[0]]][:3, 3]
    leans = [np.degrees(np.arctan2(-v[..., 1], v[..., 2])) for v in (trunk[:-1], rest)]
    turn(TRUNK, lean - (leans[0].mean() - leans[1]))
    if neck is not None:
        along = (cycle.position(HEAD) - cycle.position(NECK))[:-1]
        turn((NECK,), neck - np.degrees(np.arctan2(-along[:, 1], along[:, 2])).mean())
    # Where the face looks
    ahead = cycle.rotation(HEAD) @ rig.rest[rig.index[HEAD]][:3, :3].T @ np.array([0.0, -1.0, 0.0])
    down = np.degrees(np.arcsin(-ahead[:-1, 2])).mean()
    turn((NECK, HEAD) if neck is None else (HEAD,), look_down - down)


# Lets the arms swing `share` times as far as captured, the elbows straighter by `elbows` (degrees).
def _swing_arms(cycle, share, elbows):
    side = np.broadcast_to([-1.0, 0.0, 0.0], (len(cycle), 3))
    for arm in "LR":
        along = cycle.position("DEF-forearm." + arm) - cycle.position("DEF-upper_arm." + arm)
        ahead = np.arctan2(-along[:, 1], -along[:, 2])
        more = (share - 1.0) * (ahead - ahead[:-1].mean())
        cycle.turn("DEF-upper_arm." + arm, mr.axis_rotation(side, more))
        cycle.turn("DEF-forearm." + arm, mr.axis_rotation(side, np.full(len(cycle), -np.radians(elbows))))


# Lifts the arms sideways off the body by `angle` (degrees).
def _hold_arms_out(cycle, angle):
    ahead = np.broadcast_to([0.0, -1.0, 0.0], (len(cycle), 3))
    for side, sign in (("L", 1.0), ("R", -1.0)):
        turn = mr.axis_rotation(ahead, np.full(len(cycle), np.radians(sign * angle)))
        forearm = cycle.rotation("DEF-forearm." + side)
        cycle.turn("DEF-upper_arm." + side, turn)
        # The forearms keep pointing ahead more than the upper arms go out.
        cycle.set_rotation("DEF-forearm." + side, mr.slerp(forearm, turn @ forearm, 0.4))


# Puts the ankles `apart` (m) from the middle while they carry the player, and the feet straight: pointing a little outward,
# the sole level from side to side.
def _place_apart(cycle, apart):
    up = np.broadcast_to([0.0, 0.0, 1.0], (len(cycle), 3))
    middle = cycle.position(mr.ROOT)[:-1, 0].mean()
    for side, leg in FEET.items():
        sign = 1.0 if side == "L" else -1.0
        ankle = cycle.position(leg[2])
        carrying = ankle[:-1, 2] < np.percentile(ankle[:-1, 2], 40)
        shift = middle + sign * apart - ankle[:-1, 0][carrying].mean()
        cycle.reach(leg, ankle + [shift, 0.0, 0.0])
        rest = cycle.rig.rest[cycle.rig.index[leg[2]]][:3, :3]
        ball = cycle.rig.rest[cycle.rig.index["DEF-toe." + side]][:3, 3]
        along = ball - cycle.rig.rest[cycle.rig.index[leg[2]]][:3, 3]
        _, pitch = _sole(cycle, side)
        turn = np.radians(sign * TOE_OUT) - np.arctan2(along[0], -along[1])
        straight = mr.axis_rotation(up, np.full(len(cycle), turn)) @ rest
        ahead = np.broadcast_to([np.sin(np.radians(sign * TOE_OUT)), -np.cos(np.radians(TOE_OUT)), 0.0], ankle.shape)
        straight = mr.axis_rotation(np.cross(ahead, up), pitch) @ straight
        cycle.set_rotation(leg[2], mr.slerp(cycle.rotation(leg[2]), straight, FOOT_SQUARING))
    cycle.align_knees()


# First frame of the (one) time a foot is on the ground.
def _touchdown(contact):
    started = contact[:-1] & ~np.roll(contact[:-1], 1)
    return int(np.flatnonzero(started)[0])


# Heel, ball and tip of the sole (frames x 3 x 3) of a foot, and how far its toes point up (rad).
def _sole(cycle, side):
    rig, foot, toe = cycle.rig, "DEF-foot." + side, "DEF-toe." + side
    ankle, ball = (rig.rest[rig.index[name]][:3, 3] for name in (foot, toe))
    ahead = mr.normalized((ball - ankle) * [1.0, 1.0, 0.0])
    points = np.array([ankle - ahead * HEEL_BEHIND, ball, ball + ahead * TIP_AHEAD]) * [1.0, 1.0, 0.0]
    turn = cycle.rotation(foot) @ rig.rest[rig.index[foot]][:3, :3].T
    placed = cycle.position(foot)[:, None] + (turn[:, None] @ (points - ankle)[None, :, :, None])[..., 0]
    along = placed[:, 1] - placed[:, 0]
    return placed, np.arctan2(along[:, 2], np.linalg.norm(along[:, :2], axis=1))


# Turns a foot toes up by `angles` (rad); its toes turn along.
def _pitch_foot(cycle, side, angles):
    points, _ = _sole(cycle, side)
    axis = mr.normalized(np.cross(points[:, 1] - points[:, 0], [0.0, 0.0, 1.0]))
    cycle.turn("DEF-foot." + side, mr.axis_rotation(axis, np.broadcast_to(angles, (len(cycle),))))


# Which frames a foot is on the ground in, and the speed (m a frame) its lowest point slides over it with.
def _contact(points, stride, contact_height=CONTACT_HEIGHT):
    period = len(points) - 1
    slide = (np.roll(points[:-1], -1, axis=0) - np.roll(points[:-1], 1, axis=0)) / 2.0
    slide = np.concatenate([slide, slide[:1]]) + stride / period
    height = points[..., 2] - points[..., 2].min()
    slow = np.linalg.norm(slide[..., :2], axis=2) < CONTACT_SLIDE * np.linalg.norm(stride) / period
    contact = ((height < contact_height) & slow).any(axis=1)
    # One stance: the longest run of frames, small gaps closed
    ring = np.concatenate([contact[:-1]] * 3)
    for gap in range(1, 5):
        ring = ring | (np.roll(ring, gap) & np.roll(ring, -gap))
    edges = np.flatnonzero(np.diff(ring.astype(int)))
    spans = [(a + 1, b + 1) for a, b in zip(edges, edges[1:]) if ring[a + 1]]
    start, end = max(spans, key=lambda span: span[1] - span[0])
    contact = np.zeros(period + 1, dtype=bool)
    contact[np.arange(start, end) % period] = True
    contact[-1] = contact[0]
    lowest = np.argmin(points[..., 2], axis=1)
    return contact, slide[np.arange(period + 1), lowest]


def _around(values, sigma):
    period = len(values) - 1
    return mr.smoothed(np.concatenate([values[:-1]] * 3), sigma)[period : 2 * period + 1]


# Plants the feet of a cycle traveling in the direction `wanted`, about `length` (m) far. Returns when each foot is on the
# ground, and how far the cycle travels.
def _plant_feet(cycle, wanted, length, taller=0.0, contact_height=CONTACT_HEIGHT):
    period = len(cycle) - 1
    contacts = {}
    for _ in range(6):
        slides = []
        for side in FEET:
            contact, slide = _contact(_sole(cycle, side)[0], wanted * length, contact_height)
            slides.append((slide[contact] @ wanted).mean() * period)
        length -= np.mean(slides)
    stride = wanted * length
    for side in FEET:
        points, pitch = _sole(cycle, side)
        contact, _ = _contact(points, stride, contact_height)
        order = (np.arange(period) + _touchdown(contact)) % period
        stance = order[: contact[:-1].sum()]
        middle = stance[len(stance) * 3 // 10 : len(stance) * 6 // 10 + 1]
        _pitch_foot(cycle, side, -np.median(pitch[middle]))
        contacts[side] = contact
    lows = {side: _sole(cycle, side)[0][:, :2, 2].min(axis=1) for side in FEET}
    ground = np.concatenate([lows[side][contacts[side]] for side in FEET]).mean()
    cycle.move_root(np.array([0.0, 0.0, taller - ground]))
    for side, leg in FEET.items():
        points, _ = _sole(cycle, side)
        contact, slide = _contact(points, stride, contact_height)
        contacts[side] = contact
        start, count = _touchdown(contact), contact[:-1].sum()
        order = (np.arange(period) + start) % period
        offset = np.zeros((period, 3))
        slid = np.cumsum(slide[order[:count]], axis=0)
        offset[:count] = slid.mean(axis=0) - slid
        low = points[order, :2, 2].min(axis=1)
        offset[:, 2] = np.where(np.arange(period) < count, -low, 0.0)
        # In the air what the foot was off by passes over to where it lands.
        share = mr.smoothstep((np.arange(period) - count + 1.0) / (period - count + 1.0))[count:, None]
        offset[count:] = offset[count - 1] * (1.0 - share) + offset[0] * share
        offset[count:, 2] = np.maximum(offset[count:, 2], -low[count:] + 0.004)
        placed = np.empty((period + 1, 3))
        placed[order] = offset
        placed[-1] = placed[0]
        print(
            "  foot %s: on the ground %.2f of the cycle, moved by up to %.1f cm along and %.1f cm up"
            % (side, count / period, 100 * np.abs(placed[:, :2]).max(), 100 * np.abs(placed[:, 2]).max())
        )
        cycle.reach(leg, cycle.position(leg[2]) + _around(placed, CORRECTION_SMOOTHING * period))
        _bend_toes(cycle, side, contact)
    return contacts, length


# The toes stay flat on the ground while the heel comes up, and straighten in the air.
def _bend_toes(cycle, side, contact):
    points, pitch = _sole(cycle, side)
    period = len(cycle) - 1
    down = _around(contact.astype(float), 0.03 * period)
    toe = "DEF-toe." + side
    cycle.basis[:, cycle.rig.index[toe]] = np.eye(3)
    axis = mr.normalized(np.cross(points[:, 1] - points[:, 0], [0.0, 0.0, 1.0]))
    cycle.turn(toe, mr.axis_rotation(axis, np.clip(-pitch, 0.0, np.radians(TOE_BEND)) * down))
