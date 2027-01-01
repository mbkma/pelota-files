# Builds what the player does between the points as actions (NLA tracks) of the game rig, from motion captured from
# video (gvhmr_to_npz.py) and from the CMU motion capture database (bvh_to_npz.py): the reactions to a point, and what
# happens after the match and at the changeover.
#
# Usage (from the project root):
#   blender -b --factory-startup player/player_djokovic.blend \
#       --python tools/blender/build_reaction_animations.py -- [--save] [name ...]
#
#   name     builds only the listed animations (REACTIONS, SEATED, POSED, MIRRORED)
#   --save   saves the .blend; without it the file is left untouched (dry run)
#
# Then export them (export_player_assets.py).
#
# Most of them take only the trunk, the head and the arms from the capture: the player stands on the legs of the idle,
# or walks on under them (see PlayerAnimator.play_gesture in the game). The trunk keeps the direction and the lean it has
# in the capture, seen from where the hips face on average.

import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_footwork_animations as footwork  # noqa: E402
import build_player_animations as strokes  # noqa: E402
import motion_rig as mr  # noqa: E402

RATE = footwork.RATE
# Seconds over which the direction of the hips is averaged
HEADING_TIME = 0.5
LEG_ROOTS = ("DEF-thigh", "DEF-pelvis")
# How far (m) a foot is lifted in a step out of the ready stance
STEP_LIFT = 0.05
# How far (degrees) the joints of a clenched hand bend more than those of the hand holding the racket
FIST_CURL = 22.0
# Height (m) of the shoulders
SHOULDER_HEIGHT = 1.45
# The reactions: motion file, the part of it (s), and whether it is mirrored (a racket in the left hand).
#   path       instead of the span, keys (s, s of the capture) of which moment is shown when: back and forth
#   smooth     more smoothing (frames)
#   head_up    raises the head (degrees)
#   racket     direction the racket points in (game space), and the share of the forearm's swing it follows
#   fist       hands that are clenched
#   hands      keys (s, x, y, z, share) of where the wrist of a hand is (game space, from the ground below the player's
#              middle), by `share` of the way from where the capture has it
#   palms      keys (s, direction of the fingers, direction the back of the hand looks in, share) of a hand
#   sway       a hand waving: side, how far the forearm swings (degrees), seconds there and back, from when to when
#   apart      how far (m) the wrists are from each other, holding something between them
#   higher     how much higher (m) the wrists get, the more the higher they are
#   chest      turns the trunk (degrees: lean back, turn to the left)
#   own_legs   the player stands on the legs of the capture, the feet where the idle has them
#   sinks_in   seconds the player takes to get into it from standing at ease
#   steps      the player stands in the ready stance at first and steps out of it: which foot goes to where it is standing
#              at ease from when to when (s)
#   rises      from when to when (s) it straightens its legs meanwhile
REACTIONS = {
    # De Minaur walking off with the fist up
    "fist_pump": {
        "file": "deminaur_pump_1.npz",
        "span": (0.10, 2.45),
        "mirror": True,
        "head_up": 18.0,
        "chest": (8.0, 0.0),
        "racket": ((0.15, -0.75, -0.65), 0.6),
        "fist": ("L",),
    },
    # Standing dejected, slowly shaking the head (100STYLE, Depressed_ID)
    "hang_head": {
        "file": "style_depressed.npz",
        "span": (0.40, 4.20),
        "own_legs": True,
        "sinks_in": 1.0,
        "head_up": 20.0,
        "chest": (11.0, 0.0),
        "racket": ((0.12, -0.80, -0.60), 0.7),
    },
    # Alcaraz aced by Perricard: up out of the return stance as the ball is past, the racket down, and off to the other side
    "beaten_standing": {
        "file": "aced_60_1.npz",
        "span": (0.55, 2.85),
        "chest": (10.0, 0.0),
        "racket": ((0.15, -0.80, -0.55), 0.6),
        "steps": (("R", 0.05, 0.40), ("L", 0.45, 0.80)),
        "rises": (0.0, 0.65),
    },
    # Rublev too late for a winner: the arms swing out as he slows down, then he lets them and the head drop
    "beaten_running": {
        "file": "beaten_run_60_1.npz",
        "span": (0.60, 2.70),
        "chest": (10.0, 0.0),
        "racket": ((0.15, -0.80, -0.55), 0.6),
    },
    # Coric waving into the stands, the arm swaying a few times
    "wave": {
        "file": "coric_wave_1.npz",
        "path": ((0.0, 0.40), (1.1, 1.55), (1.6, 1.08), (2.1, 1.55), (2.6, 1.08), (3.1, 1.55), (3.9, 2.15)),
        "mirror": True,
        "smooth": 2.0,
        "sway": ("L", 15.0, 0.72, 0.7, 3.4),
        "head_up": 14.0,
        "racket": ((0.15, -0.80, -0.60), 0.6),
    },
    # Coric with the cup of a tournament: looks at it, lifts it over the head and shows it around
    "lift_trophy": {
        "file": "coric_trophy_1.npz",
        "path": (
            (0.0, 0.80), (0.9, 1.05), (1.8, 1.55), (2.8, 2.45), (4.0, 2.75), (5.2, 2.42), (6.4, 2.75), (7.6, 2.42),
            (8.6, 2.70),
        ),
        "smooth": 2.0,
        "head_up": 22.0,
        "apart": 0.31,
        "higher": 0.17,
        "palms": {
            "L": ((0.0, (0.15, 0.75, -0.65), (-1.0, 0.1, 0.0), 1.0),),
            "R": ((0.0, (-0.15, 0.75, -0.65), (1.0, 0.1, 0.0), 1.0),),
        },
        "fist": ("L",),
    },
    # Djokovic at the end of a match: arms spread, the head thrown back, then both fists pulled down
    "roar": {
        "file": "djokovic_roar_1.npz",
        "span": (0.15, 2.80),
        "mirror": True,
        "head_up": 10.0,
        "chest": (-3.0, 0.0),
        "racket": ((0.25, 0.85, -0.45), 0.6),
        "fist": ("L",),
    },
    # Two people shaking hands (CMU 18_01), over the net here: the hands meet at its middle, half a meter away
    "handshake": {
        "file": "cmu_18_01.npz",
        "span": (0.0, 1.60),
        "head_up": 8.0,
        "chest": (8.0, 0.0),
        "hands": {
            "R": (
                (0.0, 0.12, 1.00, -0.32, 0.6),
                (0.28, 0.035, 1.09, -0.44, 1.0),
                (0.43, 0.035, 1.05, -0.44, 1.0),
                (0.60, 0.035, 1.11, -0.44, 1.0),
                (0.77, 0.035, 1.05, -0.44, 1.0),
                (0.94, 0.035, 1.10, -0.44, 1.0),
                (1.12, 0.035, 1.07, -0.44, 1.0),
                (1.28, 0.035, 1.08, -0.42, 1.0),
                (1.60, 0.12, 0.98, -0.30, 0.0),
            )
        },
        "palms": {
            "R": (
                (0.0, (0.0, 0.05, -1.0), (1.0, 0.0, 0.0), 0.7),
                (0.25, (0.0, 0.10, -1.0), (1.0, 0.1, 0.0), 1.0),
                (1.28, (0.0, 0.10, -1.0), (1.0, 0.1, 0.0), 1.0),
                (1.60, (0.0, -0.3, -1.0), (1.0, 0.0, 0.0), 0.0),
            )
        },
    },
}

# On the bench at the changeover: the legs, the hips and the trunk of Nadal sitting on a box, the feet put down where they
# are on average; there and back again, so that it loops.
#   span, chest, head_up, hands, palms   as in REACTIONS
#   seat       how high (m) the hips are
SITTING = {"file": "nadal_sit_1.npz", "span": (0.0, 4.0), "seat": 0.56}
SEATED = {
    # Leaning on the knees, the hands together
    "sit": {
        **SITTING,
        "chest": -14.0,
        "head_up": 10.0,
        "hands": {
            "L": ((0.0, -0.045, 0.60, -0.50, 1.0), (4.0, -0.045, 0.61, -0.50, 1.0), (8.0, -0.045, 0.60, -0.50, 1.0)),
            "R": ((0.0, 0.045, 0.62, -0.48, 1.0), (4.0, 0.045, 0.63, -0.48, 1.0), (8.0, 0.045, 0.62, -0.48, 1.0)),
        },
        "palms": {
            "L": ((0.0, (0.45, -0.45, -0.75), (-0.75, 0.5, -0.4), 1.0),),
            "R": ((0.0, (-0.45, -0.45, -0.75), (0.75, 0.5, -0.4), 1.0),),
        },
    },
    # Wiping the face with the towel in the left hand
    "sit_towel": {
        **SITTING,
        "chest": -4.0,
        "head_up": 4.0,
        "hands": {
            "L": (
                (0.0, -0.10, 0.70, -0.38, 1.0),
                (1.2, -0.10, 0.72, -0.38, 1.0),
                (2.0, -0.05, 1.10, -0.40, 1.0),
                (2.4, 0.05, 1.13, -0.42, 1.0),
                (2.8, -0.08, 1.12, -0.38, 1.0),
                (3.2, 0.04, 1.08, -0.42, 1.0),
                (3.6, -0.07, 1.06, -0.38, 1.0),
                (4.4, -0.13, 0.95, -0.36, 1.0),
                (5.4, -0.10, 0.71, -0.38, 1.0),
                (8.0, -0.10, 0.70, -0.38, 1.0),
            ),
            "R": ((0.0, 0.17, 0.62, -0.36, 1.0), (4.0, 0.17, 0.62, -0.36, 1.0), (8.0, 0.17, 0.62, -0.36, 1.0)),
        },
        "palms": {
            "L": (
                (0.0, (0.35, -0.3, -0.85), (0.0, 0.9, -0.4), 1.0),
                (1.2, (0.35, -0.3, -0.85), (0.0, 0.9, -0.4), 1.0),
                (2.0, (0.45, 0.85, 0.1), (-0.1, 0.0, -1.0), 1.0),
                (3.6, (0.45, 0.85, 0.1), (-0.1, 0.0, -1.0), 1.0),
                (5.4, (0.35, -0.3, -0.85), (0.0, 0.9, -0.4), 1.0),
            ),
            "R": ((0.0, (-0.25, -0.35, -0.9), (0.1, 0.9, -0.35), 1.0),),
        },
    },
}
# The ball kids and the server between two serves, posed by keys, on the way of `seconds`; a pose without a change over time breathes and loops.
#   hips       keys (s, x, y, z) of how far the hips are from where they are in the idle (game space)
#   trunk      keys (s, lean forward, share of it the head takes back) (degrees)
#   feet       where a foot stands instead of its place in the idle: x, y, z of the ankle, pitch (degrees, heel up)
#   hands, palms   as in REACTIONS
POSED = {
    # Down on the right knee beside the net post, the hands on the front leg
    "kneel": {
        "seconds": 4.0,
        "hips": ((0.0, 0.0, -0.42, 0.0), (4.0, 0.0, -0.42, 0.0)),
        "trunk": ((0.0, 12.0, 0.9), (4.0, 12.0, 0.9)),
        "feet": {"L": (-0.13, 0.09, -0.40, 0.0), "R": (0.12, 0.13, 0.40, 62.0)},
        "hands": {
            "L": ((0.0, -0.10, 0.62, -0.38, 1.0), (4.0, -0.10, 0.62, -0.38, 1.0)),
            "R": ((0.0, 0.00, 0.64, -0.36, 1.0), (4.0, 0.00, 0.64, -0.36, 1.0)),
        },
        "palms": {
            "L": ((0.0, (0.5, -0.45, -0.7), (0.0, 1.0, -0.3), 1.0),),
            "R": ((0.0, (-0.6, -0.35, -0.7), (0.0, 1.0, -0.3), 1.0),),
        },
    },
    # Standing at the back of the court with the hands behind the back
    "stand_by": {
        "seconds": 4.0,
        "hips": ((0.0, 0.0, 0.03, 0.0), (4.0, 0.0, 0.03, 0.0)),
        "trunk": ((0.0, -4.0, 0.5), (4.0, -4.0, 0.5)),
        "feet": {"L": (-0.12, 0.085, 0.03, 0.0), "R": (0.12, 0.085, 0.03, 0.0)},
        "hands": {
            "L": ((0.0, -0.09, 0.98, 0.15, 1.0), (4.0, -0.09, 0.98, 0.15, 1.0)),
            "R": ((0.0, 0.09, 1.00, 0.18, 1.0), (4.0, 0.09, 1.00, 0.18, 1.0)),
        },
        "palms": {
            "L": ((0.0, (0.8, -0.5, 0.1), (0.0, 0.1, -1.0), 1.0),),
            "R": ((0.0, (-0.8, -0.5, 0.1), (0.0, 0.1, -1.0), 1.0),),
        },
    },
    # Bends down for the ball in front of the feet and comes up with it
    "pick_up": {
        "seconds": 1.05,
        "hips": (
            (0.0, 0.0, -0.05, 0.0),
            (0.20, 0.0, -0.20, 0.05),
            (0.42, 0.0, -0.47, 0.14),
            (0.55, 0.0, -0.43, 0.12),
            (0.80, 0.0, -0.12, 0.02),
            (1.05, 0.0, -0.02, 0.0),
        ),
        "trunk": (
            (0.0, 10.0, 0.3),
            (0.20, 38.0, 0.35),
            (0.42, 74.0, 0.4),
            (0.55, 68.0, 0.4),
            (0.80, 26.0, 0.4),
            (1.05, 5.0, 0.4),
        ),
        "hands": {
            "R": (
                (0.0, 0.28, 0.90, -0.25, 0.4),
                (0.25, 0.18, 0.45, -0.42, 1.0),
                (0.42, 0.08, 0.16, -0.40, 1.0),
                (0.55, 0.09, 0.20, -0.40, 1.0),
                (0.80, 0.22, 0.75, -0.35, 1.0),
                (1.05, 0.28, 0.95, -0.22, 0.4),
            )
        },
        "palms": {
            "R": (
                (0.0, (0.0, -0.7, -0.7), (1.0, 0.0, 0.0), 0.0),
                (0.25, (-0.1, -1.0, -0.2), (0.3, 0.1, -1.0), 1.0),
                (0.60, (-0.1, -1.0, -0.2), (0.3, 0.1, -1.0), 1.0),
                (1.05, (0.0, -0.7, -0.7), (1.0, 0.0, 0.0), 0.0),
            )
        },
    },
    # The server takes the ball for the second serve out of the pocket on the side of the tossing hand
    "take_ball": {
        "seconds": 1.3,
        "hips": ((0.0, 0.0, 0.0, 0.0), (0.5, 0.0, -0.01, 0.0), (1.3, 0.0, 0.0, 0.0)),
        "trunk": ((0.0, 0.0, 0.4), (0.45, 5.0, -1.2), (0.70, 5.0, -1.2), (1.3, 2.0, 0.0)),
        "hands": {
            "L": (
                (0.0, -0.28, 0.98, -0.14, 0.0),
                (0.28, -0.29, 1.07, 0.00, 1.0),
                (0.46, -0.225, 0.95, -0.01, 1.0),
                (0.64, -0.220, 0.94, -0.01, 1.0),
                (0.84, -0.28, 1.08, -0.03, 1.0),
                (1.3, -0.20, 1.05, -0.30, 1.0),
            )
        },
        "palms": {
            "L": (
                (0.0, (0.0, -0.8, -0.5), (-1.0, 0.0, 0.0), 0.0),
                (0.28, (0.15, -1.0, -0.1), (-1.0, -0.1, 0.0), 1.0),
                (0.46, (0.12, -1.0, -0.15), (-1.0, -0.1, 0.0), 1.0),
                (0.64, (0.12, -1.0, -0.15), (-1.0, -0.1, 0.0), 1.0),
                (0.84, (0.05, -0.9, -0.4), (-1.0, 0.0, 0.0), 1.0),
                (1.3, (0.3, -0.25, -0.9), (-0.3, 0.9, -0.2), 1.0),
            )
        },
    },
}
# Clips made of another one, seen in the mirror: the left-handed play the clips mirrored, but shake hands with the right
# hand like everybody.
MIRRORED = {"handshake_left": "handshake"}
# Breathing of a posed clip: seconds of a breath, and how far (degrees) the chest rises
BREATH = (2.0, 0.9)


def main():
    args = sys.argv[sys.argv.index("--") + 1 :]
    names = [*REACTIONS, *SEATED, *POSED, *MIRRORED]
    rig_object = bpy.data.objects[mr.RIG_NAME]
    for bone in rig_object.pose.bones:
        for constraint in bone.constraints:
            constraint.mute = True
    rig = mr.Rig(rig_object)
    for name in [name for name in names if name in args] or names:
        make(rig, name).store("g_%s_built" % name, RATE)
    if "--save" in args:
        bpy.ops.wm.save_mainfile(compress=True)


def make(rig, name):
    if name in MIRRORED:
        return make(rig, MIRRORED[name]).mirrored()
    for table, builder in ((REACTIONS, build), (SEATED, seat_down), (POSED, pose)):
        if name in table:
            clip = builder(rig, **table[name])
    print("REACTION %-16s %.2f s" % (name, (len(clip) - 1) / RATE))
    return clip


def build(
    rig, file, span=None, path=None, mirror=False, smooth=0.0, head_up=0.0, racket=None, fist=(), hands=None, palms=None, chest=(0.0, 0.0),
    sway=None, apart=None, higher=0.0, own_legs=False, sinks_in=0.0, steps=(), rises=(0.0, 0.8),
):  # fmt: skip
    captured = footwork.capture(rig, file)
    if mirror:
        captured = captured.mirrored()
    if smooth:
        captured.smooth(smooth)
    if own_legs:
        clip = _on_own_legs(rig, captured, span)
    else:
        clip = _on_standing_legs(rig, captured, path or ((0.0, span[0]), (span[1] - span[0], span[1])))
    if steps:
        _step_out_of_stance(rig, clip, steps, rises)
    clip.hang_shoulders()
    footwork._relax_left_hand(rig, clip)
    footwork._tilt_back(clip, "DEF-spine.001", chest[0])
    up = np.broadcast_to([0.0, 0.0, 1.0], (len(clip), 3))
    clip.turn("DEF-spine.001", mr.axis_rotation(up, np.full(len(clip), np.radians(chest[1]))))
    footwork._tilt_back(clip, "DEF-spine.006", head_up)
    if apart:
        wrists = [clip.position(limb[2]) for limb in (mr.LEFT_ARM, mr.RIGHT_ARM)]
        middle, across = (wrists[0] + wrists[1]) / 2.0, mr.normalized(wrists[0] - wrists[1])
        middle[:, 2] += higher * mr.smoothstep((middle[:, 2] - SHOULDER_HEIGHT) / 0.4)
        for limb, side in ((mr.LEFT_ARM, 0.5), (mr.RIGHT_ARM, -0.5)):
            clip.reach(limb, middle + across * apart * side)
    _place_hands(clip, hands or {}, palms or {})
    if racket:
        footwork.point_racket(clip, *racket)
    if sway:
        _wave(clip, *sway)
    for side in fist:
        _clench(rig, clip, side)
    if sinks_in:
        standing = rig.clip_from_action(footwork.IDLE_ACTION, [1.0])
        clip = clip.blended(standing, 1.0 - mr.smoothstep(np.arange(len(clip)) / RATE / sinks_in))
        _keep_feet(clip, standing)
    return clip


def seat_down(rig, file, span, seat, chest, head_up, hands, palms):
    captured = footwork.capture(rig, file)
    there = np.arange(span[0] * RATE, span[1] * RATE + 1e-3)
    # Slowing down before it turns back
    share = 0.5 - 0.5 * np.cos(np.linspace(0.0, 2.0 * np.pi, 2 * len(there) - 1))
    clip = captured.sampled(there[0] + share * (there[-1] - there[0]))
    left = (clip.position("DEF-thigh.L") - clip.position("DEF-thigh.R")).mean(axis=0)
    clip.turn_around(-np.arctan2(left[1], left[0]))
    place = clip.position(mr.ROOT)
    middle = [*rig.rest[rig.index[mr.ROOT]][:2, 3], seat]
    clip.place_root(place - place.mean(axis=0) + middle, clip.rotation(mr.ROOT))
    for side, limb in footwork.FEET.items():
        target = np.broadcast_to(clip.position(limb[2]).mean(axis=0), (len(clip), 3)).copy()
        target[:, 2] = rig.rest[rig.index[limb[2]]][2, 3]
        clip.reach(limb, target)
        footwork._flatten_foot(clip, side, 1.0)
    clip.align_knees()
    clip.hang_shoulders()
    footwork._relax_left_hand(rig, clip)
    footwork._tilt_back(clip, "DEF-spine.001", chest)
    footwork._tilt_back(clip, "DEF-spine.006", head_up)
    _place_hands(clip, hands, palms)
    return clip


def pose(rig, seconds, hips, trunk, feet=None, hands=None, palms=None):
    times = np.arange(round(seconds * RATE) + 1) / RATE
    standing = rig.clip_from_action(footwork.IDLE_ACTION, [1.0])
    clip = standing.sampled(np.zeros(len(times)))
    ankles = {side: clip.position(limb[2]) for side, limb in footwork.FEET.items()}
    soles = {side: clip.rotation(limb[2]) for side, limb in footwork.FEET.items()}
    hips, trunk = np.array(hips), np.array(trunk)
    clip.move_root(mr.to_blender(mr.curve(hips[:, 0], hips[:, 1:], times)))
    lean, head_share = mr.curve(trunk[:, 0], trunk[:, 1:], times).T
    side = np.broadcast_to(mr.to_blender([-1.0, 0.0, 0.0]), (len(times), 3))
    for bone in ("DEF-spine.001", "DEF-spine.002", "DEF-spine.003"):
        clip.turn(bone, mr.axis_rotation(side, np.radians(lean / 3.0)))
    breath = BREATH[1] * np.sin(2.0 * np.pi * times / BREATH[0])
    clip.turn("DEF-spine.003", mr.axis_rotation(side, -np.radians(breath)))
    clip.turn("DEF-spine.006", mr.axis_rotation(side, np.radians(breath - lean * head_share)))
    for foot, limb in footwork.FEET.items():
        target, sole = ankles[foot], soles[foot]
        if feet:
            x, y, z, pitch = feet[foot]
            target = np.broadcast_to(mr.to_blender([x, y, z]), target.shape)
            sole = mr.axis_rotation(side, np.full(len(times), np.radians(pitch))) @ sole
        clip.reach(limb, target)
        clip.set_rotation(limb[2], sole)
        if feet and feet[foot][3]:
            clip.turn("DEF-toe." + foot, mr.axis_rotation(side, np.full(len(times), -np.radians(feet[foot][3]))))
    clip.align_knees()
    footwork._relax_left_hand(rig, clip)
    _place_hands(clip, hands or {}, palms or {})
    return clip


# The trunk, the head and the arms of `captured` along `path` (see REACTIONS) on the legs of the idle.
def _on_standing_legs(rig, captured, path):
    left = captured.position("DEF-thigh.L") - captured.position("DEF-thigh.R")
    heading = np.unwrap(np.arctan2(left[:, 1], left[:, 0]))
    times = np.arange(round(path[-1][0] * RATE) + 1) / RATE
    frames = mr.curve([key[0] for key in path], [key[1] for key in path], times) * RATE
    captured = captured.sampled(frames)
    heading = mr.smoothed(np.interp(frames, np.arange(len(heading)), heading), HEADING_TIME * RATE)
    up = np.broadcast_to([0.0, 0.0, 1.0], (len(frames), 3))
    trunk = mr.axis_rotation(up, -heading) @ captured.rotation("DEF-spine.001")
    standing = rig.clip_from_action(footwork.IDLE_ACTION, [1.0])
    clip = mr.Clip(rig, np.repeat(standing.basis, len(frames), axis=0), np.repeat(standing.root, len(frames), axis=0))
    for i, name in enumerate(rig.names):
        if name != mr.ROOT and not _is_leg(rig, i):
            clip.basis[:, i] = captured.basis[:, i]
    clip.set_rotation("DEF-spine.001", trunk)
    return clip


# The `span` of a capture of somebody standing, on the spot, the weight shifting over the feet of the idle.
def _on_own_legs(rig, captured, span):
    clip = captured.sampled(np.arange(span[0] * RATE, span[1] * RATE + 1e-3))
    left = (clip.position("DEF-thigh.L") - clip.position("DEF-thigh.R")).mean(axis=0)
    clip.turn_around(-np.arctan2(left[1], left[0]))
    feet = [clip.position(limb[2]).mean(axis=0) for limb in footwork.FEET.values()]
    standing = rig.clip_from_action(footwork.IDLE_ACTION, [1.0])
    spots = [standing.position(limb[2])[0] for limb in footwork.FEET.values()]
    clip.move_root(np.mean(spots, axis=0) - np.mean(feet, axis=0))
    _keep_feet(clip, standing)
    return clip


# Lets the legs under a clip go from the ready stance over into standing at ease (see `steps` and `rises` in REACTIONS).
def _step_out_of_stance(rig, clip, steps, rises):
    count = len(clip)
    times = np.arange(count) / RATE
    ready = strokes._still(strokes._stance(rig, 1, *strokes.READY[1:4]), count)
    standing = strokes._still(rig.clip_from_action(footwork.IDLE_ACTION, [1.0]), count)
    legs = ready.blended(standing, mr.smoothstep((times - rises[0]) / (rises[1] - rises[0])))
    trunk = clip.rotation("DEF-spine.001")
    for i, name in enumerate(rig.names):
        if name == mr.ROOT or _is_leg(rig, i):
            clip.basis[:, i] = legs.basis[:, i]
    clip.root = legs.root.copy()
    clip.set_rotation("DEF-spine.001", trunk)
    soles = {}
    for side, start, end in steps:
        foot = footwork.FEET[side][2]
        way = np.clip((times - start) / (end - start), 0.0, 1.0)
        share = mr.smoothstep(way)
        spot = ready.position(foot) * (1.0 - share)[:, None] + standing.position(foot) * share[:, None]
        spot[:, 2] += STEP_LIFT * np.sin(np.pi * way) ** 2
        clip.reach(footwork.FEET[side], spot)
        soles[side] = share
    clip.align_knees()
    for side, share in soles.items():
        for bone in ("DEF-foot." + side, "DEF-toe." + side):
            clip.set_rotation(bone, mr.slerp(ready.rotation(bone), standing.rotation(bone), share))


# Puts the feet of a clip where those of `standing` (a pose) are.
def _keep_feet(clip, standing):
    for limb in footwork.FEET.values():
        clip.reach(limb, np.broadcast_to(standing.position(limb[2]), (len(clip), 3)))
    clip.align_knees()
    for limb in footwork.FEET.values():
        for bone in (limb[2], limb[2].replace("foot", "toe")):
            clip.set_rotation(bone, np.broadcast_to(standing.rotation(bone), (len(clip), 3, 3)))


def _is_leg(rig, bone):
    while bone != -1:
        if rig.names[bone].startswith(LEG_ROOTS):
            return True
        bone = rig.parents[bone]
    return False


# Swings the forearm of a raised hand from side to side.
def _wave(clip, side, angle, period, start, end):
    times = np.arange(len(clip)) / RATE
    share = mr.smoothstep((times - start) / period) * mr.smoothstep((end - times) / period)
    swing = np.radians(angle) * share * np.sin(2.0 * np.pi * (times - start) / period)
    ahead = np.broadcast_to([0.0, 1.0, 0.0], (len(clip), 3))
    clip.turn("DEF-forearm." + side, mr.axis_rotation(ahead, swing))
    # The hand lags behind.
    late = np.interp(times - period * 0.12, times, swing)
    clip.turn("DEF-hand." + side, mr.axis_rotation(ahead, late - swing * 0.4))


# Brings the wrists to their keys and turns the hands (see REACTIONS).
def _place_hands(clip, hands, palms):
    times = np.arange(len(clip)) / RATE
    for side, keys in hands.items():
        limb = mr.LEFT_ARM if side == "L" else mr.RIGHT_ARM
        keys = np.array(keys)
        targets = mr.to_blender(mr.curve(keys[:, 0], keys[:, 1:4], times))
        share = _share(keys[:, 0], keys[:, 4], times)
        wrist = clip.position(limb[2])
        clip.reach(limb, wrist + (targets - wrist) * share[:, None])
    for side, keys in palms.items():
        hand = "DEF-hand." + side
        key_times = [key[0] for key in keys]
        fingers, back = (
            np.stack([np.interp(times, key_times, [key[k][axis] for key in keys]) for axis in range(3)], axis=1)
            for k in (1, 2)
        )
        share = _share(key_times, [key[3] for key in keys], times)
        rest = clip.rig.rest[clip.rig.index[hand]][:3, :3]
        rest_fingers, rest_back = _hand_axes(clip.rig, side)
        target = mr.frame(mr.to_blender(fingers), mr.to_blender(back)) @ mr.frame(rest_fingers, rest_back).T @ rest
        clip.set_rotation(hand, mr.slerp(clip.rotation(hand), target, share))
        clip.spread_forearm_twist(hand)


def _share(key_times, values, times):
    share = np.interp(times, key_times, values)
    return mr.smoothstep(share)


# Directions of the fingers and of the back of a hand in the rest pose.
def _hand_axes(rig, side):
    place = {name: rig.rest[rig.index[name + side]][:3, 3] for name in (
        "DEF-hand.", "DEF-f_middle.01.", "DEF-f_index.01.", "DEF-f_pinky.01."
    )}  # fmt: skip
    fingers = mr.normalized(place["DEF-f_middle.01."] - place["DEF-hand."])
    across = place["DEF-f_index.01."] - place["DEF-f_pinky.01."]
    back = np.cross(fingers, across) if side == "R" else np.cross(across, fingers)
    return fingers, mr.normalized(back)


# Clenches a hand: its fingers bend like those of the hand holding the racket, and a little more.
def _clench(rig, clip, side):
    grip = rig.clip_from_action(footwork.IDLE_ACTION, [1.0])
    if side == "L":
        grip = grip.mirrored()
    for i, name in enumerate(rig.names):
        if name.startswith(("DEF-f_", "DEF-thumb")) and ("." + side) in name:
            vector = mr.rotation_vectors(grip.basis[:1, i])
            angle = np.linalg.norm(vector, axis=-1)
            more = np.radians(FIST_CURL) if name.startswith("DEF-f_") else 0.0
            axis = mr.normalized(vector) if angle[0] > 0.05 else np.array([[1.0, 0.0, 0.0]])
            clip.basis[:, i] = mr.axis_rotation(axis, angle + more)


if __name__ == "__main__":
    main()
