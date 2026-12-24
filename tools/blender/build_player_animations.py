# Builds the player's strokes, returns, split step, ready stance and ball bounce as actions (NLA tracks)
# of the game rig, from the captured motions (player/mocap/*.npz, see import_mocap_animation.py) and
# poses of the rig. All of a clip's parameters are in the tables below: change them and build again.
#
# Usage (from the project root):
#   blender -b --factory-startup player/player_djokovic.blend \
#       --python tools/blender/build_player_animations.py -- [--save] [name ...]
#
#   name     builds only the listed animations (without the g_ prefix)
#   --save   saves the .blend; without it the file is left untouched (dry run)
#
# Then export them (export_player_assets.py). Their marker times are printed, for the game's
# scenes/player/animations/base_animations_import.tres.
#
# The capture shows the body and the arms, but neither the wrist nor the racket. The racket is therefore
# swung by keys (RACKET_SWINGS): in the forward swing the wrist lays back, so that the racket head drops
# below the hand and trails it (the lag), whips around to square at contact and brushes up and over
# after it. A slice comes down on the ball instead, its face open. A serve drops the racket behind the
# back, leads with its edge and pronates through the contact.

import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import import_mocap_animation as mocap  # noqa: E402
import motion_rig as mr  # noqa: E402

FILES_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
RATE = mocap.BAKE_RATE
IDLE = "g_idle-loop"
# Smoothing of the captured motion (frames at RATE): takes out the tracking jitter, not the swing
CAPTURE_SMOOTHING = 1.0
# Distance (m) from the wrist to the racket's sweet spot, for the printed stats
RACKET_REACH = 0.52

# Captured strokes: motion file, its stroke type, first and last frame and markers (s, from the video)
CAPTURES = {
    "serve": ("djokovic_serve_1.npz", "serve", 0, None, 1.194, 1.275),
    "forehand": ("djokovic_forehand_2.npz", "forehand", 0, None, 1.325, 1.45),
    "backhand": ("djokovic_backhand_1.npz", "backhand", 0, None, 1.333, 1.475),
    "backhand_slice": ("djokovic_slice_1.npz", "slice", 24, 139, 0.325, 0.469),
    "backhand_drop": ("djokovic_backhand_drop_1.npz", "backhand_volley", 0, None, 0.780, 0.927),
    "forehand_volley": ("djokovic_forehand_volley_1.npz", "forehand_volley", 0, None, 0.715, 0.788),
    "backhand_volley": ("djokovic_backhand_volley_1.npz", "backhand_volley", 0, None, 1.067, 1.180),
    # Closed stances: the front foot steps into the ball after the unit turn
    "sinner_forehand": ("sinner_forehand_1.npz", "forehand", 0, None, 0.648, 0.800),
    "sinner_backhand": ("sinner_backhand_1.npz", "backhand", 0, None, 0.750, 0.906),
    "zverev_forehand": ("zverev_forehand_1.npz", "forehand", 0, None, 1.140, 1.270),
    "zverev_backhand": ("zverev_backhand_1.npz", "backhand", 0, None, 0.925, 1.056),
    "djokovic_forehand_closed": ("djokovic_forehand_closed_1.npz", "forehand", 0, None, 0.98, 1.12),
    "djokovic_backhand_closed": ("djokovic_backhand_closed_1.npz", "backhand", 0, None, 1.0, 1.172),
    "sinner_forehand_volley": ("sinner_forehand_volley_1.npz", "forehand_volley", 0, None, 0.62, 0.70),
    "sinner_backhand_volley": ("sinner_backhand_volley_1.npz", "backhand_volley", 0, None, 0.48, 0.567),
    "sinner_backhand_slice": ("sinner_slice_1.npz", "slice", 0, None, 0.833, 0.933),
    "sinner_forehand_drop": ("sinner_forehand_drop_1.npz", "forehand_volley", 0, None, 0.717, 0.85),
    "zverev_forehand_volley": ("zverev_forehand_volley_1.npz", "forehand_volley", 0, None, 0.425, 0.492),
    "zverev_backhand_volley": ("zverev_backhand_volley_1.npz", "backhand_volley", 0, 49, 1.04, 1.145),
    "sinner_serve": ("sinner_serve_1.npz", "serve", 0, None, 1.443, 1.543),
    "zverev_serve": ("zverev_serve_1.npz", "serve", 0, None, 1.353, 1.429),
}
# Strokes there is no footage of: the captured stroke whose body they have, and the share of its speed they are
# swung at. The racket goes the way of their own stroke (RACKET_SWINGS).
DERIVED = {
    "forehand_drop": ("forehand_volley", 0.7),
    "sinner_backhand_drop": ("sinner_backhand_slice", 0.8),
    "zverev_backhand_slice": ("zverev_backhand_volley", 1.0),
    "zverev_backhand_drop": ("zverev_backhand_volley", 0.8),
    "zverev_forehand_drop": ("zverev_forehand_volley", 0.7),
}
# Strokes with a racket swing and heights of their own: "<player>_<stroke>" and "<stroke>_closed" have those of
# the stroke
PLAYERS = ("djokovic", "sinner", "zverev")
# Degrees a capture is turned by (clockwise from above): by itself a clip begins facing the net, which is wrong
# for one that begins with the player turned already. The racket hand moves toward the net at contact.
TURNS = {
    "sinner_backhand_volley": -15.0,
    "zverev_backhand_volley": -25.0,
    "djokovic_forehand_closed": 33.0,
    "sinner_backhand_slice": 65.0,
    "sinner_forehand_drop": 25.0,
    "sinner_forehand": 75.0,
    "sinner_backhand": -28.0,
    "zverev_forehand": 32.0,
    "zverev_backhand": -18.0,
    "zverev_serve": -28.0,
}
# Seconds a clip takes from the ready stance into the capture, and how many of them are put in front of it (for a
# capture beginning in the middle of the turn)
FROM_READY = {
    "djokovic_forehand_closed": (0.35, 0.0),
    "djokovic_backhand_closed": (0.35, 0.0),
    "sinner_backhand_slice": (0.45, 0.20),
    "sinner_forehand_drop": (0.35, 0.0),
    "sinner_forehand": (0.45, 0.30),
    "sinner_backhand": (0.45, 0.25),
    "zverev_forehand": (0.35, 0.0),
    "zverev_backhand": (0.35, 0.0),
}
# Farthest (m) the player steps from where a clip begins until contact: the game plays the clips in place, and
# what a stroke travels has to come back in its follow-through.
MAX_STEP = 0.2
# The serves: seconds the ball leaves the tossing hand at, and the server takes off and lands at in the video:
# the capture keeps the feet on the ground. The time in the air gives the jump's height; the toes point down by
# SERVE_JUMP_POINT (degrees) at its top.
SERVES = {
    "serve": (0.325, (1.125, 1.45)),
    "sinner_serve": (0.529, (1.337, 1.714)),
    "zverev_serve": (0.329, (1.301, 1.573)),
}
SERVE_JUMP_POINT = 30.0
GRAVITY = 9.81
# Seconds cut off a clip's start, where the player only waits for the ball
LEAD_INS = {"backhand_volley": 0.55, "zverev_backhand_volley": 0.4}
# The racket's swing per stroke, (seconds from `hit`, direction from the handle to the head, direction the
# hitting face looks), in the game's axes (x right, y up, -z to the net); the first and the last key are the
# times the keys take over from and hand back to the clip's own wrist. And the face that hits.
RACKET_SWINGS = {
    "forehand": (
        1,
        (
            (-0.34, None, None),
            (-0.17, (0.45, 0.10, 0.88), (0.65, -0.65, -0.30)),
            (-0.11, (0.42, -0.38, 0.82), (0.70, -0.60, -0.40)),
            (-0.065, (0.62, -0.52, 0.58), (0.65, -0.35, -0.68)),
            (-0.03, (0.86, -0.40, 0.28), (0.32, -0.16, -0.93)),
            (0.0, (0.97, -0.18, -0.10), (-0.08, -0.08, -1.0)),
            (0.03, (0.88, 0.18, -0.42), (-0.40, -0.14, -0.90)),
            (0.07, (0.52, 0.66, -0.52), (-0.60, -0.16, -0.78)),
            (0.13, (-0.10, 0.90, -0.42), (-0.72, -0.35, -0.58)),
            (0.36, None, None),
        ),
    ),
    "backhand": (
        -1,
        (
            (-0.36, None, None),
            (-0.18, (-0.40, 0.05, 0.90), (-0.65, -0.65, -0.30)),
            (-0.11, (-0.45, -0.38, 0.80), (-0.70, -0.55, -0.40)),
            (-0.065, (-0.66, -0.48, 0.56), (-0.62, -0.32, -0.70)),
            (-0.03, (-0.88, -0.36, 0.26), (-0.30, -0.14, -0.93)),
            (0.0, (-0.97, -0.18, -0.10), (0.08, -0.06, -1.0)),
            (0.04, (-0.82, 0.18, -0.52), (0.50, -0.12, -0.85)),
            (0.10, (-0.32, 0.66, -0.68), (0.72, -0.15, -0.66)),
            (0.18, (0.35, 0.82, -0.40), (0.75, -0.35, -0.50)),
            (0.42, None, None),
        ),
    ),
    "backhand_slice": (
        -1,
        (
            (-0.30, None, None),
            (-0.15, (0.05, 0.80, 0.58), (-0.75, 0.40, -0.50)),
            (-0.07, (-0.48, 0.62, 0.60), (-0.62, 0.30, -0.72)),
            (-0.03, (-0.78, 0.48, 0.25), (-0.30, 0.28, -0.90)),
            (0.0, (-0.92, 0.32, -0.12), (-0.05, 0.26, -0.96)),
            (0.05, (-0.82, 0.10, -0.54), (0.40, 0.45, -0.78)),
            (0.14, (-0.42, -0.08, -0.90), (0.45, 0.80, -0.35)),
            (0.42, None, None),
        ),
    ),
    # The whole serve is keyed: Djokovic's racket points down and forward at the toss, comes up to the
    # trophy position in front of the shoulder and drops behind the back from there.
    "serve": (
        1,
        (
            (-1.60, None, None),
            (-1.275, (0.80, 0.10, -0.50), (-0.45, 0.10, -0.88)),
            (-1.075, (0.62, -0.72, -0.25), (-0.30, 0.05, -0.95)),
            (-0.925, (0.50, -0.85, -0.10), (-0.20, 0.00, -0.98)),
            (-0.825, (0.70, -0.70, -0.05), (-0.15, 0.00, -0.99)),
            (-0.725, (0.95, -0.27, -0.05), (-0.10, 0.00, -0.99)),
            (-0.625, (0.98, 0.12, -0.12), (-0.12, 0.00, -0.99)),
            (-0.525, (0.80, 0.50, -0.20), (-0.15, 0.00, -0.98)),
            (-0.425, (0.50, 0.85, -0.10), (-0.05, 0.00, -0.99)),
            (-0.325, (0.05, 0.98, 0.15), (0.20, 0.10, -0.97)),
            (-0.225, (-0.32, 0.76, 0.55), (0.65, 0.05, -0.75)),
            (-0.175, (-0.15, 0.10, 0.97), (0.90, 0.10, 0.10)),
            (-0.13, (0.10, -0.85, 0.48), (0.92, 0.10, -0.10)),
            (-0.09, (0.30, -0.88, 0.36), (0.88, 0.25, -0.30)),
            (-0.05, (0.52, -0.05, 0.84), (0.82, 0.10, -0.50)),
            (-0.02, (0.36, 0.82, 0.42), (0.55, 0.15, -0.80)),
            (0.0, (0.12, 0.98, -0.06), (0.05, -0.08, -1.0)),
            (0.03, (0.05, 0.72, -0.68), (-0.45, -0.60, -0.62)),
            (0.08, (0.05, -0.20, -0.97), (-0.88, -0.40, 0.05)),
            (0.30, None, None),
        ),
    ),
    # A volley is a punch: the racket head stays above the hand and hardly trails it, the open face comes
    # down on the ball, and stops low in front.
    "forehand_volley": (
        1,
        (
            (-0.40, None, None),
            (-0.15, (0.38, 0.86, 0.34), (0.45, 0.10, -0.88)),
            (-0.06, (0.70, 0.62, 0.34), (0.42, 0.10, -0.90)),
            (0.0, (0.86, 0.46, -0.18), (-0.05, 0.22, -0.97)),
            (0.05, (0.76, 0.12, -0.64), (-0.45, 0.40, -0.80)),
            (0.12, (0.52, -0.12, -0.84), (-0.45, 0.72, -0.50)),
            (0.45, None, None),
        ),
    ),
    "backhand_volley": (
        -1,
        (
            (-0.45, None, None),
            (-0.20, (-0.30, 0.86, 0.42), (-0.55, 0.15, -0.82)),
            (-0.08, (-0.62, 0.66, 0.42), (-0.50, 0.12, -0.86)),
            (0.0, (-0.88, 0.42, -0.20), (0.02, 0.24, -0.97)),
            (0.05, (-0.74, 0.08, -0.66), (0.45, 0.40, -0.80)),
            (0.12, (-0.42, -0.18, -0.88), (0.45, 0.76, -0.45)),
            (0.45, None, None),
        ),
    ),
    # A drop shot is prepared like a slice, then the open face slides under the ball and stops softly.
    "backhand_drop": (
        -1,
        (
            (-0.45, None, None),
            (-0.20, (-0.05, 0.82, 0.56), (-0.72, 0.35, -0.58)),
            (-0.09, (-0.60, 0.60, 0.52), (-0.55, 0.45, -0.70)),
            (0.0, (-0.94, 0.08, -0.26), (-0.05, 0.62, -0.78)),
            (0.07, (-0.78, -0.10, -0.62), (0.15, 0.86, -0.48)),
            (0.18, (-0.42, -0.02, -0.90), (0.15, 0.97, -0.18)),
            (0.50, None, None),
        ),
    ),
    "forehand_drop": (
        1,
        (
            (-0.45, None, None),
            (-0.20, (0.40, 0.82, 0.42), (0.60, 0.30, -0.74)),
            (-0.09, (0.72, 0.52, 0.46), (0.48, 0.42, -0.76)),
            (0.0, (0.94, 0.08, -0.26), (0.05, 0.62, -0.78)),
            (0.07, (0.78, -0.10, -0.62), (-0.15, 0.86, -0.48)),
            (0.18, (0.42, -0.02, -0.90), (-0.15, 0.97, -0.18)),
            (0.50, None, None),
        ),
    ),
}

# Zverev lets the racket hang while the ball goes up, swings it back low and lifts it late; from the drop behind
# the back on, all serves are alike. Sinner's racket goes the way of Djokovic's.
RACKET_SWINGS["zverev_serve"] = (
    1,
    (
        (-1.55, None, None),
        (-1.30, (0.35, -0.55, -0.75), (-0.30, 0.05, -0.95)),
        (-1.10, (0.30, -0.80, -0.50), (-0.25, 0.05, -0.95)),
        (-0.92, (0.30, -0.95, -0.05), (0.00, 0.00, -1.00)),
        (-0.78, (0.30, -0.92, 0.25), (0.30, 0.00, -0.95)),
        (-0.68, (0.40, -0.70, 0.58), (0.60, -0.10, -0.80)),
        (-0.58, (0.50, -0.05, 0.86), (0.75, -0.20, -0.60)),
        (-0.47, (0.40, 0.72, 0.55), (0.50, 0.00, -0.85)),
        (-0.36, (0.15, 0.96, 0.22), (0.25, 0.05, -0.96)),
    )
    + tuple(key for key in RACKET_SWINGS["serve"][1] if key[0] >= -0.225),
)

# Clips of a stroke for lower and higher balls (STROKE_HEIGHTS has the strokes with heights of their own): the racket hand's height (m) at contact, over
# HEIGHT_KEYS (marker, seconds after it, share). Of a lowering the knees take KNEES_SHARE, at most
# MAX_KNEE_BEND (m).
HEIGHTS = {"": 0.0, "_down": -0.5, "_up": 0.3}
STROKE_HEIGHTS = {
    "backhand_slice": {"": 0.0, "_down": -0.5},
    "backhand_drop": {"": 0.0, "_down": -0.5},
    "forehand_drop": {"": 0.0, "_down": -0.5},
    "forehand_volley": {"": 0.0, "_down": -0.9, "_up": 0.3},
    # These are captured on lower balls.
    "sinner_forehand_volley": {"": 0.0, "_down": -0.4, "_up": 0.65},
    "zverev_forehand_volley": {"": 0.0, "_down": -0.65, "_up": 0.45},
}
HEIGHT_KEYS = (("swing", -0.4, 0.0), ("swing", 0.0, 1.0), ("hit", 0.05, 1.0), ("hit", 0.45, 0.0))
KNEES_SHARE = 0.5
MAX_KNEE_BEND = 0.38

# One-handed backhands: the left hand holds the racket's throat (THROAT_REACH (m) from the right wrist, along
# the racket) until the forward swing: (marker, seconds after it, share)
THROAT_STROKES = ("backhand_volley", "backhand_drop", "backhand_slice")
THROAT_REACH = 0.22
# Distance (m) from the left wrist to its palm
PALM_REACH = 0.09
THROAT_KEYS = (("swing", -0.35, 0.0), ("swing", -0.15, 1.0), ("swing", -0.02, 1.0), ("swing", 0.10, 0.0))

# Returns: out of the ready stance with a short take-back (RETURN_TAKE_BACK of the stroke's) a compact swing
# to the full stroke's contact, and back into the ready stance. Seconds of `swing`, and of the way back
# after `hit`.
RETURNED_STROKES = ("forehand", "backhand")
RETURN_SWING_TIME = 0.42
RETURN_TAKE_BACK = 0.6
RETURN_BACK = (0.28, 0.75)

# Second hand of the two-handed backhand: scene time (s) of the reference both hands hold the handle at, and
# passes that settle both arms on it
GRIP_REFERENCE = ("g_backhand", 1.59)
GRIP_PASSES = 6

# The returner's stance the ready stance, the split step and the returns stand in: motion file, first and last
# frame (at RATE), pelvis above its captured height (m), share of the captured distance between the feet; and
# how far the knees may point inward and outward of the toes (degrees)
STANCE = ("sinner_return_1.npz", 0, 6, 0.06, 0.7)
STANCE_KNEES = (-2.0, 14.0)
# Idle: pelvis lowered (m), so that the knees are loose, and how far the weight shifts from foot to foot (m)
IDLE_DROP = 0.022
IDLE_SWAY = 0.022
# Idle: how far the arms are lowered from the hand-made pose, how far the chest rises with a breath and the head
# looks to either side (degrees)
IDLE_ARMS = 24.0
IDLE_BREATH = 1.2
IDLE_LOOK = 5.0
# Split step: (s, pelvis below the stance's (m), feet off the ground (m), each foot out to its side (m))
SPLIT_STEP_KEYS = (
    (0.00, 0.00, 0.0, 0.00),
    (0.10, 0.05, 0.0, 0.00),
    (0.18, -0.04, 0.0, 0.01),
    (0.26, -0.11, 0.075, 0.03),
    (0.34, -0.02, 0.0, 0.07),
    (0.43, 0.09, 0.0, 0.08),
    (0.58, 0.04, 0.0, 0.06),
    (0.80, 0.00, 0.0, 0.00),
)
SPLIT_STEP_LAND = 0.34
SPLIT_STEP_LEAN = 2.0
# Ready stance: loop length (s), pelvis lowered (m), feet out (m), forward lean (degrees), sway (m)
READY = (1.6, 0.0, 0.0, 0.0, 0.022)

# Ball bounce before the serve: motion file, the seconds in it the hand is highest at before and after a bounce,
# and those the ball leaves the hand and is back in it at (all from the video)
BOUNCE = ("djokovic_bounce_1.npz", 1.483, 2.1)
BOUNCE_DROP, BOUNCE_CATCH = 1.65, 1.985
# Direction the racket hangs in meanwhile (game space), and how far the hand drops from the forearm's direction
# while the ball is away (share)
BOUNCE_RACKET = (0.10, -0.93, -0.35)
BOUNCE_HAND_DROP = 0.5


def main():
    args = sys.argv[sys.argv.index("--") + 1 :]
    wanted = [arg for arg in args if not arg.startswith("--")]
    rig_object = bpy.data.objects[mr.RIG_NAME]
    for bone in rig_object.pose.bones:
        for constraint in bone.constraints:
            constraint.mute = True
    rig = mr.Rig(rig_object)

    def needs(stroke):
        return not wanted or any(name.startswith(stroke) for name in wanted)

    clips = {}
    for stroke in CAPTURES:
        if stroke not in SERVES and needs(stroke):
            clips.update(_stroke(rig, stroke, *_capture(rig, stroke)))
    for stroke in DERIVED:
        if needs(stroke):
            clips.update(_stroke(rig, stroke, *_derived(rig, stroke)))
    for name in SERVES:
        if needs(name):
            clips[name] = _serve(rig, name)
    if needs("serve"):
        clips["serve_bounce"] = (
            _serve_bounce(rig, clips["serve"][0]),
            {"drop": BOUNCE_DROP - BOUNCE[1], "catch": BOUNCE_CATCH - BOUNCE[1]},
        )
    clips["idle"] = (_idle(rig), {})
    clips["ready"] = (_ready(rig), {})
    clips["split_step"] = (_split_step(rig), {"land": SPLIT_STEP_LAND})
    for name, (clip, markers) in clips.items():
        if wanted and name not in wanted:
            continue
        clip.store("g_%s_built" % name, RATE)
        _print_stats(name, clip, markers)
    if "--save" in args:
        bpy.ops.wm.save_mainfile(compress=True)


# A stroke's captured motion and its markers.
def _capture(rig, stroke):
    file, stroke_type, start, end, swing, hit = CAPTURES[stroke]
    path = os.path.join(FILES_ROOT, "player", "mocap", file)
    poses, markers = mocap.capture_poses(rig.object, path, stroke_type, start, end, swing, hit)
    clip = rig.clip_from_poses(poses)
    clip.smooth(CAPTURE_SMOOTHING)
    lead_in = LEAD_INS.get(stroke, 0.0)
    if lead_in > 0.0:
        clip = clip.sampled(np.arange(int(round(lead_in * RATE)), len(clip)))
        markers = {marker: time - lead_in for marker, time in markers.items()}
    if stroke in TURNS:
        clip.turn_around(-np.radians(TURNS[stroke]))
    _print_facing(stroke, clip, markers)
    if stroke in FROM_READY:
        clip, markers = _from_ready(rig, clip, markers, *FROM_READY[stroke])
        _shorten_step(clip, markers["hit"])
    return clip, markers


# The angles (degrees clockwise from the net, seen from above) the hips and shoulders are turned by before the
# forward swing and at contact, where the feet stand to each other (from the back to the front one) and where the
# racket hand moves at contact: for TURNS.
def _print_facing(stroke, clip, markers):
    def angle(vector):
        x, _, z = np.moveaxis(mr.to_game(vector), -1, 0)
        return np.degrees(np.arctan2(x, -z))

    up = np.array([0.0, 0.0, 1.0])
    frames = [int(round(markers[marker] * RATE)) for marker in ("swing", "hit")]
    line = "FACING %-16s" % stroke
    for name, bone in (("hips", "DEF-thigh"), ("shoulders", "DEF-upper_arm")):
        across = clip.position(bone + ".R") - clip.position(bone + ".L")
        line += "  %s %s" % (name, np.round(angle(np.cross(up, across))[frames]).tolist())
    feet = clip.position("DEF-toe.L") - clip.position("DEF-toe.R")
    line += "  left foot from right %s %.2f m" % (np.round(angle(feet)[frames]).tolist(), np.linalg.norm(feet[frames[1]][:2]))
    hand = np.gradient(clip.position("DEF-hand.R"), 1.0 / RATE, axis=0)[frames[1]]
    print(line + "  hand %.0f, %.1f m/s" % (angle(hand), np.linalg.norm(hand)))


# Takes what the player steps farther than MAX_STEP until `hit` (s) out of the way there and back.
def _shorten_step(clip, hit):
    root = clip.position(mr.ROOT)
    step = (root[int(round(hit * RATE))] - root[0]) * [1.0, 1.0, 0.0]
    length = np.linalg.norm(step)
    print("steps %.2f m until contact" % length)
    if length > MAX_STEP:
        times = _times(clip)
        share = np.where(times < hit, times / hit, (times[-1] - times) / (times[-1] - hit))
        clip.move_root(-step * (1.0 - MAX_STEP / length) * mr.smoothstep(share)[:, None])


# The clip beginning in the ready stance, going over into the capture within `seconds`, `before` of them put in
# front of it.
def _from_ready(rig, clip, markers, seconds, before):
    times = np.arange(len(clip) + int(round(before * RATE))) / RATE
    # The capture starts from standstill.
    source = np.where(times < seconds, (times / seconds) ** 2 * (seconds - before), times - before)
    motion = clip.sampled(source * RATE)
    ready = _still(_stance(rig, 1, *READY[1:4]), len(times))
    ready.root[:, [0, 2]] += motion.root[:1, [0, 2]] - ready.root[:1, [0, 2]]
    result = ready.blended(motion, mr.smoothstep(times / seconds))
    return result, {marker: time + before for marker, time in markers.items()}


# The body of a stroke without footage (see DERIVED).
def _derived(rig, stroke):
    source, speed = DERIVED[stroke]
    capture, markers = _capture(rig, source)
    count = int(round((len(capture) - 1) / speed)) + 1
    clip = capture.sampled(np.minimum(np.arange(count) * speed, len(capture) - 1))
    return clip, {marker: time / speed for marker, time in markers.items()}


# The stroke whose racket swing and heights `name` has (see PLAYERS).
def _plain_name(name):
    player, _, stroke = name.partition("_")
    return (stroke if player in PLAYERS else name).removesuffix("_closed")


# The clips of a stroke: at every contact height, and its returns.
def _stroke(rig, name, capture, markers):
    stroke = _plain_name(name)
    motions = {"": (capture, markers)}
    if stroke in RETURNED_STROKES and not name.endswith("_closed"):
        motions["_return"] = _return(rig, capture, markers)
    clips = {}
    for kind, (motion, motion_markers) in motions.items():
        for suffix, height in STROKE_HEIGHTS.get(name, STROKE_HEIGHTS.get(stroke, HEIGHTS)).items():
            clip = motion.copy()
            face, keys = RACKET_SWINGS[stroke]
            clip.swing_racket(_times(clip) - motion_markers["hit"], keys, face)
            two_handed = stroke == "backhand"
            _shift_contact(clip, motion_markers, height, two_handed)
            clip.align_knees()
            clip.limit_wrist()
            if two_handed:
                _hold_with_both_hands(rig, clip)
            clip.spread_forearm_twist("DEF-hand.R")
            if stroke in THROAT_STROKES:
                _hold_throat(clip, motion_markers)
            clips[name + kind + suffix] = (clip, motion_markers)
    return clips


# Puts the left hand on the racket's throat until the forward swing (see THROAT_KEYS).
def _hold_throat(clip, markers):
    key_times = [markers[marker] + offset for marker, offset, _ in THROAT_KEYS]
    weight = mr.smoothstep(np.interp(_times(clip), key_times, [share for _, _, share in THROAT_KEYS]))[:, None]
    shaft, _ = clip.racket()
    throat = clip.position("DEF-hand.R") + mr.to_blender(shaft) * THROAT_REACH
    throat = throat - clip.rotation("DEF-hand.L")[:, :, 1] * PALM_REACH
    clip.reach(mr.LEFT_ARM, clip.position("DEF-hand.L") * (1.0 - weight) + throat * weight)


def _times(clip):
    return np.arange(len(clip)) / RATE


def _still(clip, count):
    return mr.Clip(clip.rig, np.repeat(clip.basis[:1], count, 0), np.repeat(clip.root[:1], count, 0))


# The stroke as a return (see RETURN_SWING_TIME): the swing itself is the captured one.
def _return(rig, capture, markers):
    forward = markers["hit"] - markers["swing"]
    hit = RETURN_SWING_TIME + forward
    count = int(round((hit + RETURN_BACK[1]) * RATE)) + 1
    times = np.arange(count) / RATE
    # The take-back shows the last part of the stroke's take-back, eased into the forward swing.
    before = np.clip(times / RETURN_SWING_TIME, 0.0, 1.0)
    source = np.where(
        times < RETURN_SWING_TIME,
        markers["swing"] - (1.0 - before) ** 2 * 0.45 * markers["swing"],
        markers["swing"] + times - RETURN_SWING_TIME,
    )
    stroke = capture.sampled(source * RATE)
    # The stroke steps through the court on its way: keep the feet where the return stands.
    ready = _still(_stance(rig, 1, *READY[1:4]), count)
    offset = stroke.root[:, [0, 2]] - ready.root[:, [0, 2]]
    at_hit = offset[int(round(hit * RATE))]
    stroke.root[:, [0, 2]] -= at_hit * 0.7
    amount = RETURN_TAKE_BACK * mr.smoothstep(before)
    amount += (1.0 - RETURN_TAKE_BACK) * mr.smoothstep((times - RETURN_SWING_TIME) / forward)
    amount *= 1.0 - mr.smoothstep((times - hit - RETURN_BACK[0]) / (RETURN_BACK[1] - RETURN_BACK[0]))
    clip = ready.blended(stroke, amount)
    _ground(clip)
    return clip, {"swing": RETURN_SWING_TIME, "hit": hit}


# Moves the body up or down so that its lower foot is on the ground.
def _ground(clip):
    rig = clip.rig
    rest_height = rig.rest[rig.index["DEF-toe.L"]][2, 3]
    lowest = np.minimum(clip.position("DEF-toe.L")[:, 2], clip.position("DEF-toe.R")[:, 2])
    offset = mr.smoothed(rest_height - lowest, 2.0)
    clip.move_root(np.stack([np.zeros(len(clip)), np.zeros(len(clip)), offset], axis=1))


# Raises (or lowers) the racket hand (both hands of a two-handed stroke) by `height` (m) around contact
# (see HEIGHTS).
def _shift_contact(clip, markers, height, two_handed):
    if height == 0.0:
        return
    key_times = [markers[marker] + offset for marker, offset, _ in HEIGHT_KEYS]
    weight = mr.smoothstep(np.interp(_times(clip), key_times, [share for _, _, share in HEIGHT_KEYS]))
    up = np.array([0.0, 0.0, 1.0])
    arms = (mr.RIGHT_ARM, mr.LEFT_ARM) if two_handed else (mr.RIGHT_ARM,)
    hands = [clip.position(arm[2]) + (height * weight)[:, None] * up for arm in arms]
    if height < 0.0:
        _bend_knees(clip, min(MAX_KNEE_BEND, -height * KNEES_SHARE) * weight)
    for arm, hand in zip(arms, hands):
        clip.reach(arm, hand)


# Lowers the pelvis by `depth` and moves it to the right by `sway` (m, per frame), the feet staying where they are.
def _bend_knees(clip, depth, sway=0.0):
    feet = {leg: clip.position(leg[2]) for leg in (mr.LEFT_LEG, mr.RIGHT_LEG)}
    none = np.zeros(len(clip))
    clip.move_root(mr.to_blender(np.stack([none + sway, -depth, none], axis=1)))
    for leg, foot in feet.items():
        clip.reach(leg, foot)


# Puts the left hand on the handle where it is relative to the right hand in GRIP_REFERENCE, with that
# pose's fingers. The capture tracks each wrist on its own and puts them apart: both hands give way by
# half, and where the left arm falls short the right hand follows.
def _hold_with_both_hands(rig, clip):
    action, time = GRIP_REFERENCE
    grip = rig.clip_from_action(action, [1.0 + time * bpy.context.scene.render.fps])
    for index, name in enumerate(rig.names):
        parent = rig.parents[index]
        while parent != -1 and rig.names[parent] != "DEF-hand.L":
            parent = rig.parents[parent]
        if parent != -1:
            clip.basis[:, index] = grip.basis[0, index]
    right_rotation, right = grip.rotation("DEF-hand.R")[0], grip.position("DEF-hand.R")[0]
    offset = right_rotation.T @ (grip.position("DEF-hand.L")[0] - right)
    turn = right_rotation.T @ grip.rotation("DEF-hand.L")[0]
    rotation = clip.rotation("DEF-hand.R")
    hold = rotation @ offset
    target = clip.position("DEF-hand.R") + (clip.position("DEF-hand.L") - clip.position("DEF-hand.R") - hold) / 2.0
    for _ in range(GRIP_PASSES):
        clip.reach(mr.RIGHT_ARM, target)
        target = clip.position("DEF-hand.R")
        clip.set_rotation("DEF-hand.L", rotation @ turn)
        clip.reach(mr.LEFT_ARM, target + hold)
        target = clip.position("DEF-hand.L") - hold
    clip.spread_forearm_twist("DEF-hand.L")
    miss = np.linalg.norm(clip.position("DEF-hand.L") - clip.position("DEF-hand.R") - hold, axis=1)
    print("two-handed grip: largest miss %.3f m (%.2f s)" % (miss.max(), miss.argmax() / RATE))


# Lifts the server off the ground from `take_off` to `land` (see SERVES).
def _jump(clip, take_off, land):
    times = _times(clip)
    height = mr.smoothed(np.maximum(GRAVITY / 2.0 * (times - take_off) * (land - times), 0.0), 1.0)
    none = np.zeros(len(clip))
    clip.move_root(np.stack([none, none, height], axis=1))
    point = np.radians(SERVE_JUMP_POINT) * height / height.max()
    for side in ("L", "R"):
        forward = clip.position("DEF-toe." + side) - clip.position("DEF-foot." + side)
        axis = np.cross(forward, [0.0, 0.0, -1.0])
        clip.turn("DEF-foot." + side, mr.axis_rotation(axis / np.linalg.norm(axis, axis=1)[:, None], point))


def _serve(rig, name):
    clip, markers = _capture(rig, name)
    toss, jump = SERVES[name]
    _jump(clip, *jump)
    clip.align_knees()
    markers = {"toss": toss, "swing": markers["swing"], "hit": markers["hit"]}
    face, keys = RACKET_SWINGS.get(name, RACKET_SWINGS["serve"])
    clip.swing_racket(_times(clip) - markers["hit"], keys, face)
    clip.limit_wrist()
    clip.spread_forearm_twist("DEF-hand.R")
    return clip, markers


# The stance of a returner waiting for the serve (STANCE), facing the net, both sides alike; the arms hold the
# racket like in the idle. The pelvis is `height` (m) higher than captured.
def _captured_stance(rig):
    if _captured_stance.clip is None:
        file, first, last, height, width = STANCE
        poses, _ = mocap.capture_poses(rig.object, os.path.join(FILES_ROOT, "player", "mocap", file), "footwork")
        motion = rig.clip_from_poses(poses[first:last])
        pose = mr.Clip(rig, mr.orthonormalized(motion.basis.mean(axis=0))[None], motion.root.mean(axis=0)[None])
        left = pose.position("DEF-thigh.L") - pose.position("DEF-thigh.R")
        pose.turn_around(-np.arctan2(left[0, 1], left[0, 0]))
        pose = pose.blended(pose.mirrored(), 0.5)
        idle = rig.clip_from_action(IDLE, [1.0])
        for index in range(len(rig.names)):
            parent = index
            while parent != -1 and not rig.names[parent].startswith(("DEF-shoulder", "DEF-spine.006")):
                parent = rig.parents[parent]
            if parent != -1:
                pose.basis[:, index] = idle.basis[:, index]
        head = pose.rotation("DEF-spine.006")[0] @ np.array([0.0, 0.0, 1.0])
        # Standing over the origin, the feet flat on the ground, `width` of the captured stance apart.
        for leg, side in ((mr.LEFT_LEG, "L"), (mr.RIGHT_LEG, "R")):
            along = pose.position("DEF-toe." + side)[0] - pose.position(leg[2])[0]
            rest = rig.rest[rig.index["DEF-toe." + side]][:3, 3] - rig.rest[rig.index[leg[2]]][:3, 3]
            turn = np.arctan2(along[1], along[0]) - np.arctan2(rest[1], rest[0])
            turn = mr.axis_rotation(np.array([[0.0, 0.0, 1.0]]), np.array([turn]))
            for bone in (leg[2], "DEF-toe." + side):
                pose.set_rotation(bone, turn @ rig.rest[rig.index[bone]][:3, :3])
        toes = [pose.position("DEF-toe." + side)[0] for side in ("L", "R")]
        middle = (toes[0] + toes[1]) / 2.0
        ground = rig.rest[rig.index["DEF-toe.L"]][2, 3]
        # The weight is on the balls of the feet: the pelvis stands behind them as captured.
        rest_root = rig.rest[rig.index[mr.ROOT]][:3, 3]
        root = pose.position(mr.ROOT)[0]
        pose.move_root([rest_root[0] - middle[0], rest_root[1] - root[1], ground - middle[2] + height])
        for leg, side in ((mr.LEFT_LEG, "L"), (mr.RIGHT_LEG, "R")):
            toe, ankle = pose.position("DEF-toe." + side), pose.position(leg[2])
            target = toe.copy()
            target[:, 0] = rest_root[0] + (toe[:, 0] - rest_root[0]) * width
            target[:, 2] = ground
            pose.reach(leg, ankle + target - toe)
        pose.align_knees(STANCE_KNEES[0], STANCE_KNEES[1])
        # The eyes stay on the opponent.
        look = np.arctan2(-head[2], np.linalg.norm(head[:2]))
        print("stance: head pitch %.0f deg, knees %s deg" % (
            np.degrees(look), [round(np.degrees(pose.knee_angle(leg)[0])) for leg in (mr.LEFT_LEG, mr.RIGHT_LEG)]))
        _captured_stance.clip = pose
    return _captured_stance.clip


_captured_stance.clip = None


# The returner's stance over `count` frames: the pelvis lowered by `drop` (m), each foot `spread` (m) out and
# `lift` (m) off the ground, leaning forward by `lean` (degrees), swayed to the right by `sway` (m). All may be
# given per frame.
def _stance(rig, count, drop, spread, lean, lift=0.0, sway=0.0):
    clip = _still(_captured_stance(rig), count)
    drop, spread, lean, lift, sway = (
        np.broadcast_to(np.asarray(value, dtype=float), (count,)) for value in (drop, spread, lean, lift, sway)
    )
    none = np.zeros(count)
    feet = {leg: clip.position(leg[2]) for leg in (mr.LEFT_LEG, mr.RIGHT_LEG)}
    clip.move_root(mr.to_blender(np.stack([sway, -drop, drop * 0.35], axis=1)))
    forward = np.broadcast_to(mr.to_blender([-1.0, 0.0, 0.0]), (count, 3))
    head = clip.rotation("DEF-spine.006")
    for bone in ("DEF-spine.001", "DEF-spine.003"):
        clip.turn(bone, mr.axis_rotation(forward, np.radians(lean) / 2.0))
    clip.set_rotation("DEF-spine.006", head)
    for leg, foot in feet.items():
        side = -1.0 if leg == mr.LEFT_LEG else 1.0
        clip.reach(leg, foot + mr.to_blender(np.stack([side * spread, lift, none], axis=1)))
    clip.align_knees(*STANCE_KNEES)
    return clip


def _split_step(rig):
    keys = np.array(SPLIT_STEP_KEYS)
    times = np.arange(int(round(keys[-1, 0] * RATE)) + 1) / RATE
    drop, lift, spread = (mr.curve(keys[:, 0], keys[:, column], times) for column in (1, 2, 3))
    clip = _stance(rig, len(times), drop, spread, SPLIT_STEP_LEAN, np.maximum(lift, 0.0))
    # In the air the toes point down; the player lands on the balls of the feet.
    point = np.radians(25.0) * np.clip(lift / 0.075, 0.0, 1.0)
    axis = np.broadcast_to(mr.to_blender([-1.0, 0.0, 0.0]), (len(times), 3))
    for foot in ("DEF-foot.L", "DEF-foot.R"):
        clip.turn(foot, mr.axis_rotation(axis, point))
    return clip


# The hand-made idle with its knees over the toes.
def _idle(rig):
    first, last = bpy.data.actions[IDLE].frame_range
    fps = bpy.context.scene.render.fps
    clip = rig.clip_from_action(IDLE, np.arange(first, last + 1e-3, fps / RATE))
    print("idle knees", [round(np.degrees(clip.knee_angle(leg)[0])) for leg in (mr.LEFT_LEG, mr.RIGHT_LEG)])
    phase = 2.0 * np.pi * np.arange(len(clip)) / (len(clip) - 1)
    head = clip.rotation("DEF-spine.006")
    _bend_knees(clip, np.full(len(clip), IDLE_DROP), IDLE_SWAY * np.sin(phase))
    # The hip over the standing leg is the higher one, the trunk stays upright over it.
    forward = np.broadcast_to(mr.to_blender([0.0, 0.0, -1.0]), (len(clip), 3))
    clip.turn("DEF-spine.001", mr.axis_rotation(forward, np.radians(2.0) * np.sin(phase)))
    right = np.broadcast_to(mr.to_blender([1.0, 0.0, 0.0]), (len(clip), 3))
    clip.turn("DEF-spine.003", mr.axis_rotation(right, np.radians(IDLE_BREATH) * np.sin(2.0 * phase)))
    up = np.broadcast_to([0.0, 0.0, 1.0], (len(clip), 3))
    clip.set_rotation("DEF-spine.006", mr.axis_rotation(up, np.radians(IDLE_LOOK) * np.sin(phase + 0.8)) @ head)
    # Both arms turn about the line through the shoulders, so that the hands stay together on the racket.
    for arm in ("DEF-upper_arm.L", "DEF-upper_arm.R"):
        clip.turn(arm, mr.axis_rotation(right, np.full(len(clip), -np.radians(IDLE_ARMS))))
    clip.align_knees(*STANCE_KNEES)
    return clip


def _ready(rig):
    length, drop, spread, lean, sway = READY
    phase = 2.0 * np.pi * np.arange(int(round(length * RATE)) + 1) / (length * RATE)
    return _stance(rig, len(phase), drop + 0.012 * np.cos(2.0 * phase), spread, lean, 0.0, sway * np.sin(phase))


# The left hand pushes the ball down and takes it up again (the game moves the ball between `drop` and
# `catch`); the racket hangs in the other hand. The player stands where the `serve` starts, turned like there.
def _serve_bounce(rig, serve):
    file, first, last = BOUNCE
    poses, _ = mocap.capture_poses(rig.object, os.path.join(FILES_ROOT, "player", "mocap", file), "footwork")
    motion = rig.clip_from_poses(poses)
    motion.smooth(CAPTURE_SMOOTHING)
    clip = motion.sampled(np.arange(int(round((last - first) * RATE)) + 1) + first * RATE)
    clip.close()
    count = len(clip)
    start = _still(serve, 1)
    angles, middles = [], []
    for pose in (clip, start):
        feet = [pose.position("DEF-toe." + side).mean(axis=0) for side in ("L", "R")]
        heels = [pose.position("DEF-foot." + side).mean(axis=0) for side in ("L", "R")]
        hips = pose.position("DEF-thigh.L").mean(axis=0) - pose.position("DEF-thigh.R").mean(axis=0)
        angles.append(np.arctan2(hips[1], hips[0]))
        middles.append(sum(feet + heels) / 4.0)
        print("bounce stance: hips %.0f deg, feet %s" % (np.degrees(angles[-1]), np.round(feet[0] - feet[1], 2)))
    clip.turn_around(angles[1] - angles[0])
    middle = np.mean([clip.position(bone + side).mean(axis=0) for bone in ("DEF-toe.", "DEF-foot.") for side in "LR"], axis=0)
    offset = middles[1] - middle
    offset[2] = 0.0
    clip.move_root(offset)
    # Both feet stand still, flat on the ground.
    ground = rig.rest[rig.index["DEF-toe.L"]][2, 3]
    height = np.mean([clip.position("DEF-toe." + side)[:, 2].mean() for side in "LR"]) - ground
    clip.move_root([0.0, 0.0, -height])
    for leg, side in ((mr.LEFT_LEG, "L"), (mr.RIGHT_LEG, "R")):
        foot, toe = leg[2], "DEF-toe." + side
        along = (clip.position(toe) - clip.position(foot)).mean(axis=0)
        rest = rig.rest[rig.index[toe]][:3, 3] - rig.rest[rig.index[foot]][:3, 3]
        turn = np.arctan2(along[1], along[0]) - np.arctan2(rest[1], rest[0])
        turn = mr.axis_rotation(np.array([[0.0, 0.0, 1.0]]), np.array([turn]))
        spot = clip.position(toe).mean(axis=0)
        spot[2] = ground
        for bone in (foot, toe):
            clip.set_rotation(bone, np.broadcast_to(turn @ rig.rest[rig.index[bone]][:3, :3], (count, 3, 3)))
        clip.reach(leg, clip.position(foot) + spot - clip.position(toe))
    clip.align_knees(*STANCE_KNEES)
    # The palm looks down on the ball, the fingers reach on from the forearm and hang while the ball is away.
    y = rig.rest[rig.index["DEF-hand.L"]][:3, :3].T
    knuckle, tip = (rig.rest[rig.index[bone]][:3, 3] for bone in ("DEF-f_middle.01.L", "DEF-f_middle.03.L"))
    palm = y @ (tip - knuckle)
    palm[1] = 0.0
    times = _times(clip)
    away = mr.smoothstep((times - BOUNCE_DROP + first + 0.06) / 0.08)
    away = away * (1.0 - mr.smoothstep((times - BOUNCE_CATCH + first + 0.1) / 0.1))
    fingers = clip.rotation("DEF-forearm.L")[:, :, 1].copy()
    fingers[:, 2] = np.maximum(fingers[:, 2], -0.75) * (1.0 - away) + fingers[:, 2] * away
    fingers[:, 2] -= BOUNCE_HAND_DROP * (away - 0.5)
    # The hand only nods: about the same axis even where the arm hangs straight down.
    ahead = mr.normalized(fingers.mean(axis=0) * [1.0, 1.0, 0.0])
    down = np.cross(fingers, np.cross(ahead, [0.0, 0.0, 1.0]))
    clip.set_rotation("DEF-hand.L", mr.frame(fingers, down) @ mr.frame([0.0, 1.0, 0.0], palm).T)
    racket = mr.frame(mr.to_blender(BOUNCE_RACKET), mr.to_blender([-1.0, 0.0, 0.0]))
    racket = racket @ mr.frame(mr.RACKET_SHAFT, mr.RACKET_NORMAL).T
    clip.set_rotation("DEF-hand.R", np.broadcast_to(racket, (count, 3, 3)))
    clip.limit_wrist()
    for name in ("DEF-hand.L", "DEF-hand.R"):
        clip.spread_forearm_twist(name)
    return clip


def _print_stats(name, clip, markers):
    line = "BUILT %-22s %.3f s  " % (name, (len(clip) - 1) / RATE)
    line += "  ".join("%s %.4f" % item for item in markers.items())
    if "hit" in markers:
        shaft, _ = clip.racket()
        head = mr.to_game(clip.position("DEF-hand.R")) + shaft * RACKET_REACH
        speed = np.linalg.norm(np.gradient(head, 1.0 / RATE, axis=0), axis=1)
        hit = int(round(markers["hit"] * RATE))
        near = slice(max(hit - 9, 0), hit + 1)
        line += "  contact %.2f m, lowest before %.2f m, 0.1 s after %.2f m, top speed %.1f m/s (%+.3f s), wrist %.0f deg" % (
            head[hit, 1],
            head[near, 1].min(),
            head[hit + 6, 1],
            speed[max(hit - 15, 0) : hit + 15].max(),
            (np.argmax(speed[max(hit - 15, 0) : hit + 15]) + max(hit - 15, 0) - hit) / RATE,
            clip.wrist_bend()[max(hit - 12, 0) : hit + 12].max(),
        )
    print(line)


if __name__ == "__main__":
    main()
