# Builds the player's strokes, split step, ready stance, waits and ball bounce as actions (NLA tracks)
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
# With player/stroke_versions.blend it builds the further versions of the strokes (VERSION_CAPTURES) instead, with
# player/stroke_versions_2.blend those of SECOND_VERSION_CAPTURES and with player/complete_strokes.blend those of
# COMPLETE_CAPTURES, with player/complete_strokes_2.blend those of SECOND_COMPLETE_CAPTURES and
# with player/defence_strokes.blend those of DEFENCE_CAPTURES and the footwork of STEPS.
#
# Then export them (export_player_assets.py). Their marker times are printed, for the game's
# scenes/player/animations/base_animations_import.tres.
#
# The capture shows the body and the arms, but neither the wrist nor the racket. The racket goes the way tracked
# in the video (player/mocap/rackets, see tools/mocap/track_racket.py). Where there is none (volleys, derived strokes)
# it is swung by keys (RACKET_SWINGS): in the forward swing the wrist lays back, so that the racket head drops
# below the hand and trails it (the lag), whips around to square at contact and brushes up and over
# after it. A slice comes down on the ball instead, its face open. A serve drops the racket behind the
# back, leads with its edge and pronates through the contact.

import os
import re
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
# Distance (m) from the wrist to the racket's sweet spot
RACKET_REACH = 0.52
# Distance (m) from the wrist to the racket's tip, and how high above the ground the tip stays
RACKET_LENGTH = 0.68
RACKET_CLEARANCE = 0.06
# Seconds the wrist takes from the finish it is tracked in to the clip's own
WRIST_RELEASE = 0.6

# Captured strokes: motion file, its stroke type, first and last frame and markers (s, from the video). A clip
# must end before the video cuts to the next shot, or the player jumps into another pose at its end.
CAPTURES = {
    "serve": ("djokovic_serve_1.npz", "serve", 0, None, 1.194, 1.275),
    "forehand": ("djokovic_forehand_2.npz", "forehand", 0, None, 1.325, 1.45),
    "backhand": ("djokovic_backhand_3.npz", "backhand", 0, None, 1.215, 1.362),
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
    "sinner_forehand_volley": ("sinner_forehand_volley_1.npz", "forehand_volley", 0, 32, 0.62, 0.70),
    "sinner_backhand_volley": ("sinner_backhand_volley_1.npz", "backhand_volley", 0, None, 0.48, 0.567),
    "sinner_backhand_slice": ("sinner_slice_1.npz", "slice", 0, None, 0.833, 0.933),
    "sinner_forehand_drop": ("sinner_forehand_drop_1.npz", "forehand_volley", 0, None, 0.717, 0.85),
    "zverev_forehand_volley": ("zverev_forehand_volley_1.npz", "forehand_volley", 0, None, 0.425, 0.492),
    "zverev_backhand_volley": ("zverev_backhand_volley_1.npz", "backhand_volley", 0, 49, 1.04, 1.145),
    "zverev_serve": ("zverev_serve_1.npz", "serve", 0, None, 1.353, 1.429),
    "medvedev_forehand": ("medvedev_forehand_1.npz", "forehand", 0, None, 0.815, 0.954),
    "medvedev_backhand": ("medvedev_backhand_1.npz", "backhand", 0, None, 1.200, 1.354),
    "medvedev_serve": ("medvedev_serve_1.npz", "serve", 0, None, 1.317, 1.405),
    "medvedev_backhand_slice": ("medvedev_slice_1.npz", "slice", 0, None, 0.955, 1.061),
    "medvedev_forehand_volley": ("medvedev_forehand_volley_1.npz", "forehand_volley", 0, None, 0.610, 0.686),
    "medvedev_backhand_volley": ("medvedev_backhand_volley_1.npz", "backhand_volley", 0, None, 0.465, 0.550),
    # Shelton is captured from mirrored footage: the game mirrors left-handed players (MirrorModifier)
    "alcaraz_forehand": ("alcaraz_forehand_1.npz", "forehand", 0, None, 1.183, 1.308),
    "alcaraz_backhand": ("alcaraz_backhand_1.npz", "backhand", 0, None, 1.133, 1.258),
    "alcaraz_serve": ("alcaraz_serve_1.npz", "serve", 0, None, 1.317, 1.408),
    "alcaraz_backhand_slice": ("alcaraz_slice_1.npz", "slice", 0, None, 0.867, 0.967),
    "alcaraz_forehand_volley": ("alcaraz_forehand_volley_1.npz", "forehand_volley", 0, None, 0.650, 0.733),
    "alcaraz_backhand_volley": ("alcaraz_backhand_volley_1.npz", "backhand_volley", 0, None, 0.617, 0.700),
    "shelton_forehand": ("shelton_forehand_1.npz", "forehand", 0, 92, 1.100, 1.233),
    "shelton_backhand": ("shelton_backhand_1.npz", "backhand", 0, None, 0.950, 1.083),
    "shelton_serve": ("shelton_serve_1.npz", "serve", 0, None, 1.283, 1.375),
    "shelton_forehand_volley": ("shelton_forehand_volley_1.npz", "forehand_volley", 0, None, 0.933, 1.008),
    "shelton_backhand_volley": ("shelton_backhand_volley_1.npz", "backhand_volley", 0, None, 0.617, 0.700),
    "fils_forehand": ("fils_forehand_1.npz", "forehand", 0, None, 0.767, 0.908),
    "fils_backhand": ("fils_backhand_1.npz", "backhand", 6, None, 0.683, 0.800),
    "fils_serve": ("fils_serve_1.npz", "serve", 0, None, 1.883, 1.975),
    "fils_backhand_slice": ("fils_slice_1.npz", "slice", 0, None, 0.867, 0.967),
    "cobolli_forehand": ("cobolli_forehand_1.npz", "forehand", 0, None, 0.767, 0.900),
    "cobolli_backhand": ("cobolli_backhand_1.npz", "backhand", 0, None, 0.833, 0.958),
    "cobolli_serve": ("cobolli_serve_1.npz", "serve", 0, None, 1.117, 1.208),
    "tiafoe_forehand": ("tiafoe_forehand_1.npz", "forehand", 0, None, 1.050, 1.192),
    "tiafoe_backhand": ("tiafoe_backhand_1.npz", "backhand", 0, None, 0.600, 0.717),
    "tiafoe_serve": ("tiafoe_serve_1.npz", "serve", 0, None, 1.083, 1.175),
    "fritz_forehand": ("fritz_forehand_1.npz", "forehand", 0, None, 0.900, 1.033),
    "fritz_backhand": ("fritz_backhand_1.npz", "backhand", 0, None, 0.917, 1.042),
}
# More versions of the strokes, each player's own: "<player>_<stroke>_2" is another capture of the same stroke. They
# are built into and exported from a file of their own (VERSION_FILE); so are the players who only have these.
VERSION_FILE = "stroke_versions.blend"
VERSION_CAPTURES = {
    "sinner_backhand_2": ("sinner_backhand_2.npz", "backhand", 0, None, 1.227, 1.367),
    "sinner_serve_2": ("sinner_serve_2.npz", "serve", 0, None, 0.942, 1.033),
    "alcaraz_forehand_2": ("alcaraz_forehand_2.npz", "forehand", 0, None, 1.167, 1.328),
    "alcaraz_backhand_2": ("alcaraz_backhand_2.npz", "backhand", 0, None, 0.750, 0.878),
    "alcaraz_serve_2": ("alcaraz_serve_2.npz", "serve", 0, None, 1.367, 1.458),
    "zverev_forehand_2": ("zverev_forehand_2.npz", "forehand", 0, None, 1.077, 1.217),
    "zverev_backhand_2": ("zverev_backhand_2.npz", "backhand", 0, None, 1.560, 1.700),
    "zverev_serve_2": ("zverev_serve_2.npz", "serve", 0, None, 1.183, 1.267),
    "shelton_forehand_2": ("shelton_forehand_2.npz", "forehand", 0, None, 1.310, 1.450),
    "shelton_backhand_2": ("shelton_backhand_2.npz", "backhand", 0, None, 0.907, 1.043),
    "shelton_serve_2": ("shelton_serve_2.npz", "serve", 0, None, 1.258, 1.350),
    "medvedev_forehand_2": ("medvedev_forehand_2.npz", "forehand", 0, None, 0.583, 0.705),
    "medvedev_backhand_2": ("medvedev_backhand_2.npz", "backhand", 0, None, 1.077, 1.217),
    "medvedev_serve_2": ("medvedev_serve_2.npz", "serve", 0, None, 1.083, 1.167),
    "cobolli_forehand_2": ("cobolli_forehand_2.npz", "forehand", 0, None, 0.983, 1.117),
    "cobolli_backhand_2": ("cobolli_backhand_2.npz", "backhand", 0, None, 0.983, 1.117),
    "cobolli_serve_2": ("cobolli_serve_2.npz", "serve", 0, None, 1.042, 1.133),
    "djokovic_forehand_2": ("djokovic_forehand_3.npz", "forehand", 0, None, 0.933, 1.073),
    "djokovic_backhand_2": ("djokovic_backhand_2.npz", "backhand", 0, None, 0.833, 0.983),
    "djokovic_serve_2": ("djokovic_serve_2.npz", "serve", 0, None, 1.158, 1.250),
    "tiafoe_forehand_2": ("tiafoe_forehand_2.npz", "forehand", 0, None, 0.950, 1.078),
    "tiafoe_backhand_2": ("tiafoe_backhand_2.npz", "backhand", 0, None, 0.767, 0.908),
    "tiafoe_serve_2": ("tiafoe_serve_2.npz", "serve", 0, None, 1.225, 1.317),
    "auger_forehand": ("auger_forehand_1.npz", "forehand", 0, None, 0.683, 0.845),
    "auger_forehand_2": ("auger_forehand_2.npz", "forehand", 0, None, 0.793, 0.933),
    "auger_backhand": ("auger_backhand_1.npz", "backhand", 0, None, 0.950, 1.108),
    "auger_backhand_2": ("auger_backhand_2.npz", "backhand", 0, None, 0.497, 0.633),
    "auger_backhand_slice": ("auger_slice_1.npz", "slice", 0, None, 0.733, 0.833),
    "auger_serve": ("auger_serve_1.npz", "serve", 0, None, 1.500, 1.592),
    "auger_serve_2": ("auger_serve_2.npz", "serve", 0, None, 1.142, 1.233),
    "deminaur_backhand": ("deminaur_backhand_1.npz", "backhand", 0, None, 0.650, 0.800),
    "deminaur_backhand_2": ("deminaur_backhand_2.npz", "backhand", 0, None, 0.917, 1.058),
    "deminaur_serve": ("deminaur_serve_2.npz", "serve", 0, None, 1.267, 1.358),
    # Slow motion filmed beside the court: these show the racket in every picture and the stroke until the ready position
    "federer_forehand": ("federer_forehand_1.npz", "forehand", 0, None, 1.153, 1.288),
    "federer_serve": ("federer_serve_2.npz", "serve", 0, None, 1.281, 1.364),
}
# The same in another file, so that each stays small enough to be exported: the strokes of the next ten players, the
# last versions of the top ten's and the running strokes.
SECOND_VERSION_FILE = "stroke_versions_2.blend"
SECOND_VERSION_CAPTURES = {
    # Hit at a run, by whoever plays (Murray's)
    "running_forehand": ("running_forehand_1.npz", "forehand", 0, None, 0.433, 0.567),
    "running_backhand": ("running_backhand_1.npz", "backhand", 17, None, 0.383, 0.523),
    "mensik_forehand": ("mensik_forehand_1.npz", "forehand", 0, None, 1.475, 1.608),
    "mensik_backhand": ("mensik_backhand_1.npz", "backhand", 0, None, 1.018, 1.158),
    "mensik_serve": ("mensik_serve_1.npz", "serve", 0, None, 1.200, 1.292),
    "mensik_backhand_slice": ("mensik_slice_1.npz", "slice", 0, None, 0.800, 0.935),
    "lehecka_forehand": ("lehecka_forehand_1.npz", "forehand", 0, None, 1.180, 1.313),
    "paul_backhand_slice": ("paul_slice_1.npz", "slice", 0, None, 0.770, 0.900),
    "mensik_backhand_2": ("mensik_backhand_2.npz", "backhand", 0, None, 0.783, 0.917),
    "fils_forehand_2": ("fils_forehand_2.npz", "forehand", 0, 99, 0.550, 0.680),
    "fritz_backhand_2": ("fritz_backhand_2.npz", "backhand", 0, None, 0.930, 1.063),
    "paul_serve_2": ("paul_serve_2.npz", "serve", 0, None, 1.280, 1.375),
    "paul_backhand": ("paul_backhand_1.npz", "backhand", 0, None, 0.700, 0.833),
    "mensik_serve_2": ("mensik_serve_2.npz", "serve", 0, None, 1.940, 2.033),
    "paul_serve": ("paul_serve_1.npz", "serve", 0, None, 1.230, 1.325),
    "tien_forehand": ("tien_forehand_1.npz", "forehand", 0, None, 0.985, 1.117),
    "tien_backhand": ("tien_backhand_1.npz", "backhand", 0, None, 0.950, 1.083),
    "cerundolo_forehand": ("cerundolo_forehand_1.npz", "forehand", 0, None, 0.917, 1.050),
    "cerundolo_backhand": ("cerundolo_backhand_1.npz", "backhand", 0, None, 1.040, 1.175),
    "lehecka_serve": ("lehecka_serve_1.npz", "serve", 0, None, 1.320, 1.417),
    "tien_forehand_2": ("tien_forehand_2.npz", "forehand", 0, None, 0.960, 1.092),
    "tien_backhand_2": ("tien_backhand_2.npz", "backhand", 0, None, 1.067, 1.200),
    "paul_backhand_2": ("paul_backhand_2.npz", "backhand", 0, None, 1.133, 1.265),
    "cerundolo_forehand_2": ("cerundolo_forehand_2.npz", "forehand", 0, None, 1.000, 1.133),
    "fils_forehand_3": ("fils_forehand_3.npz", "forehand", 0, None, 1.213, 1.345),
    "fritz_backhand_3": ("fritz_backhand_3.npz", "backhand", 0, None, 1.150, 1.283),
    "nakashima_forehand": ("nakashima_forehand_1.npz", "forehand", 0, None, 0.975, 1.108),
    "nakashima_forehand_2": ("nakashima_forehand_2.npz", "forehand", 0, None, 0.975, 1.108),
    "nakashima_backhand": ("nakashima_backhand_1.npz", "backhand", 0, None, 1.030, 1.163),
    "fils_backhand_2": ("fils_backhand_2.npz", "backhand", 0, None, 1.060, 1.195),
    "vacherot_serve_2": ("vacherot_serve_2.npz", "serve", 6, 84, 2.110, 2.200),
    "nakashima_backhand_2": ("nakashima_backhand_2.npz", "backhand", 0, None, 0.767, 0.900),
    "paul_forehand": ("paul_forehand_1.npz", "forehand", 0, None, 1.100, 1.233),
    "paul_forehand_2": ("paul_forehand_2.npz", "forehand", 0, None, 0.567, 0.700),
    "fritz_forehand_2": ("fritz_forehand_2.npz", "forehand", 0, None, 0.957, 1.090),
    "vacherot_forehand": ("vacherot_forehand_1.npz", "forehand", 0, None, 0.808, 0.942),
    "cerundolo_serve": ("cerundolo_serve_1.npz", "serve", 0, None, 1.660, 1.755),
    "cerundolo_serve_2": ("cerundolo_serve_2.npz", "serve", 0, None, 1.522, 1.617),
    "vacherot_forehand_2": ("vacherot_forehand_2.npz", "forehand", 0, None, 0.667, 0.800),
    "vacherot_backhand": ("vacherot_backhand_1.npz", "backhand", 0, None, 1.217, 1.350),
    "vacherot_backhand_2": ("vacherot_backhand_2.npz", "backhand", 0, None, 1.100, 1.233),
    "lehecka_backhand": ("lehecka_backhand_1.npz", "backhand", 0, None, 1.007, 1.140),
    "tien_serve": ("tien_serve_1.npz", "serve", 0, None, 1.050, 1.145),
    "lehecka_serve_2": ("lehecka_serve_2.npz", "serve", 0, None, 1.702, 1.797),
    "lehecka_forehand_2": ("lehecka_forehand_2.npz", "forehand", 0, None, 1.360, 1.493),
    "tien_serve_2": ("tien_serve_2.npz", "serve", 0, None, 0.980, 1.075),
    "vacherot_serve": ("vacherot_serve_1.npz", "serve", 40, 97, 1.405, 1.500),
    "nakashima_serve": ("nakashima_serve_1.npz", "serve", 0, None, 1.192, 1.287),
}
# Strokes there is no footage of: the captured stroke whose body they have, and the share of its speed they are
# swung at. The racket goes the way of their own stroke (RACKET_SWINGS).
DERIVED = {
    "forehand_drop": ("forehand_volley", 0.7),
    "sinner_backhand_drop": ("sinner_backhand_slice", 0.8),
    "zverev_backhand_drop": ("zverev_backhand_volley", 0.8),
    "zverev_forehand_drop": ("zverev_forehand_volley", 0.7),
    "medvedev_backhand_drop": ("medvedev_backhand_slice", 0.8),
    "medvedev_forehand_drop": ("medvedev_forehand_volley", 0.7),
    "alcaraz_backhand_drop": ("alcaraz_backhand_slice", 0.8),
    "alcaraz_forehand_drop": ("alcaraz_forehand_volley", 0.7),
    "shelton_backhand_drop": ("shelton_backhand_volley", 0.8),
    "shelton_forehand_drop": ("shelton_forehand_volley", 0.7),
    "fils_backhand_drop": ("fils_backhand_slice", 0.8),
    "mensik_backhand_drop": ("mensik_backhand_slice", 0.8),
    "paul_backhand_drop": ("paul_backhand_slice", 0.8),
}
# Strokes with a racket swing and heights of their own: "<player>_<stroke>" and "<stroke>_closed" have those of
# the stroke
PLAYERS = (
    "djokovic", "sinner", "zverev", "medvedev", "alcaraz", "shelton", "fils", "cobolli", "tiafoe", "fritz", "jodar",
    "dimitrov", "auger", "deminaur", "federer", "running",
    "mensik",
    "lehecka",
    "paul",
    "tien",
    "cerundolo",
    "nakashima", "vacherot",
    "nadal", "fonseca", "michelsen", "moutet", "bublik", "rublev", "ruud", "musetti", "khachanov", "mannarino", "wawrinka",
    "shapovalov", "tsitsipas", "giron", "berrettini", "norrie", "zandschulp", "hurkacz", "korda",
)
# The end of the name of a stroke's second, third ... version
VERSION_SUFFIX = re.compile(r"_\d$")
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
    "medvedev_serve": -15.0,
    "alcaraz_forehand": 24.0,
    "alcaraz_backhand": -45.0,
    "cobolli_forehand": 55.0,
    "fils_forehand": 78.0,
    "fils_backhand": -95.0,
    "tiafoe_forehand": -12.0,
    "tiafoe_backhand": -35.0,
    "fritz_forehand": 20.0,
    "shelton_forehand": 12.0,
    "shelton_forehand_volley": -20.0,
    "shelton_backhand_volley": 25.0,
    "jodar_forehand": 9.0,
    "alcaraz_backhand_slice": 65.0,
    "fils_backhand_slice": 85.0,
    "alcaraz_serve": -20.0,
    "jodar_serve": 0.0,
    "dimitrov_backhand_one_handed": -62.0,
    "auger_forehand_2": 22.0,
    "auger_backhand": -4.0,
    "auger_backhand_2": -50.0,
    "auger_backhand_slice": 72.0,
    "auger_serve": -18.0,
    "deminaur_forehand": 20.0,
    "deminaur_backhand": -36.0,
    "deminaur_serve": 16.0,
    "deminaur_serve_2": 12.0,
    "sinner_forehand_2": 19.0,
    "sinner_backhand_2": 16.0,
    "sinner_serve_2": 2.0,
    "alcaraz_forehand_2": 38.0,
    "alcaraz_backhand_2": -41.0,
    "zverev_forehand_2": 18.0,
    "auger_forehand": 37.0,
    "alcaraz_serve_2": -8.0,
    "zverev_serve_2": -22.0,
    "shelton_forehand_2": 54.0,
    "shelton_backhand_2": 6.0,
    "shelton_serve_2": -10.0,
    "shelton_backhand_slice": 100.0,
    "medvedev_forehand_2": 60.0,
    "medvedev_backhand_2": -8.0,
    "medvedev_serve_2": -14.0,
    "cobolli_forehand_2": 40.0,
    "cobolli_backhand_2": 21.0,
    "cobolli_serve_2": -30.0,
    "cobolli_backhand_slice": 46.0,
    "cobolli_backhand_slice_2": 99.0,
    "djokovic_forehand_2": 66.0,
    "djokovic_backhand_2": -4.0,
    "djokovic_serve_2": 14.0,
    "tiafoe_forehand_2": 14.0,
    "tiafoe_backhand_2": -10.0,
    "tiafoe_serve_2": -25.0,
    "deminaur_forehand_2": 18.0,
    "deminaur_forehand_3": 64.0,
    "federer_backhand_one_handed": -81.0,
    "federer_backhand_slice": 100.0,
    "medvedev_forehand_4": 87.0,
    "running_forehand": 82.0,
    "running_backhand": -8.0,
    "running_forehand_2": 14.0,
    "running_forehand_3": 40.0,
    "running_forehand_4": 24.0,
    "mensik_forehand": 49.0,
    "mensik_backhand": -51.0,
    "mensik_serve": -20.0,
    "mensik_backhand_slice": 50.0,
    "lehecka_forehand": 56.0,
    "paul_backhand_slice": 77.0,
    "mensik_backhand_2": 6.0,
    "fils_forehand_2": 78.0,
    "fritz_backhand_2": -8.0,
    "paul_serve_2": -28.0,
    "paul_backhand": -24.0,
    "mensik_serve_2": -28.0,
    "paul_serve": -28.0,
    "tien_forehand": -22.0,
    "tien_backhand": -22.0,
    "cerundolo_forehand": 36.0,
    "cerundolo_backhand": -58.0,
    "lehecka_serve": -2.0,
    "fritz_serve_2": 5.0,
    "tien_forehand_2": -12.0,
    "tien_backhand_2": -2.0,
    "paul_backhand_2": -1.0,
    "cerundolo_forehand_2": 18.0,
    "fils_forehand_3": -22.0,
    "fritz_backhand_3": -9.0,
    "nakashima_forehand": 56.0,
    "nakashima_forehand_2": 38.0,
    "nakashima_backhand": -6.0,
    "fils_backhand_2": -8.0,
    "jodar_forehand_2": 20.0,
    "vacherot_serve_2": -36.0,
    "nakashima_backhand_2": -4.0,
    "paul_forehand": 44.0,
    "paul_forehand_2": 71.0,
    "fritz_forehand_2": 24.0,
    "vacherot_forehand": 9.0,
    "cerundolo_serve": -2.0,
    "cerundolo_serve_2": -1.0,
    "vacherot_forehand_2": 24.0,
    "vacherot_backhand": -26.0,
    "vacherot_backhand_2": -28.0,
    "lehecka_backhand": 35.0,
    "tien_serve": 8.0,
    "lehecka_serve_2": -20.0,
    "lehecka_forehand_2": -24.0,
    "tien_serve_2": 16.0,
    "vacherot_serve": -25.0,
    "nakashima_serve": -16.0,
    "jodar_serve_2": -5.0,
    "sinner_serve": -4.0,
    "fritz_serve": 6.0,
    "zverev_backhand_slice": 18.0,
    "jodar_backhand": -23.0,
    "jodar_backhand_slice": 66.0,
    "nadal_forehand": 12.0,
    "nadal_backhand": -7.0,
    "nadal_serve": -19.0,
    "fonseca_forehand": 13.0,
    "fonseca_backhand": -8.0,
    "fonseca_serve": 9.0,
    "michelsen_forehand": 22.0,
    "moutet_forehand": 55.0,
    "moutet_backhand": -9.0,
    "moutet_serve": 8.0,
    "dimitrov_forehand": 20.0,
    "dimitrov_serve": -9.0,
    "bublik_forehand": 11.0,
    "bublik_backhand": -8.0,
    "bublik_serve": 7.0,
    "rublev_forehand": 43.0,
    "rublev_backhand": -4.0,
    "ruud_backhand": 21.0,
    "ruud_serve": -20.0,
    "musetti_forehand": 7.0,
    "musetti_backhand_slice": 81.0,
    "musetti_serve": 13.0,
    "khachanov_forehand": 21.0,
    "khachanov_backhand": -10.0,
    "khachanov_serve": 33.0,
    "mannarino_backhand": 18.0,
    "mannarino_serve": 19.0,
    "wawrinka_forehand": 37.0,
    "wawrinka_backhand_one_handed": 5.0,
    "wawrinka_serve": -8.0,
    "shapovalov_forehand": 6.0,
    "shapovalov_serve": 21.0,
    "tsitsipas_forehand": 20.0,
    "tsitsipas_backhand_one_handed": -7.0,
    "tsitsipas_serve": 5.0,
    "giron_forehand": 11.0,
    "giron_backhand": -63.0,
    "giron_serve": 4.0,
    "berrettini_forehand": -22.0,
    "berrettini_backhand": -8.0,
    "berrettini_serve": -4.0,
    "norrie_forehand": 15.0,
    "norrie_backhand": 11.0,
    "norrie_serve": -9.0,
    "zandschulp_backhand": -46.0,
    "zandschulp_serve": -19.0,
    "hurkacz_backhand": -9.0,
    "korda_forehand": -5.0,
    "korda_backhand": -9.0,
    "korda_serve": 5.0,
    "zverev_backhand_3": 8.0,
    "zverev_forehand_3": 58.0,
    "sinner_backhand_3": -14.0,
    "medvedev_backhand_3": -14.0,
    "alcaraz_backhand_3": -4.0,
    "shelton_backhand_3": 19.0,
    "shelton_forehand_3": 43.0,
    "alcaraz_forehand_3": 59.0,
    "djokovic_forehand_3": 5.0,
    "mensik_forehand_3": 25.0,
    "djokovic_backhand_3": -28.0,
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
    "medvedev_forehand": (0.35, 0.0),
    "medvedev_backhand": (0.35, 0.0),
    "medvedev_backhand_slice": (0.35, 0.0),
    "alcaraz_forehand": (0.35, 0.0),
    "alcaraz_backhand": (0.35, 0.0),
    "shelton_forehand": (0.35, 0.0),
    "shelton_backhand": (0.35, 0.0),
    "fils_forehand": (0.35, 0.0),
    "fils_backhand": (0.35, 0.0),
    "cobolli_forehand": (0.35, 0.0),
    "cobolli_backhand": (0.35, 0.0),
    "tiafoe_forehand": (0.35, 0.0),
    "tiafoe_backhand": (0.35, 0.0),
    "fritz_forehand": (0.35, 0.0),
    "fritz_backhand": (0.35, 0.0),
    "jodar_forehand": (0.25, 0.00),
    "jodar_backhand": (0.25, 0.00),
    "alcaraz_backhand_slice": (0.35, 0.0),
    "fils_backhand_slice": (0.35, 0.0),
    "dimitrov_backhand_one_handed": (0.25, 0.00),
    "sinner_forehand_2": (0.25, 0.00),
    "sinner_backhand_2": (0.35, 0.00),
    "alcaraz_forehand_2": (0.35, 0.00),
    "alcaraz_backhand_2": (0.35, 0.00),
    "zverev_forehand_2": (0.35, 0.00),
    "zverev_backhand_2": (0.35, 0.00),
    "shelton_forehand_2": (0.35, 0.00),
    "shelton_backhand_2": (0.35, 0.00),
    "medvedev_forehand_2": (0.36, 0.02),
    "medvedev_forehand_4": (0.25, 0.00),
    "medvedev_backhand_2": (0.35, 0.00),
    "cobolli_forehand_2": (0.35, 0.00),
    "cobolli_backhand_2": (0.35, 0.00),
    "cobolli_backhand_slice": (0.35, 0.00),
    "cobolli_backhand_slice_2": (0.35, 0.00),
    "djokovic_forehand_2": (0.35, 0.00),
    "djokovic_backhand_2": (0.35, 0.00),
    "tiafoe_forehand_2": (0.35, 0.00),
    "tiafoe_backhand_2": (0.35, 0.00),
    "auger_forehand": (0.35, 0.00),
    "auger_forehand_2": (0.35, 0.00),
    "auger_backhand": (0.35, 0.00),
    "auger_backhand_2": (0.38, 0.10),
    "auger_backhand_slice": (0.35, 0.00),
    "deminaur_forehand": (0.25, 0.00),
    "deminaur_forehand_2": (0.25, 0.00),
    "deminaur_forehand_3": (0.25, 0.00),
    "deminaur_backhand": (0.35, 0.00),
    "deminaur_backhand_2": (0.35, 0.00),
    "federer_forehand": (0.35, 0.00),
    "federer_backhand_one_handed": (0.25, 0.00),
    "federer_backhand_slice": (0.25, 0.00),
    "running_forehand": (0.35, 0.25),
    "running_backhand": (0.35, 0.30),
    "mensik_forehand": (0.35, 0.00),
    "mensik_backhand": (0.35, 0.00),
    "mensik_backhand_slice": (0.35, 0.00),
    "lehecka_forehand": (0.35, 0.00),
    "paul_backhand_slice": (0.35, 0.00),
    "mensik_backhand_2": (0.35, 0.00),
    "fils_forehand_2": (0.35, 0.00),
    "fritz_backhand_2": (0.35, 0.00),
    "paul_backhand": (0.35, 0.00),
    "tien_forehand": (0.35, 0.00),
    "tien_backhand": (0.35, 0.00),
    "cerundolo_forehand": (0.35, 0.00),
    "cerundolo_backhand": (0.35, 0.00),
    "tien_forehand_2": (0.35, 0.00),
    "tien_backhand_2": (0.35, 0.00),
    "paul_backhand_2": (0.35, 0.00),
    "cerundolo_forehand_2": (0.35, 0.00),
    "fils_forehand_3": (0.35, 0.00),
    "fritz_backhand_3": (0.35, 0.00),
    "nakashima_forehand": (0.35, 0.00),
    "nakashima_forehand_2": (0.35, 0.00),
    "nakashima_backhand": (0.35, 0.00),
    "fils_backhand_2": (0.35, 0.00),
    "jodar_forehand_2": (0.25, 0.00),
    "nakashima_backhand_2": (0.35, 0.00),
    "paul_forehand": (0.35, 0.00),
    "paul_forehand_2": (0.35, 0.00),
    "fritz_forehand_2": (0.35, 0.00),
    "vacherot_forehand": (0.35, 0.00),
    "vacherot_forehand_2": (0.35, 0.00),
    "vacherot_backhand": (0.35, 0.00),
    "vacherot_backhand_2": (0.35, 0.00),
    "lehecka_backhand": (0.35, 0.00),
    "lehecka_forehand_2": (0.35, 0.00),
    "shelton_backhand_slice": (0.35, 0.00),
    "zverev_backhand_slice": (0.25, 0.00),
    "jodar_backhand_slice": (0.25, 0.00),
    "nadal_forehand": (0.25, 0.00),
    "nadal_backhand": (0.25, 0.00),
    "fonseca_forehand": (0.25, 0.00),
    "fonseca_backhand": (0.25, 0.00),
    "michelsen_forehand": (0.25, 0.00),
    "michelsen_backhand": (0.25, 0.00),
    "moutet_forehand": (0.25, 0.00),
    "moutet_backhand": (0.25, 0.00),
    "dimitrov_forehand": (0.25, 0.00),
    "bublik_forehand": (0.25, 0.00),
    "bublik_backhand": (0.25, 0.00),
    "rublev_forehand": (0.25, 0.00),
    "rublev_backhand": (0.25, 0.00),
    "ruud_forehand": (0.25, 0.00),
    "ruud_backhand": (0.25, 0.00),
    "musetti_forehand": (0.25, 0.00),
    "musetti_backhand_one_handed": (0.25, 0.00),
    "musetti_backhand_slice": (0.25, 0.00),
    "khachanov_forehand": (0.25, 0.00),
    "khachanov_backhand": (0.25, 0.00),
    "mannarino_forehand": (0.25, 0.00),
    "mannarino_backhand": (0.25, 0.00),
    "wawrinka_forehand": (0.25, 0.00),
    "wawrinka_backhand_one_handed": (0.25, 0.00),
    "shapovalov_forehand": (0.25, 0.00),
    "shapovalov_backhand_one_handed": (0.25, 0.00),
    "tsitsipas_forehand": (0.25, 0.00),
    "tsitsipas_backhand_one_handed": (0.25, 0.00),
    "giron_forehand": (0.25, 0.00),
    "giron_backhand": (0.25, 0.00),
    "berrettini_forehand": (0.25, 0.00),
    "berrettini_backhand": (0.25, 0.00),
    "norrie_forehand": (0.25, 0.00),
    "norrie_backhand": (0.25, 0.00),
    "zandschulp_forehand": (0.25, 0.00),
    "zandschulp_backhand": (0.25, 0.00),
    "hurkacz_forehand": (0.25, 0.00),
    "hurkacz_backhand": (0.25, 0.00),
    "korda_forehand": (0.25, 0.00),
    "korda_backhand": (0.25, 0.00),
    "zverev_backhand_3": (0.25, 0.00),
    "sinner_backhand_3": (0.25, 0.00),
    "medvedev_backhand_3": (0.25, 0.00),
    "alcaraz_backhand_3": (0.25, 0.00),
    "shelton_backhand_3": (0.25, 0.00),
    "djokovic_backhand_3": (0.25, 0.00),
    "zverev_forehand_3": (0.25, 0.00),
    "mensik_backhand_3": (0.25, 0.00),
    "alcaraz_forehand_3": (0.25, 0.00),
    "djokovic_forehand_3": (0.25, 0.00),
    "shelton_forehand_3": (0.25, 0.00),
    "mensik_forehand_3": (0.25, 0.00),
}
# Strokes hit at a run: the game moves the player, so all the way they cover is taken out of the clip and the legs run on
# the spot. What sways faster than this (s) stays.
RUNNING = (
    "running_forehand",
    "running_forehand_2",
    "running_forehand_3",
    "running_forehand_4",
    "running_backhand",
    "running_backhand_2",
)
RUNNING_SWAY = 0.25
# Farthest (m) the player steps from where a clip begins until contact: the game plays the clips in place, and
# what a stroke travels has to come back in its follow-through.
MAX_STEP = 0.35
# The same for SECOND_COMPLETE_CAPTURES, some of which show a whole run-up: farther than this (m), the game's own steps bring
# the player to the ball
MAX_RUN_UP = 0.5
# Captures only other strokes learn from: an older one of Federer's serve that runs until he has landed and come back up.
MODEL_CAPTURES = {
    "federer_serve_0": ("federer_serve_1.npz", "serve", 0, None, 1.640, 1.720),
}
MODEL_SERVES = {"federer_serve_0": (0.507, (1.573, 1.920))}
# A stroke goes on after contact until the player is back in the ready position: the racket swings out, the weight goes
# over onto the front foot, the back foot comes through and the player recovers. Most videos cut earlier. Those strokes
# go on like the stroke here of the same kind, whose video shows all of it: from the pose most alike (within
# FOLLOW_SEARCH (s) of the same time after contact), over FOLLOW_BLEND (s).
FOLLOW_THROUGHS = {
    "forehand": "federer_forehand",
    "backhand": "backhand",
    "backhand_one_handed": "federer_backhand_one_handed",
    "backhand_slice": "federer_backhand_slice",
    "serve": "federer_serve_0",
}
# Seconds after contact a stroke is complete at, and those a capture's own follow-through is kept for at most
FOLLOW_TIME = 1.1
FOLLOW_SEARCH = 0.25
# Seconds after contact a capture is left at for the other follow-through, where its own goes wrong (the hands end up at
# the neck, and the racket would go through the shoulder)
FOLLOW_CUTS = {
    "zverev_backhand": 0.0,
    "fils_backhand": 0.12,
    "auger_backhand": 0.12,
    "deminaur_backhand": 0.12,
    "tiafoe_backhand": 0.12,
    "shelton_backhand_2": 0.12,
    "djokovic_backhand_closed": 0.12,
    "nakashima_backhand": 0.0,
}
# Volleys, drop shots and running strokes stop soon after contact: they go over into the ready stance until this many seconds after it.
RECOVER_TIME = 0.9
FOLLOW_BLEND = 0.25
# Strokes that end as captured, with the racket swung by keys of their own: Medvedev finishes his forehand high over
# the head and lets it go from there, without a follow-through around the body; so does whoever hits one at a run.
AS_CAPTURED = {
    "medvedev_forehand": "forehand_high",
    "medvedev_forehand_2": "forehand_high",
    "running_forehand": "forehand_high",
    "vacherot_forehand_2": "forehand_high",
}
# Seconds after contact a serve ends at, landed and with the racket down across the body, and the seconds before that
# in which it comes to rest: from there the game takes the player into whatever comes next.
SERVE_END = 0.52
SERVE_REST = 0.2
# Serves whose video shows the recovery, too, end later: some 0.3 s after the back foot has come down, as the game leaves a
# clip 0.2 s before its end.
SERVE_ENDS = {
    "jodar_serve": 0.85,
    "jodar_serve_2": 0.82,
    "deminaur_serve_2": 0.80,
    "fritz_serve": 0.95,
    "fritz_serve_2": 0.95,
    "sinner_serve": 0.85,
    "nadal_serve": 0.90,
    "fonseca_serve": 1.00,
    "michelsen_serve": 0.87,
    "moutet_serve": 0.83,
    "dimitrov_serve": 0.90,
    "bublik_serve": 1.13,
    "rublev_serve": 1.03,
    "ruud_serve": 0.95,
    "musetti_serve": 0.92,
    "khachanov_serve": 0.90,
    "mannarino_serve": 0.87,
    "wawrinka_serve": 0.90,
    "shapovalov_serve": 0.92,
    "tsitsipas_serve": 1.00,
    "giron_serve": 0.92,
    "berrettini_serve": 0.85,
    "norrie_serve": 0.88,
    "zandschulp_serve": 0.95,
    "hurkacz_serve": 0.85,
    "korda_serve": 0.90,
}
FOLLOW_BONES = (
    "DEF-spine", "DEF-spine.001", "DEF-spine.003", "DEF-upper_arm.R", "DEF-upper_arm.L", "DEF-forearm.R", "DEF-forearm.L",
)
# The way the player went into the ball is taken back while they recover, from this many seconds after contact on
# (before, the weight is still going forward). A serve and a stroke that ends as captured end sooner: there the game
# lets the player go on from where they are.
COME_BACK_FROM = 0.35
# The serves: seconds the ball leaves the tossing hand at, and the server takes off and lands at in the video:
# the capture keeps the feet on the ground. The time in the air gives the jump's height; the toes point down by
# SERVE_JUMP_POINT (degrees) at its top.
SERVES = {
    "serve": (0.325, (1.125, 1.45)),
    "zverev_serve": (0.329, (1.301, 1.573)),
    "medvedev_serve": (0.275, (1.275, 1.592)),
    "alcaraz_serve": (0.517, (1.283, 1.617)),
    "shelton_serve": (0.533, (1.242, 1.567)),
    "fils_serve": (0.700, (1.858, 2.183)),
    "cobolli_serve": (0.400, (1.125, 1.400)),
    "tiafoe_serve": (0.200, (1.083, 1.350)),
}
VERSION_SERVES = {
    "sinner_serve_2": (0.208, (0.933, 1.200)),
    "alcaraz_serve_2": (0.417, (1.333, 1.667)),
    "zverev_serve_2": (0.317, (1.167, 1.467)),
    "shelton_serve_2": (0.550, (1.250, 1.550)),
    "medvedev_serve_2": (0.150, (1.083, 1.367)),
    "cobolli_serve_2": (0.325, (1.050, 1.333)),
    "djokovic_serve_2": (0.333, (1.167, 1.450)),
    "tiafoe_serve_2": (0.367, (1.233, 1.533)),
    "auger_serve": (0.550, (1.483, 1.750)),
    "auger_serve_2": (0.283, (1.150, 1.433)),
    "deminaur_serve": (0.333, (1.267, 1.600)),
    "federer_serve": (0.481, (1.276, 1.586)),
}
SECOND_VERSION_SERVES = {
    "mensik_serve": (0.400, (1.133, 1.417)),
    "paul_serve_2": (0.490, (1.267, 1.525)),
    "mensik_serve_2": (1.150, (1.867, 2.230)),
    "paul_serve": (0.430, (1.217, 1.510)),
    "lehecka_serve": (0.370, (1.267, 1.590)),
    "vacherot_serve_2": (1.233, (2.060, 2.360)),
    "cerundolo_serve": (0.633, (1.600, 1.900)),
    "cerundolo_serve_2": (0.417, (1.467, 1.767)),
    "tien_serve": (0.225, (1.050, 1.333)),
    "lehecka_serve_2": (0.950, (1.683, 2.000)),
    "tien_serve_2": (0.117, (0.967, 1.217)),
    "vacherot_serve": (0.567, (1.350, 1.667)),
    "nakashima_serve": (0.217, (1.150, 1.400)),
}

# Strokes whose video shows all of it sharply, from the take-back to the recovery, in a file of their own again: they end as
# captured, their racket goes the way it does in that video, not the one of RACKET_REFERENCES, and the wrist works like in
# it, too, unless WRIST_MODELS names the stroke.
COMPLETE_FILE = "complete_strokes.blend"
COMPLETE_CAPTURES = {
    "medvedev_forehand_4": ("medvedev_forehand_5.npz", "forehand", 18, None, 0.825, 0.958),
    "cobolli_backhand_slice": ("cobolli_slice_1.npz", "slice", 0, None, 1.100, 1.208),
    "cobolli_backhand_slice_2": ("cobolli_slice_2.npz", "slice", 0, None, 0.933, 1.033),
    "shelton_backhand_slice": ("shelton_slice_1.npz", "slice", 0, None, 1.077, 1.177),
    "federer_backhand_slice": ("federer_slice_3.npz", "slice", 6, None, 0.900, 1.000),
    "federer_backhand_one_handed": ("federer_backhand_4.npz", "backhand", 8, None, 0.745, 0.878),
    "sinner_serve": ("sinner_serve_3.npz", "serve", 0, None, 1.080, 1.175),
    "sinner_forehand_2": ("sinner_forehand_3.npz", "forehand", 12, None, 0.925, 1.058),
    "dimitrov_backhand_one_handed": ("dimitrov_backhand_2.npz", "backhand", 4, None, 0.717, 0.850),
    "fritz_serve": ("fritz_serve_3.npz", "serve", 0, None, 1.192, 1.287),
    "deminaur_serve_2": ("deminaur_serve_3.npz", "serve", 14, None, 1.260, 1.355),
    "zverev_backhand_slice": ("zverev_slice_1.npz", "slice", 3, None, 0.633, 0.733),
    "deminaur_forehand": ("deminaur_forehand_4.npz", "forehand", 12, None, 0.908, 1.042),
    "jodar_forehand": ("jodar_forehand_3.npz", "forehand", 22, None, 0.883, 1.017),
    "jodar_backhand": ("jodar_backhand_3.npz", "backhand", 4, None, 0.767, 0.900),
    "jodar_serve": ("jodar_serve_3.npz", "serve", 14, None, 1.397, 1.492),
    "deminaur_forehand_2": ("deminaur_forehand_5.npz", "forehand", 18, None, 0.845, 0.978),
    "jodar_backhand_slice": ("jodar_slice_1.npz", "slice", 12, None, 0.750, 0.850),
    "jodar_serve_2": ("jodar_serve_4.npz", "serve", 10, None, 1.472, 1.567),
    "fritz_serve_2": ("fritz_serve_4.npz", "serve", 0, None, 1.298, 1.393),
    "deminaur_forehand_3": ("deminaur_forehand_6.npz", "forehand", 24, None, 0.917, 1.050),
    "jodar_forehand_2": ("jodar_forehand_5.npz", "forehand", 8, None, 0.804, 0.937),
}
COMPLETE_SERVES = {
    "sinner_serve": (0.425, (1.017, 1.350)),
    "fritz_serve": (0.280, (1.120, 1.420)),
    "deminaur_serve_2": (0.383, (1.183, 1.550)),
    "jodar_serve": (0.383, (1.317, 1.650)),
    "jodar_serve_2": (0.408, (1.408, 1.700)),
    "fritz_serve_2": (0.440, (1.235, 1.480)),
}
# More of them, in a second file: Blender needs much memory for a big one
SECOND_COMPLETE_FILE = "complete_strokes_2.blend"
SECOND_COMPLETE_CAPTURES = {
    "nadal_forehand": ("nadal_forehand_1.npz", "forehand", 4, None, 0.950, 1.083),
    "nadal_backhand": ("nadal_backhand_1.npz", "backhand", 6, None, 0.950, 1.083),
    "nadal_serve": ("nadal_serve_1.npz", "serve", 12, None, 1.132, 1.227),
    "fonseca_forehand": ("fonseca_forehand_1.npz", "forehand", 8, None, 0.934, 1.067),
    "fonseca_backhand": ("fonseca_backhand_1.npz", "backhand", 4, None, 0.875, 1.008),
    "fonseca_serve": ("fonseca_serve_1.npz", "serve", 18, None, 1.397, 1.492),
    "michelsen_forehand": ("michelsen_forehand_1.npz", "forehand", 0, None, 0.909, 1.042),
    "michelsen_backhand": ("michelsen_backhand_1.npz", "backhand", 4, None, 0.942, 1.075),
    "michelsen_serve": ("michelsen_serve_2.npz", "serve", 16, None, 1.280, 1.375),
    "moutet_forehand": ("moutet_forehand_1.npz", "forehand", 14, None, 1.000, 1.133),
    "moutet_backhand": ("moutet_backhand_1.npz", "backhand", 14, None, 0.917, 1.050),
    "moutet_serve": ("moutet_serve_1.npz", "serve", 16, None, 1.305, 1.400),
    "dimitrov_forehand": ("dimitrov_forehand_1.npz", "forehand", 10, None, 0.954, 1.087),
    "dimitrov_serve": ("dimitrov_serve_1.npz", "serve", 0, None, 1.392, 1.487),
    "bublik_forehand": ("bublik_forehand_1.npz", "forehand", 14, None, 0.942, 1.075),
    "bublik_backhand": ("bublik_backhand_1.npz", "backhand", 4, None, 0.884, 1.017),
    "bublik_serve": ("bublik_serve_1.npz", "serve", 18, None, 1.263, 1.358),
    "rublev_forehand": ("rublev_forehand_1.npz", "forehand", 18, None, 0.967, 1.100),
    "rublev_backhand": ("rublev_backhand_1.npz", "backhand", 6, None, 0.867, 1.000),
    "rublev_serve": ("rublev_serve_1.npz", "serve", 0, None, 1.422, 1.517),
    "ruud_forehand": ("ruud_forehand_1.npz", "forehand", 8, None, 0.975, 1.108),
    "ruud_backhand": ("ruud_backhand_1.npz", "backhand", 0, None, 0.867, 1.000),
    "ruud_serve": ("ruud_serve_1.npz", "serve", 4, None, 1.130, 1.225),
    "musetti_forehand": ("musetti_forehand_1.npz", "forehand", 0, None, 0.925, 1.058),
    "musetti_backhand_one_handed": ("musetti_backhand_2.npz", "backhand", 0, None, 1.000, 1.133),
    "musetti_backhand_slice": ("musetti_backhand_1.npz", "slice", 8, None, 1.025, 1.125),
    "musetti_serve": ("musetti_serve_1.npz", "serve", 14, None, 1.330, 1.425),
    "khachanov_forehand": ("khachanov_forehand_1.npz", "forehand", 26, None, 1.100, 1.233),
    "khachanov_backhand": ("khachanov_backhand_1.npz", "backhand", 22, None, 0.909, 1.042),
    "khachanov_serve": ("khachanov_serve_1.npz", "serve", 18, None, 1.230, 1.325),
    "mannarino_forehand": ("mannarino_forehand_1.npz", "forehand", 26, None, 0.909, 1.042),
    "mannarino_backhand": ("mannarino_backhand_1.npz", "backhand", 24, None, 0.942, 1.075),
    "mannarino_serve": ("mannarino_serve_1.npz", "serve", 4, None, 1.322, 1.417),
    "wawrinka_forehand": ("wawrinka_forehand_2.npz", "forehand", 22, None, 0.992, 1.125),
    "wawrinka_backhand_one_handed": ("wawrinka_backhand_2.npz", "backhand", 8, None, 0.942, 1.075),
    "wawrinka_serve": ("wawrinka_serve_1.npz", "serve", 0, None, 1.530, 1.625),
    "shapovalov_forehand": ("shapovalov_forehand_1.npz", "forehand", 12, None, 0.975, 1.108),
    "shapovalov_backhand_one_handed": ("shapovalov_backhand_1.npz", "backhand", 12, None, 0.959, 1.092),
    "shapovalov_serve": ("shapovalov_serve_1.npz", "serve", 0, None, 1.313, 1.408),
    "tsitsipas_forehand": ("tsitsipas_forehand_1.npz", "forehand", 24, None, 0.950, 1.083),
    "tsitsipas_backhand_one_handed": ("tsitsipas_backhand_1.npz", "backhand", 10, None, 0.959, 1.092),
    "tsitsipas_serve": ("tsitsipas_serve_1.npz", "serve", 0, None, 1.222, 1.317),
    "giron_forehand": ("giron_forehand_1.npz", "forehand", 0, None, 0.942, 1.075),
    "giron_backhand": ("giron_backhand_1.npz", "backhand", 8, None, 0.984, 1.117),
    "giron_serve": ("giron_serve_1.npz", "serve", 14, None, 1.113, 1.208),
    "berrettini_forehand": ("berrettini_forehand_1.npz", "forehand", 6, None, 0.967, 1.100),
    "berrettini_backhand": ("berrettini_backhand_1.npz", "backhand", 8, None, 0.950, 1.083),
    "berrettini_serve": ("berrettini_serve_1.npz", "serve", 0, None, 1.405, 1.500),
    "norrie_forehand": ("norrie_forehand_1.npz", "forehand", 14, None, 0.984, 1.117),
    "norrie_backhand": ("norrie_backhand_2.npz", "backhand", 16, None, 0.925, 1.058),
    "norrie_serve": ("norrie_serve_1.npz", "serve", 5, None, 1.347, 1.442),
    "zandschulp_forehand": ("zandschulp_forehand_1.npz", "forehand", 10, None, 0.984, 1.117),
    "zandschulp_backhand": ("zandschulp_backhand_1.npz", "backhand", 16, None, 0.925, 1.058),
    "zandschulp_serve": ("zandschulp_serve_2.npz", "serve", 13, None, 1.338, 1.433),
    "hurkacz_forehand": ("hurkacz_forehand_2.npz", "forehand", 12, None, 0.959, 1.092),
    "hurkacz_backhand": ("hurkacz_backhand_2.npz", "backhand", 2, None, 0.950, 1.083),
    "hurkacz_serve": ("hurkacz_serve_2.npz", "serve", 9, None, 1.455, 1.550),
    "korda_forehand": ("korda_forehand_1.npz", "forehand", 16, None, 0.950, 1.083),
    "korda_backhand": ("korda_backhand_1.npz", "backhand", 4, None, 0.950, 1.083),
    "korda_serve": ("korda_serve_4.npz", "serve", 0, None, 1.305, 1.400),
    "zverev_backhand_3": ("zverev_backhand_9.npz", "backhand", 0, None, 0.984, 1.117),
    "sinner_backhand_3": ("sinner_backhand_9.npz", "backhand", 0, None, 1.017, 1.150),
    "medvedev_backhand_3": ("medvedev_backhand_9.npz", "backhand", 0, None, 0.967, 1.100),
    "alcaraz_backhand_3": ("alcaraz_backhand_9.npz", "backhand", 0, None, 0.967, 1.100),
    "shelton_backhand_3": ("shelton_backhand_9.npz", "backhand", 0, None, 0.984, 1.117),
    "djokovic_backhand_3": ("djokovic_backhand_9.npz", "backhand", 0, None, 0.934, 1.067),
    "zverev_forehand_3": ("zverev_forehand_9.npz", "forehand", 0, None, 1.000, 1.133),
    "mensik_backhand_3": ("mensik_backhand_9.npz", "backhand", 0, None, 1.017, 1.150),
    "alcaraz_forehand_3": ("alcaraz_forehand_9.npz", "forehand", 0, None, 1.067, 1.200),
    "djokovic_forehand_3": ("djokovic_forehand_9.npz", "forehand", 0, None, 0.984, 1.117),
    "shelton_forehand_3": ("shelton_forehand_9.npz", "forehand", 0, None, 0.950, 1.083),
    "mensik_forehand_3": ("mensik_forehand_9.npz", "forehand", 0, 106, 0.984, 1.117),
}
SECOND_COMPLETE_SERVES = {
    "nadal_serve": (0.455, (1.136, 1.473)),
    "fonseca_serve": (0.450, (1.350, 1.633)),
    "michelsen_serve": (0.467, (1.300, 1.567)),
    "moutet_serve": (0.450, (1.300, 1.600)),
    "dimitrov_serve": (0.413, (1.347, 1.680)),
    "bublik_serve": (0.467, (1.283, 1.567)),
    "rublev_serve": (0.450, (1.383, 1.683)),
    "ruud_serve": (0.450, (1.117, 1.367)),
    "musetti_serve": (0.450, (1.333, 1.600)),
    "khachanov_serve": (0.483, (1.283, 1.533)),
    "mannarino_serve": (0.467, (1.333, 1.700)),
    "wawrinka_serve": (0.375, (1.462, 1.738)),
    "shapovalov_serve": (0.450, (1.267, 1.533)),
    "tsitsipas_serve": (0.400, (1.233, 1.483)),
    "giron_serve": (0.467, (1.083, 1.383)),
    "berrettini_serve": (0.433, (1.367, 1.650)),
    "norrie_serve": (0.467, (1.283, 1.600)),
    "zandschulp_serve": (0.467, (1.233, 1.583)),
    "hurkacz_serve": (0.467, (1.383, 1.667)),
    "korda_serve": (0.300, (1.267, 1.533)),
}
# Balls hit at a run, stretched far out, and the way back: for every player. From practice matches filmed at 60 pictures a
# second.
#   running_forehand_2   Djokovic lunging after a wide ball and turning back
#   running_forehand_3   Alcaraz at full stretch, braking low and sprinting back
#   running_forehand_4   Sinner swinging at a full run and running out
#   running_backhand_2   Alcaraz sliding into a two-handed backhand and pushing off back to the middle
DEFENCE_FILE = "defence_strokes.blend"
DEFENCE_CAPTURES = {
    "running_forehand_2": ("recover_forehand_1.npz", "forehand", 6, None, 0.517, 0.650),
    "running_forehand_3": ("recover_forehand_2.npz", "forehand", 22, None, 0.700, 0.833),
    "running_forehand_4": ("run_forehand_1.npz", "forehand", 24, None, 0.834, 0.967),
    "running_backhand_2": ("recover_backhand_1.npz", "backhand", 22, None, 0.867, 1.000),
}
ALL_COMPLETE_CAPTURES = COMPLETE_CAPTURES | SECOND_COMPLETE_CAPTURES | DEFENCE_CAPTURES
SERVE_JUMP_POINT = 30.0
# Servers with a pinpoint stance: the seconds in which the back foot steps up to the front one (from the video).
# The front foot stays where it is until the take-off, and so does the back foot of everybody else.
PINPOINT_STEPS = {
    "zverev_serve": (0.72, 1.08),
    "medvedev_serve": (0.73, 1.08),
    "alcaraz_serve": (0.60, 0.85),
    "shelton_serve": (0.55, 0.83),
    "fils_serve": (1.20, 1.52),
}
VERSION_PINPOINT_STEPS = {
    "alcaraz_serve_2": (0.667, 0.867),
    "zverev_serve_2": (0.550, 0.800),
    "shelton_serve_2": (0.600, 0.850),
    "medvedev_serve_2": (0.550, 0.750),
    "auger_serve": (0.800, 0.950),
    "auger_serve_2": (0.450, 0.650),
    "deminaur_serve": (0.683, 0.967),
    "deminaur_serve_2": (0.667, 0.917),
    "mensik_serve": (0.583, 0.817),
    "mensik_serve_2": (1.350, 1.580),
    "cerundolo_serve": (1.000, 1.330),
    "cerundolo_serve_2": (0.870, 1.180),
    "lehecka_serve_2": (0.800, 1.100),
    "vacherot_serve": (0.767, 1.067),
    "sinner_serve": (0.283, 0.550),
}
COMPLETE_PINPOINT_STEPS = {
    "nadal_serve": (0.655, 0.882),
    "michelsen_serve": (0.767, 0.917),
    "moutet_serve": (0.867, 1.133),
    "bublik_serve": (0.767, 0.950),
    "rublev_serve": (0.867, 1.100),
    "ruud_serve": (0.533, 0.700),
    "khachanov_serve": (0.600, 0.850),
    "mannarino_serve": (0.683, 0.900),
    "wawrinka_serve": (0.350, 0.650),
    "berrettini_serve": (0.350, 0.617),
    "norrie_serve": (0.717, 0.950),
    "zandschulp_serve": (0.683, 0.900),
    "hurkacz_serve": (0.783, 1.083),
}
# A server waits at ease: standing up on nearly straight legs (STAND_STRETCH of their length), the balls of the feet at
# most STAND_WIDTH (m) apart. The captures begin when the player already sinks into the serve: it goes over into
# their motion from the start until STAND_LEAVE seconds after the toss.
STAND_STRETCH = 0.985
STAND_WIDTH = 0.50
STAND_LEAVE = 0.15
# How far apart (m) the balls of the feet are at most after that step, and how high the foot is lifted for it
PINPOINT_WIDTH = 0.23
PINPOINT_LIFT = 0.07
# Seconds before the take-off the back foot is let go at (it is dragged along), and those either foot takes to
# get from where it stood into the captured motion
BACK_FOOT_RELEASE = 0.08
FOOT_RELEASE_TIME = 0.14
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
            (-0.4, None, None),
            (-0.24, (0.69, 0.39, 0.61), (0.51, -0.86, -0.02)),
            (-0.17, (0.36, 0.25, 0.90), (0.45, -0.89, 0.07)),
            (-0.11, (-0.03, 0.02, 1.00), (0.39, -0.92, 0.03)),
            (-0.065, (0.05, -0.35, 0.94), (0.40, -0.85, -0.34)),
            (-0.03, (0.59, -0.59, 0.55), (0.30, -0.47, -0.83)),
            (0.0, (0.94, -0.33, 0.09), (0.02, -0.19, -0.98)),
            (0.03, (0.95, 0.17, -0.25), (-0.21, -0.22, -0.95)),
            (0.07, (0.30, 0.70, -0.65), (-0.33, -0.57, -0.76)),
            (0.12, (-0.88, 0.36, -0.31), (0.03, -0.61, -0.79)),
            (0.18, (-0.84, -0.38, 0.38), (-0.16, -0.49, -0.86)),
            (0.26, (-0.35, -0.56, 0.75), (-0.52, -0.55, -0.65)),
            (0.55, None, None),
        ),
    ),
    # Up and over the head
    "forehand_high": (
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
            (-0.4, None, None),
            (-0.24, (-0.36, 0.69, 0.62), (-0.92, -0.16, -0.36)),
            (-0.17, (-0.27, 0.32, 0.91), (-0.96, -0.12, -0.24)),
            (-0.11, (-0.15, -0.31, 0.94), (-0.93, -0.27, -0.24)),
            (-0.065, (-0.43, -0.48, 0.77), (-0.75, -0.29, -0.59)),
            (-0.03, (-0.83, -0.34, 0.44), (-0.41, -0.18, -0.90)),
            (0.0, (-1.00, -0.09, 0.00), (0.01, -0.08, -1.00)),
            (0.03, (-0.90, 0.20, -0.40), (0.40, -0.04, -0.92)),
            (0.07, (-0.45, 0.52, -0.72), (0.85, 0.00, -0.53)),
            (0.12, (-0.17, 0.79, -0.59), (0.99, 0.12, -0.12)),
            (0.18, (-0.32, 0.85, -0.41), (0.88, 0.43, 0.20)),
            (0.45, None, None),
        ),
    ),
    # The racket head falls from above the hand to below the ball and goes up through it: the finish is high
    # and in front, with the arm stretched.
    "backhand_one_handed": (
        -1,
        (
            (-0.42, None, None),
            (-0.24, (-0.25, 0.55, 0.80), (-0.70, -0.55, -0.25)),
            (-0.12, (-0.40, -0.30, 0.86), (-0.72, -0.55, -0.40)),
            (-0.065, (-0.62, -0.50, 0.60), (-0.62, -0.32, -0.70)),
            (-0.03, (-0.86, -0.38, 0.30), (-0.32, -0.14, -0.93)),
            (0.0, (-0.96, -0.20, -0.16), (0.12, -0.05, -0.99)),
            (0.04, (-0.80, 0.20, -0.56), (0.52, -0.10, -0.85)),
            (0.10, (-0.34, 0.72, -0.60), (0.72, -0.12, -0.66)),
            (0.20, (0.15, 0.95, -0.28), (0.80, -0.25, -0.50)),
            (0.50, None, None),
        ),
    ),
    "backhand_slice": (
        -1,
        (
            (-0.3, None, None),
            (-0.15, (0.13, 0.83, 0.55), (-0.35, 0.56, -0.75)),
            (-0.07, (-0.08, 0.52, 0.85), (-0.52, 0.70, -0.48)),
            (-0.03, (-0.73, 0.24, 0.64), (-0.51, 0.42, -0.75)),
            (0.0, (-0.96, -0.16, 0.22), (-0.26, 0.29, -0.92)),
            (0.05, (-0.69, -0.69, -0.22), (-0.07, 0.36, -0.93)),
            (0.14, (-0.23, -0.72, -0.66), (-0.08, 0.69, -0.72)),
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
            (-0.225, (-0.43, 0.74, 0.52), (0.25, 0.64, -0.72)),
            (-0.175, (-0.75, 0.06, 0.66), (-0.45, 0.69, -0.57)),
            (-0.13, (-0.49, -0.70, 0.52), (-0.83, 0.20, -0.52)),
            (-0.09, (-0.19, -0.81, 0.55), (-0.90, -0.08, -0.42)),
            (-0.05, (-0.57, -0.21, 0.80), (-0.82, 0.21, -0.53)),
            (-0.02, (-0.54, 0.79, 0.29), (-0.27, 0.16, -0.95)),
            (0.0, (-0.07, 0.99, -0.14), (0.03, -0.14, -0.99)),
            (0.03, (0.31, 0.67, -0.68), (-0.15, -0.67, -0.73)),
            (0.08, (0.36, -0.41, -0.84), (-0.75, -0.66, 0.00)),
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

# Strokes whose racket goes the way it does in one very good slow-motion video, whoever plays them: most videos are too
# blurred around contact to show a two-handed or a sliced backhand's racket. All players' rackets go nearly the same
# way there. OWN_RACKETS keep the one of their own video.
RACKET_REFERENCES = {
    "backhand": "backhand",
    "backhand_one_handed": "federer_backhand_one_handed",
    "backhand_slice": "federer_backhand_slice",
}
OWN_RACKETS = ("mensik_backhand_slice", "paul_backhand_slice")
# From when on (s from contact, `begin` to `full`) the wrist works as in the clearest video of the stroke, relative to the
# player's own forearm: a racket tracked in a blurred video turns over in the air there, or goes the wrong way around the
# body. In a serve that is from the trophy position on; a groundstroke keeps its own swing up to the contact. Late in the
# follow-through (WRIST_MODEL_END) the clip's own wrist takes over again, or
# at the times named after `begin`.
WRIST_MODELS = {
    "serve": ("federer_serve_0", (-0.42, -0.26)),
    "forehand": ("federer_forehand", (0.02, 0.17)),
    "backhand": ("backhand", (0.05, 0.18)),
    "backhand_one_handed": ("dimitrov_backhand_one_handed", (0.05, 0.18)),
    # Its racket is lost against the crowd from the contact on
    "federer_backhand_one_handed": ("dimitrov_backhand_one_handed", (-0.06, 0.04)),
    # Its track turns over before the trophy position
    "zverev_serve_2": ("federer_serve_0", (-0.90, -0.60)),
    # Its racket turns over on the way up to the ball
    "fritz_serve_2": ("fritz_serve", (-0.30, -0.18)),
    # Theirs do so in the drop
    "nadal_serve": ("jodar_serve", (-0.42, -0.26)),
    "mannarino_serve": ("jodar_serve", (-0.42, -0.26)),
    "michelsen_serve": ("jodar_serve", (-0.42, -0.26)),
    "giron_serve": ("jodar_serve", (-0.42, -0.26)),
    "zandschulp_serve": ("jodar_serve", (-0.42, -0.26)),
    # And these after the contact
    "fonseca_serve": ("jodar_serve", (0.02, 0.17)),
    "nadal_backhand": ("jodar_backhand", (0.05, 0.18)),
    "fonseca_backhand": ("jodar_backhand", (0.05, 0.18)),
    "rublev_backhand": ("jodar_backhand", (0.05, 0.18)),
    "ruud_backhand": ("jodar_backhand", (0.05, 0.18)),
    "giron_backhand": ("jodar_backhand", (-0.04, 0.05)),
    # And these in the take-back: from the last two times on the wrist is their own again
    "wawrinka_serve": ("jodar_serve", (-1.05, -0.90), (-0.45, -0.25)),
    "moutet_forehand": ("jodar_forehand", (-1.10, -0.95), (-0.60, -0.40)),
    "musetti_backhand_slice": ("federer_backhand_slice", (-1.10, -0.95), (-0.45, -0.25)),
}
# Strokes whose tracked racket makes the wrist turn far more than in the clear videos (over 270 degrees on the way to the
# ball instead of 170 to 200): their wrist works like Djokovic's from the take-back on.
CALM_WRIST = ("forehand", (-0.95, -0.60))
CALM_WRISTS = (
    "alcaraz_forehand", "fritz_forehand", "sinner_forehand",
    "djokovic_forehand_2",
    "vacherot_forehand_2", "nakashima_forehand", "nakashima_forehand_2",
)  # fmt: skip
WRIST_MODEL_END = (0.65, 1.0)
# Seconds around contact the racket itself is held like the model's, to meet the ball square
SQUARE_TIME = 0.08
# Not where that bends the wrist past its limit
NOT_SQUARED = ("alcaraz_forehand",)
# Seconds around contact the racket is not led around the body in: it goes where the ball is
CLEAR_PAUSE = (-0.12, 0.08)

# A swing is one round movement: what the captures, the racket tracks, the joins between them and the way around the body
# leave of hooks and jerks is taken out. Seconds from contact between which the swing keeps all its quickness (SWING_CORE;
# in a serve from the racket's drop on), the seconds it takes from there to its calm parts (before and after), and the shortest wave (s) that
# is left in either.
SWING_CORE = (-0.13, 0.05)
SERVE_CORE = (-0.26, 0.06)
SWING_FADE = (0.30, 0.18)
SWING_WAVES = (0.10, 0.60)
# The same for COMPLETE_CAPTURES: their take-back and finish are filmed as clearly as the hit and stay as they are. Calmed
# down like the others, their rackets would leave the way they took by up to 130 degrees.
COMPLETE_WAVES = (0.10, 0.20)
# The shortest wave (s) that is left in the pelvis' way
PELVIS_WAVE = 0.35
# The same once the racket was led around the body
CORNER_WAVE = 0.30
# Degrees the wrist may bend past its limit in a rounded swing
WRIST_TOLERANCE = 6.0

# Clips of a stroke for lower and higher balls (STROKE_HEIGHTS has the strokes with heights of their own): how much
# higher (m) the racket hand is at contact, over HEIGHT_KEYS (marker, seconds after it, share). Of a lowering the knees take KNEES_SHARE, at most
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
    # And this one on a high ball
    "medvedev_backhand_volley": {"": 0.0, "_down": -0.9, "_up": 0.3},
    # Captured on a low or a high ball
    "alcaraz_forehand": {"": 0.25, "_down": -0.25, "_up": 0.4},
    "alcaraz_backhand": {"": 0.0, "_down": -0.65, "_up": 0.25},
    "fils_forehand": {"": -0.1, "_down": -0.8, "_up": 0.15},
    "fils_backhand": {"": 0.15, "_down": -0.35, "_up": 0.5},
    "cobolli_forehand": {"": -0.1, "_down": -0.8, "_up": 0.15},
    "fritz_forehand": {"": 0.0, "_down": -0.75, "_up": 0.2},
    "fritz_backhand": {"": -0.15, "_down": -0.7, "_up": 0.2},
    "shelton_backhand": {"": -0.25, "_down": -0.8, "_up": 0.15},
    "shelton_backhand_volley": {"": -0.35, "_down": -0.95, "_up": 0.0},
    "shelton_backhand_drop": {"": -0.7, "_down": -1.1},
    "fils_backhand_slice": {"": -0.15, "_down": -0.6},
    # The top ten's versions, captured on higher or lower balls
    "auger_forehand": {"": -0.4, "_down": -1.05, "_up": 0.0},
    "cobolli_forehand_2": {"": -0.3, "_down": -0.95, "_up": 0.05},
    "auger_backhand_slice": {"": -0.2, "_down": -0.65},
    "shelton_backhand_2": {"": 0.0, "_down": -0.65, "_up": 0.2},
    "alcaraz_forehand_2": {"": 0.0, "_down": -0.65, "_up": 0.2},
    "alcaraz_backhand_2": {"": 0.0, "_down": -0.65, "_up": 0.2},
    "zverev_backhand_2": {"": 0.0, "_down": -0.65, "_up": 0.2},
    "deminaur_backhand": {"": 0.0, "_down": -0.65, "_up": 0.2},
    "tiafoe_backhand_2": {"": 0.0, "_down": -0.65, "_up": 0.2},
    "medvedev_forehand_2": {"": 0.0, "_down": -0.65, "_up": 0.2},
    "medvedev_backhand_2": {"": 0.0, "_down": -0.4, "_up": 0.4},
    "deminaur_backhand_2": {"": 0.0, "_down": -0.4, "_up": 0.4},
    "djokovic_backhand_2": {"": 0.0, "_down": -0.4, "_up": 0.4},
    "shelton_forehand_2": {"": 0.0, "_down": -0.4, "_up": 0.4},
    "mensik_forehand": {"": -0.55, "_down": -1.1, "_up": -0.25},
    "vacherot_forehand": {"": -0.28, "_down": -0.8, "_up": 0.08},
    "shelton_backhand_slice": {"": 0.2, "_down": -0.25},
    "cobolli_backhand_slice": {"": 0.1, "_down": -0.3},
    "cobolli_backhand_slice_2": {"": 0.0, "_down": -0.4},
}
# The strokes with a tracked racket (see tools/mocap/track_racket.py) are fitted to these heights (m) of the racket's
# sweet spot at contact instead: the captured one if it lies between them, or the nearer one.
CONTACTS = {
    "": {"": (0.85, 1.2), "_down": (0.6, 0.6), "_up": (1.55, 1.55)},
    "backhand_slice": {"": (0.75, 1.05), "_down": (0.45, 0.45)},
    # Swings so far below the ball that the racket would touch the court
    "shelton_forehand_3": {"": (0.85, 1.2), "_down": (0.72, 0.72), "_up": (1.55, 1.55)},
    # Captured on a ball as high as the chest
    "running_backhand_2": {"": (0.85, 1.4), "_down": (1.05, 1.05), "_up": (1.6, 1.6)},
    # Lands low right after the ball: farther down the hips would come to the heels
    "running_forehand_4": {"": (0.85, 1.2), "_down": (0.78, 0.78), "_up": (1.55, 1.55)},
}
CONTACT_PASSES = 7
# The finish of a two-handed backhand (see _finish_behind): how far (m) the racket's sweet spot is behind the head at least, how
# far the hands go back for it at most, and from which share of its shaft pointing back on
FINISH_BEHIND, FINISH_MOVE, FINISH_SHAFT = 0.20, 0.28, (0.10, 0.30)
HEIGHT_KEYS = (("swing", -0.4, 0.0), ("swing", 0.0, 1.0), ("hit", 0.05, 1.0), ("hit", 0.45, 0.0))
KNEES_SHARE = 0.5
# The captures that are low in the knees already take less of it with them.
KNEES_SHARES = {"running_backhand_2": 0.15, "running_forehand_4": 0.3}
# How much of the forearm's lean on a higher or lower ball the racket takes part in: the first of these that keeps the
# wrist from bending farther than TURNING_BEND (degrees), where it would have to turn over
RACKET_LEANS = (0.0, 0.2, 0.4, 0.6)
TURNING_BEND = 115.0
MAX_KNEE_BEND = 0.38

# One-handed backhands: the left hand holds the racket's throat (THROAT_REACH (m) from the right wrist, along
# the racket) until the forward swing: (marker, seconds after it, share)
THROAT_STROKES = ("backhand_volley", "backhand_drop", "backhand_slice", "backhand_one_handed")
THROAT_REACH = 0.22
# Distance (m) from the left wrist to its palm
PALM_REACH = 0.09
THROAT_KEYS = (("swing", -0.35, 0.0), ("swing", -0.15, 1.0), ("swing", -0.02, 1.0), ("swing", 0.10, 0.0))
# The groundstroke's left hand turns the racket back with the shoulders.
ONE_HANDED_THROAT_KEYS = (("swing", -0.50, 0.0), ("swing", -0.30, 1.0), ("swing", 0.0, 1.0), ("swing", 0.08, 0.0))

# Second hand of the two-handed backhand: scene time (s) of the reference both hands hold the handle at, and
# passes that settle both arms on it
GRIP_REFERENCE = ("g_backhand", 1.59)
GRIP_PASSES = 6

# The returner's stance the ready stance and the split step stand in: motion file, first and last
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
    (0.26, -0.14, 0.10, 0.05),
    (0.34, -0.02, 0.0, 0.10),
    (0.43, 0.11, 0.0, 0.12),
    (0.58, 0.05, 0.0, 0.09),
    (0.80, 0.00, 0.0, 0.00),
)
SPLIT_STEP_LAND = 0.34
SPLIT_STEP_LEAN = 2.0
# Ready stance: loop length (s), pelvis lowered (m), feet out (m), forward lean (degrees), sway (m)
READY = (1.6, 0.0, 0.0, 0.0, 0.022)
# How players wait for a serve, their weight drifting from one foot to the other as in the capture of Medvedev waiting
# (WAIT_CAPTURE: from where to where, s, it goes over and back once). A loop of `length` (s) has a shift of each of the
# sizes `shifts`. `stretch` is how far the leg with the weight is stretched (share of its length), `width` the distance
# of the ankles (m), `lean` how far the trunk leans ahead of the capture and `arms` how far the arms are raised (degrees);
# `twirl` spins the racket in the hand that many times in the middle of the loop.
#   return_sway    most players: loose in the knees
#   return_twirl   Federer: bent far down, spinning the racket
#   return_wide    Djokovic: a wide, low base
#   return_tall    Medvedev: upright, as captured
WAIT_CAPTURE = ("medvedev_wait_1.npz", 0.433, 1.567)
WAITS = {
    "return_sway": {"length": 4.0, "shifts": (1.0, 0.7, 1.1), "stretch": 0.95, "width": 0.52, "lean": 4.0},
    "return_twirl": {
        "length": 2.6, "shifts": (1.0, 0.8), "stretch": 0.91, "width": 0.60, "lean": 22.0, "arms": -8.0, "twirl": 3,
    },
    "return_wide": {"length": 4.8, "shifts": (1.1, 0.8, 1.2), "stretch": 0.91, "width": 0.78, "lean": 12.0},
    "return_tall": {
        "length": 4.6, "shifts": (1.0, 0.65, 1.15), "stretch": 0.992, "width": 0.42, "lean": -12.0, "arms": 12.0,
    },
}  # fmt: skip
# How far (degrees) the heel of the leg without the weight comes up, and the toes point outward at most
WAIT_HEEL = 9.0
WAIT_TOES_OUT = 9.0
# Loops of hops, from a wait with the same parameters: `hops` of `hop` (m) in a loop
#   rally_hop      everybody during a rally: small quick hops
HOPS = {
    "rally_hop": {
        "length": 0.9, "shifts": (0.25,), "stretch": 0.92, "width": 0.62, "lean": 10.0, "hops": 2, "hop": 0.045,
    },
}  # fmt: skip
# Loops of small steps on the spot, as captured of players waiting for the ball to come back in a rally: motion file and
# from where to where (s) it goes. Both ends should have the feet on the ground, about as far apart. The arms hold the
# racket ready.
#   rally_steps     Sinner settling, stepping from one foot to the other
#   rally_shuffle   Rune's quick little steps
STEPS = {
    "rally_steps": ("wait_steps_1.npz", 0.2, 3.9),
    "rally_shuffle": ("wait_steps_2.npz", 0.1, 2.6),
}  # fmt: skip
# A foot stands while its ball is slower than this (m/s) and this near (m) the lowest it gets, for at least so long (s);
# in between it is lifted at least so far (m)
STEP_STILL = 0.45
STEP_LOW = 0.035
STEP_SHORTEST = 0.10
STEP_LIFT = 0.03
# Share of the turns of the chest that is kept: the captured players look after balls
STEP_CHEST_TURN = 0.4
# Share of a hop the feet are in the air, and how far (m) the hips sink on landing
HOP_AIR = 0.45
HOP_SINK = 0.05
# Share of a twirling loop the racket spins in
TWIRL_TIME = (0.15, 0.85)

# Ball bounce before the serve: motion file, the seconds in it the hand is highest at before and after a bounce,
# and those the ball leaves the hand and is back in it at (all from the video)
BOUNCE = ("djokovic_bounce_1.npz", 1.483, 2.1)
BOUNCE_DROP, BOUNCE_CATCH = 1.65, 1.985
# Direction the racket hangs in meanwhile (game space), and how far the hand drops from the forearm's direction
# while the ball is away (share)
BOUNCE_RACKET = (0.10, -0.93, -0.35)
BOUNCE_HAND_DROP = 0.5
# The lowest bone of the trunk above the hips
TRUNK = "DEF-spine.001"

ALL_CAPTURES = CAPTURES | VERSION_CAPTURES | SECOND_VERSION_CAPTURES | ALL_COMPLETE_CAPTURES | MODEL_CAPTURES
ALL_SERVES = SERVES | VERSION_SERVES | SECOND_VERSION_SERVES | COMPLETE_SERVES | SECOND_COMPLETE_SERVES | MODEL_SERVES
# What is built into which file; every other one is player_djokovic.blend
FILES = {
    VERSION_FILE: (VERSION_CAPTURES, VERSION_SERVES),
    SECOND_VERSION_FILE: (SECOND_VERSION_CAPTURES, SECOND_VERSION_SERVES),
    COMPLETE_FILE: (COMPLETE_CAPTURES, COMPLETE_SERVES),
    SECOND_COMPLETE_FILE: (SECOND_COMPLETE_CAPTURES, SECOND_COMPLETE_SERVES),
    DEFENCE_FILE: (DEFENCE_CAPTURES, {}),
}
ALL_PINPOINT_STEPS = PINPOINT_STEPS | VERSION_PINPOINT_STEPS | COMPLETE_PINPOINT_STEPS


def main():
    args = sys.argv[sys.argv.index("--") + 1 :]
    wanted = [arg for arg in args if not arg.startswith("--")]
    rig_object = bpy.data.objects[mr.RIG_NAME]
    for bone in rig_object.pose.bones:
        for constraint in bone.constraints:
            constraint.mute = True
    rig = mr.Rig(rig_object)
    file = os.path.basename(bpy.data.filepath)
    versions = file in FILES
    captures, serves = FILES.get(file, (CAPTURES, SERVES))
    others = [stroke for key, tables in FILES.items() if key != file for stroke in tables[0]]

    def needs(stroke):
        return not wanted or any(re.match(stroke + r"(?!_\d)", name) for name in wanted)

    clips = {}
    for stroke in captures:
        if stroke not in ALL_SERVES and needs(stroke):
            clips.update(_stroke(rig, stroke, *_capture(rig, stroke)))
    for stroke, (source, _) in DERIVED.items():
        if (source in captures if versions else source not in others) and needs(stroke):
            clips.update(_stroke(rig, stroke, *_derived(rig, stroke)))
    for name in serves:
        if needs(name):
            clips[name] = _serve(rig, name)
            clips[name + "_bounce"] = (
                _serve_bounce(rig, clips[name][0]),
                {"drop": BOUNCE_DROP - BOUNCE[1], "catch": BOUNCE_CATCH - BOUNCE[1]},
            )
    if not versions:
        clips["idle"] = (_idle(rig), {})
        clips["ready"] = (_ready(rig), {})
        for name, wait in WAITS.items():
            if needs(name):
                clips[name] = (_wait(rig, **wait), {})
        for name, hops in HOPS.items():
            if needs(name):
                clips[name] = (_hop(rig, **hops), {})
        clips["split_step"] = (_split_step(rig), {"land": SPLIT_STEP_LAND})
    if file == DEFENCE_FILE:
        for name, steps in STEPS.items():
            if needs(name):
                clips[name] = (_wait_steps(rig, name, *steps), {})
    for name, (clip, markers) in clips.items():
        if wanted and name not in wanted:
            continue
        clip.store("g_%s_built" % name, RATE)
        _print_stats(name, clip, markers)
    if "--save" in args:
        bpy.ops.wm.save_mainfile(compress=True)


# A stroke's captured motion and its markers.
def _capture(rig, stroke):
    file, stroke_type, start, end, swing, hit = ALL_CAPTURES[stroke]
    path = os.path.join(FILES_ROOT, "player", "mocap", file)
    poses, markers = mocap.capture_poses(rig.object, path, stroke_type, start, end, swing, hit, come_back=False)
    clip = rig.clip_from_poses(poses)
    clip.smooth(CAPTURE_SMOOTHING)
    lead_in = LEAD_INS.get(stroke, 0.0)
    if lead_in > 0.0:
        clip = clip.sampled(np.arange(int(round(lead_in * RATE)), len(clip)))
        markers = {marker: time - lead_in for marker, time in markers.items()}
    if stroke in TURNS:
        clip.turn_around(-np.radians(TURNS[stroke]))
    if stroke in RUNNING:
        _run_on_the_spot(clip)
        if stroke in DEFENCE_CAPTURES:
            _center(clip)
    _print_facing(stroke, clip, markers)
    if stroke in FROM_READY:
        clip, markers = _from_ready(rig, clip, markers, *FROM_READY[stroke])
        if stroke in SECOND_COMPLETE_CAPTURES:
            _shorten_run_up(clip, markers["hit"])
        else:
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


# Takes the way the player runs out of the clip (see RUNNING).
def _run_on_the_spot(clip):
    root = clip.position(mr.ROOT) * [1.0, 1.0, 0.0]
    way = mr.smoothed(root, RUNNING_SWAY * RATE)
    x, _, z = mr.to_game(way[-1] - way[0])
    print("runs %.2f m, %.0f degrees clockwise from the net" % (np.hypot(x, z), np.degrees(np.arctan2(x, -z))))
    clip.move_root(way[0] - way)


# Puts the hips above the place of the player in the game, on average.
def _center(clip):
    clip.move_root(-clip.position("DEF-spine").mean(axis=0) * [1.0, 1.0, 0.0])


# Takes what the player steps farther than MAX_STEP until `hit` (s) out of the way.
def _shorten_step(clip, hit):
    root = clip.position(mr.ROOT)
    step = (root[int(round(hit * RATE))] - root[0]) * [1.0, 1.0, 0.0]
    length = np.linalg.norm(step)
    print("steps %.2f m until contact" % length)
    if length > MAX_STEP:
        clip.move_root(-step * (1.0 - MAX_STEP / length) * mr.smoothstep(_times(clip) / hit)[:, None])


# Makes all the steps until `hit` (s) smaller alike, so that the player comes no farther than MAX_RUN_UP: the body slows down
# where it moves instead of sliding where it stands.
def _shorten_run_up(clip, hit):
    way = (clip.position(mr.ROOT) - clip.position(mr.ROOT)[0]) * [1.0, 1.0, 0.0]
    way[int(round(hit * RATE)) :] = way[int(round(hit * RATE))]
    length = np.linalg.norm(way[-1])
    if length > MAX_RUN_UP:
        print("runs up %.2f m" % length)
        clip.move_root(mr.smoothed(-way * (1.0 - MAX_RUN_UP / length), 3.0))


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


# The stroke with its whole follow-through (see FOLLOW_THROUGHS).
def _followed_through(rig, clip, name, stroke, hit):
    if name in AS_CAPTURED:
        return clip
    if name in FOLLOW_CUTS:
        clip = clip.sampled(np.arange(int(round((hit + FOLLOW_CUTS[name] + FOLLOW_BLEND) * RATE))))
    after = (len(clip) - 1) / RATE - hit
    source = None if name in RUNNING or name in ALL_COMPLETE_CAPTURES else FOLLOW_THROUGHS.get(stroke)
    if source is None and after < RECOVER_TIME:
        return _recovered(rig, clip, hit)
    if after >= FOLLOW_TIME or source in (None, name) or source not in ALL_CAPTURES:
        return clip
    model, model_hit = _follow_model(rig, source)
    # The pose of the arms and the trunk most alike to the clip's last one
    bones = [rig.index[bone] for bone in FOLLOW_BONES]
    first = int(round((model_hit + max(after - FOLLOW_SEARCH, 0.1)) * RATE))
    last = min(int(round((model_hit + after + FOLLOW_SEARCH) * RATE)), len(model) - 1)
    traces = np.einsum("bij,fbij->fb", clip.basis[-1, bones], model.basis[first : last + 1, bones])
    match = first + int(np.argmin(np.arccos(np.clip((traces - 1.0) / 2.0, -1.0, 1.0)).sum(axis=1)))
    print("goes on from %.2f s after contact like %s at %.2f s" % (after, source, match / RATE - model_hit))
    blend = int(round(FOLLOW_BLEND * RATE))
    begin = max(len(clip) - 1 - blend, int(round(hit * RATE)) + 3)
    count = len(clip) + len(model) - 1 - match
    frames = np.arange(count)
    own = clip.sampled(np.minimum(frames, len(clip) - 1))
    other = model.sampled(np.maximum(match + frames - (len(clip) - 1), 0))
    # The other one goes on from where the player stands.
    offset = own.position(mr.ROOT)[len(clip) - 1] - other.position(mr.ROOT)[len(clip) - 1]
    other.move_root(np.broadcast_to(offset * [1.0, 1.0, 0.0], (count, 3)))
    return own.blended(other, mr.smoothstep((frames - begin) / (len(clip) - 1 - begin)))


# The stroke going over into the ready stance from its last pose, where the player stands then.
def _recovered(rig, clip, hit):
    count = int(round((hit + RECOVER_TIME) * RATE)) + 1
    own = clip.sampled(np.minimum(np.arange(count), len(clip) - 1))
    ready = _still(_stance(rig, 1, *READY[1:4]), count)
    offset = own.position(mr.ROOT)[-1] - ready.position(mr.ROOT)[-1]
    ready.move_root(np.broadcast_to(offset * [1.0, 1.0, 0.0], (count, 3)))
    start = max((len(clip) - 1) / RATE - 0.1, hit + 0.2)
    print("recovers from %.2f s after contact" % (start - hit))
    return own.blended(ready, mr.smoothstep((_times(own) - start) / (hit + RECOVER_TIME - start)))


_follow_models = {}


def _follow_model(rig, name):
    if name not in _follow_models:
        clip, markers = _capture(rig, name)
        if name in ALL_SERVES:
            _jump(clip, *ALL_SERVES[name][1])
        _swing_racket(rig, clip, name, _plain_name(name), markers["hit"])
        clip.limit_wrist()
        _follow_models[name] = (clip, markers["hit"])
    return _follow_models[name]


# Takes the way the player went until the end back out of the recovery (see COME_BACK_FROM).
def _come_back(clip, hit):
    root = clip.position(mr.ROOT)
    travel = (root[-1] - root[0]) * [1.0, 1.0, 0.0]
    times, start = _times(clip), hit + min(COME_BACK_FROM, (len(clip) - 1) / RATE - hit - 0.2)
    clip.move_root(-travel * mr.smoothstep((times - start) / (times[-1] - start))[:, None])
    print("comes back %.2f m" % np.linalg.norm(travel))


# The stroke whose racket swing and heights `name` has (see PLAYERS).
def _plain_name(name):
    player, _, stroke = VERSION_SUFFIX.sub("", name).partition("_")
    return (stroke if player in PLAYERS else VERSION_SUFFIX.sub("", name)).removesuffix("_closed")


# The clips of a stroke: at every contact height.
def _stroke(rig, name, capture, markers):
    stroke = _plain_name(name)
    _swing_racket(rig, capture, name, stroke, markers["hit"])
    capture = _followed_through(rig, capture, name, stroke, markers["hit"])
    if name not in AS_CAPTURED:
        _come_back(capture, markers["hit"])
    swung = capture.copy()
    tracked = _swing_racket(rig, swung, name, stroke, markers["hit"])
    heights = STROKE_HEIGHTS.get(name, STROKE_HEIGHTS.get(stroke, HEIGHTS))
    if tracked:
        heights = CONTACTS.get(name, CONTACTS.get(stroke, CONTACTS[""]))
    waves, knees = _swing_waves(name), KNEES_SHARES.get(name, KNEES_SHARE)
    clips = {}
    for suffix, height in heights.items():
        if tracked:
            clip = _stroke_to(rig, swung, stroke, markers, height, waves, knees)
        else:
            clip = _stroke_at(rig, swung, stroke, markers, height, waves, knees)
        clips[name + suffix] = (clip, markers)
    return clips


# The stroke with the racket hand raised by `height` (m) at contact.
def _stroke_at(rig, swung, stroke, markers, height, waves, knees):
    clip = swung.copy()
    two_handed = stroke == "backhand"
    _shift_contact(clip, markers, height, two_handed, knees)
    if two_handed:
        _finish_behind(clip, markers["hit"])
    clip.align_knees()
    clip.lift_racket(RACKET_LENGTH, RACKET_CLEARANCE)
    clip.limit_wrist()
    _round_swing(clip, markers["hit"], SWING_CORE, waves)
    # Rounding a low swing lets the racket sink again.
    clip.lift_racket(RACKET_LENGTH, RACKET_CLEARANCE)
    if two_handed:
        _hold_with_both_hands(rig, clip, markers["hit"], waves)
    clip.spread_forearm_twist("DEF-hand.R")
    if stroke in THROAT_STROKES:
        _hold_throat(clip, markers, ONE_HANDED_THROAT_KEYS if stroke == "backhand_one_handed" else THROAT_KEYS)
    return clip


# A two-handed backhand ends with the hands beside the ear and the racket behind the head. A capture from one camera often leaves
# the hands in front of the face: while the shaft points back they go back until the racket is behind the head.
def _finish_behind(clip, hit):
    times = _times(clip) - hit
    shaft = mr.to_blender(clip.racket()[0])
    hand = clip.position("DEF-hand.R")
    share = mr.smoothstep((shaft[:, 1] - FINISH_SHAFT[0]) / (FINISH_SHAFT[1] - FINISH_SHAFT[0]))
    share *= mr.smoothstep((times - 0.10) / 0.10) * mr.smoothstep((0.85 - times) / 0.15)
    behind = hand[:, 1] + shaft[:, 1] * RACKET_REACH - clip.position("DEF-spine.006")[:, 1]
    back = mr.smoothed(np.clip(FINISH_BEHIND - behind, 0.0, FINISH_MOVE) * share, 3.0)
    if back.max() < 0.01:
        return
    print("hands %.0f cm back in the finish" % (back.max() * 100.0))
    left, way = clip.position("DEF-hand.L"), back[:, None] * np.array([0.0, 1.0, 0.0])
    clip.reach(mr.RIGHT_ARM, hand + way)
    clip.reach(mr.LEFT_ARM, left + way)


# The stroke meeting the ball between the heights `contact` (see CONTACTS). The wrist's limits turn the racket when the
# arm is raised or lowered, so the height it comes to is measured and corrected, between the nearest ones below and above.
def _stroke_to(rig, swung, stroke, markers, contact, waves, knees):
    hit = int(round(markers["hit"] * RATE))
    height, target = 0.0, None
    best = below = above = None
    for _ in range(CONTACT_PASSES):
        clip = _stroke_at(rig, swung, stroke, markers, height, waves, knees)
        reached = clip.position("DEF-hand.R")[hit, 2] + clip.racket()[0][hit, 1] * RACKET_REACH
        if target is None:
            target = np.clip(reached, *contact)
        miss = target - reached
        if best is None or abs(miss) < best[0]:
            best = (abs(miss), clip)
        if abs(miss) < 0.02:
            break
        if miss > 0.0:
            below = (height, miss)
        else:
            above = (height, miss)
        if below and above:
            share = np.clip(below[1] / (below[1] - above[1]), 0.15, 0.85)
            height = below[0] + (above[0] - below[0]) * share
        else:
            height += miss
    if best[0] > 0.05:
        print("contact misses its height by %.2f m" % best[0])
    return best[1]


# Swings the racket of the stroke `name` by the keys of `stroke`, and where a video shows it like the player did (or the
# one the stroke takes its racket from, see RACKET_REFERENCES). Returns whether there is such a video.
def _swing_racket(rig, clip, name, stroke, hit):
    if name in AS_CAPTURED:
        face, keys = RACKET_SWINGS[AS_CAPTURED[name]]
        clip.swing_racket(_times(clip) - hit, keys, face)
        return True
    tracked = _follow_track(rig, clip, name, stroke, hit)
    entry = CALM_WRIST if name in CALM_WRISTS else WRIST_MODELS.get(name, WRIST_MODELS.get(stroke, (name, None)))
    model_name, begin = entry[:2]
    end = entry[2] if len(entry) > 2 else WRIST_MODEL_END
    if tracked and name in ALL_COMPLETE_CAPTURES and name not in WRIST_MODELS:
        return tracked
    if model_name != name:
        model, model_hit = _follow_model(rig, model_name)
        times = _times(clip) - hit
        share = mr.smoothstep((times - begin[0]) / (begin[1] - begin[0]))
        share *= 1.0 - mr.smoothstep((times - end[0]) / (end[1] - end[0]))
        square = 0.0 if name in NOT_SQUARED else 0.6
        square = square * np.exp(-((times / SQUARE_TIME) ** 2))
        clip.follow_wrist(times, model, _times(model) - model_hit, share, square)
    return tracked


# Leads the racket around the body before and after contact.
def _clear_racket(clip, hit):
    clip.clear_racket(_away_from_contact(clip, hit))


def _away_from_contact(clip, hit):
    times = _times(clip) - hit
    return 1.0 - mr.smoothstep((times - CLEAR_PAUSE[0] + 0.1) / 0.1) * mr.smoothstep((CLEAR_PAUSE[1] + 0.1 - times) / 0.1)


# The shortest waves the swing of the stroke `name` keeps (see SWING_WAVES).
def _swing_waves(name):
    return COMPLETE_WAVES if name in ALL_COMPLETE_CAPTURES else SWING_WAVES


# Makes the swing one round movement (see SWING_CORE) that leads the racket around the body.
def _round_swing(clip, hit, core, swing_waves):
    times = _times(clip) - hit
    away = np.maximum((core[0] - times) / SWING_FADE[0], (times - core[1]) / SWING_FADE[1])
    quick, calm = np.log(swing_waves)
    waves = np.exp(quick + (calm - quick) * mr.smoothstep(away)) * RATE
    clip.round_swing(waves, PELVIS_WAVE * RATE)
    _clear_racket(clip, hit)
    if clip.wrist_bend().max() > mr.WRIST_LIMIT + WRIST_TOLERANCE:
        clip.limit_wrist(_away_from_contact(clip, hit))
    # What that leaves of corners
    clip.round_swing(np.minimum(waves, CORNER_WAVE * RATE), CORNER_WAVE * RATE)


# The clip ending at `end` (s), slowing down to rest there over the last `rest` seconds.
def _ended(clip, end, rest):
    times = np.arange(int(round(end * RATE)) + 1) / RATE
    late = np.maximum(times - (end - rest), 0.0)
    return clip.sampled(np.minimum((times - late * late / (2.0 * rest)) * RATE, len(clip) - 1))


# The racket of _swing_racket as keyed or tracked.
def _follow_track(rig, clip, name, stroke, hit):
    face, keys = RACKET_SWINGS[stroke]
    times = _times(clip) - hit
    clip.swing_racket(times, keys, face)
    source = name if name in OWN_RACKETS or name in ALL_COMPLETE_CAPTURES else RACKET_REFERENCES.get(stroke, name)
    if source not in ALL_CAPTURES:
        source = name
    if source not in ALL_CAPTURES:
        return False
    file, stroke_type, start = ALL_CAPTURES[source][:3]
    folder = os.path.join(FILES_ROOT, "player", "mocap")
    path = os.path.join(folder, "rackets", file)
    if not os.path.exists(path):
        return False
    track = np.load(path)
    turn = mocap.capture_yaw(rig.object, os.path.join(folder, file), stroke_type, start)
    turn -= np.radians(TURNS.get(source, 0.0))
    turn = mr.axis_rotation(np.array([[0.0, 0.0, 1.0]]), np.array([turn]))[0]
    rackets = mr.frame(track["shaft"] @ turn.T, track["normal"] @ turn.T * face)
    clip.follow_racket(times, track["times"], rackets, track["weights"], WRIST_RELEASE)
    return True


# Puts the left hand on the racket's throat until the forward swing (`keys`, see THROAT_KEYS).
def _hold_throat(clip, markers, keys):
    key_times = [markers[marker] + offset for marker, offset, _ in keys]
    weight = mr.smoothstep(np.interp(_times(clip), key_times, [share for _, _, share in keys]))[:, None]
    shaft, _ = clip.racket()
    throat = clip.position("DEF-hand.R") + mr.to_blender(shaft) * THROAT_REACH
    throat = throat - clip.rotation("DEF-hand.L")[:, :, 1] * PALM_REACH
    clip.reach(mr.LEFT_ARM, clip.position("DEF-hand.L") * (1.0 - weight) + throat * weight)


def _times(clip):
    return np.arange(len(clip)) / RATE


def _still(clip, count):
    return mr.Clip(clip.rig, np.repeat(clip.basis[:1], count, 0), np.repeat(clip.root[:1], count, 0))


# Raises (or lowers) the racket hand (both hands of a two-handed stroke) by `height` (m) around contact
# (see HEIGHTS).
def _shift_contact(clip, markers, height, two_handed, knees):
    if height == 0.0:
        return
    key_times = [markers[marker] + offset for marker, offset, _ in HEIGHT_KEYS]
    weight = mr.smoothstep(np.interp(_times(clip), key_times, [share for _, _, share in HEIGHT_KEYS]))
    up = np.array([0.0, 0.0, 1.0])
    arms = (mr.RIGHT_ARM, mr.LEFT_ARM) if two_handed else (mr.RIGHT_ARM,)
    hands = [clip.position(arm[2]) + (height * weight)[:, None] * up for arm in arms]
    if height < 0.0:
        _bend_knees(clip, min(MAX_KNEE_BEND, -height * knees) * weight)
    for arm, hand in zip(arms, hands):
        before = clip.position(arm[2]) - clip.position(arm[1])
        clip.reach(arm, hand)
        lean = mr.rotation_between(before, clip.position(arm[2]) - clip.position(arm[1]))
        held = clip.rotation(arm[2])
        for share in RACKET_LEANS:
            clip.set_rotation(arm[2], mr.slerp(held, lean @ held, share))
            if clip.wrist_bend(arm[2]).max() < TURNING_BEND:
                break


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
def _hold_with_both_hands(rig, clip, hit, waves):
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
    # The hands settled closer to the body: the swing is rounded once more, and the left hand follows.
    _round_swing(clip, hit, SWING_CORE, waves)
    rotation = clip.rotation("DEF-hand.R")
    hold = rotation @ offset
    clip.set_rotation("DEF-hand.L", rotation @ turn)
    clip.reach(mr.LEFT_ARM, clip.position("DEF-hand.R") + hold)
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


# The rotation of the foot (or toe) `bone` standing flat on the ground, the foot pointing `yaw` (rad, about the
# vertical axis from armature space's x) per frame.
def _flat_foot(rig, side, bone, yaw):
    ankle, ball = (rig.rest[rig.index[name + side]][:3, 3] for name in ("DEF-foot.", "DEF-toe."))
    rest = np.arctan2(ball[1] - ankle[1], ball[0] - ankle[0])
    up = np.broadcast_to([0.0, 0.0, 1.0], (len(yaw), 3))
    return mr.axis_rotation(up, yaw - rest) @ rig.rest[rig.index[bone + side]][:3, :3]


# Lets the server stand on its feet until it takes off at `take_off` (s). The capture has them slide and hover a
# little; here the balls of the feet stay in place on the ground and only the heels rise. The back foot steps up to
# the front one within `step` (s; None: it stays, too). The body goes along with the feet.
def _plant_feet(clip, take_off, step):
    rig, times = clip.rig, _times(clip)
    ground = rig.rest[rig.index["DEF-toe.L"]][2, 3]
    last = int(round(take_off * RATE))
    balls = {side: clip.position("DEF-toe." + side) for side in "LR"}
    yaws, lifts = {}, {}
    for side in "LR":
        along = balls[side] - clip.position("DEF-foot." + side)
        yaws[side] = np.unwrap(np.arctan2(along[:, 1], along[:, 0]))
        pitch = np.arctan2(-along[:, 2], np.linalg.norm(along[:, :2], axis=1))
        lifts[side] = np.maximum(mr.smoothed(pitch - np.median(pitch[:20]), 2.0), 0.0)

    first = slice(0, last if step is None else int(round(step[0] * RATE)))
    apart = balls["R"] - balls["L"]
    spots = {"L": np.repeat(np.median(balls["L"][:last], axis=0)[None], len(clip), 0)}
    offset = np.median(apart[first], axis=0) * [1.0, 1.0, 0.0]
    print("stance %.2f m wide" % np.linalg.norm(offset))
    offset *= min(1.0, STAND_WIDTH / np.linalg.norm(offset))
    spots["R"] = spots["L"] + offset
    yaws["L"] = np.where(times < take_off, np.median(yaws["L"][:last]), yaws["L"])
    yaw = np.full(len(clip), np.median(yaws["R"][first]))
    lift = np.zeros(len(clip))
    if step is not None:
        beside = slice(int(round(step[1] * RATE)), last)
        offset = np.median(apart[beside], axis=0) * [1.0, 1.0, 0.0]
        offset *= min(1.0, PINPOINT_WIDTH / np.linalg.norm(offset))
        share = mr.smoothstep((times - step[0]) / (step[1] - step[0]))
        spots["R"] += (spots["L"] + offset - spots["R"]) * share[:, None]
        yaw += (np.median(yaws["R"][beside]) - yaw) * share
        lift = PINPOINT_LIFT * np.sin(np.pi * np.clip((times - step[0]) / (step[1] - step[0]), 0.0, 1.0)) ** 2
    for side in "LR":
        spots[side][:, 2] = ground

    # The body follows the feet on the ground, and flies on from there.
    shift = (spots["L"] - balls["L"] + spots["R"] - balls["R"]) / 2.0
    shift[last:] = shift[last - 1]
    lowest = np.minimum(balls["L"][:, 2], balls["R"][:, 2])
    shift[last:, 2] = ground - lowest[last:]
    clip.move_root(mr.smoothed(shift, 3.0))
    spots["R"][:, 2] += lift

    for side, leg, let_go in (("L", mr.LEFT_LEG, take_off), ("R", mr.RIGHT_LEG, take_off - BACK_FOOT_RELEASE)):
        stands = 1.0 - mr.smoothstep((times - let_go) / FOOT_RELEASE_TIME)
        captured = {bone: clip.rotation(bone + side) for bone in ("DEF-foot.", "DEF-toe.")}
        captured_ball = clip.position("DEF-toe." + side)
        heading = yaws["L"] if side == "L" else yaw
        flat = {bone: _flat_foot(rig, side, bone, heading) for bone in captured}
        across = np.stack([-np.sin(heading), np.cos(heading), np.zeros(len(clip))], axis=1)
        flat["DEF-foot."] = mr.axis_rotation(across, lifts[side]) @ flat["DEF-foot."]
        for bone in ("DEF-foot.", "DEF-toe."):
            clip.set_rotation(bone + side, mr.slerp(captured[bone], flat[bone], stands))
        ball = captured_ball + (spots[side] - captured_ball) * stands[:, None]
        clip.reach(leg, clip.position(leg[2]) + ball - clip.position("DEF-toe." + side))
        miss = np.linalg.norm(clip.position("DEF-toe." + side) - ball, axis=1)
        print("%s foot: off its place by %.3f m at most" % (side, miss.max()))


# Stands the player up by `share` (per frame): the hips over the middle between the feet, as high as the nearly straight
# legs (STAND_STRETCH) let them, the trunk going along.
def _stand_up(clip, share):
    none = np.zeros(len(clip))
    legs = (mr.LEFT_LEG, mr.RIGHT_LEG)
    ankles = [clip.position(leg[2]) for leg in legs]
    hips = [clip.position(leg[0]) for leg in legs]
    aside = (sum(ankles) - sum(hips)) / 2.0 * [1.0, 1.0, 0.0]
    raises = []
    for leg, hip, ankle in zip(legs, hips, ankles):
        knee = clip.position(leg[1])
        length = np.linalg.norm(knee - hip, axis=1) + np.linalg.norm(ankle - knee, axis=1)
        across = np.linalg.norm((ankle - hip - aside)[:, :2], axis=1)
        raises.append(ankle[:, 2] + np.sqrt((length * STAND_STRETCH) ** 2 - across**2) - hip[:, 2])
    height = np.maximum(np.minimum(*raises), 0.0)
    print("stands up by %.2f m" % height[0])
    clip.move_root((aside + np.stack([none, none, height], axis=1)) * share[:, None])
    for leg, ankle in zip(legs, ankles):
        clip.reach(leg, ankle)


def _serve(rig, name):
    clip, markers = _capture(rig, name)
    toss, jump = ALL_SERVES[name]
    _plant_feet(clip, jump[0], ALL_PINPOINT_STEPS.get(name))
    _stand_up(clip, 1.0 - mr.smoothstep(_times(clip) / (toss + STAND_LEAVE)))
    _jump(clip, *jump)
    clip.align_knees()
    # At ease until the arms go up for the toss
    clip.hang_shoulders(1.0 - mr.smoothstep(_times(clip) / toss))
    markers = {"toss": toss, "swing": markers["swing"], "hit": markers["hit"]}
    _swing_racket(rig, clip, name, name if name in RACKET_SWINGS else "serve", markers["hit"])
    clip = _followed_through(rig, clip, name, "serve", markers["hit"])
    clip = _ended(clip, markers["hit"] + SERVE_ENDS.get(name, SERVE_END), SERVE_REST)
    clip.limit_wrist()
    _round_swing(clip, markers["hit"], SERVE_CORE, _swing_waves(name))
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
    point = np.radians(25.0) * np.clip(lift / 0.10, 0.0, 1.0)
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


# A loop of HOPS.
def _hop(rig, hops, hop, **wait):
    clip = _wait(rig, **wait)
    cycle = np.linspace(0.0, 1.0, len(clip)) * hops % 1.0
    air = np.clip(cycle / HOP_AIR, 0.0, 1.0)
    lift = hop * 4.0 * air * (1.0 - air)
    ground = np.clip((cycle - HOP_AIR) / (1.0 - HOP_AIR), 0.0, 1.0)
    sink = HOP_SINK * np.sin(np.pi * ground) ** 2
    up = np.array([[0.0, 0.0, 1.0]])
    feet = {leg: clip.position(leg[2]) for leg in (mr.LEFT_LEG, mr.RIGHT_LEG)}
    clip.move_root((lift - sink)[:, None] * up)
    for leg, foot in feet.items():
        clip.reach(leg, foot + lift[:, None] * up)
    for side in ("L", "R"):
        _raise_heel(clip, side, 9.0 + 16.0 * lift / hop)
    clip.align_knees(4.0, 2.0)
    return clip


# The phase (cycles) and size, at the shares of a loop, of weight shifts of the sizes `shifts`: a bigger one takes longer,
# so that the loop does not tick like a clock.
def _uneven(share, shifts):
    sizes = np.array(shifts)
    ends = np.concatenate([[0.0], np.cumsum(sizes**0.5)])
    ends /= ends[-1]
    phase = np.interp(share, ends, np.arange(len(sizes) + 1.0))
    middles = np.concatenate([[ends[-2] / 2.0 + ends[-1] / 2.0 - 1.0], (ends[1:] + ends[:-1]) / 2.0])
    middles = np.append(middles, 1.0 + middles[1])
    return phase, np.interp(share, middles, np.concatenate([sizes[-1:], sizes, sizes[:1]]))


# A loop of WAITS: the feet stand still, the leg without the weight loosens and its heel comes up a little. The arms hold
# the racket ready.
def _wait(rig, length, shifts, stretch, width, lean, arms=0.0, twirl=0):
    file, first, last = WAIT_CAPTURE
    poses, _ = mocap.capture_poses(rig.object, os.path.join(FILES_ROOT, "player", "mocap", file), "footwork")
    motion = rig.clip_from_poses(poses)
    motion.smooth(2.0 * CAPTURE_SMOOTHING)
    clip = motion.sampled(np.arange(first * RATE, last * RATE + 0.5))
    left = (clip.position("DEF-thigh.L") - clip.position("DEF-thigh.R")).mean(axis=0)
    clip.turn_around(-np.arctan2(left[1], left[0]))
    clip.close()
    feet = {leg: clip.position(leg[2]).mean(axis=0) for leg in (mr.LEFT_LEG, mr.RIGHT_LEG)}
    middle = sum(feet.values()) / 2.0
    clip.move_root([-middle[0], -middle[1] + rig.rest[rig.index["DEF-foot.L"]][1, 3], 0.0])
    # One shift after the other, each as big as it should be
    share = np.linspace(0.0, 1.0, int(round(length * RATE)) + 1)
    phase, size = _uneven(share, shifts)
    clip.root[:, 0] -= clip.root[:, 0].mean()
    mean = mr.Clip(rig, mr.orthonormalized(clip.basis.mean(axis=0))[None], clip.root.mean(axis=0)[None])
    clip = clip.sampled(phase % 1.0 * (len(clip) - 1))
    clip = _still(mean, len(clip)).blended(clip, size)
    ready = _captured_stance(rig)
    for i, name in enumerate(rig.names):
        parent = i
        while parent != -1 and not rig.names[parent].startswith("DEF-shoulder"):
            parent = rig.parents[parent]
        if parent != -1:
            clip.basis[:, i] = ready.basis[0, i]
    right = np.broadcast_to(mr.to_blender([1.0, 0.0, 0.0]), (len(clip), 3))
    head = clip.rotation("DEF-spine.006")
    for bone in ("DEF-spine.001", "DEF-spine.003"):
        clip.turn(bone, mr.axis_rotation(right, np.full(len(clip), -np.radians(lean) / 2.0)))
    clip.set_rotation("DEF-spine.006", head)
    for arm in ("DEF-upper_arm.L", "DEF-upper_arm.R"):
        clip.turn(arm, mr.axis_rotation(right, np.full(len(clip), -np.radians(arms))))
    # The feet stand where they are on average, the leg with the weight nearly straight.
    spots, reach = {}, 0.0
    for leg, foot in feet.items():
        ankle = rig.rest[rig.index[leg[2]]][:3, 3]
        spots[leg] = np.array([np.sign(foot[0] - middle[0]) * width / 2.0, foot[1] - middle[1] + ankle[1], ankle[2]])
        hip, knee = clip.position(leg[0]), clip.position(leg[1])
        straight = np.linalg.norm(knee[0] - hip[0]) + np.linalg.norm(clip.position(leg[2])[0] - knee[0])
        aside = np.linalg.norm((hip - spots[leg])[:, :2], axis=1)
        height = ankle[2] + np.sqrt((straight * stretch) ** 2 - aside**2)
        reach = height - hip[:, 2] if leg == mr.LEFT_LEG else np.minimum(reach, height - hip[:, 2])
    clip.move_root(mr.smoothed(reach, 3.0)[:, None] * [0.0, 0.0, 1.0])
    sway = clip.position(mr.ROOT)[:, 0]
    sway = (sway - sway.mean()) / np.abs(sway - sway.mean()).max()
    for leg, side, away in ((mr.LEFT_LEG, "L", -sway), (mr.RIGHT_LEG, "R", sway)):
        flat = rig.rest[rig.index[leg[2]]][:3, :3]
        clip.reach(leg, np.broadcast_to(spots[leg], (len(clip), 3)))
        toes_out = clip.foot_direction(leg).mean(axis=0)
        ahead = mr.to_blender([0.0, 0.0, -1.0])
        turn = np.arctan2(toes_out[1], toes_out[0]) - np.arctan2(ahead[1], ahead[0])
        turn = np.clip(turn, -np.radians(WAIT_TOES_OUT), np.radians(WAIT_TOES_OUT))
        turn = mr.axis_rotation(np.array([[0.0, 0.0, 1.0]]), np.array([turn]))[0]
        clip.set_rotation(leg[2], np.broadcast_to(turn @ flat, (len(clip), 3, 3)))
        toe = "DEF-toe." + side
        clip.set_rotation(toe, np.broadcast_to(turn @ rig.rest[rig.index[toe]][:3, :3], (len(clip), 3, 3)))
        _raise_heel(clip, side, WAIT_HEEL * mr.smoothstep((away - 0.1) / 0.9))
    clip.align_knees(4.0, 2.0)
    if twirl:
        shaft, _ = clip.racket()
        spun = mr.smoothstep((share - TWIRL_TIME[0]) / (TWIRL_TIME[1] - TWIRL_TIME[0]))
        clip.turn(mr.RACKET_ATTACHMENT, mr.axis_rotation(mr.to_blender(shaft), 2.0 * np.pi * twirl * spun))
    return clip


# A loop of STEPS: the legs and the trunk of the capture, the feet standing still between the steps.
def _wait_steps(rig, name, file, first, last):
    poses, _ = mocap.capture_poses(rig.object, os.path.join(FILES_ROOT, "player", "mocap", file), "footwork")
    motion = rig.clip_from_poses(poses)
    motion.smooth(CAPTURE_SMOOTHING)
    clip = motion.sampled(np.arange(first * RATE, last * RATE + 0.5))
    left = (clip.position("DEF-thigh.L") - clip.position("DEF-thigh.R")).mean(axis=0)
    clip.turn_around(-np.arctan2(left[1], left[0]))
    clip.close()
    ready = _captured_stance(rig)
    for i in range(len(rig.names)):
        parent = i
        while parent != -1 and not rig.names[parent].startswith("DEF-shoulder"):
            parent = rig.parents[parent]
        if parent != -1:
            clip.basis[:, i] = ready.basis[0, i]
    # The chest faces the net more than in the capture, and the eyes stay on the opponent.
    across = clip.position("DEF-upper_arm.L") - clip.position("DEF-upper_arm.R")
    yaw = np.arctan2(across[:, 1], across[:, 0])
    up = np.broadcast_to([0.0, 0.0, 1.0], (len(clip), 3))
    print("%s: chest turned by %.0f..%.0f degrees" % (name, np.degrees(yaw.min()), np.degrees(yaw.max())))
    for bone in ("DEF-spine.001", "DEF-spine.003"):
        clip.turn(bone, mr.axis_rotation(up, -yaw * (1.0 - STEP_CHEST_TURN) / 2.0))
    clip.set_rotation("DEF-spine.006", np.broadcast_to(ready.rotation("DEF-spine.006"), (len(clip), 3, 3)))
    ground = rig.rest[rig.index["DEF-toe.L"]][2, 3]
    balls = {side: clip.position("DEF-toe." + side) for side in "LR"}
    middle = (balls["L"] + balls["R"]).mean(axis=0) / 2.0
    # The middle between the feet stays under the player, and the one standing lower is on the ground.
    low = mr.smoothed(np.minimum(balls["L"][:, 2], balls["R"][:, 2]), 3.0)
    up = np.array([0.0, 0.0, 1.0])
    toes = (ready.position("DEF-toe.L") + ready.position("DEF-toe.R"))[0] / 2.0
    clip.move_root((toes - middle) * [1.0, 1.0, 0.0] + (ground - low)[:, None] * up)
    for leg, side in ((mr.LEFT_LEG, "L"), (mr.RIGHT_LEG, "R")):
        ball = clip.position("DEF-toe." + side)
        stands = _standing(ball)
        spots = _between_steps(ball, stands, ground)
        clip.reach(leg, clip.position(leg[2]) + spots - ball)
        moved = np.linalg.norm(spots - ball, axis=1)
        print("%s: foot %s steps %d times, moved by %.3f m at most" % (
            name, side, np.sum(np.roll(stands, 1) & ~stands), moved.max()))
    clip.align_knees(4.0, 9.0)
    return clip


# Whether a foot stands on the ground, per frame of a loop, from the way of its ball.
def _standing(ball):
    speed = np.linalg.norm(np.gradient(ball, axis=0), axis=1) * RATE
    stands = (speed < STEP_STILL) & (ball[:, 2] < ball[:, 2].min() + STEP_LOW)
    stands[-1] = stands[0]
    shortest = int(round(STEP_SHORTEST * RATE))
    for start, end in _runs(stands):
        if end - start < shortest and start > 0 and end < len(stands):
            stands[start:end] = False
    return stands


# The parts (from, to) of `flags` that are set.
def _runs(flags):
    edges = np.flatnonzero(np.diff(np.concatenate([[0], np.asarray(flags, dtype=int), [0]])))
    return list(zip(edges[::2], edges[1::2]))


# The way of the ball of a foot in a loop that stays in its place while it `stands` and keeps the captured way in between.
def _between_steps(ball, stands, ground):
    count = len(ball)
    runs = _runs(stands)
    if not runs:
        return ball
    offsets, known = [], []
    whole = stands[0] and stands[-1] and len(runs) > 1
    for number, (start, end) in enumerate(runs):
        frames = np.arange(start, end)
        if whole and number in (0, len(runs) - 1):
            frames = np.concatenate([np.arange(*runs[0]), np.arange(*runs[-1])])
        spot = np.append(np.median(ball[frames, :2], axis=0), ground)
        offsets.append(spot - ball[start:end])
        known.append(np.arange(start, end))
    offsets, known = np.concatenate(offsets), np.concatenate(known)
    # Around the end of the loop, too
    times = np.concatenate([known - (count - 1), known, known + count - 1])
    values = np.tile(offsets, (3, 1))
    way = ball + np.stack([np.interp(np.arange(count), times, values[:, i]) for i in range(3)], axis=1)
    for start, end in _runs(~stands):
        share = (np.arange(start, end) - start + 1.0) / (end - start + 1.0)
        way[start:end, 2] = np.maximum(way[start:end, 2], ground + STEP_LIFT * np.sin(np.pi * share) ** 2)
    return way


# Raises the heel of a foot by `angles` (degrees, per frame) over the ball of the foot, which stays where it is.
def _raise_heel(clip, side, angles):
    leg = mr.LEFT_LEG if side == "L" else mr.RIGHT_LEG
    foot, toe = leg[2], "DEF-toe." + side
    ankle, ball, toes = clip.position(foot), clip.position(toe), clip.rotation(toe)
    ahead = mr.normalized((ball - ankle) * [1.0, 1.0, 0.0])
    turn = mr.axis_rotation(np.cross(ahead, [0.0, 0.0, -1.0]), np.radians(angles))
    clip.set_rotation(foot, turn @ clip.rotation(foot))
    clip.reach(leg, ball + (turn @ (ankle - ball)[:, :, None])[:, :, 0])
    clip.set_rotation(toe, toes)


# The left hand pushes the ball down and takes it up again (the game moves the ball between `drop` and
# `catch`); the racket hangs in the other hand. The player stands on the very spots its `serve` starts on, so that
# no foot moves between the bounces and the serve.
def _serve_bounce(rig, serve):
    file, first, last = BOUNCE
    poses, _ = mocap.capture_poses(rig.object, os.path.join(FILES_ROOT, "player", "mocap", file), "footwork")
    motion = rig.clip_from_poses(poses)
    motion.smooth(CAPTURE_SMOOTHING)
    clip = motion.sampled(np.arange(int(round((last - first) * RATE)) + 1) + first * RATE)
    clip.close()
    count = len(clip)
    start = _still(serve, 1)
    angles = []
    for pose in (clip, start):
        hips = pose.position("DEF-thigh.L").mean(axis=0) - pose.position("DEF-thigh.R").mean(axis=0)
        angles.append(np.arctan2(hips[1], hips[0]))
    clip.turn_around(angles[1] - angles[0])
    # From the hips down the player holds the pose the serve starts in; the trunk bends over the ball as captured.
    trunk = rig.index[TRUNK]
    bent = clip.rotation(TRUNK)
    for index in range(len(rig.names)):
        parent = index
        while parent not in (-1, trunk):
            parent = rig.parents[parent]
        if parent == -1:
            clip.basis[:, index] = start.basis[0, index]
    clip.root[:] = start.root[0]
    clip.set_rotation(TRUNK, bent)
    clip.hang_shoulders()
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
        hit = int(round(markers["hit"] * RATE))
        shaft, _ = clip.racket()
        forearm = mr.to_game(clip.rotation(mr.FOREARM_TWIST["DEF-hand.R"])[:, :, 1])
        angles = np.degrees(np.arccos(np.clip(np.sum(shaft * forearm, axis=1), -1.0, 1.0)))
        print("ANGLES %s %s" % (name, " ".join("%.0f" % angle for angle in angles[max(hit - 21, 0) : hit + 34 : 2])))
        head = mr.to_game(clip.position("DEF-hand.R")) + shaft * RACKET_REACH
        speed = np.linalg.norm(np.gradient(head, 1.0 / RATE, axis=0), axis=1)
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
