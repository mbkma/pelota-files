# What each player is recognized by: the hair, brows, beard and headwear head_sculptor.py makes for them.
# The shape of the body and the face is in their preset (player/presets/<name>.json); the colors are in the
# game (scenes/player/resources/appearances/). A name without an entry gets DEFAULT_LOOK. Work from photos.
#
# LOOKS[name]:
#   hair       a style of HAIR_STYLES, or (style, {changes})
#   brows      changes to BROWS (m, degrees)
#   beard      a beard of BEARDS, or (beard, {changes}), or None
#   headwear   None, "headband", "bandana" (a headband knotted at the back), "cap" or "cap_backward"
#   necklace, sleeveless, polo    True for a chain, a shirt without sleeves, a shirt with a polo collar
#
# PLAYER_BUILDS says how strong the legs and arms of each are.
#
# A hair style:
#   top, sides   how thick (m) the hair stands on top and at the sides; quiff: more at the front
#   hairline     changes to the hairline (elevation by azimuth, see head_sculptor.HAIRLINE)
#   comb         the directions it is combed in: forward, back, down, up, left, right, crown (away from the
#                crown), part (away from the part at x = part), each with a weight
#   strand       the kind of strands: STRAIGHT, WAVY or FRIZZY (columns of the strand texture)
#   strands, strand_depth, bumps    grooves (per m, share of the thickness) and bumps of the hair underneath
#   root         how dark the hair underneath is
#   even         0 to 1, how little the locks stand out from each other (short, neatly cut hair)
#   fade         sides cut to the skin, fading in up to this elevation
#   hoop         a thin band over the top of the head that holds the hair back: its elevation above the forehead,
#                width and height above the hair (m), where its ends are (degrees above the ears) and its shade
#   bun          hair tied at the back: its elevation, size (m) and cards
#   tail         a ponytail: the elevation it is tied at, its length and thickness (m), gravity, waves and cards;
#                "tie" in a comb is the direction to where it is tied
#   locks        layers of locks: how many (count, spacing in m), from where (azimuth, elevation), how long and
#                wide (m), lift (0 lying to 1 standing), mess (degrees), gravity, curl, hug (0 to 1, pulled to the
#                head), clearance (m, above the hair underneath), waves and wave_size (m), cards per lock, gather
#                (0 to 1, how much a lock narrows to its tip), frizz (m), hoop ("before" or "behind" the hoop only)

from head_sculptor import FRIZZY, STRAIGHT, WAVY

BROWS = {"gap": 0.011, "length": 0.043, "height": 0.0195, "angle": 7.0, "arch": 0.004, "thick": 0.0085, "raise": 0.0010}

BEARDS = {
    "shadow": {"mustache": 0.22, "chin": 0.24, "jaw": 0.20},
    "light_stubble": {"mustache": 0.40, "chin": 0.42, "jaw": 0.32},
    "stubble": {"mustache": 0.62, "chin": 0.65, "jaw": 0.55},
    "short": {"mustache": 0.75, "chin": 0.85, "jaw": 0.75, "length": 0.0015},
    "full": {"mustache": 0.9, "chin": 1.0, "jaw": 1.0, "length": 0.0055, "cheek": 0.003},
    "goatee": {"mustache": 0.6, "chin": 0.85, "jaw": 0.18, "length": 0.0012},
    "mustache": {"mustache": 0.7, "chin": 0.35, "jaw": 0.10, "length": 0.0008},
}

## Short hair lying down at the sides and the back of the head
SHORT_SIDES = {"count": 230, "spacing": 0.0075, "azimuth": (48, 180), "elevation": (-40, 42), "length": 0.026, "width": 0.0125, "comb": {"down": 1.0, "back": 0.45}, "lift": 0.10, "mess": 9, "hug": 0.8, "clearance": 0.0004, "rings": 4, "cards": 3, "tilt": 0.15}
## Hair falling behind the ears and down the neck
NECK_WAVES = {"count": 110, "spacing": 0.010, "azimuth": (88, 180), "elevation": (-38, 25), "width": 0.020, "comb": {"down": 1.0, "back": 0.35}, "lift": 0.10, "mess": 10, "gravity": 0.6, "clearance": 0.002, "frizz": 0.003}

HAIR_STYLES = {
    # No hair at all, only its shadow on the scalp
    "shaved": {"shaved": 0.22},
    # Shaved to a few millimeters
    "buzz": {"top": 0.0022, "sides": 0.0012, "strands": 60, "strand_depth": 0.2, "edge": 4.0, "root": 0.8},
    # Short on top over faded sides, brushed forward
    "crop": {
        "top": 0.013, "sides": 0.004, "fade": 15.0, "comb": {"forward": 1.0, "crown": 0.4}, "edge": 12.0,
        "locks": [
            {"count": 230, "spacing": 0.0085, "elevation": (16, 90), "length": 0.032, "width": 0.015, "lift": 0.22, "mess": 18, "gravity": 0.15, "hug": 0.35, "clearance": 0.001, "rings": 5},
            {"count": 44, "spacing": 0.006, "azimuth": (0, 48), "elevation": (36, 50), "length": 0.024, "width": 0.013, "lift": 0.28, "mess": 14, "gravity": 0.2, "clearance": 0.001, "rings": 4},
        ],
    },
    # Short and thick, combed forward and up at the front
    "thick_short": {
        "top": 0.016, "sides": 0.006, "comb": {"forward": 0.9, "crown": 0.5}, "edge": 9.0,
        "locks": [
            {"count": 230, "spacing": 0.0085, "elevation": (30, 90), "length": 0.034, "width": 0.016, "lift": 0.26, "mess": 14, "hug": 0.2, "clearance": 0.001, "rings": 5},
            {"count": 44, "spacing": 0.007, "azimuth": (0, 46), "elevation": (35, 54), "length": 0.028, "width": 0.014, "lift": 0.45, "mess": 14, "comb": {"forward": 0.6, "up": 0.8}, "clearance": 0.001, "rings": 5},
            SHORT_SIDES,
        ],
    },
    # Short, standing up in spikes at the front
    "spiky": {
        "top": 0.017, "sides": 0.005, "comb": {"up": 0.9, "back": 0.3, "crown": 0.2}, "edge": 9.0,
        "locks": [
            {"count": 230, "spacing": 0.0085, "elevation": (30, 90), "length": 0.036, "width": 0.015, "lift": 0.62, "mess": 22, "clearance": 0.001, "rings": 5, "gather": 0.7},
            SHORT_SIDES,
        ],
    },
    # Short, dense and neat: cropped sides fading in, the top brushed up a little
    "neat_short": {
        "top": 0.015, "sides": 0.0045, "fade": -30.0, "even": 0.75, "strand_depth": 0.3, "comb": {"forward": 0.8, "up": 0.15, "crown": 0.4}, "edge": 16.0, "root": 0.85, "strand": STRAIGHT,
        "locks": [
            {"count": 420, "spacing": 0.0062, "elevation": (28, 90), "length": 0.021, "width": 0.0105, "lift": 0.24, "mess": 7, "hug": 0.35, "clearance": 0.0008, "rings": 5, "cards": 4, "frizz": 0.0008, "inset": 1.0},
            {"count": 300, "spacing": 0.0062, "azimuth": (46, 180), "elevation": (-42, 40), "length": 0.013, "width": 0.0095, "comb": {"down": 1.0, "back": 0.3}, "lift": 0.07, "mess": 6, "hug": 0.8, "clearance": 0.0002, "rings": 3, "cards": 3, "tilt": 0.1, "frizz": 0.0004, "inset": 1.0},
        ],
    },
    # Light, tousled and swept up off a receding hairline
    "swept_up": {
        "top": 0.012, "sides": 0.006, "quiff": 0.004, "comb": {"up": 0.55, "back": 0.45, "crown": 0.5}, "edge": 10.0, "strand": WAVY, "root": 0.75,
        "hairline": {0: 41, 14: 43, 30: 50, 44: 45, 60: 24},
        "locks": [
            {"count": 300, "spacing": 0.0075, "elevation": (34, 90), "length": 0.040, "width": 0.012, "lift": 0.40, "mess": 24, "gravity": 0.10, "hug": 0.1, "waves": 0.55, "wave_size": 0.004, "clearance": 0.0008, "rings": 7, "cards": 4, "frizz": 0.002, "inset": 1.0},
            {**SHORT_SIDES, "count": 280, "spacing": 0.0066, "length": 0.026, "width": 0.0105, "mess": 13},
        ],
    },
    # Combed to the side from a part
    "side_part": {
        "top": 0.014, "sides": 0.006, "quiff": 0.008, "part": -0.035, "comb": {"part": 1.0, "back": 0.35}, "edge": 9.0,
        "locks": [
            {"count": 190, "spacing": 0.009, "elevation": (34, 90), "length": 0.056, "width": 0.018, "lift": 0.18, "mess": 7, "hug": 0.45, "clearance": 0.001},
            SHORT_SIDES,
        ],
    },
    # Falling to both sides from a part in the middle, over the brows
    "curtains": {
        "top": 0.016, "sides": 0.008, "quiff": 0.006, "part": 0.012, "comb": {"part": 1.0, "forward": 0.35}, "strand": STRAIGHT,
        "locks": [
            {"count": 170, "spacing": 0.009, "elevation": (32, 90), "length": 0.080, "width": 0.018, "lift": 0.26, "mess": 9, "gravity": 0.30, "hug": 0.2, "waves": 0.4, "wave_size": 0.004, "rings": 8, "clearance": 0.001},
            {**SHORT_SIDES, "length": 0.045},
        ],
    },
    # Thin and short, far back at the temples
    "receding": {
        "top": 0.008, "sides": 0.004, "comb": {"forward": 0.8, "crown": 0.5}, "edge": 12.0, "strand": WAVY,
        "hairline": {0: 40, 16: 42, 32: 50, 46: 44, 60: 22},
        "locks": [
            {"count": 230, "spacing": 0.0075, "elevation": (38, 90), "length": 0.030, "width": 0.013, "lift": 0.26, "mess": 22, "gravity": 0.1, "hug": 0.3, "waves": 0.5, "wave_size": 0.003, "clearance": 0.0006, "rings": 5, "cards": 3},
            SHORT_SIDES,
        ],
    },
    # A mop of loose curls
    "curly_mop": {
        "top": 0.022, "sides": 0.013, "comb": {"crown": 1.0}, "strand": WAVY,
        "locks": [
            {"count": 230, "spacing": 0.0095, "elevation": (-40, 90), "length": 0.062, "width": 0.017, "lift": 0.36, "mess": 34, "gravity": 0.30, "hug": 0.15, "waves": 1.3, "wave_size": 0.007, "rings": 10, "clearance": 0.001, "frizz": 0.004},
        ],
    },
    # Medium long, tousled
    "tousled": {
        "top": 0.019, "sides": 0.008, "comb": {"crown": 0.9, "forward": 0.5}, "strand": WAVY,
        "locks": [
            {"count": 220, "spacing": 0.009, "elevation": (24, 90), "length": 0.052, "width": 0.017, "lift": 0.32, "mess": 24, "gravity": 0.2, "hug": 0.15, "waves": 0.6, "wave_size": 0.005, "rings": 7, "clearance": 0.001, "frizz": 0.003},
            {**SHORT_SIDES, "length": 0.034, "mess": 16},
        ],
    },
    # Tight, short curls over faded sides
    "short_curls": {
        "top": 0.016, "sides": 0.004, "fade": 13.0, "bumps": 0.5, "strand_depth": 0.0, "edge": 14.0, "strand": FRIZZY, "root": 0.6,
        "locks": [
            {"count": 420, "spacing": 0.006, "elevation": (12, 90), "length": 0.021, "width": 0.011, "lift": 0.6, "mess": 80, "curl": 2.2, "waves": 1.0, "wave_size": 0.003, "rings": 6, "cards": 3, "tilt": 1.0, "clearance": 0.0, "frizz": 0.003},
        ],
    },
    # Dense, round afro hair
    "afro": {
        "top": 0.030, "sides": 0.014, "bumps": 0.3, "strand_depth": 0.0, "strand": FRIZZY, "root": 0.6,
        "locks": [
            {"count": 560, "spacing": 0.006, "elevation": (-36, 90), "length": 0.020, "width": 0.012, "lift": 0.65, "mess": 90, "curl": 2.2, "rings": 5, "cards": 3, "tilt": 1.0, "clearance": 0.0, "frizz": 0.003},
        ],
    },
    # Medium long, swept back
    "swept_back": {
        "top": 0.013, "sides": 0.007, "comb": {"back": 1.0, "down": 0.25},
        "locks": [
            {"count": 210, "spacing": 0.009, "elevation": (20, 90), "length": 0.070, "width": 0.017, "lift": 0.16, "mess": 9, "gravity": 0.10, "hug": 0.4, "clearance": 0.001, "rings": 7},
            {**NECK_WAVES, "length": 0.045, "waves": 0.4, "wave_size": 0.004},
        ],
    },
    # Long, pulled back into a bun
    "bun": {
        "top": 0.009, "sides": 0.006, "comb": {"back": 1.0, "down": 0.1}, "strand": WAVY, "bun": {"elevation": 12.0, "size": 0.030, "cards": 150},
        "locks": [
            {"count": 230, "spacing": 0.0085, "elevation": (0, 90), "length": 0.085, "width": 0.017, "lift": 0.10, "mess": 6, "hug": 0.75, "clearance": 0.001, "rings": 8, "waves": 0.3, "wave_size": 0.002},
            {**NECK_WAVES, "count": 60, "length": 0.050, "waves": 1.2, "wave_size": 0.006, "rings": 8},
        ],
    },
    # Long, pulled back into a ponytail
    "ponytail": {
        "top": 0.008, "sides": 0.005, "comb": {"tie": 1.0}, "edge": 16.0, "root": 0.8, "strand_depth": 0.45,
        "hairline": {0: 35, 20: 36, 38: 35, 52: 28, 62: 15},
        "tail": {"elevation": 26.0, "length": 0.25, "size": 0.027, "waves": 0.5},
        "locks": [
            {"count": 300, "spacing": 0.0075, "elevation": (-44, 90), "length": 0.070, "width": 0.014, "lift": 0.05, "mess": 5, "hug": 0.9, "clearance": 0.0008, "rings": 8},
        ],
    },
    # Thick waves grown over the ears and down the nape, brushed up and back off the forehead
    "grown_waves": {
        "top": 0.015, "sides": 0.010, "quiff": 0.003, "part": -0.015, "comb": {"back": 1.0, "part": 0.6, "up": 0.15}, "strand": WAVY, "edge": 26.0, "root": 0.7,
        "hairline": {0: 40, 7: 42, 14: 43, 20: 46, 28: 46, 36: 42, 44: 35, 54: 27},
        "locks": [
            {"count": 200, "spacing": 0.0086, "elevation": (40, 90), "length": 0.105, "width": 0.019, "lift": 0.26, "mess": 13, "gravity": 0.36, "hug": 0.12, "waves": 1.4, "wave_size": 0.008, "rings": 12, "clearance": 0.003, "frizz": 0.003, "gather": 0.3},
            {"count": 46, "spacing": 0.0070, "azimuth": (0, 48), "elevation": (38, 52), "length": 0.105, "width": 0.016, "comb": {"back": 0.8, "up": 0.6, "part": 0.8}, "lift": 0.36, "mess": 9, "gravity": 0.42, "waves": 1.2, "wave_size": 0.007, "rings": 12, "clearance": 0.003, "frizz": 0.003, "inset": 0.5, "gather": 0.3},
            {"count": 270, "spacing": 0.0082, "azimuth": (50, 180), "elevation": (-38, 42), "length": 0.090, "width": 0.019, "comb": {"down": 1.0, "back": 0.8}, "lift": 0.24, "mess": 14, "gravity": 0.50, "waves": 1.7, "wave_size": 0.009, "rings": 12, "clearance": 0.003, "frizz": 0.003, "gather": 0.3},
        ],
    },
    # Long waves held back by a thin hoop: sleek from the forehead to the hoop, loose and full behind it and down the nape
    "held_back_waves": {
        "top": 0.0065, "sides": 0.004, "comb": {"back": 1.0, "up": 0.1}, "strand": WAVY, "edge": 34.0, "root": 0.85, "strand_depth": 0.4,
        "hairline": {0: 47, 10: 47.5, 20: 48, 30: 47, 38: 42, 46: 33, 54: 20, 62: 6, 69: -10, 79: -14, 85: 4},
        "hoop": {"elevation": 72.0, "width": 0.006, "height": 0.0065, "ends": 28.0, "shade": 0.25},
        "locks": [
            {"count": 190, "spacing": 0.0062, "azimuth": (0, 62), "elevation": (22, 90), "hoop": "before", "length": 0.052, "width": 0.012, "comb": {"back": 1.0, "up": 0.25}, "lift": 0.03, "mess": 5, "hug": 0.95, "waves": 0.4, "wave_size": 0.0015, "rings": 8, "clearance": 0.0003, "frizz": 0.001, "inset": 0.0, "gather": 0.15, "tilt": 0.12},
            {"count": 130, "spacing": 0.0065, "azimuth": (50, 112), "elevation": (12, 52), "length": 0.070, "width": 0.015, "comb": {"back": 1.0, "down": 0.18}, "lift": 0.08, "mess": 6, "hug": 0.7, "waves": 0.8, "wave_size": 0.003, "rings": 9, "clearance": 0.001, "frizz": 0.002, "gather": 0.2, "tilt": 0.15},
            {"count": 210, "spacing": 0.0088, "elevation": (28, 90), "hoop": "behind", "length": 0.100, "width": 0.018, "comb": {"back": 1.0, "down": 0.25}, "lift": 0.36, "mess": 13, "gravity": 0.34, "hug": 0.05, "waves": 1.2, "wave_size": 0.009, "rings": 13, "clearance": 0.006, "frizz": 0.0025, "gather": 0.5},
            {"count": 210, "spacing": 0.0088, "azimuth": (108, 180), "elevation": (-36, 34), "length": 0.095, "width": 0.018, "comb": {"down": 1.0, "back": 0.9}, "lift": 0.30, "mess": 10, "gravity": 0.36, "waves": 1.7, "wave_size": 0.009, "rings": 12, "clearance": 0.004, "frizz": 0.0025, "gather": 0.5},
            # Short hair in front of the ears
            {"count": 170, "spacing": 0.0028, "azimuth": (44, 92), "elevation": (-14, 34), "length": 0.020, "width": 0.009, "comb": {"down": 1.0, "back": 0.5}, "lift": 0.03, "mess": 6, "hug": 0.95, "rings": 4, "clearance": 0.0003, "inset": 0.5, "tilt": 0.1},
        ],
    },
    # Long waves down to the neck
    "long_waves": {
        "top": 0.015, "sides": 0.011, "comb": {"back": 0.9, "down": 0.5, "part": 0.4}, "strand": WAVY,
        "locks": [
            {"count": 170, "spacing": 0.0095, "elevation": (25, 90), "length": 0.105, "width": 0.019, "lift": 0.18, "mess": 10, "gravity": 0.30, "hug": 0.25, "waves": 1.2, "wave_size": 0.006, "rings": 10, "clearance": 0.001, "frizz": 0.004},
            {**NECK_WAVES, "count": 150, "length": 0.100, "waves": 1.5, "wave_size": 0.008, "rings": 11},
        ],
    },
}

## Shapes (MakeHuman's targets, for both sides) that make the legs and arms of a build
BUILDS = {
    # Long, thin muscles over narrow knees
    "lean": {"upperleg-muscle-incr": 0.18, "upperleg-fat-decr": 0.55, "lowerleg-muscle-incr": 0.12, "lowerleg-fat-decr": 0.45, "lowerarm-muscle-incr": 0.18},
    # Thin all over
    "slim": {"upperleg-fat-decr": 0.55, "upperleg-scale-horiz-decr": 0.15, "lowerleg-fat-decr": 0.50, "lowerleg-scale-horiz-decr": 0.06},
    "athletic": {"upperleg-muscle-incr": 0.30, "upperleg-fat-decr": 0.25, "lowerleg-muscle-incr": 0.12, "lowerleg-fat-decr": 0.25, "lowerarm-muscle-incr": 0.22, "upperarm-muscle-incr": 0.08},
    # Strong thighs, calves like the athletic ones
    "powerful": {"upperleg-muscle-incr": 0.55, "upperleg-scale-depth-incr": 0.08, "lowerleg-muscle-incr": 0.12, "lowerleg-fat-decr": 0.20, "lowerarm-muscle-incr": 0.35, "upperarm-muscle-incr": 0.28, "upperarm-shoulder-muscle-incr": 0.18},
}
## The trunk of an athlete, seen when the shirt is off or sticks to it
TRUNK = [{"target": "torso-muscle-dorsi-incr", "value": 0.3}, {"target": "torso-muscle-pectoral-incr", "value": 0.25}, {"target": "stomach-tone-incr", "value": 0.4}]
## The seat of each build, and of players whose own is bigger or smaller: -1 flat, 0 as in the preset, 1 full, 2 full and
## strong. It looks bigger in play than on a body that stands straight: players bend forward from the hips.
SEATS = {"lean": -0.6, "slim": -0.75, "athletic": -0.35, "powerful": 0.1}
PLAYER_SEATS = {
    "nadal": 0.7, "alcaraz": 0.3, "shelton": 0.3, "tiafoe": 0.3, "fils": 0.3, "berrettini": 0.2, "ruud": 0.1, "sinner": -0.2,
    "musetti": -0.2, "djokovic": -0.5, "zverev": -0.5, "de-minaur": -0.6, "bublik": -0.9, "medvedev": -1.0,
}
PLAYER_BUILDS = {
    "lean": "djokovic de-minaur nakashima dimitrov tsitsipas auger-aliassime mensik fritz hurkacz paul francisco-cerundolo humbert norrie van-assche tirante etcheverry carreno-busta fery generic_d generic_g",
    "slim": "cilic damm droguet zheng wong de-jong sinner medvedev zverev bublik korda michelsen jodar buse blockx landaluce quinn merida bellucci mannarino generic_l",
    "powerful": "basilashvili medjedovic alcaraz shelton tiafoe berrettini nadal fils fonseca khachanov struff ruud wawrinka mpetshi-perricard darderi vacherot halys baez generic_j generic_f",
}


def build_of(name):
    """The shapes of the build of player `name`, as targets of a preset; children have none of an athlete's."""
    if name.startswith("kid_"):
        return []
    build = next((b for b, names in PLAYER_BUILDS.items() if name in names.split()), "athletic")
    return [{"target": side + shape, "value": value} for shape, value in BUILDS[build].items() for side in ("l-", "r-")] + seat_of(
        PLAYER_SEATS.get(name, SEATS[build])
    ) + TRUNK


def seat_of(size):
    shapes = {
        "buttocks-volume-decr": -size,
        "buttocks-volume-incr": min(size, 1.0),
        "pelvis-tone-incr": size - 1.0,
    }
    return [{"target": shape, "value": value} for shape, value in shapes.items() if value > 0.0]


## Thin and soft, as children have them
KID_BROWS = {"thick": 0.0062, "angle": 4.0, "length": 0.037, "height": 0.0165, "arch": 0.0025}

DEFAULT_LOOK = {"hair": "crop", "brows": {}, "beard": None, "headwear": None}

LOOKS = {
    "djokovic": {"hair": ("neat_short", {"hairline": {0: 40, 24: 40, 38: 38, 50: 30, 60: 18, 70: 5}}), "brows": {"thick": 0.0088, "angle": 3.0, "arch": 0.0035, "gap": 0.0095, "height": 0.0165}, "beard": ("short", {"mustache": 0.9, "chin": 1.0, "jaw": 0.9, "length": 0.0032, "cheek": 0.002}), "polo": True},
    "nadal": {"hair": ("swept_back", {"top": 0.009, "hairline": {0: 46, 30: 50, 42: 46}}), "brows": {"thick": 0.0085, "angle": 11.0, "arch": 0.005, "gap": 0.012}, "beard": "shadow", "headwear": "bandana", "sleeveless": True},
    "federer": {"hair": ("swept_back", {"top": 0.014, "part": -0.03, "comb": {"back": 1.0, "part": 0.5, "down": 0.25}, "strand": WAVY, "hairline": {0: 42, 14: 43, 30: 47, 44: 43, 60: 22}, "locks": [
        {"count": 230, "spacing": 0.0086, "elevation": (24, 90), "length": 0.075, "width": 0.017, "lift": 0.22, "mess": 12, "gravity": 0.16, "hug": 0.3, "waves": 0.9, "wave_size": 0.006, "clearance": 0.001, "rings": 9, "frizz": 0.002},
        {**NECK_WAVES, "length": 0.045, "waves": 0.8, "wave_size": 0.005},
    ]}), "brows": {"thick": 0.0100, "angle": 7.0, "arch": 0.0035, "gap": 0.0095, "height": 0.0165}, "beard": "shadow", "headwear": "headband", "polo": True},
    "wawrinka": {"hair": ("tousled", {"top": 0.017, "sides": 0.006, "quiff": 0.005, "comb": {"up": 0.6, "back": 0.5, "part": 0.4, "crown": 0.4}, "part": -0.03, "hairline": {0: 43, 14: 44, 30: 48, 44: 43, 60: 23}}), "brows": {"thick": 0.0095, "angle": 4.0, "arch": 0.003, "height": 0.017}, "beard": ("short", {"mustache": 0.8, "chin": 0.95, "jaw": 0.85, "length": 0.003, "cheek": 0.002})},
    "alcaraz": {"hair": "held_back_waves", "brows": {"thick": 0.0105, "angle": 5.0, "arch": 0.004, "gap": 0.0095, "height": 0.0185}, "beard": ("short", {"mustache": 0.8, "jaw": 0.8, "length": 0.003, "cheek": 0.002})},
    "sinner": {"hair": ("curly_mop", {"sides": 0.005, "locks": [
        {"count": 230, "spacing": 0.0088, "elevation": (26, 90), "length": 0.050, "width": 0.016, "lift": 0.36, "mess": 34, "gravity": 0.25, "hug": 0.15, "waves": 1.2, "wave_size": 0.006, "rings": 9, "clearance": 0.001, "frizz": 0.004},
        {**SHORT_SIDES, "length": 0.020, "mess": 16},
    ]}), "brows": {"thick": 0.0065, "angle": 5.0}, "headwear": "cap", "polo": True},
    "medvedev": {"hair": ("side_part", {"top": 0.008, "sides": 0.003, "part": -0.03, "quiff": 0.002, "strand": WAVY, "hairline": {0: 41, 14: 42, 30: 49, 44: 43, 60: 22}}), "brows": {"thick": 0.0070, "angle": 4.0, "arch": 0.003, "height": 0.017}, "beard": ("goatee", {"mustache": 0.75, "chin": 1.0, "jaw": 0.6, "length": 0.0032})},
    "zverev": {"hair": ("bun", {"hairline": {0: 44, 30: 46}}), "brows": {"thick": 0.0075, "angle": 4.0, "arch": 0.003, "height": 0.0175}, "beard": ("goatee", {"mustache": 0.75, "chin": 0.95, "jaw": 0.5, "length": 0.0032}), "headwear": "headband", "necklace": True},
    "tsitsipas": {"hair": "long_waves", "brows": {"thick": 0.0085, "angle": 6.0, "height": 0.018}, "beard": "short", "headwear": "headband"},
    "rublev": {"hair": ("long_waves", {"top": 0.018, "sides": 0.014}), "brows": {"thick": 0.0070, "angle": 5.0}, "headwear": "headband"},
    "ruud": {"hair": "thick_short", "brows": {"thick": 0.0075, "angle": 5.0}, "beard": "light_stubble", "headwear": "bandana"},
    "auger-aliassime": {"hair": "short_curls", "brows": {"thick": 0.0085, "angle": 6.0}, "beard": "shadow"},
    "shelton": {"hair": ("curly_mop", {"locks": [{"count": 330, "spacing": 0.0078, "elevation": (-20, 90), "length": 0.04, "width": 0.013, "lift": 0.42, "mess": 45, "gravity": 0.15, "curl": 0.9, "waves": 1.2, "wave_size": 0.005, "rings": 8, "clearance": 0.001, "frizz": 0.004}], "sides": 0.007}), "brows": {"thick": 0.008}, "sleeveless": True},
    "fritz": {"hair": ("swept_back", {"part": 0.0, "comb": {"part": 0.6, "back": 1.0, "down": 0.2}, "strand": WAVY}), "brows": {"thick": 0.0085, "angle": 2.0}, "beard": "light_stubble", "headwear": "headband"},
    "de-minaur": {"hair": ("side_part", {"quiff": 0.014, "sides": 0.009, "strand": WAVY}), "brows": {"thick": 0.009, "angle": 6.0}, "beard": "shadow"},
    "tiafoe": {"hair": "buzz", "brows": {"thick": 0.0075}, "beard": ("full", {"length": 0.003}), "headwear": "headband", "necklace": True},
    "musetti": {"hair": ("grown_waves", {"sides": 0.008}), "brows": {"thick": 0.0095, "angle": 5.0}, "beard": "stubble", "headwear": "cap_backward"},
    "fils": {"hair": "short_curls", "brows": {"thick": 0.0085}, "beard": "mustache", "necklace": True},
    "mensik": {"hair": ("crop", {"top": 0.017, "sides": 0.006, "fade": -10.0, "strand": STRAIGHT, "hairline": {0: 40, 24: 40, 40: 37, 52: 28, 62: 18}, "locks": [
        {"count": 330, "spacing": 0.0072, "elevation": (24, 90), "length": 0.036, "width": 0.012, "lift": 0.24, "mess": 13, "gravity": 0.15, "hug": 0.3, "clearance": 0.001, "rings": 6, "frizz": 0.001},
        {"count": 60, "spacing": 0.0055, "azimuth": (0, 46), "elevation": (38, 54), "length": 0.034, "width": 0.010, "lift": 0.30, "mess": 16, "gravity": 0.35, "clearance": 0.0015, "rings": 6, "frizz": 0.001},
        SHORT_SIDES,
    ]}), "brows": {"thick": 0.0085, "angle": 4.0}},
    "lehecka": {"hair": "crop", "brows": {"thick": 0.0065}, "beard": "shadow"},
    "paul": {"hair": "tousled", "brows": {"thick": 0.0085, "angle": 4.0}, "beard": "shadow", "headwear": "cap_backward"},
    "bublik": {"hair": ("swept_back", {"top": 0.014, "part": -0.03, "comb": {"back": 1.0, "part": 0.8, "down": 0.3}}), "brows": {"thick": 0.0065, "angle": 4.0}, "beard": "light_stubble"},
    "khachanov": {"hair": ("tousled", {"hairline": {0: 42, 30: 44}}), "brows": {"thick": 0.01, "angle": 4.0, "height": 0.018}, "beard": ("full", {"length": 0.0035}), "necklace": True},
    "fonseca": {"hair": ("thick_short", {"top": 0.017}), "brows": {"thick": 0.0085, "angle": 4.0}, "headwear": "cap"},
    "shapovalov": {"hair": ("tousled", {"top": 0.017, "comb": {"forward": 1.0, "crown": 0.5}}), "brows": {"thick": 0.0065}, "beard": "light_stubble", "headwear": "headband"},
    "berrettini": {"hair": "thick_short", "brows": {"thick": 0.01, "angle": 7.0}, "beard": "short", "headwear": "cap_backward", "necklace": True},
    "hurkacz": {"hair": ("tousled", {"top": 0.021, "sides": 0.006}), "brows": {"thick": 0.007, "angle": 5.0}, "beard": "stubble"},
    "dimitrov": {"hair": "thick_short", "brows": {"thick": 0.009, "angle": 6.0}, "beard": "stubble", "headwear": "headband"},
    "mpetshi-perricard": {"hair": ("afro", {"top": 0.026, "fade": 10.0}), "brows": {"thick": 0.0075}, "beard": "light_stubble"},
    "cobolli": {"hair": "tousled", "brows": {"thick": 0.0085, "angle": 6.0}, "beard": "shadow", "necklace": True},
    "humbert": {"hair": ("curly_mop", {"top": 0.02, "sides": 0.007, "locks": [{"count": 330, "spacing": 0.0078, "elevation": (-30, 90), "length": 0.036, "width": 0.014, "lift": 0.38, "mess": 36, "gravity": 0.15, "curl": 0.5, "waves": 1.0, "wave_size": 0.005, "rings": 7, "clearance": 0.001, "frizz": 0.003}]}), "brows": {"thick": 0.008, "angle": 5.0}, "polo": True},
    "struff": {"hair": "thick_short", "brows": {"thick": 0.0065, "angle": 3.0}, "beard": "stubble", "headwear": "cap_backward"},
    "moutet": {"hair": "thick_short", "brows": {"thick": 0.0085}, "beard": "full", "headwear": "cap"},
    "norrie": {"hair": ("swept_back", {"top": 0.015}), "brows": {"thick": 0.0075}, "beard": "short", "necklace": True},
    "korda": {"hair": "curtains", "brows": {"thick": 0.006}, "necklace": True},
    "davidovich-fokina": {"hair": "crop", "brows": {"thick": 0.007, "angle": 7.0}, "beard": "shadow", "headwear": "headband", "necklace": True},
    "griekspoor": {"hair": "thick_short", "brows": {"thick": 0.0065, "angle": 4.0}, "beard": "light_stubble", "headwear": "cap_backward", "polo": True},
    "tien": {"hair": ("thick_short", {"hairline": {0: 35, 30: 35}}), "brows": {"thick": 0.007, "angle": 4.0}, "headwear": "cap"},
    "nakashima": {"hair": ("spiky", {"hairline": {0: 37, 30: 37}}), "brows": {"thick": 0.0085, "angle": 5.0}},
    "michelsen": {"hair": ("curly_mop", {"top": 0.021, "sides": 0.008}), "brows": {"thick": 0.007}},
    "sonego": {"hair": "thick_short", "brows": {"thick": 0.0085, "angle": 5.0}, "beard": "light_stubble", "headwear": "bandana"},
    "tabilo": {"hair": "thick_short", "brows": {"thick": 0.009, "angle": 6.0}, "beard": "light_stubble", "headwear": "cap_backward", "polo": True},
    "francisco-cerundolo": {"hair": ("tousled", {"top": 0.014, "sides": 0.005})},
    "jodar": {"hair": "thick_short", "headwear": "cap"},
    "vacherot": {"hair": ("swept_back", {"top": 0.012, "sides": 0.006, "strand": WAVY, "locks": [
        {"count": 230, "spacing": 0.0086, "elevation": (24, 90), "length": 0.060, "width": 0.016, "lift": 0.22, "mess": 14, "gravity": 0.16, "hug": 0.3, "waves": 1.0, "wave_size": 0.006, "clearance": 0.001, "rings": 9, "frizz": 0.002},
        {**NECK_WAVES, "length": 0.050, "waves": 1.3, "wave_size": 0.006},
    ]}), "brows": {"thick": 0.0095, "angle": 5.0, "height": 0.0175}, "beard": ("stubble", {"mustache": 0.8, "chin": 0.9, "jaw": 0.8}), "headwear": "cap"},
    # The ball kids: boys a to c, girls d to f
    "kid_a": {"hair": ("thick_short", {"strand": STRAIGHT}), "brows": KID_BROWS},
    "kid_b": {"hair": ("short_curls", {"fade": 4.0}), "brows": KID_BROWS},
    "kid_c": {"hair": ("tousled", {"top": 0.018}), "brows": KID_BROWS, "headwear": "cap"},
    "kid_d": {"hair": "ponytail", "brows": KID_BROWS},
    "kid_e": {"hair": ("ponytail", {"tail": {"elevation": 20.0, "length": 0.24, "size": 0.021}}), "brows": KID_BROWS, "headwear": "cap"},
    "kid_f": {"hair": ("ponytail", {"strand": WAVY, "tail": {"elevation": 34.0, "length": 0.24, "size": 0.032, "waves": 1.6, "gravity": 0.36, "cards": 230}}), "brows": KID_BROWS},
    # Players whose looks are after their headshots of 2024 to 2026
    "arnaldi": {"hair": ("side_part", {"top": 0.018, "quiff": 0.010, "part": 0.035})},
    "bergs": {"hair": ("swept_back", {"top": 0.015, "part": -0.03, "comb": {"back": 1.0, "part": 0.7, "down": 0.2}, "strand": WAVY})},
    "blockx": {"hair": ("tousled", {"top": 0.021, "sides": 0.010})},
    "borges": {"hair": "crop", "beard": ("short", {"mustache": 0.7, "jaw": 0.75}), "headwear": "cap"},
    "buse": {"hair": ("tousled", {"sides": 0.010}), "headwear": "cap_backward"},
    "darderi": {"hair": ("thick_short", {"top": 0.018}), "beard": "shadow"},
    "etcheverry": {"hair": ("tousled", {"top": 0.017}), "beard": "shadow", "headwear": "headband"},
    "fery": {"hair": ("curtains", {"top": 0.015, "sides": 0.006}), "headwear": "headband"},
    "gea": {"hair": ("neat_short", {"top": 0.010}), "beard": "goatee"},
    "halys": {"hair": ("thick_short", {"top": 0.019}), "beard": ("short", {"length": 0.003})},
    "merida": {"hair": ("crop", {"top": 0.017, "strand": WAVY}), "beard": "light_stubble"},
    "navone": {"hair": ("spiky", {"top": 0.018}), "beard": "stubble"},
    "tirante": {"hair": ("tousled", {"top": 0.018, "sides": 0.010, "comb": {"forward": 1.0, "crown": 0.5}, "strand": STRAIGHT}), "beard": "light_stubble"},
    "van-de-zandschulp": {"hair": "crop", "beard": "light_stubble", "headwear": "cap"},
    "van-assche": {"hair": ("curly_mop", {"top": 0.017, "sides": 0.005, "locks": [{"count": 360, "spacing": 0.0074, "elevation": (8, 90), "length": 0.032, "width": 0.012, "lift": 0.42, "mess": 42, "gravity": 0.12, "curl": 0.8, "waves": 1.1, "wave_size": 0.004, "rings": 8, "clearance": 0.001, "frizz": 0.004}, SHORT_SIDES]})},
    "altmaier": {"hair": ("side_part", {"top": 0.015})},
    "atmane": {"hair": "crop", "beard": "light_stubble", "headwear": "cap_backward"},
    "baez": {"hair": ("spiky", {"top": 0.019})},
    "bellucci": {"hair": ("bun", {"hairline": {0: 40, 30: 42}})},
    "carreno-busta": {"hair": ("spiky", {"top": 0.015}), "beard": "shadow"},
    "juan-manuel-cerundolo": {"hair": ("short_curls", {"top": 0.018, "strand": WAVY, "fade": -10.0}), "headwear": "headband"},
    "collignon": {"hair": ("tousled", {"top": 0.019, "comb": {"forward": 1.0, "crown": 0.5}}), "beard": "stubble"},
    "diaz-acosta": {"hair": "thick_short", "beard": "shadow"},
    "faria": {"hair": ("curtains", {"top": 0.014, "sides": 0.006}), "beard": "goatee"},
    "hanfmann": {"hair": ("curly_mop", {"top": 0.017, "sides": 0.007}), "beard": ("short", {"length": 0.003}), "headwear": "headband"},
    "hijikata": {"hair": "crop", "headwear": "cap"},
    "kecmanovic": {"hair": ("neat_short", {"top": 0.013}), "beard": "goatee"},
    "kopriva": {"hair": ("spiky", {"top": 0.015}), "beard": "light_stubble"},
    "landaluce": {"hair": ("curly_mop", {"top": 0.024, "sides": 0.007}), "beard": "shadow", "headwear": "headband"},
    "machac": {"hair": ("grown_waves", {"sides": 0.007}), "beard": "stubble"},
    "mannarino": {"hair": "shaved", "beard": ("full", {"length": 0.004, "mustache": 0.55, "chin": 0.6, "jaw": 0.6})},
    "marozsan": {"hair": ("side_part", {"sides": 0.004})},
    "molcan": {"hair": ("side_part", {"sides": 0.004}), "beard": "light_stubble"},
    "quinn": {"hair": "crop", "headwear": "cap"},
    "rinderknech": {"hair": ("swept_back", {"top": 0.017, "part": 0.03, "comb": {"back": 1.0, "part": 0.7, "down": 0.3}}), "beard": "stubble", "headwear": "headband"},
    "safiullin": {"hair": "receding", "beard": ("short", {"length": 0.0025}), "headwear": "headband"},
    "ugo-carabelli": {"hair": ("tousled", {"comb": {"forward": 1.0, "crown": 0.4}}), "beard": "shadow", "headwear": "headband"},
    "vallejo": {"hair": ("short_curls", {"top": 0.020, "strand": WAVY}), "beard": ("short", {"length": 0.002})},
    "svajda": {"hair": "crop", "beard": "light_stubble", "headwear": "cap_backward"},
    # Players whose looks are after photos from Wikimedia Commons
    "basilashvili": {"hair": "long_waves", "beard": "full", "headwear": "headband"},
    "burruchaga": {"hair": ("tousled", {"top": 0.018})},
    "cilic": {"hair": ("crop", {"top": 0.014, "fade": -30.0}), "beard": "stubble"},
    "comesana": {"hair": ("spiky", {"top": 0.019, "sides": 0.008}), "headwear": "headband"},
    "damm": {"hair": "crop", "headwear": "cap"},
    "de-jong": {"hair": "tousled", "headwear": "cap"},
    "droguet": {"hair": "tousled", "beard": "full", "headwear": "cap_backward"},
    "duckworth": {"hair": "curly_mop", "headwear": "cap"},
    "dzumhur": {"hair": ("spiky", {"top": 0.016}), "beard": "light_stubble", "headwear": "headband"},
    "fearnley": {"hair": "crop", "beard": "short", "headwear": "cap"},
    "gaston": {"hair": ("side_part", {"sides": 0.004}), "beard": "shadow"},
    "giron": {"hair": "crop", "beard": "stubble", "headwear": "cap_backward"},
    "heide": {"hair": "grown_waves", "beard": "shadow", "headwear": "cap"},
    "jacquet": {"hair": "crop", "beard": "light_stubble", "headwear": "cap_backward"},
    "kovacevic": {"hair": "grown_waves", "headwear": "cap_backward"},
    "kypson": {"hair": "grown_waves", "beard": "light_stubble", "headwear": "cap"},
    "medjedovic": {"hair": ("neat_short", {"top": 0.014})},
    "mejia": {"hair": "crop", "beard": "shadow", "headwear": "cap"},
    "nava": {"hair": ("tousled", {"top": 0.022}), "beard": "goatee", "headwear": "headband"},
    "oconnell": {"hair": "crop", "beard": "stubble", "headwear": "cap"},
    "piros": {"hair": "crop", "beard": "light_stubble", "headwear": "cap_backward"},
    "prizmic": {"hair": ("tousled", {"top": 0.017})},
    "shimabukuro": {"hair": "crop", "headwear": "cap"},
    "trungelliti": {"hair": "long_waves", "beard": "stubble", "headwear": "cap"},
    "virtanen": {"hair": "crop", "beard": "short", "headwear": "cap_backward"},
    "walton": {"hair": "grown_waves", "headwear": "cap"},
    "wong": {"hair": ("spiky", {"top": 0.024, "sides": 0.010, "strand": STRAIGHT}), "headwear": "headband"},
    "wu": {"hair": "crop", "headwear": "cap"},
    "zheng": {"hair": ("thick_short", {"top": 0.021, "sides": 0.008, "strand": STRAIGHT})},
    "default": {"hair": "crop"},
    "generic_a": {"hair": "thick_short", "brows": {"thick": 0.008}},
    "generic_b": {"hair": "crop", "brows": {"thick": 0.0085, "angle": 4.0}, "beard": "short"},
    "generic_c": {"hair": "swept_back", "brows": {"thick": 0.0078}, "beard": "stubble"},
    "generic_d": {"hair": "side_part", "brows": {"thick": 0.007}},
    "generic_e": {"hair": "thick_short", "brows": {"thick": 0.007, "angle": 4.0}},
    "generic_f": {"hair": "short_curls", "brows": {"thick": 0.0078}, "beard": "light_stubble"},
    "generic_g": {"hair": "tousled", "brows": {"thick": 0.0072}, "beard": "light_stubble"},
    "generic_h": {"hair": "receding", "brows": {"thick": 0.007, "angle": 3.0}, "beard": "short"},
    "generic_i": {"hair": "tousled", "brows": {"thick": 0.0085}, "beard": "stubble", "headwear": "headband"},
    "generic_j": {"hair": "crop", "brows": {"thick": 0.0088, "angle": 5.0}, "beard": ("full", {"length": 0.0035})},
    "generic_k": {"hair": "swept_back", "brows": {"thick": 0.0078}, "headwear": "headband"},
    "generic_l": {"hair": "curly_mop", "brows": {"thick": 0.0072}},
}


def look_of(name):
    """The look of player `name` with its hair style and brows filled in."""
    look = {**DEFAULT_LOOK, **LOOKS.get(name, {})}
    style, changes = look["hair"] if isinstance(look["hair"], tuple) else (look["hair"], {})
    look["hair"] = {**HAIR_STYLES[style], **changes}
    look["brows"] = {**BROWS, **look["brows"]}
    beard, changes = look["beard"] if isinstance(look["beard"], tuple) else (look["beard"], {})
    look["beard"] = {**BEARDS[beard], **changes} if beard else None
    return look
