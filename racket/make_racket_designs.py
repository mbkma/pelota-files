"""Paints racket textures (frame and strings) after the paint jobs of current pro racquets.

The frame texture keeps the layout of the racket model's UVs, taken from a reference texture
(rk_mar_frame.png). Wherever the reference has frame, the design paints its colors by how far along
the frame a pixel is from the top of the head (0) down to the throat (1), and on which side of the
head it is; edges of the frame are a shade darker. Labels (brand and model) are printed along the
head, following its curve, the brand on the throat and the brand's letter on the butt cap. The
game's mesh maps both faces of the frame onto the left head of the layout (across the head's band:
outer wall, face, inner wall), the handle onto the strip along the top (painted as a white
overgrip) and the bumper and grommet strip around the head onto the strip along the bottom.
The strings texture recolors the reference string bed (rk_mar_gut.png) and stencils the brand's
logo on it.

Seen from the back the layout is mirrored: for that face there is a second frame texture whose
lettering is mirrored back, all else being the same.

Run:  python make_racket_designs.py [design ...]
Writes <design>_frame.png, <design>_frame_back.png and <design>_strings.png into OUT_DIR.
"""

import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = Path(__file__).resolve().parent
GAME = Path(os.environ.get("PELOTA_GAME", HERE.parents[1] / "pelota"))
REFERENCE_FRAME = HERE / "textures/rk_mar_frame.png"
REFERENCE_STRINGS = HERE / "textures/rk_mar_gut.png"
FONT = GAME / "assets/fonts/Lato-Black.ttf"
OUT_DIR = GAME / "assets/models/racket/textures/designs"

# Layout of the frame texture (px of the 1024 texture): the head (center x, middle y), where the
# head ends and the throat begins and ends, the butt cap's box, the handle strip along the top (the
# grip on its upper rows) and where the bumper strip along the bottom begins.
HEAD_CENTER_X = 256
HEAD_CENTER_Y = 335
HEAD_RIGHT = 512
THROAT_TOP = 620
THROAT_BOTTOM = 840
BUTT_CAP = (395, 650, 635, 860)
GRIP_BOTTOM = 36
HANDLE_STRIP_BOTTOM = 48
BUMPER_TOP = 945
THROAT_TEXT_Y = 801
BACKGROUND = (8, 10, 8)
# How much darker the frame's edges are
RIM_SHADE = 0.72
OVERGRIP = (244, 244, 240)
# Overgrip seams: px along the handle strip per turn of the wrap
OVERGRIP_PITCH = 140
# Across the head's band (0 at its outer edge, 1 at its inner edge): the outer wall up to where
# the face begins, the face. The wall's outer edge is its middle: both halves of the wall share it.
WALL_BAND = (0.0, 0.33)
FACE_BAND = (0.37, 0.69)
# The inside of the head in the strings texture (px of its 256 texture), as seen from the front;
# its bottom runs past the texture's bottom edge, the strings' UVs wrapping it to the top
STRING_BED = (39, 28, 218, 261)


def rgb(hex_color: str) -> np.ndarray:
    hex_color = hex_color.lstrip("#")
    return np.array([int(hex_color[i : i + 2], 16) for i in (0, 2, 4)], float)


# Each design: its brand; zones of (end of the zone along the frame, color or "from>to" gradient)
# for the left of the head and the left throat arm, and optionally other zones for the right; the
# bumper's color; labels (text, from, to, color[, "wall"]) along the head, from and to being where
# along the head they run (-0.75 at the yoke on the left, 0 at the top, 0.75 at the yoke on the
# right), read from `from` to `to`, on the face or large on the outer wall; the brand on the throat
# and its color; the butt cap's color and its letter's;
# the strings' color and the stencil's.
DESIGNS = {
    "babolat_pure_aero": dict(
        brand="babolat",
        zones=[(0.38, "#46525a"), (0.60, "#d4ee1c"), (0.75, "#46525a"), (1.0, "#46525a>#3a444b")],
        bumper="#2b3236",
        labels=[("BABOLAT", -0.37, -0.08, "#a9b4ba"), ("PURE AERO", 0.08, 0.36, "#a9b4ba")],
        throat_text=("AERO", "#d4ee1c"),
        cap="#2b3238", cap_letter="#d4ee1c", strings="#2a2a2a", stencil="#efefef",
    ),
    "babolat_pure_drive": dict(
        brand="babolat",
        zones=[(0.28, "#2d5379>#3f7fb5"), (0.42, "#5aa6dc"), (0.50, "#1f2c40"), (0.66, "#5aa6dc"),
               (0.75, "#1f2c40"), (1.0, "#5aa6dc>#4a8fc4")],
        bumper="#1f2c40",
        labels=[("BABOLAT", -0.36, -0.06, "#c9e2f4"), ("PURE DRIVE", 0.06, 0.36, "#c9e2f4")],
        throat_text=("DRIVE", "#1f2c40"),
        cap="#1f2c40", cap_letter="#5aa6dc", strings="#e8e2cc", stencil="#1a1a1a",
    ),
    "babolat_pure_strike": dict(
        brand="babolat",
        zones=[(0.26, "#4a4a4a>#5e5e5e"), (0.42, "#dcdcda"), (0.62, "#f2483a"), (1.0, "#dcdcda>#e4e4e2")],
        bumper="#3a3a3a",
        labels=[("PURE STRIKE", -0.24, 0.24, "#e4e4e2"), ("BABOLAT", -0.66, -0.44, "#3a3a3a")],
        throat_text=("BABOLAT", "#3a3a3a"),
        cap="#2a2a2a", cap_letter="#f2483a", strings="#d8d8d4", stencil="#1a1a1a",
    ),
    "wilson_blade": dict(
        brand="wilson",
        zones=[(0.75, "#164a44>#1f6158"), (1.0, "#1f6158>#143d38")],
        bumper="#12302c",
        labels=[("BLADE", -0.52, -0.26, "#a8d2c6"), ("Wilson", 0.26, 0.5, "#cfe3dd")],
        throat_text=("Wilson", "#cfe3dd"),
        cap="#173a33", cap_letter="#e9ece6", strings="#b9bcbc", stencil="#c23b3b",
    ),
    "wilson_pro_staff": dict(
        brand="wilson",
        zones=[(0.18, "#2a201d>#3d2b22"), (0.75, "#5a3826>#a96e43"), (1.0, "#a96e43>#6e4429")],
        bumper="#1e1613",
        labels=[("PRO STAFF", -0.54, -0.24, "#e2b27c"), ("Wilson", 0.26, 0.5, "#e2b27c")],
        throat_text=("Wilson", "#1e1613"),
        cap="#1a1715", cap_letter="#c08a52", strings="#e8dcb8", stencil="#b23a3a",
    ),
    "wilson_ultra": dict(
        brand="wilson",
        zones=[(0.75, "#2a68e8>#1f55d0"), (1.0, "#1f55d0>#1a48b6")],
        bumper="#163e9e",
        labels=[("ULTRA", -0.52, -0.3, "#8fe3e0"), ("Wilson", 0.28, 0.5, "#ffffff")],
        throat_text=("Wilson", "#8fe3e0"),
        cap="#123c9c", cap_letter="#ffffff", strings="#c3c6c8", stencil="#c23b3b",
    ),
    "wilson_defyer": dict(
        brand="wilson",
        zones=[(0.22, "#f47a6c>#ee4a36"), (0.75, "#ee3f2c"), (0.80, "#f2f2f2"), (1.0, "#e8352a")],
        bumper="#c02a22",
        labels=[("DEFYER", -0.52, -0.28, "#2a1a1a"), ("Wilson", 0.28, 0.5, "#ffffff")],
        throat_text=("Wilson", "#ffffff"),
        cap="#c81e24", cap_letter="#ffffff", strings="#d94444", stencil="#f4f4f4",
    ),
    "head_speed": dict(
        brand="head",
        zones=[(0.92, "#2b2d31"), (1.0, "#ececea")],
        right_zones=[(0.08, "#2b2d31"), (0.48, "#ececea"), (0.92, "#2b2d31"), (1.0, "#ececea")],
        bumper="#1d1f22",
        labels=[("HEAD", -0.14, -0.56, "#ececea", "wall"), ("SPEED", 0.16, 0.4, "#2b2d31")],
        throat_text=("HEAD", "#2b2d31"),
        cap="#26282c", cap_letter="#f2f2f2", strings="#2e3034", stencil="#ececea",
    ),
    "head_radical": dict(
        brand="head",
        zones=[(0.10, "#f2603a"), (0.13, "#1c1c1c"), (0.75, "#f25a35"), (1.0, "#f25a35>#e8452a")],
        right_zones=[(0.30, "#f2603a"), (0.75, "#e8302a"), (1.0, "#e8452a")],
        bumper="#2a1a16",
        labels=[("HEAD", -0.16, -0.52, "#ffffff", "wall"), ("RADICAL", 0.2, 0.46, "#ffffff")],
        throat_text=("HEAD", "#ffffff"),
        cap="#ef4a26", cap_letter="#ffffff", strings="#e6dfc4", stencil="#141414",
    ),
    "head_extreme": dict(
        brand="head",
        zones=[(0.55, "#d5ddc6"), (0.75, "#c6e840"), (1.0, "#d5ddc6")],
        right_zones=[(0.25, "#d5ddc6"), (1.0, "#c6e840")],
        bumper="#3a3f33",
        labels=[("HEAD", -0.16, -0.52, "#3a3f33", "wall"), ("EXTREME", 0.26, 0.54, "#3a3f33")],
        throat_text=("HEAD", "#3a3f33"),
        cap="#c7d6b2", cap_letter="#3a3f33", strings="#d8cd78", stencil="#141414",
    ),
    "head_gravity": dict(
        brand="head",
        zones=[(0.50, "#1e2124"), (0.75, "#47a8b4>#2d8494"), (1.0, "#2d8494")],
        right_zones=[(0.36, "#1e2124"), (0.75, "#47a8b4>#2d8494"), (0.88, "#2d8494"), (1.0, "#1e2124")],
        bumper="#14171a",
        labels=[("HEAD", -0.14, -0.5, "#58b8c4", "wall"), ("GRAVITY", 0.38, 0.64, "#e8f4f6")],
        throat_text=("HEAD", "#e8f4f6"),
        cap="#1d2226", cap_letter="#58b8c4", strings="#e6dcc0", stencil="#141414",
    ),
    "head_prestige": dict(
        brand="head",
        zones=[(0.50, "#2c2529"), (0.75, "#2c2529>#4a2428"), (1.0, "#4a2428>#2c2529")],
        bumper="#1a1517",
        labels=[("HEAD", -0.16, -0.5, "#c23a3a", "wall"), ("PRESTIGE", 0.2, 0.5, "#b0868c")],
        throat_text=("HEAD", "#c23a3a"),
        cap="#2a2427", cap_letter="#c23a3a", strings="#e8dcb8", stencil="#141414",
    ),
    "head_boom": dict(
        brand="head",
        zones=[(0.55, "#1d1f21"), (1.0, "#6fe0c6")],
        right_zones=[(0.30, "#1d1f21"), (0.86, "#6fe0c6"), (1.0, "#1d1f21")],
        bumper="#1d1f21",
        labels=[("HEAD", -0.14, -0.5, "#6fe0c6", "wall"), ("BOOM", 0.34, 0.54, "#1d1f21")],
        throat_text=("HEAD", "#1d1f21"),
        cap="#1d2226", cap_letter="#6fe0c6", strings="#dcdcd8", stencil="#141414",
    ),
    "yonex_vcore": dict(
        brand="yonex",
        zones=[(0.20, "#d42a3d>#c8172e"), (0.75, "#c8172e"), (0.78, "#3fc2b5"), (1.0, "#c01530>#a8102a")],
        bumper="#8a0f1f",
        labels=[("YONEX", -0.6, -0.34, "#e3c27a"), ("VCORE", 0.3, 0.52, "#e3c27a")],
        throat_text=("YONEX", "#ffffff"),
        cap="#b0182a", cap_letter="#ffffff", strings="#ded24a", stencil="#c03a3a",
    ),
    "yonex_ezone": dict(
        brand="yonex",
        zones=[(0.75, "#2b4fbf>#4c7ae0"), (1.0, "#4c7ae0>#3459c4")],
        right_zones=[(0.50, "#2b4fbf>#3f68d4"), (0.56, "#3fc2b5"), (0.75, "#3f68d4>#4c7ae0"),
                     (1.0, "#4c7ae0>#3459c4")],
        bumper="#1f3a8a",
        labels=[("YONEX", -0.6, -0.34, "#e8eefc"), ("EZONE", 0.22, 0.46, "#e8eefc")],
        throat_text=("YONEX", "#ffffff"),
        cap="#2546a8", cap_letter="#ffffff", strings="#e2e2de", stencil="#c03a3a",
    ),
    "yonex_percept": dict(
        brand="yonex",
        zones=[(0.75, "#5f9a8c>#86b4a8"), (1.0, "#8aa89f")],
        right_zones=[(0.24, "#5f9a8c"), (0.36, "#3cc79a"), (0.75, "#6fa596>#86b4a8"), (1.0, "#8aa89f")],
        bumper="#2f4f47",
        labels=[("YONEX", -0.6, -0.34, "#c8343a"), ("PERCEPT", 0.38, 0.66, "#2f4f47")],
        throat_text=("YONEX", "#2f4f47"),
        cap="#2f5f55", cap_letter="#e5ece6", strings="#5c6066", stencil="#c03a3a",
    ),
    "tecnifibre_tf40": dict(
        brand="tecnifibre",
        zones=[(0.08, "#1e1e1e"), (0.12, "#e8762e"), (0.20, "#1e1e1e"), (1.0, "#f0f0ee")],
        right_zones=[(0.06, "#1e1e1e"), (0.12, "#f0f0ee"), (0.16, "#e8762e"), (0.56, "#f0f0ee"),
                     (0.64, "#1e1e1e"), (1.0, "#f0f0ee")],
        bumper="#1e1e1e",
        labels=[("TF40", -0.54, -0.32, "#1e1e1e"), ("TECNIFIBRE", 0.2, 0.52, "#1e1e1e")],
        throat_text=("TECNIFIBRE", "#1e1e1e"),
        cap="#ececec", cap_letter="#1d1d1d", strings="#e2d8b8", stencil="#141414",
    ),
    "tecnifibre_tfight": dict(
        brand="tecnifibre",
        zones=[(0.75, "#f2f2f2"), (0.80, "#2a40c0"), (0.83, "#f2f2f2"), (0.86, "#d8262e"), (1.0, "#f2f2f2")],
        right_zones=[(0.44, "#f2f2f2"), (0.47, "#d8262e"), (0.49, "#f2f2f2"), (0.52, "#2a40c0"),
                     (1.0, "#f2f2f2")],
        bumper="#d9d9d9",
        labels=[("T-FIGHT", -0.54, -0.3, "#1e1e1e"), ("TECNIFIBRE", 0.1, 0.42, "#1e1e1e")],
        throat_text=("TECNIFIBRE", "#1e1e1e"),
        cap="#ececec", cap_letter="#2a50b8", strings="#ececea", stencil="#141414",
    ),
    "dunlop_cx": dict(
        brand="dunlop",
        zones=[(0.14, "#2e3a3a"), (0.36, "#ee4a24"), (0.75, "#ee4a24>#8e1f24"), (1.0, "#8e1f24")],
        right_zones=[(0.37, "#2e3a3a"), (0.47, "#ee4a24"), (0.75, "#a8232a>#8e1f24"), (1.0, "#8e1f24")],
        bumper="#1e2424",
        labels=[("DUNLOP", -0.62, -0.38, "#ffffff"), ("CX 200", 0.5, 0.68, "#ffffff")],
        throat_text=("DUNLOP", "#ffffff"),
        cap="#8e1c22", cap_letter="#ffffff", strings="#c9c9c6", stencil="#141414",
    ),
    "diadem_nova": dict(
        brand="diadem",
        zones=[(0.30, "#1c1e20"), (0.36, "#2cb8c8"), (1.0, "#1c1e20")],
        right_zones=[(0.75, "#1c1e20"), (0.86, "#2cb8c8"), (1.0, "#1c1e20")],
        bumper="#121314",
        labels=[("DIADEM", -0.62, -0.38, "#2cb8c8"), ("NOVA", 0.24, 0.42, "#2cb8c8")],
        throat_text=("DIADEM", "#e6e6e6"),
        cap="#151719", cap_letter="#2cc6c6", strings="#e6e2d0", stencil="#141414",
    ),
}


# --- Stencil logos, drawn on the string bed in its own coordinates (0..1 across, 0..1 down) -----


def babolat_logo(draw: ImageDraw.ImageDraw, at) -> None:
    # Two slanted stripes, the lower one longer and further left
    draw.polygon([at(0.44, 0.69), at(0.51, 0.61), at(0.92, 0.61), at(0.92, 0.69)], fill=255)
    draw.polygon([at(0.16, 0.86), at(0.26, 0.74), at(0.84, 0.74), at(0.84, 0.86)], fill=255)


def head_logo(draw: ImageDraw.ImageDraw, at) -> None:
    # The arch, its left leg longer than its right, over a small circle
    arch = [at(0.12, 0.62), at(0.14, 0.47), at(0.21, 0.31), at(0.34, 0.19), at(0.5, 0.14),
            at(0.66, 0.18), at(0.78, 0.27), at(0.87, 0.38)]
    draw.line(arch, fill=255, width=int(at(0.1, 0)[0] - at(0, 0)[0]), joint="curve")
    x, y = at(0.5, 0.31)
    r = at(0.06, 0)[0] - at(0, 0)[0]
    draw.ellipse((x - r, y - r, x + r, y + r), fill=255)


def wilson_logo(draw: ImageDraw.ImageDraw, at) -> None:
    # The W: three stems joined by round bottoms
    width = int(at(0.13, 0)[0] - at(0, 0)[0])
    for left, right in ((0.18, 0.5), (0.5, 0.82)):
        (x0, y0), (x1, y1) = at(left, 0.44), at(right, 0.72)
        draw.arc((x0, y0, x1, y1), 0, 180, fill=255, width=width)
    for stem in (0.18, 0.5, 0.82):
        draw.line([at(stem, 0.26), at(stem, 0.58)], fill=255, width=width)


def yonex_logo(draw: ImageDraw.ImageDraw, at) -> None:
    # Two balls on the left, two triangles pointing at them on the right
    for cy in (0.24, 0.52):
        x, y = at(0.3, cy)
        r = at(0.14, 0)[0] - at(0, 0)[0]
        draw.ellipse((x - r, y - r, x + r, y + r), fill=255)
    draw.polygon([at(0.48, 0.32), at(0.84, 0.12), at(0.84, 0.42)], fill=255)
    draw.polygon([at(0.48, 0.56), at(0.84, 0.45), at(0.84, 0.78)], fill=255)


def tecnifibre_logo(draw: ImageDraw.ImageDraw, at) -> None:
    # A long bar over a slanted stem and a slanted flag
    draw.rectangle((*at(0.08, 0.28), *at(0.92, 0.33)), fill=255)
    draw.polygon([at(0.4, 0.33), at(0.56, 0.33), at(0.38, 0.54), at(0.24, 0.54)], fill=255)
    draw.polygon([at(0.52, 0.43), at(0.84, 0.43), at(0.58, 0.72), at(0.43, 0.72)], fill=255)


def dunlop_logo(draw: ImageDraw.ImageDraw, at) -> None:
    # The flying D: a D-shaped ring crossed by an arrow pointing right
    width = int(at(0.08, 0)[0] - at(0, 0)[0])
    draw.arc((*at(0.08, 0.24), *at(0.72, 0.72)), -90, 90, fill=255, width=width)
    draw.line([at(0.4, 0.24), at(0.14, 0.24), at(0.14, 0.72), at(0.4, 0.72)], fill=255, width=width)
    draw.rectangle((*at(0.26, 0.44), *at(0.8, 0.52)), fill=255)
    draw.polygon([at(0.76, 0.37), at(0.96, 0.48), at(0.76, 0.59)], fill=255)


def diadem_logo(draw: ImageDraw.ImageDraw, at) -> None:
    # A crown of diamonds: a large one between two small ones, low on the bed
    for cx, cy, r in ((0.5, 0.78, 0.13), (0.2, 0.82, 0.07), (0.8, 0.82, 0.07)):
        draw.polygon([at(cx, cy - r), at(cx + r, cy), at(cx, cy + r), at(cx - r, cy)], fill=255)


BRANDS = {
    "babolat": dict(letter="B", logo=babolat_logo),
    "head": dict(letter="H", logo=head_logo),
    "wilson": dict(letter="W", logo=wilson_logo),
    "yonex": dict(letter="Y", logo=yonex_logo),
    "tecnifibre": dict(letter="T", logo=tecnifibre_logo),
    "dunlop": dict(letter="D", logo=dunlop_logo),
    "diadem": dict(letter="D", logo=diadem_logo),
}


# --- The frame ----------------------------------------------------------------------------------


def along_frame(height: int, width: int) -> np.ndarray:
    """How far along the frame (0 at the top of the head, 1 at the throat's end) each pixel is."""
    y, x = np.mgrid[0:height, 0:width].astype(float)
    angle = np.abs(np.arctan2(x - HEAD_CENTER_X, HEAD_CENTER_Y - y))
    head = 0.75 * angle / np.pi
    throat = 0.75 + 0.25 * np.clip((y - THROAT_TOP) / (THROAT_BOTTOM - THROAT_TOP), 0.0, 1.0)
    return np.where(y >= THROAT_TOP, throat, head)


class HeadBand:
    """Where the head's pixels lie on its band: along the head (-0.75 at the yoke on the left, 0 at
    the top, 0.75 at the yoke on the right) and across it (0 at its outer edge, 1 at its inner edge)."""

    BINS = 2048

    def __init__(self, mask: np.ndarray):
        height, width = mask.shape
        y, x = np.mgrid[0:height, 0:width].astype(float)
        angle = np.arctan2(x - HEAD_CENTER_X, HEAD_CENTER_Y - y)
        radius = np.hypot(x - HEAD_CENTER_X, y - HEAD_CENTER_Y)
        self.head = mask & (y < THROAT_TOP) & (x < HEAD_RIGHT)
        bins = ((angle + np.pi) / (2 * np.pi) * self.BINS).astype(int) % self.BINS
        outer = np.zeros(self.BINS)
        inner = np.full(self.BINS, np.inf)
        np.maximum.at(outer, bins[self.head], radius[self.head])
        np.minimum.at(inner, bins[self.head], radius[self.head])
        self.along = 0.75 * angle / np.pi
        self.across = np.clip((outer[bins] - radius) / np.maximum(outer[bins] - inner[bins], 1), 0, 1)
        # Px along the band's middle per unit along the head
        self.px_per_unit = float(np.median((outer + inner)[np.isfinite(inner)] / 2)) * np.pi / 0.75


def label_image(text: str, length: int, height: int) -> np.ndarray:
    """Coverage (0..1) of the text filling a strip of length × height px, as wide as its letters
    allow (stretched up to half again as wide), centered along the strip."""
    font = ImageFont.truetype(str(FONT), 200)
    left, top, right, bottom = font.getbbox(text)
    image = Image.new("L", (right - left, bottom - top), 0)
    ImageDraw.Draw(image).text((-left, -top), text, font=font, fill=255)
    width = min(length, int(image.width * height / image.height * 1.5))
    strip = Image.new("L", (length, height), 0)
    strip.paste(image.resize((width, height), Image.LANCZOS), ((length - width) // 2, 0))
    return np.asarray(strip, float) / 255


def paint_label(colors: np.ndarray, band: HeadBand, label: tuple, back: bool) -> None:
    """Prints a label along the head's band, its letters' tops toward the band's outer edge when it
    reads clockwise (from `start` to a larger `end`), toward the inner edge otherwise. On the face,
    the letters fill it; on the wall, they are as tall as the whole wall, so the wall's half here
    shows their upper half and the other half (mirrored) their lower. For the back of the frame the
    letters on the face are mirrored in place."""
    text, start, end, color, *place = label
    on_wall = place == ["wall"]
    low, high = min(start, end), max(start, end)
    a0, a1 = WALL_BAND if on_wall else FACE_BAND
    on = band.head & (band.along >= low) & (band.along <= high) & (band.across >= a0) & (band.across <= a1)
    length = int((high - low) * band.px_per_unit)
    height = int(4 * (a1 - a0) * 60 * (2 if on_wall else 1))
    coverage = label_image(text, length * 4, height)
    u = (band.along[on] - start) / (end - start)
    v = (band.across[on] - a0) / (a1 - a0)
    if back and not on_wall:
        u = 1 - u
    if on_wall:
        v = 0.5 * (1 - v) if end > start else 0.5 * (1 + v)
    elif end < start:
        v = 1 - v
    cols = np.clip((u * coverage.shape[1]).astype(int), 0, coverage.shape[1] - 1)
    rows = np.clip((v * coverage.shape[0]).astype(int), 0, coverage.shape[0] - 1)
    alpha = coverage[rows, cols][:, None]
    colors[on] = colors[on] * (1 - alpha) + rgb(color) * alpha


def paint_zones(zones: list, t: np.ndarray) -> np.ndarray:
    """Colors of the zones at positions t along the frame, blending gradient zones."""
    colors = np.zeros(t.shape + (3,))
    start = 0.0
    for end, color in zones:
        inside = (t >= start) & (t <= end) if start == 0.0 else (t > start) & (t <= end)
        first, _, last = color.partition(">")
        blend = np.clip((t[inside] - start) / max(end - start, 1e-6), 0.0, 1.0)[:, None]
        colors[inside] = rgb(first) * (1 - blend) + rgb(last or first) * blend
        start = end
    return colors


def frame_mask(reference: Image.Image) -> np.ndarray:
    """Where the reference texture has frame (anything but its dark background)."""
    distance = np.abs(np.asarray(reference, int) - BACKGROUND).sum(2)
    return distance > 24


def text_image(text: str, height: int, color: str, angle: int) -> Image.Image:
    font = ImageFont.truetype(str(FONT), height)
    left, top, right, bottom = font.getbbox(text)
    image = Image.new("RGBA", (right - left + 8, bottom - top + 8), (0, 0, 0, 0))
    ImageDraw.Draw(image).text((4 - left, 4 - top), text, font=font, fill=tuple(rgb(color).astype(int)) + (255,))
    return image.rotate(angle, expand=True, resample=Image.BICUBIC)


def throat_label(text: str, color: str, mask: np.ndarray) -> Image.Image:
    """The text, as large as fits across the throat (at most 22 px high)."""
    row = mask[THROAT_TEXT_Y]
    left = right = HEAD_CENTER_X
    while row[left - 1]:
        left -= 1
    while row[right + 1]:
        right += 1
    label = text_image(text, 22, color, 0)
    room = right - left - 6
    if label.width > room:
        label = text_image(text, max(int(22 * room / label.width), 8), color, 0)
    return label


def paste_on_frame(frame: Image.Image, label: Image.Image, center: tuple, mask: Image.Image) -> None:
    position = (center[0] - label.width // 2, center[1] - label.height // 2)
    box = (position[0], position[1], position[0] + label.width, position[1] + label.height)
    frame.paste(label, position, Image.composite(label, Image.new("RGBA", label.size), mask.crop(box)))


def overgrip(width: int, height: int) -> np.ndarray:
    """A white overgrip wrapped around the handle: each turn overlaps the one before along a seam
    running across the handle strip."""
    y, x = np.mgrid[0:height, 0:width].astype(float)
    turn = (x - y * OVERGRIP_PITCH / height) % OVERGRIP_PITCH
    shade = np.where(turn < 3, 0.82, np.where(turn < 12, 1.0, 0.975 - 0.03 * turn / OVERGRIP_PITCH))
    shade *= 1 + np.random.default_rng(1).normal(0.0, 0.01, shade.shape)
    return np.array(OVERGRIP, float) * shade[..., None]


def paint_frame(design: dict, mask: np.ndarray, band: HeadBand, back: bool = False) -> Image.Image:
    height, width = mask.shape
    t = along_frame(height, width)
    right = np.mgrid[0:height, 0:width][1] >= HEAD_CENTER_X
    right_zones = design.get("right_zones", design["zones"])
    colors = paint_zones(design["zones"], t)
    colors[right] = paint_zones(right_zones, t)[right]
    for label in design["labels"]:
        paint_label(colors, band, label, back)
    # A darker rim along the frame's edges, soft color changes and a slight grain in the paint
    inner = np.asarray(Image.fromarray(mask.astype(np.uint8) * 255).filter(ImageFilter.MinFilter(9))) > 0
    colors[mask & ~inner] *= RIM_SHADE
    colors = np.asarray(Image.fromarray(colors.clip(0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.8)), float)
    colors *= 1 + np.random.default_rng(0).normal(0.0, 0.012, (height, width, 1))

    texture = np.zeros((height, width, 3)) + BACKGROUND
    texture[mask] = colors[mask]
    # The handle: overgrip on the grip, the throat's end above it; the bumper strip; the butt cap
    texture[:GRIP_BOTTOM] = overgrip(width, GRIP_BOTTOM)
    texture[GRIP_BOTTOM:HANDLE_STRIP_BOTTOM] = paint_zones(right_zones, np.ones(1))[0]
    texture[BUMPER_TOP:] = rgb(design["bumper"])
    left, top, right_edge, bottom = BUTT_CAP
    cap = mask[top:bottom, left:right_edge]
    texture[top:bottom, left:right_edge][cap] = rgb(design["cap"])

    frame = Image.fromarray(texture.clip(0, 255).astype(np.uint8))
    mask_image = Image.fromarray(mask.astype(np.uint8) * 255)
    text, color = design["throat_text"]
    throat = throat_label(text, color, mask)
    if back:
        throat = throat.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    paste_on_frame(frame, throat, (HEAD_CENTER_X, THROAT_TEXT_Y), mask_image)
    letter = text_image(BRANDS[design["brand"]]["letter"], 120, design["cap_letter"], 0)
    frame.paste(letter, ((left + right_edge - letter.width) // 2, (top + bottom - letter.height) // 2), letter)
    return frame


# --- The strings --------------------------------------------------------------------------------


def stencil_mask(brand: str, size: tuple) -> np.ndarray:
    """Where the brand's logo is stenciled on the strings (0..1), in the strings texture."""
    scale = 4
    left, top, right, bottom = STRING_BED
    image = Image.new("L", (size[0] * scale, max(bottom, size[1]) * scale), 0)

    def at(u: float, v: float) -> tuple:
        return ((left + u * (right - left)) * scale, (top + v * (bottom - top)) * scale)

    BRANDS[brand]["logo"](ImageDraw.Draw(image), at)
    # The string bed's UVs show the texture mirrored
    image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT).resize((size[0], image.height // scale), Image.LANCZOS)
    stencil = np.asarray(image, float) / 255
    wrapped = stencil[size[1] :]
    stencil = stencil[: size[1]].copy()
    stencil[: len(wrapped)] = np.maximum(stencil[: len(wrapped)], wrapped)
    return stencil


def paint_strings(design: dict, reference: Image.Image) -> Image.Image:
    pixels = np.asarray(reference, float)
    r, g, b, a = (pixels[..., i] for i in range(4))
    # The reference's own stencil is red; its strings' shading is their brightness
    shade = np.where((r > 150) & (g < 60), 0.9, pixels[..., :3].max(2) / 255.0)
    shade = 0.75 + 0.25 * shade
    stencil = stencil_mask(design["brand"], reference.size)[..., None]
    colors = (rgb(design["stencil"]) * stencil + rgb(design["strings"]) * (1 - stencil)) * shade[..., None]
    colors[a == 0] = 0
    return Image.fromarray(np.dstack([colors, a]).clip(0, 255).astype(np.uint8), "RGBA")


def main() -> None:
    names = sys.argv[1:] or list(DESIGNS)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    reference_strings = Image.open(REFERENCE_STRINGS).convert("RGBA")
    mask = frame_mask(Image.open(REFERENCE_FRAME).convert("RGB"))
    band = HeadBand(mask)
    for name in names:
        design = DESIGNS[name]
        paint_frame(design, mask, band).save(OUT_DIR / f"{name}_frame.png")
        paint_frame(design, mask, band, back=True).save(OUT_DIR / f"{name}_frame_back.png")
        paint_strings(design, reference_strings).save(OUT_DIR / f"{name}_strings.png")
        print("wrote", name)


if __name__ == "__main__":
    main()
