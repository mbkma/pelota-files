"""Paints the prints of the tournaments' towels (a stripe near each end, the logo above the front
one): the US Open's into the game's assets/textures/props/us_open_towel.png, those of the stadiums in
scenes/environments/venues beside their boards, whose emblem is on them. Needs numpy and Pillow."""

import os
from pathlib import Path

import numpy as np
from PIL import Image

GAME = Path(os.environ.get("PELOTA_GAME", Path(__file__).resolve().parents[3] / "pelota"))
SIZE = (512, 1024)
US_OPEN, VENUES = "scenes/environments/us_open/", "scenes/environments/venues/"
# Each towel: its texture, the atlas with the logo, and the colors of the cloth, the stripes, the
# lettering and the mark above it
TOWELS = (
    ("assets/textures/props/us_open_towel.png", US_OPEN + "sponsor_logos.png",
     (26, 42, 88), (48, 158, 118), (232, 235, 240), (250, 214, 40)),
    (VENUES + "wimbledon/towel.png", VENUES + "wimbledon/boards.png",
     (28, 84, 52), (88, 50, 120), (236, 236, 228), (236, 236, 228)),
    (VENUES + "roland_garros/towel.png", VENUES + "roland_garros/boards.png",
     (186, 84, 44), (24, 78, 62), (240, 234, 222), (240, 234, 222)),
    (VENUES + "australian_open/towel.png", VENUES + "australian_open/boards.png",
     (28, 96, 176), (120, 196, 232), (240, 243, 246), (240, 243, 246)),
)
# Middle and height of the stripes, and of the logo (share of the length)
STRIPES = ((0.13, 0.022), (0.93, 0.022))
LOGO_MIDDLE, LOGO_WIDTH = 0.785, 0.5
# The US Open logo in sponsor_logos.png (see UsOpenLogos.RECTS), its mark above its lettering
LOGO_RECT, MARK_SHARE = (0.70020, 0.00391, 0.09961, 0.06055), 0.5


def paint(texture, atlas_path, cloth, stripes, lettering, mark):
    width, height = SIZE
    print_ = np.empty((height, width, 3), np.float32)
    print_[:] = cloth
    rows = np.arange(height) / height
    for middle, share in STRIPES:
        print_[np.abs(rows - middle) < share * 0.5] = stripes
    atlas = Image.open(GAME / atlas_path).convert("RGBA")
    x, y, w, h = (round(value * atlas.width) for value in LOGO_RECT)
    logo = atlas.crop((x, y, x + w, y + h))
    logo_width = round(width * LOGO_WIDTH)
    logo = logo.resize((logo_width, round(logo_width * h / w)), Image.LANCZOS)
    ink = np.asarray(logo, np.float32)[..., 3:] / 255.0
    colors = np.empty(ink.shape[:2] + (3,), np.float32)
    colors[:] = lettering
    colors[: round(len(colors) * MARK_SHARE)] = mark
    top, left = round(height * LOGO_MIDDLE - len(ink) / 2), (width - logo_width) // 2
    place = print_[top:top + len(ink), left:left + logo_width]
    place[:] = place * (1.0 - ink) + colors * ink
    # The loops of the cloth take the color unevenly
    grain = np.random.default_rng(3).normal(1.0, 0.035, (height, width, 1))
    target = GAME / texture
    target.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(print_ * grain, 0, 255).astype(np.uint8)).save(target)
    print("saved", target)


for towel in TOWELS:
    paint(*towel)
