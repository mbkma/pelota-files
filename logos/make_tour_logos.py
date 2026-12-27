#!/usr/bin/env python3
"""Draws the boards of the tournaments that are not the US Open: an atlas laid out like
sponsor_logos.png (see UsOpenLogos.RECTS), with the game's own name instead of the sponsors.

    python make_tour_logos.py <pelota folder>

Needs Pillow. Writes scenes/environments/us_open/tour_logos.png into the game.
"""
import re
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

SIZE = 2048
WHITE = (255, 255, 255)
GOLD = (226, 194, 104)
# What is written instead of each logo; the others say PELOTA
TEXTS = {
    "us_open_finals": "FINALS",
    "usopen_org": "PELOTA TOUR",
    "jp_morgan": "PELOTA TOUR",
    "ticketmaster": "TENNIS FOR ALL",
    "cadillac": "TENNIS FOR ALL",
    "polo_ralph_lauren": "THE PELOTA TENNIS TOUR",
    "arthur_ashe_stadium": "THE PELOTA TENNIS TOUR",
    "breaking_barriers": "THE PELOTA TENNIS TOUR",
    "american_express": "TENNIS",
    "usta": "TOUR",
    "ibm": "TOUR",
    "argenx": "TENNIS",
    "evian": "TENNIS",
    "fage": "TOUR",
    "rolex": "TIME",
    "healthiest_sport": "TOUR",
}
# Logos that are only a ball
BALLS = {"us_open", "cadillac_crest"}


def fit(font_path, text, width, height):
    size = 400
    font = ImageFont.truetype(font_path, size)
    box = font.getbbox(text)
    scale = min(width / (box[2] - box[0]), height / (box[3] - box[1]))
    return ImageFont.truetype(font_path, max(int(size * scale * 0.98), 8))


def ball(draw, center, radius):
    x, y = center
    draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=WHITE)
    for side in (-1, 1):
        cx = x + side * radius * 1.35
        r = radius * 0.95
        draw.ellipse(
            (cx - r, y - r, cx + r, y + r), outline=(255, 255, 255, 0), width=max(int(radius * 0.12), 2)
        )


def main():
    game = Path(sys.argv[1])
    folder = game / "scenes/environments/us_open"
    source = (folder / "us_open_logos.gd").read_text()
    rects = re.findall(r'&"(\w+)": Rect2\(([\d., ]+)\)', source)
    font_path = str(game / "assets/fonts/Lato-Black.ttf")
    # White everywhere, so that the edges of the letters do not darken in the mipmaps
    atlas = Image.new("RGBA", (SIZE, SIZE), WHITE + (0,))
    draw = ImageDraw.Draw(atlas)
    for name, numbers in rects:
        x, y, w, h = (float(n) * SIZE for n in numbers.split(","))
        if name in BALLS:
            ball(draw, (x + w / 2, y + h / 2), min(w, h) / 2 - 1)
            continue
        text = TEXTS.get(name, "PELOTA")
        font = fit(font_path, text, w, h * (0.72 if h > 90 else 0.95))
        color = GOLD if name == "rolex" else WHITE
        draw.text((x + w / 2, y + h / 2), text, font=font, fill=color + (255,), anchor="mm")
    atlas.save(folder / "tour_logos.png", optimize=True)


if __name__ == "__main__":
    main()
