#!/usr/bin/env python3
"""Draws the boards of the tournaments that are not the US Open: atlases laid out like
sponsor_logos.png (see UsOpenLogos.RECTS), without sponsors: one with the game's own name, and one
for each stadium in scenes/environments/venues with the tournament's name in plain lettering and an
emblem drawn here (not the tournaments' own logos, which are protected).

    python make_tour_logos.py <pelota folder>

Needs Pillow. Writes scenes/environments/us_open/tour_logos.png and
scenes/environments/venues/*/boards.png into the game.
"""
import math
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


# The stadiums' boards: name, year of the first tournament, place, the court's name and the emblem
VENUES = {
    "wimbledon": ("WIMBLEDON", "1877", "LONDON", "CENTRE COURT", "grass"),
    "roland_garros": ("ROLAND-GARROS", "1891", "PARIS", "COURT PHILIPPE-CHATRIER", "clay"),
    "australian_open": ("AUSTRALIAN OPEN", "1905", "MELBOURNE", "ROD LAVER ARENA", "sun"),
}
EMBLEMS = {"us_open", "us_open_finals", "cadillac_crest", "polo_pony"}


def venue_texts(name, year, place, court):
    """What is written instead of each logo; the others say the tournament's name."""
    return {
        "arthur_ashe_stadium": court,
        "breaking_barriers": court,
        "usopen_org": name if len(name) > 12 else f"{name}  {place}",
        "polo_ralph_lauren": f"{name}  {place}",
        "american_express": place if len(place) < 7 else year,
        "usta": place,
        "ibm": year,
        "argenx": place,
        "evian": place,
        "fage": year,
        "rolex": "TIME",
        "healthiest_sport": year,
        "emirates": place,
    }


def emblem(atlas, box, kind):
    """A tennis ball in the tournament's element: on blades of grass, sliding over clay, or as the
    sun over the sea. Drawn four times as large, for smooth edges."""
    x, y, w, h = box
    scale = 4
    picture = Image.new("RGBA", (int(w) * scale, int(h) * scale), WHITE + (0,))
    draw = ImageDraw.Draw(picture)
    cx, base, r = w * scale / 2, h * scale, h * scale
    solid, clear = WHITE + (255,), WHITE + (0,)
    if kind == "grass":
        ball_at(draw, cx, base * 0.36, r * 0.34, solid, clear)
        for i in range(-4, 5):
            foot, tip = cx + i * r * 0.105, cx + i * r * 0.16
            top = base * (0.60 + 0.025 * abs(i))
            draw.polygon([(foot - r * 0.045, base), (foot + r * 0.045, base), (tip, top)], fill=solid)
    elif kind == "clay":
        ball_at(draw, cx + r * 0.24, base * 0.4, r * 0.34, solid, clear)
        for i, (length, width) in enumerate([(1.15, 0.05), (0.85, 0.04), (0.5, 0.03)]):
            line = base * (0.8 + i * 0.075)
            right = cx + r * 0.5 - i * r * 0.12
            draw.rounded_rectangle(
                (right - length * r, line, right, line + width * r), radius=width * r / 2, fill=solid
            )
    else:
        ball_at(draw, cx, base * 0.52, r * 0.3, solid, clear)
        for i in range(7):
            angle = math.pi * (1 + i / 6)
            a, b = r * 0.36, r * 0.48
            draw.line(
                (cx + a * math.cos(angle), base * 0.52 + a * math.sin(angle),
                 cx + b * math.cos(angle), base * 0.52 + b * math.sin(angle)),
                fill=solid, width=int(r * 0.045))
        draw.rectangle((0, base * 0.62, picture.width, base), fill=clear)
        for i, half in enumerate((0.55, 0.4, 0.25)):
            line = base * (0.67 + i * 0.11)
            draw.rounded_rectangle(
                (cx - half * r, line, cx + half * r, line + r * 0.05), radius=r * 0.025, fill=solid)
    atlas.paste(picture.resize((int(w), int(h)), Image.LANCZOS), (int(x), int(y)))


def ball_at(draw, cx, cy, r, solid, clear):
    draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=solid)
    for side in (-1, 1):
        sx, sr = cx + side * r * 1.35, r * 0.95
        draw.ellipse((sx - sr, cy - sr, sx + sr, cy + sr), outline=clear, width=max(int(r * 0.13), 2))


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


def draw_atlas(rects, font_path, texts, default, emblem_kind=None):
    # White everywhere, so that the edges of the letters do not darken in the mipmaps
    atlas = Image.new("RGBA", (SIZE, SIZE), WHITE + (0,))
    draw = ImageDraw.Draw(atlas)
    for name, numbers in rects:
        x, y, w, h = (float(n) * SIZE for n in numbers.split(","))
        if emblem_kind and name in EMBLEMS:
            emblem(atlas, (x, y, w, h), emblem_kind)
            continue
        if name in BALLS:
            ball(draw, (x + w / 2, y + h / 2), min(w, h) / 2 - 1)
            continue
        text = texts.get(name, default)
        font = fit(font_path, text, w, h * (0.72 if h > 90 else 0.95))
        color = GOLD if name == "rolex" else WHITE
        draw.text((x + w / 2, y + h / 2), text, font=font, fill=color + (255,), anchor="mm")
    return atlas


def main():
    environments = Path(sys.argv[1]) / "scenes/environments"
    source = (environments / "us_open/us_open_logos.gd").read_text()
    rects = re.findall(r'&"(\w+)": Rect2\(([\d., ]+)\)', source)
    font_path = str(Path(sys.argv[1]) / "assets/fonts/Lato-Black.ttf")
    draw_atlas(rects, font_path, TEXTS, "PELOTA").save(
        environments / "us_open/tour_logos.png", optimize=True
    )
    for folder, (name, year, place, court, kind) in VENUES.items():
        texts = venue_texts(name, year, place, court)
        draw_atlas(rects, font_path, texts, name, kind).save(
            environments / "venues" / folder / "boards.png", optimize=True
        )


if __name__ == "__main__":
    main()
