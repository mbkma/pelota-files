#!/usr/bin/env python3
"""Draws the boards of the tournaments that are not the US Open: atlases laid out like
sponsor_logos.png (see UsOpenLogos.RECTS), without real sponsors: one with the game's own name (on
the training courts), one for each Grand Slam stadium in scenes/environments/venues with the
tournament's name in plain lettering and an emblem drawn here (not the tournaments' own logos, which
are protected), and one for each smaller tournament with its name, its emblem and the sponsors made
up for the career mode.

    python make_tour_logos.py <pelota folder>

Needs Pillow. Writes scenes/environments/us_open/tour_logos.png,
scenes/environments/venues/*/boards.png, and venues/tour/boards/*.png and venues/tour/towel.png into
the game.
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
# The smaller tournaments: name, place, and the emblem
TOUR = {
    "adelaide_trophy": ("ADELAIDE TROPHY", "ADELAIDE", "sun"),
    "atlanta_trophy": ("ATLANTA TROPHY", "ATLANTA", "star"),
    "barcelona_cup": ("BARCELONA CUP", "BARCELONA", "wave"),
    "berlin_cup": ("BERLIN CUP", "BERLIN", "grass"),
    "bratislava_challenger": ("BRATISLAVA CHALLENGER", "BRATISLAVA", "tower"),
    "buenos_aires_cup": ("BUENOS AIRES CUP", "BUENOS AIRES", "sun"),
    "canberra_challenger": ("CANBERRA CHALLENGER", "CANBERRA", "star"),
    "chengdu_trophy": ("CHENGDU TROPHY", "CHENGDU", "leaf"),
    "concepcion_challenger": ("CONCEPCI\u00d3N CHALLENGER", "CONCEPCI\u00d3N", "wave"),
    "dallas_trophy": ("DALLAS TROPHY", "DALLAS", "star"),
    "estoril_trophy": ("ESTORIL TROPHY", "ESTORIL", "wave"),
    "geneva_trophy": ("GENEVA TROPHY", "GENEVA", "wave"),
    "gstaad_trophy": ("GSTAAD TROPHY", "GSTAAD", "peaks"),
    "lyon_challenger": ("LYON CHALLENGER", "LYON", "tower"),
    "madrid_masters": ("MADRID MASTERS", "MADRID", "clay"),
    "mallorca_trophy": ("MALLORCA TROPHY", "MALLORCA", "sun"),
    "miami_masters": ("MIAMI MASTERS", "MIAMI", "sun"),
    "montpellier_trophy": ("MONTPELLIER TROPHY", "MONTPELLIER", "tower"),
    "munich_challenger": ("MUNICH CHALLENGER", "MUNICH", "peaks"),
    "nottingham_challenger": ("NOTTINGHAM CHALLENGER", "NOTTINGHAM", "leaf"),
    "phoenix_challenger": ("PHOENIX CHALLENGER", "PHOENIX", "sun"),
    "prague_challenger": ("PRAGUE CHALLENGER", "PRAGUE", "tower"),
    "rotterdam_cup": ("ROTTERDAM CUP", "ROTTERDAM", "wave"),
    "season_finals": ("SEASON FINALS", "TURIN", "star"),
    "shanghai_masters": ("SHANGHAI MASTERS", "SHANGHAI", "tower"),
    "split_challenger": ("SPLIT CHALLENGER", "SPLIT", "wave"),
    "tokyo_cup": ("TOKYO CUP", "TOKYO", "peaks"),
    "toronto_masters": ("TORONTO MASTERS", "TORONTO", "leaf"),
    "vienna_trophy": ("VIENNA TROPHY", "VIENNA", "tower"),
    "winnipeg_challenger": ("WINNIPEG CHALLENGER", "WINNIPEG", "leaf"),
    "olympic_tournament": ("OLYMPIC TOURNAMENT", "OLYMPIC PARK", "leaf"),
    "nations_cup": ("NATIONS CUP", "VALENCIA", "star"),
}
# The sponsors of the career mode (see career_rules.tres), in turn on the boards for sponsors
SPONSORS = ["KESTREL", "MERIDIAN", "ZEST", "VOLTADE", "AURUM & FINCH", "OSTARA"]
SPONSOR_BOARDS = [
    "chase", "emirates", "american_express", "wilson", "evian", "chubb", "deloitte", "argenx",
    "fage", "ihg", "ticketmaster", "cadillac", "polo", "espn",
]
# A Grand Slam stadium's own sponsors, also made up: what is written instead of some logos
VENUE_SPONSORS = {
    "roland_garros": {
        "chase": "MERIDIAN", "emirates": "KESTREL", "polo": "OSTARA", "evian": "OSTARA",
        "wilson": "ZEST", "chubb": "VOLTADE", "deloitte": "KESTREL", "ihg": "AURUM & FINCH",
        "espn": "ZEST",
    },
}
EMBLEMS = {"us_open", "us_open_finals", "cadillac_crest", "polo_pony"}


def venue_texts(name, year, place, court):
    """What is written instead of each logo; the others say the tournament's name."""
    full_name = name if name.startswith(place) else f"{name}  {place}"
    return {
        "arthur_ashe_stadium": court,
        "breaking_barriers": court,
        "usopen_org": name if len(name) > 12 else full_name,
        "polo_ralph_lauren": full_name,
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


def tour_texts(index, name, place):
    """The same for a smaller tournament, with the sponsors in another order at each."""
    texts = venue_texts(name, "TENNIS", place, name)
    for i, board in enumerate(SPONSOR_BOARDS):
        texts[board] = SPONSORS[(i + index) % len(SPONSORS)]
    return texts


def towel(size=(512, 1024)):
    """A white towel with stripes across both ends."""
    picture = Image.new("RGB", size, (244, 243, 238))
    draw = ImageDraw.Draw(picture)
    for start, height, color in [(60, 46, (28, 62, 108)), (118, 12, (214, 160, 52))]:
        for y in (start, size[1] - start - height):
            draw.rectangle((0, y, size[0], y + height), fill=color)
    return picture


def emblem(atlas, box, kind):
    """A tennis ball in the tournament's element: on blades of grass, sliding over clay, as the sun
    over the sea, over waves or peaks, on a tower, in a star or on a twig. Drawn four times as large,
    for smooth edges."""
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
    elif kind == "wave":
        ball_at(draw, cx, base * 0.32, r * 0.3, solid, clear)
        for row in range(3):
            points = [
                (cx + (x / 40 - 1) * r * (0.62 - row * 0.12),
                 base * (0.72 + row * 0.11) + math.sin(x / 80 * math.tau * 2) * r * 0.04)
                for x in range(81)
            ]
            draw.line(points, fill=solid, width=int(r * 0.055), joint="curve")
    elif kind == "peaks":
        ball_at(draw, cx + r * 0.3, base * 0.27, r * 0.22, solid, clear)
        for left, top, right in [(-0.62, 0.3, 0.2), (-0.1, 0.52, 0.62)]:
            draw.polygon(
                [(cx + left * r, base * 0.95), (cx + (left + right) / 2 * r, base * top),
                 (cx + right * r, base * 0.95)], fill=solid)
            tip = (left + right) / 2
            draw.line(
                [(cx + (tip - 0.13) * r, base * (top + 0.22)), (cx + (tip - 0.03) * r, base * (top + 0.15)),
                 (cx + (tip + 0.05) * r, base * (top + 0.24)), (cx + (tip + 0.14) * r, base * (top + 0.17))],
                fill=clear, width=int(r * 0.04))
    elif kind == "tower":
        ball_at(draw, cx, base * 0.24, r * 0.22, solid, clear)
        draw.polygon(
            [(cx - r * 0.2, base * 0.95), (cx - r * 0.09, base * 0.5), (cx + r * 0.09, base * 0.5),
             (cx + r * 0.2, base * 0.95)], fill=solid)
        for side in (-1, 1):
            for i in range(3):
                house = cx + side * r * (0.3 + i * 0.13)
                draw.rectangle(
                    (house - r * 0.045, base * (0.66 + i * 0.09), house + r * 0.045, base * 0.95),
                    fill=solid)
    elif kind == "star":
        points = []
        for i in range(10):
            out = r * (0.52 if i % 2 == 0 else 0.3)
            angle = math.pi * (i / 5 - 0.5)
            points.append((cx + out * math.cos(angle), base * 0.52 + out * math.sin(angle)))
        draw.polygon(points, fill=solid)
        draw.ellipse((cx - r * 0.26, base * 0.52 - r * 0.26, cx + r * 0.26, base * 0.52 + r * 0.26), fill=clear)
        ball_at(draw, cx, base * 0.52, r * 0.21, solid, clear)
    elif kind == "leaf":
        ball_at(draw, cx, base * 0.28, r * 0.25, solid, clear)
        draw.line((cx, base * 0.52, cx, base * 0.97), fill=solid, width=int(r * 0.05))
        for side in (-1, 1):
            for i in range(2):
                y, out = base * (0.88 - i * 0.17), r * (0.5 - i * 0.12)
                points = [(cx, y)]
                for step in range(1, 12):
                    t = step / 12
                    points.append((cx + side * out * t, y - r * (0.22 * t + 0.16 * math.sin(math.pi * t))))
                points.append((cx + side * out, y - r * 0.24))
                for step in range(11, 0, -1):
                    t = step / 12
                    points.append((cx + side * out * t, y - r * (0.24 * t - 0.08 * math.sin(math.pi * t))))
                draw.polygon(points, fill=solid)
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
        texts = venue_texts(name, year, place, court) | VENUE_SPONSORS.get(folder, {})
        draw_atlas(rects, font_path, texts, name, kind).save(
            environments / "venues" / folder / "boards.png", optimize=True
        )
    tour = environments / "venues/tour"
    (tour / "boards").mkdir(parents=True, exist_ok=True)
    towel().save(tour / "towel.png", optimize=True)
    for index, (event, (name, place, kind)) in enumerate(TOUR.items()):
        draw_atlas(rects, font_path, tour_texts(index, name, place), name, kind).save(
            tour / "boards" / f"{event}.png", optimize=True
        )


if __name__ == "__main__":
    main()
