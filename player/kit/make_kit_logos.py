"""Draws the logos on the players' kits as white pictures whose alpha is the shape (their color is set in the
kit, see KitLogo in the game).

Run:  python make_kit_logos.py
Writes <logo>.png into the game's assets/textures/players/kit/logos/.
"""

import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
GAME = Path(os.environ.get("PELOTA_GAME", HERE.parents[2] / "pelota"))
OUT_DIR = GAME / "assets/textures/players/kit/logos"
FONT = Path(os.environ.get("PELOTA_FONT", HERE.parents[2] / "pelota/assets/fonts/Lato-Black.ttf"))
SCALE = 4
WIDTH = 256


def curve(points: list, steps: int = 14) -> list:
    """A smooth closed outline through `points` (Catmull-Rom)."""
    result = []
    n = len(points)
    for i in range(n):
        p0, p1, p2, p3 = (points[(i + k) % n] for k in (-1, 0, 1, 2))
        for s in range(steps):
            t = s / steps
            result.append(tuple(
                0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3)
                for a, b, c, d in zip(p0, p1, p2, p3)
            ))
    return result


class Picture:
    """A picture `height` as high as wide; coordinates in shares of its width."""

    def __init__(self, height: float):
        self.size = WIDTH * SCALE
        self.image = Image.new("L", (self.size, int(self.size * height)), 0)
        self.draw = ImageDraw.Draw(self.image)

    def polygon(self, points: list, fill: int = 255) -> None:
        self.draw.polygon([(x * self.size, y * self.size) for x, y in points], fill=fill)

    def line(self, points: list, width: float, fill: int = 255) -> None:
        points = [(x * self.size, y * self.size) for x, y in points]
        radius = width * self.size / 2
        self.draw.line(points, fill=fill, width=int(radius * 2), joint="curve")
        for x, y in (points[0], points[-1]):
            self.draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=fill)

    def save(self, name: str) -> None:
        shape = self.image.resize((WIDTH, self.image.height // SCALE), Image.LANCZOS)
        picture = Image.new("RGBA", shape.size, (255, 255, 255, 0))
        picture.putalpha(shape)
        picture.save(OUT_DIR / f"{name}.png")


def crocodile() -> None:
    # Facing right, the jaws open and the tail curled up over the back
    p = Picture(0.52)
    p.polygon(curve([
        (0.07, 0.24), (0.05, 0.33), (0.10, 0.40), (0.22, 0.42), (0.36, 0.43), (0.50, 0.42), (0.62, 0.40), (0.70, 0.36),
        (0.80, 0.355), (0.95, 0.375), (0.965, 0.35), (0.86, 0.315), (0.76, 0.285), (0.84, 0.235), (0.945, 0.165),
        (0.935, 0.135), (0.82, 0.165), (0.73, 0.185), (0.70, 0.145), (0.655, 0.155), (0.62, 0.20), (0.50, 0.235),
        (0.36, 0.255), (0.24, 0.275), (0.165, 0.30), (0.135, 0.27), (0.17, 0.18), (0.26, 0.125), (0.235, 0.085),
        (0.13, 0.13),
    ]))
    for x in (0.27, 0.35, 0.43, 0.51, 0.59):
        y = 0.285 - (x - 0.27) * 0.17
        p.polygon([(x - 0.032, y), (x + 0.004, y - 0.062), (x + 0.032, y - 0.008)])
    for x, reach in ((0.27, -0.035), (0.57, 0.035)):
        p.line([(x, 0.40), (x + reach, 0.455), (x + reach + 0.055, 0.485)], 0.040)
    for i in range(4):
        x = 0.79 + i * 0.038
        p.polygon([(x, 0.312 + i * 0.012), (x + 0.012, 0.285 + i * 0.008), (x + 0.024, 0.318 + i * 0.012)])
    p.line([(0.30, 0.345), (0.60, 0.325)], 0.010, 0)
    p.draw.ellipse([c * p.size for c in (0.672, 0.178, 0.694, 0.200)], fill=0)
    p.save("crocodile")


def swoosh() -> None:
    p = Picture(0.40)
    low = [(0.985, 0.03), (0.70, 0.17), (0.46, 0.285), (0.28, 0.355), (0.14, 0.365), (0.045, 0.31), (0.03, 0.21), (0.10, 0.09), (0.17, 0.02)]
    high = [(0.17, 0.02), (0.135, 0.10), (0.15, 0.175), (0.23, 0.205), (0.36, 0.19), (0.62, 0.125)]
    p.polygon(smooth(low) + smooth(high))
    p.save("swoosh")


def smooth(points: list, steps: int = 12) -> list:
    """A smooth open line through `points`."""
    ends = [points[0]] + points + [points[-1]]
    result = []
    for i in range(1, len(ends) - 2):
        p0, p1, p2, p3 = ends[i - 1 : i + 3]
        for s in range(steps + 1):
            t = s / steps
            result.append(tuple(
                0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3)
                for a, b, c, d in zip(p0, p1, p2, p3)
            ))
    return result


def three_bars() -> None:
    # Three slanted bars rising to the right
    p = Picture(0.66)
    lean = 0.52
    for x, top in ((0.00, 0.42), (0.27, 0.22), (0.54, 0.02)):
        high = top + 0.115
        p.polygon([(x, high), (x + 0.2, top), (x + 0.2 + (0.62 - top) * lean, 0.62), (x + (0.62 - high) * lean, 0.62)])
    p.save("three_bars")


def three_stripes() -> None:
    # The stripes down the outside of a shoe
    p = Picture(0.62)
    for x in (0.14, 0.40, 0.66):
        p.polygon([(x, 0.03), (x + 0.16, 0.03), (x + 0.08, 0.59), (x - 0.10, 0.59)])
    p.save("three_stripes")


def crossed_stripes() -> None:
    # Two long curved lines crossed by two short ones, on the outside of a shoe
    p = Picture(0.55)
    p.line(smooth([(0.03, 0.17), (0.30, 0.13), (0.62, 0.22), (0.95, 0.49)]), 0.050)
    p.line(smooth([(0.05, 0.31), (0.32, 0.27), (0.60, 0.35), (0.80, 0.51)]), 0.050)
    p.line(smooth([(0.40, 0.03), (0.35, 0.22), (0.24, 0.51)]), 0.050)
    p.line(smooth([(0.57, 0.04), (0.53, 0.24), (0.42, 0.52)]), 0.050)
    p.save("crossed_stripes")


def balls_and_wedges() -> None:
    # Two balls and the wedges beside them
    p = Picture(0.8)
    for cy in (0.22, 0.56):
        p.draw.ellipse([c * p.size for c in (0.06, cy - 0.155, 0.37, cy + 0.155)], fill=255)
    p.polygon([(0.42, 0.30), (0.94, 0.06), (0.94, 0.40)])
    p.polygon([(0.42, 0.56), (0.94, 0.45), (0.94, 0.76)])
    p.save("balls_and_wedges")


def cloud() -> None:
    # A ring open to the right, with the n beside it
    p = Picture(0.62)
    p.draw.arc([c * p.size for c in (0.05, 0.06, 0.55, 0.56)], 40, 320, fill=255, width=int(0.10 * p.size))
    p.line([(0.42, 0.13), (0.55, 0.13)], 0.095)
    p.line(smooth([(0.67, 0.52), (0.67, 0.26), (0.79, 0.17), (0.91, 0.27), (0.91, 0.52)]), 0.095)
    p.save("cloud")


def bar() -> None:
    # A plain bar, to put lettering on
    p = Picture(0.2)
    p.polygon([(0.01, 0.01), (0.99, 0.01), (0.99, 0.19), (0.01, 0.19)])
    p.save("bar")


def uniqlo() -> None:
    # A square with the name cut out in two lines
    p = Picture(1.0)
    p.polygon([(0.02, 0.02), (0.98, 0.02), (0.98, 0.98), (0.02, 0.98)])
    font = ImageFont.truetype(str(FONT), int(0.50 * p.size))
    top, bottom = font.getbbox("H")[1], font.getbbox("H")[3]
    for text, y in (("UNI", 0.11), ("QLO", 0.54)):
        width = font.getlength(text)
        line = Image.new("L", (int(width), int(bottom - top + 0.06 * p.size)), 0)
        ImageDraw.Draw(line).text((0, -top + 0.01 * p.size), text, font=font, fill=255)
        line = line.resize((int(0.80 * p.size), int(0.36 * p.size)), Image.LANCZOS)
        p.image.paste(0, (int(0.10 * p.size), int(y * p.size)), line)
    p.save("uniqlo")


def lettering(name: str, text: str, spacing: float = 0.06) -> None:
    font = ImageFont.truetype(str(FONT), 400)
    widths = [font.getlength(letter) for letter in text]
    gap = 400 * spacing
    total = sum(widths) + gap * (len(text) - 1)
    top, bottom = font.getbbox("H")[1], font.getbbox("H")[3]
    image = Image.new("L", (int(total + 20), bottom - top + 20), 0)
    draw, x = ImageDraw.Draw(image), 10.0
    for letter, width in zip(text, widths):
        draw.text((x, 10 - top), letter, font=font, fill=255)
        x += width + gap
    shape = image.resize((WIDTH, max(1, round(WIDTH * image.height / image.width))), Image.LANCZOS)
    picture = Image.new("RGBA", shape.size, (255, 255, 255, 0))
    picture.putalpha(shape)
    picture.save(OUT_DIR / f"{name}.png")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for draw in (crocodile, swoosh, three_bars, three_stripes, crossed_stripes, balls_and_wedges, cloud, bar, uniqlo):
        draw()
    for name, text in (("lacoste", "LACOSTE"), ("boss", "BOSS"), ("wilson", "WILSON"), ("asics", "ASICS")):
        lettering(name, text)


if __name__ == "__main__":
    main()
