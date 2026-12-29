#!/usr/bin/env python3
"""Draws the textures of what stands around the smaller stadiums (see VenueScenery): a card of
leaves and the mesh of a fence.

    python make_scenery_textures.py <pelota folder>

Needs Pillow. Writes assets/textures/scenery/{leaves,wire}.png into the game.
"""
import math
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw


def leaves(size=512, scale=2):
    rng = random.Random(7)
    full = size * scale
    # Green everywhere, so that the edges of the leaves do not darken in the mipmaps
    picture = Image.new("RGBA", (full, full), (74, 104, 44, 0))
    draw = ImageDraw.Draw(picture)
    for i in range(300):
        angle, out = rng.random() * math.tau, math.sqrt(rng.random()) * 0.43 * full
        x, y = full / 2 + math.cos(angle) * out, full / 2 + math.sin(angle) * out
        length, turn = rng.uniform(0.045, 0.075) * full, rng.random() * math.tau
        light = rng.uniform(0.6, 1.25) * (0.75 + 0.25 * i / 300)
        color = (int(72 * light), int(106 * light), int(42 * light), 255)
        points = []
        for step in range(17):
            side = 1 if step <= 8 else -1
            along = (step / 8 * 2 - 1) if step <= 8 else (1 - (step - 8) / 8 * 2)
            wide = 0.42 * (1 - along * along) * side
            points.append(
                (x + (math.cos(turn) * along - math.sin(turn) * wide) * length,
                 y + (math.sin(turn) * along + math.cos(turn) * wide) * length))
        draw.polygon(points, fill=color)
        vein = tuple(min(int(c * 1.25), 255) for c in color[:3]) + (255,)
        draw.line(
            (x - math.cos(turn) * length * 0.8, y - math.sin(turn) * length * 0.8,
             x + math.cos(turn) * length * 0.8, y + math.sin(turn) * length * 0.8),
            fill=vein, width=2 * scale)
    return picture.resize((size, size), Image.LANCZOS)


def wire(size=256, scale=4):
    full = size * scale
    picture = Image.new("RGBA", (full, full), (120, 126, 122, 0))
    draw = ImageDraw.Draw(picture)
    step = full // 8
    for i in range(-8, 17):
        for way in (1, -1):
            start = i * step
            draw.line((start, 0, start + way * full, full), fill=(120, 126, 122, 255), width=5 * scale // 2)
    return picture.resize((size, size), Image.LANCZOS)


def main():
    folder = Path(sys.argv[1]) / "assets/textures/scenery"
    folder.mkdir(parents=True, exist_ok=True)
    leaves().save(folder / "leaves.png", optimize=True)
    wire().save(folder / "wire.png", optimize=True)


if __name__ == "__main__":
    main()
