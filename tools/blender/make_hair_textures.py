# Makes the textures of the players' hair and stubble in assets/textures/players/hair/:
#   strands.png   an atlas of COLUMNS columns of painted strands growing from the bottom (root) to the top
#                 (tip): brightness of each strand and its alpha. Columns 0 to 3 are straight hair from dense
#                 to loose, 4 to 6 wavy to frizzy, 7 has no gaps (the hair underneath, see head_sculptor.py)
#   hairs.png     an atlas of as many columns of a few single hairs, for brows and beards
#   stubble.png   tiling height of hairs cut to the skin: the denser the stubble, the more of it shows
#
# Usage (from anywhere):
#   blender -b --python tools/blender/make_hair_textures.py

import os
import sys

import numpy

sys.path.insert(0, os.path.dirname(__file__))
import make_player_textures as textures  # noqa: E402

OUTPUT = os.path.join(textures.OUTPUT, "hair")
SIZE = 1024
COLUMNS = 8
## Strands, their wander (px), waves along them and the size of these (px), by column
STRANDS = [
    (62, 5, 0, 0), (46, 7, 0, 0), (32, 9, 0, 0), (20, 11, 0, 0),
    (44, 7, 1.5, 6), (40, 8, 3.0, 9), (46, 9, 6.0, 9), (150, 6, 0, 0),
]
## Size of a column of the single hairs and how many are on it
HAIR_COLUMN = (64, 256)
HAIRS = (4, 7)
STUBBLE_SIZE = 512
STUBBLE_HAIRS = 3400


def main():
    os.makedirs(OUTPUT, exist_ok=True)
    textures.save_png(os.path.join(OUTPUT, "strands.png"), strands())
    textures.save_png(os.path.join(OUTPUT, "hairs.png"), hairs())
    textures.save_png(os.path.join(OUTPUT, "stubble.png"), stubble())


def strands():
    rng = numpy.random.default_rng(5)
    width = SIZE // COLUMNS
    color = numpy.full((SIZE, SIZE), 0.6)
    alpha = numpy.zeros((SIZE, SIZE))
    rows = numpy.arange(SIZE)
    along = rows / (SIZE - 1)
    for column, (count, wander, waves, wave_size) in enumerate(STRANDS):
        solid = column == COLUMNS - 1
        if solid:
            alpha[:, column * width : (column + 1) * width] = 1.0
        for _ in range(count):
            margin = 0 if solid else 12
            start = rng.uniform(margin, width - margin)
            drift = rng.normal(0.0, wander) * along + rng.normal(0.0, wander * 0.6) * numpy.sin(along * rng.uniform(2.0, 5.0) + rng.uniform(0, 6.28))
            if waves:
                drift = drift + wave_size * rng.uniform(0.6, 1.2) * numpy.sin(along * waves * 6.283 * rng.uniform(0.85, 1.15) + rng.uniform(0, 6.28)) * along ** 0.3
            # Strands on a lock lean together toward its tip
            middle = width / 2.0
            x = start + drift + (0.0 if solid else (middle - start) * 0.45 * along ** 2)
            end = 1.0 if solid else rng.uniform(0.55, 0.99)
            # Not all from the same line, which would show as the straight end of the card at a hairline
            begin = 0.0 if solid else rng.uniform(0.0, 0.22)
            half = rng.uniform(0.9, 1.7) * numpy.clip((end - along) / 0.35, 0.0, 1.0) ** 0.6
            half = half * numpy.clip((along - begin) / 0.06 + 0.4, 0.4, 1.0)
            brightness = numpy.clip(rng.normal(0.72, 0.16), 0.3, 1.0)
            for offset in range(-3, 4):
                pixel = numpy.floor(x).astype(int) + offset
                cover = numpy.clip(half + 0.5 - numpy.abs(pixel + 0.5 - x), 0.0, 1.0) * (along < end) * (along >= begin)
                if solid:
                    pixel = pixel % width
                    inside = numpy.ones(SIZE, dtype=bool)
                else:
                    inside = (pixel >= 1) & (pixel < width - 1)
                r, c, a = rows[inside], pixel[inside] + column * width, cover[inside]
                # Rounded: brighter in the middle of the strand
                tone = brightness * (1.0 - 0.25 * abs(offset) / 3.0)
                color[r, c] = color[r, c] * (1.0 - a) + tone * a
                alpha[r, c] = numpy.maximum(alpha[r, c], a)
    return numpy.dstack((color, color, color, alpha))


def hairs():
    rng = numpy.random.default_rng(11)
    width, height = HAIR_COLUMN
    along = (numpy.arange(height) / (height - 1))[:, None]
    color = numpy.full((height, width * COLUMNS), 0.72)
    alpha = numpy.zeros((height, width * COLUMNS))
    for column in range(COLUMNS):
        x = numpy.arange(width)[None, :] + 0.5
        part = slice(column * width, (column + 1) * width)
        for _ in range(rng.integers(*HAIRS)):
            root, lean, bend = rng.uniform(14, width - 14), rng.normal(0.0, 7.0), rng.normal(0.0, 7.0)
            begin, end = rng.uniform(0.0, 0.3), rng.uniform(0.7, 1.0)
            share = (along - begin) / (end - begin)
            line = root + lean * share + bend * share ** 2
            half = 2.6 * numpy.clip(1.0 - share, 0.0, 1.0) ** 0.5 * (share > 0.0)
            cover = numpy.clip(half + 0.5 - numpy.abs(x - line), 0.0, 1.0) * (half > 0.05)
            color[:, part] = color[:, part] * (1.0 - cover) + rng.uniform(0.55, 0.9) * cover
            alpha[:, part] = numpy.maximum(alpha[:, part], cover)
    return numpy.dstack((color, color, color, alpha))


def stubble():
    rng = numpy.random.default_rng(9)
    size = STUBBLE_SIZE
    height = numpy.zeros((size, size))
    for _ in range(STUBBLE_HAIRS):
        x, y, tone = rng.uniform(0, size), rng.uniform(0, size), rng.uniform(0.15, 1.0)
        angle, length = rng.normal(1.57, 0.5), rng.uniform(3.0, 8.0)
        for step in numpy.arange(0.0, length, 0.7):
            px, py = x + numpy.cos(angle) * step, y + numpy.sin(angle) * step
            for dx in (0, 1):
                for dy in (0, 1):
                    i, j = int(px) + dx, int(py) + dy
                    near = max(0.0, 1.0 - abs(px - i)) * max(0.0, 1.0 - abs(py - j))
                    height[j % size, i % size] = max(height[j % size, i % size], tone * min(near * 1.6, 1.0))
    return numpy.dstack((height, height, height, numpy.ones_like(height)))


if __name__ == "__main__":
    main()
