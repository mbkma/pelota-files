#!/usr/bin/env python3
"""Draws what a day of tennis leaves on a clay court into a seamless texture TILE m across: slides,
the thin, pale scuffs of shoes, shoe prints, ball marks, and the crumbs of clay they throw up. See clay_court.gdshader in the game.

    python3 make_clay_marks.py <game>/assets/textures/court      needs numpy and Pillow

clay_marks.png         red: height (0.5: the rolled ground), green: loose, pale dust (0.5: none, 0: damp
                       ground laid bare), blue: how worn the court has to be for the mark to show
clay_marks_normal.png  the normals of that height
"""

import sys
from pathlib import Path

import numpy as np
from PIL import Image

SIZE = 2048
TILE = 5.0
# Depth (m) between heights 0 and 1, exaggerated: the marks are a few millimeters deep
DEPTH = 0.03
SLIDES, SCUFFS, PRINTS, BALLS = 55, 420, 420, 60


def noise(rng, cells: int, octaves: int = 4) -> np.ndarray:
    """Seamless noise (mean 0, about -1 to 1) whose largest waves are TILE / cells long."""
    f = np.hypot(*np.meshgrid(np.fft.fftfreq(SIZE, 1 / SIZE), np.fft.rfftfreq(SIZE, 1 / SIZE),
                              indexing="ij"))
    gain = np.where((f >= cells) & (f < cells * 2**octaves), np.maximum(f, 1.0) ** -1.6, 0.0)
    x = np.fft.irfft2(np.fft.rfft2(rng.standard_normal((SIZE, SIZE))) * gain, s=(SIZE, SIZE))
    return x / (2.5 * x.std())


def smooth(a: float, b: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


class Ground:
    def __init__(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed)
        self.height = np.zeros((SIZE, SIZE))
        self.dust = np.zeros((SIZE, SIZE))
        self.age = np.ones((SIZE, SIZE))
        self.ragged = noise(self.rng, 60, 4)
        self.streaks = self.rng.standard_normal(4096)
        self.streaks = np.convolve(self.streaks, np.hanning(9) / 4.5, "same")

    def stamp(self, x: float, y: float, angle: float, half: tuple, shape) -> None:
        """Draws shape(across, along, ragged) -> height (mm), dust, cover; `half`: its half size (m)."""
        reach = int(np.hypot(*half) * 1.15 / TILE * SIZE) + 2
        cx, cy = int(x / TILE * SIZE), int(y / TILE * SIZE)
        rows, cols = np.arange(cy - reach, cy + reach), np.arange(cx - reach, cx + reach)
        dy, dx = np.meshgrid(rows - cy, cols - cx, indexing="ij")
        dx, dy = dx * TILE / SIZE, dy * TILE / SIZE
        across = dx * np.cos(angle) + dy * np.sin(angle)
        along = -dx * np.sin(angle) + dy * np.cos(angle)
        at = np.ix_(rows % SIZE, cols % SIZE)
        height, dust, cover = shape(across / half[0], along / half[1], self.ragged[at])
        # A new mark wipes out what was there.
        self.height[at] = self.height[at] * (1.0 - 0.75 * cover) + height
        self.dust[at] = self.dust[at] * (1.0 - 0.75 * cover) + dust
        age = self.rng.uniform(0.05, 0.95)
        self.age[at] = np.where(cover > 0.08, age, self.age[at])

    def slide(self) -> None:
        length, width = self.rng.uniform(0.14, 0.5), self.rng.uniform(0.045, 0.07)
        # How hard he stepped, how much the foot turned, and where it dug in
        hard, narrow, digs = self.rng.uniform(0.3, 1.0) ** 1.3, self.rng.uniform(0.0, 0.35), self.rng.uniform(0.1, 0.6)
        first, bow = self.rng.integers(3000), self.rng.uniform(-0.35, 0.35)
        # Players mostly slide along the baseline.
        angle = np.pi / 2 * self.rng.choice([-1, 1]) + self.rng.normal(0.0, 0.5)

        def shape(u, v, ragged):
            t = v * 0.5 + 0.5
            u = (u + bow * v * v * 0.6 + ragged * 0.09) / (1.0 - narrow * (1.0 - t))
            # The shoe's round toe pushes the end.
            t = t + 0.09 * u * u + ragged * 0.02
            inside = smooth(0.84, 0.5, np.abs(u)) * smooth(0.02, digs, t + ragged * 0.2) * smooth(0.93, 0.87, t)
            groove = self.streaks[(first + (u * 22 + 40)).astype(int) % 4096]
            sides = np.exp(-(((np.abs(u) - 0.82) / 0.14) ** 2)) * smooth(0.2, 0.8, t) * np.clip(0.6 + ragged * 1.5, 0, None) * smooth(0.99, 0.9, t)
            pile = np.exp(-(((t - 0.93) / 0.035) ** 2)) * smooth(1.0, 0.55, np.abs(u))
            heap = np.clip(sides * 0.7 + pile * 1.5, 0, None) * np.clip(1.0 + ragged * 1.2, 0, None)
            height = -inside * (2.2 + 0.9 * groove) + heap * 3.6
            dust = -inside * (0.55 + 0.25 * groove) + heap * 0.9
            return height * hard, dust * hard, np.clip(inside + heap, 0, 1) * hard

        self.stamp(*self.rng.uniform(0, TILE, 2), angle, (width, length), shape)

    def scuff(self) -> None:
        """A few thin, pale streaks side by side, where a sole only brushed the ground."""
        length, width = self.rng.uniform(0.06, 0.42), self.rng.uniform(0.012, 0.05)
        faint, bow = self.rng.uniform(0.35, 1.0), self.rng.uniform(-1.6, 1.6)
        first = self.rng.integers(3000)
        angle = np.pi / 2 + self.rng.normal(0.0, 0.42)

        def shape(u, v, ragged):
            u = u + bow * v * v * 0.5 + ragged * 0.25
            streaks = np.clip(self.streaks[(first + (u * 9 + 40)).astype(int) % 4096] + 0.35, 0, 1.3)
            inside = smooth(1.0, 0.35, np.abs(u)) * smooth(1.0, 0.2, np.abs(v + ragged * 0.3))
            inside = inside * streaks * np.clip(0.75 + ragged, 0, 1.4) * faint
            return inside * 0.8, inside * 1.3, np.clip(inside, 0, 1) * 0.5

        # The bow leads out of the streak's own width.
        self.stamp(*self.rng.uniform(0, TILE, 2), angle, (width * 1.8, length), shape)

    def shoe(self) -> None:
        faint, turn = self.rng.uniform(0.35, 1.0), self.rng.uniform(0, 2 * np.pi)

        def shape(u, v, ragged):
            width = 0.62 + 0.3 * smooth(-0.2, 0.45, v) - 0.17 * np.exp(-(((v + 0.12) / 0.22) ** 2))
            sole = np.maximum(np.abs(u) / width,
                              np.hypot(u / width, np.maximum(np.abs(v) - 0.62, 0) / 0.38))
            inside = smooth(1.0, 0.88, sole + ragged * 0.06) * faint
            tread = np.sin(v * 26 + np.abs((u * 1.5) % 1.0 - 0.5) * 11)
            inside = inside * smooth(-0.9, 0.3, ragged + 0.35)
            rim = np.exp(-(((sole - 1.04) / 0.06) ** 2)) * faint
            return (-inside * (0.9 + 0.8 * tread) + rim * 0.8, -inside * (0.1 + 0.22 * tread) + rim * 0.3,
                    np.clip(inside, 0, 1))

        self.stamp(*self.rng.uniform(0, TILE, 2), turn, (0.056, 0.15), shape)

    def ball(self) -> None:
        long = self.rng.uniform(0.032, 0.062)

        def shape(u, v, ragged):
            r = np.hypot(u, v) * 1.45 + ragged * 0.09
            dent = smooth(1.0, 0.7, r)
            rim = np.exp(-(((r - 1.12) / 0.12) ** 2)) * (0.45 + 0.55 * smooth(-0.5, 0.8, v))
            return -dent * 2.6 + rim * 2.2, -dent * 0.35 + rim * 0.9, np.clip(dent + rim, 0, 1)

        self.stamp(*self.rng.uniform(0, TILE, 2), self.rng.normal(0, 0.4), (0.03 * 1.45, long * 1.45), shape)

    def crumbs(self) -> None:
        """Loose crumbs of clay, more where the ground was broken up."""
        busy = np.abs(self.height)
        spread = np.fft.irfft2(np.fft.rfft2(busy) * np.exp(
            -(np.hypot(*np.meshgrid(np.fft.fftfreq(SIZE), np.fft.rfftfreq(SIZE), indexing="ij")) * 60) ** 2),
            s=(SIZE, SIZE))
        for waves, most, high in ((300, 0.004, 3.2), (420, 0.010, 2.4), (700, 0.02, 1.6)):
            x = noise(self.rng, waves, 1)
            limit = np.quantile(x, 1.0 - most)
            grain = smooth(0.0, 0.25, x - limit + 0.25 * np.clip(spread / 1.2, 0, 1) - 0.1)
            self.height += grain * high
            self.dust += grain * 0.35


def main() -> None:
    out = Path(sys.argv[1])
    ground = Ground(7)
    kinds = [ground.slide] * SLIDES + [ground.scuff] * SCUFFS + [ground.shoe] * PRINTS + [ground.ball] * BALLS
    for i in ground.rng.permutation(len(kinds)):
        kinds[i]()
    ground.crumbs()
    height = ground.height / 1000.0
    step = TILE / SIZE
    # Exaggerated twice: at a true scale the marks would hardly be seen from the stands.
    slope_x = (np.roll(height, -1, 1) - np.roll(height, 1, 1)) / (2 * step) * 2.0
    slope_y = (np.roll(height, -1, 0) - np.roll(height, 1, 0)) / (2 * step) * 2.0
    size = np.sqrt(1 + slope_x**2 + slope_y**2)
    normal = np.stack([-slope_x / size, slope_y / size, 1 / size], -1) * 0.5 + 0.5
    marks = np.stack([0.5 + height / DEPTH * 2.0, 0.5 + 0.5 * np.clip(ground.dust, -1, 1), ground.age], -1)
    for name, x in (("clay_marks.png", marks), ("clay_marks_normal.png", normal)):
        Image.fromarray((np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)).save(out / name, optimize=True)


if __name__ == "__main__":
    main()
