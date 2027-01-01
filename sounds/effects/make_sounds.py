#!/usr/bin/env python3
"""Makes all sounds of the court and the crowd from the recordings in sources/ (see SOURCES.md).

Needs numpy and ffmpeg. The parts are made two at a time, in about a minute; name some to make only
those (e.g. strokes beds):

    python3 make_sounds.py <game>/assets/sounds/effects [part...]
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import court
import crowd
import grunts

FOLDERS = {"strokes": "strokes", "balls": "ball", "steps": "steps", "grunts": "grunts",
           "surroundings": "surroundings"}
PARTS = {part.__name__: (part, seed) for part, seed in (court.PARTS | crowd.PARTS).items()} | grunts.PARTS


def make(name: str, effects: Path) -> str:
    part, seed = PARTS[name]
    part(effects / FOLDERS.get(name, "crowd"), np.random.default_rng(seed))
    return name


def main() -> None:
    effects = Path(sys.argv[1])
    names = sys.argv[2:] or list(PARTS)
    with ProcessPoolExecutor(2) as pool:
        for name in pool.map(make, names, [effects] * len(names)):
            print("made", name, flush=True)


if __name__ == "__main__":
    main()
