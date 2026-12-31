#!/usr/bin/env python3
"""Cuts the sounds of the menus out of the recordings in sources/.

The recordings are clicks of buttons and switches from Kenney's UI SFX Set (https://kenney.nl,
CC0). They start late and are very unevenly loud: each sound is cut to where it starts, so that it
is heard at once, and brought to its own level, as sounds of a theme have no volume. Needs numpy:

    python3 make_ui_sounds.py <game>/assets/sounds/effects/ui
"""

import sys
import wave
from pathlib import Path

import numpy as np

RATE = 44100
SOURCES = Path(__file__).parent / "sources"

# Sound: recording, start and length (s) in it, how much faster it is played, and its level (dB)
# as the loudest 10 ms
SOUNDS = {
    "focus": ("click1", 0.012, 0.06, 1.15, -25.0),
    "hover": ("mouserelease1", 0.018, 0.04, 1.0, -33.0),
    "press": ("click3", 0.022, 0.064, 1.0, -17.0),
    "tab": ("switch3", 0.049, 0.12, 1.1, -21.0),
    "refuse": ("click1", 0.012, 0.075, 0.6, -20.0),
    "slide": ("mouseclick1", 0.008, 0.04, 1.0, -29.0),
}
FADE_IN = 0.001
MAX_PEAK = 0.45


def read(name: str) -> np.ndarray:
    with wave.open(str(SOURCES / f"{name}.wav")) as file:
        data = np.frombuffer(file.readframes(file.getnframes()), np.int16)
        return data.reshape(-1, file.getnchannels()).mean(axis=1) / 32768.0


def make(name: str, start: float, length: float, speed: float, level: float) -> np.ndarray:
    sound = read(name)[int(start * RATE):int((start + length) * RATE)]
    sound = np.interp(np.arange(0, len(sound) - 1, speed), np.arange(len(sound)), sound)
    fade_in = int(FADE_IN * RATE)
    sound[:fade_in] *= np.linspace(0.0, 1.0, fade_in)
    fade_out = len(sound) // 2
    sound[-fade_out:] *= np.cos(np.linspace(0.0, np.pi / 2.0, fade_out)) ** 2
    window = np.ones(RATE // 100) / (RATE // 100)
    loudest = np.sqrt(np.convolve(sound ** 2, window).max())
    sound = sound * 10.0 ** (level / 20.0) / loudest
    return sound * min(1.0, MAX_PEAK / np.abs(sound).max())


def main() -> None:
    target = Path(sys.argv[1])
    for sound_name, settings in SOUNDS.items():
        samples = (make(*settings) * 32767.0).astype(np.int16)
        with wave.open(str(target / f"{sound_name}.wav"), "wb") as file:
            file.setnchannels(1)
            file.setsampwidth(2)
            file.setframerate(RATE)
            file.writeframes(samples.tobytes())


if __name__ == "__main__":
    main()
