#!/usr/bin/env python3
"""Makes the sounds of clay and grass from the game's hard court sounds.

A clay court swallows the crack of a bounce and grates under a shoe; grass is duller still. The
bounces and steps are the hard court's with the high frequencies taken off, the grit and the slides
are shaped noise. Needs numpy:

    python3 make_surface_sounds.py <game>/assets/sounds/effects
"""

import sys
import wave
from pathlib import Path

import numpy as np

# Cutoff (Hz) and volume of the bounces and steps, and volume of the grit under a step
SURFACES = {
    "clay": {"bounce": (1500.0, 0.85), "step": (1200.0, 0.55), "grit": (1500.0, 6500.0, 0.10)},
    "grass": {"bounce": (700.0, 0.75), "step": (600.0, 0.5), "grit": (700.0, 3000.0, 0.05)},
}
SLIDES = {"clay": (900.0, 5000.0, 0.3), "grass": (500.0, 2600.0, 0.16)}
SLIDE_COUNT = 5


def read(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path)) as sound:
        rate, channels = sound.getframerate(), sound.getnchannels()
        assert sound.getsampwidth() == 2, f"{path} is not 16 bit"
        samples = np.frombuffer(sound.readframes(sound.getnframes()), np.int16)
    return samples.reshape(-1, channels).mean(axis=1) / 32768.0, rate


def write(path: Path, x: np.ndarray, rate: int) -> None:
    with wave.open(str(path), "wb") as sound:
        sound.setnchannels(1)
        sound.setsampwidth(2)
        sound.setframerate(rate)
        sound.writeframes((np.clip(x, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes())


def band(x: np.ndarray, rate: int, low: float, high: float) -> np.ndarray:
    f = np.fft.rfftfreq(len(x) * 2, 1 / rate)
    gain = 1.0 / (1.0 + (f / high) ** 4)
    if low > 0.0:
        gain *= f**4 / (f**4 + low**4)
    return np.fft.irfft(np.fft.rfft(x, len(x) * 2) * gain)[: len(x)]


def grains(length: int, rate: int, random: np.random.Generator) -> np.ndarray:
    """Noise that crackles like grains rolling under a sole."""
    crackle = np.interp(np.arange(length), np.arange(0, length + 200, 200),
                        random.random(length // 200 + 2) ** 2)
    return random.standard_normal(length) * (0.3 + crackle)


def main() -> None:
    effects = Path(sys.argv[1])
    out = effects / "surfaces"
    out.mkdir(exist_ok=True)
    random = np.random.default_rng(5)
    for surface, sounds in SURFACES.items():
        for kind, folder in (("bounce", "ball"), ("step", "steps")):
            cutoff, volume = sounds[kind]
            for path in sorted((effects / folder).glob(f"{kind}_[0-9]*.wav")):
                x, rate = read(path)
                peak = np.abs(x).max()
                y = band(x, rate, 0.0, cutoff)
                y *= volume * peak / np.abs(y).max()
                if kind == "step":
                    low, high, grit = sounds["grit"]
                    noise = band(grains(len(y), rate, random), rate, low, high)
                    fade = np.exp(-np.arange(len(y)) / rate / 0.05)
                    y += noise / np.abs(noise).max() * fade * grit * peak * 4.0
                write(out / f"{surface}_{path.name}", y, rate)
        low, high, volume = SLIDES[surface]
        for i in range(SLIDE_COUNT):
            rate = 44100
            seconds = random.uniform(0.35, 0.6)
            t = np.arange(int(rate * seconds)) / seconds / rate
            y = band(grains(len(t), rate, random), rate, low, high)
            y *= np.minimum(t / 0.12, 1.0) * (1.0 - t) ** 1.3
            write(out / f"{surface}_slide_{i + 1:02d}.wav", y / np.abs(y).max() * volume, rate)


if __name__ == "__main__":
    main()
