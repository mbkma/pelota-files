#!/usr/bin/env python3
"""Cuts the game's court and crowd sounds out of the recordings in sources/.

The recordings are from freesound.org, all under CC0; their file names are the numbers of their
pages (https://freesound.org/s/<number>/). Needs numpy and ffmpeg:

    python3 make_sounds.py <game>/assets/sounds/effects
"""

import subprocess
import sys
import wave
from pathlib import Path

import numpy as np

RATE = 44100
SOURCES = Path(__file__).parent / "sources"

# Times (s) of single hits in the recordings; a hit fades out within the length given with them.
BOUNCES = [("788264", 0.125, 0.18), ("788264", 0.645, 0.18), ("788264", 1.205, 0.18),
           ("394355", 2.37, 0.25), ("394355", 3.05, 0.25), ("394355", 3.55, 0.25),
           ("533410", 0.72, 0.2), ("533410", 4.56, 0.2), ("533410", 6.51, 0.2)]
NET_HITS = [("788265", 0.18, 0.4), ("788265", 0.65, 0.4), ("788265", 1.56, 0.4),
            ("788265", 2.01, 0.4), ("788265", 3.1, 0.4), ("788265", 3.54, 0.5)]
STEPS = [("505296", t, 0.2) for t in (3.2, 16.94, 17.28, 28.74, 29.08, 29.44, 43.1, 43.46)] + [
    ("170501", t, 0.16) for t in (0.98, 1.7, 2.43, 7.6, 8.35, 9.13, 9.5, 9.88)]
SQUEAKS = [("88502", 1.7, 0.35), ("88502", 3.4, 0.35), ("88502", 4.62, 0.4), ("88502", 7.0, 0.4),
           ("88502", 8.64, 0.35), ("88502", 9.22, 0.3), ("68247", 4.5, 0.35), ("68247", 9.65, 0.3),
           ("68247", 14.2, 0.45), ("68247", 16.23, 0.45)]
# Reactions of a group (start, end), made into those of a full stand: name, recordings, voices
# layered of each
CROWD = [
    ("gasp_01", [("763876", 0.9, 3.2)], 4),
    ("gasp_02", [("763876", 0.9, 3.2), ("635110", 0.0, 1.1)], 3),
    ("gasp_03", [("870651", 0.35, 2.7), ("763876", 0.95, 3.0)], 3),
    ("ooh_01", [("675056", 34.9, 38.6)], 4),
    ("ooh_02", [("675056", 45.2, 49.0)], 4),
    ("ooh_03", [("870651", 0.3, 2.8), ("675056", 34.9, 38.0)], 3),
    ("groan_01", [("763880", 0.7, 5.0), ("870631", 0.2, 3.0)], 4),
    ("groan_02", [("675056", 51.2, 55.0), ("870631", 0.2, 3.0)], 3),
    ("groan_03", [("763884", 2.6, 6.4), ("763880", 0.7, 4.5)], 3),
    ("shush_01", [("760256", 0.25, 1.45)], 2),
    ("shush_02", [("760256", 1.6, 4.1)], 2),
]


def load(name: str, start: float, length: float) -> np.ndarray:
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", str(start), "-t", str(length), "-i",
         str(SOURCES / f"{name}.ogg"), "-ac", "1", "-ar", str(RATE), "-f", "f32le", "-"],
        capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).astype(float)


def high_pass(x: np.ndarray, cutoff: float) -> np.ndarray:
    spectrum = np.fft.rfft(x, len(x) * 2)
    f = np.fft.rfftfreq(len(x) * 2, 1 / RATE)
    return np.fft.irfft(spectrum * (f**2 / (f**2 + cutoff**2)))[: len(x)]


def cut_hit(name: str, start: float, length: float, cutoff: float) -> np.ndarray:
    """A single hit, from right before it rises until it has died away."""
    x = high_pass(load(name, max(start - 0.03, 0.0), length + 0.1), cutoff)
    loud = np.abs(x) > 0.12 * np.abs(x[: int(0.16 * RATE)]).max()
    first = max(int(np.argmax(loud)) - int(0.002 * RATE), 0)
    x = x[first : first + int(length * RATE)].copy()
    rise = int(0.0015 * RATE)
    x[:rise] *= np.linspace(0, 1, rise)
    fade = len(x) // 2
    x[-fade:] *= np.cos(np.linspace(0, np.pi / 2, fade)) ** 2
    return x


def resample(x: np.ndarray, rate: float) -> np.ndarray:
    return np.interp(np.arange(0, len(x) - 1, rate), np.arange(len(x)), x)


def stand(parts: list, voices: int, rng: np.random.Generator) -> np.ndarray:
    """Many groups reacting a moment apart, all around, with the echo of the stadium (stereo)."""
    longest = max(end - start for _, start, end in parts)
    out = np.zeros((2, int((longest + 2.2) * RATE)))
    for name, start, end in parts:
        x = high_pass(load(name, start, end - start), 120.0)
        x /= np.sqrt((x**2).mean()) + 1e-9
        rise, fall = int(0.03 * RATE), int(0.5 * RATE)
        x[:rise] *= np.linspace(0, 1, rise)
        x[-fall:] *= np.linspace(1, 0, fall) ** 1.5
        for voice in range(voices):
            y = resample(x, rng.uniform(0.93, 1.07))
            at = int((0.0 if voice == 0 else rng.uniform(0.02, 0.22)) * RATE)
            pan = rng.uniform(0.1, 0.9)
            for side, gain in enumerate((np.cos(pan * np.pi / 2), np.sin(pan * np.pi / 2))):
                late = at + int(rng.uniform(0, 0.012) * RATE)
                n = min(len(y), out.shape[1] - late)
                out[side, late : late + n] += gain * y[:n]
    t = np.arange(int(1.6 * RATE)) / RATE
    for side in range(2):
        echo = rng.standard_normal(len(t)) * np.exp(-t / 0.35) * (1 - np.exp(-t / 0.03))
        echo /= np.sqrt((echo**2).sum())
        n = out.shape[1] + len(echo)
        wet = np.fft.irfft(np.fft.rfft(out[side], n) * np.fft.rfft(echo, n), n)[: out.shape[1]]
        out[side] = 0.8 * out[side] + 0.45 * wet
    end = int(0.4 * RATE)
    out[:, -end:] *= np.linspace(1, 0, end)
    return out


def save(path: Path, x: np.ndarray, peak_db: float) -> None:
    x = x * 10 ** (peak_db / 20) / np.abs(x).max()
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1 if x.ndim == 1 else 2)
        f.setsampwidth(2)
        f.setframerate(RATE)
        f.writeframes((x.T * 32767).astype("<i2").tobytes())


def main() -> None:
    out = Path(sys.argv[1])
    for folder, name, hits, cutoff in [
        ("ball", "bounce", BOUNCES, 150.0),
        ("ball", "net", NET_HITS, 120.0),
        ("steps", "step", STEPS, 90.0),
        ("steps", "squeak", SQUEAKS, 700.0),
    ]:
        for i, (source, start, length) in enumerate(hits, 1):
            save(out / folder / f"{name}_{i:02}.wav", cut_hit(source, start, length, cutoff), -3.0)
    # The tape of the net: the start of a hit into it, without its rattle
    for i, (source, start, _) in enumerate(NET_HITS[:3], 1):
        save(out / "ball" / f"net_cord_{i:02}.wav", cut_hit(source, start, 0.14, 500.0), -3.0)
    rng = np.random.default_rng(7)
    for name, parts, voices in CROWD:
        save(out / "crowd" / f"{name}.wav", stand(parts, voices, rng), -3.0)


if __name__ == "__main__":
    main()
