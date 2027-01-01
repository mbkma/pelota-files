"""The grunts of the players: recordings of anonymous men (see SOURCES.md), fitted to how a player is
known to sound. They are not, and must not be made from, recordings of the players themselves."""

import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from dsp import RATE, add, equalize, fade, high_pass, leveled, load, write

# Single grunts (recording, start, length) of one man each
VOICES = {
    "shout": [("502053", t, 0.30) for t in (0.05, 0.99, 2.09, 5.99, 7.15)],
    "breathy": [("718967", t, 0.30) for t in (0.06, 2.70, 3.68, 5.66, 14.64, 18.39)],
    "gruff": [("643670", t, 0.45) for t in (1.16, 2.12, 3.18, 7.84, 10.47)],
    "heavy": [("144907", t, 0.45) for t in (1.12, 3.64, 5.08, 6.48, 8.24, 10.72)],
    "big": [("770124", t, 0.38) for t in (0.01, 1.04, 2.04, 3.06, 3.97, 6.01)],
    "attack": [("474651", t, 0.50) for t in (0.18, 1.33, 2.42, 3.50, 4.65)],
    "exhale": [("419779", 0.76, 0.66), ("419779", 3.52, 0.7), ("558544", 1.98, 0.5)],
}


@dataclass(frozen=True)
class Grunt:
    """How a voice grunts. Lower than about 0.85 of its pitch a man sounds like an animal."""

    voice: str
    pitch: float = 1.0
    # How much longer he holds it, and the longest (s) it gets
    longer: float = 1.0
    longest: float = 0.45
    # A short grunt before it, this much (s) earlier; 0 for none
    before: float = 0.0
    # How loud (dB) the breath is that he lets out after it; 0 for none
    breath: float = 0.0


GRUNTS = {
    # Players with a grunt everyone knows
    "alcaraz": Grunt("heavy", 1.1, 1.5, 0.62, before=0.17),
    "djokovic": Grunt("gruff", 0.9, 1.35, 0.55, breath=-7.0),
    "nadal": Grunt("heavy", 1.0, 1.55, 0.70),
    "rublev": Grunt("gruff", 1.06, 1.2, 0.45),
    "sinner": Grunt("breathy", 1.0, 1.4, 0.40),
    "zverev": Grunt("attack", 0.85, 1.0, 0.40),
    "wawrinka": Grunt("heavy", 0.85, 1.3, 0.55, breath=-10.0),
    "shelton": Grunt("big", 1.0, 1.4, 0.50),
    "musetti": Grunt("attack", 1.1, 1.3, 0.60, breath=-6.0),
    "tsitsipas": Grunt("attack", 0.95, 1.1, 0.50, breath=-12.0),
    "fils": Grunt("shout", 1.0, 1.4, 0.45),
    "davidovich-fokina": Grunt("shout", 1.1, 1.4, 0.50, before=0.15),
    # Kinds of grunts the others share, each at a pitch of their own (see PlayerGrunt)
    "short_attack": Grunt("attack", 1.12, 0.8, 0.34),
    "short_shout": Grunt("shout", 1.0, 1.0, 0.32),
    "short_breath": Grunt("breathy", 1.06, 1.1, 0.32),
    "short_gruff": Grunt("gruff", 0.9, 0.9, 0.36),
    "short_heavy": Grunt("heavy", 1.06, 0.9, 0.36),
    "short_big": Grunt("big", 1.12, 1.0, 0.36),
    "held_gruff": Grunt("gruff", 0.98, 1.3, 0.55),
    "held_heavy": Grunt("heavy", 1.0, 1.35, 0.58),
    "held_attack": Grunt("attack", 1.0, 1.1, 0.55),
    "breath_gruff": Grunt("gruff", 1.0, 1.0, 0.35, breath=-5.0),
    "breath_heavy": Grunt("heavy", 1.1, 1.0, 0.35, breath=-5.0),
    "exhale": Grunt("exhale", 1.0, 0.7, 0.45),
}


def sung(x: np.ndarray, pitch: float, longer: float) -> np.ndarray:
    """`x` at `pitch` times its pitch and `longer` times as long, in the same voice."""
    name = f"rubberband=pitch={pitch:.4f}:tempo={1 / longer:.4f}:formant=preserved"
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "f32le", "-ar", str(RATE), "-ac", "1", "-i", "-",
         "-af", name, "-f", "f32le", "-"],
        input=np.pad(x, (0, RATE // 5)).astype(np.float32).tobytes(), capture_output=True,
        check=True).stdout
    return np.frombuffer(raw, np.float32).astype(float)


def voiced(clip: tuple, pitch: float, longer: float, longest: float) -> np.ndarray:
    source, start, length = clip
    x = fade(high_pass(load(source, max(start - 0.01, 0.0), start + length), 90.0), 0.004, 0.08)
    x = sung(x, pitch, longer)
    loud = np.flatnonzero(np.abs(x) > 0.05 * np.abs(x).max())
    x = x[max(loud[0] - 200, 0) : loud[-1]][: int(longest * RATE)]
    return fade(x / np.abs(x).max(), 0.006, 0.4 * len(x) / RATE)


def grunts(out: Path, rng: np.random.Generator) -> None:
    for name, grunt in GRUNTS.items():
        clips = VOICES[grunt.voice]
        for i, clip in enumerate(clips):
            x = voiced(clip, grunt.pitch, grunt.longer, grunt.longest)
            y = np.zeros(int(grunt.before * RATE) + len(x) + int(0.45 * RATE) * (grunt.breath < 0))
            if grunt.before:
                other = clips[(i + 1) % len(clips)]
                add(y, voiced(other, grunt.pitch * 0.94, 0.7, grunt.before), 0.0, -5.0)
            add(y, x, grunt.before)
            if grunt.breath:
                breaths = VOICES["exhale"][:2]
                breath = voiced(breaths[i % 2], 1.0, 0.8, 0.5)
                add(y, fade(breath, 0.06, 0.3), 0.65 * len(x) / RATE, grunt.breath)
            # On the court, not at the microphone: no boom, and less of the throat's rattle
            y = equalize(y, {90: -8, 200: -2, 500: 0, 1500: 2, 3500: 1, 7000: -5, 14000: -14})
            write(out / f"{name}_{i + 1:02}.ogg", leveled(fade(y, 0.0, 0.05), -18.0, 0.1))


PARTS = {"grunts": (grunts, 14)}
