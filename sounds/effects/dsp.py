"""What the sound scripts share: reading the recordings, filters, echo, loudness and writing."""

import os
import subprocess
from pathlib import Path

import numpy as np

RATE = 48000
SOURCES = Path(os.environ.get("SOUND_SOURCES", Path(__file__).parent / "sources"))


def load(name: str, start: float = 0.0, end: float = 0.0, channels: int = 1) -> np.ndarray:
    """Recording `name` from `start` to `end` (s; 0: to its end), as (samples,) or (2, samples)."""
    cut = ["-ss", str(start)] + (["-t", str(end - start)] if end else [])
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", *cut, "-i", str(SOURCES / f"{name}.ogg"), "-ac", str(channels),
         "-ar", str(RATE), "-f", "f32le", "-"], capture_output=True, check=True).stdout
    x = np.frombuffer(raw, np.float32).astype(float)
    return x if channels == 1 else x.reshape(-1, channels).T


def db(value: float) -> float:
    return 10.0 ** (value / 20.0)


def fast_size(n: int) -> int:
    """The next size from `n` on with a fast Fourier transform."""
    unit = 2 ** max(int(np.log2(max(n, 16))) - 3, 1)
    return -(-n // unit) * unit


def equalize(x: np.ndarray, curve: dict) -> np.ndarray:
    """Changes the tone: `curve` has the gain (dB) at some frequencies (Hz)."""
    n = fast_size(x.shape[-1] + RATE // 10)
    f = np.maximum(np.fft.rfftfreq(n, 1 / RATE), 1.0)
    points = sorted(curve)
    gain = db(np.interp(np.log(f), np.log(points), [curve[p] for p in points]))
    return np.fft.irfft(np.fft.rfft(x, n) * gain, n)[..., : x.shape[-1]]


def high_pass(x: np.ndarray, cutoff: float, order: int = 4) -> np.ndarray:
    n = fast_size(x.shape[-1] + RATE // 10)
    f = np.fft.rfftfreq(n, 1 / RATE)
    gain = f**order / (f**order + cutoff**order)
    return np.fft.irfft(np.fft.rfft(x, n) * gain, n)[..., : x.shape[-1]]


def low_pass(x: np.ndarray, cutoff: float, order: int = 4) -> np.ndarray:
    n = fast_size(x.shape[-1] + RATE // 10)
    f = np.fft.rfftfreq(n, 1 / RATE)
    return np.fft.irfft(np.fft.rfft(x, n) / (1 + (f / cutoff) ** order), n)[..., : x.shape[-1]]


def resample(x: np.ndarray, speed: float) -> np.ndarray:
    """Plays `x` faster (and higher) by `speed`."""
    at = np.arange(0, x.shape[-1] - 1, speed)
    if x.ndim == 1:
        return np.interp(at, np.arange(x.shape[-1]), x)
    return np.stack([np.interp(at, np.arange(x.shape[-1]), side) for side in x])


def fade(x: np.ndarray, rise: float, fall: float) -> np.ndarray:
    """Fades in over `rise` and out over `fall` seconds, as smoothly as a cosine."""
    y = x.copy()
    a, b = min(int(rise * RATE), y.shape[-1]), min(int(fall * RATE), y.shape[-1])
    if a:
        y[..., :a] *= np.sin(np.linspace(0, np.pi / 2, a)) ** 2
    if b:
        y[..., -b:] *= np.cos(np.linspace(0, np.pi / 2, b)) ** 2
    return y


def add(onto: np.ndarray, x: np.ndarray, at: float, gain_db: float = 0.0) -> None:
    """Mixes `x` into `onto` from second `at` on, as far as it fits."""
    start = int(at * RATE)
    n = min(x.shape[-1], onto.shape[-1] - start)
    if n > 0:
        onto[..., start : start + n] += x[..., :n] * db(gain_db)


def echo(x: np.ndarray, seconds: float, share: float, rng: np.random.Generator,
         delay: float = 0.03, bright: float = 4000.0) -> np.ndarray:
    """Stereo `x` with the diffuse echo of the stands: `seconds` until it is 60 dB down."""
    t = np.arange(int(seconds * RATE)) / RATE
    out = np.empty_like(x)
    for side in range(2):
        tail = rng.standard_normal(len(t)) * np.exp(-6.9 * t / seconds) * (1 - np.exp(-t / 0.02))
        tail = high_pass(low_pass(tail, bright, 2), 150.0, 2)
        tail /= np.sqrt((tail**2).sum())
        n = fast_size(x.shape[-1] + len(t))
        wet = np.fft.irfft(np.fft.rfft(x[side], n) * np.fft.rfft(tail, n), n)[: x.shape[-1]]
        late = int(delay * RATE)
        out[side] = x[side] * (1 - 0.4 * share)
        out[side, late:] += share * wet[: x.shape[-1] - late]
    return out


def loudness(x: np.ndarray, window: float = 0.4) -> float:
    """How loud (dB, weighted like the ear hears it) the loudest `window` seconds of `x` are."""
    y = equalize(np.atleast_2d(x), {20: -30, 60: -10, 120: -3, 300: 0, 1000: 0, 2500: 4, 12000: 4})
    power = (y**2).mean(axis=0)
    n = min(int(window * RATE), len(power))
    sums = np.cumsum(np.r_[0.0, power])
    return 10 * np.log10((sums[n:] - sums[:-n]).max() / n + 1e-12)


def limit(x: np.ndarray, ceiling_db: float = -1.0) -> np.ndarray:
    """Rounds off peaks above the ceiling: nothing below 70 % of it is changed."""
    top = db(ceiling_db)
    knee = 0.7 * top
    size = np.abs(x)
    over = size > knee
    y = x.copy()
    y[over] = np.sign(x[over]) * (knee + (top - knee) * np.tanh((size[over] - knee) / (top - knee)))
    return y


def leveled(x: np.ndarray, loud_db: float, window: float = 0.4) -> np.ndarray:
    return limit(x * db(loud_db - loudness(x, window)))


def write(path: Path, x: np.ndarray) -> None:
    """Short sounds as .wav, long ones as .ogg."""
    path.parent.mkdir(parents=True, exist_ok=True)
    channels = 1 if x.ndim == 1 else 2
    codec = (["-c:a", "libvorbis", "-q:a", "6"] if path.suffix == ".ogg" else ["-c:a", "pcm_s16le"])
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(RATE), "-ac", str(channels),
         "-i", "-", "-map_metadata", "-1", "-fflags", "+bitexact", "-flags:a", "+bitexact", *codec,
         str(path)], input=x.T.astype(np.float32).tobytes(), check=True)
