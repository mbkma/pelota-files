"""The sounds of the court: strokes, swings, bounces, net, walls and shoes."""

from pathlib import Path

import numpy as np

from dsp import (RATE, add, db, equalize, fade, high_pass, leveled, limit, load, low_pass, resample,
                 write)

# Times (s) of single hits in the recordings (https://freesound.org/s/<number>/)
DRIVES = [("662256", t) for t in (0.106, 0.773, 2.677)] + [
    ("662263", t) for t in (0.685, 1.345, 1.986, 2.790, 3.392)] + [
    ("662268", t) for t in (0.165, 3.282)] + [
    ("699239", t) for t in (66.22, 76.36, 111.28, 119.87)]
SERVES = [("662266", t) for t in (0.108, 1.071, 5.749, 7.677, 10.923, 14.038)] + [
    ("662265", t) for t in (0.914, 2.609, 3.659)] + [
    ("662264", t) for t in (5.994, 8.482, 11.666, 14.299)]
SLICES = [("662269", t) for t in (0.240, 1.594, 2.697, 4.042)] + [
    ("662270", t) for t in (1.973, 2.715, 3.803, 4.526, 5.262)] + [("662268", 3.971)]
PUNCHES = [("662268", t) for t in (0.165, 1.399, 2.465, 3.282, 5.014)] + [
    ("662269", 6.369), ("662270", 0.183)]
TOUCHES = [("662257", t) for t in (26.46, 7.67, 9.89, 16.61, 23.54, 8.23, 17.73, 22.48)]
SWINGS = [("662267", t) for t in (0.15, 1.97, 7.25, 9.12, 10.96, 12.72, 14.49)]
FENCE = [("662261", t) for t in (0.28, 6.50, 10.51, 14.41, 18.50)] + [
    ("662262", t) for t in (5.50, 7.87, 15.57)]
GRASS_BOUNCES = [("662258", t) for t in (36.07, 7.34, 27.30, 6.67, 23.73, 11.97, 16.75, 8.87, 2.08,
                                        10.41, 29.37, 5.01)]
HARD_BOUNCES = [("788264", 0.155), ("788264", 0.675), ("788264", 1.235), ("394355", 2.40),
                ("394355", 3.08), ("394355", 3.58), ("533410", 0.75), ("533410", 4.59),
                ("533410", 6.54)]
NET_HITS = [("788265", t) for t in (0.21, 0.68, 1.59, 2.04, 3.13, 3.57)]
HARD_STEPS = [("505296", t) for t in (3.23, 16.97, 17.31, 28.77, 29.11, 29.47, 43.13, 43.49)] + [
    ("708443", t) for t in (21.38, 34.47, 36.0)]
# Start, length and speed: a shoe of tennis squeaks lower than one on a basketball court
SQUEAKS = [("708443", 27.27, 0.34, 0.62), ("708443", 34.91, 0.32, 0.62),
           ("708443", 33.85, 0.17, 0.62), ("708443", 29.75, 0.17, 0.62),
           ("708443", 15.56, 0.17, 0.62), ("68247", 4.5, 0.35, 1.0), ("68247", 16.23, 0.45, 1.0),
           ("68247", 14.2, 0.45, 1.0), ("88502", 4.62, 0.4, 1.0), ("88502", 1.7, 0.35, 1.0)]
# Shoes on dry dirt: single scuffs (start, end), and steps that come down in it. A slide is a scuff
# played slower, as of a heavier foot; scuffs put together sound like paper.
CLAY_SCUFFS = [("319204", 0.38, 0.66), ("319204", 3.92, 4.26), ("319204", 7.28, 7.58),
               ("319204", 9.28, 9.62), ("319204", 11.74, 12.04), ("319205", 0.25, 0.55),
               ("319205", 1.72, 2.00), ("319205", 3.96, 4.24), ("319205", 11.60, 11.84),
               ("319210", 4.62, 5.00)]
CLAY_STEPS = [("319204", t) for t in (0.85, 2.89, 3.31, 5.79, 7.78, 9.93, 12.43, 13.55)] + [
    ("319205", t) for t in (0.87, 8.20, 11.93)] + [
    ("319210", t) for t in (0.82, 5.33, 9.87)]
GRASS_STEPS = (4.61, 11.54, 24.09, 14.59, 27.04, 20.99, 5.61, 15.71, 6.52, 9.65, 1.13, 25.79)
GRASS_SLIDES = [("411148", 1.45), ("411148", 1.20), ("781080", 1.22), ("781080", 1.47)]

# Tone (gain in dB by frequency) a stroke gets: a hard hit cracks, a soft one is all strings
SOFT = {60: -2, 250: 1, 900: 0, 2500: 2, 6000: 2, 14000: -4}
FIRM = {60: 0, 250: 1, 900: 1, 2000: 5, 4000: 7, 8000: 6, 14000: 0}
HARD = {60: 2, 150: 2, 400: 1, 900: 2, 2000: 6, 4000: 8, 8000: 6, 14000: 0}
CRACK = {60: 4, 150: 4, 400: 1, 900: 3, 2000: 7, 4000: 9, 8000: 7, 14000: 1}
BRUSHED = {60: -3, 250: 0, 900: 0, 2000: 2, 4500: 5, 9000: 5, 14000: 0}
PUNCHED = {60: -2, 250: 0, 700: 3, 1400: 5, 3000: 5, 7000: 3, 14000: -3}
# The fullest hits of the recordings. Others were recorded from farther away or with less of the
# strings' low thump: they get it from these, or they sound thin.
FULL_HITS = [("662268", 0.165), ("662268", 3.282), ("662263", 1.345)]
BODY = (90.0, 330.0)


def hit(name: str, at: float, length: float, cutoff: float = 70.0, before: float = 0.002,
        search: float = 0.05) -> np.ndarray:
    """A single hit near second `at`: from `before` it until it has died away."""
    start = max(at - search - 0.02, 0.0)
    x = high_pass(load(name, start, at + search + length + 0.1), cutoff)
    near = np.abs(x[: int((at - start + search) * RATE)])
    first = int(np.argmax(near > 0.2 * near.max()))
    first = max(first - int(before * RATE), 0)
    return fade(x[first : first + int(length * RATE)], min(before, 0.0015), length * 0.5)


def drive(x: np.ndarray, amount: float) -> np.ndarray:
    """Squeezes the peak of a hit, so that it is heard as strong as it was."""
    x = x / np.abs(x).max()
    return np.tanh(x * amount) / np.tanh(amount)


def damped(x: np.ndarray, seconds: float, after: float = 0.0) -> np.ndarray:
    """Dies away within about `seconds`, from second `after` on."""
    return x * np.exp(-np.maximum(np.arange(len(x)) / RATE - after, 0.0) / seconds)


def share_db(x: np.ndarray, band: tuple) -> float:
    """How much (dB) of the energy of `x` lies in `band` (Hz)."""
    power = np.abs(np.fft.rfft(x)) ** 2
    f = np.fft.rfftfreq(len(x), 1 / RATE)
    return 10 * np.log10(power[(f >= band[0]) & (f < band[1])].sum() / power.sum() + 1e-9)


def with_body(x: np.ndarray, body: np.ndarray, target: float) -> np.ndarray:
    """`x` with as much of the low `body` of another hit as it takes for BODY to have the share
    `target` (dB) of its energy; a hit that is full enough stays as it is."""
    n = min(len(x), len(body))
    gains = np.r_[0.0, db(np.arange(-30.0, 12.0, 0.5))] * np.abs(x).max() / np.abs(body).max()
    for gain in gains:
        y = x.copy()
        y[:n] += body[:n] * gain
        if share_db(y, BODY) >= target:
            break
    return y


def strokes(out: Path, rng: np.random.Generator) -> None:
    bodies = []
    for source, at in FULL_HITS:
        x = low_pass(high_pass(hit(source, at, 0.3, 60.0), 80.0), 360.0)
        # It rings on a little longer than the hit, like the strings and the frame do
        bodies.append(damped(x / np.abs(x).max(), 0.05, 0.03))
    for name, hits, tone, amount, loud, length, after, full in [
        ("drive_soft", DRIVES, SOFT, 1.4, -16.5, 0.30, 0.04, -3.6),
        ("drive_firm", DRIVES, FIRM, 1.6, -14.0, 0.34, 0.04, -3.6),
        ("drive_hard", DRIVES, HARD, 1.6, -12.0, 0.38, 0.04, -3.4),
        ("serve", SERVES, CRACK, 1.5, -11.0, 0.42, 0.05, -5.0),
        ("slice", SLICES, BRUSHED, 1.4, -16.5, 0.28, 0.08, -5.5),
    ]:
        for i, (source, at) in enumerate(hits, 1):
            # Only the hit: what is heard after it is the next step of the player
            x = equalize(damped(hit(source, at, length), after + 0.01, after), tone)
            x = drive(with_body(x, bodies[i % len(bodies)], full), amount)
            if name == "slice":
                # The strings brush under the ball for longer than they push it
                brush = high_pass(rng.standard_normal(int(0.07 * RATE)), 2500.0)
                brush = low_pass(brush, 7500.0) * np.hanning(len(brush))
                add(x, brush / np.abs(brush).max(), 0.0, -23.0)
            write(out / f"{name}_{i:02}.wav", leveled(x, loud, 0.05))
    for i, (source, at) in enumerate(PUNCHES, 1):
        x = drive(equalize(damped(hit(source, at, 0.2), 0.05), PUNCHED), 2.0)
        write(out / f"volley_{i:02}.wav", leveled(x, -14.0, 0.05))
    for i, (source, at) in enumerate(TOUCHES, 1):
        x = equalize(hit(source, at, 0.16, 120.0), {100: -3, 300: 0, 900: 3, 3000: 4, 9000: -4})
        write(out / f"touch_{i:02}.wav", leveled(x, -21.0, 0.05))
    # A ball off the frame: the hollow knock of the hoop, hardly any strings
    for i, (source, at) in enumerate(PUNCHES[:5], 1):
        x = damped(hit(source, at, 0.16), 0.022)
        t = np.arange(len(x)) / RATE
        ring = sum(np.sin(2 * np.pi * f * (1 + 0.02 * i) * t) * np.exp(-t / d) * g
                   for f, d, g in ((610, 0.018, 1.0), (1480, 0.012, 0.8), (2950, 0.008, 0.5)))
        x = equalize(x, {60: -10, 250: -8, 900: 0, 2500: 8, 6000: 5}) / np.abs(x).max()
        y = drive(x + 0.35 * ring * (1 - np.exp(-t / 0.0006)), 1.6)
        write(out / f"frame_{i:02}.wav", leveled(y, -15.0, 0.05))
    # The swing through the air, loudest 0.2 s into the sound
    for i, (source, at) in enumerate(SWINGS, 1):
        x = high_pass(load(source, max(at - 0.3, 0.0), at + 0.6), 350.0)
        level = np.convolve(np.abs(x), np.ones(960) / 960, "same")
        peak = int(level.argmax())
        y = np.zeros(int(0.4 * RATE))
        from_, to = max(peak - int(0.2 * RATE), 0), peak + int(0.2 * RATE)
        part = x[from_:to]
        y[int(0.2 * RATE) - (peak - from_) :][: len(part)] = part
        y = equalize(y, {300: -6, 700: 0, 2500: 4, 8000: 3})
        write(out / f"swing_{i:02}.wav", leveled(fade(y, 0.1, 0.12), -24.0, 0.05))


def balls(out: Path, rng: np.random.Generator) -> None:
    for i, (source, at) in enumerate(HARD_BOUNCES, 1):
        x = equalize(hit(source, at, 0.2, 90.0), {80: 2, 250: 0, 1000: 1, 3000: 5, 8000: 6})
        write(out / f"hard_bounce_{i:02}.wav", leveled(drive(x, 1.6), -17.0, 0.05))
    for i, (source, at) in enumerate(GRASS_BOUNCES, 1):
        x = hit(source, at, 0.17, 60.0)
        turf = equalize(x, {60: 4, 200: 2, 700: 0, 2000: -3, 5000: -6})
        write(out / f"grass_bounce_{i:02}.wav", leveled(turf, -20.0, 0.05))
        # Clay is harder than turf, and the ball throws up grains of it
        clay = drive(equalize(resample(x, 1.18), {60: 3, 250: 2, 900: 2, 2500: 2, 6000: 0}), 1.3)
        grit = scrape("630008", 0.22 + 0.02 * i, 0.13 + 0.02 * i + 0.22, 1800.0)
        grit = damped(grit[: int(0.14 * RATE)], 0.035)
        add(clay, grit / np.abs(grit).max(), 0.002, -15.0)
        write(out / f"clay_bounce_{i:02}.wav", leveled(clay, -18.5, 0.05))
    for i, (source, at) in enumerate(NET_HITS, 1):
        x = equalize(hit(source, at, 0.45, 100.0), {100: 3, 300: 2, 1000: 0, 3000: 2, 8000: 0})
        write(out / f"net_{i:02}.wav", leveled(x, -18.0, 0.05))
        # Only the tape of the net, without the net's rattle
        cord = equalize(damped(hit(source, at, 0.16, 350.0), 0.03), {400: 0, 1200: 4, 4000: 7})
        write(out / f"net_cord_{i:02}.wav", leveled(cord, -16.0, 0.05))
    for i, (source, at) in enumerate(FENCE, 1):
        x = equalize(hit(source, at, 0.9, 150.0), {150: 0, 1000: 0, 4000: -2, 9000: -4})
        write(out / f"fence_{i:02}.wav", leveled(x, -19.0, 0.05))
    # The padded wall behind the baseline
    for i, (source, at) in enumerate(GRASS_BOUNCES[:6], 1):
        x = resample(hit(source, at, 0.14, 50.0), 0.8)
        x = equalize(x, {60: 6, 150: 6, 400: 2, 1000: -4, 4000: -14})
        write(out / f"wall_{i:02}.wav", leveled(drive(x, 1.8), -18.0, 0.05))


def scrape(name: str, start: float, end: float, cutoff: float) -> np.ndarray:
    return high_pass(load(name, start, end + 0.05), cutoff, 8)[: int((end - start) * RATE)]


def rub(source: str, start: float, end: float) -> np.ndarray:
    """A shoe rubbing over clay: what is crushed there is finer than the recorded dirt, so single
    stones are pressed into the steady rub."""
    x = high_pass(load(source, start, end), 110.0)
    window = np.hanning(2400)
    level = np.sqrt(np.maximum(np.convolve(x**2, window / window.sum(), "same"), 0.0))
    x = np.tanh(x / (level + 0.05 * level.max()) / 2.2) * level
    return equalize(x, {110: 0, 300: 1, 900: 0, 2500: 2, 5000: 1, 9000: -4, 15000: -12})


def steps(out: Path, rng: np.random.Generator) -> None:
    thuds = []
    for i, (source, at) in enumerate(HARD_STEPS, 1):
        x = hit(source, at, 0.2, 70.0)
        thuds.append(low_pass(x, 350.0) / np.abs(x).max())
        write(out / f"hard_step_{i:02}.wav", leveled(equalize(x, {60: 2, 300: 1, 1500: 0, 6000: 2}),
                                                     -20.0, 0.05))
    for i, (source, start, length, speed) in enumerate(SQUEAKS, 1):
        x = resample(high_pass(load(source, start, start + length), 900.0), speed)
        x = fade(x, 0.004, length * 0.4)
        write(out / f"hard_squeak_{i:02}.wav", leveled(x, -20.0, 0.1))
    for i, (source, at) in enumerate(CLAY_STEPS, 1):
        # A soft thud, and only a little of the grains under the sole
        x = equalize(hit(source, at, 0.17, 70.0, 0.004), {70: 3, 250: 3, 900: 0, 3000: -3, 8000: -7})
        write(out / f"clay_step_{i:02}.wav", leveled(damped(x, 0.05, 0.03), -22.5, 0.05))
    rubs = [rub(source, start, end) for source, start, end in CLAY_SCUFFS]
    for i, x in enumerate(rubs, 1):
        length = len(x) / RATE
        scuff = fade(x, min(0.05, 0.2 * length), 0.45 * length)
        write(out / f"clay_scuff_{i:02}.wav", leveled(scuff, -23.0, 0.1))
        x = resample(rubs[i - 1], 0.7)
        write(out / f"clay_slide_{i:02}.wav", leveled(fade(x, 0.03, 0.12), -22.0, 0.1))
    for i, at in enumerate(GRASS_STEPS, 1):
        x = high_pass(load("556042", at - 0.03, at + 0.17), 200.0)
        x = equalize(x, {300: 2, 1000: 0, 3000: -3, 7000: -9, 14000: -18})
        y = np.zeros(int(0.2 * RATE))
        add(y, fade(x / np.abs(x).max(), 0.02, 0.1), 0.0)
        add(y, thuds[i % len(thuds)], 0.01, 3.0)
        write(out / f"grass_step_{i:02}.wav", leveled(y, -23.0, 0.05))
    for i, (source, at) in enumerate(GRASS_SLIDES, 1):
        x = resample(high_pass(load(source, at - 0.08, at + 0.26), 300.0), 0.85)
        x = equalize(x, {300: 3, 1000: 0, 3000: -5, 7000: -12, 14000: -20})
        write(out / f"grass_slide_{i:02}.wav", leveled(fade(x, 0.06, 0.2), -22.0, 0.1))


PARTS = {strokes: 11, balls: 12, steps: 13}
