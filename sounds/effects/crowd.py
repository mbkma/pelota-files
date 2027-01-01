"""The sounds of the crowd: applause, reactions and the murmur of stands of four sizes, and what is
heard around a court.

The applause is that of a professional tennis tournament (the Cincinnati Open), cut before the
umpire's calls. A full stadium is layers of it, denser applause and, for the great points, cheers."""

from pathlib import Path

import numpy as np

from dsp import (RATE, add, db, echo, equalize, fade, high_pass, leveled, load, low_pass, resample,
                 write)

OPEN = "819358"
# Applause of the recording (start, end), from the calmest to the most excited
POLITE = [(OPEN, *span) for span in (
    (339.15, 342.4), (123.0, 125.15), (426.3, 429.9), (555.0, 557.7), (723.3, 727.9))]
WARM = [(OPEN, *span) for span in (
    (49.6, 54.1), (584.25, 588.6), (295.55, 299.0), (748.7, 755.6), (390.95, 396.0))]
LOUD = [(OPEN, *span) for span in (
    (168.6, 173.3), (271.55, 276.9), (454.9, 459.9), (506.1, 512.4), (624.1, 629.1),
    (679.2, 685.6), (804.95, 812.4), (845.1, 852.9))]
# Steady applause of many people (start, end), to fill a stadium with
DENSE = [("611423", 2.5, 28.0), ("160493", 2.0, 44.0), ("719376", 12.0, 54.0)]
# Cheers of a big crowd, and of a few people
ROAR = [("829453", 23.6, 27.6), ("829453", 41.6, 43.6), ("829453", 53.4, 57.5),
        ("237684", 9.0, 18.0)]
# Applause of a few people, outdoors and in rooms
FEW = [("138111", 0.45, 7.5), ("138114", 0.45, 9.0), ("484513", 1.0, 7.4), ("858309", 0.3, 5.4),
       ("261617", 0.4, 15.0), ("432333", 0.2, 6.3), ("535321", 0.9, 12.3), ("138113", 0.3, 6.0)]
ROOM = [("376006", 0.4, 7.2), ("376006", 8.0, 14.4), ("376006", 15.2, 21.8), ("583130", 0.3, 10.2),
        ("792298", 0.2, 10.0), ("452840", 0.0, 29.0), ("611604", 0.6, 38.0)]
OOHS = [("163144", 40.0, 43.6), ("675056", 11.9, 14.0), ("675056", 50.0, 52.0),
        ("675056", 55.9, 58.0), ("829453", 11.6, 15.4), ("829453", 43.8, 47.6)]
GASPS = [("763875", 0.4, 2.9), ("764320", 0.9, 3.0), ("635110", 0.0, 1.5), ("870627", 0.0, 1.9)]
GROANS = [("675056", 25.9, 27.9), ("675056", 57.9, 60.0), ("870652", 0.0, 2.2), ("488472", 0.0, 2.2),
          ("619007", 0.0, 2.1)]
SHUSHES = [("760256", 0.25, 1.45), ("760256", 1.6, 4.1)]
# The same crowd waiting for the next point, without a hit, a call or a clap
WAITING_SECONDS = 1.6


def at_level(x: np.ndarray, loud_db: float) -> np.ndarray:
    """Levels a sound of many people by its loudest stretch, not by a single shout in it."""
    return leveled(x, loud_db, 1.5)


def wide(x: np.ndarray) -> np.ndarray:
    """Stereo with the two sides at least a little different, as a stand is heard."""
    if x.ndim == 1:
        x = np.stack([x, x])
    if np.corrcoef(x)[0, 1] > 0.9:
        late = int(0.011 * RATE)
        x = np.stack([x[0], np.r_[x[1][late:], x[1][:late] * 0.0]])
        x[1] = equalize(x[1], {200: 0, 900: -2, 2500: 1.5, 6000: -1.5})
    return x


def piece(name: str, start: float, end: float, cutoff: float = 220.0) -> np.ndarray:
    """A part of a recording in stereo, all pieces equally loud."""
    x = wide(high_pass(load(name, start, end, 2), cutoff))
    return x / np.sqrt((x**2).mean())


def texture(x: np.ndarray, seconds: float, rng: np.random.Generator, grain: float = 0.9,
            ) -> np.ndarray:
    """Goes on like `x` for as long as wanted: random parts of it, faded into each other."""
    n = min(int(grain * RATE), x.shape[-1] - 2)
    step = n // 2
    out = np.zeros((2, int(seconds * RATE) + 2 * n))
    window = np.sin(np.linspace(0, np.pi, n))
    for at in range(0, out.shape[1] - n, step):
        start = rng.integers(0, x.shape[-1] - n)
        part = x[:, start : start + n]
        out[:, at : at + n] += window * (part if rng.random() < 0.5 else part[::-1])
    return out[:, step : step + int(seconds * RATE)]


def envelope(seconds: float, rise: float, hold: float, calm: float) -> np.ndarray:
    """Level of an applause: up within `rise`, full for `hold`, then fewer and fewer hands; `calm`
    is how long (s) it takes to fall by 20 dB."""
    t = np.arange(int(seconds * RATE)) / RATE
    up = np.sin(np.clip(t / rise, 0, 1) * np.pi / 2) ** 1.5
    return up * 10 ** (-np.maximum(t - hold, 0.0) / calm)


def applause(parts: list, seconds: float, rng: np.random.Generator, thick: float = -60.0,
             cheer: float = -60.0, few: float = -60.0) -> np.ndarray:
    """An applause of `seconds`: `parts` as they were recorded, going on with more of the same where
    they end, over a dense one, cheers and single hands at these levels (dB)."""
    out = np.zeros((2, int(seconds * RATE)))
    for i, (name, start, end) in enumerate(parts):
        x = piece(name, start, end)
        length = end - start
        if length < seconds:
            # What follows the recording: its last half, calming down
            rest = texture(x[:, x.shape[1] // 2 :], seconds - length + 1.0, rng, 0.7)
            level = np.sqrt((x[:, -RATE:] ** 2).mean() / (rest**2).mean())
            joined = np.zeros((2, int((seconds + 0.5) * RATE)))
            cross = int(0.6 * RATE)
            x[:, -cross:] *= np.cos(np.linspace(0, np.pi / 2, cross))
            rest[:, :cross] *= np.sin(np.linspace(0, np.pi / 2, cross))
            add(joined, x, 0.0)
            add(joined, rest * level, length - 0.6)
            x = joined
        if i % 2:
            x = x[::-1]
        add(out, x, 0.0 if i == 0 else rng.uniform(0.05, 0.3), -2.5 * i)
    if thick > -60.0:
        name, start, end = DENSE[rng.integers(len(DENSE))]
        dense = texture(piece(name, start, end), seconds, rng, 1.6)
        add(out, dense * envelope(seconds, 0.9, seconds * 0.35, seconds * 0.5), 0.0, thick)
    if cheer > -60.0:
        for name, start, end in [ROAR[i] for i in rng.permutation(len(ROAR))[:2]]:
            roar = fade(piece(name, start, end), 0.25, min(2.5, (end - start) * 0.6))
            add(out, equalize(roar, {200: -2, 1000: 0, 4000: -2}), rng.uniform(0.0, 0.5), cheer)
    if few > -60.0:
        name, start, end = FEW[rng.integers(5)]
        add(out, piece(name, start, end), max(seconds - (end - start) - 0.2, 0.0), few)
    return out * envelope(seconds, 0.12, seconds * 0.45, seconds * 0.95)


def reaction(parts: list, people: int, rng: np.random.Generator) -> np.ndarray:
    """Groups reacting a moment apart, all around the court."""
    out = np.zeros((2, int((max(end - start for _, start, end in parts) + 0.9) * RATE)))
    for name, start, end in parts:
        x = fade(piece(name, start, end, 180.0), 0.03, 0.45)
        for person in range(people):
            y = resample(x, rng.uniform(0.94, 1.06))
            at = 0.0 if person == 0 else rng.uniform(0.02, 0.2)
            pan = 0.5 if people == 1 else rng.uniform(0.1, 0.9)
            sides = np.array([np.cos(pan * np.pi / 2), np.sin(pan * np.pi / 2)])[:, None] * 1.41
            add(out, y * sides, at)
    return fade(out, 0.0, 0.5)


def waiting(rng: np.random.Generator) -> np.ndarray:
    """The crowd between the points: the calmest moments of the recording, one after another."""
    n = int(WAITING_SECONDS * RATE)
    moments: list = []
    for start in range(0, 840, 60):
        x = high_pass(load(OPEN, start, start + 60, 2), 140.0)
        parts = x[:, : x.shape[1] // n * n].reshape(2, -1, n).transpose(1, 0, 2)
        for part in parts:
            short = (high_pass(part, 900.0) ** 2).reshape(2, 32, -1).mean((0, 2))
            moments.append((short.max() / np.median(short), np.median(short), part))
    # None of them has a hit, a call or a clap in it, and none is louder than the others
    steady = np.quantile([moment[0] for moment in moments], 0.3)
    calm = np.quantile([moment[1] for moment in moments], 0.6)
    chosen = [part for peak, level, part in moments if peak < steady and level < calm]
    return np.concatenate([chosen[i] for i in rng.permutation(len(chosen))], axis=1)


def bed(layers: list, seconds: float, rng: np.random.Generator) -> np.ndarray:
    """Steady noise of `layers` (sound, level in dB)."""
    out = np.zeros((2, int(seconds * RATE)))
    for x, level in layers:
        x = x / np.sqrt((x**2).mean())
        add(out, texture(x, seconds, rng, WAITING_SECONDS), 0.0, level)
    return out


def looped(name: str, start: float, end: float, cutoff: float = 120.0) -> np.ndarray:
    """A part of a recording that can be played over and over: its end fades into its start."""
    x = high_pass(load(name, start, end, 2), cutoff)
    cross = 3 * RATE
    head, tail = x[:, :cross], x[:, -cross:]
    ramp = np.linspace(0, np.pi / 2, cross)
    x = x[:, :-cross].copy()
    x[:, :cross] = head * np.sin(ramp) + tail * np.cos(ramp)
    return x


def grand_cheers(out: Path, rng: np.random.Generator) -> None:
    """The great stadiums: thousands of hands, and for a great point the stadium roars."""
    for i in range(5):
        x = applause([POLITE[i], WARM[(i + 2) % 5]], 5.0 + 0.3 * i, rng, thick=-9.0)
        write(out / f"grand_short_{i + 1:02}.ogg", at_level(echo(x, 1.6, 0.35, rng), -21.5))
        x = applause([LOUD[i], WARM[i]], 8.0 + 0.5 * i, rng, thick=-4.0, cheer=-9.0)
        write(out / f"grand_medium_{i + 1:02}.ogg", at_level(echo(x, 1.8, 0.4, rng), -16.5))
        x = applause([LOUD[7 - i], LOUD[(i + 1) % 3], WARM[(i + 3) % 5]], 12.0 + 0.8 * i, rng,
                     thick=0.0, cheer=-1.0)
        write(out / f"grand_big_{i + 1:02}.ogg", at_level(echo(x, 2.0, 0.45, rng), -12.0))


def tour_cheers(out: Path, rng: np.random.Generator) -> None:
    """The stadiums of the tour: the recording as it is."""
    for i in range(5):
        x = applause([POLITE[i]], 4.0 + 0.3 * i, rng, few=-10.0)
        write(out / f"tour_short_{i + 1:02}.ogg", at_level(x, -22.5))
        x = applause([WARM[i]], 6.0 + 0.5 * i, rng, thick=-14.0, few=-12.0)
        write(out / f"tour_medium_{i + 1:02}.ogg", at_level(x, -18.0))
        x = applause([LOUD[3 + i], LOUD[i % 3]], 9.5 + 0.6 * i, rng, thick=-9.0, cheer=-8.0)
        write(out / f"tour_big_{i + 1:02}.ogg", at_level(echo(x, 1.0, 0.2, rng), -14.0))


def hall_cheers(out: Path, rng: np.random.Generator) -> None:
    """A hall: the applause comes back from the roof."""
    for i in range(5):
        x = echo(applause([ROOM[i % 3]], 4.2 + 0.3 * i, rng), 1.8, 0.4, rng, 0.02, 3500.0)
        write(out / f"hall_short_{i + 1:02}.ogg", at_level(x, -22.0))
        x = applause([ROOM[3 + i % 4], WARM[i]], 7.0 + 0.5 * i, rng, thick=-8.0)
        x = echo(x, 2.2, 0.5, rng, 0.02, 3500.0)
        write(out / f"hall_medium_{i + 1:02}.ogg", at_level(x, -17.0))
        x = applause([LOUD[7 - i], ROOM[3 + i % 4]], 11.0 + 0.7 * i, rng, thick=-2.0, cheer=-3.0)
        x = echo(x, 2.6, 0.55, rng, 0.02, 3500.0)
        write(out / f"hall_big_{i + 1:02}.ogg", at_level(x, -13.0))


def club_cheers(out: Path, rng: np.random.Generator) -> None:
    """A challenger: every hand can be heard."""
    for i in range(5):
        x = applause([FEW[i]], min(FEW[i][2] - FEW[i][1], 4.5), rng)
        write(out / f"club_short_{i + 1:02}.ogg", at_level(x, -25.5))
        x = applause([FEW[(i + 3) % 8], FEW[i]], 5.5 + 0.3 * i, rng)
        write(out / f"club_medium_{i + 1:02}.ogg", at_level(x, -21.5))
        x = applause([FEW[(i + 1) % 8], FEW[(i + 4) % 8], POLITE[i]], 7.5 + 0.5 * i, rng, few=-4.0)
        write(out / f"club_big_{i + 1:02}.ogg", at_level(x, -17.5))


def reactions(out: Path, rng: np.random.Generator) -> None:
    for kind, sounds in (("ooh", OOHS), ("gasp", GASPS), ("groan", GROANS)):
        for i in range(4):
            one, other = sounds[i % len(sounds)], sounds[(i + 1) % len(sounds)]
            x = echo(reaction([one, other], 4, rng), 1.8, 0.45, rng)
            write(out / f"grand_{kind}_{i + 1:02}.ogg", at_level(x, -15.5))
            x = reaction([one], 2, rng)
            write(out / f"small_{kind}_{i + 1:02}.ogg", at_level(x, -20.5))
    for i, part in enumerate(SHUSHES, 1):
        write(out / f"shush_{i:02}.ogg", at_level(echo(reaction([part], 2, rng), 1.2, 0.3, rng), -20.5))


def beds(out: Path, rng: np.random.Generator) -> None:
    calm = waiting(rng)
    print(f"{calm.shape[1] / RATE:.0f} s of a waiting crowd")
    murmur = np.concatenate([piece("766658", *span, 140.0) for span in ((50.0, 60.0), (70.0, 90.0))],
                            axis=1)
    lively = np.concatenate([piece("506719", 40.0, 50.0), piece("506719", 90.0, 100.0)], axis=1)
    room = piece("879320", 2.0, 90.0, 60.0)
    for i in range(3):
        x = bed([(calm, -3.0), (murmur, 0.0)], 40.0, rng)
        write(out / f"grand_idle_{i + 1:02}.ogg", at_level(x, -26.5))
        write(out / f"tour_idle_{i + 1:02}.ogg", at_level(bed([(calm, 0.0)], 40.0, rng), -28.5))
        x = bed([(calm, -5.0), (murmur, 0.0), (room, -8.0)], 40.0, rng)
        write(out / f"hall_idle_{i + 1:02}.ogg", at_level(echo(x, 2.0, 0.15, rng), -27.5))
        write(out / f"club_idle_{i + 1:02}.ogg", at_level(bed([(calm, 0.0)], 40.0, rng), -34.5))
    for name, level, lively_db, ringing in (("grand", -21.5, -3.0, 0.1), ("hall", -22.5, -2.0, 0.2),
                                            ("tour", -24.5, -4.0, 0.0), ("club", -29.5, -6.0, 0.0)):
        x = bed([(calm, -4.0), (murmur, 0.0), (lively, lively_db)], 60.0, rng)
        write(out / f"{name}_changeover.ogg", at_level(echo(x, 2.0, ringing, rng), level))


def surroundings(out: Path, _rng: np.random.Generator) -> None:
    # A park with other courts, a garden in a light wind, and the ventilation of a hall
    write(out / "training_ground.ogg", at_level(looped("856773", 62.0, 122.0), -33.0))
    write(out / "garden.ogg", at_level(looped("704206", 5.0, 65.0), -36.0))
    write(out / "hall.ogg", at_level(looped("879320", 2.0, 48.0, 50.0), -40.0))


# Each part with the seed of its random numbers: they can be made at the same time
PARTS = {grand_cheers: 21, tour_cheers: 22, hall_cheers: 23, club_cheers: 24, reactions: 25,
         beds: 26, surroundings: 27}
