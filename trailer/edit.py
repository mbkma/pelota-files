#!/usr/bin/env python3
"""Cuts the trailer from the filmed shots (see film.sh): python3 edit.py -> out/pelota-trailer.mp4

All camera moves of the rally show the same moment at the same time, so the cuts between them
are in sync, on the strokes. Times in CUTS are seconds of the rally (see scout.gd).
"""
import os
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "raw")
OUT = os.path.join(HERE, "out")
PROJECT = os.path.join(HERE, "..", "..", "pelota")
RALLY = "nadal_zverev_3"
MUSIC = os.path.join(PROJECT, "assets", "sounds", "music", "exciting_trip.ogg")
FONT = os.path.join(PROJECT, "assets", "fonts", "Lato-Black.ttf")

# The takes (see film.sh): camera move -> [(from, to)] seconds of the rally; the video of a take
# is raw/<rally>_<move>_<from>.avi and starts at its "from" second
TAKES = {
    "crane": [(0.0, 10.0)],
    "ballpov": [(8.0, 47.0)],
    "chase": [(8.0, 47.0)],
    "orbit": [(8.0, 47.0)],
    "side": [(17.0, 19.8), (30.0, 32.5)],
    "net": [(19.0, 21.8), (33.0, 35.3)],
    "low": [(15.0, 18.0), (28.8, 31.0), (37.0, 38.8)],
    "overhead": [(22.5, 25.5)],
}


def take_of(move: str, start: float, end: float) -> tuple[str, float]:
    """The video of the take of `move` that covers start-end of the rally, and its second there."""
    for first, last in TAKES[move]:
        if first <= start and end <= last:
            return os.path.join(RAW, f"{RALLY}_{move}_{first:g}.avi"), start - first
    raise ValueError(f"no take of {move} covers {start}-{end}")


# The strokes of the rally are at 8.9 (serve), 9.8, 11.4, 12.5, 13.6, 14.9, 15.9, 17.1, 18.4,
# 19.9, 20.9, 22.3, 23.4, 25.4, 26.8, 28.5, 29.9, 31.2, 32.7, 34.1, 35.4, 36.3, 37.6, 38.8,
# 40.9 and 42.0; the crowd cheers after 43.8. Move, from, to: each cut starts a little before a
# stroke.
CUTS = [
    ("crane", 2.0, 8.2),
    ("ballpov", 8.2, 10.9),
    ("orbit", 10.9, 13.0),
    ("chase", 13.0, 15.2),
    ("low", 15.2, 17.5),
    ("side", 17.5, 19.3),
    ("net", 19.3, 21.3),
    ("ballpov", 21.3, 23.0),
    ("overhead", 23.0, 25.0),
    ("orbit", 25.0, 27.2),
    ("chase", 27.2, 29.0),
    ("low", 29.0, 30.6),
    ("side", 30.6, 32.0),
    ("ballpov", 32.0, 33.4),
    ("net", 33.4, 34.8),
    ("chase", 34.8, 36.0),
    ("orbit", 36.0, 37.2),
    ("low", 37.2, 38.4),
    ("ballpov", 38.4, 39.8),
    ("chase", 39.8, 41.4),
    ("orbit", 41.4, 46.4),
]
MENU_SECONDS = 6.0
END_CARD_SECONDS = 4.5
MENU_OVERLAP = 0.5
END_OVERLAP = 0.8

# On-screen texts: (rally second from, to, text)
CAPTIONS = [
    (9.0, 12.6, "Time your shots"),
    (14.0, 18.6, "Topspin, slice and drop shots"),
    (22.0, 26.0, "Play the CPU or a friend"),
    (28.5, 33.0, "Tournaments, training and split screen"),
]


def drawtext(text: str, start: float, end: float, size: int, y: str, color: str = "white") -> str:
    fade = 0.35
    alpha = f"if(lt(t-{start},{fade}),(t-{start})/{fade},if(gt(t,{end - fade}),({end}-t)/{fade},1))"
    text = text.replace(":", r"\:").replace("'", r"\'")
    return (
        f"drawtext=fontfile={FONT}:text='{text}':fontsize={size}:fontcolor={color}:"
        f"borderw=3:bordercolor=black@0.55:shadowx=3:shadowy=3:shadowcolor=black@0.5:"
        f"x=(w-text_w)/2:y={y}:enable='between(t,{start},{end})':alpha='{alpha}'"
    )


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    inputs: list[str] = ["-ss", "0", "-t", str(MENU_SECONDS), "-i", os.path.join(RAW, "menu.avi")]
    filters: list[str] = []
    n_inputs = 1
    filters.append("[0:v]fps=60,setpts=PTS-STARTPTS,settb=1/60,format=yuv420p[menu]")

    # The camera moves, cut on the strokes
    cut_labels = []
    game_audio = []
    for move, start, end in CUTS:
        video, source = take_of(move, start, end)
        inputs += ["-ss", f"{source:.3f}", "-t", f"{end - start:.3f}", "-i", video]
        filters.append(f"[{n_inputs}:v]fps=60,setpts=PTS-STARTPTS,settb=1/60,format=yuv420p[c{n_inputs}]")
        cut_labels.append(f"[c{n_inputs}]")
        n_inputs += 1
    filters.append(f"{''.join(cut_labels)}concat=n={len(CUTS)}:v=1:a=0,settb=1/60,fps=60[main]")
    main_seconds = CUTS[-1][2] - CUTS[0][1]

    # The sound of the game: the crane's, then the orbit's from the second the crane's ends
    crane_start, crane_end = CUTS[0][1], CUTS[0][2]
    video, source = take_of("crane", crane_start, crane_end)
    inputs += ["-ss", f"{source:.3f}", "-t", f"{crane_end - crane_start:.3f}", "-i", video]
    crane_audio = n_inputs
    n_inputs += 1
    rally_end = CUTS[-1][2]
    video, source = take_of("orbit", crane_end, rally_end)
    inputs += ["-ss", f"{source:.3f}", "-t", f"{rally_end - crane_end:.3f}", "-i", video]
    rally_audio = n_inputs
    n_inputs += 1
    inputs += ["-i", MUSIC]
    music = n_inputs
    n_inputs += 1

    # The end card: the colors of the game
    card = f"color=c=0x241a30:s=1600x900:r=60:d={END_CARD_SECONDS},format=yuv420p"
    title_y = "h*0.36"
    card_filters = ",".join(
        [
            card,
            drawtext("PELOTA", 0.0, END_CARD_SECONDS, 200, title_y + "+8", "0xc22b26"),
            drawtext("PELOTA", 0.0, END_CARD_SECONDS, 200, title_y, "0xffb632"),
            drawtext("Free and open source tennis", 0.4, END_CARD_SECONDS, 56, "h*0.62"),
            drawtext("github.com/mbkma/pelota", 0.8, END_CARD_SECONDS, 44, "h*0.72", "0xeed78d"),
            drawtext("Linux and Windows", 1.2, END_CARD_SECONDS, 36, "h*0.80", "0x59acb9"),
        ]
    )
    filters.append(f"{card_filters},settb=1/60,fps=60[card]")

    # Menu -> main -> end card with dissolves
    main_start = MENU_SECONDS - MENU_OVERLAP
    filters.append(
        f"[menu][main]xfade=transition=fade:duration={MENU_OVERLAP}:offset={main_start},"
        "settb=1/60,fps=60[a]"
    )
    card_start = main_start + main_seconds - END_OVERLAP
    filters.append(
        f"[a][card]xfade=transition=fade:duration={END_OVERLAP}:offset={card_start:.3f},"
        "settb=1/60,fps=60[b]"
    )
    total = card_start + END_CARD_SECONDS

    # Captions (rally second -> second of the trailer), the grade and a vignette
    texts = []
    texts.append(drawtext("A free, open source tennis game", 1.6, 5.2, 60, "h*0.84"))
    texts.append(drawtext("Step onto the court", main_start + 0.8, main_start + 4.6, 60, "h*0.84"))
    for start, end, text in CAPTIONS:
        offset = main_start - CUTS[0][1]
        texts.append(drawtext(text, start + offset, end + offset, 60, "h*0.84"))
    grade = "eq=contrast=1.07:saturation=1.14:gamma=0.98,vignette=angle=PI/5"
    filters.append(f"[b]{grade},{','.join(texts)}[v]")

    # Audio: music under everything, the game's sound (strokes, crowd) from the crane on
    delay = int(main_start * 1000)
    filters.append(
        f"[{crane_audio}:a]aresample=48000,volume=1.0[ga];"
        f"[{rally_audio}:a]aresample=48000,volume=1.0[gb];"
        f"[ga][gb]concat=n=2:v=0:a=1,adelay={delay}|{delay},apad[game]"
    )
    filters.append(
        f"[{music}:a]atrim=0:{total:.2f},asetpts=PTS-STARTPTS,volume=0.55,"
        f"afade=t=in:d=1.5,afade=t=out:st={total - 3.0:.2f}:d=3.0[mus]"
    )
    filters.append(
        f"[mus][game]amix=inputs=2:normalize=0:duration=first,"
        f"loudnorm=I=-14:TP=-1.5:LRA=9,aresample=48000[a_out]"
    )

    out = os.path.join(OUT, "pelota-trailer.mp4")
    command = (
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-stats"]
        + inputs
        + ["-filter_complex", ";".join(filters), "-map", "[v]", "-map", "[a_out]"]
        + ["-t", f"{total:.2f}", "-c:v", "libx264", "-preset", "slow", "-crf", "17"]
        + ["-pix_fmt", "yuv420p", "-r", "60", "-c:a", "aac", "-b:a", "192k"]
        + ["-movflags", "+faststart", out]
    )
    if subprocess.run(command).returncode != 0:
        raise SystemExit("ffmpeg failed (see its messages above)")
    print(f"{out}: {total:.1f} s")


if __name__ == "__main__":
    main()
