"""Speaks the same short scene with four pairs of commentators, to choose the voices of the TV
commentary from. The voices are invented: Qwen3-TTS-VoiceDesign makes each from its description here.
They are not, and must not be made to be, those of real commentators.

Every speaker's lines are spoken in one go per delivery, so that the voice stays the same, and some
takes of each are made; `mix` puts the chosen takes together into one file per pair.

    python make_voice_samples.py speak --model <Qwen3-TTS-12Hz-1.7B-VoiceDesign> --out <folder>
    python make_voice_samples.py mix --out <folder> [--pick 1_british_0_excited=2 ...]

Run it with the memory capped (see README.md): it needs about 3.5 GB.
"""

import argparse
import time
from pathlib import Path

# As in make_commentary.py: words like "calm" and "deep" make the model whisper
NORMAL = " Speaks at a normal conversational volume with a clear, full voice, relaxed and friendly."
EXCITED = " Shouting with excitement, thrilled, over a roaring crowd, at the top of the voice."

# The lead and the analyst of each pair
PAIRS = {
    "1_british": (
        "A British man of about fifty, a seasoned sports broadcaster with a warm, rich baritone and "
        "a polished southern English accent, unhurried and elegant.",
        "A British woman of about forty-five, a former tennis champion, with a bright, intelligent "
        "voice and a light northern English accent, sharp and witty.",
    ),
    "2_american": (
        "An American man of about forty, a play-by-play sports announcer with a resonant, punchy "
        "voice and a general American accent, confident and energetic.",
        "An American man of about sixty-five, a former tennis pro, with a husky, gravelly voice and "
        "a New York accent, blunt, dry and funny.",
    ),
    "3_australian": (
        "An Australian man of about forty-five, a sports commentator with a sunny, lively voice and "
        "a clear Australian accent, easygoing and cheerful.",
        "An American woman of about thirty-five, a former tennis player, with a smooth, warm alto "
        "voice and a Californian accent, thoughtful and enthusiastic.",
    ),
    "4_international": (
        "A British woman of about thirty-five, a lead sports commentator with a crisp, modern, "
        "powerful voice and a neutral English accent, quick and precise.",
        "A Spanish man of about fifty, a former tennis champion and coach, speaking fluent English "
        "with a clear Spanish accent, a mellow, full voice, passionate and charming.",
    ),
}
# The scene: speaker (0: lead, 1: analyst), excited, text
SCENE = [
    (0, False, "Hello everybody, and welcome. It is a beautiful day, and we've got a good one for you."),
    (1, False, "I've been looking forward to this all week. Neither of these two likes to back down."),
    (0, False, "Break point now. This could be the moment of the set."),
    (0, True, "Oh, what a shot! Down the line, on the run! Unbelievable!"),
    (1, True, "You cannot teach that! He had no right to even get there!"),
    (0, False, "And that is the break of serve. He leads by four games to two."),
    (1, False, "He's stepped inside the baseline, he's taking the ball early, and the whole match has turned."),
]
FRAME_RATE = 12.5


def spoken(speaker: int, excited: bool) -> str:
    return " ".join(text for who, how, text in SCENE if (who, how) == (speaker, excited))


def speak(model_dir: str, out: Path, takes: list[int]) -> None:
    from make_commentary import load_model

    model = load_model(model_dir)
    out.mkdir(parents=True, exist_ok=True)
    for take in takes:
        for excited in (False, True):
            jobs = [
                (out / f"{pair}_{who}_{'excited' if excited else 'normal'}_{take}.wav", voices[who], who)
                for pair, voices in PAIRS.items()
                for who in (0, 1)
            ]
            jobs = [job for job in jobs if not job[0].exists()]
            # A pair at a time: more at once need more memory, and nothing is kept until all are done.
            for first in range(0, len(jobs), 2):
                say(model, jobs[first : first + 2], excited, take)


def say(model, jobs: list[tuple], excited: bool, take: int) -> None:
    import soundfile as sf
    import torch

    start = time.monotonic()
    torch.manual_seed(100 + take)
    texts = [spoken(who, excited) for _path, _voice, who in jobs]
    sounds, rate = model.generate_voice_design(
        text=texts,
        language=["English"] * len(jobs),
        instruct=[voice + (EXCITED if excited else NORMAL) for _path, voice, _who in jobs],
        max_new_tokens=int(FRAME_RATE * (max(map(len, texts)) / 9.0 + 2.0)),
    )
    for (path, _voice, _who), sound in zip(jobs, sounds):
        sf.write(path, sound, rate)
        print(f"{path.name} {len(sound) / rate:.1f} s in {time.monotonic() - start:.0f} s", flush=True)


def split(path: Path, texts: list[str]):
    """The sentences of a take, one sound per text, cut where the words of each text begin."""
    import re

    import librosa
    import numpy as np
    from faster_whisper import WhisperModel

    sound, rate = librosa.load(path, sr=None)
    if len(texts) == 1:
        return [sound], rate
    small = librosa.resample(sound, orig_sr=rate, target_sr=16000)
    segments, _ = WhisperModel("small", compute_type="int8", cpu_threads=4).transcribe(
        small, language="en", word_timestamps=True)
    words = [word for segment in segments for word in segment.words]
    cuts, at = [0.0], 0
    for text in texts[:-1]:
        at += len(re.findall(r"[\w']+", text))
        # Between the end of a text and the start of the next: where it is most silent
        end, start = words[at - 1].end - 0.15, words[at].start + 0.15
        window = np.abs(sound[int(end * rate) : int(start * rate)])
        level = np.convolve(window, np.ones(rate // 20), "same")
        cuts.append(end + int(level.argmin()) / rate)
    cuts.append(len(sound) / rate)
    return [sound[int(a * rate) : int(b * rate)] for a, b in zip(cuts, cuts[1:])], rate


def trimmed(sound):
    import numpy as np

    loud = np.flatnonzero(np.abs(sound) > 0.02 * np.abs(sound).max())
    sound = sound[max(loud[0] - 500, 0) : loud[-1] + 1500].copy()
    voiced = sound[np.abs(sound) > 0.02 * np.abs(sound).max()]
    sound *= 0.1 / float(np.sqrt((voiced**2).mean()))
    return np.tanh(sound / 0.9) * 0.9


def mix(out: Path, picks: dict[str, int]) -> None:
    """One file per pair: the scene as in a broadcast, the excited lines louder and closer."""
    import numpy as np
    import soundfile as sf

    for pair in PAIRS:
        lines, rate = {}, 24000
        for who in (0, 1):
            for excited in (False, True):
                name = f"{pair}_{who}_{'excited' if excited else 'normal'}"
                texts = [text for w, how, text in SCENE if (w, how) == (who, excited)]
                sounds, rate = split(out / f"{name}_{picks.get(name, 1)}.wav", texts)
                lines |= dict(zip(texts, map(trimmed, sounds)))
        parts = []
        for _who, excited, text in SCENE:
            parts += [lines[text] * (1.25 if excited else 1.0), np.zeros(int((0.15 if excited else 0.45) * rate))]
        sf.write(out / f"duo_{pair}.ogg", np.concatenate(parts), rate, format="OGG", subtype="VORBIS")
        print("mixed", pair, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Speaks samples of four pairs of commentators.")
    parser.add_argument("what", choices=["speak", "mix"])
    parser.add_argument("--model", help="folder of Qwen3-TTS-12Hz-1.7B-VoiceDesign")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--takes", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--pick", nargs="*", default=[], help="takes other than 1: <pair>_<0 or 1>_<how>=<take>")
    args = parser.parse_args()
    if args.what == "speak":
        speak(args.model, args.out, args.takes)
    else:
        mix(args.out, {name: int(take) for name, take in (pick.split("=") for pick in args.pick)})


if __name__ == "__main__":
    main()
