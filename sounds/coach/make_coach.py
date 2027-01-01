"""Speaks the lines of the tutorial's coach (coach.txt) with Qwen3-TTS, in every language.

Uses the model, the environment and the helpers of the TV commentary (see
../commentary/make_commentary.py and its README.md):
    python make_coach.py --model <Qwen3-TTS-12Hz-1.7B-CustomVoice> [--language de] [--only TEXT]
    python make_coach.py --check      lists the clips that whisper or were misread

Writes assets/sounds/coach/<language>/<id>.ogg of the game (see CoachVoice there). Only missing
clips are spoken: to speak a line anew delete its clip, and give another --seed.
"""

import argparse
import re
import sys
import time
from difflib import SequenceMatcher
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "commentary"))
import make_commentary as tv  # noqa: E402

SCRIPT = HERE / "coach.txt"
SOUND_DIR = tv.GAME / "assets/sounds/coach"
LANGUAGES = {"en": "English", "de": "German", "es": "Spanish", "fr": "French"}
VOICE = "aiden"
# Words like "calm" make the model whisper, "loud" makes it shout.
INSTRUCTION = (
    "Speaks at a normal conversational volume in a clear, full male voice, warm, friendly and "
    "encouraging, like a tennis coach to a pupil."
)
BATCH = 8


def read_script() -> dict[tuple[str, str], str]:
    """The lines by language and id."""
    lines = {}
    name = ""
    for raw in SCRIPT.read_text().splitlines():
        text = raw.strip()
        if text.startswith("== "):
            name = text[3:]
        elif text and not text.startswith("#"):
            language, _, spoken = text.partition(": ")
            lines[language, name] = spoken
    names = {name for _, name in lines}
    missing = [(x, name) for x in LANGUAGES for name in names if (x, name) not in lines]
    if missing:
        raise SystemExit(f"not in every language: {missing}")
    return lines


def path_of(key: tuple[str, str]) -> Path:
    return SOUND_DIR / key[0] / f"{key[1]}.ogg"


def speak(speaker: tv.Speaker, batch: list[tuple[str, str]], lines: dict, seed: int) -> None:
    longest = max(len(lines[key]) for key in batch)
    limit = int(tv.FRAME_RATE * (longest / tv.SLOWEST_SPEECH + 1.5))
    speaker._torch.manual_seed(seed)
    sounds, rate = speaker._model.generate_custom_voice(
        text=[lines[key] for key in batch],
        language=[LANGUAGES[key[0]] for key in batch],
        speaker=[VOICE] * len(batch),
        instruct=[INSTRUCTION] * len(batch),
        max_new_tokens=limit,
    )
    for key, sound in zip(batch, sounds):
        if len(sound) / rate * tv.FRAME_RATE < limit - 2:
            tv.write_clip(path_of(key), sound, rate)
        else:
            print(f"no end: {key}", flush=True)


def check(keys: list[tuple[str, str]], lines: dict) -> None:
    import librosa
    from faster_whisper import WhisperModel

    def words(text: str) -> str:
        return " ".join(re.findall(r"\w+", text.lower()))

    whisper = WhisperModel("small", compute_type="int8", cpu_threads=8)
    for key in keys:
        path = path_of(key)
        if not path.exists():
            print("missing:", *key)
            continue
        if (voicing := tv.lowest_voicing(path)) < tv.WHISPER:
            print(f"whispers ({voicing:.2f}):", *key)
        sound, _ = librosa.load(path, sr=16000)
        segments, _ = whisper.transcribe(sound, language=key[0], beam_size=3)
        heard = " ".join(segment.text.strip() for segment in segments)
        ratio = SequenceMatcher(None, words(lines[key]), words(heard)).ratio()
        if ratio < 0.93:
            print(f"{ratio:.2f}", *key, f"\n   text:  {lines[key]}\n   heard: {heard}")
    print(f"{len(keys)} clips checked")


def main() -> None:
    parser = argparse.ArgumentParser(description="Speaks the lines of the tutorial's coach.")
    parser.add_argument("--model", help="folder of Qwen3-TTS-12Hz-1.7B-CustomVoice")
    parser.add_argument("--language", choices=LANGUAGES, help="only this language")
    parser.add_argument("--only", help="only the lines with this in their id")
    parser.add_argument("--seed", type=int, default=tv.SEED, help="another one speaks differently")
    parser.add_argument("--check", action="store_true", help="only transcribe and compare")
    args = parser.parse_args()

    lines = read_script()
    keys = [
        key
        for key in lines
        if args.language in (None, key[0]) and (not args.only or args.only in key[1])
    ]
    if args.check:
        check(keys, lines)
        return
    if not args.model:
        parser.error("--model is needed to speak")
    # Lines of like length together: a batch takes as long as its longest.
    missing = sorted((key for key in keys if not path_of(key).exists()), key=lambda k: len(lines[k]))
    speaker = tv.Speaker(args.model)
    start = time.monotonic()
    for i in range(0, len(missing), BATCH):
        speak(speaker, missing[i : i + BATCH], lines, args.seed)
        done = min(i + BATCH, len(missing))
        print(f"{done}/{len(missing)} clips, {time.monotonic() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
