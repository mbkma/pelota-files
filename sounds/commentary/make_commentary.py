"""Speaks the TV commentary (commentary.txt) with Qwen3-TTS for the game.

Two of the model's own American voices (VOICES) speak as a play-by-play commentator and a former
player beside him; an instruction per delivery (INSTRUCTIONS) makes them calm or excited.
The voices are not those of real commentators, and must not be made to be.

Run in an environment with qwen-tts and faster-whisper (see README.md), with the model's folder:
    python make_commentary.py --model <Qwen3-TTS-12Hz-1.7B-CustomVoice> [--only TEXT] [--limit N]
    python make_commentary.py --check      lists the clips that whisper or were misread
    python make_commentary.py --resource   only writes the library resource

Writes OGG clips into LINES_DIR and NAMES_DIR, and the library LIBRARY (see CommentaryLibrary in
the game). A clip is named after its text and only spoken if it is missing: after editing
commentary.txt run it again; to speak a line anew delete its clip. Runs on the CPU, with the
model's weights in 8 bits to fit into about 3 GB of memory.
"""

import argparse
import ctypes
import hashlib
import re
import time
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
GAME = HERE.parents[2] / "pelota"
SCRIPT = HERE / "commentary.txt"
SOUND_DIR = "assets/sounds/commentary"
LINES_DIR = GAME / SOUND_DIR / "lines"
NAMES_DIR = GAME / SOUND_DIR / "names"
PLAYER_DATA_DIR = GAME / "scenes/player/resources/data"
SCRIPT_DIR = "res://scenes/match/commentary"
LIBRARY = GAME / "scenes/match/commentary/commentary_library.tres"

VOICES = {"L": "ryan", "A": "aiden"}
# Words like "calm" and "deep" make the model whisper, "loud" and "projected" make it shout.
LEAD = (
    "Speaks at a normal conversational volume in a clear, full male voice, relaxed and friendly."
)
ANALYST = "Low-pitched, husky older man, casual, conversational, wry."
EXCITED = "Shouting with excitement, thrilled, deep powerful male voice, over a roaring crowd."
INSTRUCTIONS = {
    "L.": LEAD,
    "L!": EXCITED,
    "A.": ANALYST,
    "A!": EXCITED,
}
NAME_KINDS = ("normal", "excited")
SPEAKER_INDEX = {"L": 0, "A": 1}
DELIVERY_INDEX = {".": 0, "!": 1}
NAME_INDEX = {"winner": 1, "loser": 2, "server": 3, "receiver": 4, "first": 5, "second": 6}
# Loudness (dB, RMS of the voiced parts) of the clips; the game sets the volume of a delivery
LOUDNESS = -20.0
PEAK = 0.95
# A clip whispers if less than this share of some WHISPER_SPAN (s) of its speech is voiced
WHISPER = 0.45
WHISPER_SPAN = 0.7
SEED = 7
BATCH = 16
# Audio frames of the model per second, and the fewest characters per second it speaks
FRAME_RATE = 12.5
SLOWEST_SPEECH = 8.0
# Options of glibc's mallopt()
MALLOC_MMAP_THRESHOLD = -3
MALLOC_ARENA_MAX = -8
# Outputs of a layer computed at a time (see load_model)
SLICE = 512
# Silence (relative to the clip's peak) trimmed from the ends, and what is kept of it (s)
SILENCE = 0.02
MARGIN = 0.04

# How the names are written for the model, where it misreads their spelling
SPELLINGS: dict[str, str] = {
    "Alcaraz": "Alca-rahz",
    "Aleksandar": "Alexander",
    "Aleksandr": "Alexander",
    "Atmane": "Atmahn",
    "Auger-Aliassime": "Oh-zhay Ah-lee-ah-seem",
    "Baez": "Bah-ez",
    "Basilashvili": "Basi-lash-vili",
    "Blockx": "Blocks",
    "Borges": "Bor-zhesh",
    "Bu": "Boo",
    "Burruchaga": "Booroo-chahga",
    "Buse": "Boo-say",
    "Carreno Busta": "Carrenyo Boosta",
    "Cerundolo": "Seh-roon-dolo",
    "Choinski": "Hoyn-ski",
    "Cilic": "Chillitch",
    "Collignon": "Colleen-yon",
    "Comesana": "Comeh-sahnya",
    "Darderi": "Dar-derry",
    "Davidovich Fokina": "Davidovitch Fokeena",
    "de Jong": "de Yong",
    "de Minaur": "de Minnor",
    "Dellien": "Dell-yen",
    "Diallo": "Dee-ahlo",
    "Diaz Acosta": "Dee-az Acosta",
    "Dimitrov": "Dimeetrov",
    "Djokovic": "Joe-kovitch",
    "Droguet": "Dro-gay",
    "Dzumhur": "Joom-hoor",
    "Etcheverry": "Etcheh-verry",
    "Faria": "Fah-ree-ah",
    "Fery": "Ferry",
    "Fils": "Feess",
    "Gaston": "Gas-tohn",
    "Gea": "Zhay-ah",
    "Giron": "Heeron",
    "Halys": "Ah-leess",
    "Hamad": "Hah-mahd",
    "Heide": "Hay-jee",
    "Henrique": "En-reek-ay",
    "Hijikata": "Hee-jee-kahta",
    "Humbert": "Oom-bear",
    "Hurkacz": "Hoor-kotch",
    "Jacquet": "Jah-kay",
    "Jaime": "Jy-meh",
    "Jakub": "Yah-koob",
    "Jan": "Yahn",
    "Jan-Lennard": "Yahn Lennard",
    "Jannik": "Yannick",
    "Jaume": "Jow-meh",
    "Jiri": "Yir-zhee",
    "Joao": "Zhwow",
    "Jodar": "Ho-dar",
    "Kecmanovic": "Ketch-mahnovitch",
    "Khachanov": "Hatch-ahnov",
    "Kovacevic": "Kovah-chevitch",
    "Kyrian": "Keer-ian",
    "Landaluce": "Landa-loo-say",
    "Lehecka": "Leh-hetch-ka",
    "Machac": "Mah-hatch",
    "Majchrzak": "My-zhak",
    "Marozsan": "Maro-zhahn",
    "Matteo": "Mah-tay-oh",
    "Medjedovic": "Medj-edovitch",
    "Mejia": "Meh-hee-ah",
    "Mensik": "Men-sheek",
    "Mochizuki": "Mochi-zooki",
    "Molcan": "Mol-chahn",
    "Moutet": "Moo-tay",
    "Mpetshi Perricard": "Em-petchy Perry-car",
    "Munar": "Moo-nar",
    "Musetti": "Moo-zetty",
    "Nadal": "Nah-dahl",
    "Navone": "Nah-voh-neh",
    "Nuno": "Noono",
    "Ofner": "Off-ner",
    "Piros": "Pee-rosh",
    "Prizmic": "Prizh-mitch",
    "Rinderknech": "Rinder-kness",
    "Rocha": "Ho-sha",
    "Royer": "Rwah-yay",
    "Rublev": "Roo-blyov",
    "Ruud": "Rood",
    "Safiullin": "Safi-oolin",
    "Shapovalov": "Shapo-vahlov",
    "Shimabukuro": "Shima-boo-kooro",
    "Struff": "Shtroof",
    "Svajda": "Svy-da",
    "Svrcina": "Sver-cheena",
    "Tabilo": "Tah-beelo",
    "Tiafoe": "Tee-ah-fo",
    "Tien": "Tee-en",
    "Tirante": "Tee-rahn-tay",
    "Titouan": "Tee-too-ahn",
    "Tomas": "Toe-mahss",
    "Trungelliti": "Troon-jeh-leetee",
    "Tsitsipas": "Sitsi-pahs",
    "Ugo": "Oogo",
    "Ugo Carabelli": "Oogo Cara-belly",
    "Vacherot": "Vash-uh-roh",
    "Vallejo": "Vah-yay-ho",
    "Van Assche": "Van Ash",
    "van de Zandschulp": "van de Zahnd-skulp",
    "Virtanen": "Veer-tah-nen",
    "Vukic": "Voo-kitch",
    "Wawrinka": "Vah-vrinka",
    "Wu": "Woo",
    "Yibing": "Ee-bing",
    "Yunchaokete": "Yoon-chow-ket",
    "Zheng": "Jung",
    "Zizou": "Zee-zoo",
    "Zsombor": "Zhombor",
    "Zverev": "Zveh-rev",
}


@dataclass(frozen=True)
class Line:
    speaker: str
    delivery: str
    text: str = ""
    name_of: str = ""

    @property
    def path(self) -> Path:
        slug = re.sub(r"[^a-z0-9]+", "_", self.text.lower()).strip("_")[:40].strip("_")
        digest = hashlib.sha1(f"{self.speaker}{self.delivery}{self.text}".encode()).hexdigest()[:6]
        return LINES_DIR / f"{slug}_{digest}.ogg"


@dataclass(frozen=True)
class Clip:
    path: Path
    speaker: str
    delivery: str
    text: str


class Exchange(list):
    """The lines of an exchange, and whether it is only said at the US Open."""

    us_open = False


def read_script() -> dict[str, list[Exchange]]:
    """The exchanges of each section of commentary.txt, by its title."""
    sections: dict[str, list[Exchange]] = {}
    exchanges: list[Exchange] = []
    us_open = False
    new_exchange = True
    for number, raw in enumerate(SCRIPT.read_text().splitlines(), 1):
        text = raw.strip()
        if text.startswith("#"):
            continue
        if text.startswith("== "):
            exchanges = sections.setdefault(text[3:].strip(), [])
        if not text or text.startswith("== "):
            new_exchange = True
            continue
        if text == "@us_open":
            us_open = True
            continue
        match = re.fullmatch(r"([LA])([.!]) (?:\{(\w+)\}|([^{}]+))", text)
        if not match or (match[3] and match[3] not in NAME_INDEX):
            raise SystemExit(f"{SCRIPT.name}:{number}: cannot read: {text}")
        if match[3] and match[1] != "L":
            raise SystemExit(f"{SCRIPT.name}:{number}: only the lead's voice says names")
        if new_exchange:
            exchanges.append(Exchange())
            exchanges[-1].us_open = us_open
            new_exchange = us_open = False
        exchanges[-1].append(Line(match[1], match[2], match[4] or "", match[3] or ""))
    return sections


def players() -> dict[str, tuple[str, str]]:
    """First and last name of every player resource, by the resource's file name."""
    names = {}
    for path in sorted(PLAYER_DATA_DIR.glob("*.tres")):
        text = path.read_text()
        first, last = (
            re.search(rf'^{key} = "(.*)"$', text, re.MULTILINE)[1]
            for key in ("first_name", "last_name")
        )
        names[path.stem] = (first, last)
    return names


def all_clips(sections: dict[str, list[Exchange]]) -> list[Clip]:
    """Every clip to speak, each once."""
    clips = {
        line.path: Clip(line.path, line.speaker, line.delivery, line.text)
        for exchanges in sections.values()
        for exchange in exchanges
        for line in exchange
        if line.text
    }
    for stem, (first, last) in players().items():
        # First and last name: the model is unsure of a single short word.
        name = f"{SPELLINGS.get(first, first)} {SPELLINGS.get(last, last)}"
        for kind, delivery, text in (("normal", ".", f"{name}."), ("excited", "!", f"{name}!")):
            path = NAMES_DIR / f"{stem}_{kind}.ogg"
            clips[path] = Clip(path, "L", delivery, text)
    return list(clips.values())


class Speaker:
    def __init__(self, model_dir: str) -> None:
        import torch

        # Large blocks go back to the system when freed; glibc would keep gigabytes of them.
        libc = ctypes.CDLL(None)
        libc.mallopt(MALLOC_MMAP_THRESHOLD, 1_000_000)
        libc.mallopt(MALLOC_ARENA_MAX, 2)
        self._torch = torch
        self._model = load_model(model_dir)

    def say(self, clips: list[Clip], seed: int) -> None:
        """Speaks `clips` at once. One that does not come to its end is left out."""
        longest = max(len(clip.text) for clip in clips)
        limit = int(FRAME_RATE * (longest / SLOWEST_SPEECH + 1.5))
        self._torch.manual_seed(seed)
        sounds, rate = self._model.generate_custom_voice(
            text=[clip.text for clip in clips],
            language=["English"] * len(clips),
            speaker=[VOICES[clip.speaker] for clip in clips],
            instruct=[INSTRUCTIONS[clip.speaker + clip.delivery] for clip in clips],
            max_new_tokens=limit,
        )
        for clip, sound in zip(clips, sounds):
            if len(sound) / rate * FRAME_RATE < limit - 2:
                write_clip(clip.path, sound, rate)
            else:
                print(f"no end: {clip.path.name}", flush=True)


def load_model(model_dir: str):
    """The model with its linear layers in 8 bits, which computes the rest in full precision.

    qwen-tts itself would load all weights at once (about 7 GB with the copies made on the way):
    here they are read from the file and converted one by one.
    """
    import json

    import torch
    from qwen_tts import Qwen3TTSModel, Qwen3TTSTokenizer
    from qwen_tts.core.models import (
        Qwen3TTSConfig,
        Qwen3TTSForConditionalGeneration,
        Qwen3TTSProcessor,
    )
    from safetensors import safe_open

    buffer = torch.empty(SLICE * 8192)

    class Linear8(torch.nn.Module):
        """A linear layer with 8 bit weights (a scale per output) and full precision inputs."""

        def __init__(self, linear) -> None:
            super().__init__()
            weight = linear.weight
            self.in_features = linear.in_features
            self.register_buffer("scales", weight.abs().amax(1).clamp(min=1e-8) / 127)
            levels = (weight / self.scales[:, None]).round().clamp(-127, 127)
            self.register_buffer("weight", levels.to(torch.int8))
            self.bias = linear.bias

        def forward(self, x):
            rows = x.reshape(-1, self.in_features).contiguous()
            y = torch.empty(rows.shape[0], self.weight.shape[0])
            # Slices that fit into the cache: a batch of clips then takes hardly longer than one.
            for i in range(0, self.weight.shape[0], SLICE):
                weight = self.weight[i : i + SLICE]
                # One buffer for all: allocating the slices takes longer than computing them.
                slice_ = buffer[: weight.numel()].view(weight.shape).copy_(weight)
                y[:, i : i + SLICE] = rows @ slice_.T
            y = (y * self.scales).view(*x.shape[:-1], -1)
            return y if self.bias is None else y + self.bias

    folder = Path(model_dir)
    config = Qwen3TTSConfig.from_pretrained(folder)
    with torch.device("meta"):
        network = Qwen3TTSForConditionalGeneration._from_config(config, attn_implementation="sdpa")
    with safe_open(folder / "model.safetensors", framework="pt") as weights:
        # By name: a list of the modules would keep the converted ones in memory.
        for name in [name for name, _ in network.named_modules()]:
            module = network.get_submodule(name)
            if hasattr(module, "original_inv_freq"):
                frequencies, module.attention_scaling = module.rope_init_fn(module.config, "cpu")
                module.register_buffer("inv_freq", frequencies, persistent=False)
                module.original_inv_freq = frequencies
            for key, _ in list(module.named_parameters(recurse=False)):
                tensor = weights.get_tensor(f"{name}.{key}")
                # The largest table, of which a few rows are read, stays as it is in the file.
                if not name.endswith("text_embedding"):
                    tensor = tensor.float()
                setattr(module, key, torch.nn.Parameter(tensor, requires_grad=False))
            if name.endswith("text_embedding"):
                module.register_forward_hook(lambda _module, _inputs, output: output.float())
            if type(module) is torch.nn.Linear:
                network.set_submodule(name, Linear8(module))
    network.eval()
    tokenizer = Qwen3TTSTokenizer.from_pretrained(
        str(folder / "speech_tokenizer"), dtype=torch.float32
    )
    decode = tokenizer.decode

    def decode_one_by_one(encoded: list) -> tuple[list, int]:
        """All clips of a batch at once would take gigabytes."""
        results = [decode([clip]) for clip in encoded]
        return [sounds[0] for sounds, _ in results], results[0][1]

    tokenizer.decode = decode_one_by_one
    network.load_speech_tokenizer(tokenizer)
    settings = json.loads((folder / "generation_config.json").read_text())
    network.load_generate_config(settings)
    processor = Qwen3TTSProcessor.from_pretrained(folder, fix_mistral_regex=True)
    return Qwen3TTSModel(model=network, processor=processor, generate_defaults=settings)


def write_clip(path: Path, sound, rate: int) -> None:
    import numpy as np
    import soundfile as sf

    sound = np.asarray(sound, dtype=np.float32).squeeze()
    peak = float(np.max(np.abs(sound))) or 1.0
    loud = np.flatnonzero(np.abs(sound) > SILENCE * peak)
    margin = int(MARGIN * rate)
    sound = sound[max(loud[0] - margin, 0) : loud[-1] + 2 * margin].copy()
    fade = min(margin, sound.size // 4)
    sound[:fade] *= np.linspace(0.0, 1.0, fade)
    sound[-fade:] *= np.linspace(1.0, 0.0, fade)
    voiced = sound[np.abs(sound) > SILENCE * peak]
    sound *= 10 ** (LOUDNESS / 20) / float(np.sqrt(np.mean(voiced**2)))
    # Peaks above PEAK are rounded off rather than the whole clip turned down.
    knee = 0.7 * PEAK
    over = np.abs(sound) > knee
    room = PEAK - knee
    sound[over] = np.sign(sound[over]) * (knee + room * np.tanh((np.abs(sound[over]) - knee) / room))
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, sound, rate, format="OGG", subtype="VORBIS")


def lowest_voicing(path: Path) -> float:
    """The share of voiced sound in the least voiced WHISPER_SPAN of a clip: low if it whispers."""
    import numpy as np
    import soundfile as sf

    sound, rate = sf.read(path, dtype="float32")
    size, hop = int(0.04 * rate), int(0.01 * rate)
    window = np.hanning(size)
    padded = np.pad(sound, (0, size))
    frames = np.lib.stride_tricks.sliding_window_view(padded, size)[::hop] * window
    level = np.sqrt((frames**2).mean(axis=1))
    frames = frames[level > 0.12 * np.percentile(level, 95)]
    # A voiced frame repeats itself at the pitch of the voice (60 to 400 Hz).
    correlation = np.fft.irfft(np.abs(np.fft.rfft(frames, 4 * size)) ** 2)[:, :size]
    own = np.fft.irfft(np.abs(np.fft.rfft(window, 4 * size)) ** 2)[:size]
    correlation /= (correlation[:, :1] + 1e-9) * (own / own[0] + 1e-3)
    voiced = correlation[:, rate // 400 : min(rate // 60, size * 3 // 4)].max(axis=1) > 0.55
    span = min(int(WHISPER_SPAN / 0.01), len(voiced))
    return float(np.convolve(voiced, np.ones(span) / span, "valid").min())


def check(clips: list[Clip]) -> None:
    """Lists the clips that whisper, and those whose transcription differs from their text."""
    from difflib import SequenceMatcher

    import librosa
    from faster_whisper import WhisperModel

    def words(text: str) -> str:
        return " ".join(re.findall(r"[a-z0-9]+", text.lower().replace("'", "")))

    for clip in clips:
        if clip.path.exists() and (voicing := lowest_voicing(clip.path)) < WHISPER:
            print(f"whispers ({voicing:.2f}): {clip.path.name}")

    whisper = WhisperModel("small", compute_type="int8", cpu_threads=8)
    results = []
    for clip in clips:
        if not clip.path.exists():
            continue
        sound, _ = librosa.load(clip.path, sr=16000)
        segments, _ = whisper.transcribe(sound, language="en", beam_size=1)
        heard = " ".join(segment.text.strip() for segment in segments)
        ratio = SequenceMatcher(None, words(clip.text), words(heard)).ratio()
        results.append((ratio, clip, heard))
    for ratio, clip, heard in sorted(results, key=lambda result: result[0]):
        if ratio < 0.85:
            print(f"{ratio:.2f} {clip.path.name}\n     text:  {clip.text}\n     heard: {heard}")
    print(f"{len(results)} clips checked")


def write_library(sections: dict[str, list[Exchange]]) -> None:
    """The library resource (CommentaryLibrary) referring to the clips."""
    scripts = {
        name: f'ExtResource("{name}")' for name in ("library", "set", "exchange", "line", "name")
    }
    head = [
        f'[ext_resource type="Script" path="{SCRIPT_DIR}/commentary_{name}.gd" id="{name}"]'
        for name in scripts
    ]
    body: list[str] = []
    clip_ids: dict[Path, str] = {}
    counts: dict[str, int] = {}

    def clip_ref(path: Path) -> str:
        if path not in clip_ids:
            clip_ids[path] = f"clip_{len(clip_ids) + 1}"
            head.append(
                f'[ext_resource type="AudioStream" path="res://{path.relative_to(GAME)}" '
                f'id="{clip_ids[path]}"]'
            )
        return f'ExtResource("{clip_ids[path]}")'

    def resource(kind: str, properties: dict[str, str]) -> str:
        counts[kind] = counts.get(kind, 0) + 1
        name = f"{kind}_{counts[kind]}"
        body.append(f'[sub_resource type="Resource" id="{name}"]\nscript = {scripts[kind]}')
        body.extend(f"{key} = {value}" for key, value in properties.items())
        body.append("")
        return f'SubResource("{name}")'

    def line_resource(line: Line) -> str:
        properties = {}
        if SPEAKER_INDEX[line.speaker]:
            properties["speaker"] = str(SPEAKER_INDEX[line.speaker])
        if DELIVERY_INDEX[line.delivery]:
            properties["delivery"] = str(DELIVERY_INDEX[line.delivery])
        if line.name_of:
            properties["name_of"] = str(NAME_INDEX[line.name_of])
        else:
            properties["text"] = '"%s"' % line.text.replace("\\", "\\\\").replace('"', '\\"')
            properties["clip"] = clip_ref(line.path)
        return resource("line", properties)

    def set_resource(exchanges: list[Exchange]) -> str:
        # Only what is recorded: a missing clip would keep the game from loading the library.
        exchanges = [
            lines for lines in exchanges if all(not x.text or x.path.exists() for x in lines)
        ]
        refs = [
            resource(
                "exchange",
                {"lines": f"Array[{scripts['line']}]([{', '.join(map(line_resource, lines))}])"}
                | ({"us_open_only": "true"} if lines.us_open else {}),
            )
            for lines in exchanges
        ]
        return resource("set", {"exchanges": f"Array[{scripts['exchange']}]([{', '.join(refs)}])"})

    story = "story: "
    events = {k: set_resource(v) for k, v in sections.items() if not k.startswith("story")}
    stories = set_resource(sections["story"])
    about = {k[len(story) :]: set_resource(v) for k, v in sections.items() if k.startswith(story)}
    names = {
        f"{first} {last}": resource(
            "name",
            {kind: clip_ref(NAMES_DIR / f"{stem}_{kind}.ogg") for kind in NAME_KINDS},
        )
        for stem, (first, last) in players().items()
        if all((NAMES_DIR / f"{stem}_{kind}.ogg").exists() for kind in NAME_KINDS)
    }
    unknown = {k[len(story) :] for k in sections if k.startswith(story)} - {
        f"{first} {last}" for first, last in players().values()
    }
    if unknown:
        raise SystemExit(f"stories about players the game does not have: {sorted(unknown)}")

    def dictionary(key_type: str, value: str, entries: dict[str, str]) -> str:
        prefix = "&" if key_type == "StringName" else ""
        items = ",\n".join(f'{prefix}"{key}": {ref}' for key, ref in entries.items())
        return f"Dictionary[{key_type}, {scripts[value]}]({{\n{items}\n}})"

    text = "\n".join(
        [
            '[gd_resource type="Resource" script_class="CommentaryLibrary" format=3]',
            "",
            *head,
            "",
            *body,
            "[resource]",
            f"script = {scripts['library']}",
            f"events = {dictionary('StringName', 'set', events)}",
            f"stories = {stories}",
            f"player_stories = {dictionary('String', 'set', about)}",
            f"names = {dictionary('String', 'name', names)}",
            "",
        ]
    )
    LIBRARY.write_text(text)
    print("wrote", LIBRARY.relative_to(GAME))


def main() -> None:
    parser = argparse.ArgumentParser(description="Speaks the TV commentary with Qwen3-TTS.")
    parser.add_argument("--model", help="folder of Qwen3-TTS-12Hz-1.7B-CustomVoice")
    parser.add_argument("--only", help="only the clips with this in their file name")
    parser.add_argument("--limit", type=int, help="at most this many clips")
    parser.add_argument("--seed", type=int, default=SEED, help="another one speaks differently")
    parser.add_argument("--check", action="store_true", help="only transcribe and compare")
    parser.add_argument("--resource", action="store_true", help="only write the library")
    args = parser.parse_args()

    sections = read_script()
    clips = [c for c in all_clips(sections) if not args.only or args.only in c.path.name]
    if args.check:
        check(clips)
        return
    if not args.resource:
        if not args.model:
            parser.error("--model is needed to speak")
        # Clips of like length together: a batch takes as long as its longest.
        missing = sorted(
            (clip for clip in clips if not clip.path.exists()),
            key=lambda clip: len(clip.text),
        )[: args.limit]
        speaker = Speaker(args.model)
        start = time.monotonic()
        for i in range(0, len(missing), BATCH):
            speaker.say(missing[i : i + BATCH], args.seed)
            done = min(i + BATCH, len(missing))
            print(f"{done}/{len(missing)} clips, {time.monotonic() - start:.0f} s", flush=True)
    write_library(sections)


if __name__ == "__main__":
    main()
