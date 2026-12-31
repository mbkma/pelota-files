"""Speaks all umpire calls with Kokoro (text to speech) for the game.

The chair umpire (a British voice) calls the score: the points from the server's side, deuce,
advantage, game, game and set, game set and match, the tiebreak and its scores, a let,
"Ready? Play." before the first point; the
players' last names are separate clips the game plays after a call ("Advantage" + "Sinner").
The electronic line calling's "Fault" is a recording (FAULT_CLIP), not spoken here.

Run with the Kokoro environment of pelota-files (pyproject.toml, `uv sync` once):
    uv run make_umpire_calls.py [--scores] [--names]

Writes OGG clips into CALLS_DIR and NAMES_DIR (one per player resource, named like it), and the
calls resource CALLS_RESOURCE (see UmpireCalls in the game). Without options everything is
made; --scores makes only the calls (and the resource), --names only the players' names.
A name Kokoro reads wrong is given as phonemes in PRONUNCIATIONS.
"""

import argparse
import re
from pathlib import Path

import numpy as np
import soundfile as sf
from kokoro import KPipeline

HERE = Path(__file__).resolve().parent
GAME = HERE.parents[2] / "pelota"
SOUND_DIR = "assets/sounds/effects/umpire"
CALLS_DIR = GAME / SOUND_DIR / "calls"
NAMES_DIR = GAME / SOUND_DIR / "names"
PLAYER_DATA_DIR = GAME / "scenes/player/resources/data"
CALLS_RESOURCE = GAME / "scenes/match/umpire/umpire_calls.tres"

SAMPLE_RATE = 24000
UMPIRE_VOICE = ("b", "bm_george")
SPEED = 0.95
# Silence (amplitude) trimmed from the clips' ends, and the pause kept after a clip (s)
SILENCE = 0.01
TAIL = 0.08

POINTS = ["love", "fifteen", "thirty", "forty"]
NUMBERS = [
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen",
    "nineteen", "twenty",
]
SET_ORDINALS = ["first", "second", "third", "fourth", "fifth"]
# The electronic line calling's "Fault", a recording in CALLS_DIR the resource refers to
FAULT_CLIP = "fault.ogg"

# Names Kokoro's text reading gets wrong ("Zverev" becomes "Zed-vereh-ev"), as phonemes of its
# British voice (see misaki, Kokoro's phonemizer): the stress mark stands right before the
# stressed vowel; A is the vowel of "day", I of "my", W of "now", Y of "boy", Q of "go", a that
# of "cat", ɒ of "lot", ɜː of "bird", ʧ is "ch", ʤ is "j". Said as the players say them, or as
# the commentators know them. Other names are read from their spelling.
PRONUNCIATIONS = {
    "Alcaraz": "ˌalkəɹˈaθ",
    "Altmaier": "ˈaltmIə",
    "Atmane": "atmˈɑːn",
    "Auger-Aliassime": "QʒˈA ˌalɪasˈiːm",
    "Baez": "bˈaɛs",
    "Basilashvili": "bˌazɪlˈaʃvɪli",
    "Berrettini": "bɛɹɛtˈiːni",
    "Blockx": "blˈɒks",
    "Borges": "bˈɔːʒɪʃ",
    "Bublik": "bˈuːblɪk",
    "Burruchaga": "bˌuːɹuːʧˈɑːɡə",
    "Buse": "bˈuːsɛ",
    "Carreno Busta": "kaɹˈɛɲQ bˈʊstə",
    "Cerundolo": "sɛɹʊndˈQlQ",
    "Choinski": "hˈYnski",
    "Cilic": "ʧˈiːlɪʧ",
    "Collignon": "kɒliɲˈɔ̃",
    "Comesana": "kɒmɛsˈɑːɲə",
    "Darderi": "dɑːdˈɛɹi",
    "Davidovich Fokina": "dˌavɪdˈɒvɪʧ fɒkˈiːnə",
    "de Jong": "də jˈɒŋ",
    "de Minaur": "də mˈɪnWə",
    "Dellien": "dɛjˈɛn",
    "Diallo": "diːˈalQ",
    "Diaz Acosta": "dˈiːas əkˈɒstə",
    "Dimitrov": "dɪmˈiːtɹɒv",
    "Djokovic": "ʤˈQkɒvɪʧ",
    "Droguet": "dɹQɡˈA",
    "Dzumhur": "ʤˈuːmhʊə",
    "Etcheverry": "ɛʧɛvˈɛɹi",
    "Faria": "fəɹˈiːə",
    "Fery": "fˈɛːɹi",
    "Fils": "fˈiːs",
    "Fonseca": "fɒnsˈɛkə",
    "Gaston": "ɡastˈɔ̃",
    "Gea": "ʒˈAə",
    "Giron": "hˈiːɹɒn",
    "Halys": "alˈiːs",
    "Heide": "hˈAʤi",
    "Hijikata": "hˌiːʤɪkˈɑːtə",
    "Humbert": "ʌmbˈɛː",
    "Hurkacz": "hˈʊɹkaʧ",
    "Jacquet": "ʒakˈA",
    "Jodar": "hɒdˈɑː",
    "Kecmanovic": "kˈɛʧmɑːnɒvɪʧ",
    "Khachanov": "hɑːʧˈɑːnɒf",
    "Kovacevic": "kɒvˈɑːʧɛvɪʧ",
    "Landaluce": "landəlˈuːθɛ",
    "Lehecka": "lˈɛhɛʧkə",
    "Machac": "mˈaxaʧ",
    "Majchrzak": "mˈIxʒak",
    "Marozsan": "mˈɒɹQʒan",
    "Medjedovic": "mˈɛdjɛdɒvɪʧ",
    "Medvedev": "mɛdvˈɛdɛv",
    "Mejia": "mɛhˈiːə",
    "Mensik": "mˈɛnʃɪk",
    "Mochizuki": "mQʧɪzˈuːki",
    "Molcan": "mˈɒltsan",
    "Moutet": "muːtˈA",
    "Mpetshi Perricard": "ɛmpˈɛʧi pɛɹikˈɑː",
    "Munar": "mʊnˈɑː",
    "Musetti": "muːzˈɛti",
    "Nadal": "nadˈal",
    "Navone": "navˈQnɛ",
    "Piros": "pˈiːɹɒʃ",
    "Prizmic": "pɹˈɪʒmɪʧ",
    "Rinderknech": "ɹˈɪndəknɛʃ",
    "Rocha": "hˈɒʃə",
    "Royer": "ɹwajˈA",
    "Rublev": "ɹˈuːblɛf",
    "Safiullin": "safiˈʊlɪn",
    "Shapovalov": "ʃapɒvˈɑːlɒv",
    "Shevchenko": "ʃɛvʧˈɛnkQ",
    "Shimabukuro": "ʃˌiːmɑːbuːkˈuːɹQ",
    "Sonego": "sɒnˈɛɡQ",
    "Struff": "ʃtɹˈʊf",
    "Svajda": "svˈIdə",
    "Svrcina": "svɜːʧˈiːnə",
    "Tabilo": "tabˈiːlQ",
    "Tiafoe": "tiːˈɑːfQ",
    "Tien": "tˈiːɛn",
    "Tirante": "tɪɹˈantɛ",
    "Trungelliti": "tɹʊnʤɛlˈiːti",
    "Tsitsipas": "tsˈɪtsipas",
    "Ugo Carabelli": "ˈuːɡQ kaɹɑːbˈɛli",
    "Vacherot": "vaʃɹˈQ",
    "Vallejo": "bajˈɛhQ",
    "Van Assche": "van ˈas",
    "van de Zandschulp": "van də zˈandskʌlp",
    "Virtanen": "vˈɪɹtanɛn",
    "Vukic": "vˈuːkɪʧ",
    "Wawrinka": "vavɹˈɪŋkə",
    "Wong": "wˈɒŋ",
    "Zheng": "ʤˈʌŋ",
    "Zverev": "zvˈɛɹɛv",
}


def trimmed(audio: np.ndarray) -> np.ndarray:
    loud = np.flatnonzero(np.abs(audio) > SILENCE)
    if loud.size == 0:
        return audio
    end = min(loud[-1] + int(TAIL * SAMPLE_RATE), audio.size)
    return audio[loud[0] : end]


def normalized(audio: np.ndarray) -> np.ndarray:
    return audio * (0.9 / max(np.max(np.abs(audio)), 1e-6))


class Speaker:
    def __init__(self) -> None:
        self._pipelines = {}

    def say(self, voice: tuple[str, str], text: str, path: Path) -> None:
        language, name = voice
        if language not in self._pipelines:
            self._pipelines[language] = KPipeline(lang_code=language, repo_id="hexgrad/Kokoro-82M")
        parts = [audio for _, _, audio in self._pipelines[language](text, voice=name, speed=SPEED)]
        audio = normalized(trimmed(np.concatenate([np.asarray(part) for part in parts])))
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(path, audio, SAMPLE_RATE, format="OGG", subtype="VORBIS")
        print("wrote", path.relative_to(GAME))


def point_call(server: int, receiver: int) -> str:
    if server == receiver:
        return f"{POINTS[server].capitalize()} all."
    return f"{POINTS[server].capitalize()}, {POINTS[receiver]}."


def tiebreak_call(leader: int, trailer: int) -> str:
    if leader == trailer:
        return f"{NUMBERS[leader].capitalize()} all."
    return f"{NUMBERS[leader].capitalize()}, {NUMBERS[trailer]}."


def spoken_name(last_name: str) -> str:
    """The text Kokoro speaks for a last name: its phonemes if it needs them, else the spelling."""
    if last_name in PRONUNCIATIONS:
        return f"[{last_name}](/{PRONUNCIATIONS[last_name]}/)"
    return last_name


def player_names() -> dict[str, str]:
    """Last name of every player resource, by the resource's file name."""
    names = {}
    for path in sorted(PLAYER_DATA_DIR.glob("*.tres")):
        match = re.search(r'^last_name = "(.*)"$', path.read_text(), re.MULTILINE)
        names[path.stem] = match.group(1)
    return names


def make_calls(speaker: Speaker) -> None:
    """Speaks the calls and writes the calls resource."""
    calls = {}  # key -> clip file name

    def call(key: str, text: str) -> None:
        file_name = key.replace(" ", "_") + ".ogg"
        speaker.say(UMPIRE_VOICE, text, CALLS_DIR / file_name)
        calls[key] = file_name

    for server in range(4):
        for receiver in range(4):
            if (server, receiver) != (0, 0) and (server, receiver) != (3, 3):
                call(f"score_{server}-{receiver}", point_call(server, receiver))
    call("deuce", "Deuce.")
    call("advantage", "Advantage,")
    call("game", "Game,")
    for i, ordinal in enumerate(SET_ORDINALS):
        call(f"game_and_set_{i + 1}", f"Game and {ordinal} set,")
    call("game_set_and_match", "Game, set and match,")
    call("tiebreak", "Tie-break.")
    for leader in range(len(NUMBERS)):
        for trailer in range(leader + 1):
            if (leader, trailer) != (0, 0):
                call(f"tiebreak_{leader}-{trailer}", tiebreak_call(leader, trailer))
    call("let", "Let.")
    call("ready_play", "Ready? Play.")
    calls["fault"] = FAULT_CLIP
    write_resource(calls)


def make_names(speaker: Speaker) -> None:
    """Speaks the last name of every player."""
    for stem, last_name in player_names().items():
        speaker.say(UMPIRE_VOICE, spoken_name(last_name), NAMES_DIR / f"{stem}.ogg")


def main() -> None:
    parser = argparse.ArgumentParser(description="Speaks the umpire calls with Kokoro.")
    parser.add_argument(
        "--scores", action="store_true", help="only the calls (scores, deuce, ...) and the resource"
    )
    parser.add_argument("--names", action="store_true", help="only the players' names")
    args = parser.parse_args()
    everything = not args.scores and not args.names

    speaker = Speaker()
    if everything or args.scores:
        make_calls(speaker)
    if everything or args.names:
        make_names(speaker)


def write_resource(calls: dict[str, str]) -> None:
    """The calls resource (UmpireCalls) referring to the clips."""
    ids = {key: f"{i + 2}_call" for i, key in enumerate(calls)}
    lines = [
        '[gd_resource type="Resource" script_class="UmpireCalls" format=3]',
        "",
        '[ext_resource type="Script" path="res://scenes/match/umpire/umpire_calls.gd" id="1_script"]',
    ]
    for key, file_name in calls.items():
        lines.append(
            f'[ext_resource type="AudioStream" path="res://{SOUND_DIR}/calls/{file_name}" '
            f'id="{ids[key]}"]'
        )

    def ref(key: str) -> str:
        return f'ExtResource("{ids[key]}")'

    def dictionary(prefix: str) -> str:
        entries = ", ".join(
            f'"{key[len(prefix):]}": {ref(key)}' for key in calls if key.startswith(prefix)
        )
        return f"Dictionary[String, AudioStream]({{{entries}}})"

    sets = ", ".join(ref(f"game_and_set_{i + 1}") for i in range(len(SET_ORDINALS)))
    lines += [
        "",
        "[resource]",
        'script = ExtResource("1_script")',
        f"scores = {dictionary('score_')}",
        f"deuce = {ref('deuce')}",
        f"advantage = {ref('advantage')}",
        f"game = {ref('game')}",
        f"game_and_set = Array[AudioStream]([{sets}])",
        f"game_set_and_match = {ref('game_set_and_match')}",
        f"tiebreak = {ref('tiebreak')}",
        f"tiebreak_scores = {dictionary('tiebreak_')}",
        f"let = {ref('let')}",
        f"ready_play = {ref('ready_play')}",
        f"fault = {ref('fault')}",
        "",
    ]
    CALLS_RESOURCE.write_text("\n".join(lines))
    print("wrote", CALLS_RESOURCE.relative_to(GAME))


if __name__ == "__main__":
    main()
