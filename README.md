# pelota-files

Sources and generators for the assets of [pelota](https://github.com/mbkma/pelota). Nothing here is
loaded by the game: every generator writes its output into the game's project (`../pelota`, or
`$PELOTA_GAME`), where it is committed. The game runs without this repository.

Clone it next to the game (`git lfs install` first, the `.blend` files are in Git LFS):

```
pelota/          the game (Godot project)
pelota-files/    this repository
```

| Source | Generator | Output in the game |
| --- | --- | --- |
| `player/presets/*.json` (MPFB humans: body and face), `tools/blender/player_looks.py` (hair, brows, beard, headwear), `player/kit/` | `blender -b --python tools/blender/generate_players.py [-- name ...]` | `assets/models/players/<name>/<name>.glb` |
| photos of the players, listed in `player/faces/faces.json` | `tools/faces/photo_faces.py` | `player/faces/<name>.npz` (here: the shape of the head), `assets/textures/players/faces/<name>.png` |
| `player/kit_patterns/` (shirt, shorts), the other garments from code | `blender -b --python tools/blender/make_player_kit.py [-- garment ...]` | `player/kit/` (here) |
| - | `blender -b --python tools/blender/make_hair_textures.py` | `assets/textures/players/hair/` (strands and stubble) |
| MPFB textures | `blender -b --python tools/blender/make_player_textures.py` | `assets/textures/players/` |
| - | `python tools/blender/make_shoe_textures.py` | `assets/textures/players/kit/shoes_*.png` |
| - | `python player/kit/make_kit_logos.py` | `assets/textures/players/kit/logos/` |
| `player/player_djokovic.blend` (NLA tracks `g_*`) | `blender -b --python tools/blender/export_player_assets.py` | `assets/models/animations/base/base_animations.glb` |
| a filmed video | `tools/mocap/video_to_animation.sh` (GVHMR) | new action in `player/player_djokovic.blend` |
| `player/mocap/*.npz` | `tools/blender/build_player_animations.py` | the player's strokes and gestures (`g_*_built`) in `player/player_djokovic.blend` |
| `player/mocap/*.npz` | `tools/blender/build_footwork_animations.py` | the shuffles and crossovers (`g_*_built`) in `player/player_djokovic.blend`; walk, jog, run and the backpedals in `player/between_points.blend` |
| `player/mocap/*.npz` | `tools/blender/build_reaction_animations.py`, and `build_footwork_animations.py -- walk jog run walk_backward run_backward` | the straight gaits and what the players do between the points (reactions, handshake, bench, the ball from the pocket, ball kids) in `player/between_points.blend`, exported to `assets/models/animations/between/` |
| - | `blender -b --python tools/blender/make_ritual_props.py` | `assets/models/trophy/`, `assets/models/props/hand_towel.glb` |
| MakeHuman's `teeth_base.obj` | `blender -b --python tools/blender/make_teeth.py` | `assets/models/props/teeth.glb` |
| - | `python racket/make_rackets.py [design ...]` (after photos of the real ones) | `assets/models/racket/*.obj`, `assets/models/racket/textures/` |
| - | `python bag/make_bags.py [design ...]` | `assets/models/bag/` |
| `player/faces/blends.json` | `python tools/faces/blend_faces.py` | faces for the bodies many players share: `player/faces/generic_*.npz` (here), `assets/textures/players/faces/plain/` |
| the head data of `dump_heads.py` for `default` | `python tools/skin/make_body_details.py <default.npz>` | `assets/textures/players/skin/muscles_normal.png`, `body_marks.png`, `body_hairs.png` |
| `sounds/umpire/` | kokoro TTS scripts | `assets/sounds/effects/umpire/` |
| `sounds/commentary/commentary.txt` (what the TV commentators say) | `sounds/commentary/make_commentary.py` (Qwen3-TTS) | `assets/sounds/commentary/`, `scenes/match/commentary/commentary_library.tres` |
| `sounds/coach/coach.txt` (what the coach of the tutorial says, in four languages) | `sounds/coach/make_coach.py` (Qwen3-TTS) | `assets/sounds/coach/<language>/` |
| `sounds/ui/sources/` (button clicks of Kenney's UI SFX Set, CC0) | `sounds/ui/make_ui_sounds.py` | `assets/sounds/effects/ui/` |
| `sounds/effects/sources/` (recordings from freesound.org, listed in `sounds/effects/SOURCES.md`) | `sounds/effects/make_sounds.py` | `assets/sounds/effects/strokes/`, `grunts/`, `ball/`, `steps/`, `crowd/` and `surroundings/` |
| `crowd/crowd-*.blend` | export to FBX, then the game's `crowd_baker.gd` | `scenes/environments/crowd/characters/` |
| the baked crowd, written out by the game's `crowd_refiner.gd` | `blender -b --python tools/blender/make_crowd_levels.py` (levels of detail, caps, sitting on the seat), then `crowd_refiner.gd` again | `scenes/environments/crowd/characters/` |
| - | `python logos/make_tour_logos.py <pelota folder>` | `scenes/environments/us_open/tour_logos.png`, `scenes/environments/venues/*/boards.png` |
| - | `python court/make_clay_marks.py` | `assets/textures/court/clay_marks.png` and `clay_marks_normal.png` |
| - | `python court/props/make_towel_texture.py` | `assets/textures/props/us_open_towel.png`, `scenes/environments/venues/*/towel.png` |

The Blender scripts need [MPFB](https://static.makehumancommunity.org/mpfb.html) with the MakeHuman
system assets. The players' hair, brows, beards, caps and headbands need no assets: they are made by
`tools/blender/head_sculptor.py` from the tables of `tools/blender/player_looks.py`. The shoes are built by `tools/blender/shoe_builder.py`, whose
UV layout `make_shoe_textures.py` paints on; the folds, seams and stitches of the shirt and the shorts come from
`cloth_details.py` (with `make_player_textures.py -- --cloth`). `make_shoe_textures.py` and `make_kit_logos.py` only
need Python with numpy and Pillow, `make_rackets.py` and `make_bags.py` also OpenCV.

## Clothes

The shirt and the shorts are cloth. `make_player_kit.py` drapes their patterns over the default body with Blender's cloth
solver (`cloth_drape.py`; how wide, stiff and heavy the cloth is stands in `DRAPED`), which takes about two minutes. MPFB
then fits them to every body, where `cloth_fit.py` cuts the legs of the shorts (`LEG_LENGTH`, `LEG_EASE`), lays their back
on the seat (`rested_on_seat`), pulls the cloth between the legs taut (`stretched`), takes the shirt in to the body
(`SHIRT_EASE`), and gives both the weights of the skin under them and chains of cloth bones along the hems and the
sleeves. The front of the shirt hangs from the waist and the back from the hips (`SHIRT_PARENTS`). The body stays whole: its vertex colors say how deep it lies under the shirt (blue) and the shorts (alpha), and the
skin's shader draws it behind them while they are worn (`wears_shirt` of the player model). The vertex colors of the
garments say where the skin is under them, for soaked cloth to stick to it. The game hangs the chains with a
`SpringBoneSimulator3D` (`ClothBones` in `scenes/player/model.tscn`), whose capsules it measures on the skin of every body it
imports (`scenes/player/rig/body_capsule.gd`): the hips, the belly, the seat, the thighs and the arms. How big the seat of a
player is stands in `PLAYER_SEATS` of `player_looks.py`. After a change to a garment run `make_player_kit.py`,
`make_player_textures.py -- --kit` and `generate_players.py`, in this order.

## Ball kids

The ball kids are children's bodies of MPFB, the boys `kid_a` to `kid_c` and the girls `kid_d` to `kid_f`, made like the players
by `generate_players.py`. Their age and size are in the presets (`age`: 0.19 is a child of ten, 0.5 a grown-up), their hair in
`player_looks.py`. They have no athlete's build, and a skin and a face of their own (`make_kid_skin` and `make_kid_face` in
`make_player_textures.py`), plain under the clothes. A ponytail is the `tail` of a hair style; it hangs on a chain of bones like the cloth's
(`hang_tail` in `cloth_fit.py`), which the game swings.

`archive/pelota-leftovers/` (not versioned) holds files moved out of the game's `assets/` that the
game does not load.

## Faces from photos

A player listed in `player/faces/faces.json` gets the shape of the head and the painted face (skin, brows, short beard) from
photos; the photos themselves are not in the repository. Take a frontal, neutral, evenly lit one. An entry is a `file` in a
folder of your own, or a `url` with the `box` around the face; `use` is `shape`, `paint` or `both`, and `forehead` corrects the
measured height of the forehead. `mouth: false` is for a laughing or open mouth, and `soften: [<plain face>, <share>]` for a photo
in hard light: the light comes from that face of `blend_faces.py` and only the share of the features from the photo. Only publish faces painted from photos whose license allows it, and name them in the game's
`ATTRIBUTION.md`.

1. `pip install mediapipe opencv-python scipy` and download MediaPipe's `face_landmarker.task`;
2. `blender -b --python tools/blender/dump_heads.py -- <heads folder> <name>`;
3. `python tools/faces/photo_faces.py --heads <heads folder> --photos <cache folder> --own <your pictures> --model
   face_landmarker.task <name>` (`--debug <folder>` shows the head beside its photos);
4. `generate_players.py -- <name>`.

Before step 3, `python tools/faces/set_looks.py --photos ... --own ... --model ... <name>` gives the player their body, the
tint of their skin and what `player/faces/colors.json` says (hair, eyes, muscles, body hair, tan). How strong the legs and
arms are is in `PLAYER_BUILDS` of `player_looks.py`.

## How good each player looks

How much of a player is their own, from best to worst (December 2026, 131 players). The tiers follow from what each
player is made of: they do not say how well a player plays, and nobody has judged every result by eye.

| Tier | Players | Animations | Face | Body |
| --- | --- | --- | --- | --- |
| **1. Complete** | 7 | all strokes their own, volleys not needed; two or more versions of most main ones | painted from sharp close-ups | own |
| **2. Own strokes, sharp face** | 13 | own forehand, backhand and serve; slice or drop shots borrowed | painted from sharp close-ups | own |
| **3. Own strokes, soft face** | 21 | own forehand, backhand and serve; some also the slice and the backhand drop shot | painted from small pictures, mostly one headshot of 300 x 300 | own |
| **4. Own looks only** | 72 | another player's | own, quality varies (see below) | own |
| **5. Stand-in** | 18 | another player's | mixed from other faces, shared | shared `generic_*` |

"Main strokes" are the forehand, the backhand and the serve. An own body is a model with the player's hair, beard and headwear
and one of four builds (`BUILDS` in `player_looks.py`); a few players also have their own seat (`PLAYER_SEATS`).

**Tier 1:** Sinner, Zverev, Alcaraz, Shelton, Medvedev, Djokovic, Mensik. Volleys do not count, and neither does the forehand drop
shot, which is derived from the forehand volley: Mensik borrows both from Zverev.

**Tier 2:** Auger-Aliassime, Tiafoe, Fritz, Jodar, Lehecka, Tien, Nakashima (only one serve), and with one version of
each stroke Nadal, Fonseca, Michelsen, Moutet, Dimitrov, Korda. Auger-Aliassime and Jodar only lack a backhand drop shot, which
can be derived from their own slice. All own strokes of Jodar and of these six are complete
strokes (see "Motion capture from video"), the best kind there is. In tier 1 one of the two or more versions of each backhand is
such a complete stroke, and one of each forehand but Sinner's and Medvedev's; most other strokes still take their
follow-through or wrist from another player.

**Tier 3:** Cobolli, de Minaur, Fils (only one serve), Vacherot, Paul, Francisco Cerundolo, Federer (one version of each stroke), and with
one version of each stroke, all complete strokes: Bublik, Rublev, Ruud, Musetti (with his own slice), Khachanov, Mannarino,
Wawrinka, Shapovalov, Tsitsipas, Giron, Berrettini, Hurkacz, Norrie, van de Zandschulp.

**Tier 4**, by the photo behind the face:

- *Sharp close-up* (4): Sonego, Fearnley, Virtanen, Mpetshi Perricard.
- *Small headshot* (35): Blockx, Tabilo, Etcheverry, Humbert, Rinderknech, Fery, Arnaldi, Bergs, Merida, Van Assche, Halys,
  Collignon, Borges, Vallejo, Baez, Tirante, Juan Manuel Cerundolo, Hanfmann, Griekspoor, Struff, Faria, Kecmanovic, Marozsan, Quinn,
  Altmaier, Kopriva, Diaz Acosta, Landaluce, Machac, Ugo Carabelli, Safiullin, Svajda, Hijikata, Bellucci, Atmane.
- *Photo in hard light* (33), partly covered by a mixed face (`soften`), so the least like the player: Darderi, Davidovich Fokina,
  Buse, Navone, Gea, Burruchaga, Duckworth, Carreno Busta, Droguet, Jacquet, Medjedovic, Cilic, Kovacevic, Molcan, Gaston,
  Trungelliti, Zheng, de Jong, Prizmic, Walton, Wong, Dzumhur, Damm, Shimabukuro, Wu, Piros, Heide, O'Connell, Kypson, Mejia,
  Nava, Basilashvili, Comesana.

Dimitrov's one-handed backhand is his own; all players of tiers 4 and 5 with a one-handed backhand swing it.

**Tier 5:** Munar, Majchrzak, Choinski, Bonzi, Bu, Samuel, Brooksby, Royer, Rocha, Harris, Shevchenko, Sweeny, Vukic, Ofner,
Diallo, Mochizuki, Svrcina, Dellien.

**The same for everyone:** the walk, the run and the footwork, the smash, the strokes on the run (one-handed
backhands aside) and the reactions between the points.

**Moving a player up:**

- 5 to 4: a frontal photo in even light, then "Faces from photos";
- within 4, and 3 to 2: a sharp close-up for `paint`, the headshot only for `shape`;
- 4 to 3 or 2: capture the forehand, the backhand and the serve, then "Motion capture from video";
- 2 to 1: capture the slice as well and derive the backhand drop shot from it (`DERIVED`); volleys are not needed.

Whose strokes a player swings is the `stroke_style` in the game's `scenes/player/resources/data/<name>.tres` (none: Djokovic's).
Move a player here when their sources change.

## TV commentary

`sounds/commentary/commentary.txt` is the script of the two commentators: the remarks by event of the
match, and the stories, for any match and by player. Its head explains the format. The stories are about
real people: check the facts, and write nothing that a next season can make wrong.
`make_commentary.py` speaks it with [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) (Apache 2.0), using two
voices that come with the model (not those of real commentators), and writes the library the game loads.

1. Make an environment with Python 3.12 and `pip install qwen-tts faster-whisper` (with PyTorch's CPU build),
   and download `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice` from Hugging Face (4.5 GB).
2. `python make_commentary.py --model <folder of the model>` speaks the lines and names that have no clip yet.
   It runs on the CPU in about 4 GB of memory; everything anew takes one to two hours, a few lines some minutes.
3. `python make_commentary.py --check` lists the clips that whisper and, by transcribing them, those that do not say their text. Delete
   such a clip and run step 2 again with another `--seed`.

A new player in the game needs step 2 for the name (without it the commentators do not say it). A name the model
misreads is written as it sounds in `SPELLINGS`; delete its clips to speak it anew.

The coach of the tutorial works the same way with `sounds/coach/make_coach.py` and its `coach.txt`. Every line is
a file of its own, `assets/sounds/coach/<language>/<id>.ogg`: for other voices only replace the files. A line
missing in a language is heard in English.

## Motion capture from video

The player strokes (from `player/mocap/`, built into `g_*_built` in `player/player_djokovic.blend`) are captured from slow motion
video with [GVHMR](https://github.com/zju3dv/GVHMR) (in `~/opt/GVHMR`, with its checkpoints and the
SMPL/SMPL-X body models, which need a registration). Without an NVIDIA GPU it runs on the CPU
(`tools/mocap/gvhmr_cpu.py`, a few minutes per second of video). For a clip:

1. cut the stroke from a static (or slowly panning) camera, from the ready position to the recovery,
   and run GVHMR on it (`video_to_animation.sh` does all steps; `-s` for a static camera);
2. convert the result with `tools/mocap/gvhmr_to_npz.py --fps <real frame rate>`. When the slow
   motion factor is unknown, `tools/mocap/motion_fps.py` estimates it (from airborne phases, or the
   racket wrist's top speed). A video slowed down by repeating its frames moves in steps: give the clip
   with `--video`, which keeps one frame of each repeated picture, and the rate it was filmed at as `--fps`;
   The repeats tell that rate: a video that shows every picture `n` times runs `n` times slower than one that shows
   it once, so 30 fps with every picture four times is a 30 fps film at a quarter of its speed, and 60 fps with every
   picture ten times a 60 fps film at a tenth;
3. copy the `.npz` to `player/mocap/` and enter it in the tables of
   `tools/blender/build_player_animations.py`: the clip's frames and, best taken from the video, the
   `swing` (racket farthest back) and `hit` (ball on the strings) times. Then build all animations:
   `blender -b --factory-startup player/player_djokovic.blend --python tools/blender/build_player_animations.py -- --save`.
   The capture shows neither the wrist nor the racket. `tools/mocap/track_racket.py <stroke> --overlay <folder>` tracks
   the racket in the video, works out how it was held in every frame and writes `player/mocap/rackets/`: with that the
   build gives the player's wrist its own lag, whip and finish. Look at the pictures it draws (yellow: found, orange:
   guessed). Strokes without it are keyed by `RACKET_SWINGS`. Run it before the build, and again when `TURNS`
   or `hit` change much. The build also makes the clips for higher and lower balls,
   the returns, the split step, the ready stance and the ball bounce (`g_*_built`);
   A stroke of a certain player is named `<player>_<stroke>`, one in a closed stance `<stroke>_closed`; both have
   the racket swing and heights of `<stroke>`. A capture that begins with the
   player already turned needs `TURNS`, before its racket is tracked (the printed `FACING` line shows the hips, the feet and where the hand
   moves: toward the net at contact) and `FROM_READY` (its way out of the ready stance);
4. export (`export_player_assets.py`; a new animation has to be listed in `player_assets.json`) and set
   the clip's source and markers in the game's `scenes/player/animations/base_animations_import.tres`. The strokes
   of every player but Djokovic, whose strokes are in the base set, are sets of their own (`<player>_strokes.glb` with
   `<player>_strokes_import.tres`): export one with `-- <player>`; all clips in one set take too much memory. A new
   clip also goes into the game's `player_animations.tres`, both stroke selects of
   `player_animation_tree.tres` and, with its stroke types, the `stroke_clips` of `model.tscn`.

The joints of a captured back and foot lie elsewhere than the rig's, which kinks the lower back and bends the shoes in the
sets. The game's import (`player_animations_import.gd`) sets that right for all clips alike: the back is one curve between
the pelvis and the chest, and the toes stay in line with the foot. Do not correct single clips or players for it.

Further versions of a stroke are named `<player>_<stroke>_2`, `_3` and entered in `VERSION_CAPTURES` (and
`VERSION_SERVES`, `VERSION_PINPOINT_STEPS`). They are built into `player/stroke_versions.blend`, a small file of its own
(`make_animation_file.py`): run the build script with that file. It also holds all strokes of Auger-Aliassime and
de Minaur. Its sets are `stroke_versions`, `auger` and `deminaur`. In the game, the clips of a second version have the
`version` 1 in the player's stroke style, and the serve's bounce goes into `version_bounces`.

Newer captures are entered in `SECOND_VERSION_CAPTURES` (and `SECOND_VERSION_SERVES`) and are built into
`player/stroke_versions_2.blend`, which only holds the rig and these strokes: a build or an export takes seconds. Name the strokes
after `--save` to build just those. `DERIVED` strokes are built in the file of the stroke they come from.

**Complete strokes** (`COMPLETE_CAPTURES`, `COMPLETE_SERVES`, built into `player/complete_strokes.blend`, the set `complete`) are the best
ones: nothing in them is borrowed from another player, neither the way of the racket nor the wrist nor the follow-through. A
capture qualifies when its video shows the whole stroke from the ready stance to the recovery, with the whole body in the
picture all the time (a head cut off for a moment puts the hands too low), from a still camera, and with a racket sharp enough
that `track_racket.py` finds it in nearly every picture. Films of practice sessions at 60 fps from beside the court are the
best source, better than most slow motion. To replace a stroke by a better capture, take its entry out of the old
table and its clips out of the old set in `player_assets.json` and out of that set's `*_import.tres` in the game: a clip
listed twice is imported twice. Where the racket is lost for a moment, name the stroke in `WRIST_MODELS`. Such a serve ends at
`SERVE_ENDS`, some 0.3 s after the back foot has come down: the game leaves a clip 0.2 s before its end, and a serve
that ends earlier stops on one leg.

`SECOND_COMPLETE_CAPTURES` and `SECOND_COMPLETE_SERVES` go on with them in `player/complete_strokes_2.blend`, exported as four
sets, `complete_2` to `complete_5`: all clips at once need too much memory. Their videos often show a whole run-up, which is
shortened to `MAX_RUN_UP`, since the game's own steps bring the player to the ball. An entry in `WRIST_MODELS` can name the time up
to which the wrist follows the model.

Before capturing, check that a "backhand" is no slice, that the tracker follows the player and not somebody behind them, and find the
contact in enlarged pictures: two frames off bend the wrist, and the sound of the ball can be heard from another court.
Check the clip's shape, too: a picture cut to another aspect ratio gives a wrong body.

Look at every new stroke from two sides, from behind and from beside: one camera cannot tell a racket behind the head from one in
front of the face. `track_racket.py` knows that a two-handed backhand ends behind the head (`FINISH`); enter in `FINISHES` when the
racket is there by the video, or `None` for a player who finishes beside or in front of the body. The build moves the hands back
for it where the capture left them in front of the face (`_finish_behind`).

Keep each of these files below some 150 strokes: Blender needs 3.5 GB to open 180. `complete_strokes_2.blend` is full: begin
a new one for the next strokes. To build a few strokes again, name them with their `_down` and `_up` versions after `--save`.

**Running strokes** (`RUNNING`, the player `running`) are hit without stopping. The camera follows such a player, so convert them with
`gvhmr_to_npz.py --level <seconds>`, which keeps the feet at the height of the ground; the build then lets the player run on the
spot, as the game moves them. In the game they are clips with the stance `RUNNING` in `model.tscn`, swung by everyone; players
with `one_handed_backhand` in their stroke style leave out the two-handed one.

`DEFENCE_CAPTURES` are further running strokes for everyone, with the stop, the push-off and the way back of a player who stretched
for the ball (`recovery_time` of their clips in the game). They are built into `player/defence_strokes.blend`, which also holds the
loops of players waiting for a serve (`WAITS`) or hopping in a rally (`HOPS`) and the coach's easy feed from the hand
(`feed_forehand`; its marker `drop` in the game is where the hand lets go of the ball), and exported as the set `defence`:

    blender -b --factory-startup player/defence_strokes.blend --python tools/blender/build_player_animations.py -- --save [name ...]
    blender -b --python tools/blender/export_player_assets.py -- defence

- Only use video with at least 60 different pictures per second.
- A camera that stands still but turns and zooms: `tools/mocap/pan_rotation.py` works out its rotation for GVHMR.
- Convert with `--level 0.2` (`recover_backhand_1`: `0.1`, a slide) and compare the height of the feet with the video: a longer time
  leaves the player floating after a jump.
- Where the racket is only a blur, `SHAFTS` in `track_racket.py` takes its direction as seen in the video. If the forearm turns
  by more than about 200 degrees, the racket was taken past the wrong side of the arm: change the direction's depth.
- `KNEES_SHARES` has the strokes that are hit so low in the knees that the arms have to do more of a lower ball.

End a clip (`CAPTURES`) before the video cuts to the next shot, or the player jumps at the end of the stroke.

**Follow-through.** Record a stroke until the player is back in the ready position, about 1.1 s after contact. Most videos of
matches cut earlier: those strokes go on like the one in `FOLLOW_THROUGHS` of the same kind, whose video shows all of it, from
the pose most alike. `MODEL_CAPTURES` are captures only used for that, like an older one of Federer's serve that runs on until he
has landed. The way the player goes into the ball stays until `COME_BACK_FROM` after contact, so the weight goes
over onto the front foot; only then is it taken back.

Two kinds end sooner, and where the player is by then; the game lets them go on from there. Strokes in `AS_CAPTURED` stay the way
they were captured, without another player's follow-through, like Medvedev's forehand, which ends high over the head. Serves end
`SERVE_END` after contact, landed and with the racket down across the body, and come to rest over `SERVE_REST`.

**Slow-motion videos** show the racket best. The two-handed backhands of all players swing the racket like Djokovic's and the
one-handed ones like Federer's (`RACKET_REFERENCES`), as match footage is too blurred around contact; `OWN_RACKETS` lists strokes
that keep the racket of their own video. The videos repeat frames: cut the unique ones into a 60 fps clip first,
and give `gvhmr_to_npz.py` the rate at which the wrist of a groundstroke reaches about 8 to 10 m/s.

The track covers the whole clip, from the first picture to `WINDOW` after contact: where the racket is not seen the tracker
carries it on with the least turning of the wrist, and never rolls it over (`WRIST_TURN`, `FACE_TURN`, `WRIST_CALM`). An outline leaves open whether the racket leans toward the camera or
away: compare the finish with the video. `khachanov_forehand` keeps the track from before this, the new one ends wrong. A track
that ends in between makes the racket whip or stop where it goes over into another wrist.

**Heads.** A camera behind the player does not see the face, and the capture lets the head flick around: `HEAD_STEADY` takes out
every turn there and back that is shorter than half a second, and `HEAD_BACK` brings the eyes back to the net after contact.

**Wrists.** A racket tracked in a blurred video turns over in the air or goes the wrong way around the body. So from
the trophy position of a serve, and from the contact of a groundstroke, the wrist works as in the clearest video of the
stroke, relative to the player's own forearm (`WRIST_MODELS`). `CALM_WRISTS` lists forehands that take the whole wrist from
Djokovic's, because their own turned too much. A racket that would still cut through the body is led around it
(`clear_racket()` of `motion_rig.py`), and `FOLLOW_CUTS` leaves a capture early whose hands end up at the neck.

**One round movement.** What is left of hooks and jerks (from the tracks, the joins and the way around the body) is taken out
at the end (`_round_swing`): away from contact only slow waves stay in the swing, at contact it keeps all its quickness
(`SWING_CORE`, `SWING_WAVES`). Clips for high and low balls let the racket lean with the forearm where the wrist would have to
turn over otherwise (`RACKET_LEANS`). After a change, look at the swing path in the animation viewer: it has to be one round
curve at all three heights.

A server's feet stay planted until the take-off: in the platform stance both of them, in the pinpoint stance
(`PINPOINT_STEPS`: when the back foot moves, from the video) the front one, which the back one steps up to. Every serve
comes with a ball bounce (`<player>_serve_bounce`) in the same stance.

The capture keeps the feet on the ground, so the serve's jump is added from its take-off and landing times in
the video (`SERVES`). Strokes without usable footage are derived from another captured stroke of the same player
(`DERIVED`), with their own racket path: Djokovic's forehand drop shot, Sinner's backhand drop shot, and Zverev's
slice and drop shots.
The one-handed backhand (`dimitrov_backhand_one_handed`) is a stroke of its own: only the right hand swings it, and the
left hand lets go of the racket's throat at the start of the forward swing (`ONE_HANDED_THROAT_KEYS`). Its video's frame
rate is estimated (90 fps) from the wrist's speed.
Left-handed players (Shelton) are captured from mirrored video, as right-handers: the game mirrors every clip of a
left-handed player (`MirrorModifier`).

A server starts upright, on nearly straight legs with the feet close together, however low and wide it was captured
(`STAND_STRETCH`, `STAND_WIDTH`), and gets into the captured motion on its way to the toss. The loops a returner waits
in (`return_*`, `WAITS`) and the bounces on the toes in a rally (`rally_hop`, `HOPS`) are built from Medvedev shifting the
weight from foot to foot before a return (`player/mocap/medvedev_wait_1.npz`).
Which one a player has is its `return_style` in the game (`scenes/player/resources/return_styles`).

The backpedals come from optical motion capture with markers, the
[CMU motion capture database](http://mocap.cs.cmu.edu): `gait_strides.py` averages several strides of a take into one
even cycle, mirrors half of it onto the other side, sets the posture (`STRAIGHT_GAITS` in `build_footwork_animations.py`: the lean, how
far the feet are apart and the arms off the body), puts the shoes straight and plants the feet, whose way under the body gives the speed. Captures from video hold the shoulders pulled up: `hang_shoulders()` of `motion_rig.py` lets
them hang in the walk, the reactions, the ball bounce and the start of a serve.

What the players do between the points lives in a small file of its own, `player/between_points.blend`
(started with `make_animation_file.py`): `player_djokovic.blend` takes 6 GB of memory to open. Build and export with

    blender -b --factory-startup player/between_points.blend --python tools/blender/build_reaction_animations.py -- [name ...] --save
    blender -b --factory-startup player/between_points.blend --python tools/blender/build_footwork_animations.py -- walk jog run walk_backward run_backward shuffle_left shuffle_right crossover_left crossover_right --save
    blender -b --python tools/blender/export_player_assets.py -- between_points

The clips are listed in the game's `between_points_import.tres`. Most reactions take only the trunk, the head and the
arms from the capture; the legs stand or walk on by themselves. The handshake comes from the
[CMU motion capture database](http://mocap.cs.cmu.edu) (subject 18, trial 1), converted with `tools/mocap/bvh_to_npz.py`.
`hang_head` is from the
[100STYLE](https://doi.org/10.5281/zenodo.8127870) dataset (`Depressed_ID`; it must be credited, CC BY 4.0).
The poses of the ball kids and `take_ball`, the server taking a ball out of the pocket, are not captured but keyed (`POSED`).

GVHMR needs 6 GB: run nothing else that is large beside it.

The walk, the jog, the run, the shuffle and the crossover (a run sideways, the hips turned) are loops from
[Mixamo](https://www.mixamo.com) (FBX, 30 fps, not "In Place"), converted with `tools/blender/mixamo_to_npz.py`; the last two
are listed in `GAITS` of `build_footwork_animations.py`. The crossover's cycle time is entered longer and its speed lower than
recorded (the same stride), so that it takes over from the shuffle at 3.6 m/s. The printed cycle time and speed of a gait go into the game's import list
(`between_points_import.tres`), and the
speed is the clip's place in the blend spaces of `player_animation_tree.tres`. The ready stance and the split
step stand in the captured stance of a returner (`STANCE` in `build_player_animations.py`),
the ball bounce is one bounce of Djokovic's (`BOUNCE`).
