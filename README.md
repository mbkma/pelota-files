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
| kit garments | `blender -b --python tools/blender/make_player_kit.py` | `player/kit/` (here) |
| - | `blender -b --python tools/blender/make_hair_textures.py` | `assets/textures/players/hair/` (strands and stubble) |
| MPFB textures | `blender -b --python tools/blender/make_player_textures.py` | `assets/textures/players/` |
| - | `python tools/blender/make_shoe_textures.py` | `assets/textures/players/kit/shoes_*.png` |
| - | `python player/kit/make_kit_logos.py` | `assets/textures/players/kit/logos/` |
| `player/player_djokovic.blend` (NLA tracks `g_*`) | `blender -b --python tools/blender/export_player_assets.py` | `assets/models/animations/base/base_animations.glb` |
| a filmed video | `tools/mocap/video_to_animation.sh` (GVHMR) | new action in `player/player_djokovic.blend` |
| `player/mocap/*.npz` | `tools/blender/build_player_animations.py` | the player's strokes and gestures (`g_*_built`) in `player/player_djokovic.blend` |
| `player/mocap/*.npz` | `tools/blender/build_footwork_animations.py` | the player's gaits (jog, run, shuffle, crossover, backpedal; `g_*_built`) in `player/player_djokovic.blend` |
| `player/mocap/*.npz` | `tools/blender/build_reaction_animations.py`, and `build_footwork_animations.py -- walk` | what the players do between the points (walk, reactions, handshake, bench, ball kids) in `player/between_points.blend`, exported to `assets/models/animations/between/` |
| - | `blender -b --python tools/blender/make_ritual_props.py` | `assets/models/trophy/`, `assets/models/props/hand_towel.glb` |
| MakeHuman's `teeth_base.obj` | `blender -b --python tools/blender/make_teeth.py` | `assets/models/props/teeth.glb` |
| `racket/textures/rk_mar_*.png` | `python racket/make_racket_designs.py` | `assets/models/racket/textures/designs/` |
| `sounds/umpire/` | kokoro TTS scripts | `assets/sounds/effects/umpire/` |
| `sounds/commentary/commentary.txt` (what the TV commentators say) | `sounds/commentary/make_commentary.py` (Qwen3-TTS) | `assets/sounds/commentary/`, `scenes/match/commentary/commentary_library.tres` |
| `sounds/freesound/sources/` (CC0 recordings, named by their number on freesound.org) | `sounds/freesound/make_sounds.py` | `assets/sounds/effects/ball/`, `steps/` and `crowd/` |
| `crowd/crowd-*.blend` | export to FBX, then the game's `crowd_baker.gd` | `scenes/environments/crowd/characters/` |
| the baked crowd, written out by the game's `crowd_refiner.gd` | `blender -b --python tools/blender/make_crowd_levels.py` (levels of detail, caps, sitting on the seat), then `crowd_refiner.gd` again | `scenes/environments/crowd/characters/` |
| - | `python court/props/make_towel_texture.py` | `assets/textures/props/us_open_towel.png` |

The Blender scripts need [MPFB](https://static.makehumancommunity.org/mpfb.html) with the MakeHuman
system assets. The players' hair, brows, beards, caps and headbands need no assets: they are made by
`tools/blender/head_sculptor.py` from the tables of `tools/blender/player_looks.py`. The shoes are built by `tools/blender/shoe_builder.py`, whose
UV layout `make_shoe_textures.py` paints on; the folds, seams and stitches of the shirt and the shorts come from
`cloth_details.py` (with `make_player_textures.py -- --cloth`). `make_shoe_textures.py`, `make_kit_logos.py` and
`make_racket_designs.py` only need Python with numpy and Pillow.

`archive/pelota-leftovers/` (not versioned) holds files moved out of the game's `assets/` that the
game does not load.

## Faces from photos

A player listed in `player/faces/faces.json` gets the shape of the head and the painted face (skin, brows, short beard) from
photos; the photos themselves are not in the repository. Take a frontal, neutral, evenly lit one. An entry is a `file` in a
folder of your own, or a `url` with the `box` around the face; `use` is `shape`, `paint` or `both`, and `forehead` corrects the
measured height of the forehead. Only publish faces painted from photos whose license allows it, and name them in the game's
`ATTRIBUTION.md`.

1. `pip install mediapipe opencv-python scipy` and download MediaPipe's `face_landmarker.task`;
2. `blender -b --python tools/blender/dump_heads.py -- <heads folder> <name>`;
3. `python tools/faces/photo_faces.py --heads <heads folder> --photos <cache folder> --own <your pictures> --model
   face_landmarker.task <name>` (`--debug <folder>` shows the head beside its photos);
4. `python tools/faces/use_faces.py <name>`, then `generate_players.py -- <name>`.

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
   player already turned needs `TURNS` (the printed `FACING` line shows the hips, the feet and where the hand
   moves: toward the net at contact) and `FROM_READY` (its way out of the ready stance);
4. export (`export_player_assets.py`; a new animation has to be listed in `player_assets.json`) and set
   the clip's source and markers in the game's `scenes/player/animations/base_animations_import.tres`. The strokes
   of Alcaraz, Shelton, Fils, Cobolli, Tiafoe, Fritz, Jodar and Dimitrov are sets of their own (`<player>_strokes.glb` with
   `<player>_strokes_import.tres`): export one with `-- <player>`; all clips in one set take too much memory. A new
   clip also goes into the game's `player_animations.tres`, both stroke selects of
   `player_animation_tree.tres` and, with its stroke types, the `stroke_clips` of `model.tscn`.

Further versions of a stroke are named `<player>_<stroke>_2`, `_3` and entered in `VERSION_CAPTURES` (and
`VERSION_SERVES`, `VERSION_PINPOINT_STEPS`). They are built into `player/stroke_versions.blend`, a small file of its own
(`make_animation_file.py`): run the build script with that file. It also holds all strokes of Auger-Aliassime and
de Minaur. Its sets are `stroke_versions`, `auger` and `deminaur`. In the game, the clips of a second version have the
`version` 1 in the player's stroke style, and the serve's bounce goes into `version_bounces`. The returns are only built
for the first version.

End a clip (`CAPTURES`) before the video cuts to the next shot, or the player jumps at the end of the stroke.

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
in (`return_*`, `WAITS`) and the bounces on the toes (`return_hop`, `rally_hop`, `HOPS`) are built from Medvedev shifting the
weight from foot to foot before a return (`player/mocap/medvedev_wait_1.npz`).
Which one a player has is its `return_style` in the game (`scenes/player/resources/return_styles`).

The walk is two steps of Djokovic strolling back after a point (`player/mocap/djokovic_walk_2.npz`), with the
hips riding on the standing leg and the constant lean to one side taken out (`WALK` in
`build_footwork_animations.py`). Captures hold the shoulders pulled up: `hang_shoulders()` of `motion_rig.py` lets
them hang in the walk, the reactions, the ball bounce and the start of a serve.

What the players do between the points lives in a small file of its own, `player/between_points.blend`
(started with `make_animation_file.py`): `player_djokovic.blend` takes 6 GB of memory to open. Build and export with

    blender -b --factory-startup player/between_points.blend --python tools/blender/build_reaction_animations.py -- [name ...] --save
    blender -b --factory-startup player/between_points.blend --python tools/blender/build_footwork_animations.py -- walk --save
    blender -b --python tools/blender/export_player_assets.py -- between_points

The clips are listed in the game's `between_points_import.tres`. Most reactions take only the trunk, the head and the
arms from the capture; the legs stand or walk on by themselves. The handshake comes from the
[CMU motion capture database](http://mocap.cs.cmu.edu) (subject 18, trial 1), converted with `tools/mocap/bvh_to_npz.py`.
The poses of the ball kids are not captured but keyed (`POSED`).

GVHMR needs 6 GB: run nothing else that is large beside it.

The other straight gaits (jog, run and the backpedals) are not captured: `gait_curves.py` builds them from the
joint angles measured in gait labs, with even, level steps and the player's own racket carry. The shuffle and the
crossover are single step cycles of match footage (a static court-level camera), listed in `GAITS` of
`build_footwork_animations.py`. The printed cycle time and speed go into `base_animations_import.tres`, and the
speed is the clip's place in the blend spaces of `player_animation_tree.tres`. The ready stance, the split
step and the returns stand in the captured stance of a returner (`STANCE` in `build_player_animations.py`),
the ball bounce is one bounce of Djokovic's (`BOUNCE`).
