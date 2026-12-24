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
| kit garments | `blender -b --python tools/blender/make_player_kit.py` | `player/kit/` (here) |
| - | `blender -b --python tools/blender/make_hair_textures.py` | `assets/textures/players/hair/` (strands and stubble) |
| MPFB textures | `blender -b --python tools/blender/make_player_textures.py` | `assets/textures/players/` |
| `player/player_djokovic.blend` (NLA tracks `g_*`) | `blender -b --python tools/blender/export_player_assets.py` | `assets/models/animations/base/base_animations.glb` |
| a filmed video | `tools/mocap/video_to_animation.sh` (GVHMR) | new action in `player/player_djokovic.blend` |
| `player/mocap/*.npz` | `tools/blender/build_player_animations.py` | the player's strokes and gestures (`g_*_built`) in `player/player_djokovic.blend` |
| `player/mocap/*.npz` | `tools/blender/build_footwork_animations.py` | the player's gaits (walk, run, shuffle, crossover, backpedal; `g_*_built`) in `player/player_djokovic.blend` |
| `racket/textures/rk_mar_*.png` | `python racket/make_racket_designs.py` | `assets/models/racket/textures/designs/` |
| `sounds/umpire/` | kokoro TTS scripts | `assets/sounds/effects/umpire/` |
| `crowd/crowd-*.blend` | export to FBX, then the game's `crowd_baker.gd` | `scenes/environments/crowd/characters/` |

The Blender scripts need [MPFB](https://static.makehumancommunity.org/mpfb.html) with the MakeHuman
system assets. The players' hair, brows, beards, caps and headbands need no assets: they are made by
`tools/blender/head_sculptor.py` from the tables of `tools/blender/player_looks.py`.

`archive/pelota-leftovers/` (not versioned) holds files moved out of the game's `assets/` that the
game does not load.

## Motion capture from video

The player strokes (from `player/mocap/`, built into `g_*_built` in `player/player_djokovic.blend`) are captured from slow motion
video with [GVHMR](https://github.com/zju3dv/GVHMR) (in `~/opt/GVHMR`, with its checkpoints and the
SMPL/SMPL-X body models, which need a registration). Without an NVIDIA GPU it runs on the CPU
(`tools/mocap/gvhmr_cpu.py`, a few minutes per second of video). For a clip:

1. cut the stroke from a static (or slowly panning) camera, from the ready position to the recovery,
   and run GVHMR on it (`video_to_animation.sh` does all steps; `-s` for a static camera);
2. convert the result with `tools/mocap/gvhmr_to_npz.py --fps <real frame rate>`. When the slow
   motion factor is unknown, `tools/mocap/motion_fps.py` estimates it (from airborne phases, or the
   racket wrist's top speed);
3. copy the `.npz` to `player/mocap/` and enter it in the tables of
   `tools/blender/build_player_animations.py`: the clip's frames and, best taken from the video, the
   `swing` (racket farthest back) and `hit` (ball on the strings) times. Then build all animations:
   `blender -b --factory-startup player/player_djokovic.blend --python tools/blender/build_player_animations.py -- --save`.
   The capture shows neither the wrist nor the racket: `RACKET_SWINGS` there keys the racket (the lag and
   drop before contact, the brush up after it). The script also makes the clips for higher and lower balls,
   the returns, the split step, the ready stance and the ball bounce (`g_*_built`);
4. export (`export_player_assets.py`; a new animation has to be listed in `player_assets.json`) and set
   the clip's source and markers in the game's `scenes/player/animations/base_animations_import.tres`. A new
   clip also goes into the game's `player_animations.tres`, both stroke selects of
   `player_animation_tree.tres` and, with its stroke types, the `stroke_clips` of `model.tscn`.

The capture keeps the feet on the ground, so the serve's jump is added from its take-off and landing times in
the video (`SERVE_JUMP`). The forehand drop shot has no footage of its own: it is the forehand volley's body,
slowed down, with its own racket path.

The gaits are single step cycles of match footage (a static court-level camera), listed in `GAITS` of
`build_footwork_animations.py`. The printed cycle time and speed go into `base_animations_import.tres`, and the
speed is the clip's place in the blend spaces of `player_animation_tree.tres`. The ready stance, the split
step and the returns stand in the captured stance of a returner (`STANCE` in `build_player_animations.py`),
the ball bounce is one bounce of Djokovic's (`BOUNCE`).
