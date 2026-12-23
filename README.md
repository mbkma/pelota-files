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
| `player/presets/*.json` (MPFB humans), `player/kit/` | `blender -b --python tools/blender/generate_players.py [-- name ...]` | `assets/models/players/<name>/<name>.glb` |
| kit garments | `blender -b --python tools/blender/make_player_kit.py` | `player/kit/` (here) |
| MPFB textures | `blender -b --python tools/blender/make_player_textures.py` | `assets/textures/players/` |
| `player/player_djokovic.blend` (NLA tracks `g_*`) | `blender -b --python tools/blender/export_player_assets.py` | `assets/models/animations/base/base_animations.glb` |
| a filmed video | `tools/mocap/video_to_animation.sh` (GVHMR) | new action in `player/player_djokovic.blend` |
| `racket/textures/rk_mar_*.png` | `python racket/make_racket_designs.py` | `assets/models/racket/textures/designs/` |
| `sounds/umpire/` | kokoro TTS scripts | `assets/sounds/effects/umpire/` |
| `crowd/crowd-*.blend` | export to FBX, then the game's `crowd_baker.gd` | `scenes/environments/crowd/characters/` |

The Blender scripts need [MPFB](https://static.makehumancommunity.org/mpfb.html) with the MakeHuman
system assets and the community asset packs the presets use (e.g. the `culturalibre_*`, `cortu_*`
and `sonntag78_*` hair).

`archive/pelota-leftovers/` (not versioned) holds files moved out of the game's `assets/` that the
game does not load.

## Motion capture from video

The player strokes (`g_*_mocap` in `player/player_djokovic.blend`) are captured from slow motion
video with [GVHMR](https://github.com/zju3dv/GVHMR) (in `~/opt/GVHMR`, with its checkpoints and the
SMPL/SMPL-X body models, which need a registration). Without an NVIDIA GPU it runs on the CPU
(`tools/mocap/gvhmr_cpu.py`, a few minutes per second of video). For a clip:

1. cut the stroke from a static (or slowly panning) camera, from the ready position to the recovery,
   and run GVHMR on it (`video_to_animation.sh` does all steps; `-s` for a static camera);
2. convert the result with `tools/mocap/gvhmr_to_npz.py --fps <real frame rate>`. When the slow
   motion factor is unknown, `tools/mocap/motion_fps.py` estimates it (from airborne phases, or the
   racket wrist's top speed);
3. retarget it: `tools/blender/import_mocap_animation.py` with `--stroke serve|forehand|backhand|slice`,
   the clip's frames (`--start/--end`) and, best taken from the video, the `--swing` (racket farthest
   back) and `--hit` (ball on the strings) times. `--contact-height` makes the clips of the same stroke
   for higher and lower balls;
4. export (`export_player_assets.py`) and set the clip's source and markers in the game's
   `scenes/player/animations/base_animations_import.tres`.

