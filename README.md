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
