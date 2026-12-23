# Shared setup of the player scripts in this folder: enables MPFB (the MakeHuman add-on for
# Blender, see https://static.makehumancommunity.org/mpfb.html) and finds the folders the scripts
# read and write.

import os

import addon_utils
import bpy

MPFB_MODULE = "bl_ext.blender_org.mpfb"
## Root of the pelota-files repository (the sources)
FILES_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", ".."))
## Root of the game's Godot project, which the generated assets are written into: the pelota
## repository next to pelota-files, or $PELOTA_GAME
PROJECT_ROOT = os.path.normpath(os.environ.get("PELOTA_GAME", os.path.join(FILES_ROOT, "..", "pelota")))
## Source files of the players (presets, kit garments)
PLAYER_FILES = os.path.join(FILES_ROOT, "player")
PRESETS_DIR = os.path.join(PLAYER_FILES, "presets")
KIT_DIR = os.path.join(PLAYER_FILES, "kit")


def enable_mpfb():
    """Enables MPFB; fails if it is not installed or its system assets are missing."""
    addon_utils.enable(MPFB_MODULE, default_set=True)
    assert MPFB_MODULE in bpy.context.preferences.addons, (
        "MPFB is not installed: install it in Blender (Edit > Preferences > Get Extensions)"
    )
    from bl_ext.blender_org.mpfb.services.assetservice import AssetService

    assert AssetService.system_assets_pack_is_installed(), (
        "The MakeHuman system assets are not installed: in the MPFB panel, Settings > Assets, "
        "install makehuman_system_assets_cc0.zip"
    )


def empty_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
