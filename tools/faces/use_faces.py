"""Gives the players' appearances in the game their painted faces (assets/textures/players/faces/<name>.png, see
photo_faces.py), and new pictures the import settings of the skin textures.

Usage: python use_faces.py [name ...]"""

import os
import re
import sys

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
GAME = os.path.normpath(os.environ.get("PELOTA_GAME", os.path.join(ROOT, "..", "pelota")))
FACES = os.path.join(GAME, "assets", "textures", "players", "faces")

names = sys.argv[1:] or sorted(f[:-4] for f in os.listdir(FACES) if f.endswith(".png"))
with open(os.path.join(FACES, "..", "skin", "light.png.import")) as file:
    settings = "[params]" + file.read().split("[params]", 1)[1]
for name in names:
    path = os.path.join(FACES, name + ".png.import")
    if not os.path.exists(path):
        with open(path, "w") as file:
            file.write('[remap]\n\nimporter="texture"\ntype="CompressedTexture2D"\n\n' + settings)
    folder = os.path.join(GAME, "scenes", "player", "resources")
    paths = [os.path.join(folder, kind, name + ".tres") for kind in ("appearances", "data")]
    path = next((p for p in paths if os.path.exists(p)), None)
    if path is None:
        print("NO APPEARANCE", name)
        continue
    with open(path) as file:
        text = file.read()
    if "players/faces/" in text:
        continue
    texture = '[ext_resource type="Texture2D" path="res://assets/textures/players/faces/%s.png" id="face"]\n' % name
    last = [m.end() for m in re.finditer(r"^\[ext_resource .*\]\n", text, re.M)][-1]
    text = text[:last] + texture + text[last:]
    # The appearance is the resource with the eyes or the hair color
    blocks = re.split(r"(?=^\[)", text, flags=re.M)
    index = next(i for i, block in enumerate(blocks) if re.search(r"^(eye_texture|hair_color) = ", block, re.M))
    blocks[index] = re.sub(r"^(eye_texture|hair_color) = ", r'face_texture = ExtResource("face")\n\g<0>', blocks[index], count=1, flags=re.M)
    with open(path, "w") as file:
        file.write("".join(blocks))
    print("FACE", name)
