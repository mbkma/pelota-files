"""Gives players the look their photos show, in their data of the game: their own body, the painted face, the
color of their skin (as a tint over the skin texture, from the first photo in player/faces/faces.json), and
optionally the colors of hair, beard and eyes from player/faces/colors.json. Everything else stays as it is.

Usage: python set_looks.py --photos <cache> --own <folder> --model face_landmarker.task name ...
Run it before photo_faces.py, which paints the face in that skin color, and again after a change of the photos.
"""

import argparse
import json
import os
import re

import cv2
import numpy as np
import photo_faces as faces

CHEEKS = [50, 280, 101, 330, 205, 425, 36, 266, 118, 347]
## How strong the muscles, the hair and the tan of arms and legs show, in colors.json and in the appearance
BODY_FIELDS = {"definition": "muscle_definition", "body_hair": "body_hair", "sun_tan": "sun_tan"}
## How much of the photo's color cast is the skin's, and the color most tints have
HUE_SHARE = 0.5
USUAL_HUE = np.array([1.03, 0.99, 0.98])
COLORS = os.path.join(faces.ROOT, "player", "faces", "colors.json")


def data_path(name):
    """The file with the appearance of player `name`."""
    own = os.path.join(faces.RESOURCES, "appearances", name + ".tres")
    return own if os.path.exists(own) else os.path.join(faces.RESOURCES, "data", name + ".tres")


def skin_tint(texture, photo, landmarks):
    skin = cv2.cvtColor(cv2.imread(os.path.join(faces.SKINS, texture + ".png")), cv2.COLOR_BGR2RGB)
    left, top, extent = (round(v * skin.shape[0]) for v in faces.RECT)
    crop = cv2.resize(skin[top : top + extent, left : left + extent], (256, 256))
    plain = np.median(crop[100:160, 60:120].reshape(-1, 3), 0)
    places = landmarks[CHEEKS, :2].round().astype(int)
    color = np.median([photo[y - 4 : y + 5, x - 4 : x + 5].reshape(-1, 3).mean(0) for x, y in places], 0)
    ratio = np.maximum(color / plain, 0.2)
    # A bright picture is no paler skin, and its light has a color of its own
    brightness = np.exp(np.log(ratio).mean())
    hue = (ratio / brightness) ** HUE_SHARE * USUAL_HUE ** (1.0 - HUE_SHARE)
    tint = hue * min(brightness, 0.95)
    # Skin is never bluer than its texture, however cold the light
    tint[1] = min(tint[1], tint[0] * 1.02)
    tint[2] = min(tint[2], tint[0], tint[1] * 1.03)
    return tint / max(tint.max(), 1.0)


def set_resource(text, key, kind, path):
    """Points the external resource `key` of the file `text` to `path` and the field to it."""
    line = '[ext_resource type="%s" path="%s" id="%s"]' % (kind, path, key)
    old = re.search(r'\[ext_resource [^\]]*id="%s"\]' % re.escape(key), text)
    if old:
        return text.replace(old[0], line)
    last = list(re.finditer(r"^\[ext_resource .*\]$", text, re.M))[-1]
    return text[: last.end()] + "\n" + line + text[last.end() :]


def set_field(text, field, value):
    """Sets `field` of the appearance."""
    for section in re.finditer(r"(\[(?:sub_resource[^\]]*|resource)\]\nscript = ExtResource\(\"([^\"]+)\"\)\n)((?:(?!\n\[).)*)", text, re.S):
        if re.search(r'path="res://scenes/player/player_appearance.gd" id="%s"' % re.escape(section[2]), text):
            break
    else:
        raise AssertionError("no appearance")
    body = section[3]
    if re.search(r"^%s = " % field, body, re.M):
        body = re.sub(r"^%s = .*$" % field, lambda _: "%s = %s" % (field, value), body, flags=re.M)
    else:
        body = "%s = %s\n%s" % (field, value, body)
    return text[: section.start(3)] + body + text[section.end(3) :]


def color_text(color):
    return "Color(%s, 1)" % ", ".join("%.3f" % v for v in color)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--photos", required=True)
    parser.add_argument("--own", default="")
    parser.add_argument("--model", required=True)
    parser.add_argument("--body-only", action="store_true", help="only the muscles, hair and tan of arms and legs")
    parser.add_argument("names", nargs="+")
    args = parser.parse_args()
    with open(os.path.join(faces.ROOT, "player", "faces", "faces.json")) as file:
        photos = json.load(file)
    colors = {}
    if os.path.exists(COLORS):
        with open(COLORS) as file:
            colors = json.load(file)
    landmarker = faces.Landmarker(args.model)
    for name in args.names:
        path = data_path(name)
        with open(path) as file:
            text = file.read()
        own = colors.get(name, {})
        for key, field in BODY_FIELDS.items():
            if key in own:
                text = set_field(text, field, "%g" % own[key])
        if args.body_only:
            with open(path, "w") as file:
                file.write(text)
            continue
        photo = faces.load_photo(photos[name][0], args.photos, args.own)
        landmarks = landmarker.find(photo)
        assert landmarks is not None, name
        texture = re.search(r"players/skin/(\w+)\.png", text)
        tint = own.get("skin") or skin_tint(texture[1] if texture else "light", photo, landmarks)
        text = set_resource(text, "face", "Texture2D", "res://assets/textures/players/faces/%s.png" % name)
        text = set_field(text, "face_texture", 'ExtResource("face")')
        text = set_field(text, "skin_tint", color_text(tint))
        for key in ("hair", "beard"):
            if key in own:
                text = set_field(text, key + "_color", color_text(own[key]))
        if "eyes" in own:
            text = set_resource(text, "eyes", "Texture2D", "res://assets/textures/players/eyes/%s.png" % own["eyes"])
            text = set_field(text, "eye_texture", 'ExtResource("eyes")')
        with open(path, "w") as file:
            file.write(text)
        # The body is in the player's data
        data = os.path.join(faces.RESOURCES, "data", name + ".tres")
        with open(data) as file:
            text = file.read()
        text = re.sub(
            r'\[ext_resource type="PackedScene"[^\]]*path="res://assets/models/players/[^"]*"( id="[^"]*")\]',
            lambda m: '[ext_resource type="PackedScene" path="res://assets/models/players/%s/%s.glb"%s]' % (name, name, m[1]), text)
        with open(data, "w") as file:
            file.write(text)
        print("%s: %s, tint %s" % (name, texture[1] if texture else "light", np.round(tint, 3).tolist()), flush=True)


if __name__ == "__main__":
    main()
    os._exit(0)  # MediaPipe does not shut down cleanly
