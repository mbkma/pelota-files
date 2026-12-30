"""Faces of nobody in particular, for the bodies many players share (generic_*): the shapes and the painted faces
of several players (player/faces/blends.json) mixed evenly, so none of them can be made out.

The painted face is stored as how much lighter or darker than the skin it is (half of it, so 0.5 is the skin's own
color), so it goes with every skin tone: <game>/assets/textures/players/faces/plain/<name>.png, used by
PlayerAppearance.plain_face_texture, and the shape by generate_players.py: player/faces/<name>.npz.

Usage: python blend_faces.py [name ...], after photo_faces.py
"""

import json
import os
import sys

import cv2
import numpy as np
import photo_faces as faces

## Mixing evens out the features, which this makes up for
CONTRAST, SHAPE = 1.2, 1.3
SIZE = 512


def linear(colors):
    return (np.asarray(colors, np.float32) / 255.0) ** 2.2


def ratio_to_skin(name):
    """How light the painted face of `name` is against their skin (logarithm of the linear colors), and its alpha."""
    painted = cv2.imread(os.path.join(faces.GAME, "assets", "textures", "players", "faces", name + ".png"), cv2.IMREAD_UNCHANGED)
    painted = cv2.resize(painted, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    skin, tint = faces.appearance_skin(name)
    left, top, extent = (round(v * skin.shape[0]) for v in faces.RECT)
    # Without the pores of the skin texture, which show through in the game
    base = cv2.GaussianBlur(cv2.resize(skin[top : top + extent, left : left + extent], (SIZE, SIZE), interpolation=cv2.INTER_AREA), (0, 0), 12.0)
    ratio = np.log(linear(painted[..., 2::-1]) + 0.004) - np.log(linear(base) * tint**2.2 + 0.004)
    return ratio, painted[..., 3] / 255.0


def main():
    folder = os.path.join(faces.ROOT, "player", "faces")
    with open(os.path.join(folder, "blends.json")) as file:
        blends = json.load(file)
    output = os.path.join(faces.GAME, "assets", "textures", "players", "faces", "plain")
    os.makedirs(output, exist_ok=True)
    for name in sys.argv[1:] or blends:
        ratios, alphas = zip(*map(ratio_to_skin, blends[name]))
        weights = np.stack(alphas)[..., None] + 1e-4
        ratio = (np.stack(ratios) * weights).sum(0) / weights.sum(0)
        alpha = np.mean(alphas, 0)
        # The face as a whole is as light as the skin
        ratio -= np.median(ratio[alpha > 0.9], 0)
        stored = np.clip(np.exp(ratio * CONTRAST) * 0.5, 0.0, 1.0) ** (1.0 / 2.2)
        image = np.dstack([stored[..., ::-1], alpha]) * 255.0
        cv2.imwrite(os.path.join(output, name + ".png"), image.round().astype(np.uint8))
        fits = [np.load(os.path.join(folder, donor + ".npz")) for donor in blends[name]]
        np.savez_compressed(
            os.path.join(folder, name + ".npz"),
            move=(np.mean([fit["move"] for fit in fits], 0) * SHAPE).astype(np.float32),
            eyes=(np.mean([fit["eyes"] for fit in fits], 0) * SHAPE).astype(np.float32),
            hairline=np.float32(np.mean([fit["hairline"] for fit in fits])),
        )
        print(name, flush=True)


if __name__ == "__main__":
    main()
