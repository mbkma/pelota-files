"""Makes what every player's skin shares below the head, from where each texel lies on the body:

  skin/muscles_normal.png   the relief of the muscles, tendons, knees, elbows and veins as a normal map
  skin/body_marks.png       red: how densely hair grows on arms and legs; green: hollows (dark) and ridges (light)
                            of that relief; blue: redness (knees, elbows, heels); alpha: how much sun the skin gets
  skin/body_hairs.png       a tile of hairs lying down along the limb (red: along V, green: along U)

The relief is drawn in the coordinates of the limbs: how far along a bone, and the angle around it (0 to the front,
90 to the outside, 180 to the back, -90 to the inside), after the anatomy of athletes. How strongly a player shows
it is up to skin.gdshader (see PlayerAppearance).

Usage: python make_body_details.py <folder of dump_heads.py>/default.npz   (dump_heads.py writes the joints, too)
"""

import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "faces"))
from photo_faces import GAME, rasterize  # noqa: E402

OUT = os.path.join(GAME, "assets", "textures", "players", "skin")
SIZE = 2048
RIDGE, ALL_AROUND = 1.0, 400.0


def bell(x, middle, width):
    return np.exp(-0.5 * ((x - middle) / width) ** 2)


def ramp(x, low, high):
    s = np.clip((x - low) / (high - low), 0, 1)
    return s * s * (3 - 2 * s)


def span(t, start, end, soft=0.10, soft_end=None):
    return ramp(t, start - soft, start + soft) * (1 - ramp(t, end - (soft_end or soft), end + (soft_end or soft)))


def around(angle, middle, width):
    off = (angle - middle + 180.0) % 360.0 - 180.0
    return np.exp(-0.5 * (off / width) ** 2)


## Muscles of the limbs: angle, its width (degrees), from, to along the bone, height (mm), softness of the ends[, slant:
## degrees the angle turns per bone length]
THIGH = [
    (6, 17, 0.12, 0.70, 3.2, 0.12, 0), (58, 24, 0.20, 0.86, 3.8, 0.09, 0), (-42, 17, 0.66, 0.92, 5.6, 0.07, 0),
    (31, 6, 0.38, 0.88, -2.6, 0.12, 0), (-17, 6, 0.52, 0.90, -2.4, 0.10, 0), (98, 7, 0.25, 0.92, -2.8, 0.12, 0),
    (-68, 8, 0.45, 0.92, -2.0, 0.12, 30), (148, 20, 0.22, 0.78, 3.2, 0.13, 0), (-150, 20, 0.22, 0.78, 3.2, 0.13, 0),
    (180, 7, 0.30, 0.85, -2.0, 0.12, 0), (138, 6, 0.80, 1.00, 3.4, 0.07, 0), (-140, 6, 0.80, 1.00, 3.0, 0.07, 0),
    (180, 24, 0.93, 1.10, -3.0, 0.05, 0), (4, 14, 0.86, 0.93, -2.0, 0.03, 0),
]
SHANK = [
    (-4, 5, 0.12, 0.85, 2.0, 0.08, -10), (-32, 14, 0.15, 0.80, -1.4, 0.10, 0), (24, 11, 0.08, 0.56, 3.2, 0.09, -14),
    (45, 5, 0.12, 0.62, -1.6, 0.10, 0), (72, 12, 0.10, 0.50, 1.8, 0.10, 0), (98, 6, 0.10, 0.62, -2.0, 0.09, 0),
    (146, 23, 0.10, 0.42, 5.0, 0.08, 0), (-142, 25, 0.10, 0.48, 6.2, 0.07, 0), (180, 6, 0.10, 0.45, -2.4, 0.07, 0),
    (120, 14, 0.46, 0.68, 1.6, 0.08, 0), (-116, 14, 0.50, 0.70, 1.8, 0.08, 0), (180, 9, 0.62, 1.05, 3.6, 0.10, 0),
    (150, 9, 0.66, 1.05, -2.6, 0.09, 0), (-150, 9, 0.66, 1.05, -2.6, 0.09, 0), (0, 7, 0.02, 0.10, 2.4, 0.03, 0),
]
UPPER_ARM = [
    (95, 40, 0.05, 0.38, 3.6, 0.10, 0), (60, 7, 0.30, 0.62, -2.2, 0.08, 60), (128, 7, 0.30, 0.55, -2.0, 0.08, -50),
    (5, 24, 0.34, 0.82, 4.4, 0.10, 0), (52, 7, 0.45, 0.92, -2.2, 0.10, 0), (-45, 7, 0.40, 0.92, -2.2, 0.10, 0),
    (150, 17, 0.32, 0.66, 3.8, 0.08, 0), (-150, 17, 0.32, 0.72, 3.4, 0.08, 0), (180, 9, 0.60, 0.95, -2.2, 0.08, 0),
]
FOREARM = [
    (35, 20, 0.02, 0.45, 3.4, 0.10, 0), (70, 6, 0.08, 0.60, -1.8, 0.10, 0), (105, 16, 0.08, 0.48, 2.4, 0.10, 0),
    (135, 6, 0.10, 0.65, -1.5, 0.10, 0), (-60, 24, 0.05, 0.45, 2.6, 0.10, 0), (-15, 6, 0.02, 0.45, -1.8, 0.10, 0),
    (-10, 4, 0.70, 0.98, 1.4, 0.07, 0), (-30, 4, 0.72, 0.98, 1.2, 0.07, 0), (170, 5, 0.10, 0.85, 1.2, 0.10, 0),
]
## Veins: the limb, where they start (along, angle), how far they run, how often they branch
VEINS = {
    "forearm": [(0.10, 20, 0.85, 3), (0.25, 80, 0.70, 3), (0.12, -50, 0.75, 2), (0.45, 130, 0.50, 1)],
    "upper_arm": [(0.30, 42, 0.68, 1)],
    "shank": [(0.12, -70, 0.75, 2), (0.30, 125, 0.45, 2), (0.45, 60, 0.45, 1)],
}


class Limb:
    """Coordinates along and around the bone from `start` to `end` of the texels at `points`."""

    def __init__(self, points, start, end, front, outside):
        axis = end - start
        self.length = np.linalg.norm(axis)
        axis = axis / self.length
        front = front - axis * (front @ axis)
        front /= np.linalg.norm(front)
        side = np.cross(axis, front)
        side *= np.sign(side @ outside)
        off = points - start
        self.along = off @ axis / self.length
        self.angle = np.degrees(np.arctan2(off @ side, off @ front))
        self.radius = np.hypot(off @ side, off @ front)

    def relief(self, muscles):
        height = np.zeros(len(self.along))
        for middle, width, start, end, mm, soft, slant in muscles:
            # The end of a muscle is rounder than its start
            height += mm * around(self.angle, middle + slant * (self.along - start), width) * span(self.along, start, end, soft)
        return height

    def veins(self, veins, rng):
        height = np.zeros(len(self.along))
        for start, angle, reach, branches in veins:
            paths = [(start, angle, reach)]
            for _ in range(branches):
                paths.append((start + reach * rng.uniform(0.2, 0.6), None, reach * rng.uniform(0.25, 0.45)))
            main = None
            for low, middle, length in paths:
                steps = np.linspace(0, 1, 24)
                wander = np.cumsum(rng.normal(0, 3.2, 24))
                wander -= steps * wander[-1] * 0.5
                if middle is None:
                    middle = np.interp(low, *main)
                    wander = wander * 0.5 + np.sign(rng.normal()) * 34 * steps**0.8
                line = middle + wander
                if main is None:
                    main = (low + steps * length, line)
                at = np.interp(self.along, low + steps * length, line)
                off = ((self.angle - at + 180) % 360 - 180) * np.pi / 180 * self.radius
                height = np.maximum(height, bell(off, 0, 0.0017) * span(self.along, low, low + length, 0.05))
        return height


def main():
    data = np.load(sys.argv[1])
    vertices, triangles, uvs = data["body_vertices"].astype(float), data["body_triangles"], data["body_uvs"].astype(float)
    body = np.zeros(len(vertices), bool)
    body[data["group_body"]] = True
    shown = body[triangles].all(1)
    triangles, uvs = triangles[shown], uvs[shown]
    joint = {k[len("group_joint-"):]: vertices[data[k]].mean(0) for k in data.files if k.startswith("group_joint-")}
    corners = vertices[triangles]
    normals = np.zeros_like(vertices)
    faces = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    for i in range(3):
        np.add.at(normals, triangles[:, i], faces)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    pixels = np.stack([uvs[..., 0], 1.0 - uvs[..., 1]], -1) * SIZE - 0.5
    image, covered = rasterize(pixels, np.concatenate([corners, normals[triangles]], -1).astype(np.float32), (SIZE, SIZE))
    points, texel_normals = image[..., :3][covered].astype(float), image[..., 3:][covered].astype(float)
    print("texels", covered.sum(), "joints", len(joint), flush=True)

    height = np.zeros(len(points))  # mm
    veins, hair, red = np.zeros(len(points)), np.zeros(len(points)), np.zeros(len(points))
    sun = np.zeros(len(points))
    forward = np.array([0.0, -1.0, 0.0])
    for side, sign in (("l", 1.0), ("r", -1.0)):
        rng = np.random.default_rng(3 if side == "l" else 8)
        hip, knee, ankle = (joint["%s-%s" % (side, n)] for n in ("upper-leg", "knee", "ankle"))
        shoulder, elbow, wrist = (joint["%s-%s" % (side, n)] for n in ("shoulder", "elbow", "hand"))
        outside = np.array([sign, 0.0, 0.0])
        mine = points[:, 0] * sign > 0
        arm = mine & (np.abs(points[:, 0]) > np.abs(shoulder[0]) - 0.03) & (points[:, 2] > hip[2] - 0.12)
        arm &= np.abs(points[:, 0]) - np.abs(shoulder[0]) > (shoulder[2] - points[:, 2]) * 0.15 - 0.03
        leg = mine & ~arm & (points[:, 2] < hip[2] + 0.06)

        thigh, shank = Limb(points, hip, knee, forward, outside), Limb(points, knee, ankle, forward, outside)
        above = 1 - ramp(points[:, 2] - knee[2], -0.02, 0.02)
        h = thigh.relief(THIGH) * np.where(points[:, 2] > knee[2] - 0.05, 1, 0) + shank.relief(SHANK) * above
        # The kneecap, the hollows beside it, and the fold of the knee's back
        cap = np.array([knee[0], points[leg][:, 1].min(), knee[2] + 0.012])
        front = shank.angle
        off = np.hypot((points[:, 0] - knee[0]) / 0.024, (points[:, 2] - cap[2]) / 0.029)
        ahead = np.abs(front) < 85
        h += ahead * (4.6 * (1 - ramp(off, 0.72, 1.25)) - 2.4 * bell(off, 1.55, 0.26))
        h += 1.4 * ahead * bell(off, 0, 9) * -bell(points[:, 2] - cap[2], 0.036, 0.004)
        height += np.where(leg, h, 0)
        veins += np.where(leg, shank.veins(VEINS["shank"], rng) * above, 0) * 0.6
        grows = above * (0.55 + 0.45 * around(front, 20, 70)) * ramp(shank.along, 0.02, 0.14)
        grows = np.maximum(grows, (1 - above) * (0.22 + 0.40 * ramp(thigh.along, 0.25, 0.85)) * (0.45 + 0.55 * around(thigh.angle, 40, 75)))
        grows *= 1 - 0.75 * ahead * (1 - ramp(off, 0.7, 1.5))
        grows *= 1 - 0.8 * around(front, 180, 32) * bell(points[:, 2] - knee[2], 0.0, 0.05)
        hair += np.where(leg, grows, 0)
        red += np.where(leg, ahead * 0.85 * (1 - ramp(off, 0.6, 1.7)) + 0.35 * around(front, 180, 25) * bell(points[:, 2] - knee[2], 0, 0.02), 0)
        sun += np.where(leg, np.maximum(ramp(thigh.along, 0.45, 0.82), above) * (1 - 0.7 * ramp(shank.along, 0.74, 0.80)), 0)

        upper, lower = Limb(points, shoulder, elbow, forward, np.array([sign, 0, 1.0])), Limb(points, elbow, wrist, forward, np.array([sign, 0, 1.0]))
        past = ramp((points - elbow) @ (wrist - elbow) / np.linalg.norm(wrist - elbow), -0.02, 0.02)
        on_hand = ramp(lower.along, 0.96, 1.04)
        h = upper.relief(UPPER_ARM) * (1 - past) + lower.relief(FOREARM) * past * (1 - on_hand)
        point = elbow + np.array([0, 0.045, 0])
        bony = np.linalg.norm(points - point, axis=1)
        h += 2.6 * bell(bony, 0, 0.012) - 1.4 * bell(bony, 0.026, 0.006)
        height += np.where(arm, h, 0)
        v = lower.veins(VEINS["forearm"], rng) * past * (1 - on_hand) + upper.veins(VEINS["upper_arm"], rng) * (1 - past)
        veins += np.where(arm, v, 0)
        grows = past * (1 - ramp(lower.along, 0.92, 1.02)) * ramp(lower.along, 0.0, 0.2) * (0.25 + 0.75 * around(lower.angle, 110, 62))
        hair += np.where(arm, grows * 0.85 + 0.12 * (1 - past) * ramp(upper.along, 0.5, 0.9), 0)
        red += np.where(arm, 0.7 * bell(bony, 0, 0.022), 0)
        sun += np.where(arm, np.maximum(ramp(upper.along, 0.38, 0.62), past), 0)
    # The neck is in the sun
    neck = joint["neck"]
    sun = np.where(points[:, 2] > neck[2] - 0.05, np.maximum(sun, ramp(points[:, 2], neck[2] - 0.05, neck[2] + 0.02)), sun)

    def filled(values, sigma=0.0, empty=0.0):
        """As an image, continued past the edges of the islands for the mipmaps."""
        picture = np.zeros((SIZE, SIZE), np.float32)
        picture[covered] = values
        known = covered.astype(np.float32)
        if sigma:
            weight = cv2.GaussianBlur(known, (0, 0), sigma)
            picture = np.where(covered, cv2.GaussianBlur(picture, (0, 0), sigma) / np.maximum(weight, 1e-4), 0)
        for _ in range(5):
            grown = cv2.blur(known, (5, 5))
            spread = cv2.blur(picture * known, (5, 5)) / np.maximum(grown, 1e-6)
            picture = np.where(known > 0, picture, np.where(grown > 0, spread, empty))
            known = np.maximum(known, (grown > 0).astype(np.float32))
        return picture

    # A little unevenness, so no edge is as clean as drawn
    rng = np.random.default_rng(2)
    noise = cv2.GaussianBlur(rng.normal(0, 1, (SIZE, SIZE)).astype(np.float32), (0, 0), 7) * 7 * 0.35
    relief = filled(height, 2.5) + noise * covered
    total = relief + filled(veins, 0.7) * 0.75
    # Millimeters per texel each way, from the triangles' edges
    e1, e2 = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    d1, d2 = uvs[:, 1] - uvs[:, 0], uvs[:, 2] - uvs[:, 0]
    det = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
    det = np.where(np.abs(det) < 1e-12, 1e-12, det)[:, None]
    along_u = np.linalg.norm((e1 * d2[:, 1:] - e2 * d1[:, 1:]) / det, axis=1)
    along_v = np.linalg.norm((e2 * d1[:, :1] - e1 * d2[:, :1]) / det, axis=1)
    lengths = np.stack([along_u, along_v], 1)[:, None].repeat(3, 1).astype(np.float32)
    lengths, _ = rasterize(pixels, lengths, (SIZE, SIZE))
    lengths = np.stack([filled(lengths[..., i][covered], 4.0, 2.5) for i in range(2)], -1) * 1000.0 / SIZE
    dx = cv2.Sobel(total, cv2.CV_32F, 1, 0, ksize=3) / 8.0 / np.maximum(lengths[..., 0], 0.3)
    dy = cv2.Sobel(total, cv2.CV_32F, 0, 1, ksize=3) / 8.0 / np.maximum(lengths[..., 1], 0.3)
    edge = cv2.erode(covered.astype(np.uint8), np.ones((3, 3))) > 0
    dx, dy = dx * edge, dy * edge
    # Up in the picture is V, as Godot's normal maps want it
    normal = np.stack([-dx, dy, np.ones_like(dx)], -1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    encoded = np.clip(np.round((normal * 0.5 + 0.5) * 255), 0, 255).astype(np.uint8)
    cv2.imwrite(os.path.join(OUT, "muscles_normal.png"), encoded[..., ::-1])

    wide = filled(height, 2.0)
    hollow = 0.5 + 0.075 * (wide - filled(height, 26.0))
    vein_picture = filled(veins, 0.8)
    marks = np.stack([filled(hair, 3.0), np.clip(hollow - 0.05 * vein_picture, 0, 1), filled(red, 5.0), filled(sun, 6.0)], -1)
    patches = cv2.GaussianBlur(rng.normal(0, 1, (SIZE, SIZE)).astype(np.float32), (0, 0), 10) * 35
    marks[..., 0] *= np.clip(1.0 + 0.22 * patches, 0.4, 1.3)
    marks = np.clip(np.round(marks * 255), 0, 255).astype(np.uint8)
    cv2.imwrite(os.path.join(OUT, "body_marks.png"), marks[..., [2, 1, 0, 3]])

    # The hairs: thin, bent, a centimeter or two long in a tile of about five
    size, scale = 512, 3
    tiles = []
    for turn in (0, 1):
        tile = np.zeros((size * scale, size * scale), np.float32)
        for _ in range(230):
            x, y = rng.uniform(0, size * scale, 2)
            length, lean, bend = rng.uniform(110, 230) * scale, rng.normal(0.15, 0.32), rng.normal(0, 0.55)
            steps = np.linspace(0, 1, 14)
            angles = lean + bend * steps
            path = np.cumsum(np.stack([np.sin(angles), np.cos(angles)], 1) * length / 14, 0) + (x, y)
            dark = rng.uniform(0.55, 1.0)
            for ox in (-1, 0, 1):
                for oy in (-1, 0, 1):
                    moved = path + np.array([ox, oy]) * size * scale
                    if moved.max(0).min() < 0 or moved.min(0).max() > size * scale:
                        continue
                    for i in range(13):
                        layer = (moved[i], moved[i + 1])
                        cv2.line(tile, *(tuple(int(c) for c in p) for p in layer), dark * (1.0 - 0.5 * steps[i]), 5 if i < 7 else 3, cv2.LINE_AA)
        tile = cv2.resize(tile, (size, size), interpolation=cv2.INTER_AREA)
        tiles.append(np.rot90(tile, 1) if turn else tile)
    hairs = np.stack([np.zeros((size, size)), tiles[1], tiles[0]], -1)
    cv2.imwrite(os.path.join(OUT, "body_hairs.png"), np.clip(hairs * 255, 0, 255).astype(np.uint8))
    print("done, slope up to", np.abs(dx).max().round(2), "mean hair", hairs.mean((0, 1)).round(3))


if __name__ == "__main__":
    main()
