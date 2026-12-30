"""Fits the players' heads to photos and paints their faces from them.

For each player of faces.json: finds the landmarks of the face (MediaPipe) in the photos and in a plain
rendering of the player's head (from tools/blender/dump_heads.py), and writes
  player/faces/<name>.npz                              how far each vertex of the head moves (generate_players.py)
  <game>/assets/textures/players/faces/<name>.png      the face's colors without the photo's light; the alpha says
                                                       where it covers the skin texture (see skin.gdshader)

Usage: python photo_faces.py --heads <folder of dump_heads.py> --photos <cache> --model face_landmarker.task [name ...]
"""

import argparse
import json
import os
import re
import time
import urllib.parse
import urllib.request

import cv2
import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
GAME = os.path.normpath(os.environ.get("PELOTA_GAME", os.path.join(ROOT, "..", "pelota")))
SKINS = os.path.join(GAME, "assets", "textures", "players", "skin")
RESOURCES = os.path.join(GAME, "scenes", "player", "resources")
USER_AGENT = {"User-Agent": "face-texture-script/1.0"}

## The face's part of the skin's UV map (left, top, size; from the top), as in skin.gdshader
RECT = (0.645, 0.3425, 0.35)
SIZE = 1024
RENDER_SIZE = 900
## MediaPipe's outline of the face, its brows (the bare head has none to compare with), and the inner lips
OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149,
        150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
BROWS = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46, 300, 293, 334, 296, 336, 285, 295, 282, 283, 276]
UPPER_LIP, LOWER_LIP = 13, 14
EYE_RIGHT, EYE_LEFT = [33, 133, 159, 145, 158, 153], [263, 362, 386, 374, 385, 380]
GLABELLA, CHIN, FACE_LEFT, FACE_RIGHT = 9, 152, 454, 234
## Where the hair starts when no photo shows it (see forehead_share)
TYPICAL_FOREHEAD = 0.42
LIDS = [159, 158, 157, 160, 161, 145, 153, 144, 154, 163, 386, 385, 384, 387, 388, 374, 380, 373, 381, 390]
## How much of the photo's large shapes of light and dark stays: what both halves of the face share (beard, eye
## sockets) mostly, what they do not (the light) hardly
KEEP_SHARED, KEEP_LIGHT, KEEP_CHROMA = 0.8, 0.05, 0.6
SHADOW_LIFT = 0.9  # of a shadow that only one side of the face has


def rasterize(corners, values, size, depth=False):
    """Fills the triangles `corners` (n, 3, 2: pixels) with their corner `values` (n, 3, k); with `depth` the
    first value decides which is in front (smallest)."""
    height, width = size
    image = np.zeros((height, width, values.shape[2]), np.float32)
    covered = np.zeros((height, width), bool)
    nearest = np.full((height, width), np.inf, np.float32)
    low = np.floor(corners.min(1)).astype(int)
    high = np.ceil(corners.max(1)).astype(int)
    for (a, b, c), value, (x0, y0), (x1, y1) in zip(corners, values, low, high):
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, width - 1), min(y1, height - 1)
        area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        if x0 > x1 or y0 > y1 or abs(area) < 1e-9:
            continue
        x, y = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
        v = ((x - a[0]) * (c[1] - a[1]) - (y - a[1]) * (c[0] - a[0])) / area
        w = ((b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0])) / area
        u = 1.0 - v - w
        inside = (u >= -1e-4) & (v >= -1e-4) & (w >= -1e-4)
        if not inside.any():
            continue
        filled = u[..., None] * value[0] + v[..., None] * value[1] + w[..., None] * value[2]
        box = (slice(y0, y1 + 1), slice(x0, x1 + 1))
        if depth:
            inside &= filled[..., 0] < nearest[box]
            nearest[box][inside] = filled[..., 0][inside]
        image[box][inside] = filled[inside]
        covered[box] |= inside
    return image, covered


def smoothstep(value, low, high):
    share = np.clip((value - low) / (high - low), 0.0, 1.0)
    return share * share * (3.0 - 2.0 * share)


def blur(image, mask, sigma):
    """Gaussian blur of `image` that only sees what `mask` (0 to 1) covers."""
    if sigma >= 12.0:
        # Wide blurs need no more than every fourth pixel
        height, width = image.shape[:2]
        small = cv2.resize(image * (mask[..., None] if image.ndim == 3 else mask), (width // 4, height // 4), interpolation=cv2.INTER_AREA)
        weight = cv2.resize(mask.astype(np.float32), (width // 4, height // 4), interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small.astype(np.float32), (0, 0), sigma / 4.0)
        weight = np.maximum(cv2.GaussianBlur(weight, (0, 0), sigma / 4.0), 1e-4)
        result = small / (weight[..., None] if image.ndim == 3 else weight)
        return cv2.resize(result, (width, height), interpolation=cv2.INTER_CUBIC)
    weight = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), sigma)
    shape = image * (mask[..., None] if image.ndim == 3 else mask)
    blurred = cv2.GaussianBlur(shape.astype(np.float32), (0, 0), sigma)
    weight = np.maximum(weight, 1e-4)
    return blurred / (weight[..., None] if image.ndim == 3 else weight)


def blur_outward(image, known):
    """Continues `image` a little beyond what is `known`."""
    image, known = image.copy(), known.copy()
    for _ in range(4):
        spread = blur(image, known.astype(np.float32), 0.8)
        reached = cv2.dilate(known.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        image[reached & ~known] = spread[reached & ~known]
        known = reached
    return image


class Landmarker:
    def __init__(self, model):
        import mediapipe
        from mediapipe.tasks.python import BaseOptions, vision

        self.mediapipe = mediapipe
        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model), num_faces=1, min_face_detection_confidence=0.2
        )
        self.landmarker = vision.FaceLandmarker.create_from_options(options)

    def find(self, rgb):
        """The landmarks (478, 3) in pixels, depth in the same unit."""
        image = self.mediapipe.Image(image_format=self.mediapipe.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        faces = self.landmarker.detect(image).face_landmarks
        if not faces:
            return None
        height, width = rgb.shape[:2]
        return np.array([[p.x * width, p.y * height, p.z * width] for p in faces[0]])


class Head:
    """The bare head of a player, and where the landmarks lie on it."""

    def __init__(self, path, landmarker, skin):
        data = np.load(path)
        self.vertices = data["body_vertices"].astype(np.float64)
        body = np.zeros(len(self.vertices), bool)
        body[data["group_body"]] = True
        self.neck = self.vertices[data["group_joint-neck"]].mean(0)
        triangles = data["body_triangles"]
        shown = body[triangles].all(1) & (self.vertices[triangles][:, :, 2].min(1) > self.neck[2] - 0.05)
        self.triangles, self.uvs = triangles[shown], data["body_uvs"][shown]
        self.eyes = [data["group_helper-r-eye"], data["group_helper-l-eye"]]
        self.lip_vertices = data["group_lips"]
        self.lips = self.vertices[data["group_lips"]].mean(0)
        self.ears = data["group_ears"]
        eye_corners = data["eyes_vertices"][data["eyes_triangles"]]
        # Seen from the front: the image's x is the player's left, its y is down
        eye_height = self.vertices[np.concatenate(self.eyes)].mean(0)[2]
        self.scale = RENDER_SIZE / 0.34
        origin = np.array([-0.17, eye_height + 0.17])

        def project(points):
            return np.stack([(points[..., 0] - origin[0]), (origin[1] - points[..., 2])], -1) * self.scale

        corners = self.vertices[self.triangles]
        values = np.concatenate([corners[..., 1:2], corners, self.uvs], -1)
        image, covered = rasterize(project(corners), values, (RENDER_SIZE, RENDER_SIZE), depth=True)
        self.positions, self.uv_image = image[..., 1:4], image[..., 4:6]
        eye_values = np.concatenate([eye_corners[..., 1:2], eye_corners], -1)
        eye_image, eye_covered = rasterize(project(eye_corners), eye_values, (RENDER_SIZE, RENDER_SIZE), depth=True)
        eye_covered &= ~covered | (eye_image[..., 0] < image[..., 0])
        size = skin.shape[0]
        texel = np.clip(np.stack([self.uv_image[..., 0], 1.0 - self.uv_image[..., 1]], -1) * size, 0, size - 1).astype(int)
        color = skin[texel[..., 1], texel[..., 0]].astype(np.float32)
        gx, gy = (cv2.Sobel(self.positions[..., 1], cv2.CV_32F, *d, ksize=5) * self.scale / 128.0 for d in ((1, 0), (0, 1)))
        color *= np.clip(0.55 + 0.5 / np.sqrt(1.0 + gx**2 + gy**2) + 0.12 * np.clip(-gy, -1, 1), 0.2, 1.1)[..., None]
        color[~covered] = (90, 110, 130)
        # Eyes with a dark iris, for the landmarks of the lids
        color[eye_covered] = (225, 222, 218)
        for group in self.eyes:
            middle = project(self.vertices[group].mean(0))
            y, x = np.mgrid[:RENDER_SIZE, :RENDER_SIZE]
            color[eye_covered & (np.hypot(x - middle[0], y - middle[1]) < 0.0062 * self.scale)] = (60, 45, 35)
        self.rendering = np.clip(color, 0, 255).astype(np.uint8)
        self.rendered = landmarker.find(self.rendering)
        assert self.rendered is not None, "No face found in the rendering of " + path
        ys, xs = np.nonzero(covered)
        nearest = cKDTree(np.stack([xs, ys], 1)).query(self.rendered[:, :2])[1]
        self.landmarks = self.positions[ys[nearest], xs[nearest]].astype(np.float64)
        self.landmark_uvs = self.uv_image[ys[nearest], xs[nearest]]


def as_head_axes(landmarks):
    """Image axes (right, down, away) to the head's (left, back, up)."""
    return np.stack([landmarks[:, 0], landmarks[:, 2], -landmarks[:, 1]], 1)


def align(source, target, weights):
    """The scale, rotation and offset that bring `source` onto `target`."""
    weights = weights / weights.sum()
    source_middle, target_middle = weights @ source, weights @ target
    a, b = source - source_middle, target - target_middle
    u, s, vt = np.linalg.svd((a * weights[:, None]).T @ b)
    flip = np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))])
    rotation = u @ flip @ vt
    scale = (s * np.diag(flip)).sum() / (weights @ (a**2).sum(1))
    return scale, rotation, target_middle - scale * source_middle @ rotation


def displacements(head, photos):
    """How far each landmark of the head moves to look like the photos."""
    weights = np.ones(478)
    weights[OVAL] = 0.5
    weights[BROWS] = 0.0
    moves = []
    for photo in photos:
        aligned = []
        for landmarks in (photo["landmarks"], head.rendered):
            points = as_head_axes(landmarks)
            scale, rotation, offset = align(points, head.landmarks, weights)
            aligned.append(scale * points @ rotation + offset)
        points, own = aligned
        # Closes an open mouth: the jaw comes up by the gap
        gap = max(points[UPPER_LIP, 2] - points[LOWER_LIP, 2] - (own[UPPER_LIP, 2] - own[LOWER_LIP, 2]), 0.0)
        middle = (points[UPPER_LIP, 2] + points[LOWER_LIP, 2]) / 2.0
        jaw = smoothstep(middle - points[:, 2], -0.002, 0.004)
        points[:, 2] += gap * 0.9 * jaw
        moved = points - own
        if not photo["mouth"]:
            # A laughing mouth is wide and pushes the cheeks up: it rests as the face around it does
            reach = np.linalg.norm((head.landmarks - head.lips) * (1.0, 0.0, 1.2), axis=1)
            around = np.nonzero((reach > 0.040) & (reach < 0.075))[0]
            rest = RBFInterpolator(head.landmarks[around], moved[around], kernel="linear", smoothing=0.01)(head.landmarks)
            moved = rest + (moved - rest) * smoothstep(reach, 0.030, 0.046)[:, None]
        moves.append(moved * photo["weight"])
    move = np.sum(moves, 0) / sum(p["weight"] for p in photos)
    # Depth is only guessed from a picture
    move[:, 1] *= 0.6
    move[LIDS] *= 0.5
    # Both halves alike
    mirrored = cKDTree(head.landmarks * (-1, 1, 1)).query(head.landmarks)[1]
    move = (move + move[mirrored] * (-1, 1, 1)) / 2.0
    length = np.linalg.norm(move, axis=1, keepdims=True)
    return move * np.minimum(1.0, 0.030 / np.maximum(length, 1e-6))


def warp(head, move):
    """The displacement of every vertex of the body (and its helpers)."""
    vertices = head.vertices
    near = vertices[:, 2] > head.neck[2] - 0.02
    used = np.setdiff1d(np.arange(478), BROWS)
    distance = cKDTree(head.landmarks[used]).query(vertices)[0]
    still = np.nonzero(near & (distance > 0.055))[0][::12]
    points = np.concatenate([head.landmarks[used], vertices[still]])
    points, unique = np.unique(points.round(5), axis=0, return_index=True)
    values = np.concatenate([move[used], np.zeros((len(still), 3))])[unique]
    field = RBFInterpolator(points, values, kernel="linear", smoothing=0.0008, neighbors=60)
    result = np.zeros_like(vertices)
    result[near] = field(vertices[near]) * (1.0 - smoothstep(distance[near], 0.03, 0.075))[:, None]
    result *= smoothstep(vertices[:, 2], head.neck[2] - 0.02, head.neck[2] + 0.04)[:, None]
    eyes = np.array([result[group].mean(0) for group in head.eyes])
    for group, eye in zip(head.eyes, eyes):
        result[group] = eye
    return result, eyes


def vertex_normals(vertices, triangles):
    corners = vertices[triangles]
    faces = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    normals = np.zeros_like(vertices)
    for i in range(3):
        np.add.at(normals, triangles[:, i], faces)
    return normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)


def brow_mask(photo):
    """Where the photo has the brows and the eyes, which are dark but no hair."""
    points, mask = photo["landmarks"][:, :2], np.zeros(photo["image"].shape[:2], np.uint8)
    for brow in (BROWS[:10], BROWS[10:], EYE_RIGHT, EYE_LEFT):
        cv2.fillPoly(mask, [cv2.convexHull(points[brow].astype(np.int32))], 1)
    reach = max(int(np.ptp(points[:, 1]) * 0.035), 1)
    return cv2.dilate(mask, np.ones((2 * reach + 1, 2 * reach + 1), np.uint8)).astype(np.float32)


def forehead_share(photo):
    """How far above the brows the hair starts, as a share of the way from the brows to the chin; None if it does
    not show (a cap, a band)."""
    if "forehead" in photo:
        return photo["forehead"]
    points, image = photo["landmarks"][:, :2], photo["image"]
    brows, chin = points[GLABELLA], points[CHIN]
    height = np.linalg.norm(brows - chin)
    up, across = (brows - chin) / height, (points[FACE_LEFT] - points[FACE_RIGHT])
    across = across / np.linalg.norm(across)
    soft = cv2.GaussianBlur(image, (0, 0), max(height / 90.0, 0.8)).astype(np.float32)
    shares = np.arange(0.08, 0.75, 0.01)
    found = []
    for side in np.linspace(-0.16, 0.16, 9):
        line = brows + height * (shares[:, None] * up + side * across)
        colors = cv2.remap(soft, *(line.astype(np.float32).T[:, None]), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0]
        skin = np.log(np.median(colors[:12], 0) + 4.0)
        other = np.abs(np.log(colors + 4.0) - skin).max(-1) > 0.42
        for i in range(len(shares) - 5):
            if other[i : i + 5].all():
                # White is a cap or a band, not hair
                bright = colors[i + 2 : i + 5].mean() > np.exp(skin).mean() * 1.15
                found.append(np.nan if bright else shares[i])
                break
    found = [f for f in found if f == f]
    return float(np.median(found)) if len(found) >= 5 else None


def hairline_elevation(head, moved, move, share):
    """Elevation (degrees, as in head_sculptor.py) of the hair `share` up the forehead."""
    eyes = moved[np.concatenate(head.eyes)].mean(0)[2]
    scale = (eyes - moved[head.lip_vertices].mean(0)[2]) / 0.075
    middle = np.array([0.0, moved[head.ears].mean(0)[1] - 0.01, eyes + 0.03 * scale])
    points = head.landmarks + move
    brows = points[GLABELLA, 2]
    height = brows + share * (brows - points[CHIN, 2])
    front = moved[np.unique(head.triangles)]
    front = front[(np.abs(front[:, 0]) < 0.012) & (front[:, 1] < middle[1]) & (front[:, 2] > brows)]
    y = np.interp(height, *front[np.argsort(front[:, 2])][:, [2, 1]].T)
    return float(np.degrees(np.arctan2(height - middle[2], middle[1] - y)))


def paint(head, moved, move, photos, base):
    """The colors of the face from the photos, in light even everywhere, and where they cover the skin."""
    left, top, extent = RECT
    corners = np.stack([(head.uvs[..., 0] - left), (1.0 - head.uvs[..., 1] - top)], -1) / extent * SIZE - 0.5
    normals = vertex_normals(moved, head.triangles)
    values = np.concatenate([moved[head.triangles], normals[head.triangles]], -1)
    in_face = ((corners.max(1) > 0) & (corners.min(1) < SIZE)).all(1)
    texels, covered = rasterize(corners[in_face], values[in_face].astype(np.float32), (SIZE, SIZE))
    positions, texel_normals = texels[..., :3], texels[..., 3:]
    # The halves of the face are mirrored in the skin's map across this row
    middle = np.abs(head.vertices[head.triangles][..., 0]) < 1e-5
    axis = np.median(corners[..., 1][middle & in_face[:, None]])

    def mirror(image):
        rows = np.clip(np.round(2 * axis - np.arange(SIZE)).astype(int), 0, SIZE - 1)
        return image[rows]

    # The outline of the face, a little inside, fading out
    outline = np.stack([head.landmark_uvs[OVAL, 0] - left, 1.0 - head.landmark_uvs[OVAL, 1] - top], 1) / extent * SIZE
    inside = np.zeros((SIZE, SIZE), np.uint8)
    cv2.fillPoly(inside, [cv2.convexHull(outline.astype(np.int32))], 1)
    distance = cv2.distanceTransform(inside, cv2.DIST_L2, 5)
    region = smoothstep(distance, 2.0, 48.0).astype(np.float32) * covered
    brow_height = (moved[head.eyes[0]].mean(0)[2]) + 0.012
    lip_height = moved[head.lip_vertices].mean(0)[2]
    skin_color = np.median(base[region > 0.9], 0)
    total, weight_sum = np.zeros((SIZE, SIZE, 3), np.float32), np.zeros((SIZE, SIZE), np.float32)
    coverage = np.zeros((SIZE, SIZE), np.float32)
    targets = head.landmarks + move
    points, unique = np.unique(targets.round(5), axis=0, return_index=True)
    for photo in photos:
        landmarks = photo["landmarks"]
        field = RBFInterpolator(points, landmarks[unique, :2], kernel="linear", smoothing=1e-4, neighbors=40)
        # Smooth, so every fourth texel each way is enough
        coarse = np.zeros((SIZE // 4, SIZE // 4, 2), np.float32)
        known = covered[2::4, 2::4]
        coarse[known] = field(positions[2::4, 2::4][known])
        coarse = blur_outward(coarse, known)
        mapping = cv2.warpAffine(coarse, np.float32([[4, 0, 2], [0, 4, 2]]), (SIZE, SIZE), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        sampled = cv2.remap(photo["image"], mapping[..., 0], mapping[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        sampled = np.clip(sampled.astype(np.float32), 2, 255)
        rotation = align(as_head_axes(landmarks), targets, np.ones(478))[1]
        toward_camera = np.array([0.0, -1.0, 0.0]) @ rotation
        seen = smoothstep(texel_normals @ toward_camera, 0.3, 0.75) * region
        # Hair, a cap or a band on the forehead: much darker or of another color than the skin
        skin = np.median(sampled[(seen > 0.9) & (positions[..., 2] < brow_height)], 0)
        ratio = np.log(sampled / skin)
        ratio = cv2.GaussianBlur(ratio, (0, 0), 3)
        odd = (ratio.mean(-1) < -0.40) | (ratio.mean(-1) > 0.75) | (np.abs(ratio - ratio.mean(-1, keepdims=True)).max(-1) > 0.30)
        features = cv2.remap(brow_mask(photo), mapping[..., 0], mapping[..., 1], cv2.INTER_LINEAR) > 0.5
        # Above the eyes, and beside them where long hair falls (a beard grows lower)
        above_eyes = positions[..., 2] > brow_height - 0.012
        above_eyes |= (np.abs(positions[..., 0]) > 0.046) & (positions[..., 2] > brow_height - 0.045)
        hair = cv2.dilate((odd & above_eyes & ~features & covered).astype(np.uint8), np.ones((5, 5), np.uint8))
        # Only what hangs together with the edge of the face, not a mole or a crease
        count, labels, stats, _ = cv2.connectedComponentsWithStats(hair)
        small = stats[:, cv2.CC_STAT_AREA] < 900
        hair[small[labels]] = 0
        hair = cv2.dilate(hair, np.ones((27, 27), np.uint8))
        clear = 1.0 - cv2.GaussianBlur(hair.astype(np.float32), (0, 0), 10)
        seen = seen * np.clip(clear * 2.0 - 1.0, 0, 1)
        logs = np.log(sampled)
        mask = np.maximum(seen, 1e-3 * covered)
        # Brows, eyes, beard and lips do not count as shade, or the skin around them would be lightened
        shade = logs.mean(-1) - blur(logs, mask, 60).mean(-1)
        mask = mask * np.where(positions[..., 2] > brow_height + 0.02, 1.0, np.maximum(smoothstep(shade, -0.3, -0.06), 0.01))
        # Glints on wet skin
        smooth = blur(logs, mask, 14)
        light = (logs - smooth).mean(-1, keepdims=True)
        logs = logs - np.maximum(light - 0.12, 0.0) * 0.75
        # Shadows on one side only (beside the nose, in the corner of the mouth) get the light of the other side
        visible = np.maximum(seen, 1e-3 * covered)
        for radius in (22, 9):
            soft = (blur(logs, visible, radius) - blur(logs, visible, 60)).mean(-1)
            both = np.minimum(smoothstep(seen, 0.2, 0.7), smoothstep(mirror(seen), 0.2, 0.7))
            lift = np.maximum(mirror(soft) - soft - 0.03, 0.0) * both
            logs = logs + cv2.GaussianBlur(lift, (0, 0), 4)[..., None] * SHADOW_LIFT
        # Broad glints and sunlit planes (nose, forehead, cheekbones); the dark side stays: eye sockets, beard
        large = blur(logs, mask, 60)
        broad = blur(logs, mask, 14)
        light = (broad - large).mean(-1, keepdims=True)
        logs = logs - np.maximum(light, 0.0) * 0.8 - np.minimum(light + 0.25, 0.0) * 0.5
        # What the light bleached gets the color of the skin around it back
        hue = (broad - broad.mean(-1, keepdims=True)) - (large - large.mean(-1, keepdims=True))
        logs = logs - hue * smoothstep(light, 0.03, 0.2)
        large = blur(logs, mask, 60)
        brightness = large.mean(-1)
        shared = (brightness + mirror(brightness)) / 2.0
        middle_light = np.median(brightness[seen > 0.8])
        chroma = large - brightness[..., None]
        middle_chroma = np.median(chroma[seen > 0.8], 0)
        kept = KEEP_SHARED * (shared - middle_light) + KEEP_LIGHT * (brightness - shared)
        tone = np.log(skin_color) + np.clip(kept, -0.5, 0.18)[..., None] + KEEP_CHROMA * (chroma - middle_chroma)
        flat = logs - large + tone
        # No color far from the skin's (wet skin, reflections); the lips are the reddest
        # Stains of colored light: the soft color is the same on both sides
        soft = blur(flat, mask, 12)
        soft = soft - soft.mean(-1, keepdims=True)
        both = np.minimum(smoothstep(seen, 0.2, 0.7), smoothstep(mirror(seen), 0.2, 0.7))[..., None]
        flat = flat + (mirror(soft) - soft) * 0.5 * both
        # Sweat and wrinkles on the forehead, which fade into the plain skin above
        calm = smoothstep(positions[..., 2], brow_height + 0.006, brow_height + 0.016)[..., None] * 0.65
        flat = flat + (tone - flat) * calm
        own = flat.mean(-1, keepdims=True)
        hue = flat - own - (np.log(skin_color) - np.log(skin_color).mean())
        most = np.where(positions[..., 2] > lip_height + 0.017, 0.05, 0.13)[..., None]
        flat = np.exp(flat - hue + np.clip(hue, -most, most))
        if photo["size"] < 400.0:
            # The pores and spots of the skin texture for what the small picture does not show
            detail = np.log(base + 4.0) - cv2.GaussianBlur(np.log(base + 4.0), (0, 0), 3.0)
            flat = flat * np.exp(0.8 * detail)
        if not photo["mouth"]:
            # A laughing mouth does not lie on closed lips: they stay the plain skin's,
            # and so do the folds beside them
            across, up = np.abs(positions[..., 0]), positions[..., 2] - lip_height
            smile = np.hypot(across / 0.044, (up - 0.004) / 0.0215)
            seen = seen * smoothstep(smile, 0.8, 1.25)
        coverage = np.maximum(coverage, np.maximum(seen, mirror(seen)))
        importance = (seen**2 * photo["weight"] * min(photo["size"], 900.0) / 900.0).astype(np.float32)
        for picture, share in ((flat, importance), (mirror(flat), mirror(importance) * 0.02)):
            total += picture * share[..., None]
            weight_sum += share
    face = total / np.maximum(weight_sum, 1e-6)[..., None]
    alpha = region * smoothstep(cv2.GaussianBlur(coverage, (0, 0), 8), 0.15, 0.8)
    face[weight_sum < 1e-5] = skin_color
    return np.dstack([np.clip(face, 0, 255), alpha * 255]).round().astype(np.uint8)


def soften(painted, base, plain, keep):
    """The painted face with the light of the face `plain` (see blend_faces.py), and `keep` (0 to 1) of what the
    photo shows: for photos in hard light, whose shadows are no part of the face."""
    path = os.path.join(GAME, "assets", "textures", "players", "faces", "plain", plain + ".png")
    other = cv2.resize(cv2.imread(path, cv2.IMREAD_UNCHANGED), (SIZE, SIZE), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    alpha = np.maximum(painted[..., 3], other[..., 3]) / 255.0
    skin = cv2.GaussianBlur(base, (0, 0), 24.0)
    plain_face = np.log(np.maximum(other[..., 2::-1] / 255.0 * 2.0 ** (1 / 2.2), 0.02))
    own = np.log(np.maximum(painted[..., :3] / np.maximum(skin, 1.0), 0.02))
    own *= painted[..., 3:] / 255.0
    # Broad light and shade from the plain face, the features of both
    broad = lambda image: cv2.GaussianBlur(image, (0, 0), 38.0)
    features = own - broad(own)
    result = np.exp(broad(plain_face) + keep * features + (1.0 - keep) * (plain_face - broad(plain_face))) * skin
    return np.dstack([np.clip(result, 0, 255), alpha * 255.0]).round().astype(np.uint8)


def appearance_skin(name):
    """The skin texture and tint of a player (see PlayerAppearance)."""
    tint, texture = np.ones(3), "light"
    for source in ("base", name):
        # In its own file, or in the player's data
        paths = [os.path.join(RESOURCES, folder, source + ".tres") for folder in ("appearances", "data")]
        path = next((p for p in paths if os.path.exists(p)), None)
        if path is None:
            continue
        with open(path) as resource:
            text = resource.read()
        found = re.search(r"players/skin/(\w+)\.png", text)
        texture = found[1] if found else texture
        found = re.search(r"^skin_tint = Color\(([^)]*)\)", text, re.M)
        tint = np.array([float(v) for v in found[1].split(",")[:3]]) if found else tint
    skin = cv2.cvtColor(cv2.imread(os.path.join(SKINS, texture + ".png")), cv2.COLOR_BGR2RGB)
    return skin, tint


def load_photo(entry, folder, own):
    if "file" in entry:
        image = cv2.imread(os.path.join(own, entry["file"]), cv2.IMREAD_UNCHANGED)
        assert image is not None, "No picture " + os.path.join(own, entry["file"])
        color = image[..., :3].astype(np.float32)
        if image.shape[2] == 4:
            # Cut out: onto grey
            alpha = image[..., 3:] / 255.0
            color = color * alpha + 128.0 * (1.0 - alpha)
        large = cv2.resize(color, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        return cv2.cvtColor(np.clip(large, 0, 255).astype(np.uint8), cv2.COLOR_BGR2RGB)
    path = os.path.join(folder, urllib.parse.quote(entry["title"], safe="")[:150])
    if not os.path.exists(path):
        request = urllib.request.Request(entry["url"], headers=USER_AGENT)
        with urllib.request.urlopen(request, timeout=40) as response:
            data = response.read()
        with open(path, "wb") as file:
            file.write(data)
        time.sleep(2.0)
    image = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    if "box" in entry:
        x0, y0, x1, y1 = entry["box"]
        image = image[y0:y1, x0:x1]
    return image


def photo_crop(photo, size=500):
    points = photo["landmarks"]
    middle, reach = (points.min(0) + points.max(0))[:2] / 2.0, np.ptp(points[:, 1]) * 0.8
    source = np.float32([middle + d for d in ((-reach, -reach), (reach, -reach), (-reach, reach))])
    target = np.float32([(0, 0), (size, 0), (0, size)])
    return cv2.warpAffine(photo["image"], cv2.getAffineTransform(source, target), (size, size), flags=cv2.INTER_AREA)


def turned(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])


def photo_view(head, move, photo):
    return align(head.landmarks + move, as_head_axes(photo["landmarks"]), np.ones(478))[1]


def preview(head, vertices, colors, rotation, size=500):
    """The head with the face's `colors` in soft light, turned by `rotation`, as large as in photo_crop."""
    landmarks = (head.landmarks + 0.0) @ rotation
    span = np.ptp(landmarks[:, 2])
    middle = (landmarks.min(0) + landmarks.max(0)) / 2.0
    points = vertices @ rotation - middle
    normals = vertex_normals(points, head.triangles)
    left, top, extent = RECT
    uvs = np.stack([head.uvs[..., 0] - left, 1.0 - head.uvs[..., 1] - top], -1) / extent * SIZE
    corners = points[head.triangles]
    screen = np.stack([corners[..., 0], -corners[..., 2]], -1) * size / (1.6 * span) + size / 2
    image, covered = rasterize(screen, np.concatenate([corners[..., 1:2], uvs, normals[head.triangles]], -1), (size, size), True)
    color = cv2.remap(colors.astype(np.float32), image[..., 1], image[..., 2], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    normal = image[..., 3:] / np.maximum(np.linalg.norm(image[..., 3:], axis=-1, keepdims=True), 1e-6)
    light = 0.6 + 0.5 * np.clip(normal @ np.array([0.35, -0.75, 0.55]), 0, 1)
    return np.clip(np.where(covered[..., None], color * light[..., None], (90, 110, 130)), 0, 255).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--heads", required=True)
    parser.add_argument("--photos", required=True)
    parser.add_argument("--own", default="", help="folder of the pictures given as \"file\" in faces.json")
    parser.add_argument("--model", required=True)
    parser.add_argument("--debug", help="folder for pictures of the steps")
    parser.add_argument("names", nargs="*")
    args = parser.parse_args()
    with open(os.path.join(ROOT, "player", "faces", "faces.json")) as file:
        faces = json.load(file)
    landmarker = Landmarker(args.model)
    output = os.path.join(GAME, "assets", "textures", "players", "faces")
    os.makedirs(output, exist_ok=True)
    os.makedirs(args.photos, exist_ok=True)
    for name in args.names or sorted(faces):
        start = time.time()
        skin, tint = appearance_skin(name)
        head = Head(os.path.join(args.heads, name + ".npz"), landmarker, skin)
        photos = []
        for entry in faces[name]:
            image = load_photo(entry, args.photos, args.own)
            landmarks = landmarker.find(image)
            if landmarks is None:
                print("NO FACE", name, entry["title"])
                continue
            size = np.ptp(landmarks[:, 1])
            photos.append({"image": image, "landmarks": landmarks, "weight": entry.get("weight", 1.0), "size": size / (3.0 if "file" in entry else 1.0), "use": entry.get("use", "both"), "mouth": entry.get("mouth", True), "title": entry.get("title", entry.get("file"))})
            if "forehead" in entry:
                photos[-1]["forehead"] = entry["forehead"]
        move = displacements(head, [p for p in photos if p["use"] != "paint"])
        result, eyes = warp(head, move)
        moved = head.vertices + result
        size = skin.shape[0]
        left, top, extent = RECT
        crop = skin[round(top * size) : round((top + extent) * size), round(left * size) : round((left + extent) * size)]
        # The tint multiplies the linear color
        linear = (cv2.resize(crop, (SIZE, SIZE)) / 255.0) ** 2.2 * tint**2.2
        base = (linear ** (1 / 2.2) * 255.0).astype(np.float32)
        painted = paint(head, moved, move, [p for p in photos if p["use"] != "shape"], base)
        softened = faces[name][0].get("soften")
        if softened:
            painted = soften(painted, base, *softened)
        shares = [s for s in map(forehead_share, [p for p in photos if p["use"] != "paint"]) if s]
        share = float(np.clip(np.mean(shares), 0.25, 0.62)) if shares else TYPICAL_FOREHEAD
        hairline = hairline_elevation(head, moved, move, share)
        cv2.imwrite(os.path.join(output, name + ".png"), cv2.cvtColor(painted, cv2.COLOR_RGBA2BGRA))
        np.savez_compressed(
            os.path.join(ROOT, "player", "faces", name + ".npz"), move=result.astype(np.float32), eyes=eyes.astype(np.float32),
            hairline=np.float32(hairline),
        )
        if args.debug:
            alpha = painted[..., 3:] / 255.0
            shown = (painted[..., :3] * alpha + base * (1 - alpha)).astype(np.uint8)
            pictures = [np.vstack([photo_crop(p) for p in (photos * 2)[:2]])]
            # Beside each photo the head from where the photo was taken
            for vertices, colors in ((moved, base), (moved, shown)):
                pictures.append(np.vstack([preview(head, vertices, colors, photo_view(head, move, p)) for p in (photos * 2)[:2]]))
            pictures.append(np.vstack([preview(head, moved, shown, turned(0.0)), preview(head, moved, shown, turned(1.2))]))
            both = np.hstack(pictures)
            cv2.imwrite(os.path.join(args.debug, name + "_face.jpg"), cv2.cvtColor(both, cv2.COLOR_RGB2BGR))
            cv2.imwrite(os.path.join(args.debug, name + "_uv.jpg"), cv2.cvtColor(np.rot90(shown, 3), cv2.COLOR_RGB2BGR))
        for photo in photos:
            # The skin's color in the picture, as a tint over the skin texture, for the appearance's skin_tint
            cheeks = photo["landmarks"][[50, 280, 101, 330, 205, 425, 36, 266, 118, 347], :2].round().astype(int)
            color = np.median([photo["image"][y - 4 : y + 5, x - 4 : x + 5].reshape(-1, 3).mean(0) for x, y in cheeks], 0)
            plain = np.median(cv2.resize(crop, (256, 256))[100:160, 60:120].reshape(-1, 3), 0)
            print("  tint", name, np.round(color / plain, 3).tolist(), color.round().tolist(), photo["title"])
        print("%s: %d photos, forehead %.2f (%d seen), hairline %.0f, moved up to %.1f mm, %.0f s" % (name, len(photos), share, len(shares), hairline, 1000 * np.linalg.norm(result, axis=1).max(), time.time() - start), flush=True)


if __name__ == "__main__":
    main()
    os._exit(0)  # MediaPipe does not shut down cleanly
