# Tracks the racket of a captured stroke in its video and writes how it was swung, which
# tools/blender/build_player_animations.py gives the player's racket hand: GVHMR captures neither the wrist
# nor the racket.
#
# Run it with GVHMR's Python environment, from the GVHMR checkout, after gvhmr_to_npz.py and after entering the
# stroke in CAPTURES (or one of the VERSION_CAPTURES or COMPLETE_CAPTURES) and TURNS of build_player_animations.py:
#   cd ~/opt/GVHMR && .venv/bin/python <pelota-files>/tools/mocap/track_racket.py sinner_forehand ...
#
#   --clip NAME      GVHMR's output of the clip (outputs/demo/<NAME>), if it is not named like the motion file
#   --overlay DIR    draws the racket found over the video, to check it: 16 moments around contact and in the finish
#
# It needs the weights of yolov8m-seg.pt (Ultralytics, release v8.2.0) in inputs/checkpoints/yolo.
#
# 1. A segmentation network outlines the racket in the frames around contact.
# 2. For every frame the orientation is searched in which a racket held in the captured hand has this outline.
#    What a single picture leaves open (whether the racket points toward the camera or away from it) is decided
#    by the frames before and after, by the usual swing of the stroke (RACKET_SWINGS), weakly, and by the
#    strings, which meet the ball square. The finish of a two-handed backhand is known to be behind the head (FINISH). Both faces look the same: the forearm, which can only turn so far, tells
#    which one it is.
# 3. The orientations are smoothed as far as the outlines allow.
#
# player/mocap/rackets/<motion file>.npz holds, in the coordinates of the motion file:
#   times    (N,)     seconds after contact
#   shaft    (N, 3)   direction from the hand to the racket's head
#   normal   (N, 3)   direction the hitting face looks
#   weights  (N,)     share the racket follows them with: 0 where it was not seen

import argparse
import ast
import os
import sys

import cv2
import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation, Slerp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ".")
from gvhmr_to_npz import NUM_JOINTS, SMPL_PARENTS, Y_UP_TO_Z_UP, axis_angle_to_matrix, rest_joints  # noqa: E402

FILES_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
TABLES = ("RACKET_SWINGS", "TURNS", "CAPTURES", "VERSION_CAPTURES", "SECOND_VERSION_CAPTURES", "COMPLETE_CAPTURES", "SECOND_COMPLETE_CAPTURES", "DEFENCE_CAPTURES")
WEIGHTS = "inputs/checkpoints/yolo/yolov8m-seg.pt"
RACKET_CLASS = 38
CROP = 640
# Seconds after contact the racket is tracked until (it is tracked from the first picture of the clip on), and the frames looked at
# per second
WINDOW = {"serve": 1.0, "": 1.3}
RATE = 60.0
# Direction (rad, like _yaw() of import_mocap_animation.py) the hips point to their left in at the start of a clip:
# that of the stroke's reference there
START_YAW = {"serve": -1.3824, "slice": 1.8258}
# Racket: distance (m) from the wrist to the tip, length and width of the head
TIP = 0.665
HEAD = (0.34, 0.256)
RIGHT_WRIST, RIGHT_ELBOW, RIGHT_SHOULDER, KEYPOINT_WRIST = 21, 19, 17, 10
# The racket in the hand (see motion_rig.py)
RACKET_SHAFT, RACKET_NORMAL = np.array([0.082, 0.369, 0.926]), np.array([-0.987, -0.105, 0.119])
# How far (degrees, supinated is positive) the forearm is turned in a stroke, and how far to both sides of that it can go.
# A server turns the palm to the head in the drop and pronates into the ball.
FOREARM_TWIST = {"serve": 45.0, "forehand": -25.0, "slice": -25.0, "backhand": 10.0}
TWIST_REACH = 75.0
# Weight of the usual swing, and how far the racket's axes may turn away from an even turn (per frame, squared)
PRIOR = 2.5
UNEVENNESS = 0.15
# What a turn of the wrist costs, the angle (degrees, in 1/60 s) that costs 1: on the way through the pictures, in choosing the face, and
# in the final, smooth way. Where the video hides the racket, or leaves open how it is held, the wrist stays as it is instead of
# waving the racket about.
WRIST_TURN, FACE_TURN, WRIST_CALM = 14.0, 22.0, 9.0
# A two-handed backhand ends with the racket behind the head or the back. From one camera that looks the same as in front of the
# face, so it has to be said: the seconds after contact between which the racket is there (it comes and goes over the times
# outside), how far (cosine) its shaft points away from the net at least and at most, how far to the player's left at least (a
# camera beside the court leaves that open), and the weight of it.
FINISH = (0.20, 0.30, 0.42, 0.56)
FINISH_BACK, FINISH_LEFT, FINISH_WEIGHT = (0.30, 0.80), 0.35, 120.0
# The strokes which come there at other times by their video, and those which end beside or in front of the body (None)
FINISHES = {
    "djokovic_backhand_3": (0.20, 0.28, 0.52, 0.64),
    "sinner_backhand_3": (0.13, 0.20, 0.36, 0.48),
    "korda_backhand": (0.24, 0.36, 0.60, 0.75),
    "nakashima_backhand": (0.15, 0.21, 0.35, 0.46),
    "khachanov_backhand": (0.20, 0.30, 0.50, 0.62),
    "zandschulp_backhand": (0.18, 0.26, 0.48, 0.60),
    "deminaur_backhand_2": (0.26, 0.34, 0.52, 0.64),
    "medvedev_backhand_3": (0.18, 0.27, 0.50, 0.66),
    "giron_backhand": None,
    "nakashima_backhand_2": None,
    "norrie_backhand": None,
    "mannarino_backhand": None,
}
# Where the video shows a blurred racket that no outline fits, told by eye: (seconds after contact, direction from the hand to the
# racket's head: right, up, away from the net), the time (s) it counts for to both sides, and its weight against PRIOR.
SHAFTS = {
    "running_forehand_2": (
        (0.233, (0.15, 0.98, 0.00)),
        (0.267, (0.60, 0.75, 0.12)),
        (0.3, (1.00, 0.05, 0.20)),
        (0.333, (0.95, -0.30, 0.20)),
        (0.4, (0.85, -0.50, 0.12)),
    ),
}
SHAFT_TIME, SHAFT_WEIGHT = 0.05, 40.0
# Most a wrong outline can cost: a clear one has to win against the evenness in the fast part of the swing.
OUTLIER = 120.0
# An outline farther off than this (m) does not count.
SEEN = 0.045
# Share of the frames around contact the racket has to be found in
MIN_FOUND = 0.44
# The least cosine between racket and forearm when a serve is hit
SERVE_REACH = 0.87
# Most the contact entered for a serve may be off (s)
MAX_LATENESS = 0.035
FLIP = np.diag([-1.0, 1.0, -1.0])
GAME_FROM_BLENDER = np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])


def normalized(vector):
    return vector / np.maximum(np.linalg.norm(vector, axis=-1, keepdims=True), 1e-9)


# Orientation with y along `shaft` and z as near to `normal` as possible (columns).
def frame(shaft, normal):
    normal = normalized(normal - np.sum(normal * shaft, axis=-1, keepdims=True) * shaft)
    return np.stack([np.cross(shaft, normal), shaft, normal], axis=-1)


def smoothstep(share):
    share = np.clip(share, 0.0, 1.0)
    return share * share * (3.0 - 2.0 * share)


def _outline_points():
    angles = np.linspace(0.0, 2.0 * np.pi, 28, endpoint=False)
    length, width = HEAD[0] / 2.0, HEAD[1] / 2.0
    head = np.stack([width * np.sin(angles), TIP - length + length * np.cos(angles), 0.0 * angles], axis=1)
    return np.concatenate([head, [[0.0, 0.12, 0.0], [0.0, 0.22, 0.0]]])


# Orientations all around, about 8 degrees apart; the racket looks the same turned by half a turn.
def _orientations():
    count = 700
    index = np.arange(count) + 0.5
    polar, around = np.arccos(1.0 - 2.0 * index / count), np.pi * (1.0 + 5.0**0.5) * index
    shafts = np.stack([np.cos(around) * np.sin(polar), np.sin(around) * np.sin(polar), np.cos(polar)], axis=1)
    side = np.where(np.abs(shafts[:, :1]) < 0.8, [[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]])
    rolls = np.linspace(0.0, np.pi, 12, endpoint=False)
    frames = frame(shafts, side)
    return np.concatenate([frames @ Rotation.from_rotvec([0.0, roll, 0.0]).as_matrix() for roll in rolls])


OUTLINE = _outline_points()
ORIENTATIONS = _orientations()
QUATERNIONS = Rotation.from_matrix(ORIENTATIONS).as_quat()
FLIPPED = Rotation.from_matrix(ORIENTATIONS @ FLIP).as_quat()
_angles = np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False)
SIDES = np.stack([np.cos(_angles), np.sin(_angles)], axis=1)


def load_tables():
    path = os.path.join(FILES_ROOT, "tools", "blender", "build_player_animations.py")
    tables = {}
    with open(path) as file:
        for node in ast.parse(file.read()).body:
            if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") in TABLES:
                tables[node.targets[0].id] = ast.literal_eval(node.value)
    return tables


# Like curve() of motion_rig.py
def curve(key_times, keys, times):
    slopes = np.gradient(keys, key_times, axis=0)
    index = np.clip(np.searchsorted(key_times, times) - 1, 0, len(key_times) - 2)
    span = key_times[index + 1] - key_times[index]
    u, span = np.clip((times - key_times[index]) / span, 0.0, 1.0)[:, None], span[:, None]
    return (
        (2 * u**3 - 3 * u**2 + 1) * keys[index]
        + (u**3 - 2 * u**2 + u) * span * slopes[index]
        + (3 * u**2 - 2 * u**3) * keys[index + 1]
        + (u**3 - u**2) * span * slopes[index + 1]
    )


# Rotations and positions of the body's joints in `frames`.
def _joints(params, frames):
    orient = params["global_orient"].numpy().astype(float)[frames]
    pose = params["body_pose"].numpy().astype(float)[frames].reshape(-1, NUM_JOINTS - 1, 3)
    local = axis_angle_to_matrix(np.concatenate([orient[:, None], pose], axis=1))
    rest, _ = rest_joints(params["betas"].numpy().astype(float).mean(axis=0))
    rotations, positions = np.empty_like(local), np.empty((len(local), NUM_JOINTS, 3))
    rotations[:, 0] = local[:, 0]
    positions[:, 0] = rest[0] + params["transl"].numpy().astype(float)[frames]
    for joint in range(1, NUM_JOINTS):
        parent = SMPL_PARENTS[joint]
        rotations[:, joint] = rotations[:, parent] @ local[:, joint]
        offset = np.einsum("fij,j->fi", rotations[:, parent], rest[joint] - rest[parent])
        positions[:, joint] = positions[:, parent] + offset
    return rotations, positions


# Outlines (confidence, points) of the rackets in `frames` of the video, looked for around the player.
def detect(model, video, frames, keypoints):
    capture = cv2.VideoCapture(video)
    found = []
    for index in range(frames[-1] + 1):
        read, image = capture.read()
        if not read:
            break
        if index not in frames:
            continue
        low, high = keypoints[index, :, :2].min(axis=0), keypoints[index, :, :2].max(axis=0)
        size = int(max((high - low).max() * 1.75, 200.0))
        x, y = ((low + high - size) / 2.0).astype(int)
        height, width = image.shape[:2]
        borders = [max(0, border) for border in (-y, y + size - height, -x, x + size - width)]
        image = cv2.copyMakeBorder(image, *borders, cv2.BORDER_REPLICATE)
        image = image[max(0, y) : max(0, y) + size, max(0, x) : max(0, x) + size]
        result = model.predict(
            image, imgsz=CROP, conf=0.05, classes=[RACKET_CLASS], verbose=False, retina_masks=True
        )[0]
        outlines = []
        if result.masks is not None:
            for points, confidence in zip(result.masks.xy, result.boxes.conf.tolist()):
                if len(points) > 4:
                    outlines.append((confidence, points + [x, y]))
        found.append(outlines)
    return found


class Tracker:
    def __init__(self, name, clip, tables, model):
        self.name = name
        captures = {**tables["CAPTURES"], **tables["VERSION_CAPTURES"], **tables["SECOND_VERSION_CAPTURES"], **tables["COMPLETE_CAPTURES"], **tables["SECOND_COMPLETE_CAPTURES"], **tables["DEFENCE_CAPTURES"]}
        file, self.stroke_type, start, _, _, hit = captures[name]
        self.file, folder = file, os.path.join("outputs", "demo", clip or file[:-4])
        self.video = os.path.join(folder, "0_input_video.mp4")
        motion = np.load(os.path.join(FILES_ROOT, "player", "mocap", file))
        results = torch.load(os.path.join(folder, "hmr4d_results.pt"), map_location="cpu")
        keypoints = torch.load(os.path.join(folder, "preprocess", "vitpose.pt"), map_location="cpu").numpy()
        count, fps = len(motion["pelvis"]), float(motion["fps"])
        if count != len(keypoints):
            sys.exit("%s: the motion file does not have the video's frames" % name)

        after = WINDOW.get(self.stroke_type, WINDOW[""])
        contact, step = hit * fps + start, max(1, round(fps / RATE))
        first = int(contact) - step * ((int(contact) - start) // step)
        self.frames = np.arange(first, min(count - 1, int(contact + after * fps)) + 1, step)
        self.times = (self.frames - contact) / fps
        self.outlines = detect(model, self.video, self.frames.tolist(), keypoints)

        # The arm in the camera's axes
        turned, joints = _joints(results["smpl_params_incam"], self.frames)
        world, _ = _joints(results["smpl_params_global"], self.frames)
        self.wrist = joints[:, RIGHT_WRIST]
        self.forearm = normalized(self.wrist - joints[:, RIGHT_ELBOW])
        self.camera = results["K_fullimg"].numpy()[self.frames].astype(float)
        self.arm = turned[:, RIGHT_ELBOW]
        self.elbow_axis = np.cross(joints[:, RIGHT_ELBOW] - joints[:, RIGHT_SHOULDER], self.forearm)
        self.scale = self.camera[:, 0, 0] / self.wrist[:, 2]  # pixels per metre
        self.wrist_pixel = self._project(self.wrist[:, None])[:, 0]
        self.keypoint = keypoints[self.frames, KEYPOINT_WRIST]

        # From the camera's axes to those of the motion file and of the game, the clip turned like in the game
        self.to_motion = Y_UP_TO_Z_UP @ world[:, 0] @ turned[:, 0].transpose(0, 2, 1)
        left = motion["global_rots"][start, 0] @ (motion["rest_joints"][1] - motion["rest_joints"][2])
        turn = START_YAW.get(self.stroke_type, 0.0) - np.arctan2(left[1], left[0])
        turn -= np.radians(tables["TURNS"].get(name, 0.0))
        self.to_game = GAME_FROM_BLENDER @ Rotation.from_euler("z", turn).as_matrix() @ self.to_motion
        self._usual_swing(tables["RACKET_SWINGS"])

    def _usual_swing(self, swings):
        kinds = ("backhand_one_handed", "backhand_slice", "backhand_drop", "backhand_volley", "forehand_drop")
        kinds += ("forehand_volley", "forehand", "backhand", "serve")
        self.face, keys = swings[next(kind for kind in kinds if kind in self.name)]
        keys = keys[1:-1]
        key_times = np.array([key[0] for key in keys])
        self.usual_shaft, self.usual_normal = (
            normalized(curve(key_times, normalized(np.array([key[part] for key in keys])), self.times))
            for part in (1, 2)
        )
        outside = np.maximum(key_times[0] - self.times, self.times - key_times[-1])
        self.usual_share = np.clip(1.0 - outside / 0.1, 0.0, 1.0)
        finish = FINISHES.get(self.name, FINISH) if self.stroke_type == "backhand" and "one_handed" not in self.name else None
        self.finish_share = smoothstep(np.interp(self.times, finish, (0.0, 1.0, 1.0, 0.0))) if finish else 0.0 * self.times
        self._told_shafts()
        self._meet_ball(0.0)

    def _told_shafts(self):
        self.told, self.told_share = np.zeros((len(self.times), 3)), 0.0 * self.times
        if self.name not in SHAFTS:
            return
        key_times = np.array([time for time, _ in SHAFTS[self.name]])
        self.told = normalized(curve(key_times, normalized(np.array([shaft for _, shaft in SHAFTS[self.name]])), self.times))
        outside = np.maximum(key_times[0] - self.times, self.times - key_times[-1])
        self.told_share = SHAFT_WEIGHT * np.clip(1.0 - outside / SHAFT_TIME, 0.0, 1.0)

    def _meet_ball(self, time):
        self.contact = int(np.argmin(np.abs(self.times - time)))
        self.contact_share = np.exp(-(((self.times - time) / 0.022) ** 2))

    def _project(self, points):
        pixels = points[..., :2] / points[..., 2:]
        focal = np.stack([self.camera[:, 0, 0], self.camera[:, 1, 1]], axis=1)
        return pixels * focal[:, None] + self.camera[:, None, :2, 2]

    # The outline of the held racket in every frame: its extent to all SIDES from the wrist (m), the sides
    # that count (not the handle's, which the hand covers) and its confidence.
    def _observe(self):
        self.seen, self.sides, self.extents, self.confidence = [], [], [], []
        for i, outlines in enumerate(self.outlines):
            base = self.wrist_pixel[i]
            keypoint, sure = self.keypoint[i, :2], self.keypoint[i, 2] >= 0.5
            if sure and np.linalg.norm(keypoint - base) <= 0.25 * self.scale[i]:
                base = (base + 2.0 * keypoint) / 3.0
            best = None
            for confidence, points in outlines:
                points = (points - base) / self.scale[i]
                distances = np.linalg.norm(points, axis=1)
                score = confidence - distances.min() * 0.5
                if distances.min() < 0.40 and 0.12 < distances.max() < 1.0 and (best is None or score > best[0]):
                    best = (score, confidence, points)
            if best is None:
                continue
            _, confidence, points = best
            middle = normalized((points.max(axis=0) + points.min(axis=0)) / 2.0)
            self.seen.append(i)
            self.sides.append((SIDES @ middle > -0.35).astype(float))
            self.extents.append((points @ SIDES.T).max(axis=0))
            self.confidence.append(np.clip(confidence / 0.4, 0.3, 1.0))

    # Cost of every orientation in the frame `i`.
    def _costs(self, i):
        shafts, normals = ORIENTATIONS[:, :, 1], ORIENTATIONS[:, :, 2]
        usual_shaft, usual_normal = self.to_game[i].T @ self.usual_shaft[i], self.to_game[i].T @ self.usual_normal[i]
        costs = 2.0 * PRIOR * self.usual_share[i] * (1.0 - shafts @ usual_shaft)
        costs += 0.8 * PRIOR * self.usual_share[i] * (1.0 - np.abs(normals @ usual_normal))
        right, behind = shafts @ self.to_game[i].T[:, 0], shafts @ self.to_game[i].T[:, 2]
        off = np.abs(behind - np.clip(behind, *FINISH_BACK)) + np.maximum(right + FINISH_LEFT, 0.0)
        costs += FINISH_WEIGHT * self.finish_share[i] * off
        costs += self.told_share[i] * (1.0 - shafts @ self.to_game[i].T @ self.told[i])
        # The wrist does not let the head come back beside the elbow.
        costs += 300.0 * np.maximum(0.0, -0.45 - shafts @ self.forearm[i]) ** 2
        if i not in self.seen:
            return costs
        index = self.seen.index(i)
        sides, extents = self.sides[index], self.extents[index]
        points = np.einsum("sij,pj->spi", ORIENTATIONS, OUTLINE) + self.wrist[i]
        focal = np.array([self.camera[i, 0, 0], self.camera[i, 1, 1]])
        points = points[..., :2] / points[..., 2:] * focal + self.camera[i, :2, 2] - self.wrist_pixel[i]
        points /= self.scale[i]
        misses = extents - np.stack([(points @ side).max(axis=1) for side in SIDES], axis=1)
        # The captured wrist may be some centimetres off.
        system = (SIDES * sides[:, None]).T @ SIDES + np.eye(2) * sides.sum() * 0.32
        shift = misses * sides @ SIDES @ np.linalg.inv(system)
        misses = misses - shift @ SIDES.T
        outline = (sides * misses**2).sum(axis=1) / sides.sum() / 0.02**2
        outline += (shift**2).sum(axis=1) / 0.05**2 * 0.5
        return costs + np.minimum(outline, OUTLIER) * self.confidence[index]

    # At contact the strings face the ball, and a serve is hit with the racket nearly in line with the forearm.
    def _contact_costs(self, i):
        shafts, normals = ORIENTATIONS[:, :, 1], ORIENTATIONS[:, :, 2]
        costs = np.maximum(0.0, 0.97 - np.abs(normals @ self.to_game[i].T @ self.usual_normal[self.contact]))
        if self.stroke_type == "serve":
            costs += np.maximum(0.0, SERVE_REACH - shafts @ self.forearm[i]) ** 2
        return 300.0 * self.contact_share[i] * costs

    # The cheapest way through the orientations of all frames.
    def _path(self, frame_costs):
        kept = 500
        costs = [cost + self._contact_costs(i) for i, cost in enumerate(frame_costs)]
        best = [np.argsort(cost)[:kept] for cost in costs]
        total, back = costs[0][best[0]], []
        for i in range(1, len(costs)):
            before, now = best[i - 1], QUATERNIONS[best[i]]
            cosine = np.maximum(np.abs(QUATERNIONS[before] @ now.T), np.abs(FLIPPED[before] @ now.T))
            turns = 2.0 * np.arccos(np.clip(cosine, 0.0, 1.0))
            gap = self.times[i] - self.times[i - 1]
            sums = total[:, None] + 1.5 * (np.maximum(turns - 0.12, 0.0) / (np.radians(1100.0) * gap)) ** 2
            # The same seen from the forearm: how far the wrist turns
            carried = Rotation.from_matrix(self.arm[i] @ self.arm[i - 1].T)
            was, flipped = ((carried * Rotation.from_quat(q[before])).as_quat() for q in (QUATERNIONS, FLIPPED))
            cosine = np.maximum(np.abs(was @ now.T), np.abs(flipped @ now.T))
            turns = 2.0 * np.arccos(np.clip(cosine, 0.0, 1.0))
            sums += (np.maximum(turns - 0.10, 0.0) / (np.radians(WRIST_TURN) * gap * RATE)) ** 2
            back.append(sums.argmin(axis=0))
            total = sums.min(axis=0) + costs[i][best[i]]
        index = int(total.argmin())
        path = [best[-1][index]]
        for i in range(len(back) - 1, -1, -1):
            index = int(back[i][index])
            path.append(best[i][index])
        return self._choose_faces(ORIENTATIONS[path[::-1]])

    # Both faces of the racket look the same. Every frame gets the one the forearm can turn there without turning farther
    # than an arm does, at contact the one that meets the ball.
    def _choose_faces(self, rackets):
        both = np.stack([rackets, rackets @ FLIP])
        costs = np.zeros((2, len(rackets)))
        length = np.linalg.norm(self.elbow_axis, axis=1)
        axis = self.elbow_axis / length[:, None]
        bent = np.clip(length / np.median(length), 0.2, 1.0)
        for side in range(2):
            held = both[side] * [self.face, 1.0, self.face]
            hand = (held @ frame(RACKET_SHAFT, RACKET_NORMAL).T)[:, :, 0]
            flat = hand - np.sum(hand * self.forearm, axis=1, keepdims=True) * self.forearm
            sine = np.sum(np.cross(axis, flat) * self.forearm, axis=1)
            twist = np.degrees(np.arctan2(sine, np.sum(axis * flat, axis=1)))
            beyond = np.abs((twist - FOREARM_TWIST[self.stroke_type] + 180.0) % 360.0 - 180.0) - TWIST_REACH
            costs[side] = bent * (np.maximum(0.0, beyond) / 25.0) ** 2
            if (self.to_game[self.contact] @ both[side][self.contact])[:, 2] @ self.usual_normal[self.contact] < 0.0:
                costs[side][self.contact] = 1.0e6
        total, back = costs[:, 0], []
        for i in range(1, len(rackets)):
            traces = np.einsum("aij,bij->ab", self.arm[i - 1].T @ both[:, i - 1], self.arm[i].T @ both[:, i])
            turns = np.degrees(np.arccos(np.clip((traces - 1.0) / 2.0, -1.0, 1.0)))
            sums = total[:, None] + (turns / FACE_TURN) ** 2
            back.append(sums.argmin(axis=0))
            total = sums.min(axis=0) + costs[:, i]
        side = int(total.argmin())
        sides = [side]
        for step in reversed(back):
            side = int(step[side])
            sides.append(side)
        return both[sides[::-1], np.arange(len(rackets))]

    def track(self):
        self._observe()
        frame_costs = [self._costs(i) for i in range(len(self.frames))]
        rackets = self._path(frame_costs)
        if self.stroke_type == "serve":
            self._meet_ball(self._lateness(rackets))
            rackets = self._path(frame_costs)
        start = torch.tensor(rackets)
        count, seen = len(self.frames), self.seen
        vectors = torch.zeros(count, 3, dtype=torch.float64, requires_grad=True)
        shifts = torch.zeros(count, 2, dtype=torch.float64, requires_grad=True)
        outline, all_sides, wrist = torch.tensor(OUTLINE), torch.tensor(SIDES), torch.tensor(self.wrist)[:, None]
        focal = torch.tensor(np.stack([self.camera[:, 0, 0], self.camera[:, 1, 1]], axis=1))[:, None]
        origin = torch.tensor(self.camera[:, :2, 2] - self.wrist_pixel)[:, None]
        scale = torch.tensor(self.scale)[:, None, None]
        sides, extents = torch.tensor(np.array(self.sides)), torch.tensor(np.array(self.extents))
        confidence = torch.tensor(np.array(self.confidence))
        back = self.to_game.transpose(0, 2, 1)
        usual = torch.tensor(np.einsum("nij,nj->ni", back, self.usual_shaft))
        square = torch.tensor(back @ self.usual_normal[self.contact])
        usual_share, contact_share = torch.tensor(self.usual_share), torch.tensor(self.contact_share)
        forearm = torch.tensor(self.forearm)
        to_right, away = torch.tensor(back[:, :, 0].copy()), torch.tensor(back[:, :, 2].copy())
        finish_share = torch.tensor(self.finish_share)
        arm = torch.tensor(self.arm.transpose(0, 2, 1).copy())
        between = torch.tensor(np.diff(self.times) * RATE)
        told, told_share = torch.tensor(np.einsum("nij,nj->ni", back, self.told)), torch.tensor(self.told_share)
        gaps = np.diff(self.times) * RATE
        gaps = torch.tensor((gaps[1:] + gaps[:-1]) / 2.0)[:, None, None]

        def turned():
            x, y, z = vectors.unbind(-1)
            none = 0.0 * x
            skew = torch.stack([none, -z, y, z, none, -x, -y, x, none], dim=-1).reshape(-1, 3, 3)
            return torch.matrix_exp(skew) @ start

        def misses(rackets):
            points = torch.einsum("nij,pj->npi", rackets, outline) + wrist
            points = ((points[..., :2] / points[..., 2:] * focal + origin) / scale)[seen]
            reach = torch.logsumexp(torch.einsum("npi,ki->nkp", points, all_sides) * 400.0, dim=-1) / 400.0
            off = extents - reach - shifts[seen] @ all_sides.T
            return (sides * off**2).sum(dim=1) / sides.sum(dim=1)

        def cost():
            optimizer.zero_grad()
            rackets = turned()
            outline_cost = misses(rackets) / 0.012**2
            total = (OUTLIER * outline_cost / (outline_cost + OUTLIER) * confidence).sum()
            uneven = (rackets[2:] - 2.0 * rackets[1:-1] + rackets[:-2]) / gaps**2
            total = total + (uneven**2).sum() / UNEVENNESS**2
            total = total + 0.5 * (shifts**2).sum() / 0.05**2 + 0.5 * ((shifts[1:] - shifts[:-1]) ** 2).sum() / 0.02**2
            held = arm @ rackets
            wrist_turns = ((held[1:] - held[:-1]) ** 2).sum(dim=(1, 2)) / 2.0
            total = total + (wrist_turns / between).sum() / np.radians(WRIST_CALM) ** 2
            shaft, normal = rackets[:, :, 1], rackets[:, :, 2]
            total = total + 0.5 * PRIOR * (usual_share * (1.0 - (shaft * usual).sum(dim=1))).sum()
            total = total + 200.0 * (torch.relu(-0.4 - (shaft * forearm).sum(dim=1)) ** 2).sum()
            behind = (shaft * away).sum(dim=1)
            off = torch.relu(FINISH_BACK[0] - behind) + torch.relu(behind - FINISH_BACK[1])
            off = off + torch.relu((shaft * to_right).sum(dim=1) + FINISH_LEFT)
            total = total + (FINISH_WEIGHT * finish_share * off).sum()
            total = total + (told_share * (1.0 - (shaft * told).sum(dim=1))).sum()
            open_face = torch.relu(0.97 - torch.abs((normal * square).sum(dim=1)))
            total = total + 300.0 * (contact_share * open_face).sum()
            if self.stroke_type == "serve":
                bent = torch.relu(SERVE_REACH - (shaft * forearm).sum(dim=1))
                total = total + 300.0 * (contact_share * bent**2).sum()
            total.backward()
            return total

        optimizer = torch.optim.LBFGS([vectors, shifts], max_iter=120, line_search_fn="strong_wolfe", history_size=20)
        optimizer.step(cost)
        with torch.no_grad():
            self.rackets = turned().numpy()
            self.errors = np.full(count, np.inf)
            self.errors[seen] = np.sqrt(misses(turned()).numpy())
        self.shifts = shifts.detach().numpy() * self.scale[:, None]
        angles = np.degrees(np.arccos(np.clip(np.sum(self.rackets[:, :, 1] * self.forearm, axis=1), -1.0, 1.0)))
        near = np.abs(self.times) < 0.15
        print(
            "%-28s seen in %d of %d frames, %.1f cm off; racket to forearm: %.0f deg at most before contact, %.0f at it"
            % (
                self.name,
                len(seen),
                count,
                np.median(self.errors[seen]) * 100.0,
                angles[near & (self.times <= self.times[self.contact])].max(),
                angles[self.contact],
            )
        )

    # Seconds the racket of a serve is at its highest after the contact entered for the clip: an error of a picture there
    # is a racket still lying behind the hand.
    def _lateness(self, rackets):
        near = np.abs(self.times) < 0.05
        turned = np.einsum("nij,nj->ni", self.to_game, rackets[:, :, 1])[near, 1]
        times = np.linspace(-0.05, 0.05, 101)
        return float(np.clip(times[np.interp(times, self.times[near], turned).argmax()], -MAX_LATENESS, MAX_LATENESS))

    def save(self):
        core = np.abs(self.times) < 0.25
        found = np.mean(self.errors[core] < SEEN)
        if found < MIN_FOUND:
            print("%s: the racket is lost too often (found in %.0f %%), not written" % (self.name, found * 100.0))
            return
        late = self._lateness(self.rackets) if self.stroke_type == "serve" else 0.0
        rackets = Rotation.from_matrix(self.to_motion @ self.rackets)
        times = np.arange(self.times[0], self.times[-1], 0.5 / RATE)
        rackets = gaussian_filter1d(Slerp(self.times, rackets)(times).as_matrix(), 1.0, axis=0, mode="nearest")
        rackets = frame(normalized(rackets[:, :, 1]), rackets[:, :, 2])
        # Between two pictures that show the racket the wrist goes the calmest way, and it stays as it was after the last one.
        seen = self.times[self.errors < SEEN]
        weights = np.clip((seen.max() + 0.11 - times) / 0.05, 0.0, 1.0)
        weights = gaussian_filter1d(weights, 3.0, mode="nearest") * smoothstep((times - times[0]) / 0.15)
        folder = os.path.join(FILES_ROOT, "player", "mocap", "rackets")
        os.makedirs(folder, exist_ok=True)
        np.savez_compressed(
            os.path.join(folder, self.file),
            times=(times - late).astype(np.float32),
            shaft=rackets[:, :, 1].astype(np.float32),
            normal=rackets[:, :, 2].astype(np.float32),
            weights=weights.astype(np.float32),
        )

    def draw(self, folder):
        size, moments = 200, np.concatenate([np.linspace(-0.25, 0.25, 9), np.linspace(0.30, 0.60, 7)])
        picks = [int(np.argmin(np.abs(self.times - moment))) for moment in moments]
        capture, images = cv2.VideoCapture(self.video), {}
        for index in range(self.frames[max(picks)] + 1):
            images[index] = capture.read()[1]
            images = {key: images[key] for key in images if key == index or key in self.frames[picks]}
        tiles = []
        for pick in picks:
            points = np.concatenate([OUTLINE[:28], [[0.0, 0.0, 0.0], [0.0, TIP, 0.0]]])
            points = points @ self.rackets[pick].T + self.wrist[pick]
            focal = np.array([self.camera[pick, 0, 0], self.camera[pick, 1, 1]])
            points = points[:, :2] / points[:, 2:] * focal + self.camera[pick, :2, 2] + self.shifts[pick]
            zoom = size / (1.9 * self.scale[pick])
            move = size / 2.0 - self.wrist_pixel[pick] * zoom
            image = images[self.frames[pick]]
            tile = cv2.warpAffine(image, np.float32([[zoom, 0, move[0]], [0, zoom, move[1]]]), (size, size))
            points = (points * zoom + move).astype(int)
            color = (0, 255, 255) if self.errors[pick] < SEEN else (0, 120, 255)
            cv2.polylines(tile, [points[:28]], True, color, 1, cv2.LINE_AA)
            cv2.line(tile, points[28].tolist(), points[29].tolist(), (0, 0, 255), 1, cv2.LINE_AA)
            cv2.putText(tile, "%+.2f" % self.times[pick], (4, 14), 0, 0.45, (0, 255, 255), 1)
            tiles.append(tile)
        sheet = np.vstack([np.hstack(tiles[:8]), np.hstack(tiles[8:])])
        cv2.imwrite(os.path.join(folder, self.name + ".jpg"), sheet)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("strokes", nargs="+")
    parser.add_argument("--clip")
    parser.add_argument("--overlay")
    args = parser.parse_args()

    from ultralytics import YOLO

    tables, model = load_tables(), YOLO(WEIGHTS)
    for name in args.strokes:
        tracker = Tracker(name, args.clip, tables, model)
        tracker.track()
        tracker.save()
        if args.overlay:
            tracker.draw(args.overlay)


if __name__ == "__main__":
    main()
