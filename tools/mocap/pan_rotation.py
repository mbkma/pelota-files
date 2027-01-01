# Measures how a camera that stands in one place turns after the player, for GVHMR: its own way (SimpleVO) needs a camera
# that travels and fails with "'NoneType' object has no attribute 'matrix'" on one that only turns.
#
# Run it with GVHMR's Python environment, from the GVHMR checkout, before or after gvhmr_cpu.py has found the player:
#   cd ~/opt/GVHMR && .venv/bin/python <pelota-files>/tools/mocap/pan_rotation.py CLIP.mp4 ...
#
# It writes outputs/demo/<clip>/preprocess/slam_results.pt, which gvhmr_cpu.py (without -s) takes as it is.
#
# Pictures STEP frames apart are laid over each other by what they show around the player: a turn and a zoom. The focal
# length the clip was filmed with is the one that fits best.

import os
import sys

import cv2
import numpy as np
import torch
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp

STEP = 4
SCALE = 0.5
# Fewest points two pictures have to have in common
MIN_POINTS = 25
# Focal lengths tried, in diagonals of the picture
FOCALS = np.geomspace(0.6, 4.0, 12)
# Points of a pair of pictures that are fitted at most
FITTED = 150


def main():
    for path in sys.argv[1:]:
        folder = os.path.join("outputs", "demo", os.path.splitext(os.path.basename(path))[0], "preprocess")
        os.makedirs(folder, exist_ok=True)
        torch.save(_camera(path, os.path.join(folder, "bbx.pt")), os.path.join(folder, "slam_results.pt"))


def _camera(path, boxes_path):
    video = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, frame = video.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(cv2.resize(frame, None, fx=SCALE, fy=SCALE), cv2.COLOR_BGR2GRAY))
    height, width = frames[0].shape
    boxes = torch.load(boxes_path, map_location="cpu")["bbx_xys"].numpy() * SCALE if os.path.exists(boxes_path) else None
    sift, matcher = cv2.SIFT_create(3000, contrastThreshold=0.01), cv2.BFMatcher()
    picked = list(range(0, len(frames), STEP))
    if picked[-1] != len(frames) - 1:
        picked.append(len(frames) - 1)
    found = []
    for index in picked:
        mask = np.full((height, width), 255, np.uint8)
        if boxes is not None:
            x, y, size = boxes[index]
            cv2.rectangle(mask, (int(x - size * 0.4), int(y - size / 2)), (int(x + size * 0.4), int(y + size / 2)), 0, -1)
        found.append(sift.detectAndCompute(frames[index], mask))
    centre, pairs = np.array([width, height]) / 2.0, []
    for (points, features), (next_points, next_features) in zip(found, found[1:]):
        matches = [a for a, b in matcher.knnMatch(features, next_features, k=2) if a.distance < 0.75 * b.distance]
        old = np.float32([points[match.queryIdx].pt for match in matches])
        new = np.float32([next_points[match.trainIdx].pt for match in matches])
        inliers = cv2.findHomography(old, new, cv2.RANSAC, 1.5)[1] if len(matches) >= 4 else None
        if inliers is None or inliers.sum() < MIN_POINTS:
            sys.exit("%s: too little to see around the player" % path)
        chosen = np.flatnonzero(inliers[:, 0])
        chosen = chosen[np.linspace(0, len(chosen) - 1, min(FITTED, len(chosen))).astype(int)]
        pairs.append((old[chosen] - centre, new[chosen] - centre))
    fits = []
    for focal in FOCALS * np.hypot(width, height):
        fits.append((focal,) + _follow(pairs, focal))
    focal, rotations, zooms, errors = min(fits, key=lambda fit: np.mean(fit[3]))
    way = Slerp(picked, Rotation.from_matrix(np.array(rotations)))(np.arange(len(frames)))
    result = np.tile(np.eye(4), (len(frames), 1, 1))
    result[:, :3, :3] = way.as_matrix()
    yaw, pitch, roll = way.as_euler("YXZ", degrees=True).T
    print("%s: turns %.1f, tilts %.1f, rolls %.1f degrees, zooms %.2f..%.2f, focal length %.0f; off by %.1f pixels, %.1f at most" % (
        os.path.basename(path), np.ptp(yaw), np.ptp(pitch), np.ptp(roll), zooms.min(), zooms.max(), focal / SCALE,
        np.mean(errors) / SCALE, np.max(errors) / SCALE))
    return result.astype(np.float32)


# The rotations (world to camera), the zooms since the beginning and the errors (pixels) if the clip began with the
# focal length `focal`.
def _follow(pairs, focal):
    rotations, zooms, errors = [np.eye(3)], [1.0], []
    for old, new in pairs:
        before = focal * zooms[-1]
        rays = np.column_stack([old / before, np.ones(len(old))])

        def miss(parameters):
            seen = Rotation.from_rotvec(parameters[:3]).apply(rays)
            return (seen[:, :2] / seen[:, 2:] * before * np.exp(parameters[3]) - new).ravel()

        fit = least_squares(miss, np.zeros(4), loss="soft_l1", x_scale=[0.01, 0.01, 0.01, 0.01])
        rotations.append(Rotation.from_rotvec(fit.x[:3]).as_matrix() @ rotations[-1])
        zooms.append(zooms[-1] * np.exp(fit.x[3]))
        errors.append(np.median(np.linalg.norm(miss(fit.x).reshape(-1, 2), axis=1)))
    return rotations, np.array(zooms), errors


main()
