# Converts a GVHMR result (hmr4d_results.pt, SMPL-X parameters in GVHMR's gravity-aligned y-up world)
# into a small, dependency-free .npz motion file that tools/blender/import_mocap_animation.py
# retargets onto the player rig.
#
# Run it with GVHMR's Python environment, from the GVHMR checkout (it needs the SMPL-X body model in
# inputs/checkpoints/body_models/smplx/SMPLX_NEUTRAL.npz):
#   cd ~/opt/GVHMR && .venv/bin/python <pelota-files>/tools/mocap/gvhmr_to_npz.py outputs/demo/serve/hmr4d_results.pt serve.npz
#
# The .npz holds, in Blender's z-up coordinates (SMPL +z forward becomes Blender -y):
#   rest_joints  (22, 3)     SMPL-X body joint positions of the subject's T-pose, feet on z=0
#   parents      (22,)       SMPL body joint parents (-1 for the pelvis)
#   global_rots  (F, 22, 3, 3) world rotation of every joint relative to its T-pose orientation
#   pelvis       (F, 3)      world position of the pelvis joint
#   fps          ()          real-time frame rate of the motion: GVHMR works on 30 fps video, so 30 times
#                            the slow motion factor of a slow motion video (--fps)
#
# A video slowed down by repeating its frames moves in steps: with --video (the clip GVHMR worked on) only
# one frame of every repeated picture is kept, and --fps is the rate the video was filmed at.
#
# Where the network loses a limb for some pictures (an arm behind the head flips to and fro), --bridge FIRST:LAST lets
# the joints go evenly from the one of these frames to the other.
#
# A camera following a runner makes the captured player rise or sink: --level SECONDS puts the lowest joint within
# that time around every frame on the ground.

import argparse
import subprocess
import sys

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d, minimum_filter1d
from scipy.spatial.transform import Rotation, Slerp

SMPL_PARENTS = np.array([-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19])
NUM_JOINTS = 22
# Rotation from GVHMR's y-up world to Blender's z-up world: (x, y, z) -> (x, -z, y).
Y_UP_TO_Z_UP = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])

# Size the pictures are compared at, the share of their pixels that change most, and how much (0-255) these
# change on average, as a share of the clip's larger changes, between two different pictures
PICTURE = (480, 270)
CHANGING_SHARE = 0.01
CHANGE = 0.2


# The middle frame of every run of repeated pictures in the video.
def distinct_frames(video):
    width, height = PICTURE
    command = ["ffmpeg", "-v", "error", "-i", video, "-vf", "scale=%d:%d,format=gray" % PICTURE, "-f", "rawvideo", "-"]
    data = subprocess.run(command, capture_output=True, check=True).stdout
    pictures = np.frombuffer(data, np.uint8).reshape(-1, width * height).astype(np.float32)
    count = int(width * height * CHANGING_SHARE)
    changes = np.array([np.sort(np.abs(b - a))[-count:].mean() for a, b in zip(pictures, pictures[1:])])
    different = changes > CHANGE * np.percentile(changes, 90)
    starts = np.concatenate([[0], np.flatnonzero(different) + 1])
    ends = np.append(starts[1:], len(pictures))
    return (starts + ends - 1) // 2


def axis_angle_to_matrix(axis_angle):
    angle = np.linalg.norm(axis_angle, axis=-1, keepdims=True)
    axis = axis_angle / np.maximum(angle, 1e-12)
    x, y, z = axis[..., 0], axis[..., 1], axis[..., 2]
    zero = np.zeros_like(x)
    skew = np.stack([zero, -z, y, z, zero, -x, -y, x, zero], axis=-1).reshape(axis.shape[:-1] + (3, 3))
    angle = angle[..., None]
    return np.eye(3) + np.sin(angle) * skew + (1.0 - np.cos(angle)) * (skew @ skew)


def rest_joints(betas):
    sys.path.insert(0, ".")
    from hmr4d.utils.smplx_utils import make_smplx

    body_model = make_smplx("supermotion")
    output = body_model(betas=torch.from_numpy(betas[None]).float())
    joints = output.joints[0, :NUM_JOINTS].detach().numpy().astype(np.float64)
    sole_height = float(output.vertices[0, :, 1].min())
    return joints, sole_height


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", help="GVHMR hmr4d_results.pt")
    parser.add_argument("output", help="motion .npz to write")
    parser.add_argument("--fps", type=float, default=30.0, help="real-time frame rate of the motion")
    parser.add_argument("--video", help="the clip, slowed down by repeating frames: keeps one of each")
    parser.add_argument("--bridge", action="append", default=[], help="FIRST:LAST frame the joints are lost between")
    parser.add_argument("--level", type=float, default=0.0, help="seconds within which a foot touches the ground")
    args = parser.parse_args()

    params = torch.load(args.results, map_location="cpu")["smpl_params_global"]
    global_orient = params["global_orient"].numpy().astype(np.float64)
    body_pose = params["body_pose"].numpy().astype(np.float64).reshape(-1, NUM_JOINTS - 1, 3)
    transl = params["transl"].numpy().astype(np.float64)
    betas = params["betas"].numpy().astype(np.float64).mean(axis=0)

    local_rots = axis_angle_to_matrix(np.concatenate([global_orient[:, None], body_pose], axis=1))
    for bridge in args.bridge:
        first, last = map(int, bridge.split(":"))
        for joint in range(1, NUM_JOINTS):
            ends = Rotation.from_matrix(local_rots[[first, last], joint])
            local_rots[first : last + 1, joint] = Slerp([first, last], ends)(np.arange(first, last + 1)).as_matrix()
    rest, sole_height = rest_joints(betas)  # y-up, T-pose
    frames = local_rots.shape[0]

    # Forward kinematics (SMPL rotates every joint about its rest position).
    global_rots = np.empty_like(local_rots)
    positions = np.empty((frames, NUM_JOINTS, 3))
    global_rots[:, 0] = local_rots[:, 0]
    positions[:, 0] = rest[0] + transl
    for joint in range(1, NUM_JOINTS):
        parent = SMPL_PARENTS[joint]
        global_rots[:, joint] = global_rots[:, parent] @ local_rots[:, joint]
        positions[:, joint] = positions[:, parent] + np.einsum(
            "fij,j->fi", global_rots[:, parent], rest[joint] - rest[parent]
        )

    # To Blender's z-up world.
    convert = Y_UP_TO_Z_UP
    global_rots = convert @ global_rots @ convert.T
    positions = positions @ convert.T
    rest = rest @ convert.T

    # Floor: the lowest joint of the clip is as high above the floor as the lowest joint of the T-pose
    # is above its soles (the joints sit inside the feet).
    joint_above_sole = rest[:, 2].min() - sole_height
    if args.level > 0.0:
        window = max(int(round(args.level * args.fps)), 1)
        ground = minimum_filter1d(positions[:, :, 2].min(axis=1), window, mode="nearest")
        positions[:, :, 2] -= gaussian_filter1d(ground, window / 4.0, mode="nearest")[:, None]
    positions[:, :, 2] -= positions[:, :, 2].min() - joint_above_sole
    rest[:, 2] -= sole_height
    # Start above the origin.
    positions[:, :, :2] -= positions[0, 0, :2]
    if args.video:
        kept = distinct_frames(args.video)
        kept = kept[kept < frames]
        global_rots, positions = global_rots[kept], positions[kept]
        frames = len(kept)
        print("kept frames: %s" % kept.tolist())

    np.savez(
        args.output,
        rest_joints=rest,
        parents=SMPL_PARENTS,
        global_rots=global_rots,
        pelvis=positions[:, 0],
        fps=np.float64(args.fps),
    )
    print("wrote %s: %d frames" % (args.output, frames))


if __name__ == "__main__":
    main()
