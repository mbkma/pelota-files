# Turns looping animations of mixamo.com (.fbx, with or without skin, at 30 fps, not "in place") into the motion files
# the Blender scripts retarget (the same as tools/mocap/gvhmr_to_npz.py writes).
#
# Usage (from the project root):
#   blender -b --factory-startup --python tools/blender/mixamo_to_npz.py -- "Jog Forward.fbx" player/mocap/mixamo_jog.npz ...
#
# The loop is written LOOPS times in a row, each one going on where the last one ended, so that a stride can be cut out
# and smoothed without an edge. The printed length is that of one loop: the middle one is the stride from it to twice it.

import os
import sys

import bpy
import numpy as np

PREFIX = "mixamorig:"
# Joint of the Mixamo skeleton for every SMPL joint, and their parents
JOINTS = (
    "Hips", "LeftUpLeg", "RightUpLeg", "Spine", "LeftLeg", "RightLeg", "Spine1", "LeftFoot", "RightFoot", "Spine2",
    "LeftToeBase", "RightToeBase", "Neck", "LeftShoulder", "RightShoulder", "Head", "LeftArm", "RightArm",
    "LeftForeArm", "RightForeArm", "LeftHand", "RightHand", "LeftHandIndex1", "RightHandIndex1",
)  # fmt: skip
PARENTS = (-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21)
FPS = 60.0
LOOPS = 3


def main():
    files = sys.argv[sys.argv.index("--") + 1 :]
    for fbx, npz in zip(files[::2], files[1::2]):
        convert(os.path.abspath(fbx), npz)


def convert(fbx, npz):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.fbx(filepath=fbx)
    rig = next(o for o in bpy.data.objects if o.type == "ARMATURE" and o.animation_data and o.animation_data.action)
    scene = bpy.context.scene
    first, last = rig.animation_data.action.frame_range
    length = (last - first) / scene.render.fps
    count = int(round(length * FPS))
    rest = [np.array(rig.matrix_world @ rig.data.bones[PREFIX + name].matrix_local) for name in JOINTS]
    rest_rotations = [_rotation(matrix) for matrix in rest]
    rotations, pelvis = np.empty((count + 1, len(JOINTS), 3, 3)), np.empty((count + 1, 3))
    for i in range(count + 1):
        frame = first + (last - first) * i / count
        scene.frame_set(int(frame), subframe=frame - int(frame))
        for j, name in enumerate(JOINTS):
            posed = np.array(rig.matrix_world @ rig.pose.bones[PREFIX + name].matrix)
            rotations[i, j] = _rotation(posed) @ rest_rotations[j].T
            if j == 0:
                pelvis[i] = posed[:3, 3]
    travel = (pelvis[-1] - pelvis[0]) * [1.0, 1.0, 0.0]
    places = np.array([matrix[:3, 3] for matrix in rest])
    places[:, 2] -= places[:, 2].min()
    np.savez_compressed(
        npz, global_rots=np.concatenate([rotations[:-1]] * LOOPS + [rotations[-1:]]),
        pelvis=np.concatenate([pelvis[:-1] + travel * k for k in range(LOOPS)] + [pelvis[-1:] + travel * (LOOPS - 1)]),
        rest_joints=places, parents=np.array(PARENTS), fps=FPS,
    )  # fmt: skip
    print("wrote %s: loop %.4f s, %.2f m/s" % (npz, length, np.linalg.norm(travel) / length))


def _rotation(matrix):
    return matrix[:3, :3] / np.linalg.norm(matrix[:3, :3], axis=0)


if __name__ == "__main__":
    main()
