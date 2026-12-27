# Turns a motion of the CMU motion capture database (a .bvh of its cgspeed conversion, mocap.cs.cmu.edu) or of the
# 100STYLE dataset (zenodo.org/records/8127870) into the motion files the Blender scripts retarget (the same as
# gvhmr_to_npz.py writes).
#
# Usage: python bvh_to_npz.py motion.bvh motion.npz [--start s] [--end s] [--fps n]
#
# The joints of the motion's skeleton take the places of the SMPL joints. Two motions captured together (e.g.
# 18_01.bvh and 19_01.bvh, two people shaking hands) keep their places relative to each other.

import argparse

import numpy as np

# Joint of the CMU database and of 100STYLE for every SMPL joint
CMU_JOINTS = (
    "Hips", "LeftUpLeg", "RightUpLeg", "LowerBack", "LeftLeg", "RightLeg", "Spine", "LeftFoot", "RightFoot", "Spine1",
    "LeftToeBase", "RightToeBase", "Neck1", "LeftShoulder", "RightShoulder", "Head", "LeftArm", "RightArm",
    "LeftForeArm", "RightForeArm", "LeftHand", "RightHand", "LeftHandIndex1", "RightHandIndex1",
)  # fmt: skip
STYLE_JOINTS = (
    "Hips", "LeftHip", "RightHip", "Chest", "LeftKnee", "RightKnee", "Chest2", "LeftAnkle", "RightAnkle", "Chest4",
    "LeftToe", "RightToe", "Neck", "LeftCollar", "RightCollar", "Head", "LeftShoulder", "RightShoulder",
    "LeftElbow", "RightElbow", "LeftWrist", "RightWrist", "LeftWrist", "RightWrist",
)  # fmt: skip
PARENTS = (-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21)
# Left hip, knee and ankle
LEG = (1, 4, 7)
# Hip to ankle (m) of an adult: the files have a scale of their own
LEG_LENGTH = 0.84
# y up to z up
TO_BLENDER = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])

# Lowest joint of the spine above the hips; the next one is three further on
SPINE = 3


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("bvh")
    parser.add_argument("npz")
    parser.add_argument("--start", type=float, default=0.0)
    parser.add_argument("--end", type=float, default=None)
    parser.add_argument("--fps", type=float, default=30.0, help="frames per second of the motion file (steps need 60)")
    args = parser.parse_args()
    joints, channels, frame_time = read(args.bvh)
    names = [name for name, _, _, _ in joints]
    rotations, rest, root = pose(joints, channels)
    order = [names.index(name) for name in (CMU_JOINTS if CMU_JOINTS[1] in names else STYLE_JOINTS)]
    legs = [order[joint] for joint in LEG]
    scale = LEG_LENGTH / sum(np.linalg.norm(rest[b] - rest[a]) for a, b in zip(legs, legs[1:]))
    end = args.end or (len(channels) - 1) * frame_time
    frames = np.round(np.arange(args.start, end, 1.0 / args.fps) / frame_time).astype(int)
    turned = TO_BLENDER @ rotations[frames][:, order] @ TO_BLENDER.T
    places = rest[order] @ TO_BLENDER.T * scale
    # The lowest joint of CMU's spine lies in the hips: the segment between them needs a direction.
    places[SPINE] = (places[0] + places[SPINE + 3]) / 2.0
    # Standing on the ground: the retargeting scales the way by how high the hips are.
    places[:, 2] -= places[:, 2].min()
    np.savez_compressed(
        args.npz, global_rots=turned, pelvis=root[frames] @ TO_BLENDER.T * scale, rest_joints=places,
        parents=np.array(PARENTS), fps=args.fps,
    )  # fmt: skip
    print("wrote %s: %d frames" % (args.npz, len(frames)))


# Joints (name, parent, offset, channels), the values of all channels per frame, and the seconds of a frame.
def read(path):
    joints, stack, lines = [], [], open(path).read().split("\n")
    line = 0
    while not lines[line].startswith("MOTION"):
        words = lines[line].split()
        if words and words[0] in ("ROOT", "JOINT", "End"):
            name = words[1] if words[0] != "End" else None
            joints.append([name, stack[-1] if stack else -1, None, []])
            stack.append(len(joints) - 1)
        elif words and words[0] == "OFFSET":
            joints[stack[-1]][2] = np.array([float(word) for word in words[1:]])
        elif words and words[0] == "CHANNELS":
            joints[stack[-1]][3] = words[2:]
        elif words and words[0] == "}":
            stack.pop()
        line += 1
    count = int(lines[line + 1].split()[1])
    frame_time = float(lines[line + 2].split()[2])
    rows = lines[line + 3 : line + 3 + count]
    return joints, np.array([[float(word) for word in row.split()] for row in rows]), frame_time


# World rotations of all joints per frame, their places in the rest pose, and the way of the root.
def pose(joints, channels):
    count = len(channels)
    rotations = np.empty((count, len(joints), 3, 3))
    rest = np.zeros((len(joints), 3))
    root = np.zeros((count, 3))
    column = 0
    for i, (_, parent, offset, names) in enumerate(joints):
        rest[i] = offset + (rest[parent] if parent >= 0 else 0.0)
        local = np.broadcast_to(np.eye(3), (count, 3, 3))
        for name in names:
            values = channels[:, column]
            column += 1
            axis = "XYZ".index(name[0])
            if name.endswith("position"):
                if parent < 0:
                    root[:, axis] = values
            else:
                local = local @ about(axis, np.radians(values))
        rotations[:, i] = rotations[:, parent] @ local if parent >= 0 else local
    return rotations, rest, root


def about(axis, angles):
    a, b = (axis + 1) % 3, (axis + 2) % 3
    matrices = np.zeros((len(angles), 3, 3))
    matrices[:, axis, axis] = 1.0
    matrices[:, a, a] = matrices[:, b, b] = np.cos(angles)
    matrices[:, a, b], matrices[:, b, a] = -np.sin(angles), np.sin(angles)
    return matrices


if __name__ == "__main__":
    main()
