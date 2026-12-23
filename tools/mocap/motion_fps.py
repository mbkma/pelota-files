# Estimates the real-time frame rate of a motion .npz (tools/mocap/gvhmr_to_npz.py) of a slow motion
# video whose slow motion factor is not known: while the subject is in the air (both feet off the
# ground, e.g. in a split step or a jump into a stroke), the pelvis falls with gravity, so the
# parabola fitted to its height (m per frame^2) gives the frames per second: sqrt(g / |a|).
# Without a usable airborne phase (or with a moving camera, whose drifting ground makes the feet seem
# to lift), the racket wrist gives a second estimate: the rate at which its top speed would be
# WRIST_SPEED (a pro's wrist reaches roughly 8-12 m/s at contact in a groundstroke).
#
# Usage: python3 tools/mocap/motion_fps.py motion.npz [--min-air-frames 6]
# Then convert again with the printed rate: gvhmr_to_npz.py ... --fps <rate>

import argparse

import numpy as np

GRAVITY = 9.81
LEFT_ANKLE, RIGHT_ANKLE, LEFT_FOOT, RIGHT_FOOT, RACKET_WRIST = 7, 8, 10, 11, 21
# A foot counts as off the ground above this height (m) over its lowest point in the clip.
LIFT_HEIGHT = 0.04
# Rates (fps) an airborne phase may give; others come from a misdetected phase
PLAUSIBLE_RATES = (30.0, 1000.0)
WRIST_SPEED = 9.5


def joint_positions(rest_joints, parents, global_rots, pelvis):
    positions = np.empty(global_rots.shape[:2] + (3,))
    positions[:, 0] = pelvis
    for joint in range(1, len(parents)):
        parent = parents[joint]
        offset = rest_joints[joint] - rest_joints[parent]
        positions[:, joint] = positions[:, parent] + np.einsum("fij,j->fi", global_rots[:, parent], offset)
    return positions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("motion")
    parser.add_argument("--min-air-frames", type=int, default=6)
    args = parser.parse_args()
    motion = np.load(args.motion)
    positions = joint_positions(motion["rest_joints"], motion["parents"], motion["global_rots"], motion["pelvis"])
    feet = positions[:, [LEFT_ANKLE, RIGHT_ANKLE, LEFT_FOOT, RIGHT_FOOT], 2]
    lowest = np.minimum(feet[:, :2].min(axis=1), feet[:, 2:].min(axis=1))
    left = np.minimum(feet[:, 0], feet[:, 2]) - lowest.min()
    right = np.minimum(feet[:, 1], feet[:, 3]) - lowest.min()
    airborne = (left > LIFT_HEIGHT) & (right > LIFT_HEIGHT)
    height = positions[:, 0, 2]

    rates = []
    start = None
    for frame, up in enumerate(np.append(airborne, False)):
        if up and start is None:
            start = frame
        elif not up and start is not None:
            if frame - start >= args.min_air_frames:
                frames = np.arange(start, frame)
                curvature = np.polyfit(frames, height[start:frame], 2)[0] * 2.0
                if curvature < 0.0:
                    rate = np.sqrt(GRAVITY / -curvature)
                    plausible = PLAUSIBLE_RATES[0] <= rate <= PLAUSIBLE_RATES[1]
                    if plausible:
                        rates.append((frame - start, rate))
                    print("airborne frames %d-%d: %.0f fps%s" % (start, frame - 1, rate, "" if plausible else " (ignored)"))
            start = None
    # Per frame of the motion as stored (its fps are those the .npz was written with)
    wrist_step = np.linalg.norm(np.diff(positions[:, RACKET_WRIST], axis=0), axis=1).max()
    print("by the racket wrist (%.1f m/s at the top): %.0f fps" % (WRIST_SPEED, WRIST_SPEED / wrist_step))
    if not rates:
        print("no usable airborne phase of at least %d frames" % args.min_air_frames)
        return
    weights, values = np.array(rates).T
    rate = float(np.average(values, weights=weights))
    print("by gravity: %.0f fps; the racket wrist's top speed then %.1f m/s" % (rate, wrist_step * rate))


if __name__ == "__main__":
    main()
