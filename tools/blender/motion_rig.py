# Poses of the player's game rig as numpy arrays over all frames of a clip, and the operations the
# animations are made with: forward kinematics, two-bone IK, blending, smoothing, the racket's swing.
#
# Directions and positions in the scripts are given in the game's model space: x to the player's right,
# y up, -z toward the net. Blender's armature space has the player facing -y, its right at -x.

import bpy
import numpy as np
from mathutils import Matrix, Quaternion

RIG_NAME = "game-rig"
ROOT = "DEF-spine"
# Limbs for the IK: the bones the limb turns at (the rig splits the upper and lower limbs into two
# bones each; the second ones only take twist) and its end
RIGHT_ARM = ("DEF-upper_arm.R", "DEF-forearm.R", "DEF-hand.R")
LEFT_ARM = ("DEF-upper_arm.L", "DEF-forearm.L", "DEF-hand.L")
RIGHT_LEG = ("DEF-thigh.R", "DEF-shin.R", "DEF-foot.R")
# From the neck up
HEAD = ("DEF-spine.005", "DEF-spine.006")
LEFT_LEG = ("DEF-thigh.L", "DEF-shin.L", "DEF-foot.L")
FOREARM_TWIST = {"DEF-hand.R": "DEF-forearm.R.001", "DEF-hand.L": "DEF-forearm.L.001"}
# The racket held in the grip of the idle animation, in the space of the racket hand: from the handle to
# the head, and the normal of the strings' forehand side (measured on the game's racket)
RACKET_SHAFT = np.array([0.082, 0.369, 0.926])
RACKET_NORMAL = np.array([-0.987, -0.105, 0.119])
# Share of the hand's turn about the forearm the forearm's second half takes over
FOREARM_TWIST_SHARE = 0.6
# The wrist bends at most about WRIST_LIMIT (degrees); beyond WRIST_FREE of it the limit sets in softly. What
# is missing the handle turns in the grip, at most GRIP_SLIP (degrees).
WRIST_LIMIT = 78.0
WRIST_FREE = 0.65
GRIP_SLIP = 28.0
RACKET_ATTACHMENT = "DEF-attachment.hand.R"
# The bones that swing, from the waist to the racket, but for the hands
SWING_BONES = (
    "DEF-spine.001", "DEF-spine.002", "DEF-spine.003", "DEF-spine.004", "DEF-spine.005", "DEF-spine.006",
    "DEF-shoulder.R", "DEF-upper_arm.R", "DEF-upper_arm.R.001", "DEF-forearm.R", "DEF-forearm.R.001",
    "DEF-shoulder.L", "DEF-upper_arm.L", "DEF-upper_arm.L.001", "DEF-forearm.L", "DEF-forearm.L.001",
    RACKET_ATTACHMENT,
)  # fmt: skip
# Distance (m) of the knee from the line from hip to ankle between which its direction starts to matter
KNEE_BEND = (0.02, 0.07)
# The body the racket has to stay clear of: capsules from bone to bone (or `up` (m) from a bone on), their radius (m), and
# the points of the racket (m along the shaft from the wrist, m to its side) that are kept RACKET_MARGIN (m) off them
BODY_CAPSULES = (
    ("DEF-spine.006", (0.06, 0.20), 0.11),
    ("DEF-spine.003", "DEF-spine.005", 0.15),
    ("DEF-spine", "DEF-spine.003", 0.14),
    ("DEF-upper_arm.L", "DEF-upper_arm.R", 0.07),
    ("DEF-thigh.L", "DEF-shin.L", 0.08),
    ("DEF-thigh.R", "DEF-shin.R", 0.08),
)
RACKET_POINTS = (
    (0.22, 0.0), (0.30, 0.0), (0.38, 0.06), (0.38, -0.06), (0.45, 0.12), (0.45, -0.12), (0.53, 0.0), (0.53, 0.13),
    (0.53, -0.13), (0.61, 0.11), (0.61, -0.11), (0.69, 0.0),
)  # fmt: skip
RACKET_MARGIN = 0.02
# How reluctantly the hand turns (per rad^2) and moves (per m^2) to get the racket clear, the rounds it takes, and how
# many frames the way around the body is spread over
CLEAR_COSTS = (0.10, 0.35)
CLEAR_ROUNDS = 40
CLEAR_SMOOTHING = 6.0
# Farthest an IK stretches a limb, as a share of its length
MAX_STRETCH = 0.995


def to_blender(vector):
    x, y, z = np.moveaxis(np.asarray(vector, dtype=float), -1, 0)
    return np.stack([-x, z, y], axis=-1)


def to_game(vector):
    x, y, z = np.moveaxis(np.asarray(vector, dtype=float), -1, 0)
    return np.stack([-x, z, y], axis=-1)


def normalized(vector):
    return vector / np.maximum(np.linalg.norm(vector, axis=-1, keepdims=True), 1e-9)


def smoothstep(share):
    share = np.clip(share, 0.0, 1.0)
    return share * share * (3.0 - 2.0 * share)


# Rotations nearest to the matrices.
def orthonormalized(matrices):
    u, _, vt = np.linalg.svd(matrices)
    u[..., :, 2] *= np.sign(np.linalg.det(u @ vt))[..., None]
    return u @ vt


# Rotations by `angles` (rad) about the unit `axes`.
def axis_rotation(axes, angles):
    angles = np.asarray(angles, dtype=float)
    x, y, z = np.moveaxis(axes, -1, 0)
    zero = np.zeros_like(x)
    skew = np.stack([zero, -z, y, z, zero, -x, -y, x, zero], axis=-1).reshape(x.shape + (3, 3))
    return np.eye(3) + np.sin(angles)[..., None, None] * skew + (1.0 - np.cos(angles))[..., None, None] * (skew @ skew)


# Rotation vectors (axis * angle) of rotations up to half a turn.
def rotation_vectors(matrices):
    flat = matrices.reshape(-1, 3, 3)
    result = np.empty((len(flat), 3))
    for index, matrix in enumerate(flat):
        quaternion = Matrix(matrix.tolist()).to_quaternion()
        if quaternion.w < 0.0:
            quaternion.negate()
        axis, angle = quaternion.to_axis_angle()
        result[index] = np.array(axis) * angle
    return result.reshape(matrices.shape[:-2] + (3,))


# `a` turned by `share` of the way to `b`.
def slerp(a, b, share):
    vectors = rotation_vectors(np.swapaxes(a, -1, -2) @ b)
    angles = np.linalg.norm(vectors, axis=-1)
    share = np.broadcast_to(share, angles.shape)
    return a @ axis_rotation(normalized(vectors), angles * share)


# Smallest rotation turning the directions `a` onto `b`.
def rotation_between(a, b):
    a, b = normalized(a), normalized(b)
    cross = np.cross(a, b)
    sine = np.linalg.norm(cross, axis=-1)
    return axis_rotation(normalized(cross), np.arctan2(sine, np.sum(a * b, axis=-1)))


# Orientation with y along `shaft` and z as near to `normal` as possible (columns).
def frame(shaft, normal):
    y = normalized(np.asarray(shaft, dtype=float))
    normal = np.asarray(normal, dtype=float)
    z = normalized(normal - np.sum(normal * y, axis=-1, keepdims=True) * y)
    return np.stack([np.cross(y, z), y, z], axis=-1)


# Values at `times` of the smooth curve (Catmull-Rom with the keys' spacing) through `keys` at `key_times`.
def curve(key_times, keys, times):
    key_times, keys = np.asarray(key_times, dtype=float), np.asarray(keys, dtype=float)
    slopes = np.gradient(keys, key_times, axis=0)
    index = np.clip(np.searchsorted(key_times, times) - 1, 0, len(key_times) - 2)
    span = key_times[index + 1] - key_times[index]
    u = np.clip((times - key_times[index]) / span, 0.0, 1.0)
    shape = (-1,) + (1,) * (keys.ndim - 1)
    u, span = u.reshape(shape), span.reshape(shape)
    return (
        (2 * u**3 - 3 * u**2 + 1) * keys[index]
        + (u**3 - 2 * u**2 + u) * span * slopes[index]
        + (3 * u**2 - 2 * u**3) * keys[index + 1]
        + (u**3 - u**2) * span * slopes[index + 1]
    )


# Gaussian smoothing over the frames, `sigma` in frames.
def smoothed(values, sigma):
    radius = int(np.ceil(sigma * 3))
    kernel = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    kernel /= kernel.sum()
    padded = np.concatenate([np.repeat(values[:1], radius, 0), values, np.repeat(values[-1:], radius, 0)])
    return sum(weight * padded[i : i + len(values)] for i, weight in enumerate(kernel))


# The matrix (frames x frames) that turns values per frame into the roundest curve through them: detail quicker than
# `waves` frames (per frame of the curve) is taken out, without delay. Where `waves` is short the curve stays with the
# values, and it goes over from there with neither a corner nor a jerk (least squares with a penalty on the third
# difference).
def rounding(waves):
    waves = np.asarray(waves, dtype=float)
    # Standing still before and after, or the ends would shoot on
    still = int(np.ceil(waves.max()))
    count = len(waves) + 2 * still
    weights = (2.0 * np.pi / np.pad(waves, still, mode="edge")) ** 6
    third = np.diff(np.eye(count), 3, axis=0)
    held = np.pad(np.eye(len(waves)), ((still, still), (0, 0)), mode="edge")
    return np.linalg.solve(third.T @ third + np.diag(weights), weights[:, None] * held)[still : count - still]


# Rotations (frames x 3 x 3) going the roundest way: `rounder` is of rounding().
def rounded_rotations(matrices, rounder):
    quaternions = np.array([Matrix(matrix.tolist()).to_quaternion() for matrix in matrices])
    turned = np.sign(np.sum(quaternions[1:] * quaternions[:-1], axis=1))
    quaternions[1:] *= np.cumprod(np.where(turned == 0.0, 1.0, turned))[:, None]
    quaternions = normalized(rounder @ quaternions)
    return np.array([Quaternion(quaternion).to_matrix() for quaternion in quaternions])


# Name of the bone on the other side of the body.
def _other_side(name):
    for side, other in ((".L", ".R"), (".R", ".L")):
        if side in name:
            return name.replace(side, other)
    return name


# The bones of the rig: parents first.
class Rig:
    def __init__(self, rig_object):
        self.object = rig_object
        self.names = []

        def visit(bone):
            self.names.append(bone.name)
            for child in bone.children:
                visit(child)

        for bone in rig_object.data.bones:
            if bone.parent is None:
                visit(bone)
        self.index = {name: i for i, name in enumerate(self.names)}
        bones = [rig_object.data.bones[name] for name in self.names]
        self.parents = [self.index[bone.parent.name] if bone.parent else -1 for bone in bones]
        rest = np.array([bone.matrix_local for bone in bones])
        self.rest = rest
        self.local_rest = np.array(
            [rest[i] if p == -1 else np.linalg.inv(rest[p]) @ rest[i] for i, p in enumerate(self.parents)]
        )

        # Racket attachment relative to the racket hand in the idle's grip, which RACKET_SHAFT was measured in
        idle = self.clip_from_action("g_idle-loop", [1.0])
        self.idle_attachment = idle.rotation("DEF-hand.R")[0].T @ idle.rotation(RACKET_ATTACHMENT)[0]
        self.grip_basis = idle.basis[0, self.index[RACKET_ATTACHMENT]].copy()

    # Clip of {bone name: matrix_basis} poses.
    def clip_from_poses(self, poses):
        basis = np.array([[pose[name] for name in self.names] for pose in poses], dtype=float)
        return Clip(self, basis[:, :, :3, :3], basis[:, self.index[ROOT], :3, 3])

    # Clip of `action` sampled at the scene's (fractional) `frames`.
    def clip_from_action(self, action_name, frames):
        data = self.object.animation_data
        use_nla, data.use_nla = data.use_nla, False
        data.action = bpy.data.actions[action_name]
        poses = []
        for scene_frame in frames:
            bpy.context.scene.frame_set(int(np.floor(scene_frame)), subframe=float(scene_frame % 1.0))
            poses.append({bone.name: bone.matrix_basis.copy() for bone in self.object.pose.bones})
        data.action = None
        data.use_nla = use_nla
        clip = self.clip_from_poses(poses)
        clip.basis = orthonormalized(clip.basis)
        return clip


# A motion: every bone's rotation relative to its rest (`basis`, frames x bones x 3 x 3) and the root's
# offset (`root`, frames x 3, in the root's rest space).
class Clip:
    def __init__(self, rig, basis, root):
        self.rig, self.basis, self.root = rig, basis, root

    def __len__(self):
        return len(self.basis)

    def copy(self):
        return Clip(self.rig, self.basis.copy(), self.root.copy())

    # The poses at the (fractional) `frames`.
    def sampled(self, frames):
        frames = np.clip(np.asarray(frames, dtype=float), 0, len(self) - 1)
        before = np.floor(frames).astype(int)
        after = np.minimum(before + 1, len(self) - 1)
        share = frames - before
        basis = orthonormalized(
            self.basis[before] * (1.0 - share)[:, None, None, None] + self.basis[after] * share[:, None, None, None]
        )
        root = self.root[before] * (1.0 - share)[:, None] + self.root[after] * share[:, None]
        return Clip(self.rig, basis, root)

    # Every bone turned by `share` (per frame) of the way to `other`.
    def blended(self, other, share):
        share = np.broadcast_to(np.asarray(share, dtype=float), (len(self),))
        basis = slerp(self.basis, np.broadcast_to(other.basis, self.basis.shape), share[:, None])
        return Clip(self.rig, basis, self.root + (other.root - self.root) * share[:, None])

    def smooth(self, sigma):
        self.basis = orthonormalized(smoothed(self.basis, sigma))
        self.root = smoothed(self.root, sigma)

    # Makes the last pose the same as the first: half of the difference is taken out at either end.
    def close(self):
        share = np.linspace(-0.5, 0.5, len(self))
        vectors = rotation_vectors(np.swapaxes(self.basis[0], -1, -2) @ self.basis[-1])
        angles = np.linalg.norm(vectors, axis=-1)
        self.basis = self.basis @ axis_rotation(normalized(vectors)[None], -angles[None] * share[:, None])
        self.root = self.root - (self.root[-1] - self.root[0]) * share[:, None]

    # World rotations and positions of all bones (armature space).
    def world(self):
        rotations = np.empty_like(self.basis)
        positions = np.empty(self.basis.shape[:2] + (3,))
        for i, parent in enumerate(self.rig.parents):
            rest = self.rig.local_rest[i]
            if parent == -1:
                positions[:, i] = rest[:3, 3] + self.root @ rest[:3, :3].T
                rotations[:, i] = rest[:3, :3] @ self.basis[:, i]
            else:
                positions[:, i] = positions[:, parent] + rotations[:, parent] @ rest[:3, 3]
                rotations[:, i] = rotations[:, parent] @ rest[:3, :3] @ self.basis[:, i]
        return rotations, positions

    # World rotation and position of one bone: only the bones it hangs on are looked at.
    def _bone_world(self, index):
        chain = [index]
        while self.rig.parents[chain[-1]] != -1:
            chain.append(self.rig.parents[chain[-1]])
        rotation = position = None
        for i in reversed(chain):
            rest = self.rig.local_rest[i]
            if rotation is None:
                position = rest[:3, 3] + self.root @ rest[:3, :3].T
                rotation = rest[:3, :3] @ self.basis[:, i]
            else:
                position = position + rotation @ rest[:3, 3]
                rotation = rotation @ rest[:3, :3] @ self.basis[:, i]
        return rotation, position

    def position(self, name):
        return self._bone_world(self.rig.index[name])[1]

    def rotation(self, name):
        return self._bone_world(self.rig.index[name])[0]

    # Gives a bone the world rotations, its children turning along.
    def set_rotation(self, name, rotations):
        i = self.rig.index[name]
        parent = self._bone_world(self.rig.parents[i])[0] @ self.rig.local_rest[i][:3, :3]
        self.basis[:, i] = np.swapaxes(parent, -1, -2) @ rotations

    # Turns a bone by world space rotations.
    def turn(self, name, rotations):
        self.set_rotation(name, rotations @ self.rotation(name))

    def move_root(self, offset):
        self.root = self.root + np.asarray(offset) @ self.rig.local_rest[self.rig.index[ROOT]][:3, :3]

    # Moves the end of `limb` to `targets` (world), the joint in the middle bending on in its plane; the end
    # keeps its orientation.
    def reach(self, limb, targets):
        upper, lower, end = limb
        kept = self.rotation(end)
        shoulder, elbow, hand = (self.position(name) for name in limb)
        to_shoulder, to_hand = shoulder - elbow, hand - elbow
        upper_length, lower_length = np.linalg.norm(to_shoulder, axis=1), np.linalg.norm(to_hand, axis=1)
        distance = np.clip(
            np.linalg.norm(targets - shoulder, axis=1),
            np.abs(upper_length - lower_length) + 0.03,
            (upper_length + lower_length) * MAX_STRETCH,
        )
        cosine = (upper_length**2 + lower_length**2 - distance**2) / (2.0 * upper_length * lower_length)
        bend = np.arccos(np.clip(cosine, -1.0, 1.0))
        cross = np.cross(to_shoulder, to_hand)
        current = np.arctan2(np.linalg.norm(cross, axis=1), np.sum(to_shoulder * to_hand, axis=1))
        self.turn(lower, axis_rotation(normalized(cross), bend - current))
        self.turn(upper, rotation_between(self.position(end) - shoulder, targets - shoulder))
        self.set_rotation(end, kept)

    # Lets the shoulders hang as in the rig's rest pose, by `share` (per frame), the arms keeping their directions: a
    # capture holds them pulled up toward the ears.
    def hang_shoulders(self, share=1.0):
        share = np.broadcast_to(np.asarray(share, dtype=float), (len(self),))
        for side in ("L", "R"):
            arm = self.rotation("DEF-upper_arm." + side)
            i = self.rig.index["DEF-shoulder." + side]
            hanging = np.broadcast_to(np.eye(3), self.basis[:, i].shape)
            self.basis[:, i] = slerp(self.basis[:, i], hanging, share)
            self.set_rotation("DEF-upper_arm." + side, arm)

    # Lets the forearm's second half take over FOREARM_TWIST_SHARE of the hand's turn about the forearm, so
    # the skin does not wring at the wrist.
    def spread_forearm_twist(self, hand):
        twist_bone = FOREARM_TWIST[hand]
        rotation, axis = self.rotation(hand), self.rotation(twist_bone)[:, :, 1]
        i = self.rig.index[hand]
        rest_rotation = self.rotation(twist_bone) @ self.rig.local_rest[i][:3, :3]
        vectors = np.empty((len(self), 4))
        for f, matrix in enumerate(rotation @ np.swapaxes(rest_rotation, -1, -2)):
            vectors[f] = Matrix(matrix.tolist()).to_quaternion()
        angles = 2.0 * np.arctan2(np.sum(vectors[:, 1:] * axis, axis=1), vectors[:, 0])
        angles = np.unwrap((angles + np.pi) % (2.0 * np.pi) - np.pi)
        self.turn(twist_bone, axis_rotation(axis, angles * FOREARM_TWIST_SHARE))
        self.set_rotation(hand, rotation)

    # Angle (degrees) the hand is bent away from the forearm.
    def wrist_bend(self, hand="DEF-hand.R"):
        cosine = np.sum(self.rotation(hand)[:, :, 1] * self.rotation(FOREARM_TWIST[hand])[:, :, 1], axis=1)
        return np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))

    # Keeps the racket wrist within its range (see WRIST_LIMIT), by `share` (per frame).
    def limit_wrist(self, share=1.0):
        hand, forearm = self.rotation("DEF-hand.R"), self.rotation(FOREARM_TWIST["DEF-hand.R"])
        bend = np.radians(self.wrist_bend())
        limit = np.radians(WRIST_LIMIT)
        free = limit * WRIST_FREE
        limited = np.where(bend > free, free + (limit - free) * np.tanh((bend - free) / (limit - free)), bend)
        excess = smoothed(bend - limited, 1.0) * share
        axis = normalized(np.cross(hand[:, :, 1], forearm[:, :, 1]))
        racket = self.rotation(RACKET_ATTACHMENT)
        slip = np.radians(GRIP_SLIP) * np.tanh(excess / np.radians(GRIP_SLIP))
        self.turn("DEF-hand.R", axis_rotation(axis, excess))
        self.set_rotation(RACKET_ATTACHMENT, axis_rotation(axis, excess - slip) @ racket)

    # Turns the whole motion by `angle` (rad) about the vertical axis through the origin.
    def turn_around(self, angle):
        i = self.rig.index[ROOT]
        rotations, positions = self.world()
        turn = axis_rotation(np.array([[0.0, 0.0, 1.0]]), np.array([angle]))[0]
        self.place_root(positions[:, i] @ turn.T, turn @ rotations[:, i])

    # Gives the root its world positions and rotations.
    def place_root(self, positions, rotations):
        i = self.rig.index[ROOT]
        rest = self.rig.local_rest[i]
        self.basis[:, i] = rest[:3, :3].T @ rotations
        self.root = (positions - rest[:3, 3]) @ rest[:3, :3]

    # The motion seen in a mirror: left and right swapped, the racket still in the grip of the right hand.
    def mirrored(self):
        flip = np.diag([-1.0, 1.0, 1.0])
        source = [self.rig.index.get(_other_side(name), i) for i, name in enumerate(self.rig.names)]
        basis = flip @ self.basis[:, source] @ flip
        basis[:, self.rig.index[RACKET_ATTACHMENT]] = self.rig.grip_basis
        return Clip(self.rig, basis, self.root * np.array([-1.0, 1.0, 1.0]))

    # Horizontal direction the foot of `leg` points in. It is taken across the foot: a foot swinging through with
    # its toes down (or even back) still points ahead.
    def foot_direction(self, leg):
        rest = self.rig.rest
        foot, toe = self.rig.index[leg[2]], self.rig.index[leg[2].replace("foot", "toe")]
        up = np.array([0.0, 0.0, 1.0])
        across = np.cross(rest[toe][:3, 3] - rest[foot][:3, 3], up)
        across = self.rotation(leg[2]) @ rest[foot][:3, :3].T @ normalized(across)
        return normalized(np.cross(up, across))

    # Angle (rad, per frame) by which the knee of `leg` points outward from where its foot (or `forward`) points.
    def knee_angle(self, leg, forward=None):
        hip, knee, ankle = (self.position(name) for name in leg)
        axis = normalized(ankle - hip)
        if forward is None:
            forward = self.foot_direction(leg)
        bend, ahead = (v - np.sum(v * axis, axis=1, keepdims=True) * axis for v in (knee - hip, forward))
        angle = np.arctan2(np.sum(np.cross(ahead, bend) * axis, axis=1), np.sum(ahead * bend, axis=1))
        return -angle if leg == LEFT_LEG else angle

    # Turns the legs about the line from hip to ankle until the knees point over the toes: at most `inward`
    # and `outward` (degrees) off them. Knees falling inward are the first thing that looks wrong on a player.
    # The feet stay as they are, unless the knees are to point `forward`: then they turn along. A nearly straight leg (knee less than KNEE_BEND (m) off its line) is left alone.
    def align_knees(self, inward=4.0, outward=22.0, forward=None):
        for leg in (LEFT_LEG, RIGHT_LEG):
            angle = self.knee_angle(leg, forward)
            wanted = np.clip(angle, np.radians(-inward), np.radians(outward))
            hip, knee, ankle = (self.position(name) for name in leg)
            axis = normalized(ankle - hip)
            bend = np.linalg.norm(np.cross(knee - hip, axis), axis=1)
            weight = smoothstep((bend - KNEE_BEND[0]) / (KNEE_BEND[1] - KNEE_BEND[0]))
            turn = smoothed((wanted - angle) * weight, 1.5) * (-1.0 if leg == LEFT_LEG else 1.0)
            foot = self.rotation(leg[2])
            self.turn(leg[0], axis_rotation(axis, turn))
            if forward is None:
                self.set_rotation(leg[2], foot)

    # Turns the thighs and shins about themselves until the knees bend over their hinge, as in the rest pose. The legs
    # stay where they are: only the skin and the shorts show it. A capture may hold a thigh wrung by 60 degrees.
    def hinge_knees(self):
        for leg in (LEFT_LEG, RIGHT_LEG):
            hip, knee, ankle = (self.rig.rest[self.rig.index[name]][:3, 3] for name in leg)
            rest = [self.rig.rest[self.rig.index[name]][:3, :3] for name in leg[:2]]
            hinge = rest[0].T @ (ankle - knee)
            thigh, foot = self.rotation(leg[0]), self.rotation(leg[2])
            shin = normalized(self.position(leg[2]) - self.position(leg[1]))
            bend = np.einsum("fji,fj->fi", thigh, shin)
            angle = np.arctan2(bend[:, 0], bend[:, 2]) - np.arctan2(hinge[0], hinge[2])
            angle = np.unwrap((angle + np.pi) % (2.0 * np.pi) - np.pi)
            thigh = axis_rotation(thigh[:, :, 1], angle) @ thigh
            straight = thigh @ rest[0].T @ rest[1]
            self.set_rotation(leg[0], thigh)
            self.set_rotation(leg[1], rotation_between(thigh @ hinge, shin) @ straight)
            self.set_rotation(leg[2], foot)

    # Takes flicks out of the head: a turn away and back within `window` frames is the capture losing the face, not the player
    # looking somewhere else. Every frame gets the middle one of the directions around it, smoothed over `sigma` frames.
    def steady_head(self, window, sigma):
        for bone in HEAD:
            rotation = self.rotation(bone)
            flat = rotation.reshape(len(self), 9)
            apart = np.arccos(np.clip((flat @ flat.T - 1.0) / 2.0, -1.0, 1.0))
            middle = np.empty(len(self), dtype=int)
            for frame_index in range(len(self)):
                reach = min(window // 2, frame_index, len(self) - 1 - frame_index)
                around = slice(frame_index - reach, frame_index + reach + 1)
                middle[frame_index] = frame_index - reach + np.argmin(apart[around, around].sum(axis=1))
            self.set_rotation(bone, orthonormalized(smoothed(rotation[middle], sigma)))

    # Turns the head back to the net where it looks farther than `free` (degrees) past it, by `share` of what is too much.
    def face_net(self, share, free):
        ahead = to_blender([0.0, 0.0, -1.0])
        for bone in HEAD:
            rotation = self.rotation(bone)
            looks = rotation[:, :, 2]
            angle = np.arctan2(looks[:, 1], looks[:, 0]) - np.arctan2(ahead[1], ahead[0])
            angle = (angle + np.pi) % (2.0 * np.pi) - np.pi
            away = np.sign(angle) * np.maximum(np.abs(angle) - np.radians(free), 0.0)
            back = axis_rotation(np.broadcast_to([0.0, 0.0, 1.0], looks.shape), -smoothed(away * share, 3.0))
            self.set_rotation(bone, back @ rotation)

    # Direction of the racket and normal of its strings (game space).
    def racket(self):
        in_hand = self.rig.idle_attachment
        rotation = self.rotation(RACKET_ATTACHMENT) @ in_hand.T
        return to_game(rotation @ RACKET_SHAFT), to_game(rotation @ RACKET_NORMAL)

    # Swings the racket: `keys` are (seconds, shaft direction, direction the hitting face looks), game space,
    # joined by a smooth curve. The swing takes over from the clip's own wrist up to the second key and hands
    # back after the last but one; the first and the last key only give those times. `face` is 1 for the
    # forehand side of the strings, -1 for the backhand side.
    def swing_racket(self, times, keys, face):
        key_times = np.array([key[0] for key in keys])
        inner = keys[1:-1]
        shafts = np.array([to_blender(key[1]) for key in inner])
        normals = np.array([to_blender(key[2]) for key in inner]) * face
        shaft = curve(key_times[1:-1], normalized(shafts), times)
        normal = curve(key_times[1:-1], normalized(normals), times)
        target = frame(shaft, normal) @ frame(RACKET_SHAFT, RACKET_NORMAL).T
        weight = smoothstep((times - key_times[0]) / (key_times[1] - key_times[0]))
        weight *= 1.0 - smoothstep((times - key_times[-2]) / (key_times[-1] - key_times[-2]))
        self.set_rotation("DEF-hand.R", slerp(self.rotation("DEF-hand.R"), target, weight))

    # Swings the racket like the one tracked in the video: its orientations `rackets` (see frame(), armature space) at
    # `track_times`, each with the share `weights` it is followed with. Before them the clip keeps its own; after the
    # last one seen the wrist stays as it is and goes back to the clip's own within `release` seconds.
    def follow_racket(self, times, track_times, rackets, weights, release):
        index = np.clip(np.searchsorted(track_times, times) - 1, 0, len(track_times) - 2)
        share = (times - track_times[index]) / (track_times[index + 1] - track_times[index])
        share = np.clip(share, 0.0, 1.0)
        target = slerp(rackets[index], rackets[index + 1], share) @ frame(RACKET_SHAFT, RACKET_NORMAL).T
        weight = np.interp(times, track_times, weights, left=0.0, right=0.0)
        last = np.flatnonzero((times <= track_times[weights > 0.9].max()) & (weight > 0.9)).max()
        forearm = self.rotation(FOREARM_TWIST["DEF-hand.R"])
        target[last:] = forearm[last:] @ (forearm[last].T @ target[last])
        weight[last:] = 1.0 - smoothstep((times[last:] - times[last]) / release)
        self.set_rotation("DEF-hand.R", slerp(self.rotation("DEF-hand.R"), target, weight))

    # Holds the racket to the forearm as `model` does at the same time from contact (s, `times` and `model_times`), by
    # `share` (per frame): the wrist works the same way whatever way the arm goes. By `square` (per frame) the racket itself
    # is held like in `model` instead: it has to meet the ball square.
    def follow_wrist(self, times, model, model_times, share, square):
        frames = np.interp(times, model_times, np.arange(len(model)))
        model = model.sampled(frames)
        forearm, model_forearm = (
            clip.position("DEF-hand.R") - clip.position("DEF-forearm.R") for clip in (self, model)
        )
        held = model.rotation("DEF-hand.R")
        target = slerp(rotation_between(model_forearm, forearm) @ held, held, square)
        self.set_rotation("DEF-hand.R", slerp(self.rotation("DEF-hand.R"), target, share))

    # Makes the body, the arms and the racket go in one round movement (see rounding(), `waves` per frame; the pelvis keeps
    # what is slower than `pelvis_wave` frames). The feet stay where they are.
    def round_swing(self, waves, pelvis_wave):
        legs = (LEFT_LEG, RIGHT_LEG)
        feet = [(self.position(leg[2]), self.rotation(leg[2])) for leg in legs]
        i = self.rig.index[ROOT]
        rounder, pelvis_rounder = rounding(waves), rounding(np.minimum(waves, pelvis_wave))
        self.basis[:, i] = rounded_rotations(self.basis[:, i], pelvis_rounder)
        self.root = pelvis_rounder @ self.root
        for leg, (position, rotation) in zip(legs, feet):
            self.set_rotation(leg[2], rotation)
            self.reach(leg, position)
        # The hands against the forearm: its second half only takes part of their turn, and may jump with them
        arms = (RIGHT_ARM, LEFT_ARM)
        held = [np.swapaxes(self.rotation(arm[1]), -1, -2) @ self.rotation(arm[2]) for arm in arms]
        for name in SWING_BONES:
            i = self.rig.index[name]
            self.basis[:, i] = rounded_rotations(self.basis[:, i], rounder)
        for arm, hand in zip(arms, held):
            self.set_rotation(arm[2], self.rotation(arm[1]) @ rounded_rotations(hand, rounder))

    # Leads the racket around the body where it would go through it, by `share` (per frame).
    def clear_racket(self, share):
        turned, moved = np.zeros((2, len(self), 3))
        along, aside = np.array(RACKET_POINTS).T
        for _ in range(CLEAR_ROUNDS):
            shaft, normal = (to_blender(v) for v in self.racket())
            across = np.cross(shaft, normal)
            hand = self.position("DEF-hand.R")
            lever = shaft[:, None] * along[:, None] + across[:, None] * aside[:, None]
            points = hand[:, None] + lever
            inside, ways = [], []
            for start, end, radius in BODY_CAPSULES:
                a = self.position(start)
                if isinstance(end, str):
                    b = self.position(end)
                else:
                    a, b = (a + [0.0, 0.0, up] for up in end)
                axis = b - a
                on = np.einsum("fpk,fk->fp", points - a[:, None], axis) / np.sum(axis * axis, axis=1)[:, None]
                away = points - a[:, None] - np.clip(on, 0.0, 1.0)[..., None] * axis[:, None]
                inside.append(np.maximum(radius + RACKET_MARGIN - np.linalg.norm(away, axis=2), 0.0))
                ways.append(normalized(away))
            inside = np.concatenate(inside, axis=1) * share[:, None]
            if inside.max() < 0.004:
                break
            ways = np.concatenate(ways, axis=1)
            lever = np.concatenate([lever] * len(BODY_CAPSULES), axis=1)
            slopes = np.concatenate([np.cross(lever, ways), ways], axis=2) * (inside > 0.0)[..., None]
            costs = np.diag([CLEAR_COSTS[0]] * 3 + [CLEAR_COSTS[1]] * 3)
            system = np.einsum("fpi,fpj->fij", slopes, slopes) + costs
            step = np.linalg.solve(system, np.einsum("fpi,fp->fi", slopes, inside)[..., None])[..., 0]
            step = smoothed(step, CLEAR_SMOOTHING) * share[:, None] * 1.4
            angle = np.linalg.norm(step[:, :3], axis=1)
            self.turn("DEF-hand.R", axis_rotation(normalized(step[:, :3]), angle))
            self.reach(RIGHT_ARM, hand + step[:, 3:])
            turned += step[:, :3]
            moved += step[:, 3:]
        most = [np.linalg.norm(way, axis=1).max() for way in (turned, moved)]
        if most[0] > 0.0:
            print("racket led around the body: turned %.0f deg, moved %.2f m" % (np.degrees(most[0]), most[1]))

    # Keeps the tip of the racket, `length` (m) from the wrist, at least `clearance` (m) above the ground.
    def lift_racket(self, length, clearance):
        shaft = to_blender(self.racket()[0])
        lowest = (clearance - self.position("DEF-hand.R")[:, 2]) / length
        rise = lowest - shaft[:, 2]
        if rise.max() <= 0.0:
            return
        soft = 0.06
        rise = smoothed(soft * np.logaddexp(0.0, rise / soft) * (rise > -4.0 * soft), 1.0)
        up = np.clip(shaft[:, 2] + rise, -0.98, 0.98)
        flat = normalized(shaft * [1.0, 1.0, 0.0])
        lifted = flat * np.sqrt(1.0 - up**2)[:, None] + up[:, None] * np.array([0.0, 0.0, 1.0])
        self.turn("DEF-hand.R", rotation_between(shaft, lifted))

    # Keys the clip into the action `name` (replacing one of the same name) in an NLA track of that name,
    # `rate` frames per second.
    def store(self, name, rate):
        data = self.rig.object.animation_data
        old = bpy.data.actions.get(name)
        if old is not None:
            bpy.data.actions.remove(old)
        for track in [track for track in data.nla_tracks if track.name == name]:
            data.nla_tracks.remove(track)
        action = bpy.data.actions.new(name)
        action.use_fake_user = True
        data.action = action
        step = bpy.context.scene.render.fps / rate
        frames = 1.0 + np.arange(len(self)) * step
        for i, bone_name in enumerate(self.rig.names):
            bone = self.rig.object.pose.bones[bone_name]
            bone.rotation_mode = "QUATERNION"
            quaternions = np.array([Matrix(matrix.tolist()).to_quaternion() for matrix in self.basis[:, i]])
            # Stay on the same hemisphere, so the interpolation takes the short way.
            flips = np.sign(np.sum(quaternions[1:] * quaternions[:-1], axis=1))
            quaternions[1:] *= np.cumprod(np.where(flips == 0.0, 1.0, flips))[:, None]
            self._key(bone, "rotation_quaternion", frames, quaternions)
            if bone_name == ROOT:
                self._key(bone, "location", frames, self.root)
        data.action = None
        track = data.nla_tracks.new()
        track.name = name
        strip = track.strips.new(name, 1, action)
        strip.name = name

    def _key(self, bone, path, frames, values):
        setattr(bone, path, values[0])
        bone.keyframe_insert(path, frame=1, group=bone.name)
        data_path = bone.path_from_id(path)
        action = self.rig.object.animation_data.action
        channels = action.layers[0].strips[0].channelbags[0].fcurves
        for component in range(values.shape[1]):
            fcurve = channels.find(data_path, index=component)
            points = fcurve.keyframe_points
            points.add(len(frames) - 1)
            points.foreach_set("co", np.stack([frames, values[:, component]], axis=1).ravel())
            points.foreach_set("interpolation", np.ones(len(frames), dtype=np.int32))  # linear
            fcurve.update()
