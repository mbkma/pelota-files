# The folds, seams and stitches of the shirt and the shorts, worked out per texel from where the texel lies on
# the default body (see Surface in make_player_textures.py), so they run on across the seams of the UV layout.
#
# A fold is a soft ridge of a height field over the cloth, in meters: where the cloth is pulled (from the armpits, the
# crotch), where it hangs (down the back and the sides) and where it gathers (above the hem). The panels are the
# islands of the UV layout: they meet in the seams.
#
# The kit is thin polyester: it lies smooth and creases in many short, narrow and shallow lines. Few broad and deep folds
# make it look like felt.

import numpy

SIZE = 2048
## How strongly the folds of the source asset show, and how high those here are: the large folds are in the mesh, which
## is draped like cloth (see cloth_drape.py), these are the fine ones between them
SOURCE_SHARE = 0.08
FOLD_SHARE = 1.0
## Stitching: distance (m) of its rows from the edge, half width, length and gap of a stitch
STITCH_ROWS = {"hem": (0.017, 0.021), "sleeves": (0.015, 0.019), "collar": (0.013,), "legs": (0.020, 0.024), "waist": (0.034,)}
STITCH_WIDTH = 0.0007
STITCH_LENGTH = 0.0042
## Distance (texels) of the topstitching from a seam between two panels, and how wide the seam's groove is
SEAM_STITCH = 7.0
SEAM_GROOVE = 2.5


def noise(points, seed):
    """Smooth value noise in [-1, 1] at `points` (..., 3), one cell per unit."""
    random = numpy.random.default_rng(seed).random((32, 32, 32)).astype(numpy.float32)
    cell = numpy.floor(points).astype(numpy.int32)
    f = (points - cell).astype(numpy.float32)
    f = f * f * f * (f * (f * 6.0 - 15.0) + 10.0)
    total = numpy.zeros(points.shape[:-1], dtype=numpy.float32)
    for corner in range(8):
        offset = [(corner >> axis) & 1 for axis in range(3)]
        weight = numpy.ones_like(total)
        for axis in range(3):
            weight *= f[..., axis] if offset[axis] else 1.0 - f[..., axis]
        total += weight * random[tuple((cell[..., axis] + offset[axis]) % 32 for axis in range(3))]
    return total * 2.0 - 1.0


def ridges(value, sharpness=1.6):
    """Folds along the zero lines of `value`: round valleys between narrower ridges."""
    return (1.0 - numpy.clip(numpy.abs(value) * 1.7, 0.0, 1.0)) ** sharpness


def creases(points, stretch, narrow, seed):
    """Short creases, `narrow` (1/m) across, that begin and end by themselves: they run along the axes that `stretch`
    (x, y, z) makes small. They are the crests of a noise, not its zero lines, as those close to rings."""
    warp = numpy.stack([noise(points * 6.0, seed + 1 + axis) for axis in range(3)], axis=-1) * 0.5
    scaled = points * numpy.array(stretch) * narrow
    crests = noise(scaled + warp, seed) + noise(scaled * 1.9 + warp, seed + 4) * 0.45
    return numpy.clip((crests - 0.05) / 0.95, 0.0, 1.0) ** 1.4 * ease(noise(points * 10.0, seed + 7), -0.5, 0.5)


def ease(value, low, high):
    share = numpy.clip((value - low) / (high - low), 0.0, 1.0)
    return share * share * (3.0 - 2.0 * share)


def pulled(points, origin, toward, spread, reach, count, seed):
    """Folds fanning out from `origin`, where the cloth is pulled, around the direction `toward` in the plane the
    garment is seen in from the front (x, z): `count` of them within `spread` (rad), running out over `reach` (m)."""
    x, z = points[..., 0] - origin[0], points[..., 2] - origin[1]
    distance = numpy.hypot(x, z)
    angle = numpy.arctan2(z, x) - numpy.arctan2(toward[1], toward[0])
    angle = (angle + numpy.pi) % (2.0 * numpy.pi) - numpy.pi
    wander = noise(points * 7.0, seed) * 0.55 + noise(points * 17.0, seed + 50) * 0.12
    waves = numpy.cos((angle + wander) * count * numpy.pi / spread)
    fan = 1.0 - ease(numpy.abs(angle), spread * 0.5, spread)
    along = ease(distance, 0.03, 0.11) * (1.0 - ease(distance, reach * 0.35, reach))
    # Some folds are deep, others hardly show, and each comes and goes along its way
    uneven = ease(noise(points * 11.0, seed + 90), -0.35, 0.55)
    return ridges(waves * 0.55 - 0.15, 1.2) * fan * along * uneven


def shirt_folds(s, points):
    shoulder, pelvis = s.joints["l-shoulder"], s.joints["pelvis"]
    x, z = points[..., 0], points[..., 2]
    back = ease(points[..., 1], shoulder.y - 0.02, shoulder.y + 0.05)
    height = numpy.zeros_like(x)
    armpit = (abs(shoulder.x) - 0.015, shoulder.z - 0.115)
    for side in (-1.0, 1.0):
        height += 0.0013 * pulled(points, (side * armpit[0], armpit[1]), (-side * 0.62, -0.78), 0.95, 0.30, 4.0, 5)
        height += 0.0010 * pulled(points, (side * armpit[0], armpit[1]), (-side * 0.9, 0.35), 0.6, 0.22, 2.6, 6)
    warp = numpy.stack([noise(points * 5.0, 11 + axis) for axis in range(3)], axis=-1) * 0.45
    # Hanging from the chest and the shoulder blades
    low = 1.0 - ease(z, pelvis.z + 0.16, shoulder.z - 0.16)
    height += creases(points, (1.0, 1.0, 0.14), 40.0, 21) * (0.0016 + 0.0008 * back) * (0.25 + 0.75 * low)
    # Sagging across the small of the back and gathered above the hem, where the shirt rests on the hips
    waist = numpy.exp(-(((z - (pelvis.z + 0.10)) / 0.075) ** 2))
    height += creases(points, (0.13, 0.13, 1.0), 60.0, 31) * 0.0026 * waist
    height += creases(points, (0.3, 0.3, 1.0), 34.0, 36) * 0.0010
    # Around the sleeves
    sleeve = ease(numpy.abs(x), abs(shoulder.x) + 0.02, abs(shoulder.x) + 0.07)
    elbow = s.joints["l-elbow"]
    along = (numpy.abs(x) - abs(shoulder.x)) * (abs(elbow.x) - abs(shoulder.x)) + (z - shoulder.z) * (elbow.z - shoulder.z)
    along /= numpy.hypot(abs(elbow.x) - abs(shoulder.x), elbow.z - shoulder.z)
    around = numpy.stack([along * 22.0, points[..., 1] * 7.0, (z + numpy.abs(x)) * 7.0], axis=-1)
    height = height * (1.0 - sleeve) + ridges(noise(around * 1.7 + warp * 1.4, 41), 2.2) * 0.0010 * sleeve
    return height + noise(points * 26.0, 51) * 0.0002


def shorts_folds(s, points):
    pelvis, hip, knee = s.joints["pelvis"], s.joints["l-upper-leg"], s.joints["l-knee"]
    x, z = points[..., 0], points[..., 2]
    height = numpy.zeros_like(x)
    crotch = hip.z - 0.075
    for side in (-1.0, 1.0):
        height += 0.0015 * pulled(points, (side * 0.015, crotch), (side * 0.75, 0.55), 0.9, 0.24, 4.5, 7)
        height += 0.0012 * pulled(points, (side * 0.03, crotch), (side * 0.8, -0.45), 0.7, 0.22, 3.0, 8)
    # Hanging off the seat and the thighs
    height += creases(points, (1.0, 1.0, 0.16), 45.0, 23) * 0.0022 * (1.0 - ease(z, knee.z + 0.26, pelvis.z + 0.02))
    height += creases(points, (0.3, 0.3, 1.0), 38.0, 26) * 0.0011
    # Gathered by the elastic of the waistband
    gathered = ridges(noise(points * numpy.array([75.0, 75.0, 6.0]), 33), 1.0)
    height += gathered * 0.0018 * ease(z, pelvis.z + 0.02, pelvis.z + 0.09)
    return height + noise(points * 26.0, 53) * 0.0002


FOLDS = {"shirt": shirt_folds, "shorts": shorts_folds}


def make(garment, s, covered, source):
    """The normal map and the detail map (see make_cloth in make_player_textures.py) of `garment`."""
    points = numpy.nan_to_num(numpy.dstack((s.x, s.y, s.z))).astype(numpy.float32)
    # Most of the sheet is not covered by the garment
    height = numpy.zeros(covered.shape, dtype=numpy.float32)
    height[covered] = FOLDS[garment](s, points[covered]) * FOLD_SHARE
    inside = distance_inside(covered, 14)
    open_edge = numpy.full(covered.shape, 1.0, dtype=numpy.float32)
    stitches = numpy.zeros(covered.shape, dtype=numpy.float32)
    band = numpy.zeros(covered.shape, dtype=numpy.float32)
    # Along an edge the stitches are counted by the angle around the body or the limb
    run = points[..., 0] + points[..., 1] * 0.83
    dashes = ((run % STITCH_LENGTH) / STITCH_LENGTH < 0.72).astype(numpy.float32)
    for name, distance in s.edges.items():
        distance = numpy.nan_to_num(distance, nan=1.0)
        open_edge = numpy.minimum(open_edge, distance)
        for row in STITCH_ROWS[name]:
            stitches = numpy.maximum(stitches, line(distance - row, STITCH_WIDTH) * dashes)
        # The turned-in cloth of a hem is thicker up to its stitches, and ends in a step
        band = numpy.maximum(band, 1.0 - ease(distance, STITCH_ROWS[name][-1], STITCH_ROWS[name][-1] + 0.002))
    # Between two panels: a groove with a row of topstitching beside it
    seam = ease(open_edge, 0.004, 0.010)
    groove = numpy.exp(-((inside / SEAM_GROOVE) ** 2)) * seam
    topstitch = numpy.exp(-(((inside - SEAM_STITCH) / 1.1) ** 2)) * seam * dashes
    # The cloth puckers a little along its stitches
    pucker = numpy.zeros(covered.shape, dtype=numpy.float32)
    pucker[covered] = noise(points[covered] * 95.0, 71) * 0.0005 * numpy.exp(-((open_edge[covered] / 0.028) ** 2))
    height = height + pucker + band * 0.0006 - groove * 0.0011 - topstitch * 0.0004 - stitches * 0.0004
    normal = normals(height, points, covered)
    folds = (source * 2.0 - 1.0) * numpy.array([SOURCE_SHARE, SOURCE_SHARE, 1.0], dtype=numpy.float32)
    normal = numpy.dstack((normal[..., 0] + folds[..., 0], normal[..., 1] + folds[..., 1], normal[..., 2] * numpy.maximum(folds[..., 2], 0.2)))
    normal[~covered] = (0.0, 0.0, 1.0)
    normal /= numpy.linalg.norm(normal, axis=2, keepdims=True)
    # Valleys get less light than ridges
    hollow = blurred(height, covered, 14) - height
    shade = 0.5 - numpy.clip(hollow / 0.0022, -0.35, 1.0) * 0.17
    shade -= groove * 0.16 + topstitch * 0.05 + stitches * 0.07 + line(open_edge, 0.0012) * 0.10
    shade[~covered] = 0.5
    ones = numpy.ones(covered.shape, dtype=numpy.float32)
    return numpy.dstack((normal * 0.5 + 0.5, ones)), numpy.dstack((shade, shade, shade, ones))


def line(distance, width):
    return numpy.exp(-((distance / width) ** 2))


def distance_inside(covered, reach):
    """Distance (texels) of every covered texel from the border of its panel, up to `reach`."""
    distance = numpy.zeros(covered.shape, dtype=numpy.float32)
    left = covered.copy()
    for step in range(reach):
        distance[left] += 1.0
        shrunk = left.copy()
        for axis in (0, 1):
            shrunk &= numpy.roll(left, 1, axis=axis) & numpy.roll(left, -1, axis=axis)
        left = shrunk
    return distance


def blurred(values, covered, radius):
    """`values` averaged over the covered texels around."""
    weight = covered.astype(numpy.float32)
    total = values * weight
    for axis in (0, 1):
        total, weight = (window_sum(v, radius, axis) for v in (total, weight))
    return total / numpy.maximum(weight, 1.0)


def window_sum(values, radius, axis):
    padded = numpy.cumsum(values, axis=axis, dtype=numpy.float64)
    return (numpy.roll(padded, -radius, axis=axis) - numpy.roll(padded, radius, axis=axis)).astype(numpy.float32)


def normals(height, points, covered):
    """Tangent space normals of the height field (m) laid over `points`."""
    result = []
    for axis in (1, 0):
        size = numpy.linalg.norm(numpy.roll(points, -1, axis=axis) - numpy.roll(points, 1, axis=axis), axis=2)
        inner = covered & numpy.roll(covered, 1, axis=axis) & numpy.roll(covered, -1, axis=axis)
        typical = numpy.median(size[inner])
        slope = (numpy.roll(height, -1, axis=axis) - numpy.roll(height, 1, axis=axis)) / numpy.clip(size, typical * 0.5, typical * 2.0)
        result.append(numpy.where(inner, numpy.clip(-slope, -2.0, 2.0), 0.0))
    return numpy.dstack((result[0], result[1], numpy.ones_like(height)))
