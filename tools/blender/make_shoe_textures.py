# Paints the textures of the players' tennis shoes (see shoe_builder.py for their layout) into
# assets/textures/players/kit/ of the game:
#   shoes_mask.png     which color of the kit: green the midsole, blue the trims (overlays, lining,
#                      outsole), elsewhere the upper and the laces
#   shoes_detail.png   shade in the seams, stitching and wear, as brightness around 0.5
#   shoes_normal.png   knit, overlays, stitches, grooves and the weave of the laces
#
# Usage (from anywhere, with any Python that has numpy and Pillow; the game is ../pelota or $PELOTA_GAME):
#   python3 tools/blender/make_shoe_textures.py

import os

import numpy
from PIL import Image

FILES = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GAME = os.environ.get("PELOTA_GAME", os.path.join(os.path.dirname(FILES), "pelota"))
OUTPUT = os.path.join(GAME, "assets", "textures", "players", "kit")
SIZE = 2048
## Height and width (m) a unit of v and of u of the upper and of the midsole are about, for round stitches
UPPER_SIZE = (0.68, 0.17)
## The layout, as in shoe_builder.py (which needs Blender to be imported): u_min, u_max, v_min, v_max
UPPER = (0.0, 1.0, 0.0, 0.46)
MIDSOLE = (0.0, 1.0, 0.48, 0.62)
TONGUE = (0.01, 0.19, 0.66, 0.99)
LACES = (0.22, 0.27, 0.66, 0.99)
LINING = (0.30, 0.48, 0.66, 0.99)
OUTSOLE = (0.52, 0.99, 0.66, 0.99)


def smoothstep(value, low, high):
    share = numpy.clip((value - low) / (high - low), 0.0, 1.0)
    return share * share * (3.0 - 2.0 * share)


class Painting:
    """The mask, the shade and the height (m) of the shoes' surface."""

    def __init__(self):
        self.mask = numpy.zeros((SIZE, SIZE, 2))
        self.shade = numpy.full((SIZE, SIZE), 0.5)
        self.height = numpy.zeros((SIZE, SIZE))
        self.random = numpy.random.default_rng(4)

    def area(self, layout, margin=0.008):
        """The pixels of a part of the layout (with a margin around) and their place in it."""
        u0, u1, v0, v1 = layout
        columns = slice(max(int((u0 - margin) * SIZE), 0), min(int((u1 + margin) * SIZE), SIZE))
        rows = slice(max(int((v0 - margin) * SIZE), 0), min(int((v1 + margin) * SIZE), SIZE))
        v, u = numpy.mgrid[rows, columns] + 0.5
        return (rows, columns), (u / SIZE - u0) / (u1 - u0), (v / SIZE - v0) / (v1 - v0)

    def put(self, where, second, trim, shade, height):
        shape = self.shade[where].shape
        self.mask[where] = numpy.dstack((numpy.broadcast_to(second, shape), numpy.broadcast_to(trim, shape)))
        self.shade[where], self.height[where] = shade, height


def main():
    painting = Painting()
    paint_upper(painting)
    paint_midsole(painting)
    paint_tongue(painting)
    paint_laces(painting)
    paint_lining(painting)
    paint_outsole(painting)
    os.makedirs(OUTPUT, exist_ok=True)
    second, trim = painting.mask[:, :, 0], painting.mask[:, :, 1]
    save("shoes_mask.png", numpy.dstack((1.0 - numpy.maximum(second, trim), second, trim)))
    shade = painting.shade + 0.02 * blurred(painting.random.normal(size=(SIZE, SIZE)), 3) * 6.0
    save("shoes_detail.png", numpy.dstack((shade, shade, shade)))
    # The steepness of the height, in texels of about 0.35 mm
    down, right = numpy.gradient(painting.height / 0.00035)
    normal = numpy.dstack((-right, -down, numpy.ones_like(down)))
    normal /= numpy.linalg.norm(normal, axis=2, keepdims=True)
    save("shoes_normal.png", normal * 0.5 + 0.5)


def knit(u, v, across=300.0, up=58.0):
    """The engineered mesh of the upper: rows of small holes, each second one shifted."""
    row = numpy.floor(v * up)
    x, y = (u * across + 0.5 * (row % 2.0)) % 1.0 - 0.5, (v * up) % 1.0 - 0.5
    return smoothstep(numpy.hypot(x * 1.15, y), 0.42, 0.16)


def stitches(distance, along, length=0.0032):
    """A row of stitches where `distance` (m) is 0, `along` (m) it."""
    return smoothstep(numpy.abs(distance), 0.0007, 0.0003) * smoothstep(numpy.abs((along / length) % 1.0 - 0.5), 0.40, 0.30)


def paint_upper(painting):
    where, u, v = painting.area(UPPER)
    around, up = UPPER_SIZE
    # From the toe: 0 in the middle of the toe, 1 at the back of the heel, on either side
    from_toe = numpy.abs(u - 0.5) * 2.0
    outside = u < 0.5
    # Overlays, by their distance (m) inside their edge: the toe guard, the heel counter, the eyestay along
    # the throat, the saddle holding the midfoot and the band above the midsole
    toe = (0.36 - 0.24 * smoothstep(from_toe, 0.10, 0.36) - v) * up
    heel = (0.60 - 1.4 * numpy.clip(0.985 - from_toe, 0.0, 1.0) ** 0.9 - v) * up * 0.9
    throat = (v - 0.85 + 0.09 * smoothstep(from_toe, 0.22, 0.05)) * up
    throat = numpy.minimum(throat, (0.74 - from_toe) * around * 0.5)
    lean = from_toe + 0.10 * v
    saddle = numpy.minimum(lean - 0.455, 0.56 - lean) * around * 0.5
    band = (0.10 + 0.05 * smoothstep(from_toe, 0.5, 0.95) - v) * up
    rubber = numpy.maximum(numpy.maximum(toe, heel), band)
    leather = numpy.maximum(throat, numpy.where(outside, saddle, saddle - 0.004))
    overlay = numpy.maximum(rubber, leather)
    raised = smoothstep(overlay, -0.0006, 0.0008)
    holes = knit(u, v) * (1.0 - raised)
    # Eyelets beside the laces
    eyelets = numpy.zeros_like(u)
    for index in range(6):
        at = 0.235 + index * 0.068
        eyelets = numpy.maximum(eyelets, smoothstep(numpy.hypot((from_toe - at) * around * 0.5, (v - 0.945) * up * 0.8), 0.0028, 0.0018))
    seam = numpy.where(rubber > leather, rubber, leather) - 0.0022
    along = (u + v * 0.4) * around
    thread = stitches(seam, along) + stitches(leather - 0.0046, along) * (leather > rubber)
    # Creases across the flexing ball of the foot
    crease = sum(numpy.exp(-(((from_toe + 0.05 * numpy.sin(v * 9.0 + k) - 0.30 - 0.045 * k) / 0.008) ** 2)) for k in range(3))
    crease = crease * smoothstep(v, 0.35, 0.6) * (1.0 - smoothstep(v, 0.9, 1.0)) * (1.0 - raised)
    rim = smoothstep(v, 0.965, 0.99)
    shade = 0.5 - 0.17 * holes - 0.10 * smoothstep(numpy.abs(overlay), 0.0012, 0.0) - 0.16 * smoothstep(v, 0.05, 0.0)
    shade = shade + 0.07 * thread - 0.30 * eyelets - 0.05 * crease + 0.02 * raised
    height = 0.0007 * raised - 0.00035 * holes + 0.0003 * thread - 0.0012 * eyelets - 0.0006 * crease + 0.0006 * rim
    trim = numpy.maximum(smoothstep(throat, -0.0006, 0.0006), smoothstep(heel, -0.0006, 0.0006))
    painting.put(where, 0.0, trim, shade, height)


def paint_midsole(painting):
    where, u, v = painting.area(MIDSOLE)
    from_toe = numpy.abs(u - 0.5) * 2.0
    outsole = smoothstep(v, 0.20, 0.18)
    line = smoothstep(numpy.abs(v - 0.70 + 0.10 * smoothstep(from_toe, 0.3, 0.9)), 0.028, 0.010)
    second_line = smoothstep(numpy.abs(v - 0.30), 0.03, 0.01)
    # Slanted ribs around the heel and the drag guard at the toe
    ribs = smoothstep(numpy.abs((u * 150.0 + v * 2.0) % 1.0 - 0.5), 0.30, 0.18)
    ribs = ribs * smoothstep(v, 0.36, 0.40) * smoothstep(v, 0.62, 0.58) * numpy.maximum(smoothstep(from_toe, 0.66, 0.70), smoothstep(from_toe, 0.20, 0.17))
    treads = smoothstep(numpy.abs((u * 84.0) % 1.0 - 0.5), 0.20, 0.12) * outsole
    grain = blurred(painting.random.normal(size=u.shape), 2)
    shade = 0.5 - 0.15 * line - 0.12 * second_line - 0.09 * ribs - 0.16 * treads - 0.14 * smoothstep(v, 0.93, 1.0)
    # Scuffs and dust low down
    shade = shade - 0.05 * smoothstep(v, 0.5, 0.1) * (1.0 + grain * 3.0)
    height = -0.0010 * line - 0.0008 * second_line - 0.0006 * ribs - 0.0010 * treads + 0.00005 * grain
    painting.put(where, 1.0 - outsole, outsole, shade, height)


def paint_tongue(painting):
    where, u, v = painting.area(TONGUE)
    edge = numpy.minimum(numpy.minimum(u, 1.0 - u) * 0.045, (1.0 - v) * 0.11)
    binding = smoothstep(edge, 0.0036, 0.0030)
    holes = knit(u, v, 24.0, 52.0) * (1.0 - binding)
    thread = stitches(edge - 0.0045, (u * 0.045 + v * 0.11))
    label = smoothstep(numpy.maximum(numpy.abs(u - 0.5) / 0.26, numpy.abs(v - 0.88) / 0.055), 1.02, 0.98)
    shade = 0.5 - 0.12 * holes * (1.0 - label) + 0.05 * thread - 0.05 * smoothstep(numpy.abs(edge - 0.0033), 0.0008, 0.0)
    painting.put(where, 0.0, numpy.maximum(binding, label), shade, 0.0006 * binding + 0.0003 * thread - 0.0003 * holes + 0.0004 * label)


def paint_laces(painting):
    where, u, v = painting.area(LACES)
    # A flat braid: threads crossing slantwise
    a, b = (u * 5.0 + v * 34.0) % 1.0, (u * 5.0 - v * 34.0) % 1.0
    weave = numpy.maximum(numpy.abs(a - 0.5), numpy.abs(b - 0.5)) * 2.0
    edge = smoothstep(numpy.minimum(u, 1.0 - u), 0.12, 0.0)
    painting.put(where, 0.0, 0.0, 0.52 - 0.14 * smoothstep(weave, 0.6, 1.0) - 0.12 * edge, -0.0003 * smoothstep(weave, 0.5, 1.0))


def paint_lining(painting):
    where, u, v = painting.area(LINING)
    weave = numpy.sin(u * 700.0) * numpy.sin(v * 330.0)
    painting.put(where, 0.0, 1.0, 0.5 - 0.20 * smoothstep(v, 0.35, 1.0) + 0.02 * weave, 0.0001 * weave)


def paint_outsole(painting):
    where, u, v = painting.area(OUTSOLE)
    # The herringbone of a clay and hard court sole
    zigzag = (u * 34.0 + 1.6 * numpy.abs((v * 9.0) % 1.0 - 0.5)) % 1.0
    groove = smoothstep(numpy.abs(zigzag - 0.5), 0.24, 0.16)
    painting.put(where, 0.0, 1.0, 0.5 - 0.16 * groove, -0.0010 * groove)


def blurred(values, radius):
    for axis in (0, 1):
        values = sum(numpy.roll(values, shift, axis=axis) for shift in range(-radius, radius + 1)) / (2 * radius + 1)
    return values


def save(name, pixels):
    """Saves `pixels` (rows from the bottom, as v runs) as a picture."""
    pixels = numpy.clip(pixels[::-1] * 255.0 + 0.5, 0.0, 255.0).astype(numpy.uint8)
    Image.fromarray(pixels).save(os.path.join(OUTPUT, name))
    print("SAVED", name)


if __name__ == "__main__":
    main()
