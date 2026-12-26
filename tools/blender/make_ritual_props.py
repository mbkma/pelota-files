# Makes the props of what happens beside the match: the trophy the winner of a tournament lifts (a silver cup with two
# handles on a dark base) and the towel in the hand of a player on the bench.
#
# Usage: blender -b --factory-startup --python tools/blender/make_ritual_props.py -- <game>/assets/models

import os
import sys

import bpy
import numpy as np

# Outlines (radius, height; m) turned about the middle
CUP = (
    (0.0, 0.075), (0.052, 0.075), (0.056, 0.082), (0.050, 0.092), (0.028, 0.104), (0.017, 0.122), (0.016, 0.140),
    (0.026, 0.150), (0.026, 0.158), (0.017, 0.166), (0.022, 0.178), (0.050, 0.196), (0.078, 0.226), (0.094, 0.268),
    (0.100, 0.316), (0.098, 0.362), (0.092, 0.398), (0.090, 0.412), (0.099, 0.424), (0.101, 0.430), (0.096, 0.432),
    (0.086, 0.410), (0.088, 0.360), (0.090, 0.316), (0.084, 0.268), (0.066, 0.228), (0.0, 0.200),
)  # fmt: skip
BASE = ((0.0, 0.0), (0.082, 0.0), (0.084, 0.004), (0.084, 0.026), (0.078, 0.032), (0.066, 0.036), (0.062, 0.070),
        (0.056, 0.076), (0.0, 0.076))  # fmt: skip
BAND = ((0.0645, 0.044), (0.0655, 0.045), (0.0650, 0.060), (0.0635, 0.061))
# A handle: middle line (distance from the middle, height) and its radius
HANDLE = ((0.084, 0.240), (0.118, 0.246), (0.142, 0.286), (0.146, 0.334), (0.130, 0.372), (0.104, 0.384), (0.090, 0.378))
HANDLE_RADIUS = 0.0062
SIDES = 64


def main():
    models = os.path.abspath(sys.argv[sys.argv.index("--") + 1])
    silver = _material("trophy_silver", (0.86, 0.86, 0.88), 1.0, 0.16)
    gold = _material("trophy_gold", (0.85, 0.62, 0.24), 1.0, 0.24)
    wood = _material("trophy_base", (0.02, 0.018, 0.022), 0.0, 0.22)
    _clear()
    _lathe("Cup", CUP, silver)
    _lathe("Base", BASE, wood)
    _lathe("Band", BAND, gold)
    for side in (-1.0, 1.0):
        _tube("Handle", [(side * x, 0.0, z) for x, z in _smooth(HANDLE, 28)], HANDLE_RADIUS, gold)
    _export(os.path.join(models, "trophy", "trophy.glb"), "Trophy")
    _clear()
    _towel(_material("towel", (0.93, 0.94, 0.95), 0.0, 0.95), _material("towel_stripe", (0.05, 0.12, 0.42), 0.0, 0.95))
    _export(os.path.join(models, "trophy", "..", "props", "hand_towel.glb"), "HandTowel")


def _clear():
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()


def _material(name, color, metallic, roughness):
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    shader = next(node for node in material.node_tree.nodes if node.type == "BSDF_PRINCIPLED")
    shader.inputs["Base Color"].default_value = (*color, 1.0)
    shader.inputs["Metallic"].default_value = metallic
    shader.inputs["Roughness"].default_value = roughness
    return material


def _smooth(points, count):
    points = np.array(points)
    knots = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    slopes = np.gradient(points, knots, axis=0)
    result = []
    for t in np.linspace(0.0, knots[-1], count):
        i = min(np.searchsorted(knots, t, side="right") - 1, len(points) - 2)
        span = knots[i + 1] - knots[i]
        u = (t - knots[i]) / span
        result.append(
            (2 * u**3 - 3 * u**2 + 1) * points[i] + (u**3 - 2 * u**2 + u) * span * slopes[i]
            + (3 * u**2 - 2 * u**3) * points[i + 1] + (u**3 - u**2) * span * slopes[i + 1]
        )  # fmt: skip
    return result


def _add(name, vertices, faces, materials, face_materials=None, smooth=True):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([tuple(map(float, vertex)) for vertex in vertices], [], faces)
    for material in materials:
        mesh.materials.append(material)
    for i, polygon in enumerate(mesh.polygons):
        polygon.use_smooth = smooth
        if face_materials:
            polygon.material_index = face_materials[i]
    mesh.validate()
    item = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(item)
    return item


def _lathe(name, outline, material):
    vertices, faces = [], []
    for radius, height in outline:
        for k in range(SIDES):
            angle = 2.0 * np.pi * k / SIDES
            vertices.append((radius * np.cos(angle), radius * np.sin(angle), height))
    for ring in range(len(outline) - 1):
        for k in range(SIDES):
            a, b = ring * SIDES + k, ring * SIDES + (k + 1) % SIDES
            faces.append((a, b, b + SIDES, a + SIDES))
    item = _add(name, vertices, faces, [material])
    item.data.set_sharp_from_angle(angle=np.radians(40.0))


def _tube(name, line, radius, material, sides=12):
    line = np.array(line)
    ahead = np.gradient(line, axis=0)
    ahead /= np.linalg.norm(ahead, axis=1, keepdims=True)
    across = np.array([0.0, 1.0, 0.0])
    vertices, faces = [], []
    for point, direction in zip(line, ahead):
        other = np.cross(direction, across)
        for k in range(sides):
            angle = 2.0 * np.pi * k / sides
            vertices.append(point + radius * (np.cos(angle) * across + np.sin(angle) * other))
    for ring in range(len(line) - 1):
        for k in range(sides):
            a, b = ring * sides + k, ring * sides + (k + 1) % sides
            faces.append((a, b, b + sides, a + sides))
    _add(name, vertices, faces, [material])


# A towel held at its middle: it hangs down on both sides in folds, a blue stripe near either end. The hand is at the
# origin.
def _towel(white, stripe):
    across, along = 28, 56
    vertices, faces, materials = [], [], []
    for i in range(along + 1):
        v = i / along * 2.0 - 1.0
        fall = abs(v) * 0.42
        spread = 0.045 + 0.13 * abs(v) ** 0.7
        for k in range(across + 1):
            u = k / across * 2.0 - 1.0
            fold = np.sin(u * 9.0 + 1.3 * v) * 0.020 * (0.4 + abs(v)) + np.sin(u * 4.0 - 2.0 * v) * 0.016
            side = np.sign(v) * (0.018 + 0.030 * np.sqrt(abs(v)))
            vertices.append((u * spread, side + fold, 0.03 - fall - 0.012 * np.cos(u * 5.0) * abs(v)))
    for i in range(along):
        for k in range(across):
            a = i * (across + 1) + k
            faces.append((a, a + 1, a + across + 2, a + across + 1))
            place = abs((i + 0.5) / along * 2.0 - 1.0)
            materials.append(1 if 0.80 < place < 0.88 else 0)
    item = _add("HandTowel", vertices, faces, [white, stripe], materials)
    thickness = item.modifiers.new("thickness", "SOLIDIFY")
    thickness.thickness = 0.006


def _export(path, name):
    path = os.path.normpath(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    bpy.ops.object.select_all(action="SELECT")
    bpy.context.view_layer.objects.active = bpy.context.selected_objects[0]
    if len(bpy.context.selected_objects) > 1:
        bpy.ops.object.join()
    bpy.context.active_object.name = name
    bpy.ops.export_scene.gltf(filepath=path, export_format="GLB", export_apply=True, use_selection=True)
    print("wrote", path)


main()
