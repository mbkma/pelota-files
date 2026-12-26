# Makes the teeth seen in the open mouth of a player from the teeth of MakeHuman (teeth_base.obj of its system assets,
# CC0): the upper row, 0 at the edge of its front teeth.
#
# Usage: blender -b --factory-startup --python tools/blender/make_teeth.py -- <teeth_base.obj> <game>/assets/models

import os
import sys

import bpy
import numpy as np

# Size of a unit of MakeHuman (m)
UNIT = 0.1
# Vertices of a tooth: everything else (gums, tongue) stays away
TOOTH_VERTICES = 63
COLOR = (0.80, 0.77, 0.70, 1.0)


def main():
    source, models = (os.path.abspath(path) for path in sys.argv[sys.argv.index("--") + 1 :][:2])
    vertices, faces = _read(source)
    parts = _parts(len(vertices), faces)
    teeth = [part for part in parts if len(part) == TOOTH_VERTICES and _is_upper(vertices[part])]
    for data in (bpy.data.objects, bpy.data.meshes, bpy.data.materials):
        for item in list(data):
            data.remove(item)
    material = bpy.data.materials.new("teeth")
    material.use_nodes = True
    shader = material.node_tree.nodes["Principled BSDF"]
    shader.inputs["Base Color"].default_value = COLOR
    shader.inputs["Roughness"].default_value = 0.35
    print(len(teeth), "teeth")
    _add("Teeth", vertices, faces, np.concatenate(teeth), material)
    path = os.path.join(models, "props", "teeth.glb")
    bpy.ops.export_scene.gltf(filepath=path, export_format="GLB", export_texcoords=False)


def _read(path):
    vertices, faces = [], []
    with open(path) as file:
        for line in file:
            if line.startswith("v "):
                vertices.append([float(value) for value in line.split()[1:4]])
            elif line.startswith("f "):
                faces.append([int(corner.split("/")[0]) - 1 for corner in line.split()[1:]])
    return np.array(vertices) * UNIT, faces


# The connected parts of a mesh, as lists of vertices.
def _parts(count, faces):
    leader = list(range(count))

    def lead(vertex):
        while leader[vertex] != vertex:
            leader[vertex] = leader[leader[vertex]]
            vertex = leader[vertex]
        return vertex

    for face in faces:
        for vertex in face[1:]:
            leader[lead(face[0])] = lead(vertex)
    parts = {}
    for vertex in range(count):
        parts.setdefault(lead(vertex), []).append(vertex)
    return list(parts.values())


# The upper teeth stand in front of the lower ones, and higher up at the same place.
def _is_upper(tooth):
    middle = tooth.mean(axis=0)
    # Line between the rows, from the front teeth (z 0.13 m) to the back (0.09 m)
    return middle[1] > np.interp(middle[2], [0.093, 0.128], [0.6305, 0.6225])


def _add(name, vertices, faces, used, material):
    row = vertices[used]
    front = row[np.abs(row[:, 0]) < 0.006]
    origin = np.array([0.0, front[:, 1].min(), front[:, 2].max()])
    index = {vertex: i for i, vertex in enumerate(used)}
    corners = [[index[vertex] for vertex in face] for face in faces if face[0] in index]
    x, y, z = (row - origin).T
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(np.stack([x, -z, y], axis=1).tolist(), [], corners)
    mesh.shade_smooth()
    mesh.materials.append(material)
    bpy.context.scene.collection.objects.link(bpy.data.objects.new(name, mesh))


if __name__ == "__main__":
    main()
