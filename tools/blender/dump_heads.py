# Writes the bare heads of the player presets for tools/faces/photo_faces.py, which fits them to photos:
# the vertices of the body and the eyes (rest pose, without a photo fit), their triangles and UVs.
#
# Usage: blender -b --python tools/blender/dump_heads.py -- <output folder> name ...

import json
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import mpfb_setup  # noqa: E402


def mesh_arrays(obj, prefix):
    for modifier in obj.modifiers:
        modifier.show_viewport = False
    mesh = bpy.data.meshes.new_from_object(obj.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    mesh.calc_loop_triangles()
    vertices = np.empty(len(mesh.vertices) * 3, np.float32)
    mesh.vertices.foreach_get("co", vertices)
    triangles = np.empty(len(mesh.loop_triangles) * 3, np.int32)
    mesh.loop_triangles.foreach_get("vertices", triangles)
    loops = np.empty(len(mesh.loop_triangles) * 3, np.int32)
    mesh.loop_triangles.foreach_get("loops", loops)
    uvs = np.empty(len(mesh.loops) * 2, np.float32)
    mesh.uv_layers.active.data.foreach_get("uv", uvs)
    return {
        prefix + "_vertices": vertices.reshape(-1, 3),
        prefix + "_triangles": triangles.reshape(-1, 3),
        prefix + "_uvs": uvs.reshape(-1, 2)[loops].reshape(-1, 3, 2),
    }


def main():
    from bl_ext.blender_org.mpfb.services.humanservice import HumanService
    from bl_ext.blender_org.mpfb.services.objectservice import ObjectService

    folder, *names = sys.argv[sys.argv.index("--") + 1 :]
    for name in names:
        for obj in list(bpy.data.objects):
            bpy.data.objects.remove(obj)
        with open(os.path.join(mpfb_setup.PRESETS_DIR, name + ".json")) as preset_file:
            preset = mpfb_setup.with_plain_face(json.load(preset_file))
        for part in ("teeth", "tongue", "proxy", "hair", "eyebrows", "eyelashes"):
            preset[part] = ""
        preset["clothes"] = []
        settings = HumanService.get_default_deserialization_settings()
        settings["subdiv_levels"] = 0
        settings["override_rig"] = "default_no_toes"
        settings["override_skin_model"] = "MAKESKIN"
        body = HumanService.deserialize_from_dict(preset, settings)
        eyes = next(c for c in body.parent.children if ObjectService.get_object_type(c) == "Eyes")
        groups = {}
        for vertex in body.data.vertices:
            for element in vertex.groups:
                if element.weight > 0.5:
                    groups.setdefault(body.vertex_groups[element.group].name, []).append(vertex.index)
        # The joints are for tools/skin/make_body_details.py
        wanted = ["body", "ears", "lips", "helper-l-eye", "helper-r-eye"] + [g for g in groups if g.startswith("joint-")]
        kept = {"group_" + g: np.array(groups[g]) for g in wanted}
        np.savez(os.path.join(folder, name + ".npz"), **mesh_arrays(body, "body"), **mesh_arrays(eyes, "eyes"), **kept)
        print("DUMPED", name)


mpfb_setup.empty_scene()
mpfb_setup.enable_mpfb()
main()
