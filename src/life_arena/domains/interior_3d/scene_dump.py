"""Summarise a .blend as JSON, from inside Blender.

Run through Blender's own interpreter, which is the only place ``bpy`` exists:

    blender -b scene.blend --factory-startup -noaudio -P scene_dump.py -- out.json

Why this exists at all: the arena wants a machine-readable record of *how* an
image was made, and the video domain learned the hard way that a bespoke state
file only exists when the entrant happened to use our tools. A .blend always
exists if Blender rendered the picture, so the record is derived from the
artifact rather than demanded alongside it -- one command, no method implied.

What it deliberately does not do: score anything, or look at the design. It
counts and locates. The verifier reads two facts out of it (is there geometry,
was the camera ever moved) and both are "definitely wrong" checks, not quality
ones.
"""

from __future__ import annotations

import json
import sys


def _vec(value) -> list[float]:
    return [round(float(v), 6) for v in value]


def summarise() -> dict:
    import bpy  # available only inside Blender

    scene = bpy.context.scene
    objects, cameras = [], []
    mesh_count = light_count = 0

    for obj in bpy.data.objects:
        record = {
            "name": obj.name,
            "type": obj.type,
            "location": _vec(obj.location),
            "dimensions": _vec(obj.dimensions),
            "hidden_in_render": bool(obj.hide_render),
        }
        objects.append(record)
        if obj.type == "MESH" and not obj.hide_render:
            mesh_count += 1
        elif obj.type == "LIGHT" and not obj.hide_render:
            light_count += 1
        elif obj.type == "CAMERA":
            cameras.append({
                "name": obj.name,
                "location": _vec(obj.location),
                "rotation_euler": _vec(obj.rotation_euler),
                "lens_mm": round(float(getattr(obj.data, "lens", 0.0)), 4),
                "is_active": bool(scene.camera and obj.name == scene.camera.name),
            })

    world_nodes = []
    if scene.world and scene.world.use_nodes:
        world_nodes = sorted({node.type for node in scene.world.node_tree.nodes})

    render = scene.render
    cycles = getattr(scene, "cycles", None)
    return {
        "schema": "life-arena/interior_3d/scene@1",
        "blend_file": bpy.data.filepath or None,
        "blender_version": bpy.app.version_string,
        "object_count": len(objects),
        "mesh_count": mesh_count,
        "light_count": light_count,
        "material_count": len(bpy.data.materials),
        "image_count": len(bpy.data.images),
        "objects": objects,
        "cameras": cameras,
        "world": {
            "uses_nodes": bool(scene.world and scene.world.use_nodes),
            "node_types": world_nodes,
            # An interior lit through a window usually means an environment
            # texture; recorded because it is a fact about the file, not a
            # judgement about the lighting.
            "has_environment_texture": "TEX_ENVIRONMENT" in world_nodes,
        },
        "render": {
            "engine": render.engine,
            "resolution": [render.resolution_x, render.resolution_y],
            "resolution_percent": render.resolution_percentage,
            "film_transparent": bool(render.film_transparent),
            "samples": int(getattr(cycles, "samples", 0) or 0),
            "device": getattr(cycles, "device", None),
        },
    }


def main() -> int:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    destination = argv[0] if argv else "/output/scene.json"
    payload = summarise()
    with open(destination, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
    print(
        f"scene.json written to {destination}: "
        f"{payload['mesh_count']} meshes, {payload['light_count']} lights, "
        f"{len(payload['cameras'])} camera(s)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
