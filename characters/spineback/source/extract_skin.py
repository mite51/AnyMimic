"""Run in Blender with the character's rigged.blend loaded."""

import json
import sys
from pathlib import Path

import bpy
import numpy as np

out = Path(sys.argv[sys.argv.index("--") + 1])
mesh = bpy.data.objects["body"]
rig = bpy.data.objects["rig"]
bones = json.loads((out / "rig_info.json").read_text())["bones"]
indices = {b["name"]: i for i, b in enumerate(bones)}
transform = rig.matrix_world.inverted() @ mesh.matrix_world
vertices = np.array([transform @ v.co for v in mesh.data.vertices])
groups = [indices.get(g.name, -1) for g in mesh.vertex_groups]
owners = []
for v in mesh.data.vertices:
    weighted = [(g.weight, groups[g.group]) for g in v.groups if groups[g.group] >= 0]
    owners.append(max(weighted)[1] if weighted else -1)
mesh.data.calc_loop_triangles()
faces = np.array([t.vertices[:] for t in mesh.data.loop_triangles])
np.savez_compressed(out / "skin.npz", vertices=vertices, owner=owners, faces=faces)
