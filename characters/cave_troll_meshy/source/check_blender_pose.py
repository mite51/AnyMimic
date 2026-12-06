"""Compare evaluated Blender bone heads to the physical walk reference, pelvis-relative."""

import json
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Quaternion, Vector

root = Path(sys.argv[sys.argv.index("--") + 1]).resolve()
clip = json.loads((root / "source/Walk_Root.json").read_text())
expected = np.load(root / "reports/walk_bone_heads.npy")
rig = bpy.data.objects["rig"]
rig.animation_data_clear()
bone_names = clip["bones"]
pelvis = rig.pose.bones[bone_names[0]]
basis = pelvis.bone.matrix_local.to_3x3()
errors = []
for f in range(len(clip["trans"])):
    pelvis.rotation_mode = "QUATERNION"
    pelvis.rotation_quaternion = Quaternion(clip["root_quat"][f])
    pelvis.location = basis.transposed() @ Vector(clip["trans"][f])
    for i, name in enumerate(bone_names[1:], 1):
        b = rig.pose.bones[name]
        b.rotation_mode = "XYZ"
        b.rotation_euler = clip["euler"][f][i]
    bpy.context.view_layer.update()
    positions = np.array([rig.pose.bones[n].head[:] for n in bone_names])
    measured = positions - positions[0]
    error = np.linalg.norm(measured - expected[f], axis=1)
    errors.extend(error)
report = dict(
    frames=len(clip["trans"]),
    bone_heads=len(bone_names),
    max_pelvis_relative_error_m=float(np.max(errors)),
    mean_error_m=float(np.mean(errors)),
)
(root / "reports/blender_fk.json").write_text(json.dumps(report, indent=2))
assert max(errors) < 0.0002, report
