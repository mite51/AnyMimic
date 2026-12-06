"""Export the weighted rest mesh and skeleton for Isaac Lab visualization."""

import sys
from pathlib import Path

import bpy
import numpy as np

target = Path(sys.argv[sys.argv.index("--") + 1]).resolve()
mesh, rig = bpy.data.objects["body"], bpy.data.objects["rig"]
rig.animation_data_clear()
for b in rig.pose.bones:
    b.matrix_basis.identity()
    b.location = (0, 0, 0)
    b.rotation_mode = "QUATERNION"
    b.rotation_quaternion = (1, 0, 0, 0)
    b.scale = (1, 1, 1)
layer = mesh.data.color_attributes.get("legpaint")
if layer:
    layer.data.foreach_set("color", np.zeros(4 * len(layer.data), dtype=np.float32))
# Connect the original base color texture directly for UsdPreviewSurface.
for mat in mesh.data.materials:
    if mat and mat.use_nodes:
        shader = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
        images = [n for n in mat.node_tree.nodes if n.type == "TEX_IMAGE" and n.image]
        color = next(
            (n for n in images if n.image.colorspace_settings.name == "sRGB"), None
        )
        if color:
            mat.node_tree.links.new(color.outputs["Color"], shader.inputs["Base Color"])
bpy.ops.object.select_all(action="DESELECT")
mesh.select_set(True)
rig.select_set(True)
bpy.context.view_layer.objects.active = rig
bpy.ops.wm.usd_export(
    filepath=str(target),
    selected_objects_only=True,
    export_animation=False,
    export_armatures=True,
    export_materials=True,
)
