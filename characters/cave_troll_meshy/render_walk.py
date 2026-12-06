"""Render measured simulator link transforms on the original Meshy skin in Blender."""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import bpy
import numpy as np
from mathutils import Quaternion, Vector


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("trajectory", type=Path)
    parser.add_argument("movie", type=Path)
    parser.add_argument("--trial", type=int, default=0)
    parser.add_argument(
        "--stride",
        type=int,
        default=2,
        help="Render every Nth simulation control frame",
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument("--glb", type=Path)
    parser.add_argument(
        "--overlay",
        action="store_true",
        help="Display reference joints and measured foot contacts",
    )
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    d = np.load(args.trajectory)
    idx = np.arange(0, len(d["pos"]), args.stride)[: args.limit]
    names = d["body_names"].tolist()
    pos = d["pos"][idx, args.trial].copy()
    rot = d["rot"][idx, args.trial]
    pos[:, :, :2] -= pos[0, 0, :2].copy()
    scene = bpy.context.scene
    rig, mesh = bpy.data.objects["rig"], bpy.data.objects["body"]
    rig.animation_data_clear()
    if mesh.data.color_attributes.get("legpaint"):
        layer = mesh.data.color_attributes["legpaint"]
        layer.data.foreach_set("color", np.zeros(len(layer.data) * 4, dtype=np.float32))
    bones = [rig.pose.bones[n] for n in names]
    rest = [b.bone.matrix_local.to_quaternion() for b in bones]
    last = [None] * len(names)
    for f in range(len(idx)):
        world = [Quaternion((w, x, y, z)) for x, y, z, w in rot[f]]
        world[0] = world[0] @ rest[0]
        for i, b in enumerate(bones):
            if b.parent:
                j = names.index(b.parent.name)
                bind = rest[j].inverted() @ rest[i]
                local = bind.inverted() @ world[j].inverted() @ world[i]
            else:
                local = rest[i].inverted() @ world[i]
                b.location = rest[i].inverted() @ (
                    Vector(pos[f, i]) - b.bone.head_local
                )
                b.keyframe_insert("location", frame=f)
            if last[i]:
                local.make_compatible(last[i])
            last[i] = local.copy()
            b.rotation_mode = "QUATERNION"
            b.rotation_quaternion = local
            b.keyframe_insert("rotation_quaternion", frame=f)
    scene.frame_start, scene.frame_end = 0, len(idx) - 1
    fps = 1 / (float(d["dt"]) * args.stride)
    scene.render.fps = round(fps)
    scene.render.fps_base = round(fps) / fps
    scene.frame_set(0)
    if args.glb:
        bpy.ops.object.select_all(action="DESELECT")
        rig.select_set(True)
        mesh.select_set(True)
        bpy.context.view_layer.objects.active = rig
        bpy.ops.export_scene.gltf(
            filepath=str(args.glb.resolve()),
            use_selection=True,
            export_animations=True,
            export_frame_range=True,
        )
    if args.overlay:
        origin = d["pos"][idx[0], args.trial, 0, :2]
        refs = d["ref"][idx, args.trial].copy()
        refs[:, :, :2] -= origin
        contacts = d["contacts"][idx, args.trial]
        for n in (
            "pelvis",
            "head",
            "hand_L",
            "hand_R",
            "foot_L",
            "foot_R",
            "toe_L",
            "toe_R",
        ):
            b = names.index(n)
            bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=1, radius=0.066)
            marker = bpy.context.object
            marker.name = "reference_" + n
            marker.show_in_front = True
            mat = bpy.data.materials.new("reference " + n)
            mat.diffuse_color = (0.15, 0.7, 1, 1)
            marker.data.materials.append(mat)
            for f in range(len(idx)):
                marker.location = refs[f, b]
                marker.keyframe_insert("location", frame=f)
            if n.startswith(("foot_", "toe_")):
                bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=1, radius=0.10)
                dot = bpy.context.object
                dot.name = "contact_" + n
                dot.show_in_front = True
                green = bpy.data.materials.new(dot.name)
                green.diffuse_color = (0.12, 1, 0.18, 1)
                dot.data.materials.append(green)
                for f in range(len(idx)):
                    dot.location = (pos[f, b, 0], pos[f, b, 1], 0.025)
                    dot.scale = (1, 1, 0.24) if contacts[f, b] else (0, 0, 0)
                    dot.keyframe_insert("location", frame=f)
                    dot.keyframe_insert("scale", frame=f)
    # Flat tiles provide a world-space ruler and make stance sliding visible.
    verts, faces = [], []
    for x in range(-18, 19):
        for y in range(-60, 22):
            a = len(verts)
            verts.extend(
                [
                    (x * 0.8, y * 0.8, 0),
                    ((x + 1) * 0.8, y * 0.8, 0),
                    ((x + 1) * 0.8, (y + 1) * 0.8, 0),
                    (x * 0.8, (y + 1) * 0.8, 0),
                ]
            )
            faces.append((a, a + 1, a + 2, a + 3))
    grid = bpy.data.meshes.new("Floor tiles")
    grid.from_pydata(verts, [], faces)
    floor = bpy.data.objects.new("Ground", grid)
    scene.collection.objects.link(floor)
    for shade in (0.17, 0.23):
        mat = bpy.data.materials.new(f"Tile {shade}")
        mat.diffuse_color = (shade * 0.85, shade, shade * 1.08, 1)
        grid.materials.append(mat)
    for p in grid.polygons:
        x, y, _ = grid.vertices[p.vertices[0]].co
        p.material_index = (round(x / 0.8) + round(y / 0.8)) % 2
    cam = bpy.data.objects.new("Walk camera", bpy.data.cameras.new("Walk camera"))
    scene.collection.objects.link(cam)
    scene.camera = cam
    camera = json.loads(Path(__file__).with_name("render_camera.json").read_text())
    cam.data.lens = camera["lens_mm"]
    cam.data.sensor_width = camera["sensor_width_mm"]
    offset = Vector(camera["offset"])
    cam.rotation_euler = (-offset).to_track_quat("-Z", "Y").to_euler()
    # Follow a smooth horizontal track. Preserve all measured vertical motion.
    for f in range(len(idx)):
        window = camera["smoothing_half_window"]
        xy = pos[max(0, f - window) : min(len(idx), f + window + 1), 0, :2].mean(0)
        cam.location = Vector((xy[0], xy[1], camera["target_height"])) + offset
        cam.keyframe_insert("location", frame=f)
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.display.shading.color_type = "TEXTURE"
    scene.display.shading.light = "STUDIO"
    scene.display.shading.show_shadows = True
    scene.display.shading.show_cavity = True
    scene.display.shading.background_type = "WORLD"
    scene.world = scene.world or bpy.data.worlds.new("Walk studio")
    scene.world.color = (0.13, 0.17, 0.21)
    scene.render.film_transparent = False
    scene.render.resolution_x, scene.render.resolution_y = camera["width"], camera["height"]
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    movie = args.movie.resolve()
    with tempfile.TemporaryDirectory() as tmp:
        scene.render.filepath = str(Path(tmp) / "frame_")
        bpy.ops.render.render(animation=True)
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-framerate",
                str(fps),
                "-i",
                str(Path(tmp) / "frame_%04d.png"),
                "-c:v",
                "libx264",
                "-crf",
                "19",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(movie),
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
