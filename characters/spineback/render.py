"""Render measured simulator link transforms on the original Meshy skin in Blender."""

import argparse
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import bpy
import numpy as np
from mathutils import Quaternion, Vector


def restore_texture(mesh):
    for material in mesh.data.materials:
        tree = material.node_tree
        shader = next(n for n in tree.nodes if n.type == "BSDF_PRINCIPLED")
        base = shader.inputs["Base Color"]
        if base.is_linked and base.links[0].from_node.type == "MIX":
            mix = base.links[0].from_node
            image = next(
                (
                    s.links[0].from_socket
                    for s in mix.inputs
                    if s.name == "A" and s.is_linked
                ),
                None,
            )
            if image:
                tree.links.new(image, base)
                tree.nodes.active = image.node
    paint = mesh.data.color_attributes.get("legpaint")
    if paint:
        mesh.data.color_attributes.remove(paint)


def pack(manifest, output):
    scene = bpy.context.scene
    rig, mesh = bpy.data.objects["rig"], bpy.data.objects["body"]
    restore_texture(mesh)
    rig.animation_data_clear()
    for name, spec in json.loads(manifest.read_text()).items():
        with np.load(manifest.parent / spec["file"]) as trace:
            pos = trace["pos"][:, spec["trial"]].copy()
            pos[:, :, :2] -= pos[0, 0, :2].copy()
            action = animate(
                rig,
                trace["body_names"].tolist(),
                pos,
                trace["rot"][:, spec["trial"]],
                name,
            )
            scene.render.fps = round(1 / float(trace["dt"]))
        action.use_frame_range = True
        action.frame_start, action.frame_end = 0, len(pos) - 1
        track = rig.animation_data.nla_tracks.new()
        track.name = name
        track.strips.new(name, 0, action)
        track.mute = True
        rig.animation_data.action = None
    bpy.ops.object.select_all(action="DESELECT")
    rig.select_set(True)
    mesh.select_set(True)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.export_scene.gltf(
        filepath=str(output.resolve()),
        use_selection=True,
        export_animation_mode="ACTIONS",
        export_frame_range=False,
        export_nla_strips=True,
        export_anim_single_armature=True,
        export_reset_pose_bones=True,
        export_image_format="JPEG",
        export_jpeg_quality=90,
    )


def animate(rig, names, pos, rot, name):
    bones = [rig.pose.bones[n] for n in names]
    rest = [b.bone.matrix_local.to_quaternion() for b in bones]
    last = [None] * len(names)
    for f in range(len(pos)):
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
    rig.animation_data.action.name = name
    return rig.animation_data.action


def add_drop_spheres(trace, indices, trial):
    materials = []
    for label, color, metallic in [
        ("Iron", (0.105, 0.135, 0.16, 1), 0.75),
        ("Copper band", (0.85, 0.24, 0.038, 1), 0.57),
    ]:
        mat = bpy.data.materials.new(label)
        mat.use_nodes = True
        shader = mat.node_tree.nodes.get("Principled BSDF")
        shader.inputs["Base Color"].default_value = color
        shader.inputs["Metallic"].default_value = metallic
        shader.inputs["Roughness"].default_value = 0.34
        materials.append(mat)
    origin = trace["pos"][indices[0], trial, 0, :2]
    path = trace["spheres"][indices].copy()
    path[:, :, :2] -= origin
    for slot, release in enumerate(trace["drops"]):
        radius = trace["radii"][slot]
        bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=32, radius=radius)
        obj = bpy.context.object
        obj.name = f"Drop sphere {slot + 1}"
        for mat in materials:
            obj.data.materials.append(mat)
        for polygon in obj.data.polygons:
            polygon.use_smooth = True
            polygon.material_index = int(abs(polygon.center.z / radius - 0.22) < 0.10)
        obj.rotation_mode = "QUATERNION"
        last = None
        for f, sample in enumerate(path[:, slot]):
            obj.hide_render = bool(indices[f] < release)
            obj.keyframe_insert("hide_render", frame=f)
            obj.location = sample[:3]
            q = Quaternion((sample[6], *sample[3:6]))
            if last is not None:
                q.make_compatible(last)
            obj.rotation_quaternion = q
            obj.keyframe_insert("location", frame=f)
            obj.keyframe_insert("rotation_quaternion", frame=f)
            last = q


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("trajectory", type=Path)
    parser.add_argument("movie", type=Path)
    parser.add_argument(
        "--pack",
        action="store_true",
        help="Pack the trials selected in a JSON manifest into a GLB",
    )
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
    if args.pack:
        return pack(args.trajectory, args.movie)
    d = np.load(args.trajectory)
    idx = np.arange(0, len(d["pos"]), args.stride)[: args.limit]
    names = d["body_names"].tolist()
    pos = d["pos"][idx, args.trial].copy()
    rot = d["rot"][idx, args.trial]
    pos[:, :, :2] -= pos[0, 0, :2].copy()
    scene = bpy.context.scene
    rig, mesh = bpy.data.objects["rig"], bpy.data.objects["body"]
    rig.animation_data_clear()
    restore_texture(mesh)
    animate(rig, names, pos, rot, args.trajectory.stem)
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
    drops = "spheres" in d
    if drops:
        add_drop_spheres(d, idx, args.trial)
    if args.overlay:
        origin = d["pos"][idx[0], args.trial, 0, :2]
        refs = d["ref"][idx, args.trial].copy()
        refs[:, :, :2] -= origin
        contacts = d["contacts"][idx, args.trial]
        for n in (
            "pelvis",
            "head",
            "fpaw_L",
            "fpaw_R",
            "hpaw_L",
            "hpaw_R",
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
            if n.startswith(("fpaw_", "hpaw_")):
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
    for x in range(-45, 46):
        for y in range(-68, 46):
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
    for shade in (0.24, 0.30):
        mat = bpy.data.materials.new(f"Tile {shade}")
        mat.diffuse_color = (shade * 0.85, shade, shade * 1.08, 1)
        mat.use_nodes = True
        floor_shader = mat.node_tree.nodes.get("Principled BSDF")
        floor_shader.inputs["Base Color"].default_value = mat.diffuse_color
        floor_shader.inputs["Roughness"].default_value = 0.92
        grid.materials.append(mat)
    for p in grid.polygons:
        x, y, _ = grid.vertices[p.vertices[0]].co
        p.material_index = (round(x / 0.8) + round(y / 0.8)) % 2
    cam = bpy.data.objects.new("Walk camera", bpy.data.cameras.new("Walk camera"))
    scene.collection.objects.link(cam)
    scene.camera = cam
    cam.data.type = "ORTHO"
    cam.data.ortho_scale = 7.35 if drops else 5.65
    offset = Vector((8.2, -5.0, 2.55))
    cam.rotation_euler = (-offset).to_track_quat("-Z", "Y").to_euler()
    for f in range(len(idx)):
        xy = pos[max(0, f - 5) : min(len(idx), f + 6), 0, :2].mean(0)
        cam.location = (
            Vector(
                (
                    xy[0],
                    xy[1] + 0.12,
                    2.02
                    if drops
                    else (1.52 if args.trajectory.stem != "jump" else 1.7),
                )
            )
            + offset
        )
        cam.keyframe_insert("location", frame=f)
    scene.render.engine = "BLENDER_EEVEE"
    scene.eevee.taa_render_samples = 12
    scene.world = scene.world or bpy.data.worlds.new("Studio")
    scene.world.use_nodes = True
    bg = scene.world.node_tree.nodes.get("Background")
    bg.inputs[0].default_value = (0.72, 0.77, 0.84, 1)
    bg.inputs[1].default_value = 0.55
    for name, energy, color, angles in [
        ("Key", 3.0, (1.0, 0.91, 0.77), (34, -24, -35)),
        ("Rim", 2.1, (0.70, 0.82, 1.0), (55, 15, 150)),
    ]:
        lamp = bpy.data.lights.new(name, "SUN")
        lamp.energy, lamp.color, lamp.angle = energy, color, math.radians(25)
        obj = bpy.data.objects.new(name, lamp)
        scene.collection.objects.link(obj)
        obj.rotation_euler = [math.radians(x) for x in angles]
    scene.render.film_transparent = False
    scene.render.resolution_x, scene.render.resolution_y = 960, 640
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
