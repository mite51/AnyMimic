"""Bind the display skeleton to measured world poses from the physical links."""

from pathlib import Path

import numpy as np
from pxr import Gf, UsdGeom, UsdSkel, Vt
from scipy.spatial.transform import Rotation


class LiveSkin:
    def __init__(self, stage, body_names, asset=Path("assets/skin.usdz")):
        visual = stage.DefinePrim("/World/ClassicJabberwocky", "Xform")
        visual.GetReferences().AddReference(str(asset.resolve()))
        # Keep the skin and its culling bounds near one another as it travels
        # through a large terrain tile. Physics remains in world coordinates.
        self.origin = UsdGeom.Xformable(visual).AddTranslateOp(opSuffix="walk")
        self.skeleton = UsdSkel.Skeleton.Get(
            stage, visual.GetPath().AppendPath("rig/rig")
        )
        joints = self.skeleton.GetJointsAttr().Get()
        self.order = [body_names.index(token.rsplit("/", 1)[-1]) for token in joints]
        self.parents = np.array(UsdSkel.Topology(joints).GetParentIndices())
        rest = self.skeleton.GetRestTransformsAttr().Get()
        self.root_bind = Rotation.from_matrix(np.asarray(rest[0])[:3, :3].T)
        animation = UsdSkel.Animation.Define(
            stage, visual.GetPath().AppendChild("PhysicalPose")
        )
        animation.CreateJointsAttr(joints)
        animation.CreateScalesAttr(Vt.Vec3hArray([Gf.Vec3h(1)] * len(joints)))
        binding = UsdSkel.BindingAPI.Apply(self.skeleton.GetPrim())
        binding.CreateAnimationSourceRel().SetTargets([animation.GetPath()])
        self.translations = animation.CreateTranslationsAttr()
        self.rotations = animation.CreateRotationsAttr()
        collision_rig = stage.GetPrimAtPath("/World/envs/env_0/Robot")
        if collision_rig:
            UsdGeom.Imageable(collision_rig).MakeInvisible()

    def update(self, positions, quaternions):
        pos = positions[self.order].astype(np.float64)
        origin = np.array([pos[0, 0], pos[0, 1], 0.0])
        self.origin.Set(Gf.Vec3d(*origin))
        pos -= origin
        rotations = Rotation.from_quat(quaternions[self.order])
        rotations[0] = rotations[0] * self.root_bind
        parents = rotations[self.parents[1:]].inv()
        local = rotations.as_quat()
        local[1:] = (parents * rotations[1:]).as_quat()
        translations = pos.copy()
        translations[1:] = parents.apply(pos[1:] - pos[self.parents[1:]])
        self.translations.Set(Vt.Vec3fArray.FromNumpy(translations.astype(np.float32)))
        self.rotations.Set(
            Vt.QuatfArray([Gf.Quatf(w, Gf.Vec3f(x, y, z)) for x, y, z, w in local])
        )
