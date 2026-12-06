---
name: anymove-physics-rig
description: Build or calibrate a floating-base ProtoMotions physics rig from an AnyMove skinned character, including collision, segment mass and inertia, joint drives and the mapping back to the visual skeleton.
license: Apache-2.0
---

# Build a physics rig

Use the rigged character produced by `anymove-rig`. If the request starts with a new character idea, return to [concept approval and Meshy generation](../anymove-rig/SKILL.md#1-approve-the-concept-and-generate-the-mesh) before building the physics rig. For the cave troll pilot and the external robot loading design, read [the implementation plan](../../docs/PHYSICS_ANIMATION.md).

1. Read the expanded `assets/<creature>/rigged/rig_info.json` and inspect the weighted mesh in `rigged.blend`. The authored `rig.json` can omit mirrored bones. Carry rest matrices, parents, length units, left/right identity and anatomical forward direction into the bundle.
2. Generate an MJCF with a free root and named links. Write a map from each visual bone and contact landmark to its simulated body and local offset. Check the installed pose parser's root and hinge requirements. Verify the rest pose and an asymmetric flexion on both the simulated skeleton and skin.
3. Use skin-weighted geometry to place limb and torso primitives. Inspect the feet at contact height. Compute explicit inertials from disjoint segment volumes and documented densities or measured masses. Save per-link center of mass, principal inertia, whole-body mass and any overrides so calibration can be reproduced.
4. Estimate torque at representative support poses, then size drives for acceleration as well as gravity. Keep torque caps, velocity limits, stiffness and damping as distinct quantities. Populate the robot's control config and verify the resolved values for **every** actuated DOF. Measure effort, overshoot and settling under load at the runtime timestep.
5. Compile in the intended simulator. Check body/DOF ordering, collider alignment, passive drop, loaded stance and torque saturation. Save model, textures, map and calibration report under the character's own directory with relative paths. Pass the rig fingerprint and contact names to `anymove-motion-library`.

The working Meshy example keeps its source skin, voxel-based inertials and actuator settings together. From its bundle root, use `./run build` to regenerate assets and `./run check` to measure passive drop and drive saturation. [Meshy pilot instructions](../../characters/cave_troll_meshy/README.md)
