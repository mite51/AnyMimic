---
name: anymove-motion-library
description: Convert AnyMove fitted clips into a character-specific ProtoMotions reference library, validate root motion and contacts, and build weighted training and held-out splits for imitation learning.
license: Apache-2.0
---

# Build a reference motion library

Begin with fitted motion JSON, the expanded rest skeleton, the physics rig and its ordered body/DOF map. Use [the implementation plan](../../docs/PHYSICS_ANIMATION.md) for the local troll inputs and ProtoMotions integration points.

1. Select original takes and their intended uses. Start with one feasible movement to debug conversion. For walking or running, select a traveling root-motion version and record its source. Assign splits by original take before cropping, mirroring or looping.
2. Use `blender/apply_motion.py` as the transform oracle. Compose the root rest basis, WXYZ local quaternion and armature-space translation correctly. Map the remaining local XYZ Euler rotations through the rest transforms into the physical DOFs. Compare reconstructed joint positions against evaluated Blender landmarks in metres, including a one-sided pose. Report losses from reduced hinge axes.
3. Build the reference with the MJCF-parsed kinematics. Preserve fps and root travel, unwrap rotations across frames and compute velocities after resampling or seam processing. For repeated loops, carry the cycle displacement forward and include each seam sample once.
4. Derive body contacts on the final frame sequence from sole height and speed. AnyMove's shape step can retain contact indices from an untrimmed take. Inspect planted feet, flight and angular velocity at seams. Map ankle/ball/toe landmarks to the simulated links that actually collide.
5. Write per-clip COMMON `RobotState` dictionaries to CPU `.motion` files and index them with MotionLib YAML entries containing relative `file` paths and sampling weights. Include the rig fingerprint, source take, timing and quality measurements. Load the library with the target ProtoMotions runtime, check tensor dimensions/order and preview the clips kinematically. Preserve held-out take identity for `anymove-physics-train`.

The Meshy bundle’s `build.py` converts the clips in `source/` and writes native motion files plus `walk.yaml`, `library.yaml` and `heldout.yaml`. Its Blender pose check compares every head on every frame of the source cycle. [Meshy pilot instructions](../../characters/cave_troll_meshy/README.md)

For a creature without a fitted walk take, an authored gait is another source. For a digitigrade rig, fit alternating foot paths to the measured leg segments and write the solved poses as AnyMove reference clips. Record their origin and measure foot-target residuals, joint limits and stance travel. Multiple speeds from the same generator share gait provenance.
