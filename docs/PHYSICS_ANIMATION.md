# AnyMimic physics animation

For new characters, use the [Mini-Brain v5 training skill](../skills/anymove-physics-train/SKILL.md). The cave troll below documents the original residual-controller pilot.

Use the Meshy cave troll as the first character. The first milestone is one freely simulated troll taking several steps on level ground under a learned controller. The final deliverable is a relocatable character directory that another user can open, train, resume and run in simulation. The Meshy troll pilot now has a trained walk. Its [character bundle and operating instructions](../characters/cave_troll_meshy/README.md) contain the model, library, evaluated checkpoint and simulation footage. The stages below retain the original implementation plan and proposed acceptance criteria.

## Starting point

The existing concept, mesh and fitted motions belong together under `cave_troll_meshy`. For a new concept, use AnyMove's existing mesh, rig, reader, capture and take-selection stages to reach the same handoff. The reader checkpoint estimates joints from video. The new controller will learn how to move the physical body.

| Local input | What to carry forward |
|---|---|
| `assets/cave_troll_meshy/{creature,rig}.json` | 3.2 m target height, Z up, facing −Y, semantic foot landmarks and authored pose ranges |
| `assets/cave_troll_meshy/rigged/{rigged.blend,rig_info.json}` | The skinned mesh and expanded skeleton with 22 bones, 27 landmarks, parent indices and bone rest matrices |
| `runs/cave_troll_meshy/locomotion/clips/{Walk_Root,AngryRun_Root}.json` | Traveling references at 24 fps. The pack reports about 1.65 m/s for the walk and 6.22 m/s for the run. Start with the walk. |
| `runs/cave_troll_meshy/clips/threat_display/motion.json` | A separate upper-body gesture to exercise balance after locomotion works |
| `picks/cave_troll_meshy.json` and `runs/cave_troll_meshy/locomotion/locomotion.json` | Source-take identity, loop choices and kinematic baselines for comparing the simulation |

## 1. Prove the external character interface

The inspected ProtoMotions revision is `8eba17f80`. In `protomotions/train_agent.py`, `--experiment-path` already loads an external Python file. That file supplies the environment, observations, rewards, motion library and PPO config. In `protomotions/utils/config_builder.py`, `build_standard_configs` calls `robot_config(args.robot_name)` **before** it constructs the simulator and invokes the experiment's customization hook. The factory in `protomotions/robot_configs/factory.py` accepts a fixed set of names. Putting a new robot class beside the external experiment alone will fail on this checkout.

Extend the ProtoMotions factory once to accept a qualified Python factory such as `troll_character.robot:build` through the existing robot-name argument. It should import the named callable, obtain a fully initialized `RobotConfig` and apply the usual config updates. Preserve existing short-name behavior. Pin the revision containing this change (or ship the small versioned patch with the runtime lock). Each subsequent character supplies its own importable package. The same lookup then works for training and factory-based visualization. Prefer stock config classes returned from the factory so frozen configs can reload in a fresh process.

Test this seam before building the full troll. Load a minimal external free-base test rig, verify the trainer and visualizer resolve its asset and action count, run a PPO update, save, move the bundle and reload. Exercise a built-in robot through the same factory as a regression check.

## 2. Generate and calibrate the articulated body

- Build a reusable AnyMove exporter from the expanded rest skeleton and skin weights. Emit named bodies, joint frames and a bone-to-body/DOF map that also covers merged or fixed bones. Keep the pelvis free and its MJCF rest quaternion at identity. Express the pelvis bone's rest basis in the mapping. The local `components/pose_lib.py` parser accepts fixed children or **one or three hinges per moving body**. Pick axes from the actual anatomy and capture ranges. If a knee becomes a single hinge, measure the lost off-axis motion.
- Fit capsules to limb volumes, a compound torso and head, and contact shapes for heels, soles and toes. Fit in link coordinates using the weighted mesh. Review the silhouettes in front and side views, and sweep the crouch and stride for self-intersection. Set friction and collision pairs deliberately. Attach the original skinned visual with bind offsets so playback of simulated body transforms can be checked on the recognizable troll.
- Estimate segment volume from a closed mesh partition or disjoint fitted volumes. Record the assumed densities and any chosen total mass. Compute each link's mass, center of mass and inertia about that center, with segment offsets included when combining shapes. Emit explicit inertials, check positive principal moments and the inertia triangle inequalities, and compare summed mass and whole-body center of mass with the authored target. Keep the density and mass overrides editable. The creature's anatomy provides scale and proportions, while mass and strength require assumptions or supplied measurements. [MJCF inertial properties](https://mujoco.readthedocs.io/en/stable/XMLreference.html#body-inertial)
- Estimate joint torque demand from distal mass and gravity lever arms in support poses. Refine with reference accelerations and foot support during stance. Record peak torque in N·m, angular speed in rad/s and a documented strength margin per joint group. For initial PD gains use effective rotational inertia and a chosen response frequency, then tune against step response at the actual control rate. Record gains separately from torque and speed limits. Verify the selected backend enforces those limits with a step large enough to saturate a drive.
- Validate first with a passive drop, then an actuator step test and a controlled two-foot stance on flat ground. Inspect mass, inertia, axes, limits and foot contacts **after** simulator import. A free body should fall with drives disabled. A loaded foot should support weight over its sole. Log torque saturation, oscillation, penetration and center-of-mass drift. Resolve bad pivots or under-sized feet before spending time on PPO.

## 3. Build a character-native reference library

Implement the converter against `blender/apply_motion.py` and the generated physics model. Compare a rest frame and an asymmetric moving frame to evaluated Blender bone transforms. Compose the rest pelvis pose with the fitted WXYZ root quaternion, add the translation offset to its rest position, and apply the non-root local XYZ rotations in radians. Map them to the actual MJCF hinge axes and order. Retain AnyMove's −Y heading or transform the asset, references and heading together. Confirm one-sided motion, travel direction and planted feet in the simulator.

Build qpos by name. Use the pinned ProtoMotions pose library to reconstruct transforms and velocities at the clip's declared rate, and serialize a CPU `RobotState.to_dict()` for each `.motion` in the COMMON convention (body quaternions XYZW). Include DOF positions and velocities, body positions and orientations, linear and angular velocities, fps and per-body contact labels. Regenerate contacts from final forward kinematics, foot geometry, height and velocity after any trimming or looping. In the current 39-frame `Walk_Root.json`, copied source contact runs include frame indices above 100. The shaped landmark positions are also seam-adjusted separately from the pose. Recompute them for validation.

Use root-traveling cycles for walking and running. To build longer references, accumulate one cycle's horizontal displacement and omit the duplicated seam sample. Review stride, velocity continuity, stance slip, joint-limit projection and penetration. Start the library with a supported neutral stance and the walk. Add the run and display after checking dynamic feasibility, then capture independent idles, starts, stops, turns and walk/run transitions. Use AnyMove's reader and take-quality checks for fresh capture. Keep source fps, take ID, transformations, rig fingerprint and quality metrics in a manifest. Split by original take **before** mirroring, cropping, looping or speed changes. Acquire independent takes for held-out evaluation.

Deliver weighted `motions/train.yaml` and `motions/heldout.yaml` with clip paths relative to each YAML, plus the native clips. A packed MotionLib `.pt` can be regenerated for faster startup. Load both splits through `protomotions/components/motion_lib.py` and compare sampled frames with converter output before training.

## 4. Train and evaluate the troll policy

Use Isaac Lab for the first GPU training backend. This checkout has an MJCF-to-USD conversion path in `protomotions/simulator/isaaclab/utils/mjcf_to_usd.py`. Treat the USD cache as disposable. Verify that the imported articulation's body and DOF names map back to the source and that effort limits and colliders survive conversion.

1. Define the external experiment using `examples/experiments/mimic/mlp.py` as the baseline. Set the troll's anatomical forward axis, reset height, neutral pose, trackable bodies and left/right foot contact groups in its own config. Instantiate a fresh PPO actor and critic. Observe simulated body state, previous actions and upcoming reference poses in a consistent heading frame. Size the actor output from the rig's actuated DOFs. The policy issues bounded joint position targets to torque-limited PD drives. Gravity, contacts and integration determine the floating root.
2. Start on flat ground with one environment. Verify action sign and observation dimensions, then complete a small batched PPO update and reload its checkpoint. Train stance and overfit a single traveling walk. Inspect actual contact forces and per-joint saturation alongside reference and simulated trajectories. If the pelvis falls at the same phase each stride, replay that stance and inspect torque demand, sole contact and reference acceleration before changing rewards.
3. Increase parallel environments after measuring memory and samples/s on the training GPU. Expand to a balanced library, initialize episodes at varied reference phases, and track body pose, velocity, root height and foot contacts with action-smoothness and power penalties. Scale distance tolerances to the troll. Track falls separately from ordinary clip endings. Use distinct run names for new datasets or policy shapes. Save policy, normalization state, resolved configs, optimizer state for resume, seeds and dataset hashes.
4. Select by held-out rollouts. Compare with a standing-PD baseline on the same takes. Proposed first walk targets are 9 of 10 reset seeds completing ten consecutive strides without falling or a hidden reset, mean speed within 15% of the reference, mean body-position error below 5% of standing height and median planted-foot slip below 5 cm per stance. Calibrate thresholds against source quality and fix them before scoring the held-out set. Report each behavior separately, including run completion, display balance and the fraction of control steps at torque limits.
5. Record a normal-speed rollout with the original skinned troll following simulated links. Show the same run with contact points and reference overlay, and apply a small lateral impulse during walking to expose the physical response. Disable drives in a separate rollout to demonstrate loss of support. Log resets and keep state writes confined to initialization/reset. The delivery video should show continuous action under gravity and contact.

## Portable delivery and acceptance

Generate the following directory for each character.

```text
cave_troll_meshy/
  character.json                  # schema, scale, frames, hashes, build assumptions
  runtime.lock                    # ProtoMotions + loader revision, simulator and Python deps
  pyproject.toml
  troll_character/{robot,experiment}.py
  source/                         # rig info, authored overrides, selected fitted clips and skin
  assets/                         # MJCF, referenced meshes, textures, skin binding, body/DOF map
  motions/                        # native clips, split YAMLs and source manifest
  results/<run>/                  # checkpoint and sibling resolved training/inference configs
  reports/                        # rig calibration, motion QA, held-out scores and rollout
  run                             # proposed build, check, train, resume and play entry points
```

Implement the shared exporter and converter once in AnyMove. Package their pinned implementation or an installable version with the build dependencies. Capture the model and texture files and selected clip inputs explicitly since AnyMove ignores many generated files in Git. The launcher should start in the bundle root, make its local Python package importable and persist relative asset and motion paths. ProtoMotions resolves an explicit relative `asset_root` against the working directory. Keep custom observation classes in a stable importable module if they enter a frozen config.

Once the proposed loader and bundle exist, the first training smoke test should be reproducible from the bundle root with the pinned simulator environment active. Use the trainer's iteration limit so the test includes optimization. Keep this run separate from the longer training run.

```bash
python -m protomotions.train_agent \
  --robot-name troll_character.robot:build --simulator isaaclab \
  --experiment-path troll_character/experiment.py --experiment-name troll_smoke \
  --motion-file motions/train.yaml --num-envs 16 --batch-size 64 \
  --training-max-iterations 1 --headless --seed 0
```

For the release test, unpack under a different absolute path, use a clean process with the pinned runtime and make the original character files unavailable. Rebuild the model and motion index, start a fresh training update, resume a saved run and play its checkpoint using the adjacent `resolved_configs_inference.pt`. Repeat the scored walk and render the skinned character. Archive the exact commands, versions, seed, metrics and video with the bundle.
