# Meshy cave troll in Isaac Lab

This bundle runs the original Meshy troll in gravity and ground contact with a free pelvis, 22 rigid bodies and 63 driven hinges. A ProtoMotions PPO actor observes simulated body state, the next reference pose and its previous action. At 30 Hz it adds a bounded angular correction to the next walk pose. Joint limits and torque-capped PD drives apply the targets in PhysX at 120 Hz. The checkpoint is a reference-conditioned walk controller.

**Play the scored controller** from this directory with `./run play`. The Kit viewport attaches the original textured skin to the simulated links on environment zero. Run `TROLL_LIVE_SKIN=0 ./run play` to inspect the physical primitives. Exit the viewer with Ctrl+C.

- [Normal-speed walk](reports/troll_walk.mp4), [contact and reference overlay](reports/troll_contacts.mp4), and [skinned GLB](reports/troll_walk.glb) use measured simulator transforms. Cyan markers indicate reference joints and green markers indicate measured foot or toe contact. The [live Isaac viewport](reports/live_view.png) uses the same policy and original textured skin.
- [Physics collider reel](https://github.com/user-attachments/assets/e12fa073-99c8-4b63-ba83-fb822653682a) overlays the actual capsule colliders (cyan) and foot/toe boxes (amber) on the measured update-100 walk, using the same recorded transforms and perspective camera. [Local MP4](reports/troll_walk_colliders.mp4) · [Render provenance](reports/troll_walk_colliders.json).
- [Scored rollouts](reports/check100.json) include continuous walks, reference PD alone, disabled drives and a lateral push. The trace in `reports/check100.npz` contains the positions, rotations and contact flags.
- [Physics calibration](reports/calibration.json), [segment inertials](reports/inertials.json), [Blender comparison](reports/blender_fk.json) and [relocation proof](reports/portability.json) record the input and runtime checks.

## Measured result

| Ten reset seeds, 15.83 s per continuous trial | Update 100 | Update 280 |
|---|---:|---:|
| Passed all walking criteria | 10/10 | 10/10 |
| Mean forward distance | 26.14 m | 26.07 m |
| Mean speed (reference 1.65 m/s) | 1.65 m/s | 1.65 m/s |
| Mean body-position error | 11.7 cm | 11.9 cm |
| Mean of per-trial median stance slip | 3.2 cm | 4.2 cm |

The scored release uses update 100, which had lower stance slip and position error on the paired comparison. Each nominal trial had at least ten ground strikes per foot and zero falls or termination signals. The matched reference-only PD and drives-disabled controls both fell. The learned policy stayed upright under a roughly 769 N·s lateral pelvis impulse. Stance slip integrates horizontal motion of the lowest contacting foot or toe collider corner over each complete stance.

The first smoke run used 16 environments and 512 transitions. Its checkpoint loaded after a physical directory move with the original path absent. The walk policy first passed at 3,276,800 transitions. A relocated copy of the longer run resumed at update 275 and finished at 280 with 9,175,040 environment transitions. Both Adam optimizers advanced from step 6,600 to 6,672. The [relocated score](reports/relocated_walk_score.json) and [final training checkpoint score](reports/final_walk.json) record the matched seeds and all three controls.

## Run from a new location

Use the versions in `runtime.lock` and a compatible NVIDIA GPU, graphics driver and Isaac Lab installation. Set `PROTOMOTIONS_ROOT` to the pinned ProtoMotions source checkout and `PROTO_PYTHON` to its Isaac Lab Python. The Python package and the checkout’s `examples/experiments` must be importable. The launcher sets the working directory and Python path. On the development machine it also recognizes the existing `protomotion_isaaclab_12` environment.

A clean checkout at the pinned revision needs the included generic external-robot loader patch once. Apply it from the bundle root. On the development checkout it is already applied.

```bash
git -C "$PROTOMOTIONS_ROOT" apply --check "$PWD/external-robot.patch"
git -C "$PROTOMOTIONS_ROOT" apply "$PWD/external-robot.patch"
```

The following commands use the same asset and native motion library as the recorded walk.

```bash
./run play
./run score
./run train --experiment-name my_walk --training-max-iterations 100
./run check
```

`./run play` and `./run score` select `results/walk/validated_100.ckpt`. Pass `--checkpoint` for another checkpoint. `./run score` runs ten walking trials plus three controls with one initialization per environment. It writes `reports/walk.json` and `reports/walk.npz`. Pass `TROLL_SEED` to vary the reset phases. For the one-update smoke test, choose a fresh run name and use `--num-envs 16 --batch-size 128 --training-max-iterations 1`. Reusing a run name with an existing `last.ckpt` resumes its optimizer and frozen configuration. Use `./run resume --training-max-iterations 425` to extend the shipped walk training run to a total of 425 updates.

## Rebuild and render

`./run build` rebuilds the MJCF, controller parameters and native motion library. It uses `source/skin.npz`, the expanded skeleton and the fitted clips. Rebuild the skin extraction or live visual after changing the Blender rig. Use Blender 5.2.1 and FFmpeg for the recorded-motion exports.

```bash
"$BLENDER" --factory-startup -b source/rigged.blend --python-exit-code 1 -P source/extract_skin.py -- source
"$BLENDER" --factory-startup -b source/rigged.blend --python-exit-code 1 -P source/export_skin.py -- assets/skin.usdz
./run build
"$BLENDER" --factory-startup -b source/rigged.blend --python-exit-code 1 -P source/check_blender_pose.py -- .
./run render reports/walk.npz reports/walk.mp4 --glb reports/walk.glb
./run render reports/walk.npz reports/contacts.mp4 --overlay
./run colliders
```

`./run colliders` overlays the shipped `reports/check100.npz` trial zero on its matching `reports/troll_walk.mp4`. For another rollout, pass `--trajectory`, `--video`, and `--output`; the skin video must use the same trial, stride and camera settings. The compositor uses NumPy, SciPy, MuJoCo, OpenCV and FFmpeg.

The rigid model uses disjoint 4 cm voxels of the filled mesh, assigned to bones via the nearest weighted surface, at an assumed uniform density of 985 kg/m³. The resulting mass is 4,271 kg. Segment centers and principal inertias come from those voxels. Joint torque caps use gravity lever arms, estimated stance loads and a 2.4 strength margin. Mass, strength and friction are modeling assumptions for a fictional creature. The XML’s 3-axis joint order differs from Blender’s Euler representation. Per-clip maximum reference limit excess is recorded in `character.json`. Policy targets are clamped to the physical limits.

The walk at 24 fps spans 38 source-frame intervals. The converter accumulates its travel over 14 cycles, joins each endpoint once, aligns the lowest foot collider to ground, recomputes velocities and derives contact labels from the resulting sequence. It also builds native stand, run and display references. `motions/walk.yaml` selects the training walk. `motions/heldout.yaml` indexes the two independent non-walk takes. Only one source walk was available. Performance on the recorded walk establishes behavior across initial phases. Generalization to a newly captured walk remains unmeasured.
