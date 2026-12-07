# Spineback

The supplied concept became a textured Meshy 7.5 quadruped. The 4 m nose-to-tail scale is an authoring choice. Its 27-link skeleton has 78 actuated hinges and follows the staggered limbs in the supplied pose, with separate joint landmarks on each side and six tail links. [Original concept](source/supplied.png) · [Meshy settings and task ID](source/mesh-task.json)

The four named actions are `walk`, `run`, `stalk` and `jump`. The walk uses a four-beat footfall sequence. The faster run uses diagonal pairs. The stalk lowers the pelvis and neck, takes shorter steps, and holds each foot on the ground longer. The jump compresses all four legs, extends through the ground, tucks and lands. [Authored clips on the textured skin](exports/spineback-authored.glb)

## Trained v5 example

The [repository quick start](../../README.md#quick-start) scores the included Mini-Brain v5 model. Its inference weights come from the clean-trained Spineback run, seed 0, at update 1,280. The optimizer state stays in the full training archive. The commands below use the original residual pilot.

## SuperMimic three-hour result

The revised Spineback controller trained for **180 minutes on the RTX 5090**, collecting **38,989,824 real transitions**. At the final checkpoint it passed **48/64 strict continuous tracking trials**, finished upright in **64/64**, and measured **0.198 m tracking error**. Running reached **3.44 m/s**. Walk, stalk and jump each passed 16/16; running passed 0/16. [Controller comparison](https://github.com/user-attachments/assets/e980c0db-977d-4459-b902-a0b8ee0cf77d) · [Full findings](../../docs/full-mimic-report.md#supermimic-training-progress) · [Measurements](reports/supermimic/three-hour.json)

```bash
./run supermimic setup
./run supermimic score --run pretrained/supermimic-v2 \
  --checkpoint pretrained/supermimic-v2 --motions pretrained/supermimic-v2/motions \
  --horizon study --output ../../runs/supermimic/v2-replay
```

The package includes inference weights and converted clips; it does not include optimizer/replay resume state. SuperMimic required additional training time to approach similar walking, stalking and jumping behavior. Running still lagged behind the reference. [Setup and training recipe](supermimic_adapter/README.md)

## Physics and playback

An experimental [SuperMimic controller setup](supermimic_adapter/README.md) provides a separate MuJoCo-Warp training route for the same rig and four motions. Start with `./run supermimic setup`, `./run supermimic export`, `./run supermimic check` and `./run supermimic smoke`. The [Full Mimic Report](../../docs/full-mimic-report.md#supermimic-training-progress) records its time-budget extension separately from the Isaac Lab comparison.

Use the pinned runtime in [runtime.lock](runtime.lock). Set `PROTOMOTIONS_ROOT` to a matching ProtoMotions checkout and `PROTO_PYTHON` to its Isaac Lab Python. A fresh checkout at the pinned revision needs the generic external robot loader in [external-robot.patch](external-robot.patch). The development checkout already has this patch. From this character directory, apply it to a clean checkout with the following commands.

```bash
git -C "$PROTOMOTIONS_ROOT" apply --check "$PWD/external-robot.patch"
git -C "$PROTOMOTIONS_ROOT" apply "$PWD/external-robot.patch"
```

```bash
./run play --num-envs 1
SPINE_MOVE=stalk ./run play --num-envs 1
./run score
./run check
```

The 78 joint drives have bounded torques. The pelvis floats freely under gravity. At 30 Hz the trained PPO actor corrects reference joint targets, and feedforward terms account for the estimated loads on supporting feet. PhysX integrates the drives and ground contact at 120 Hz. The collision geometry uses capsules and four paw boxes, with self-contact disabled. Voxelized segment volumes and a uniform assumed density of 985 kg/m³ give an estimated mass of 1,304 kg.

```bash
./run build
./run train --experiment-name fresh_spineback --training-max-iterations 160
./run resume --training-max-iterations 300
BLENDER=/path/to/blender ./run render reports/release/jump.npz jump.mp4 --trial 0
```

The mesh, rigged Blender file, live USD skin, motion generator, native motion library, drive settings, runtime configs and release checkpoint use paths relative to this directory. The evaluation advances a continuous physical trial from each initial phase and records any tracking threshold crossings.

## Measured release

[Physics preview](exports/physics-motions.mp4) · [Four-action physics GLB](exports/spineback-physics.glb) · [Collider preview](exports/physics-motions-colliders.mp4)

All four actions were replayed on a relocated copy of the checkpoint. Each gait starts at several reference phases, and each jump starts on the ground. These are 16 starts per trained motion. Generalization to a new motion was not tested.

| Action | Median performance | Finished upright | Within the training tracking threshold throughout |
| --- | --- | --- | --- |
| Walk | 1.34 m/s, mean pelvis height 1.45 m | 16/16 | 16/16 |
| Run | 3.61 m/s, mean pelvis height 1.38 m | 16/16 | 16/16 |
| Stalk | 0.68 m/s, mean pelvis height 1.20 m | 16/16 | 16/16 |
| Jump | 0.55 m all-paw clearance, 0.50 s airborne | 16/16 | 16/16 |

All-paw jump clearance ranged from 0.54 to 0.56 m. 16/16 jump trials finished upright with all four feet registering ground contact in the final five frames. The training threshold flags any link exceeding 1 m of position error. The physical recordings continue through a flag so gait and recovery can be inspected.

The release checkpoint took 6.04 minutes of PPO training for 160 updates and 5,242,880 environment transitions. Meshing, setup, interrupted attempts and rendering are outside this time. The exported physics GLB was checked against 15 sampled frames per motion. Maximum joint-position discrepancy was 0.03 mm. [Per-action results](reports/release/summary.json) · [Training record](reports/training.json) · [GLB checks](reports/glb-check.json)

## Heavy sphere drops

[Watch the collider-overlay replay](exports/spineback-heavy-sphere-drops.mp4). Each sphere has a 0.30 m radius and a simulated mass of 500 kg. The checkpoint runs continuously through each clip. The spheres start at rest and fall under gravity. Three are released during each gait and two during the jump. The back spines are part of the visual mesh. Contact follows the body capsules and paw boxes shown in the overlay.

`./run impacts` captures fresh character and sphere trajectories in `reports/heavy-drops/`. The [impact checks](reports/heavy-drops/impacts.json) identify the first near-collider change in airborne velocity for each sphere, before ground impact and away from the other spheres.

The [1,250 kg replay](exports/spineback-sphere-drops-1250kg.mp4) uses the same radius and drop schedule. Run `./run impacts 1250` to reproduce it. All 11 drops hit. The walk and run ended tipped over, and the stalk and jump ended upright. [Impact measurements](reports/heavy-drops-1250kg/impacts.json)

## Matched controller comparison

The four additional experiments use the same four motions, seed 0, 1,024 environments, 32 control steps per rollout and 160 PPO iterations. `default-clean` and `default-drops` use the checkout's standard Mimic MLP. `v5-clean` and `v5-drops` reuse the pretrained, frozen v5 joint network with a freshly trained Spineback main brain. Each drop-trained variant starts independently. Its one pooled 1,250 kg sphere per environment can drop during training. Inference uses either zero spheres or the original fixed three-sphere test. The older residual controller remains available through `./run`.

From the bundle root, run `comparison/job score v5-clean` for 16 unperturbed starts per motion or `comparison/job impacts v5-drops` for the fixed drop schedule. Substitute any of the four run names. Each command loads its own final checkpoint and writes trajectories to `reports/comparison/<run>/`. The rig uses the masses, centers of mass and torque limits in its own MJCF and drive definitions. The portable `comparison/spineback_minibrain_v5.pt` retains the upstream reflex weights and normalization statistics. Its reshape metadata specifies 26 joints.

Use `comparison/job train <run>` to train or resume the named experiment. To repeat from scratch without replacing a saved checkpoint, use a fresh name, for example `./run train --experiment-path comparison/v5_drops.py --experiment-name v5-drops-repeat --training-max-iterations 160`. Within `comparison/`, `measure.py` summarizes the local rollouts and `reels.py` renders both comparison videos using the original Meshy skin. These scripts expect the Spineback directory as their working directory.

[Clean comparison film](reports/comparison/spineback-clean.mp4) · [1,250 kg collider comparison](reports/comparison/spineback-impacts.mp4) · [Measurements and learning curves](reports/comparison/measurements.json)

Across 16 starting phases per motion, the original controller finished upright in 46/64 sphere trials. V5 improved from 14/64 to 39/64 with drop training. Stock Mimic finished upright in 16/64 for both training conditions. The stock policies' upright finishes were all on the jump, where they showed zero median flight time in unperturbed testing. All five controllers were loaded from a separate copy for this panel. Run `comparison/job panel <run>` to repeat the 16 dropped and 16 phase-matched control trials per motion.
