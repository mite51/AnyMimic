# AnyMimic · From concept to simulation

AnyMimic turns an animated creature into one that supports its own weight. Start with a rig and motion clips from [AnyMove](https://github.com/Patch-gg/anymove). Train a controller to follow those clips while gravity, foot contact and impacts determine how the body moves in Isaac Lab.

![Spineback walking, with the authored reference on the left and the physically driven character on the right](docs/anymimic/spineback-walk.gif)

[Quick start](#quick-start) · [How it works](#how-it-works) · [Full Mimic report](docs/full-mimic-report.md) · [Watch the 1,250 kg sphere test](https://github.com/user-attachments/assets/528672bd-4cd5-452a-ad49-202a1666ee54)

## What AnyMimic adds

- **A body with weight.** Collision shapes, estimated mass and inertia, and torque-limited joints turn the skeleton into a physical rig.
- **A learned controller.** Mini-Brain v5 combines whole-body coordination with a shared reflex at each joint.
- **A portable character.** Each character directory keeps the rig, motions, experiment and replay settings together. Spineback includes a trained v5 policy.

## Quick start

**Try Spineback.** Clone this repository and the ProtoMotions fork. Install the Isaac Lab environment for the [pinned runtime](characters/spineback/runtime.lock) using the [fork’s installation guide](https://github.com/mite51/ProtoMotions/blob/exteded_obs_training_experiment/docs/source/getting_started/installation.rst).

```bash
git clone https://github.com/mite51/AnyMimic.git
git clone --branch exteded_obs_training_experiment https://github.com/mite51/ProtoMotions.git
export PROTOMOTIONS_ROOT="$PWD/ProtoMotions"
cd AnyMimic/characters/spineback
```

On a fresh checkout of the pinned fork, enable the external character loader once. With the Isaac Lab Python environment active, replay the included 1,280-update v5 policy on walk, run, stalk and jump.

```bash
git -C "$PROTOMOTIONS_ROOT" apply --check "$PWD/external-robot.patch"
git -C "$PROTOMOTIONS_ROOT" apply "$PWD/external-robot.patch"
export PROTO_PYTHON="$(command -v python)"
./run score --checkpoint pretrained/v5-clean/policy.ckpt \
  --overrides agent.evaluator._target_=quadruped.evaluate.ActionEvaluator
```

**Build your own creature.** Follow the [AnyMove quick start](https://github.com/Patch-gg/anymove#quick-start), then use the [physics rig](skills/anymove-physics-rig/SKILL.md), [motion library](skills/anymove-motion-library/SKILL.md) and [training](skills/anymove-physics-train/SKILL.md) skills. To install them in Claude Code, run `/plugin marketplace add mite51/AnyMimic` and `/plugin install anymimic@anymimic`.

## How it works

| Approved concept | Meshy model | Blender skeleton | Physics rig |
| --- | --- | --- | --- |
| ![Spineback concept](characters/spineback/source/supplied.png) | ![Textured Spineback mesh](docs/anymimic/pipeline-mesh.png) | ![Joint hierarchy](docs/anymimic/pipeline-skeleton.png) | ![Collision shapes](docs/anymimic/pipeline-colliders.png) |

1. **Approve the concept.** Use a neutral pose that shows the limbs and tail. Meshy turns the image into a textured mesh.
2. **Rig and animate.** Skin the mesh in Blender. Use AnyMove’s two-camera captures or animate the reference clips directly on the rig.
3. **Build the simulation.** Fit colliders and drives to the skeleton. Convert the clips into joint targets, velocities and foot contacts.
4. **Train and replay.** ProtoMotions rewards the controller for following the references. Isaac Lab integrates the forces. The measured body motion drives the rendered skin.

**Character archive** · [Meshy cave troll](characters/cave_troll_meshy/README.md) · [Classic Jabberwocky](characters/classic_jabberwocky/README.md) · [Spineback](characters/spineback/README.md)

## Mimic training

The original PPO study trained Spineback on four motions across three seeds, with and without falling spheres. All 24 final PPO policies passed all 64 undisturbed tracking trials. The approaches differed in how quickly they learned and how they handled contact.

| Controller | What we observed |
| --- | --- |
| AnyMimic residual | Corrects a prepared joint command. It reached the combined tracking and balance threshold by update 160 on every seed. |
| ProtoMotions Mimic | Learns joint commands directly. Its clean-trained jump grew from 0.003 m at 640 updates to 0.55 m at 1,280. |
| Mini-Brain v5 | The default for new characters. With clean training and live load estimates, it had the lowest mean tracking error, 0.074 m. |
| SuperMimic · experimental | The full-size Spineback port trained for 41.2 minutes. It finished upright in 54/64 trials and passed 0/64 tracking trials; walking reached 0.98 m/s. |

Switching on local load estimates reduced paw slip in all six same-checkpoint tests under impact. Touchdown timing worsened, and upright finishes varied by seed. [Full Mimic report](docs/full-mimic-report.md)

The [SuperMimic setup](characters/spineback/supermimic_adapter/README.md) reuses Spineback’s rig and motions with the official world-model learner. Its time-budget extension is separate from the 24-run PPO study.

## SuperMimic experiment

We trained the [SuperMimic](https://github.com/HybridRobotics/supermimic) Spineback port for **41.2 minutes on the RTX 5090**, saving fixed checkpoints at 5.18, 5.77, 36.9 and 41.2 minutes. The full-size actor and world model started fresh. The final model collected **4,822,016 real transitions**. Balance and walking improved, while the run, stalk and jump still missed their references.

https://github.com/user-attachments/assets/ca9cd8bf-d3db-4258-a76c-ff1ed0b8c007

**[Watch the 22-second comparison](https://github.com/user-attachments/assets/ca9cd8bf-d3db-4258-a76c-ff1ed0b8c007)** · [5.18 min](https://github.com/user-attachments/assets/517906c1-ad4f-42c9-a0d8-a418e567eacc) · [5.77 min](https://github.com/user-attachments/assets/7d348bde-6727-483e-9d3a-f90921c688b6) · [36.9 min](https://github.com/user-attachments/assets/f649f3d4-49cd-4c65-93fa-44ff193ad000) · [41.2 min](https://github.com/user-attachments/assets/c1f13935-323d-4d79-a443-f7c10dc33d98)

The collision-rig replay shows AnyMimic residual at upper left, ProtoMotions Mimic at upper right, Mini-Brain v5 at lower left and SuperMimic at lower right. The reference is centered at half the width and height of a controller panel, in its own column so it covers no controller. It uses seed 0 and phase-zero trial 0, with each panel labeled by its actual training time. Cameras follow each pelvis; forward travel starts at zero for each panel.

| Clean training recipe | Training (min) | Training seeds | Tracking / 64 | Error (m) |
| --- | --- | --- | --- | --- |
| AnyMimic residual | 36.85 | 3 | 64.0 | 0.089 |
| ProtoMotions Mimic | 36.90 | 3 | 64.0 | 0.092 |
| SuperMimic port | 36.90 | 1 | 0 | 3.431 |
| Mini-Brain v5 · live loads | 41.17 | 3 | 64.0 | 0.074 |
| SuperMimic port | 41.20 | 1 | 0 | 3.185 |

Baseline rows average three training seeds; SuperMimic is one seed. Error averages the four action medians of per-trial world-space link error. A pass requires every link to remain within 0.5 m throughout the motion. The time budgets are comparable, with different simulators, rewards, sampling and actuation. These are results for the current Spineback port.

**Replay the included final model.** From `characters/spineback`, install the isolated runtime and score the packaged actor and world model. Converted reference clips are included, so this route does not require Isaac Lab or ProtoMotions.

```bash
./run supermimic setup
./run supermimic score --run pretrained/supermimic-clean \
  --checkpoint pretrained/supermimic-clean --horizon study \
  --output ../../runs/supermimic/replay
```

[Training-time graph including SuperMimic](docs/anymimic/study-curves.png) · [Chart data](docs/anymimic/study-curves.json)

Use `./run supermimic timed` for a fresh run through all four budgets. [Full time-budget findings and learning curves](docs/full-mimic-report.md#supermimic-at-the-same-training-time) · [Setup and training guide](characters/spineback/supermimic_adapter/README.md) · [Measurements, per-trial scores and checkpoint hashes](characters/spineback/reports/supermimic/time-budget.json) · [Fixed protocol](characters/spineback/supermimic_adapter/time-budget-protocol.json) · [Portable replay check](characters/spineback/reports/supermimic/portable-check.json)

## Credits

[Patch’s AnyMove](https://github.com/Patch-gg/anymove#credits) builds on @CanItCode’s two-camera method and @Graalitoo’s LoRA technique, using DINOv2 and MiniMax H3 on fal. AnyMimic development used Astra6.2, [Meshy.ai](https://www.meshy.ai/) for the creature meshes, Blender for rigging and rendering, and ProtoMotions, Isaac Lab and PhysX for simulation. The experimental SuperMimic route uses HybridRobotics’ SuperMimic and mjlab with MuJoCo-Warp. [Original AnyMove guide and asset licence notes](ANYMOVE.md#licence) · [Code licence](LICENSE)
