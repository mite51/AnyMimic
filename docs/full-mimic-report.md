# Full Mimic report

[Back to AnyMimic](../README.md)

The main comparison tables cover the 24 Spineback training runs. A separate [SuperMimic time-budget study](#supermimic-at-the-same-training-time) adds a full-size controller trained for up to 41.2 minutes; the original installation pilot is retained below it. Videos, per-seed measurements and the trained v5 inference example are included in the repository. References to the offline archive describe the separate full training package.

## Character archive

The AnyMimic workflow now requires an approved concept before Meshy generation. The rigging concept specifies a neutral stance for the actual morphology, a forward gaze, separated appendages and a straight tail where appropriate. Blender supplies the skeleton and skin. The portable character folder carries the mesh-derived inertials, collision geometry, torque-limited drives, native motion library, experiment, checkpoint and replay tools.

### Cave troll

[![Cave troll concept](../characters/cave_troll_meshy/source/reference.png)](../characters/cave_troll_meshy/source/reference.png)

Selected concept

https://github.com/user-attachments/assets/8eea5052-dfae-43f8-99eb-459201e577ec

Measured physics rollout · [Open video](https://github.com/user-attachments/assets/8eea5052-dfae-43f8-99eb-459201e577ec)

A Nano Banana concept became the Meshy troll. AnyMove captured two-view takes and trained a 27-landmark pose reader on 2,113 training samples with 89 validation samples. After 20 epochs the mean validation errors were 3.68 front-view pixels and 5.65 side-view pixels. The authored walk, run, stand and display became native motions. The physics pilot used the walk. Its one-update checkpoint reloaded after a directory move with the original path absent. The 4,271 kg rig has 22 bodies and 63 driven hinges. The selected update-100 controller took 3.13 PPO minutes and walked 26.14 m in 15.83 s on average, passing 10/10 trials. At update 280 it still passed 10/10, with slightly higher stance slip. Reference-only PD and disabled-drive controls both fell in the paired test.

[Meshy source GLB](anymimic/troll-mesh.glb) · [Authored walk and angry run](https://github.com/user-attachments/assets/f900cceb-32d5-4028-aae8-ed67d0ee0eec) · Offline archive: Trained pose reader · [Captured take scores](anymimic/troll-takes.csv) · [Meshy job](anymimic/troll-mesh-task.json) · [Walk capture source](https://github.com/user-attachments/assets/05c8b5ad-3da6-4a47-99b3-12a9f3a6d332) · [Run capture source](https://github.com/user-attachments/assets/cba7634b-dc6a-429a-9e86-b6eb40c6c7b7) · [Display capture source](https://github.com/user-attachments/assets/ba377519-c4b9-40bb-9e28-7e93d4c0a76e) · [Pose-reader training samples](anymimic/troll-reader-samples.jpg) · [Contact and reference overlay](https://github.com/user-attachments/assets/da1e2b90-e38d-4a97-ad4e-2c3cb6ebb546) · [Physics collider reel](https://github.com/user-attachments/assets/e12fa073-99c8-4b63-ba83-fb822653682a) · [Physics GLB](../characters/cave_troll_meshy/reports/troll_walk.glb) · [Relocation proof](../characters/cave_troll_meshy/reports/portability.json) · [Scored trials](../characters/cave_troll_meshy/reports/check100.json) · Offline archive: Full rig and checkpoint

### Classic Jabberwocky

[![Classic Jabberwocky concept](../characters/classic_jabberwocky/source/classic-neutral-02.png)](../characters/classic_jabberwocky/source/classic-neutral-02.png)

Selected concept

https://github.com/user-attachments/assets/f7fe6296-21e9-4d08-bfba-456038618391

Measured physics rollout · [Open video](https://github.com/user-attachments/assets/f7fe6296-21e9-4d08-bfba-456038618391)

The neutral-pose review moved the design from a dinosaur-like silhouette toward the supplied classic illustration. The approved GPT Image concept went through Meshy, then skinning. Its 2,949 kg physics rig has 36 bodies and 105 hinges. Across 16 starts per action the 180-update policy walked 9.64 m in 12.97 s, turned its head through 130°, whipped its tail through 112°, and cleared the ground with both feet by 1.79 m in the median jump. All jumps landed upright. Tail and wing tracking exceeded 1 m during the whip and jump. PPO took 8.66 minutes for 5,898,240 transitions.

[Supplied illustration](../assets/jabberwocky/concepts/classic-reference.png) · [Meshy job](../characters/classic_jabberwocky/source/mesh-task.json) · [Meshy source GLB](../characters/classic_jabberwocky/source/meshy.glb) · [Authored four-action GLB](../characters/classic_jabberwocky/exports/jabberwocky.glb) · [Authored motion reel](https://github.com/user-attachments/assets/8a22d203-b091-4433-a867-ae4e2e55a443) · [Physics collider reel](https://github.com/user-attachments/assets/12aec619-5d62-4260-98bd-fa1544b841cd) · [Physics GLB](../characters/classic_jabberwocky/exports/jabberwocky-physics.glb) · [Action measurements](../characters/classic_jabberwocky/reports/measured.json) · Offline archive: Full rig and checkpoint

### Spineback

[![Spineback concept](../characters/spineback/source/supplied.png)](../characters/spineback/source/supplied.png)

Selected concept

https://github.com/user-attachments/assets/a9887886-4b84-40f8-901c-dde298e65bc1

Measured physics rollout · [Open video](https://github.com/user-attachments/assets/a9887886-4b84-40f8-901c-dde298e65bc1)

The supplied concept became a four-metre Meshy quadruped. Its 27-body rig weighs 1,304 kg and has 78 torque-limited hinges. The original residual controller took 6.04 PPO minutes. All 64 unperturbed starts finished upright. Median speeds were 1.34 m/s walking, 3.61 running and 0.68 stalking. The stalk carried its pelvis about 25 cm lower than the walk. The median jump cleared all four paws by 0.55 m. The 500 kg drops hit 11/11 times and all four actions finished upright. At 1,250 kg, all 11 again hit, but only stalk and jump finished upright. Each heavy sphere is about 96% of the character’s mass.

[Meshy job](../characters/spineback/source/mesh-task.json) · [Meshy source GLB](../characters/spineback/source/model.glb) · [Authored four-action GLB](../characters/spineback/exports/spineback-authored.glb) · [Authored motion reel](https://github.com/user-attachments/assets/cfc11517-2c45-4c36-9340-3851d6865661) · [Physics collider reel](https://github.com/user-attachments/assets/e871452b-168b-4959-8f71-080b821ae2c6) · [Original physics GLB](../characters/spineback/exports/spineback-physics.glb) · [500 kg drops](https://github.com/user-attachments/assets/8adc8c56-91af-417f-be1f-3d1c0cfa7113) · [Original 1,250 kg test](https://github.com/user-attachments/assets/9f5917cf-568d-417b-83f2-63ebb7fc1dcc) · [Original scores](../characters/spineback/reports/release/summary.json)

## Mimic training

### AnyMimic residual

**Body state + reference + last action → small PPO correction → next reference pose and calibrated drive offset → joint drives.** Three 256-unit ELU layers learn corrections around an authored motion. The feedforward support schedule and joint calibration supply a useful starting command. They also add character- and motion-specific work.

### ProtoMotions Mimic

**Body state + reference + last action → whole-body MLP → normalized joint targets → joint drives.** Its six-layer actor can coordinate any joint with any other through the shared body representation. It learns the motor command from experience without the AnyMimic feedforward schedule.

### Mini-Brain v5

**Whole-body MLP → adjusted pose target → frozen reflex shared by 26 joints → joint drives.** Each reflex sees its own angles, target motion, state of support and drive properties. A pretrained two-layer, 128-unit network and analytical corrections convert these inputs into a joint command. The eight local load channels describe gravitational torque (three axes), angular momentum (three axes), supported mass and effective inertia. ProtoMotions estimates them from link motion, geometry and mass. A sphere impact affects the estimate through the resulting motion. The main brain also sees whole-body load estimates and the reflex’s unadjusted command.

The comparison asks two questions. Which complete recipe reproduces the motions and recovers from disturbances within a given budget? Within v5, does feeding live local loads into the shared reflex improve performance when the main brain still receives the same whole-body load information?

## SuperMimic at the same training time

**At 41.2 minutes, the current Spineback port finished upright in 54/64 trials and passed 0/64 continuous tracking trials.** Walking improved to 0.98 m/s with 16/16 upright finishes. Run, stalk and jump still missed their references. The existing AnyMimic residual, ProtoMotions Mimic and Mini-Brain v5 recipes passed 64/64 at their final budgets.

https://github.com/user-attachments/assets/ca9cd8bf-d3db-4258-a76c-ff1ed0b8c007

[Open the controller comparison](https://github.com/user-attachments/assets/ca9cd8bf-d3db-4258-a76c-ff1ed0b8c007). The 22-second collision-rig reel shows seed 0, trial 0, across walk, run, stalk and jump at real time. Baseline panels use their existing 1,280-update checkpoints. The four controller panels surround a centered reference at half their width and height, without overlap. Labels show their actual per-run training times: 37.52 minutes for AnyMimic residual, 35.63 for Mimic, 41.33 for v5 and 41.20 for SuperMimic. Each camera follows its own pelvis; the forward-travel counters start at zero independently. Tables below use all 16 starts per motion.

### Fixed training budgets

A fresh full-size SuperMimic run on the RTX 5090 saved checkpoints at the original clean single-seed pilot times (5.18 and 5.77 minutes), then at the reported three-seed mean final times (36.9 minutes for Mimic and 41.2 for v5). Checkpoints were fixed before evaluation, with no selection by score. The final synchronized training time was 2,472.11 seconds, 0.11 seconds above the requested budget.

| SuperMimic training (min) | Real transitions | Tracking pass | Finished upright | Error (m) |
| --- | --- | --- | --- | --- |
| 5.18 | 604,160 | 0/64 | 7/64 | 4.325 |
| 5.77 | 674,816 | 0/64 | 10/64 | 4.499 |
| 36.90 | 4,340,736 | 0/64 | 54/64 | 3.431 |
| 41.20 | 4,822,016 | 0/64 | 54/64 | 3.185 |

Error here matches the original study's aggregation: the median per-trial mean world-space link error for each action, averaged equally over the four actions. A tracking pass requires every link to remain within 0.5 m throughout. Upright means final pelvis height above 0.85 m and tilt below 60°. Upright finishes can include substantial path and pose errors.

| Recipe at its reported final budget | Training (min) | Training seeds | Tracking / 64 | Error (m) |
| --- | --- | --- | --- | --- |
| AnyMimic residual · clean | 36.85 | 3 | 64.0 | 0.089 |
| ProtoMotions Mimic · clean | 36.90 | 3 | 64.0 | 0.092 |
| SuperMimic · clean port | 36.90 | 1 | 0 | 3.431 |
| Mini-Brain v5 · live loads · clean | 41.17 | 3 | 64.0 | 0.074 |
| SuperMimic · clean port | 41.20 | 1 | 0 | 3.185 |

The baseline rows average three independently trained seeds; SuperMimic is one training seed. This extension compares elapsed training budgets for complete recipes. It is separate from the original 24-run study.

### What the final SuperMimic policy does

| Action | Upright | Tracking pass | Error (m) | Speed (m/s) | All-paw clearance (m) |
| --- | --- | --- | --- | --- | --- |
| Walk | 16/16 | 0/16 | 1.455 | 0.98 | 0.043 |
| Run | 10/16 | 0/16 | 8.473 | 0.40 | 0.287 |
| Stalk | 14/16 | 0/16 | 1.984 | 0.07 | 0.226 |
| Jump | 14/16 | 0/16 | 0.827 | — | 0.151 |

Speed is signed travel along the authored forward axis divided by rollout duration. Clearance is the median peak height of the lowest point on any paw collider. Large clearance can come from an uncontrolled launch; it does not establish a successful authored jump. All rollouts continue after a fall without resets.

Walking improved between 36.9 and 41.2 minutes: median speed rose from 0.83 to 0.98 m/s and error fell from 1.941 to 1.455 m. Overall upright finishes remained 54/64. At the final checkpoint, the run reached only 0.40 m/s and the stalk 0.07 m/s. The jump's all-paw clearance was 0.15 m. These are partial behaviors, with substantial tracking error remaining.

A separate replay loaded the packaged weights and bundled motion files, again passing 0/64 tracking trials. It finished upright in 55/64 rather than 54/64; one running trial changed outcome. Policy actions are deterministic, but this GPU simulation was not bit-for-bit repeatable. The tables retain the first full evaluation panel; the repeat is included in the measurements.

### Training recipe and limits

The actor and learned dynamics started fresh. Dynamics used three 2,048-unit hidden layers; the actor used the upstream 2,048/1,024/512/256 widths and 32-dimensional latent. Training used 1,024 environments, eight-step world-model and 32-step policy horizons, return-based reset sampling and replay ratio 16. World-model and policy batches were both 256. This is a different recipe from the small 128-unit, short-horizon installation pilot below, so changes relative to that pilot cannot be assigned solely to time.

Timing covers CUDA-synchronized collection and learner cycles, including learner warm-up and CUDA graph capture. Environment/model setup, checkpoint I/O and evaluation are excluded. PyTorch compilation was disabled. The final run collected 4,822,016 real transitions; each 1,280-update PPO baseline collected 41,943,040. SuperMimic also performs replay and imagined rollouts, so real transition counts do not describe all of its optimization work.

![Real episode duration and learned dynamics loss against elapsed SuperMimic training time](anymimic/supermimic-learning.png)

These are training signals, with the recent mean taken over the last 100 ended episodes. Episode duration also depends on the changing reset distribution and clip boundaries. They do not replace the full-rollout measurements.

The saved world model was also tested one step ahead under the actor's actual actions. Across the four motions, final root-position RMSE was 1.0–4.0 cm and joint-position RMSE was 0.020–0.038 radians. Long-horizon prediction accuracy remains untested. These checks do not identify the cause of the tracking failures.

The port preserves the 27-body rig, 78 joints, mass, inertia, calibrated gains/effort limits and 120/30 Hz physics/control rates. Simulator, rewards, randomization, sampling and action scaling differ from the PPO recipes. The builtin MuJoCo position actuators do not enforce the original drive velocity caps. Training logged 87 line-search iteration-limit warnings, retained in the full log. The result applies to this port and configuration; additional seeds, port validation and disturbance tests are needed for broader conclusions.

Evaluation used the original study's 201 walk, 175 run, 194 stalk and 90 jump control steps. Starts span the same first 0.4 seconds of gaits or 0.1 seconds of jump, rounded to the native 30 Hz grid; some starts repeat. Test friction, centers of mass and encoder offsets are nominal. This extension covers clean tracking; sphere-impact results for SuperMimic are not included.

### Watch and reproduce

Individual reference-versus-SuperMimic replays: [5.18 minutes](https://github.com/user-attachments/assets/517906c1-ad4f-42c9-a0d8-a418e567eacc) · [5.77 minutes](https://github.com/user-attachments/assets/7d348bde-6727-483e-9d3a-f90921c688b6) · [36.9 minutes](https://github.com/user-attachments/assets/f649f3d4-49cd-4c65-93fa-44ff193ad000) · [41.2 minutes](https://github.com/user-attachments/assets/c1f13935-323d-4d79-a443-f7c10dc33d98).

The final model includes converted reference clips, so a fresh SuperMimic replay does not require Isaac Lab or a ProtoMotions installation. From `characters/spineback`, with `uv` installed:

```bash
./run supermimic setup
./run supermimic score --run pretrained/supermimic-clean \
  --checkpoint pretrained/supermimic-clean --horizon study \
  --output ../../runs/supermimic/replay
```

Run `./run supermimic timed` for a fresh experiment with all four fixed budgets. The packaged actor and world model are inference weights; optimizer/replay resume is not implemented.

[Full measurements and checkpoint hashes](../characters/spineback/reports/supermimic/time-budget.json) · [Portable replay check](../characters/spineback/reports/supermimic/portable-check.json) · [Training metrics](../characters/spineback/reports/supermimic/time-budget-metrics.jsonl) · [Full training log](../characters/spineback/reports/supermimic/time-budget-training.txt) · [Fixed protocol](../characters/spineback/supermimic_adapter/time-budget-protocol.json) · [Setup guide](../characters/spineback/supermimic_adapter/README.md) · [Trained actor](../characters/spineback/pretrained/supermimic-clean/actor.pt) · [World model](../characters/spineback/pretrained/supermimic-clean/world_model.pt) · [Inference config](../characters/spineback/pretrained/supermimic-clean/run.json)

## SuperMimic controller pilot

[Watch the reference-versus-pilot replay](https://github.com/user-attachments/assets/faeec030-4472-4739-8d09-4b40dec3ccfe). The 22-second collision-rig reel shows phase-zero trial 0 for walk, run, stalk and jump at real time. Reference is left and measured physics is right; each camera follows its own pelvis. This is one of the 16 scored starts per motion.

**The integration trains and reloads, but the small pilot did not learn usable motion.** On December 6, 2026, we added the [official SuperMimic learner](https://github.com/HybridRobotics/supermimic) as a separate Spineback controller. Its actor learns through a differentiable world model in MuJoCo-Warp/mjlab. This is a separate training route from the Isaac Lab PPO recipes above.

The adapter reuses all four native clips, the 27-body, 78-hinge rig, mass distribution, inertias and calibrated drive gains/effort limits. Physics runs at 120 Hz and control at 30 Hz. All 712 exported frames passed both the original MuJoCo position check (maximum discrepancy 0.0037 mm) and the official differentiable kinematics check (0.0018 mm). Every actuator's stiffness, damping, effort limit and armature matched the calibration.

The 12-step installation test updated actor and dynamics weights and reloaded the saved actor. The longer pilot used seed 0, 64 environments, 640 collected control steps and **40,960 transitions**, with two 128-unit hidden layers in the actor and dynamics, a two-step world-model horizon and a four-step policy horizon. Training plus checkpoint verification took 67.9 seconds on the RTX 5090, excluding environment setup. Both networks changed weights, all parameters remained finite, and the saved weights reloaded. PyTorch compilation was disabled after the compiled startup proved too slow for the initial check.

| Action | Finished upright | Continuous tracking pass | Mean link error (m) |
| --- | --- | --- | --- |
| Walk | 6/16 | 0/16 | 4.386 |
| Run | 1/16 | 0/16 | 8.560 |
| Stalk | 6/16 | 0/16 | 2.387 |
| Jump | 4/16 | 0/16 | 1.576 |

These are complete replays of the saved actor with deterministic actions, evaluation seed 0 and nominal rig properties, without fall resets. The 16 starts per motion span the first 0.4 seconds of each gait or 0.1 seconds of jump, rounded to the 30 Hz reference grid; some starts repeat. Each trial stops before the motion loader's clip-boundary reset. Upright means final pelvis height above 0.85 m and tilt below 60°. A tracking pass requires every link to remain within 0.5 m throughout. Error is the mean world-space link distance across frames and starts. Upright finishes alone do not establish successful locomotion.

**This is a feasibility result, not a controller ranking.** The earlier 160-update PPO pilot used 128 times as many transitions. SuperMimic also uses a different simulator, upstream action scaling, frame-uniform sampling rather than the PPO clip weights, domain randomization and different rewards. Its builtin position actuators do not enforce the original drive velocity caps. No sphere-impact trial or convergence claim is included. The time-budget extension above follows this pilot with longer training; additional seeds and simulator/recipe validation remain open.

From `characters/spineback`, use `./run supermimic setup`, `./run supermimic export` and `./run supermimic check`. The included pilot can be replayed with:

```bash
./run supermimic score --run pretrained/supermimic-pilot \
  --checkpoint pretrained/supermimic-pilot \
  --output ../../runs/supermimic/portable-score
```

[Setup and training commands](../characters/spineback/supermimic_adapter/README.md) · [Pinned runtime](../characters/spineback/supermimic_adapter/runtime.lock) · [Validation, training and replay measurements](../characters/spineback/reports/supermimic/pilot.json) · [Training log](../characters/spineback/reports/supermimic/training.txt) · [Pilot inference weights and configuration](../characters/spineback/pretrained/supermimic-pilot/)

## Long-budget training study

At 1,280 updates, v5 · live loads · clean had the lowest average clean tracking error (0.074 m). v5 · masked loads · drops had the most upright finishes under held-out drops (62.7/64 averaged over the three training seeds).

### What the longer training changed

**ProtoMotions Mimic learned the jump late.** At 640 updates, all three clean-trained seeds passed the other three clips and stayed grounded during the jump. By 1,280, they passed all four. Mean jump clearance rose from 0.003 to 0.552 m and airborne time from zero to 0.51 s. The drop-trained version reached 0.495 m and 0.49 s. All eight training conditions eventually passed all 64 clean tracking trials on every seed. Link error, foot placement and jump clearance still distinguished them.

![Matched jump frames showing paw collider clearance at 640 and 1,280 updates](anymimic/study-mimic-jump.jpg)

ProtoMotions Mimic, clean training, seed 0. Both frames use the same start and clip time at the higher-budget rollout’s pelvis apex. Clearance comes from all four collision boxes. The textured Meshy skin follows the measured physics transforms.

**AnyMimic residual needed the least Spineback training to produce usable motion.** Its residual policy passed the combined tracking-and-balance threshold by the first measured checkpoint, update 160, on all six runs. Its precomputed drive offsets already supplied much of the motion. ProtoMotions Mimic reached that threshold at 320–640 updates and v5 reached it at 320. Because the 48/64 tracking threshold allows one entire action to fail, it is a particularly generous measure of readiness for ProtoMotions Mimic. At the final budget, clean-trained v5 had lower mean link error than either the residual controller or ProtoMotions Mimic. The recipes differ in their prior character calibration and reflex pretraining as well as their PPO time.

**Live reflex loads helped paw contact more consistently than balance.** With drop training, enabling the local loads reduced stance slip under novel drops on all three seeds. The changes in upright finishes were 0, 0 and −3 per 64. With clean training the upright changes were −9, −4 and −5. Running accounted for 16 of those 18 lost upright finishes across the three seeds. The clean-trained live reflex also scored lower on reference touchdown timing on every seed. Holding the rig upright, keeping a supporting paw planted and reproducing the authored footfall sequence measure different aspects of coordination.

**The fixed-policy replay confirms a contact tradeoff.** Restoring live inputs to the same weights reduced paw slip in all six checkpoint comparisons. The clean-trained group went from 14.3 to 10.7 cm/s, and the drop-trained group from 14.3 to 11.5 cm/s. Touchdown timing F1 decreased in all six comparisons. Upright finishes moved in both directions within each group. Spineback’s shared reflex uses the local load estimates to change how its paws contact the ground. This experiment supports firmer stance under impact and gives no consistent evidence of better overall limb coordination or fall resistance.

All eight conditions ran for three seeds. The 320-to-640 gate triggered a matched extension to 1,280. Qualifying conditions were AnyMimic residual · clean, ProtoMotions Mimic · clean, ProtoMotions Mimic · drops, v5 · live loads · clean, v5 · masked loads · clean, v5 · masked loads · drops.

Each final checkpoint represents 41,943,040 environment transitions. Across the 24 training histories the matched endpoint represents 1,006,632,960 transitions, including the reused pilot experience.

### Quality and cost at 640 updates

| Training recipe            | Error (m) | Clean tracking / 64 | Fixed upright / 64 | Held-out upright / 64 (range) | Jump (m) | PPO min |
|----------------------------|-----------|---------------------|--------------------|-------------------------------|----------|---------|
| AnyMimic residual · clean  | 0.094     | 64.0                | 49.7               | 48.0 (45–53)                  | 0.61     | 20.4    |
| AnyMimic residual · drops  | 0.107     | 64.0                | 64.0               | 62.0 (60–63)                  | 0.57     | 29.7    |
| ProtoMotions Mimic · clean | 0.160     | 48.0                | 57.0               | 56.0 (53–61)                  | 0.00     | 20.4    |
| ProtoMotions Mimic · drops | 0.155     | 48.0                | 59.3               | 62.3 (59–64)                  | 0.04     | 24.6    |
| v5 · live loads · clean    | 0.084     | 64.0                | 57.0               | 53.3 (52–54)                  | 0.57     | 22.3    |
| v5 · live loads · drops    | 0.096     | 64.0                | 60.0               | 59.7 (59–60)                  | 0.58     | 26.5    |
| v5 · masked loads · clean  | 0.080     | 64.0                | 56.0               | 53.7 (53–54)                  | 0.64     | 23.7    |
| v5 · masked loads · drops  | 0.087     | 64.0                | 63.3               | 59.3 (58–61)                  | 0.56     | 28.8    |

### Quality and cost at 1,280 updates

| Training recipe            | Error (m) | Clean tracking / 64 | Fixed upright / 64 | Held-out upright / 64 (range) | Jump (m) | PPO min |
|----------------------------|-----------|---------------------|--------------------|-------------------------------|----------|---------|
| AnyMimic residual · clean  | 0.089     | 64.0                | 52.0               | 50.3 (49–52)                  | 0.66     | 36.9    |
| AnyMimic residual · drops  | 0.105     | 64.0                | 64.0               | 61.0 (58–64)                  | 0.57     | 49.1    |
| ProtoMotions Mimic · clean | 0.092     | 64.0                | 59.0               | 56.3 (55–58)                  | 0.55     | 36.9    |
| ProtoMotions Mimic · drops | 0.095     | 64.0                | 62.3               | 60.7 (56–63)                  | 0.49     | 44.3    |
| v5 · live loads · clean    | 0.074     | 64.0                | 57.0               | 53.7 (51–56)                  | 0.62     | 41.2    |
| v5 · live loads · drops    | 0.091     | 64.0                | 64.0               | 61.7 (59–63)                  | 0.53     | 48.6    |
| v5 · masked loads · clean  | 0.078     | 64.0                | 61.0               | 59.7 (58–61)                  | 0.58     | 42.2    |
| v5 · masked loads · drops  | 0.085     | 64.0                | 64.0               | 62.7 (62–63)                  | 0.61     | 50.8    |

Rows average three independent training seeds. Within a seed, clean error averages the four action medians of per-trial mean world-space link error. A clean tracking pass requires every link to stay within 0.5 m throughout. Upright requires pelvis height above 0.85 m and tilt below 60° at the common panel horizon. Upright finishes can include missed motion targets.

![Clean tracking error, fixed and held-out balance, and jump clearance against elapsed training time, including SuperMimic](anymimic/study-curves.png)

Solid lines use drop training; dashed lines use clean training. PPO points average three seeds; SuperMimic uses seed 0. Checkpoints share an elapsed-training-time axis, with logarithmic link error. SuperMimic has no drop-test measurements. Its early clearance includes uncontrolled launches, not successful tracked jumps. [Chart data](anymimic/study-curves.json).

### Do local loads help the shared reflex?

With **clean training**, switching the reflex from masked to live loads changed held-out upright finishes by **-9 / -4 / -5** per 64 for seeds 0, 1 and 2. After subtracting the same-seed difference on unperturbed controls at the same horizon, the changes were -9 / -4 / -5. Clean tracking error changed by -0.004 m. All three seeds favored masking on this disturbance measure.

Under novel drops, live loads changed gait touchdown timing F1 by -0.051 and stance slip by -1.8 cm/s, averaged across paired seeds. A higher F1 means the paws touched down closer to the authored footfall sequence. Lower slip means firmer contact. Either measure can also change when a trial ends in a fall.

With **drops training**, switching the reflex from masked to live loads changed held-out upright finishes by **+0 / +0 / -3** per 64 for seeds 0, 1 and 2. After subtracting the same-seed difference on unperturbed controls at the same horizon, the changes were +0 / +0 / -3. Clean tracking error changed by +0.007 m. The three seeds did not show a consistent directional advantage on this measure.

Under novel drops, live loads changed gait touchdown timing F1 by -0.010 and stance slip by -1.9 cm/s, averaged across paired seeds. A higher F1 means the paws touched down closer to the authored footfall sequence. Lower slip means firmer contact. Either measure can also change when a trial ends in a fall.

The intervention replaces the eight explicit joint-load channels with their frozen pretraining means during both training and inference. It preserves the other 38 reflex inputs, whole-body load observations, rewards and all pretrained weights. The result isolates access to these eight channels within this v5 recipe. All v5 variants share a joint controller, so this comparison cannot establish an independent benefit from weight sharing itself.

### What happens if the same trained policy loses the signal?

As a follow-up diagnostic, each live-trained v5 checkpoint was replayed twice with identical weights, starting phases, sphere release times and aim offsets. Masking the eight inputs only at inference measures immediate reliance on those signals. During the primary ablation each controller could adapt throughout training.

| Original training       | Measure                    | Live  | Masked at inference | Live minus masked, seeds 0–2 |
|-------------------------|----------------------------|-------|---------------------|------------------------------|
| v5 · live loads · clean | Clean error (m)            | 0.074 | 0.080               | -0.006 / -0.001 / -0.009     |
| v5 · live loads · clean | Held-out upright / 64      | 53.7  | 54.3                | -6.0 / +1.0 / +3.0           |
| v5 · live loads · clean | Held-out strike timing F1  | 0.451 | 0.500               | -0.060 / -0.052 / -0.036     |
| v5 · live loads · clean | Held-out stance slip (m/s) | 0.107 | 0.143               | -0.046 / -0.032 / -0.029     |
| v5 · live loads · drops | Clean error (m)            | 0.091 | 0.092               | -0.006 / +0.003 / -0.001     |
| v5 · live loads · drops | Held-out upright / 64      | 61.7  | 62.7                | -1.0 / +1.0 / -3.0           |
| v5 · live loads · drops | Held-out strike timing F1  | 0.564 | 0.601               | -0.080 / -0.004 / -0.027     |
| v5 · live loads · drops | Held-out stance slip (m/s) | 0.115 | 0.143               | -0.013 / -0.035 / -0.034     |

### Foot placement, recovery and training speed

| Training recipe            | Stance slip (cm/s) | Strike timing F1 | Stable again / eligible hits | Median recovery (s) | Steady update (s) | First quality checkpoint (PPO min), seeds 0–2 |
|----------------------------|--------------------|------------------|------------------------------|---------------------|-------------------|-----------------------------------------------|
| AnyMimic residual · clean  | 13.1               | 0.63             | 270/359                      | 0.13                | 1.81              | 160 (6.0), 160 (6.0), 160 (5.0)               |
| AnyMimic residual · drops  | 11.0               | 0.72             | 429/460                      | 0.13                | 2.24              | 160 (13.3), 160 (7.2), 160 (7.2)              |
| ProtoMotions Mimic · clean | 14.3               | 0.59             | 343/427                      | 0.17                | 1.85              | 320 (10.8), 320 (10.8), 320 (10.8)            |
| ProtoMotions Mimic · drops | 14.1               | 0.61             | 475/488                      | 0.07                | 2.21              | 640 (22.9), 320 (13.7), 640 (24.9)            |
| v5 · live loads · clean    | 6.1                | 0.62             | 334/416                      | 0.10                | 1.99              | 320 (11.9), 320 (11.8), 320 (11.8)            |
| v5 · live loads · drops    | 8.0                | 0.66             | 432/461                      | 0.03                | 2.40              | 320 (13.8), 320 (14.0), 320 (14.3)            |
| v5 · masked loads · clean  | 9.2                | 0.69             | 356/420                      | 0.13                | 2.00              | 320 (15.9), 320 (11.8), 320 (12.1)            |
| v5 · masked loads · drops  | 10.2               | 0.66             | 451/477                      | 0.07                | 2.47              | 320 (19.4), 320 (14.7), 320 (14.1)            |

Slip measures the horizontal speed of the lowest contacting material point on the paw. Strike timing matches reference touchdowns within two control frames. Recovery is measured for verified held-out impacts on a previously stable character. It requires six consecutive upright frames with mean root-relative pose error below 0.20 m and horizontal root velocity error below 0.65 m/s. Observation stops at the next release or clip end. Recovery times include zero when stable tracking continues. The quality threshold is 48/64 clean tracking passes plus 32/64 fixed-drop upright finishes. The first passing sampled checkpoint bounds the true crossing time. Steady update time averages the per-seed median for iterations 577–640 on the two fresh training seeds.

AnyMimic residual · clean had the shortest steady update time (1.81 s for 32,768 environment steps). The time-to-quality column shows whether that throughput translated into earlier accurate and stable motion.

### How the four motions look

[Watch the replay](https://github.com/user-attachments/assets/de93a65a-9df5-4d00-94bd-a3b71b5b431f)

Unperturbed tracking at update 1,280. Each row shows the same controller trained clean on the left and with drops on the right. The bottom two rows isolate live and masked loads in v5. Seed 0 and the first starting phase were selected before comparing performance. Orange contact labels mark measured airborne impulses near a character collider.

[Watch the replay](https://github.com/user-attachments/assets/528672bd-4cd5-452a-ad49-202a1666ee54)

Novel sphere timing and aim at update 1,280. Each row shows the same controller trained clean on the left and with drops on the right. The bottom two rows isolate live and masked loads in v5. Seed 0 and the first starting phase were selected before comparing performance. Orange contact labels mark measured airborne impulses near a character collider.

Compare the same starts and sphere releases halfway through training.

[640-update clean replay](https://github.com/user-attachments/assets/1275e52e-3dbe-4c05-b6e4-131e1616edbe) · [640-update held-out replay](https://github.com/user-attachments/assets/d054d61e-da4c-4eb0-a49d-5dc962e4a77f)

| Held-out upright / 16      | Walk | Run  | Stalk | Jump |
|----------------------------|------|------|-------|------|
| AnyMimic residual · clean  | 12.3 | 7.7  | 16.0  | 14.3 |
| AnyMimic residual · drops  | 16.0 | 15.7 | 16.0  | 13.3 |
| ProtoMotions Mimic · clean | 14.7 | 12.7 | 16.0  | 13.0 |
| ProtoMotions Mimic · drops | 16.0 | 15.7 | 16.0  | 13.0 |
| v5 · live loads · clean    | 15.3 | 10.3 | 16.0  | 12.0 |
| v5 · live loads · drops    | 16.0 | 14.7 | 16.0  | 15.0 |
| v5 · masked loads · clean  | 16.0 | 15.7 | 16.0  | 12.0 |
| v5 · masked loads · drops  | 16.0 | 15.3 | 16.0  | 15.3 |

### What changes when spheres are present during training?

**AnyMimic residual.** Adding drop training changed upright finishes on novel drops by +10.7 per 64. On unperturbed clips, tracking error changed by +0.016 m and jump clearance by -0.09 m. These differences average the three paired seeds.

**ProtoMotions Mimic.** Adding drop training changed upright finishes on novel drops by +4.3 per 64. On unperturbed clips, tracking error changed by +0.004 m and jump clearance by -0.06 m. These differences average the three paired seeds.

**v5 · live loads.** Adding drop training changed upright finishes on novel drops by +8.0 per 64. On unperturbed clips, tracking error changed by +0.017 m and jump clearance by -0.09 m. These differences average the three paired seeds.

Over the full authored clips, forward speeds are 1.34 m/s for walk, 3.61 m/s for run and 0.67 m/s for stalk. The authored jump reaches 0.709 m at the lowest corner of the four paw colliders. The simulated values below use the test windows and the same definition of clearance.

| Clean motion               | Walk (m/s) | Run (m/s) | Stalk (m/s) | Jump height (m) | Airborne (s) |
|----------------------------|------------|-----------|-------------|-----------------|--------------|
| AnyMimic residual · clean  | 1.35       | 3.61      | 0.68        | 0.66            | 0.52         |
| AnyMimic residual · drops  | 1.34       | 3.61      | 0.68        | 0.57            | 0.50         |
| ProtoMotions Mimic · clean | 1.35       | 3.62      | 0.68        | 0.55            | 0.51         |
| ProtoMotions Mimic · drops | 1.35       | 3.62      | 0.67        | 0.49            | 0.49         |
| v5 · live loads · clean    | 1.34       | 3.61      | 0.67        | 0.62            | 0.51         |
| v5 · live loads · drops    | 1.34       | 3.62      | 0.67        | 0.53            | 0.49         |
| v5 · masked loads · clean  | 1.35       | 3.61      | 0.68        | 0.58            | 0.50         |
| v5 · masked loads · drops  | 1.34       | 3.62      | 0.67        | 0.61            | 0.52         |

Leaders by lowest clean tracking error, including ties. 160 updates — AnyMimic residual · clean. 320 updates — AnyMimic residual · clean. 640 updates — v5 · masked loads · clean. 1,280 updates — v5 · live loads · clean.

Leaders by most upright finishes under novel drops, including ties. 160 updates — AnyMimic residual · drops. 320 updates — AnyMimic residual · drops. 640 updates — ProtoMotions Mimic · drops. 1,280 updates — v5 · masked loads · drops.

The AnyMimic controller includes per-motion feedforward support and three PPO minibatch passes. ProtoMotions Mimic uses one pass and learns direct joint targets. V5 reuses a pretrained per-joint network, adds a critic warm-up and uses different rewards. Differences between these complete approaches include their initialization, action law and optimization. PPO minutes sum logged active epoch durations and exclude the gap before a resumed checkpoint. The timer includes periodic evaluation inside training. Character authoring, reflex pretraining, separate checkpoint tests and rendering are outside it. Shared GPU evaluation or rendering can affect throughput.

Every condition used the same rig, four trained clips, 1,024 environments and 32 control frames per update. The two impact panels use the same 1,250 kg mass, 0.30 m radius and 1.75 m release height. The fixed schedule repeats the pilot. Held-out releases vary time by four or six frames and lateral offset by 0.18–0.32 m. The test covers novel disturbances on these four motions. Three seeds give a first view of training variation. The initial pilot and long study use different simulation batch layouts, so the paired study contrasts below each budget are the appropriate comparison.

[Per-seed measurements and checkpoint hashes](anymimic/long-study.json) · [Registered protocol](../characters/spineback/study/protocol.json) · [Extension decision by seed](../characters/spineback/reports/long-study/decision.json) · Offline archive: Long-study checkpoints, raw trials and replay code

For local replay, extract the Spineback comparison bundle and the long-study bundle into the same directory. In the resulting `spineback` folder, `study/evaluate study-v5-drops-s0 640` replays the 640-update v5 drop-trained policy using the pinned runtime. Append `mask-reflex` to replay that same checkpoint with its eight reflex load channels masked. Set `PROTO_PYTHON` and `PROTOMOTIONS_ROOT` to your local paths. The evaluator reuses existing trial files. Move the corresponding epoch folder inside `reports/long-study` aside to record a fresh trajectory.

To repeat training, start from a clean copy of the comparison bundle plus the study code, keeping the five original pilot checkpoints. Run `study/launch study/train.py 640`, then `study/launch study/finish.py` from the Spineback folder. The second command scores the milestones and applies the recorded extension rule. Rebuilding the full three-character report also uses the AnyMove workspace and its media assets.

Seed zero resumed the five available pilot training states. The two matched v5 masked-load controls also restarted at update 160. The new AnyMimic drop-training run and both additional seeds started from scratch. Every checkpoint records 32,768 environment steps per training iteration. ProtoMotions can skip an actor update after its internal evaluation.

## Earlier single-seed pilot at 160 updates

## Spineback under impact

Training with falling spheres improved Mini-Brain v5 from 14 to 39 upright finishes in 64 phase-varied impact trials. ProtoMotions Mimic stayed at 16 of 64 with either training condition. The original AnyMimic residual controller finished upright in 46 of 64 and reproduced the four unperturbed motions most closely.

[Watch the replay](https://github.com/user-attachments/assets/68a81994-d6a9-49ae-985d-49a382ffe8c6)

The same test runs in each panel. Rows select the policy and columns select its training condition. Cyan outlines follow the rigid links, amber outlines mark paw colliders. Dark banded spheres are dynamic rigid bodies. Playback follows simulated time.

| Training recipe                   | Upright / 4 | Hits  | Walk | Run  | Stalk | Jump |
|-----------------------------------|-------------|-------|------|------|-------|------|
| ProtoMotions Mimic · clean        | 1           | 8/11  | 118° | 87°  | 102°  | 10°  |
| v5 · clean                        | 1           | 9/11  | 92°  | 42°  | 146°  | 111° |
| ProtoMotions Mimic · drop-trained | 1           | 9/11  | 99°  | 120° | 110°  | 39°  |
| v5 · drop-trained                 | 2           | 10/11 | 122° | 149° | 15°   | 17°  |
| AnyMimic residual                 | 2           | 11/11 | 116° | 124° | 2°    | 3°   |

Angles are final pelvis tilt from vertical. A finish counts as upright when pelvis height exceeds 0.85 m and tilt is below 60°. A motion can finish upright after losing its gait. Hit counts require an isolated airborne velocity change near a character collider, before ground contact.

On the exact earlier drop schedule, clean-trained v5 kept its feet through the run, ending at 42° tilt. After drop training it finished upright on the stalk and jump, but tipped over during the walk and run. Both versions of Mimic ended upright only on the jump. Their unperturbed jump barely left the floor, so that result says more about support under load than about executing the authored action.

### Does the starting phase change the outcome?

For each checkpoint, 16 phases per motion ran with the same drop schedule alongside 16 phase-matched no-drop controls. The cells show how many finished upright at the same horizon, first without spheres and then with spheres. This shorter panel measures the effect of adding drops while holding clip duration fixed.

| Training recipe                   | Walk    | Run    | Stalk   | Jump    | Verified hits |
|-----------------------------------|---------|--------|---------|---------|---------------|
| ProtoMotions Mimic · clean        | 3 → 0   | 16 → 0 | 1 → 0   | 16 → 16 | 143/176       |
| v5 · clean                        | 16 → 9  | 16 → 3 | 16 → 2  | 16 → 0  | 145/176       |
| ProtoMotions Mimic · drop-trained | 0 → 0   | 12 → 0 | 8 → 0   | 16 → 16 | 150/176       |
| v5 · drop-trained                 | 16 → 10 | 16 → 5 | 16 → 8  | 16 → 16 | 159/176       |
| AnyMimic residual                 | 16 → 13 | 16 → 1 | 16 → 16 | 16 → 16 | 162/176       |

V5’s largest gain was the jump, from 0/16 upright after impact to 16/16. The stalk improved from 2/16 to 8/16. Its median increase in world-space link error from adding spheres shrank from 0.78 m to 0.24 m on the stalk. The trained v5 faced 159 verified hits across the panel, versus 145 for clean-trained v5, so its overall advantage coincided with more verified contacts. In the run, drop-trained v5 finished upright most often of the five controllers, but that still meant only 5/16. Adding spheres increased its median paired tracking error by 2.61 m.

The original AnyMimic controller retained 13/16 walks, 16/16 stalks and 16/16 jumps under impact, while retaining only 1/16 runs. Its single phase-zero walk ended tipped over. The 13 upright walks in the phase panel illustrate how misleading a single replay can be. Mimic lost every perturbed gait trial in both training conditions. Several of its matched no-drop gait trials also fell. Across the panel, the largest paired difference in first-frame link position after removing horizontal spawn offsets was below 5 mm.

### How well did the unperturbed motions track?

[Watch the replay](https://github.com/user-attachments/assets/1246d41c-a17e-427a-9944-3f37ca0683d8)

Each panel uses the first phase-zero trial. The table uses all 16 starts per action. Gait speed is signed distance along the authored forward axis divided by clip duration.

| Training recipe                   | Action | Upright | Tracking pass | Error (m) | Speed (m/s) | Clearance (m) |
|-----------------------------------|--------|---------|---------------|-----------|-------------|---------------|
| ProtoMotions Mimic · clean        | walk   | 0/16    | 0/16          | 4.066     | 0.12        | —             |
| ProtoMotions Mimic · clean        | run    | 16/16   | 0/16          | 0.509     | 3.71        | —             |
| ProtoMotions Mimic · clean        | stalk  | 0/16    | 0/16          | 2.074     | 0.04        | —             |
| ProtoMotions Mimic · clean        | jump   | 16/16   | 0/16          | 0.501     | —           | 0.00          |
| v5 · clean                        | walk   | 16/16   | 0/16          | 0.215     | 1.39        | —             |
| v5 · clean                        | run    | 16/16   | 16/16         | 0.133     | 3.63        | —             |
| v5 · clean                        | stalk  | 16/16   | 16/16         | 0.197     | 0.71        | —             |
| v5 · clean                        | jump   | 16/16   | 0/16          | 0.359     | —           | 0.19          |
| ProtoMotions Mimic · drop-trained | walk   | 0/16    | 0/16          | 3.330     | 0.31        | —             |
| ProtoMotions Mimic · drop-trained | run    | 10/16   | 0/16          | 0.458     | 3.62        | —             |
| ProtoMotions Mimic · drop-trained | stalk  | 3/16    | 0/16          | 1.510     | 0.19        | —             |
| ProtoMotions Mimic · drop-trained | jump   | 16/16   | 0/16          | 0.479     | —           | 0.00          |
| v5 · drop-trained                 | walk   | 16/16   | 0/16          | 0.246     | 1.37        | —             |
| v5 · drop-trained                 | run    | 16/16   | 3/16          | 0.213     | 3.66        | —             |
| v5 · drop-trained                 | stalk  | 16/16   | 16/16         | 0.114     | 0.66        | —             |
| v5 · drop-trained                 | jump   | 16/16   | 0/16          | 0.386     | —           | 0.22          |
| AnyMimic residual                 | walk   | 16/16   | 16/16         | 0.086     | 1.34        | —             |
| AnyMimic residual                 | run    | 16/16   | 16/16         | 0.088     | 3.61        | —             |
| AnyMimic residual                 | stalk  | 16/16   | 16/16         | 0.105     | 0.68        | —             |
| AnyMimic residual                 | jump   | 16/16   | 16/16         | 0.098     | —           | 0.55          |

Errors are median trial means over all links and frames, in world space. Jump clearance is the peak height of the lowest point on any paw collider. Each tracking pass requires every link to stay within 0.5 m of its reference for the whole clip. The same offline thresholds also apply to the original AnyMimic controller.

Both v5 versions finished upright on all four nominal motions across all 16 starts. Drop training improved median stalk error from 0.20 m to 0.11 m and increased jump clearance from 0.19 m to 0.22 m. Run error rose from 0.13 m to 0.21 m, and clean runs passing the 0.5 m tolerance fell from 16/16 to 3/16. On the unperturbed jump, all four paws regained contact near the end in 16/16 clean-trained v5 starts and 10/16 drop-trained starts. The original controller reached 0.55 m, landed on four paws in 16/16, and passed the common tracking test in all 64 trials. ProtoMotions Mimic reached about 4 mm of median jump clearance with zero measured flight time under either training condition.

## What changed during training?

| Training recipe                   | PPO minutes | Episode steps¹ | Step reward¹ | Balls released | Airborne impulses |
|-----------------------------------|-------------|----------------|--------------|----------------|-------------------|
| ProtoMotions Mimic · clean        | 5.18        | 3.9 → 18.1     | 0.22 → 0.30  | 0              | 0                 |
| v5 · clean                        | 5.77        | 10.5 → 31.5    | 0.54 → 0.52  | 0              | 0                 |
| ProtoMotions Mimic · drop-trained | 6.10        | 3.9 → 15.4     | 0.22 → 0.32  | 418,146        | 141,001           |
| v5 · drop-trained                 | 7.34        | 10.3 → 25.0    | 0.54 → 0.53  | 177,526        | 129,002           |

¹ Means over the first ten and last ten logged updates. Reward definitions differ between the two recipes.

![Training episode length and tracking-termination rate against PPO update for all four runs](anymimic/learning.png)

Five-update rolling means from recorded TensorBoard scalars. The episode-length signal includes episodes ending at a clip boundary. Termination rate is the fraction of sampled environments crossing the training tracking threshold per step.

All four runs lengthened their episodes over the budget. For clean-trained v5 the mean episode grew from 10.5 to 31.5 control steps, versus 3.9 to 18.1 for ProtoMotions Mimic. Under drop training the final ten-update means were 25.0 and 15.4 steps respectively. V5 used 1,248 actor optimizer steps and 1,280 critic steps because its first four iterations warmed up the critic. Mimic used 1,280 of each. All 25 frozen reflex tensors in both final v5 checkpoints matched the adapted source copy.

Mimic reset frequently enough to release 418,146 balls under the shared rule, with 141,001 detected airborne impulses (34%). V5 released 177,526 and recorded 129,002 impulses (73%). A release can be reset in mid-air or miss the torso. The training counts measure exposure under these reset dynamics. With the final policy frozen, v5’s phase-panel results show that some of that training transferred to a fixed-height, fixed-time release schedule. The evidence for ProtoMotions Mimic is weaker, as its baseline gait failures leave less room to distinguish impact recovery from basic tracking.

ProtoMotions Mimic uses six 1,024-unit ReLU layers in the actor and four in the critic. The policy observes body state, target poses and previous actions. The v5 main brain uses the same trunk widths, joint-load inputs and the shared reflex command. Its frozen 46-feature joint network supplies a pose-conditioned command at each of the 26 joints. The quadruped adapter retains all pretrained tensors and normalization statistics, replaces the humanoid joint-count metadata, and supplies the actual 27-body mass distribution, centers of mass, joint gains and effort limits. The main brain and critic start fresh.

Both use Adam and the native preset for each controller. V5 also uses support-blended inward and outward loads, an additional joint-angle reward, an additive pelvis-relative position reward, a four-epoch critic warm-up and a horizon curriculum. As a result, the comparison estimates the effect of choosing a complete training recipe. A difference in performance cannot be assigned solely to network topology.

## What each controller experienced

Each new run used seed 0, 1,024 parallel environments, 32 control steps per rollout, 160 PPO iterations, 4,096 samples per minibatch and the same four native clips totaling 23.60 seconds. Each saw 5,242,880 transitions. The library sampling weights were 1.0 each for walk and stalk and 1.8 each for run and jump. All runs used a free pelvis, gravity, torque-capped joints, 30 Hz control and 120 Hz PhysX. Robot self-collision was disabled. External ball and ground collisions used the rig bodies and paw boxes. The older AnyMimic residual controller uses three 256-unit ELU layers, residual PD targets, inverse-dynamics feedforward and three minibatch passes. The new recipes use one pass and a tighter 0.5 m training tolerance. Training minutes cover the learner loop on the RTX 5090. Setup and rendering are excluded. The first portion of the v5 drop-training timer overlapped a retry of the Mimic inference job on the same GPU, so wall-time differences are approximate.

Drop-trained controllers started independently with the same seed as their clean-trained counterpart. At episode start and every 47 control steps, each environment had a 60% chance of releasing a 0.30 m radius sphere from rest. Its center started 0.85–1.75 m above a position between spine and chest, with velocity-dependent lead and up to 0.15 m lateral jitter. Each environment reused one ball and cleared it at reset. The observations used for policy decisions contained no ball position or velocity. The training impulse counter detects at most one near-torso, above-floor departure from free fall per release. Early tracking failures reset the ball along with the character. Consequently, the policies can experience different numbers of releases and airborne impulses on the same sampling rule.

At test time, all four checkpoints used deterministic mean actions. Unperturbed tracking used 16 fixed starting phases, spread over the first 0.40 s of each gait or 0.10 s of the jump. In the impact test, each motion started at phase zero. The test spawned three separate 1,250 kg balls at frames 12, 59 and 106 of each gait, and two at frames 19 and 55 of the jump. Release height was 1.75 m above the live target. Aiming followed the character, so a controller that drifted or fell could receive a different impulse despite the matched schedule. All scored rollouts continued to clip end after a fall.

There is one training seed per condition. The original fixed-sequence replay is supplemented by the 16-phase impact panel with matched controls. The 16 unperturbed starts reuse each trained motion. These results measure this rig, budget and test schedule. Run-to-run uncertainty, response to unseen motions and performance at convergence remain open.

## Replay and source files

The comparison bundle contains the Spineback source assets, four reference motions, original and new policies, resolved configs, training event logs, measured trajectories, scoring code and the frozen v5 weights. Extract it and start in its `spineback` directory. The runtime lock identifies ProtoMotions and Isaac Lab. The included external-robot patch supports the portable character definition.

    comparison/job score v5-clean
    comparison/job impacts v5-drops
    comparison/job train default-clean

Training commands resume existing checkpoints. For a fresh experiment, move the corresponding result directory aside or use `./run train` with a fresh experiment name and the relevant experiment path.

[All comparison measurements](../characters/spineback/reports/comparison/measurements.json) · [Runtime versions](../characters/spineback/runtime.lock) · [Long-study design and extension rule](../characters/spineback/study/protocol.json) · [Native motion index](../characters/spineback/motions/library.yaml) · [Collision and inertial model](../characters/spineback/assets/spineback.xml) · [Joint drives](../characters/spineback/assets/drives.json) · Offline archive: Spineback bundle with all five controllers · [AnyMove rig skill](../skills/anymove-rig/SKILL.md) · [AnyMimic physics-rig skill](../skills/anymove-physics-rig/SKILL.md) · [AnyMimic motion-library skill](../skills/anymove-motion-library/SKILL.md) · [AnyMimic physics-train skill](../skills/anymove-physics-train/SKILL.md)
