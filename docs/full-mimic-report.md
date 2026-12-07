# Full Mimic report

[Back to AnyMimic](../README.md)

AnyMimic tests whether an animated creature can reproduce its reference motions while gravity, ground contact and impacts determine the movement. Spineback is the common test character: a 1,304 kg quadruped with 27 rigid bodies, 78 driven hinges and four motions—walk, run, stalk and jump.

The tests ask how much training each controller needs, whether training with impacts improves recovery, and whether Mini-Brain's local load signals help. The main findings are:

- **AnyMimic residual learned usable motion earliest.** Its prepared motion commands and support offsets give learning a strong starting point.
- **Mini-Brain v5 had the lowest final clean tracking error:** 0.074 m, averaged over three training seeds.
- **Impact training improved survival under new impacts.** Local load signals reduced paw slip, with a tradeoff in touchdown timing and no consistent improvement in balance.
- **SuperMimic required additional training time to approach similar behavior.** After three hours, walk, stalk and jump passed every tested start. Running stayed upright but fell behind the reference.

## What the tests measure

| Test | Purpose | Comparison |
| --- | --- | --- |
| Clean motion tracking | Measure accuracy and learning time | Same four motions and starting phases, without spheres |
| Fixed and novel impacts | Separate practice on a disturbance from recovery under new releases | Same trained policies, with matched no-drop controls |
| Local load signals | Test which benefit comes from the reflex inputs | Live versus masked loads during training, then the same weights replayed with inputs masked |

The main PPO study has **24 training runs**: four recipes (residual, Mimic, live-load v5 and masked-load v5), each trained clean and with drops, across three seeds. Checkpoints span 160–1,280 updates. SuperMimic uses one independent training seed with fixed checkpoints through 180 minutes. All use 1,024 environments and 30 Hz control; the PPO recipes run in Isaac Lab/PhysX, and SuperMimic runs in MuJoCo-Warp.

A **strict tracking pass** keeps every link within 0.5 m of its reference throughout a rollout. **Upright** only checks final pelvis height above 0.85 m and tilt below 60°; it does not establish that the motion was followed. **Tracking error** averages the four motions' medians of per-trial mean world-space link error. **Jump clearance** is the median peak height of the lowest point on any paw collider.

Each checkpoint is tested over 16 starts per motion, 64 trials in total. SuperMimic uses the same evaluation horizons; starts are rounded to its 30 Hz frame grid, so some repeat. All four test motions are training motions. Novel-impact tests change the sphere releases, not the motion library.

## Motion tracking and training time

This test measures how quickly a complete controller recipe reproduces the reference clips. It compares the practical setups, including their different starting knowledge:

| Controller | How it produces a joint command |
| --- | --- |
| AnyMimic residual | Learns corrections around the next reference pose and a calibrated support schedule |
| ProtoMotions Mimic | Learns whole-body joint targets directly |
| Mini-Brain v5 | Combines a whole-body policy with a pretrained joint reflex shared across the rig |
| SuperMimic | Trains a policy through rollouts of a learned dynamics model |

https://github.com/user-attachments/assets/e980c0db-977d-4459-b902-a0b8ee0cf77d

**Four-controller comparison.** AnyMimic residual is upper left, ProtoMotions Mimic upper right, Mini-Brain v5 lower left and SuperMimic lower right. The authored reference is half size in the middle. The reel uses seed 0, the first starting phase and real-time playback. Cameras follow each pelvis; travel counters reveal path differences. The three PPO panels retain their 35.63–41.33-minute checkpoints; SuperMimic uses 180 minutes.

| Clean-trained controller | Training (min) | Training seeds | Tracking / 64 | Error (m) | Jump clearance (m) |
| --- | ---: | ---: | ---: | ---: | ---: |
| AnyMimic residual | 36.9 | 3 | 64 | 0.089 | 0.656 |
| ProtoMotions Mimic | 36.9 | 3 | 64 | 0.092 | 0.552 |
| Mini-Brain v5 | 41.2 | 3 | 64 | 0.074 | 0.616 |
| SuperMimic | 180.0 | 1 | 48 | 0.198 | 0.530 |

![Training time, motion error and strict tracking passes for all four controllers](anymimic/controller-training.png)

The PPO rows average three seeds at 1,280 updates. All 24 final PPO policies passed 64/64 clean trials, including those trained with impacts. The residual recipe reached the first sampled tracking-and-balance threshold at update 160 on every seed. Mimic learned the jump later: its clean-trained clearance rose from 0.003 m at 640 updates to 0.552 m at 1,280. Additional training can matter even after a character looks stable.

### SuperMimic training progress

SuperMimic was given additional training time to reach similar walking, stalking and jumping behavior. The final three-hour checkpoint passed **48/64 strict trials** and finished upright in **64/64**, with **0.198 m tracking error**. Its remaining 16 tracking failures were all running trials.

| Motion after three hours | Tracking / 16 | Error (m) | Forward speed (m/s) |
| --- | ---: | ---: | ---: |
| Walk | 16 | 0.080 | 1.35 |
| Run | 0 | 0.587 | 3.44 |
| Stalk | 16 | 0.065 | 0.68 |
| Jump | 16 | 0.060 | — |

The running diagnostic points to forward lag: median travel was **19.97 m against 20.95 m** in the reference. After subtracting pelvis translation, body-pose error was 0.087 m. This explains why the motion can look close while failing the world-space tracking test. The authored gait speeds are approximately 1.34 m/s walking, 3.61 running and 0.67 stalking.

![SuperMimic tracking, upright counts and learned dynamics across three hours](anymimic/supermimic-v2-training.png)

Performance was not monotonic. The lowest sampled aggregate error was 0.172 m at 120 minutes; the final policy remains the preselected 180-minute checkpoint. At the comparable 41.2-minute budget, SuperMimic passed 32/64 trials with 0.207 m error. It approached the other controllers' behavior with more training, but did not match their complete running-path accuracy.

<details>
<summary>SuperMimic checkpoints and measurements</summary>

| Training budget (min) | Real transitions | Tracking / 64 | Upright / 64 | Error (m) |
| ---: | ---: | ---: | ---: | ---: |
| 5.18 | 1,038,336 | 0 | 64 | 1.177 |
| 15 | 3,085,312 | 40 | 64 | 0.225 |
| 30 | 6,378,496 | 48 | 64 | 0.177 |
| 41.2 | 8,838,144 | 32 | 64 | 0.207 |
| 60 | 12,969,984 | 32 | 64 | 0.181 |
| 120 | 25,982,976 | 41 | 64 | 0.172 |
| 180 | 38,989,824 | 48 | 64 | 0.198 |

The actor and dynamics started fresh, independently of the readiness pilot. Training collected 38,989,824 real transitions in 10,800.032 synchronized seconds. An independent reload of the packaged model also returned 48/64 tracking passes and 64/64 upright finishes. No solver or line-search warnings occurred during training.

[All checkpoint measurements](../characters/spineback/reports/supermimic/three-hour.json) · [Running diagnostic](../characters/spineback/reports/supermimic/three-hour-run-diagnostic.json) · [Packaged replay](../characters/spineback/reports/supermimic/three-hour-portable-check.json) · [Dynamics audit](../characters/spineback/reports/supermimic/three-hour-audit.json)

</details>

## Impact recovery

This test asks whether a policy trained with impacts handles new disturbances better while performing the same motions. The spheres weigh **1,250 kg**, close to Spineback's own mass, with a 0.30 m radius and 1.75 m release height. Fixed releases repeat a known schedule. Novel releases change timing and aim; phase-matched no-drop trials provide controls.

| Controller | Training | Clean error (m) | Upright under novel impacts / 64 |
| --- | --- | ---: | ---: |
| AnyMimic residual | No impacts | 0.089 | 50.3 |
| AnyMimic residual | With impacts | 0.105 | 61.0 |
| ProtoMotions Mimic | No impacts | 0.092 | 56.3 |
| ProtoMotions Mimic | With impacts | 0.095 | 60.7 |
| Mini-Brain v5 · live loads | No impacts | 0.074 | 53.7 |
| Mini-Brain v5 · live loads | With impacts | 0.091 | 61.7 |
| Mini-Brain v5 · masked loads | No impacts | 0.078 | 59.7 |
| Mini-Brain v5 · masked loads | With impacts | 0.085 | 62.7 |

Impact training improved novel-impact upright counts for each recipe, while generally increasing clean tracking error. Mini-Brain with masked loads and impact training had the highest mean novel-impact upright count, 62.7/64. A higher upright count does not by itself prove accurate foot placement or continued motion tracking.

![Training-time comparison of clean tracking, fixed and novel impacts, and jump clearance](anymimic/study-curves.png)

PPO points average three seeds. SuperMimic's curve includes the additional three-hour training; **SuperMimic impact tests have not been run**. Its points appear only in the clean-error and clearance panels. The impact panels show only measured PPO results, on their own training-time range.

https://github.com/user-attachments/assets/528672bd-4cd5-452a-ad49-202a1666ee54

**Novel-impact replay at 1,280 updates.** Rows compare clean and impact-trained policies, with live and masked Mini-Brain loads shown separately. The clip illustrates one fixed seed and starting phase; the table summarizes all three training seeds. Orange labels mark measured airborne sphere impulses near a collider.

## Local load signals

This test separates a contact benefit from a general claim about coordination. The primary ablation replaces eight local joint-load channels with their frozen pretraining means during both training and inference. It preserves the other reflex inputs, whole-body load observations, rewards and pretrained weights.

At 1,280 updates, live loads did not consistently improve balance under novel impacts: the clean-trained live and masked policies finished upright in 53.7/64 and 59.7/64; the impact-trained pair scored 61.7/64 and 62.7/64.

A second test replays the **same trained weights** with those inputs live or masked. This measures immediate reliance on the signals without retraining:

| Original training | Paw slip, live / masked (cm/s) ↓ | Touchdown timing F1, live / masked ↑ | Upright, live / masked (out of 64) |
| --- | ---: | ---: | ---: |
| No impacts | 10.7 / 14.3 | 0.451 / 0.500 | 53.7 / 54.3 |
| With impacts | 11.5 / 14.3 | 0.564 / 0.601 | 61.7 / 62.7 |

Live inputs reduced paw slip in all six same-checkpoint tests. Touchdown timing worsened in all six, and upright counts moved in both directions. The evidence supports firmer stance contact, with a timing tradeoff; it does not establish a consistent balance advantage or a separate benefit from sharing reflex weights across joints.

## Interpretation and limits

These tests compare complete recipes. The residual controller uses prepared support offsets, Mini-Brain includes reflex pretraining, and SuperMimic uses learned dynamics plus a brief reference-pose initialization. Their prior work and optimization differ. Logged training minutes exclude authoring, separate tests and rendering; timer boundaries also differ between the PPO and SuperMimic runners.

SuperMimic uses 240 Hz physics, ten-frame sensor history and bounded joint targets. The PPO study uses 120 Hz physics. The same rig, motions and torque limits are retained, but simulator and actuator details differ, including omitted PhysX drive velocity caps in MuJoCo. This is a practical comparison on one creature, not an isolated algorithm benchmark or a reproduction of the published humanoid results.

Three PPO seeds provide an initial view of training variation; SuperMimic has one. All tests reuse four trained clips. Novel disturbances do not establish generalization to new motions or creatures. High paw clearance can come from an uncontrolled launch, so it must be read alongside tracking and balance. The mass and strength of these fictional creatures are modeling assumptions.

## Character demonstrations

These examples test the concept-to-physics workflow on different rigs. They are independent demonstrations, not extra rows in the Spineback controller benchmark.

<a id="cave"></a>
### Cave troll

<img src="../characters/cave_troll_meshy/source/reference.png" width="240" alt="Cave troll concept">

https://github.com/user-attachments/assets/8eea5052-dfae-43f8-99eb-459201e577ec

**Measured physics rollout.** The 4,271 kg rig has 22 bodies and 63 hinges. Its selected walking controller passed 10/10 trials after 3.13 minutes of PPO training.

[Physics collider reel](https://github.com/user-attachments/assets/e12fa073-99c8-4b63-ba83-fb822653682a) · [Character setup and assets](../characters/cave_troll_meshy/README.md) · [Measurements](../characters/cave_troll_meshy/reports/check100.json)

<a id="classic"></a>
### Classic Jabberwocky

<img src="../characters/classic_jabberwocky/source/classic-neutral-02.png" width="240" alt="Classic Jabberwocky concept">

https://github.com/user-attachments/assets/f7fe6296-21e9-4d08-bfba-456038618391

**Measured physics rollout.** The 2,949 kg rig has 36 bodies and 105 hinges. Its median jump cleared both feet by 1.79 m and landed upright, while tail and wing errors exceeded 1 m in the harder actions.

[Physics collider reel](https://github.com/user-attachments/assets/12aec619-5d62-4260-98bd-fa1544b841cd) · [Character setup and assets](../characters/classic_jabberwocky/README.md) · [Measurements](../characters/classic_jabberwocky/reports/measured.json)

<a id="spineback"></a>
### Spineback

<img src="../characters/spineback/source/supplied.png" width="240" alt="Spineback concept">

https://github.com/user-attachments/assets/a9887886-4b84-40f8-901c-dde298e65bc1

**Measured physics rollout.** This 1,304 kg, 27-body rig is the common character in the comparisons above. The original pipeline reel shows the measured residual-controller motion.

[Physics collider reel](https://github.com/user-attachments/assets/e871452b-168b-4959-8f71-080b821ae2c6) · [Character setup and assets](../characters/spineback/README.md) · [Measurements](../characters/spineback/reports/release/summary.json)

## Replay and evidence

The [quick start](../README.md#quick-start) replays the included Mini-Brain policy. To replay SuperMimic from `characters/spineback`, with `uv` installed:

```bash
./run supermimic setup
./run supermimic score --run pretrained/supermimic-v2 \
  --checkpoint pretrained/supermimic-v2 --motions pretrained/supermimic-v2/motions \
  --horizon study --output ../../runs/supermimic/replay-three-hour
```

The package contains inference weights and converted clips; optimizer/replay resume is not implemented. [SuperMimic setup and training recipe](../characters/spineback/supermimic_adapter/README.md) · [Pinned PPO runtime](../characters/spineback/runtime.lock)

<details>
<summary>Protocols, per-seed data and earlier integration checks</summary>

- [PPO study protocol](../characters/spineback/study/protocol.json) and [per-seed measurements, including masked-input replays](anymimic/long-study.json).
- [Chart data](anymimic/study-curves.json) and [SuperMimic checkpoint data and hashes](../characters/spineback/reports/supermimic/three-hour.json).
- [SuperMimic training log](../characters/spineback/reports/supermimic/three-hour-training.txt), [metrics](../characters/spineback/reports/supermimic/three-hour-metrics.jsonl), and [learned-dynamics training curves](anymimic/supermimic-learning.png).
- [Port validation and initial integration records](../characters/spineback/reports/supermimic/readiness.json). These document the calibration and replay checks before the current training run; the early installation tests are not mixed into the current learning curves.
- [Earlier single-seed PPO pilot](../characters/spineback/reports/comparison/measurements.json) and [extension decision](../characters/spineback/reports/long-study/decision.json). The matched three-seed endpoints above are the main comparison.

The offline report also provides the full evidence archive. Character authoring files, trained policies and replay tools remain with their character bundles.

</details>
