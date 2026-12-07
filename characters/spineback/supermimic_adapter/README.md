# SuperMimic controller for Spineback

**Three-hour result:** SuperMimic required additional training time to approach similar walking, stalking and jumping behavior. The Spineback controller trained for **180 minutes on the RTX 5090**, collecting **38,989,824 real transitions**. At the final checkpoint it passed **48/64 strict continuous tracking trials**, finished upright in **64/64**, and measured **0.198 m tracking error**. Running reached **3.44 m/s**. Walk, stalk and jump each passed 16/16; running passed 0/16. [Measurements](../reports/supermimic/three-hour.json) · [Full report](../../../docs/full-mimic-report.md#supermimic-training-progress)

This experimental controller uses the [official SuperMimic learner](https://github.com/HybridRobotics/supermimic), with a generalized-coordinate world model and a fresh actor. It runs in MuJoCo-Warp through the required HybridRobotics mjlab fork. The existing ProtoMotions controllers run in Isaac Lab. A SuperMimic iteration collects one control step per environment; it is **not** equivalent to a PPO update in the Full Mimic Report.

## Included three-hour model

```bash
./run supermimic setup
./run supermimic score --run pretrained/supermimic-v2 \
  --checkpoint pretrained/supermimic-v2 --motions pretrained/supermimic-v2/motions \
  --horizon study --output ../../runs/supermimic/v2-replay
```

## Archived initial model

The original 41.2-minute model finished upright in 54/64 trials and passed 0/64 continuous tracking trials. Walking reached 0.98 m/s. A repeat replay passed 0/64 and finished upright in 55/64, reflecting a one-trial GPU physics variation. [Watch the comparison](../../../docs/anymimic/all-controllers-comparison.mp4) · [Full measurements](../reports/supermimic/time-budget.json)

`setup` copies the bundled converted clips into a new runtime workspace without replacing existing files. Replay this model without Isaac Lab or ProtoMotions:

```bash
./run supermimic setup
./run supermimic score --run pretrained/supermimic-clean \
  --checkpoint pretrained/supermimic-clean --horizon study \
  --output ../../runs/supermimic/replay
```

The `export` route below remains available for rebuilding the converted clips from the trusted native motions. It requires the ProtoMotions Python environment.

From `characters/spineback`, with `uv` installed:

```bash
./run supermimic setup
./run supermimic export
./run supermimic check
./run supermimic smoke
./run supermimic score --run ../../runs/supermimic/smoke \
  --checkpoint ../../runs/supermimic/smoke/final \
  --output ../../runs/supermimic/smoke/score
```

`setup` checks out the revisions in [runtime.lock](runtime.lock) and uses the included dependency lock in an isolated Python 3.13 environment under `runs/supermimic`. `export` needs the existing ProtoMotions Python (`PROTO_PYTHON`) and checkout (`PROTOMOTIONS_ROOT`) to read the trusted native `.motion` files. It converts XYZW root quaternions to WXYZ, preserves world velocities and joint order, and checks every frame's body positions against MuJoCo forward kinematics. `check` then loads all four exports through the official motion loader and differentiable kinematics.

`smoke` uses 16 environments, small networks and 12 control steps to exercise the learner. It disables PyTorch compilation to avoid a long first compile for the 78-joint kinematics. `score` also defaults to this mode. For the full-size experiment with the validated time-budget profile:

```bash
./run supermimic timed --seed 0
```

`SUPERMIMIC_WORKSPACE` changes the runtime/output directory; `SUPERMIMIC_PYTHON` selects an installed runtime. Output directories can also be selected with `--output`. W&B is disabled by default and no registry motions are downloaded. Each invocation starts a fresh model; resume is not implemented. The final directory contains actor/world-model inference weights, not optimizer state.

The legacy adapter preserves the 27-body MJCF, masses, inertias, calibrated stiffness, damping, armature and effort limits, and uses 120 Hz physics with 30 Hz control. It replaces the XML torque motors with mjlab position actuators and adds pelvis angular and linear velocity sensors. Body self-collision is disabled. The upstream friction, center-of-mass and encoder-bias randomization remains enabled during training, with Spineback paw and chest names. The legacy adapter uses upstream action scaling (one quarter of effort limit divided by stiffness). The iteration-based and smoke presets sample reference frames uniformly; the timed run uses the upstream return-based reset sampler. None of these presets uses the PPO library's 1.8 run/jump clip weights. The original drive velocity limits are not enforced by the builtin MuJoCo position actuators. These are material recipe differences.

`score` reloads local weights, uses nominal friction/COM/encoders and evaluates 16 starts per motion without fall resets. Starts are rounded to the 30 Hz reference grid over the first 0.4 seconds of gaits and 0.1 seconds of jump; some starts repeat. It reports final upright counts (pelvis above 0.85 m, tilt below 60°), continuous 0.5 m all-link tracking passes and mean world-space link error. It stops before each clip boundary, where the upstream motion command would reset the character. No sphere-impact comparison or claim of convergence is included in this pilot. A fair follow-up needs transition/time budgets, several seeds and matched evaluation schedules, plus a measured simulator-transfer check before including scores in the existing 24-run study.

See the [Full Mimic Report](../../../docs/full-mimic-report.md#supermimic-training-progress) for the current results and their comparison with the PPO controllers.

The repository includes the small pilot's inference weights, which passed 0/64 tracking trials. To reproduce its scores after `setup` and `export`:

```bash
./run supermimic score --run pretrained/supermimic-pilot \
  --checkpoint pretrained/supermimic-pilot \
  --output ../../runs/supermimic/portable-score
```

To repeat its training: `./run supermimic smoke --iterations 640 --num-envs 64 --output ../../runs/supermimic/pilot`.

## Training with a fixed time budget

`./run supermimic timed` starts a fresh full-size generalized-coordinate model and saves fixed checkpoints at 5.18, 5.77, 36.9 and 41.2 minutes of training. The first two budgets match the earlier clean single-seed PPO pilots; the latter two match the reported three-seed mean times at 1,280 updates. The run uses 1,024 environments, the upstream network widths, eight-step world-model and 32-step policy horizons, return-based reset sampling and replay ratio 16. World-model and policy batches are both 256 to fit this GPU. It does not use the smoke networks.

The timer synchronizes CUDA at collection/learning cycle boundaries. Environment/model setup, checkpoint writes and evaluation are excluded; learner warm-up and CUDA graph capture are included. Each checkpoint records the actual elapsed time and any overshoot. PyTorch compilation defaults off, with the upstream learner's CUDA graph capture retained. Each run requires a fresh output directory. The saved weights support inference; optimizer/replay resume is not implemented.

```bash
./run supermimic timed
# Custom budgets and a separate output directory:
./run supermimic timed --budget-minutes 5.18 5.77 36.9 41.2 \
  --output ../../runs/supermimic/time-budget
```

The fixed [comparison protocol](time-budget-protocol.json) records the baseline source, recipe differences and checkpoint-selection rule. Timed checkpoints use `score --horizon study`, matching the original study's 201 walk, 175 run, 194 stalk and 90 jump control steps. Starting phases are still rounded to the 30 Hz grid. The original pilot keeps its `--horizon clip` behavior. After training, score all four checkpoints and build their videos and report evidence with the existing ProtoMotions Python:

```bash
PYTHONPATH="$PWD" "$PROTO_PYTHON" -m supermimic_adapter.finish \
  --run ../../runs/supermimic/time-budget
```

After scoring, `./run supermimic video` renders a reference-versus-physics collision-rig reel from trial 0 of each motion. It uses `PROTO_PYTHON` with OpenCV, NumPy, SciPy and MuJoCo, plus `ffmpeg`. The video and its source-hash manifest are saved under `docs/anymimic/`.

## Revised Spineback recipe

`--recipe spineback-v2` changes action units to one radian per policy-output unit while retaining the calibrated stiffness, damping, armature and torque limits. The legacy scale is only 0.013–0.057 rad/unit on this rig. Its action-rate penalty makes exact reference setpoints expensive: the mean penalty is 24.54 for walk, 102.64 for run, 5.23 for stalk and 8.74 for jump, against a maximum positive tracking reward of 5. In one-radian units those penalties are 0.0120, 0.0721, 0.0042 and 0.0057. This calculation diagnoses command conditioning; it does not establish that reference PD alone tracks the motions.

The updated recipe selects sensor proprioception with ten observation frames. The legacy run used one frame of privileged represented state, so the observation change includes both history and sensor content. Checkpoint replay reads its saved recipe and solver settings and checks that the physical action transform matches the trained world model. Old checkpoints keep the legacy behavior. The default `timed` command still reproduces the legacy experiment; select the updated recipe explicitly for new tests.

An optional `--reference-init-steps 500` initializes the actor to next-frame reference joint setpoints using only the same training clips. It uses no other controller's weights or simulated expert demonstrations. Its time counts toward the requested training budget. This is an experimental adapter addition to SuperMimic, and a small setpoint-fitting error is not a physics-tracking score.

`--solver-iterations` records an explicit MuJoCo solver limit. `--debug-finite` checks actor, dynamics, critic and normalization tensors after every collection/update stage, stops on invalid values and records the first failure. Timed checkpoints also check critic parameters before saving. Each new run records the motion hashes, source hashes, GPU, recipe and actual training time.

The diagnostic command checks rewards evaluated on measured states, differentiable kinematics, synthesized sensors and frozen-model predictions over 1, 8 and 32 real control steps. Predictions replay the same measured actions open-loop rather than substituting a different imagined policy:

```bash
./run supermimic audit --run ../../runs/supermimic/readiness/final-pilot \
  --checkpoint ../../runs/supermimic/readiness/final-pilot/minutes-05.180 \
  --output ../../runs/supermimic/readiness/final-pilot/audit.json
```

Use `score` and `video` with separate output paths for revised recipes. `finish` publishes the original legacy study and refuses the updated recipe, protecting the original tables, weights and comparison reels.

The prepared follow-up uses 240 Hz physics with 30 Hz control (eight physics substeps), 50 solver iterations and 50 line-search iterations. The original 120 Hz candidate produced invalid running rollouts even with bounded targets; the smaller steps completed the same 64-trial diagnostic with finite states. `--bound-actions` clips the actor's joint targets inside the physical limits in both simulator collection and imagined rollouts. Limiting only the simulator would train against a different action contract. Invalid rollouts now stop with a failure record rather than publishing NaN averages.

Exact-frame replay also refreshes the observation cache and sensors before the first action. Previously, a manual frame reset could leave the initial observation at the prior state. A kinematics audit after this fix agrees with the simulator within a few micrometres. The [readiness evidence](../reports/supermimic/readiness.json) retains the failed preflights, corrected replay of the original weights, final pilot measurements and the fixed follow-up plan. It distinguishes runtime readiness from successful tracking.

This command starts a fresh three-hour experiment; pose initialization and finite checks count toward its training budget:

```bash
./run supermimic timed --recipe spineback-v2 --bound-actions \
  --reference-init-steps 500 --num-envs 1024 --wm-batch 512 --policy-batch 512 \
  --physics-substeps 8 --solver-iterations 50 --line-search-iterations 50 \
  --debug-finite --seed 0 --budget-minutes 5.18 15 30 41.2 60 120 180 \
  --output ../../runs/supermimic/three-hour-v2
```

Evaluate its checkpoints with `score --horizon study`; run `audit` and `video` into separate output paths. Physics and bounds are inferred from `run.json`. A physics override on `score` is a diagnostic transfer test and is recorded in its summary. Do not treat it as evaluation in the trained simulator configuration. The prepared profile remains an experimental creature port, including the reference-pose initialization, rather than a reproduction of the published G1 benchmark.

The final 5.18-minute readiness pilot finished upright in 64/64 trials with 1.114 m tracking error and 0/64 strict continuous tracking passes. Running reached 2.57 m/s. It reloaded successfully and passed kinematic and sensor consistency checks and measured prediction drift, with no solver or line-search warnings in training. The original 41.2-minute weights, replayed with corrected resets, finished upright in 52/64 with 3.218 m error. The recipes and budgets differ. These checks establish readiness for a longer experiment, not convergence or reproduction of the paper.

The frozen-model audit still measures 0.36–0.67 m body-distance RMS error over 32 control steps (about 1.07 seconds). This is a remaining model-quality limit, not a passed prediction-accuracy threshold.

## Rebuild the three-hour results

The completed run uses the prepared profile above. To repeat training, select a fresh output directory; the existing directory is protected against overwrite. After all fixed budgets complete, use the authoring Python with Matplotlib, OpenCV, MuJoCo and FFmpeg:

```bash
PYTHONPATH="$PWD" "$PROTO_PYTHON" -m supermimic_adapter.complete_v2 \
  --run ../../runs/supermimic/three-hour-v2 --reuse-completed
```

This evaluates every fixed checkpoint, checks input/source/weight hashes, renders checkpoint videos and a final four-controller comparison, plots measured checkpoint scores, packages the final inference weights, and independently replays the package. It writes `reports/supermimic/three-hour.json` and keeps the original legacy study intact.
