# SuperMimic controller for Spineback

This experimental controller uses the [official SuperMimic learner](https://github.com/HybridRobotics/supermimic), with a generalized-coordinate world model and a fresh actor. It runs in MuJoCo-Warp through the required HybridRobotics mjlab fork. The existing ProtoMotions controllers run in Isaac Lab. A SuperMimic iteration collects one control step per environment; it is **not** equivalent to a PPO update in the Full Mimic Report.

## Included full-size model

The final 41.2-minute model finished upright in 54/64 trials and passed 0/64 continuous tracking trials. Walking reached 0.98 m/s. A repeat replay passed 0/64 and finished upright in 55/64, reflecting a one-trial GPU physics variation. [Watch the comparison](../../../docs/anymimic/all-controllers-comparison.mp4) · [Full measurements](../reports/supermimic/time-budget.json)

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

The adapter preserves the 27-body MJCF, masses, inertias, calibrated stiffness, damping, armature and effort limits, and uses 120 Hz physics with 30 Hz control. It replaces the XML torque motors with mjlab position actuators and adds pelvis angular and linear velocity sensors. Body self-collision is disabled. The upstream friction, center-of-mass and encoder-bias randomization remains enabled during training, with Spineback paw and chest names. The adapter uses upstream action scaling (one quarter of effort limit divided by stiffness). The iteration-based and smoke presets sample reference frames uniformly; the timed run uses the upstream return-based reset sampler. None of these presets uses the PPO library's 1.8 run/jump clip weights. The original drive velocity limits are not enforced by the builtin MuJoCo position actuators. These are material recipe differences.

`score` reloads local weights, uses nominal friction/COM/encoders and evaluates 16 starts per motion without fall resets. Starts are rounded to the 30 Hz reference grid over the first 0.4 seconds of gaits and 0.1 seconds of jump; some starts repeat. It reports final upright counts (pelvis above 0.85 m, tilt below 60°), continuous 0.5 m all-link tracking passes and mean world-space link error. It stops before each clip boundary, where the upstream motion command would reset the character. No sphere-impact comparison or claim of convergence is included in this pilot. A fair follow-up needs transition/time budgets, several seeds and matched evaluation schedules, plus a measured simulator-transfer check before including scores in the existing 24-run study.

See the [Full Mimic Report](../../../docs/full-mimic-report.md#supermimic-at-the-same-training-time) for the full-size time-budget results, with the initial pilot retained below them.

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
