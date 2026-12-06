# Classic Jabberwocky

The approved neutral concept, Meshy 7.5 source mesh, skinned Blender rig, PhysX model, four motion references and ProtoMotions controller travel together. The model faces −Y. The wings and feelers count toward its 3.6 m standing height.

Open [the textured animation GLB](exports/jabberwocky.glb) in a glTF viewer. Choose `walk`, `look_around`, `tail_whip` or `jump_attack`. The walk includes forward root motion. In the authored jump both feet clear the floor by 1.81 m. The [authored preview](exports/authored-motions.mp4) plays each action at normal speed.

## Measured in simulation

[Watch the four physics rollouts](exports/physics-motions.mp4) or open [the four-action physics GLB](exports/jabberwocky-physics.glb). Each clip uses measured PhysX link poses from a representative trial. The preview shows the first 5.5 seconds of the walk. The GLB contains the full scored walk.

| Action | Median across 16 starts after relocation |
| --- | --- |
| Walk | 9.64 m forward in 12.97 s, with 5.8 cm average link position error |
| Look around | 130° of head yaw; both feet stayed planted in the selected take |
| Tail whip | 112° swept by the tail tip relative to the pelvis; both feet down at the finish in 16/16 |
| Jump attack | Both feet cleared 1.79 m (range 1.75–1.81 m), with 0.80 s airborne and 0.94 m of center-of-mass rise |

All 16 jump trials settled upright with both feet back in contact. The maximum-link tracking error exceeded the 1 m training threshold during each whip and jump. The largest deviations were at the tail tip for the whip and a wing segment for the jump. Continuous playback lets those actions finish. The walk and head scan stayed within the threshold in all 16 trials. See the [per-action measurements](reports/measured.json) and [individual trial records](reports/release/).

The policy trained for 180 PPO updates, 5,898,240 transitions and 8.66 minutes of training time across 1,024 parallel environments. That timing covers PPO training. Drive calibration and the relocation tests ran separately. The [training record](reports/training.json) identifies the checkpoint. After exporting, sampled joint positions in the physics GLB agreed with the corresponding simulation frames within 0.05 mm. [GLB verification](reports/glb-check.json)

## Run the simulation

Use the pinned Python, Isaac Lab, driver-compatible NVIDIA GPU and ProtoMotions checkout described in [runtime.lock](runtime.lock). Set `PROTO_PYTHON` to the Isaac Lab Python executable and `PROTOMOTIONS_ROOT` to that checkout. The launcher resolves paths relative to this character folder. A fresh checkout of the pinned ProtoMotions revision needs the generic [external robot loader patch](external-robot.patch) applied once.

```bash
git -C "$PROTOMOTIONS_ROOT" apply --check "$PWD/external-robot.patch"
git -C "$PROTOMOTIONS_ROOT" apply "$PWD/external-robot.patch"
```

Run one action in the live textured viewer, play the four moves in order, or reproduce all four scored rollouts. Accept the Isaac runtime terms for your installation before launching it.

```bash
JABBER_MOVE=jump_attack ./run play --num-envs 1
./run play --num-envs 1
./run score
./run check
```

The score command runs 16 continuous trials per action at different initial reference phases, writing the measured body transforms, sole contacts, tracking termination flags and per-trial metrics to `reports/physics/`. The simulator advances freely after initialization. The diagnostic recorder continues through tracking warnings so the landing and recovery can be inspected.

## Rig and training

The free pelvis supports 36 rigid bodies and 105 torque-limited hinges. Mass and inertia come from bone-assigned 4 cm voxels at an assumed density of 985 kg/m³, giving 2,949 kg. Joint effort limits use estimated limb and stance loads. The mass and strength are design estimates for a fictional animal. Soles use boxes, the other links use capsules, and self-collision is disabled.

Four authored 30 Hz references use leg inverse kinematics. The neck scan runs through four neck and head links. Six tail segments carry the whip from base to tip. The jump has a crouch, a push-off, a forward reach, a tuck and a two-foot recovery. [Source choreography](source/choreography.py) and [reference library](motions/library.yaml) are included.

A reference-conditioned PPO policy produces residual joint targets at 30 Hz. PhysX applies torque-capped drives and integrates gravity and ground contact at 120 Hz. Feedforward joint torques estimate support reactions. A grounded search tunes the extra joint-drive schedule for the jump. The controller applies no external force to the pelvis. The [approved image](source/classic-neutral-02.png) and [Meshy job receipt](source/mesh-task.json) identify the source asset.

```bash
./run build
./run train --experiment-name new_training --training-max-iterations 180
./run resume --training-max-iterations 400
BLENDER=/path/to/blender ./run render reports/physics/jump_attack.npz jump.mp4 --trial 0
```

A new experiment name starts fresh. Resume uses the optimizer and weights in `results/classic/last.ckpt`. Blender 5.2.1 and FFmpeg are needed for rendering. The optional joint-drive searches use `JABBER_TUNE=jump` or `JABBER_TUNE=walk` or `JABBER_TUNE=tail` with `./run score --num-envs 256`; choose a separate output directory with `JABBER_OUT`. Candidate parameters are written there for evaluation before release.
