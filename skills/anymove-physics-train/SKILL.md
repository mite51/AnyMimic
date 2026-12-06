---
name: anymove-physics-train
description: Train, resume and evaluate an AnyMimic physics character in ProtoMotions. Use Mini-Brain v5 by default and package the rig, motions and checkpoint for replay.
license: Apache-2.0
---

# Train an AnyMimic character

Use **Mini-Brain v5 with live local loads** for new training unless the user selects a different controller. For resume or replay, use the checkpoint’s saved experiment and normalization statistics.

If installation is needed, clone the [mite51 ProtoMotions fork](https://github.com/mite51/ProtoMotions) on the branch below and follow that checkout’s Isaac Lab installation instructions. Set `PROTOMOTIONS_ROOT` to the checkout and record its commit in the character’s runtime lock. A clean checkout at the Spineback study revision needs the bundled external robot loader. Follow the [bundle setup](../../characters/spineback/README.md) to check and apply its patch.

```bash
git clone --branch exteded_obs_training_experiment https://github.com/mite51/ProtoMotions.git
```

1. Start with the calibrated rig and native motion library. Verify that the runtime can load the external robot factory and that body order, joint axes and contact links match the reference clips.
2. Use the [Spineback v5 experiment](../../characters/spineback/comparison/v5.py) as the working example. Preserve the pretrained reflex weights and feature normalization. Adapt the joint layout, body masses, centers of mass, gains and torque limits to the new rig. Train the whole-body controller against the reference poses with a free root.
3. Check neutral and asymmetric actions, run one PPO update, then reload the checkpoint. Start with a walk and expand to the requested motions. For a fresh Spineback run, use a new experiment name and pass the v5 experiment explicitly.

   ```bash
   ./run train --experiment-path comparison/v5.py --experiment-name spineback-v5-new
   ```

4. Score complete rollouts over several starting phases. Record pose error, speed, foot slip, falls and resets by clip. Compare undisturbed and impact trials when testing balance.
5. Package the weights with their training state, inference configs, rig and motions. Move the bundle and verify resume and replay. Render the skin from the simulated link poses.
