"""Exercise both new training adapters through the upstream trainer and checkpoint loader."""

from pathlib import Path
import subprocess
import torch

from study.features import mask_load_channels
from study.train import OUT


def main():
    neutral = torch.load(
        "comparison/spineback_minibrain_v5.pt", weights_only=False, map_location="cpu"
    )["model_state_dict"]["obs_norm.mean"].float()[15:23]
    features = torch.randn(4, 26, 46)
    masked = mask_load_channels(features.flatten(1), neutral).reshape_as(features)
    assert torch.equal(masked[..., :15], features[..., :15]) and torch.equal(
        masked[..., 23:], features[..., 23:]
    )
    assert torch.equal(masked[..., 15:23], neutral.expand(4, 26, 8))
    for name, experiment in [("residual", "anymove_drops"), ("masked", "masked_drops")]:
        run = "adapter-check-" + name
        with (OUT / f"adapter-{name}.log").open("w") as log:
            subprocess.run(
                [
                    "./run",
                    "train",
                    "--experiment-name",
                    run,
                    "--experiment-path",
                    f"study/{experiment}.py",
                    "--seed",
                    "11",
                    "--num-envs",
                    "32",
                    "--batch-size",
                    "256",
                    "--training-max-iterations",
                    "2",
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
        root = Path("results", run)
        state = torch.load(root / "last.ckpt", map_location="cpu", weights_only=False)
        assert (state["epoch"], state["step_count"]) == (2, 2048)
        cfg = torch.load(
            root / "resolved_configs_inference.pt",
            map_location="cpu",
            weights_only=False,
        )
        assert cfg["simulator"].projectile.num_projectiles == 0
        if name == "masked":
            c = cfg["env"].observation_components
            assert c["minibrain_features"].compute_func.__name__ == "masked_features"
            assert torch.equal(
                c["minibrain_features"].static_params["neutral"], neutral
            )
            assert c["joint_load_obs"].static_params["include_inward_loads"]
        else:
            assert cfg["env"]._target_ == "quadruped.environment.SpinebackEnv"
        print(
            f"{name} adapter passed two updates and inference configuration reload.",
            flush=True,
        )


if __name__ == "__main__":
    main()
