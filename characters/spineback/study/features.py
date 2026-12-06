"""Remove explicit load sensing only at the input to the shared v5 reflex."""

import torch
from protomotions.envs.component_factories import (
    _compute_minibrain_features_from_mimic_context,
)


def pretrained_neutral_loads():
    weights = torch.load(
        "comparison/spineback_minibrain_v5.pt", map_location="cpu", weights_only=False
    )
    return (
        weights["model_state_dict"]["obs_norm.mean"].reshape(46)[15:23].float().clone()
    )


def mask_load_channels(features, neutral):
    joints = features.unflatten(-1, (-1, 46))
    neutral = neutral.to(joints).expand_as(joints[..., 15:23])
    return torch.cat((joints[..., :15], neutral, joints[..., 23:]), -1).flatten(-2)


def masked_features(neutral, **state):
    features = _compute_minibrain_features_from_mimic_context(**state)
    return mask_load_channels(features, neutral)
