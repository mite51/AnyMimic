"""Copy the shared reflex weights, changing just the flat input reshape metadata."""

import hashlib
import os
from pathlib import Path
import torch

root = Path(os.environ.get("PROTOMOTIONS_ROOT", Path.home() / "Dev/ProtoMotions"))
src = root / "checkpoints/smpl_minibrain_v5.pt"
dst = Path(__file__).with_name("spineback_minibrain_v5.pt")
payload = torch.load(src, map_location="cpu", weights_only=False)
assert payload["config"]["feature_dim"] == 46 and payload["config"]["num_joints"] == 23
payload["config"]["num_joints"] = 26
payload["extra_metadata"]["source_sha256"] = hashlib.sha256(
    src.read_bytes()
).hexdigest()
torch.save(payload, dst)
loaded = torch.load(dst, map_location="cpu", weights_only=False)
assert all(
    torch.equal(v, loaded["model_state_dict"][k])
    for k, v in payload["model_state_dict"].items()
)
print(
    "Verified shared reflex weights and normalization tensors:",
    payload["extra_metadata"]["source_sha256"],
)
