"""Pure-numpy inference for an exported G1 policy. Needs numpy only.

    from policy_numpy import Policy
    policy = Policy("/path/to/export_folder")
    action = policy(obs)              # obs: (..., obs_size) -> action: (..., action_size) in (-1, 1)
    q_target = policy.default_pose + policy.action_scale * action

What `obs` must contain, entry by entry, is in policy_layout.json.
"""
import json
import pathlib

import numpy as np

_ACT = {
    "silu": lambda x: x / (1.0 + np.exp(-x)),
    "swish": lambda x: x / (1.0 + np.exp(-x)),
    "relu": lambda x: np.maximum(x, 0.0),
    "elu": lambda x: np.where(x > 0, x, np.expm1(np.minimum(x, 0.0))),
    "tanh": np.tanh,
}


class Policy:
    def __init__(self, folder):
        folder = pathlib.Path(folder)
        z = np.load(folder / "policy.npz")
        self.obs_mean = z["obs_mean"].astype(np.float32)
        self.obs_std = z["obs_std"].astype(np.float32)
        self.layers = [(z[f"w{i}"], z[f"b{i}"]) for i in range(int(z["n_layers"]))]
        self.activation = _ACT[str(z["activation"])]
        self.action_size = int(z["action_size"])
        self.obs_size = int(self.obs_mean.shape[0])
        layout = folder / "policy_layout.json"
        self.layout = json.loads(layout.read_text()) if layout.exists() else {}
        robot = self.layout.get("robot") or {}
        self.default_pose = np.asarray(robot.get("default_pose", []), np.float32)
        self.action_scale = float(self.layout.get("action", {}).get("action_scale", "nan"))

    def __call__(self, obs):
        x = (np.asarray(obs, np.float32) - self.obs_mean) / self.obs_std
        for i, (w, b) in enumerate(self.layers):
            x = x @ w + b
            if i < len(self.layers) - 1:
                x = self.activation(x)
        # The last layer holds [mean, scale] of a tanh-squashed normal. The
        # deterministic action is tanh of the mean half.
        return np.tanh(x[..., : self.action_size])
