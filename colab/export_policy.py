"""Export a brax PPO checkpoint of the Playground G1 policy for use outside brax.

    python colab/export_policy.py --checkpoint <dir> --out <dir>

`<dir>` is one brax checkpoint: the folder that holds `ppo_network_config.json`
(for example `ckpt/base-final`, or `<run>/checkpoints/<step>` after
`train_ice.py --resume --eval-only`).

The repo has no brax-to-ONNX path, so the primary export is plain numpy:

  policy.npz           weights, biases and the observation normaliser
  policy_numpy.py      the inference function. Needs numpy and nothing else
  policy_layout.json   what every observation entry and every action entry means,
                       the joint order, default pose, gains, rates and the command
                       convention, read from the installed Playground model

and, when the `onnx` package is importable, the same network as

  policy.onnx          Gemm / Sigmoid / Mul / Tanh only, input "observation",
                       output "action": the names and operator style of the ONNX
                       file newton_track/fleet_sim.py already loads

Every artefact is checked against brax's own deterministic policy on random
observations before this script reports success, and the result of that check
is written into policy_layout.json. A failed check does not delete the files:
it is printed loudly and recorded as `false`.

The Colab notebook embeds a copy of this file. Edit this one and rebuild.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import pathlib
import sys
import time

import numpy as np

# Observation layout of mujoco_playground's G1 `Joystick._get_obs` (playground
# 0.2.0, _src/locomotion/g1/joystick.py:496-505), actor key "state". This cannot
# be read out of the env, so it is written down here and checked against the
# checkpoint's observation size at export time.
def observation_fields(nu: int) -> list[dict]:
    fields = [
        ("base_linear_velocity", 3,
         "velocimeter at site imu_in_pelvis: linear velocity OF THAT SITE, in the "
         "site's own frame (= pelvis frame), m/s. Not the centre-of-mass velocity."),
        ("base_angular_velocity", 3,
         "gyro at site imu_in_pelvis: angular velocity in the pelvis frame, rad/s"),
        ("gravity", 3,
         "R_pelvis^T @ [0, 0, -1]: the direction gravity points, in the pelvis "
         "frame. Upright = [0, 0, -1]."),
        ("command", 3,
         "[vx forward m/s, vy to the LEFT m/s, yaw rate rad/s, counter-clockwise "
         "positive], in the body frame"),
        ("joint_position_offset", nu, "qpos[7:] - default_pose, rad, actuator order"),
        ("joint_velocity", nu, "qvel[6:], rad/s, actuator order"),
        ("previous_action", nu,
         "NOT the action applied on the last tick. step() builds the observation "
         "before it stores the new action, so this is the action from TWO decisions "
         "ago: zeros for the first two decisions, then a[k-2] for decision k."),
        ("gait_phase", 4,
         "[cos(phase_left), cos(phase_right), sin(phase_left), sin(phase_right)]. "
         "The env keeps this clock itself; see `phase` in this file."),
    ]
    out, start = [], 0
    for name, size, meaning in fields:
        out.append({"name": name, "start": start, "size": size, "meaning": meaning})
        start += size
    return out


POLICY_NUMPY = '''"""Pure-numpy inference for an exported G1 policy. Needs numpy only.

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
'''


def _size(v) -> int:
    """brax writes observation sizes as an int, a tuple, or {"shape": [n], ...}."""
    if isinstance(v, dict):
        return int(v["shape"][-1])
    return int(np.ravel(v)[-1])


def policy_from_brax(params, cfg: dict) -> dict:
    """Flatten brax's (normaliser, policy, value) params into plain arrays."""
    kw = cfg["network_factory_kwargs"]
    if kw.get("distribution_type", "tanh_normal") != "tanh_normal":
        raise ValueError(f"only tanh_normal policies are handled, got {kw.get('distribution_type')}")
    activation = kw.get("activation", "swish")
    if activation not in ("silu", "swish", "relu", "elu", "tanh"):
        raise ValueError(f"activation {activation!r} is not handled by policy_numpy.py")
    key = kw.get("policy_obs_key", "state")
    norm = params[0]
    mean, std = norm.mean, norm.std
    if isinstance(mean, dict):
        mean, std = mean[key], std[key]
    if not cfg.get("normalize_observations", True):
        mean, std = np.zeros_like(np.asarray(mean)), np.ones_like(np.asarray(std))
    tree = params[1]["params"]
    names = sorted(tree, key=lambda n: int(n.rsplit("_", 1)[1]))
    weights = [np.asarray(tree[n]["kernel"], np.float32) for n in names]
    biases = [np.asarray(tree[n]["bias"], np.float32) for n in names]
    action_size = int(cfg["action_size"])
    obs_size = _size(cfg["observation_size"][key]) if isinstance(cfg["observation_size"], dict) \
        else _size(cfg["observation_size"])
    assert weights[0].shape[0] == obs_size == np.asarray(mean).shape[0], \
        (weights[0].shape, obs_size, np.asarray(mean).shape)
    assert weights[-1].shape[1] == 2 * action_size, (weights[-1].shape, action_size)
    return {
        "obs_key": key, "obs_size": obs_size, "action_size": action_size,
        "activation": activation,
        "obs_mean": np.asarray(mean, np.float32), "obs_std": np.asarray(std, np.float32),
        "weights": weights, "biases": biases,
    }


def write_npz(pol: dict, path: pathlib.Path) -> None:
    arrays = {
        "obs_mean": pol["obs_mean"], "obs_std": pol["obs_std"],
        "n_layers": np.int64(len(pol["weights"])),
        "activation": np.str_(pol["activation"]),
        "action_size": np.int64(pol["action_size"]),
    }
    for i, (w, b) in enumerate(zip(pol["weights"], pol["biases"])):
        arrays[f"w{i}"], arrays[f"b{i}"] = w, b
    np.savez(path, **arrays)


def build_onnx(pol: dict):
    """The same function as policy_numpy.Policy, as an ONNX graph.

    The normaliser is folded into the first layer and the mean half of the last
    layer is kept, so the graph is Gemm, Sigmoid, Mul and Tanh only. That is
    deliberate: warp_nn's OnnxRuntime (what fleet_sim.py uses) has no Slice.
    Batch-size-free input "observation", output "action", weights as
    [out, in] with transB=1, opset 17: the conventions of mjw_g1_29DOF.onnx.
    """
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    if pol["activation"] not in ("silu", "swish", "relu", "elu", "tanh"):
        raise ValueError(pol["activation"])
    ws = [w.astype(np.float64) for w in pol["weights"]]
    bs = [b.astype(np.float64) for b in pol["biases"]]
    mean, std = pol["obs_mean"].astype(np.float64), pol["obs_std"].astype(np.float64)
    bs[0] = bs[0] - (mean / std) @ ws[0]          # (x - mean)/std @ W + b
    ws[0] = ws[0] / std[:, None]
    a = pol["action_size"]
    ws[-1], bs[-1] = ws[-1][:, :a], bs[-1][:a]

    nodes, inits, x = [], [], "observation"
    for i, (w, b) in enumerate(zip(ws, bs)):
        inits.append(numpy_helper.from_array(np.ascontiguousarray(w.T, np.float32), f"policy.{i}.weight"))
        inits.append(numpy_helper.from_array(b.astype(np.float32), f"policy.{i}.bias"))
        y = f"lin{i}"
        nodes.append(helper.make_node("Gemm", [x, f"policy.{i}.weight", f"policy.{i}.bias"], [y],
                                      alpha=1.0, beta=1.0, transB=1))
        if i == len(ws) - 1:
            nodes.append(helper.make_node("Tanh", [y], ["action"]))
        elif pol["activation"] in ("silu", "swish"):
            nodes.append(helper.make_node("Sigmoid", [y], [f"sig{i}"]))
            nodes.append(helper.make_node("Mul", [y, f"sig{i}"], [f"act{i}"]))
            x = f"act{i}"
        else:
            op = {"relu": "Relu", "elu": "Elu", "tanh": "Tanh"}[pol["activation"]]
            nodes.append(helper.make_node(op, [y], [f"act{i}"]))
            x = f"act{i}"
    graph = helper.make_graph(
        nodes, "g1_playground_policy",
        [helper.make_tensor_value_info("observation", TensorProto.FLOAT, ["batch_size", pol["obs_size"]])],
        [helper.make_tensor_value_info("action", TensorProto.FLOAT, ["batch_size", a])],
        initializer=inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)],
                              producer_name="himalaya export_policy.py")
    model.ir_version = 8
    onnx.checker.check_model(model)
    return model


def robot_layout() -> dict:
    """Joint order, default pose, gains and rates, read from the installed Playground model."""
    import mujoco
    from mujoco_playground._src import mjx_env
    from mujoco_playground._src.locomotion.g1 import base as g1_base
    from mujoco_playground._src.locomotion.g1 import g1_constants as consts
    from mujoco_playground._src.locomotion.g1 import joystick

    mjx_env.ensure_menagerie_exists()
    cfg = joystick.default_config()
    xml = consts.task_to_xml("flat_terrain")
    m = mujoco.MjModel.from_xml_string(xml.read_text(), assets=g1_base.get_assets())
    nu = m.nu
    jid = [int(m.actuator_trnid[i, 0]) for i in range(nu)]
    dof = [int(m.jnt_dofadr[j]) for j in jid]
    assert [int(m.jnt_qposadr[j]) for j in jid] == list(range(7, 7 + nu)), \
        "actuator order is not qpos order"
    key = m.keyframe("knees_bent")
    site_pos = m.site_pos[m.site("imu_in_pelvis").id]
    return {
        "model": f"mujoco_playground {xml.name} (Unitree G1, {nu} actuated joints, no fingers)",
        "joint_names": [m.joint(j).name for j in jid],
        "default_pose": [float(v) for v in key.qpos[7:]],
        "default_pose_keyframe": "knees_bent",
        "reset_base_height_m": float(key.qpos[2]),
        "actuator": "MuJoCo position actuator: torque = kp * (q_target - q), clipped to "
                    "force_limit, plus passive joint damping -kd * qdot. q_target is "
                    "clipped to the joint range.",
        "kp": [float(m.actuator_gainprm[i, 0]) for i in range(nu)],
        "kd_joint_damping": [float(m.dof_damping[d]) for d in dof],
        "armature": [float(m.dof_armature[d]) for d in dof],
        "frictionloss": [float(m.dof_frictionloss[d]) for d in dof],
        "force_limit": [[float(v) for v in m.jnt_actfrcrange[j]] for j in jid],
        "joint_range": [[float(v) for v in m.jnt_range[j]] for j in jid],
        "total_mass_kg": float(m.body_subtreemass[1]),
        "imu_site_in_pelvis_frame_m": [float(v) for v in site_pos],
        "foot_floor_pair_friction_default": float(m.pair_friction[0, 0]),
        "friction_cone": "elliptic" if int(m.opt.cone) == 1 else "pyramidal",
        "solver": {"timestep": float(m.opt.timestep), "integrator": int(m.opt.integrator),
                   "iterations": int(m.opt.iterations), "ls_iterations": int(m.opt.ls_iterations)},
        "config": {
            "ctrl_dt": float(cfg.ctrl_dt), "sim_dt": float(cfg.sim_dt),
            "action_scale": float(cfg.action_scale),
            "lin_vel_x": [float(v) for v in cfg.lin_vel_x],
            "lin_vel_y": [float(v) for v in cfg.lin_vel_y],
            "ang_vel_yaw": [float(v) for v in cfg.ang_vel_yaw],
            "obs_noise_level": float(cfg.noise_config.level),
            "obs_noise_scales": {k: float(v) for k, v in cfg.noise_config.scales.items()},
        },
    }


def brax_actions(ckpt: pathlib.Path, cfg: dict, obs: np.ndarray) -> np.ndarray:
    """brax's own deterministic policy on the same observations."""
    import jax
    from brax.training import networks
    from brax.training.agents.ppo import checkpoint as ppo_checkpoint

    # brax writes `"mean_kernel_init_fn": null` and then cannot read it back
    # (CLAUDE.md, "brax cannot read back its own checkpoints"). Same alias as
    # train_ice.patch_checkpoint_load().
    if None not in networks.KERNEL_INITIALIZER:
        networks.KERNEL_INITIALIZER[None] = None
    fn = jax.jit(ppo_checkpoint.load_policy(str(ckpt), deterministic=True))
    sizes = cfg["observation_size"]
    out = []
    for o in obs:
        full = {k: np.zeros(_size(v), np.float32) for k, v in sizes.items()} \
            if isinstance(sizes, dict) else None
        if full is None:
            full = o
        else:
            full[cfg["network_factory_kwargs"].get("policy_obs_key", "state")] = o
        out.append(np.asarray(fn(full, jax.random.PRNGKey(0))[0]))
    return np.stack(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True, help="folder holding ppo_network_config.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=None, help="training steps behind this checkpoint, for the record")
    ap.add_argument("--note", default="", help="free text stored in the layout file")
    args = ap.parse_args()
    ckpt, out = pathlib.Path(args.checkpoint), pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    from brax.training.agents.ppo import checkpoint as ppo_checkpoint
    cfg = json.loads((ckpt / "ppo_network_config.json").read_text())
    pol = policy_from_brax(ppo_checkpoint.load(str(ckpt)), cfg)
    print(f"policy: obs {pol['obs_size']} -> {[w.shape[1] for w in pol['weights']]} "
          f"({pol['activation']}), action {pol['action_size']}", flush=True)

    # 1. weights and the inference function: the part that must not fail.
    write_npz(pol, out / "policy.npz")
    (out / "policy_numpy.py").write_text(POLICY_NUMPY)

    checks: dict = {}
    layout = {
        "format": "himalaya-g1-policy/1",
        "exported_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source": {"checkpoint": str(ckpt), "training_steps": args.steps, "note": args.note},
        "network": {
            "input": pol["obs_key"], "obs_size": pol["obs_size"],
            "layer_sizes": [int(w.shape[1]) for w in pol["weights"]],
            "activation": pol["activation"],
            "normalisation": "(obs - obs_mean) / obs_std, no clipping",
            "output": "last layer is [mean, scale] of a tanh-normal; the deterministic "
                      "action is tanh(mean) = tanh(output[:action_size])",
        },
        "observation": {"size": pol["obs_size"], "dtype": "float32", "fields": None},
        "action": {
            "size": pol["action_size"], "range": [-1.0, 1.0],
            "to_joint_target": "q_target[i] = default_pose[i] + action_scale * action[i]",
            "action_scale": None, "order": "robot.joint_names",
        },
        "command": {
            "entries": ["vx forward, m/s", "vy to the left, m/s", "yaw rate, rad/s, counter-clockwise positive"],
            "frame": "body (pelvis)",
            "training": "each entry uniform over its range; all three set to zero with "
                        "probability 0.1; redrawn every 500 control steps (10 s)",
            "ranges": None,
        },
        "timing": None,
        "phase": {
            "what": "a gait clock the ENVIRONMENT keeps, not the robot. Whoever runs this "
                    "policy has to keep it too.",
            "start": [0.0, float(np.pi)],
            "advance_per_control_step": "2*pi * ctrl_dt * gait_freq, wrapped to [-pi, pi)",
            "gait_freq_hz": "one draw per episode from U(1.25, 1.5)",
            "lag": "the observation is built before the clock advances, so decision k "
                   "sees start + max(k-1, 0) * advance",
            "note": "the clock runs at zero command too (the stand-still branch is "
                    "commented out upstream, joystick.py:396-401)",
        },
        "robot": None,
        "checks": checks,
    }

    # 2. robot facts from the installed model.
    try:
        robot = robot_layout()
        layout["robot"] = robot
        layout["action"]["action_scale"] = robot["config"]["action_scale"]
        layout["command"]["ranges"] = {k: robot["config"][k] for k in ("lin_vel_x", "lin_vel_y", "ang_vel_yaw")}
        layout["timing"] = {"control_hz": round(1.0 / robot["config"]["ctrl_dt"], 3),
                            "ctrl_dt": robot["config"]["ctrl_dt"], "sim_dt": robot["config"]["sim_dt"],
                            "substeps": int(round(robot["config"]["ctrl_dt"] / robot["config"]["sim_dt"]))}
        nu = len(robot["joint_names"])
        checks["action_size_matches_model"] = bool(nu == pol["action_size"])
    except Exception as e:  # noqa: BLE001 - the weights are already on disk
        nu = pol["action_size"]
        checks["robot_layout_error"] = repr(e)
        print(f"WARNING: could not read the robot model ({e!r}); layout has robot=null", flush=True)

    fields = observation_fields(nu)
    layout["observation"]["fields"] = fields
    checks["observation_fields_sum_to_obs_size"] = bool(
        fields[-1]["start"] + fields[-1]["size"] == pol["obs_size"])

    # 3. the shipped numpy file against brax itself.
    rng = np.random.default_rng(0)
    obs = (pol["obs_mean"] + pol["obs_std"] * rng.standard_normal((64, pol["obs_size"]))).astype(np.float32)
    spec = importlib.util.spec_from_file_location("policy_numpy_exported", out / "policy_numpy.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    (out / "policy_layout.json").write_text(json.dumps(layout, indent=1))  # Policy() reads it
    act_np = mod.Policy(out)(obs)
    try:
        diff = float(np.abs(act_np - brax_actions(ckpt, cfg, obs)).max())
        checks["numpy_vs_brax_max_abs_diff"] = diff
        checks["numpy_matches_brax"] = bool(diff < 1e-4)
    except Exception as e:  # noqa: BLE001
        checks["numpy_matches_brax"] = None
        checks["numpy_vs_brax_error"] = repr(e)

    # 4. ONNX, optional.
    try:
        import onnx
        onnx.save(build_onnx(pol), str(out / "policy.onnx"))
        checks["onnx_written"] = True
        try:
            import onnxruntime as ort
            sess = ort.InferenceSession(str(out / "policy.onnx"), providers=["CPUExecutionProvider"])
            diff = float(np.abs(sess.run(["action"], {"observation": obs})[0] - act_np).max())
            checks["onnx_vs_numpy_max_abs_diff"] = diff
            checks["onnx_matches_numpy"] = bool(diff < 1e-4)
        except ImportError:
            checks["onnx_matches_numpy"] = None  # written, not executed here
    except Exception as e:  # noqa: BLE001
        checks["onnx_written"] = False
        checks["onnx_error"] = repr(e)

    (out / "policy_layout.json").write_text(json.dumps(layout, indent=1))
    print(json.dumps(checks, indent=1), flush=True)
    bad = [k for k in ("numpy_matches_brax", "observation_fields_sum_to_obs_size",
                       "action_size_matches_model", "onnx_matches_numpy") if checks.get(k) is False]
    unverified = [k for k in ("numpy_matches_brax",) if checks.get(k) is None]
    if bad:
        print(f"EXPORT WRITTEN BUT A CHECK FAILED: {bad}. Do not use these files "
              f"until that is understood.", flush=True)
        return 2
    if unverified:
        print(f"EXPORT WRITTEN, NOT VERIFIED against brax: {checks.get('numpy_vs_brax_error')}", flush=True)
        return 3
    print(f"EXPORT OK -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
