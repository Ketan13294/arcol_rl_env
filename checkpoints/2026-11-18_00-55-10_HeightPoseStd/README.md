# HeightPoseStd: seed checkpoints

Unitree G1 whole-body controller with arm tracking, split actor (`Unitree-G1-Flat-WBC-ARM-Split`). The policy walks on flat ground following velocity commands, holds a commanded base height between 0.50 and 0.78 m, and moves each arm joint to a commanded target. These checkpoints have the best arm tracking trained so far. They seed `2026-11-27_20-56-36_GaitPalmIdle`.

## Context

- **Run:** `logs/rsl_rl/g1_wbc_split/2026-11-18_00-55-10_HeightPoseStd`, iterations 296,500 → 321,500, 8192 envs, PPO.
- **Resumed from:** `WristScaleCont/model_296500.pt`. Lineage: monolithic `ArmPosKernelCont/model_225000` → split warm start → `SplitWarmStart` → wrist pitch/yaw action scale 0.075 → 0.439 (`WristScaleCont`) → this run.
- **Change in this run:** the pose-reward tolerance scales with the height target (hip pitch / knee ×2, ankle pitch ×2.5 at the 0.50 m floor). Without it the policy stood up instead of holding low targets. Height error for targets < 0.60 m fell from 0.226 to 0.022 m.
- **Code:** a clean tree. The recorded commit (`46efd73`) predates a history rewrite; the same change is on the branch as `c2d845e`.
- **Disturbances:** velocity pushes only. The impulse curriculum stayed at level 0.
- **Known limits:**
  - Low foot clearance (~2.5 cm swing height).
  - Torso tilt ~7°.
  - Hands move ~0.22 m/s relative to the torso while walking (natural counter-swing).

## Kept checkpoints

Top 5 by `arm_closed_pct`. 0 falls in all of them.

| Checkpoint | Arm closed % | Arm err (rad) | Yaw err | vz err | Height err low / mid / high (m) | Swing height (m) | Step length (m) | Torso tilt (°) | Hand speed idle / walk (m/s) |
|---|---|---|---|---|---|---|---|---|---|
| `model_321000` | 89.4 | 0.088 | 0.057 | 0.064 | 0.021 / 0.018 / 0.009 | 0.026 | 0.125 | 7.2 | 0.084 / 0.216 |
| `model_319500` | 89.4 | 0.088 | 0.055 | 0.061 | 0.022 / 0.018 / 0.008 | 0.024 | 0.121 | 7.0 | 0.084 / 0.202 |
| `model_317500` | 89.3 | 0.089 | 0.060 | 0.061 | 0.022 / 0.018 / 0.008 | 0.025 | 0.129 | 7.3 | 0.090 / 0.245 |
| `model_306000` | 89.2 | 0.090 | 0.057 | 0.062 | 0.022 / 0.017 / 0.007 | 0.027 | 0.129 | 6.9 | 0.091 / 0.301 |
| `model_320500` | 89.1 | 0.090 | 0.057 | 0.063 | 0.022 / 0.018 / 0.008 | 0.024 | 0.125 | 6.7 | 0.083 / 0.222 |

Recommended: `model_321000`.

## Folder layout

| Path | Contents |
|---|---|
| `model_<iter>.pt` | rsl_rl checkpoint (actor, critic, Adam state). Resume training or play from it. |
| `onnx/policy_<iter>.onnx` | Actor only, for deployment. Observation normalization is inside the graph. |
| `params/env.yaml`, `params/agent.yaml` | Env and PPO config dumped at the start of training. |
| `params/train_git.diff` | Commit and uncommitted diff the run was trained from. |
| `eval.csv` | `scripts/eval_wbc_arm.py` metrics for every checkpoint of the run, not only the kept ones. |

## Checkpoint structure (`model_<iter>.pt`)

`torch.load(path, weights_only=False)` returns a dict:

| Key | Contents |
|---|---|
| `actor_state_dict` | `SplitMLPModel` (`src/tasks/wbc_arm/rl/split_actor.py`) |
| `critic_state_dict` | MLP value function |
| `optimizer_state_dict` | Adam state for actor and critic |
| `iter` | Training iteration |
| `infos` | rsl_rl bookkeeping |

**Actor.** Two heads read the same normalized 113-D observation. Their outputs are concatenated into one 29-D Gaussian mean.

| Tensor | Shape | Notes |
|---|---|---|
| `obs_normalizer._mean/_var/_std/count` | (1, 113) | Running observation normalizer |
| `mlp.lower.{0,2,4,6}` | 113 → 512 → 256 → 128 → 12 | Legs: actions 0-11. ELU activations. |
| `mlp.upper.{0,2,4,6}` | 113 → 512 → 256 → 128 → 17 | Waist and arms: actions 12-28. ELU activations. |
| `distribution.std_param` | (29,) | Exploration std. Not used at inference. |

**Critic.** `obs_normalizer` (1, 128), then an MLP 128 → 512 → 256 → 128 → 1 with ELU activations.

## Inputs: actor observation (113-D, float32, no history)

The policy runs at 50 Hz: env dt 0.02 s, physics 0.005 s, decimation 4. Feed raw values; the `.pt` actor and the ONNX graph both normalize internally.

| Index | Term | Dim | Definition | Training noise (±, uniform) |
|---|---|---|---|---|
| 0-2 | `base_ang_vel` | 3 | Pelvis IMU gyro (rad/s) | 0.2 |
| 3-5 | `projected_gravity` | 3 | Unit gravity vector in the pelvis frame | 0.05 |
| 6-9 | `command` | 4 | [vx, vy (m/s, heading frame), wz (rad/s), vz (m/s)]. vz = clamp(kp·(h_target − h), ±0.5), and is 0 at the height limits. | 0 |
| 10-23 | `arm_command` | 14 | Per arm joint: clamp(kp·(q_target − q), ±0.5) rad/s | 0 |
| 24-25 | `phase` | 2 | sin, cos of 2π·(t mod 0.6 s)/0.6 s. Zero when \|v_xy\| + \|wz\| < 0.1. | 0 |
| 26-54 | `joint_pos` | 29 | q − q_default (rad) | 0.01 |
| 55-83 | `joint_vel` | 29 | q̇ (rad/s) | 1.5 |
| 84-112 | `actions` | 29 | Previous raw policy output | 0 |

Arm command gains: shoulder pitch/roll 3, shoulder yaw 4, elbow 4, wrists 6. Arm joint order (`arm_command`): left then right; each side is shoulder pitch, shoulder roll, shoulder yaw, elbow, wrist roll, wrist pitch, wrist yaw.

Training command ranges:
- vx −1 to 2 m/s, vy ±1 m/s, wz ±1 rad/s.
- Height target 0.50 to 0.78 m.
- Each arm is commanded with probability 0.35 per resample (every 3-8 s) to a uniform pose within the safe joint limits; otherwise it holds the default pose.

## Outputs: actions (29-D)

Joint position targets: `q_des = q_default + action_scale * a`. Joints track them with PD control (stiffness and damping are in the ONNX metadata). Actions are not clipped.

| Idx | Joint | Default q (rad) | Scale |
|---|---|---|---|
| 0 / 6 | left / right hip pitch | −0.312 | 0.548 |
| 1 / 7 | left / right hip roll | 0 | 0.351 |
| 2 / 8 | left / right hip yaw | 0 | 0.548 |
| 3 / 9 | left / right knee | 0.669 | 0.351 |
| 4 / 10 | left / right ankle pitch | −0.363 | 0.439 |
| 5 / 11 | left / right ankle roll | 0 | 0.439 |
| 12 | waist yaw | 0 | 0.548 |
| 13, 14 | waist roll, pitch | 0 | 0 (locked) |
| 15 / 22 | left / right shoulder pitch | 0.2 | 0.439 |
| 16 / 23 | left / right shoulder roll | 0.2 / −0.2 | 0.439 |
| 17 / 24 | left / right shoulder yaw | 0 | 0.439 |
| 18 / 25 | left / right elbow | 0.6 | 0.439 |
| 19-21 / 26-28 | left / right wrist roll, pitch, yaw | 0 | 0.439 |

`joint_pos`, `joint_vel` and `actions` in the observation use this same joint order.

**ONNX.** Input `obs` [1, 113], output `actions` [1, 29]. The metadata carries `joint_names`, `joint_stiffness`, `joint_damping`, `default_joint_pos`, `action_scale`, `observation_names` and `command_names`. Each export was checked against the PyTorch policy (max difference < 4e-6).

## Usage

```bash
# Viewer (arm sliders, hand force panel, telemetry)
python scripts/play.py Unitree-G1-Flat-WBC-ARM-Split --checkpoint-file checkpoints/2026-11-18_00-55-10_HeightPoseStd/model_<iter>.pt --viewer viser

# Resume training: copy the checkpoint into logs/rsl_rl/g1_wbc_split/<new_dir>/, then
python scripts/train.py Unitree-G1-Flat-WBC-ARM-Split --agent.load_run=<new_dir> --agent.load_checkpoint=model_<iter>.pt --agent.resume=True
```

Eval metrics (`eval.csv`, from `scripts/eval_wbc_arm.py`):
- `arm_closed_pct`: % of the initial arm error closed.
- `arm_err`: mean arm error (rad).
- `err_height_*`: height error per target band (low < 0.60 m, mid 0.60-0.70 m, high ≥ 0.70 m).
- `swing_height_m`: foot clearance while walking.
- `torso_tilt_deg`: torso tilt from vertical.
- `hand_speed_*`: palm speed relative to the torso.
