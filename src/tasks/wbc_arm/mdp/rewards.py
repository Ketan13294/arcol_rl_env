from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import BuiltinSensor, ContactSensor
from mjlab.utils.lab_api.math import quat_apply_inverse, yaw_quat
from mjlab.utils.lab_api.string import (
  resolve_matching_names_values,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")
_CONTACT_FORCE_THRESHOLD = 50.0  # N; shared by every foot-contact decision.


def _lin_vel_heading(asset: Entity) -> torch.Tensor:
  """Root linear velocity in the gravity-aligned heading frame (z is world z)."""
  return quat_apply_inverse(
    yaw_quat(asset.data.root_link_quat_w), asset.data.root_link_lin_vel_w
  )


def _feet_in_contact(sensor: ContactSensor, force_threshold: float) -> torch.Tensor:
  """Force-based foot contact [B, N]: a foot is planted when it carries > threshold."""
  assert sensor.data.force is not None
  return torch.norm(sensor.data.force, dim=-1) > force_threshold


def track_linear_velocity(
  env: ManagerBasedRlEnv,
  std: float,
  command_name: str,
  include_z: bool = False,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Reward for tracking the commanded base linear velocity.

  The commanded z velocity is assumed to be zero.
  """
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."
  actual = _lin_vel_heading(asset)
  xy_error = torch.sum(torch.square(command[:, :2] - actual[:, :2]), dim=1)
  z_error = torch.square(command[:, 3] - asset.data.root_link_lin_vel_w[:, 2])
  lin_vel_error = xy_error
  if include_z:
    lin_vel_error += 2.0 * z_error
  return torch.exp(-lin_vel_error / std**2)

def track_linear_velocity_z(
  env: ManagerBasedRlEnv,
  std: float,
  command_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Reward for tracking the commanded base z velocity.
  """
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."
  actual = asset.data.root_link_lin_vel_w
  lin_vel_error = torch.square(command[:, 3] - actual[:, 2])
  return torch.exp(-lin_vel_error / std**2)


def track_angular_velocity(
  env: ManagerBasedRlEnv,
  std: float,
  command_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Reward heading error for heading-controlled envs, angular velocity for others.

  The commanded xy angular velocities are assumed to be zero.
  """
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."
  actual = asset.data.root_link_ang_vel_b
  z_error = torch.square(command[:, 2] - actual[:, 2])
  xy_error = torch.sum(torch.square(actual[:, :2]), dim=1)
  ang_vel_error = z_error + (0.05 * xy_error)
  return torch.exp(-ang_vel_error / std**2)


def body_orientation_l2(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Reward flat base orientation (robot being upright).

  If asset_cfg has body_ids specified, computes the projected gravity
  for that specific body. Otherwise, uses the root link projected gravity.
  """
  asset: Entity = env.scene[asset_cfg.name]

  # If body_ids are specified, compute projected gravity for that body.
  if asset_cfg.body_ids:
    body_quat_w = asset.data.body_link_quat_w[:, asset_cfg.body_ids, :]  # [B, N, 4]
    body_quat_w = body_quat_w.squeeze(1)  # [B, 4]
    gravity_w = asset.data.gravity_vec_w  # [3]
    projected_gravity_b = quat_apply_inverse(body_quat_w, gravity_w)  # [B, 3]
    xy_squared = torch.sum(torch.square(projected_gravity_b[:, :2]), dim=1)
  else:
    # Use root link projected gravity.
    xy_squared = torch.sum(torch.square(asset.data.projected_gravity_b[:, :2]), dim=1)
  return xy_squared


def self_collision_cost(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  force_threshold: float = 10.0,
) -> torch.Tensor:
  """Penalize self-collisions.

  When the sensor provides force history (from ``history_length > 0``),
  counts substeps where any contact force exceeds *force_threshold*.
  Falls back to the instantaneous ``found`` count otherwise.
  """
  sensor: ContactSensor = env.scene[sensor_name]
  data = sensor.data
  if data.force_history is not None:
    # force_history: [B, N, H, 3]
    force_mag = torch.norm(data.force_history, dim=-1)  # [B, N, H]
    hit = (force_mag > force_threshold).any(dim=1)  # [B, H]
    return hit.sum(dim=-1).float()  # [B]
  assert data.found is not None
  return data.found.squeeze(-1)


def body_angular_velocity_penalty(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize excessive body angular velocities."""
  asset: Entity = env.scene[asset_cfg.name]
  ang_vel = asset.data.body_link_ang_vel_w[:, asset_cfg.body_ids, :]
  ang_vel = ang_vel.squeeze(1)
  ang_vel_xy = ang_vel[:, :2]  # Don't penalize z-angular velocity.
  return torch.sum(torch.square(ang_vel_xy), dim=1)


def angular_momentum_penalty(
  env: ManagerBasedRlEnv,
  sensor_name: str,
) -> torch.Tensor:
  """Penalize whole-body angular momentum to encourage natural arm swing."""
  angmom_sensor: BuiltinSensor = env.scene[sensor_name]
  angmom = angmom_sensor.data
  angmom_magnitude_sq = torch.sum(torch.square(angmom), dim=-1)
  angmom_magnitude = torch.sqrt(angmom_magnitude_sq)
  env.extras["log"]["Metrics/angular_momentum_mean"] = torch.mean(angmom_magnitude)
  return angmom_magnitude_sq


def undesired_velocity(
  env: ManagerBasedRlEnv,
  command_name: str,
  command_threshold: float = 0.1,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize undesired velocity components when command is zero."""
  asset: Entity = env.scene[asset_cfg.name]
  vel = _lin_vel_heading(asset)
  yaw_vel = asset.data.root_link_ang_vel_b[:, 2]
  vel_w = asset.data.root_link_lin_vel_w[:,:]
  actuals = torch.cat([vel[:, :2], yaw_vel.unsqueeze(-1)], dim=-1)

  commands = env.command_manager.get_command(command_name)
  if commands is None:
    return torch.zeros(env.num_envs, device=env.device)
  
  # Penalize residual x/y velocity and yaw rate when their commands are near zero.
  # Restored from run 2026-08-29_20-12-33: z is penalized 1x (not 4x) so the
  # height P-controller's small commands near the target are not over-penalized.
  # Frames: xy in the heading frame, yaw rate in body frame, z in world frame.
  xy_yaw_mask = ((torch.norm(commands[:, :2], dim=-1) + torch.abs(commands[:, 2])) < command_threshold).float()
  xy_yaw_penalty = torch.norm(actuals[:, :3], dim=-1) * xy_yaw_mask

  z_mask = (torch.abs(commands[:, 3]) < command_threshold).float()
  z_penalty = torch.abs(vel_w[:, 2]) * z_mask

  return 2.0 * xy_yaw_penalty + z_penalty

def undesired_stepping(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  command_name: str,
  command_threshold: float = 0.1,
  contact_force_threshold: float = _CONTACT_FORCE_THRESHOLD,
) -> torch.Tensor:
  """Penalize undesired stepping behavior."""
  sensor: ContactSensor = env.scene[sensor_name]

  no_contact = torch.sum(~_feet_in_contact(sensor, contact_force_threshold), dim=-1)
  commands = env.command_manager.get_command(command_name)

  # Penalize stepping when the command is near zero.
  mask = ((torch.norm(commands[:, :2],dim=-1) + torch.abs(commands[:, 2])) < command_threshold).float()
  penalty = no_contact * mask
  return penalty


def feet_air_time(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  threshold: float = 0.4,
  command_name: str | None = None,
  command_threshold: float = 0.1,
) -> torch.Tensor:
  """Reward feet air time."""
  sensor: ContactSensor = env.scene[sensor_name]
  sensor_data = sensor.data
  air_time = sensor_data.current_air_time
  contact_time = sensor_data.current_contact_time
  in_contact = contact_time > 0.0
  in_mode_time = torch.where(in_contact, contact_time, air_time)
  single_stance = torch.mean(in_contact.float(), dim=1) == 0.5
  mode_time = torch.min(torch.where(single_stance.unsqueeze(-1), in_mode_time, 0.0), dim=1)[0]
  error = torch.abs(mode_time - threshold)
  reward = torch.clamp(threshold - error, min=0.0)
  if command_name is not None:
    command = env.command_manager.get_command(command_name)
    if command is not None:
      linear_norm = torch.norm(command[:, :2], dim=1)
      angular_norm = torch.abs(command[:, 2])
      total_command = linear_norm + angular_norm
      scale = (total_command > command_threshold).float()
      reward *= scale
  return reward


def feet_clearance(
  env: ManagerBasedRlEnv,
  target_height: float,
  command_name: str | None = None,
  command_threshold: float = 0.1,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize deviation from target clearance height, weighted by foot velocity."""
  asset: Entity = env.scene[asset_cfg.name]
  foot_z = asset.data.site_pos_w[:, asset_cfg.site_ids, 2]  # [B, N]
  foot_vel_xy = asset.data.site_lin_vel_w[:, asset_cfg.site_ids, :2]  # [B, N, 2]
  vel_norm = torch.norm(foot_vel_xy, dim=-1)  # [B, N]
  delta = torch.abs(foot_z - target_height)  # [B, N]
  cost = torch.sum(delta * vel_norm, dim=1)  # [B]
  if command_name is not None:
    command = env.command_manager.get_command(command_name)
    if command is not None:
      linear_norm = torch.norm(command[:, :2], dim=1)
      angular_norm = torch.abs(command[:, 2])
      total_command = linear_norm + angular_norm
      active = (total_command > command_threshold).float()
      cost = cost * active
  return cost


def feet_gait(
        env: ManagerBasedRlEnv,
        period: float,
        offset: list[float],
        threshold: float,
        command_threshold: float,
        command_name: str,
        sensor_name: str,
        contact_force_threshold: float = _CONTACT_FORCE_THRESHOLD,
) -> torch.Tensor:
    sensor: ContactSensor = env.scene[sensor_name]
    is_contact = _feet_in_contact(sensor, contact_force_threshold)
    global_phase = ((env.episode_length_buf * env.step_dt) / period).unsqueeze(1)
    offsets = torch.as_tensor(offset, device=env.device, dtype=global_phase.dtype).view(1, -1)
    leg_phase = (global_phase + offsets) % 1.0
    is_stance = (leg_phase < threshold)
    reward = (is_stance == is_contact).float().mean(dim=1)
    if command_name is not None:
        command = env.command_manager.get_command(command_name)
        if command is not None:
            linear_norm = torch.norm(command[:, :2], dim=1)
            angular_norm = torch.abs(command[:, 2])
            total_command = linear_norm + angular_norm
            active = total_command > command_threshold
            # Below the xy/yaw threshold (standing or height-only commands) the
            # desired gait is double stance: reward feet in contact, not the clock.
            stand_reward = is_contact.float().mean(dim=1)
            reward = torch.where(active, reward, stand_reward)
    return reward


class feet_swing_height:
  """Penalize deviation from target swing height, evaluated at landing."""

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    self.sensor_name = cfg.params["sensor_name"]
    self.site_names = cfg.params["asset_cfg"].site_names
    self.peak_heights = torch.zeros(
      (env.num_envs, len(self.site_names)), device=env.device, dtype=torch.float32
    )
    self.step_dt = env.step_dt

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    sensor_name: str,
    target_height: float,
    command_name: str,
    command_threshold: float,
    asset_cfg: SceneEntityCfg,
  ) -> torch.Tensor:
    asset: Entity = env.scene[asset_cfg.name]
    contact_sensor: ContactSensor = env.scene[sensor_name]
    command = env.command_manager.get_command(command_name)
    assert command is not None
    foot_heights = asset.data.site_pos_w[:, asset_cfg.site_ids, 2]
    in_air = contact_sensor.data.found == 0
    self.peak_heights = torch.where(
      in_air,
      torch.maximum(self.peak_heights, foot_heights),
      self.peak_heights,
    )
    first_contact = contact_sensor.compute_first_contact(dt=self.step_dt)
    linear_norm = torch.norm(command[:, :2], dim=1)
    angular_norm = torch.abs(command[:, 2])
    total_command = linear_norm + angular_norm
    active = (total_command > command_threshold).float()
    error = self.peak_heights / target_height - 1.0
    cost = torch.sum(torch.square(error) * first_contact.float(), dim=1) * active
    num_landings = torch.sum(first_contact.float())
    peak_heights_at_landing = self.peak_heights * first_contact.float()
    mean_peak_height = torch.sum(peak_heights_at_landing) / torch.clamp(
      num_landings, min=1
    )
    env.extras["log"]["Metrics/peak_height_mean"] = mean_peak_height
    self.peak_heights = torch.where(
      first_contact,
      torch.zeros_like(self.peak_heights),
      self.peak_heights,
    )
    return cost


def feet_slip(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  command_name: str,
  command_threshold: float = 0.01,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize foot sliding (xy velocity while in contact).

  Always active: feet in contact must not slide while walking, standing or
  changing height. The command args are kept for config compatibility.
  """
  del command_name, command_threshold  # Unused.
  asset: Entity = env.scene[asset_cfg.name]
  contact_sensor: ContactSensor = env.scene[sensor_name]
  active = 1.0
  assert contact_sensor.data.found is not None
  in_contact = (contact_sensor.data.found > 0).float()  # [B, N]
  foot_vel_xy = asset.data.site_lin_vel_w[:, asset_cfg.site_ids, :2]  # [B, N, 2]
  vel_xy_norm = torch.norm(foot_vel_xy, dim=-1)  # [B, N]
  vel_xy_norm_sq = torch.square(vel_xy_norm)  # [B, N]
  cost = torch.sum(vel_xy_norm_sq * in_contact, dim=1) * active
  num_in_contact = torch.sum(in_contact)
  mean_slip_vel = torch.sum(vel_xy_norm * in_contact) / torch.clamp(
    num_in_contact, min=1
  )
  env.extras["log"]["Metrics/slip_velocity_mean"] = mean_slip_vel
  return cost


def soft_landing(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  command_name: str | None = None,
  command_threshold: float = 0.05,
) -> torch.Tensor:
  """Penalize high impact forces at landing to encourage soft footfalls."""
  contact_sensor: ContactSensor = env.scene[sensor_name]
  sensor_data = contact_sensor.data
  assert sensor_data.force is not None
  forces = sensor_data.force  # [B, N, 3]
  force_magnitude = torch.norm(forces, dim=-1)  # [B, N]
  first_contact = contact_sensor.compute_first_contact(dt=env.step_dt)  # [B, N]
  landing_impact = force_magnitude * first_contact.float()  # [B, N]
  cost = torch.sum(landing_impact, dim=1)  # [B]
  num_landings = torch.sum(first_contact.float())
  mean_landing_force = torch.sum(landing_impact) / torch.clamp(num_landings, min=1)
  env.extras["log"]["Metrics/landing_force_mean"] = mean_landing_force
  if command_name is not None:
    command = env.command_manager.get_command(command_name)
    if command is not None:
      linear_norm = torch.norm(command[:, :2], dim=1)
      angular_norm = torch.abs(command[:, 2])
      total_command = linear_norm + angular_norm
      active = (total_command > command_threshold).float()
      cost = cost * active
  return cost


class variable_posture:
  """Penalize deviation from default pose with speed-dependent tolerance.

  Uses per-joint standard deviations to control how much each joint can deviate
  from default pose. Smaller std = stricter (less deviation allowed), larger
  std = more forgiving. The reward is: exp(-mean(error² / std²))

  Three speed regimes (based on linear + angular command velocity):
    - std_standing (speed < walking_threshold): Tight tolerance for holding pose.
    - std_walking (walking_threshold <= speed < running_threshold): Moderate.
    - std_running (speed >= running_threshold): Loose tolerance for large motion.

  Tune std values per joint based on how much motion that joint needs at each
  speed. Map joint name patterns to std values, e.g. {".*knee.*": 0.35}.

  The regime std is then scaled by the height target, piecewise linear in two
  segments: 1 at rest height, std_scale_low at the lowest target and
  std_scale_high at the highest. Otherwise a held crouch is scored like a bad
  standing pose and the policy drifts back up.
  """

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    asset: Entity = env.scene[cfg.params["asset_cfg"].name]
    default_joint_pos = asset.data.default_joint_pos
    assert default_joint_pos is not None
    self.default_joint_pos = default_joint_pos

    _, joint_names = asset.find_joints(cfg.params["asset_cfg"].joint_names)

    _, _, std_standing = resolve_matching_names_values(
      data=cfg.params["std_standing"],
      list_of_strings=joint_names,
    )
    self.std_standing = torch.tensor(
      std_standing, device=env.device, dtype=torch.float32
    )

    _, _, std_height = resolve_matching_names_values(
      data=cfg.params["std_height"],
      list_of_strings=joint_names,
    )
    self.std_height = torch.tensor(std_height, device=env.device, dtype=torch.float32)

    _, _, std_walking = resolve_matching_names_values(
      data=cfg.params["std_walking"],
      list_of_strings=joint_names,
    )
    self.std_walking = torch.tensor(std_walking, device=env.device, dtype=torch.float32)

    _, _, std_running = resolve_matching_names_values(
      data=cfg.params["std_running"],
      list_of_strings=joint_names,
    )
    self.std_running = torch.tensor(std_running, device=env.device, dtype=torch.float32)

    def scale(key: str) -> torch.Tensor:
      out = torch.ones(len(joint_names), device=env.device)
      if data := cfg.params.get(key):
        ids, _, values = resolve_matching_names_values(data, joint_names)
        out[ids] = torch.tensor(values, device=env.device)
      return out

    self.scale_low = scale("std_scale_low")
    self.scale_high = scale("std_scale_high")
    twist = env.command_manager.get_term(cfg.params["command_name"])
    self.h_low, self.h_high = twist.cfg.ranges.lin_pos_z
    self.h_rest = twist.cfg.rest_height

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    std_standing,
    std_height,
    std_walking,
    std_running,
    asset_cfg: SceneEntityCfg,
    command_name: str,
    height_threshold: float = 0.1,
    walking_threshold: float = 0.5,
    running_threshold: float = 1.5,
    std_scale_low: dict | None = None,
    std_scale_high: dict | None = None,
  ) -> torch.Tensor:
    del std_height, std_standing, std_walking, std_running, std_scale_low, std_scale_high  # Unused.

    asset: Entity = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    assert command is not None

    linear_speed = torch.norm(command[:, :2], dim=1)
    angular_speed = torch.abs(command[:, 2])
    height_speed = torch.abs(command[:, 3])
    total_speed = linear_speed + angular_speed

    # Mutually exclusive regimes: standing, height change, walking, running.
    height_mask = ((height_speed > height_threshold) & (total_speed < walking_threshold)).float()
    standing_mask = ((height_speed <= height_threshold) & (total_speed < walking_threshold)).float()
    walking_mask = (
      (total_speed >= walking_threshold) & (total_speed < running_threshold)
    ).float()
    running_mask = (total_speed >= running_threshold).float()

    std = (
      self.std_standing * standing_mask.unsqueeze(1)
      + self.std_height * height_mask.unsqueeze(1)
      + self.std_walking * walking_mask.unsqueeze(1)
      + self.std_running * running_mask.unsqueeze(1)
    )
    h = env.command_manager.get_term(command_name).height_target.unsqueeze(1)
    down = ((self.h_rest - h) / (self.h_rest - self.h_low)).clamp(0.0, 1.0)
    up = ((h - self.h_rest) / (self.h_high - self.h_rest)).clamp(0.0, 1.0)
    std = std * (1.0 + down * (self.scale_low - 1.0) + up * (self.scale_high - 1.0))

    current_joint_pos = asset.data.joint_pos[:, asset_cfg.joint_ids]
    desired_joint_pos = self.default_joint_pos[:, asset_cfg.joint_ids]
    error_squared = torch.square(current_joint_pos - desired_joint_pos)

    return torch.exp(-torch.mean(error_squared / (std**2), dim=1))

def stand_still(
        env: ManagerBasedRlEnv,
        command_name: str,
        command_threshold: float = 0.1,
        asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
    asset: Entity = env.scene[asset_cfg.name]
    diff_angle = asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    reward = torch.sum(torch.square(diff_angle), dim=1)
    if command_name is not None:
        command = env.command_manager.get_command(command_name)
        if command is not None:
            linear_norm = torch.norm(command[:, :2], dim=-1)
            angular_norm = torch.abs(command[:, 2])
            z_norm = torch.abs(command[:, 3])
            total_command = linear_norm + angular_norm
            # scale = (total_command <= command_threshold).float()
            scale = ((total_command <= command_threshold) & (z_norm <= command_threshold)).float()
            reward *= scale
    return reward

def stand_still_upper(
        env: ManagerBasedRlEnv,
        command_name: str,
        command_threshold: float = 0.1,
        asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
    asset: Entity = env.scene[asset_cfg.name]
    diff_angle = asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    reward = torch.sum(torch.square(diff_angle), dim=1)
    return reward


##
# Arm command rewards.
##


def track_arm_joint_vel(
  env: ManagerBasedRlEnv,
  command_name: str,
  std: float,
) -> torch.Tensor:
  """Reward tracking of the arm joint velocity command (all arm joints)."""
  command_term = env.command_manager.get_term(command_name)
  asset: Entity = command_term.robot
  if command_term.num_arm_joints == 0:
    return torch.zeros(env.num_envs, device=env.device)
  qd = asset.data.joint_vel[:, command_term.arm_joint_ids]
  error_sq = torch.mean(torch.square(qd - command_term.arm_command), dim=-1)
  return torch.exp(-error_sq / std**2)


def arm_joint_weights(names: list[str], joint_weights: dict[str, float] | None, device) -> torch.Tensor:
  """Per-joint weights (default 1), normalized to mean 1 so the kernel std keeps its meaning."""
  w = torch.ones(len(names), device=device)
  if joint_weights:
    ids, _, values = resolve_matching_names_values(joint_weights, names)
    w[ids] = torch.tensor(values, device=device)
  return w / w.mean()


class track_arm_joint_pos:
  """Gaussian kernel on the weighted mean squared arm joint position error to the arm target."""

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    names = env.command_manager.get_term(cfg.params["command_name"]).arm_joint_names
    self.weights = arm_joint_weights(names, cfg.params.get("joint_weights"), env.device)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    command_name: str,
    std: float,
    joint_weights: dict[str, float] | None = None,
  ) -> torch.Tensor:
    del joint_weights  # Resolved in __init__.
    command_term = env.command_manager.get_term(command_name)
    if command_term.num_arm_joints == 0:
      return torch.zeros(env.num_envs, device=env.device)
    q = command_term.robot.data.joint_pos[:, command_term.arm_joint_ids]
    err_sq = torch.mean(self.weights * torch.square(command_term.arm_q_target - q), dim=-1)
    return torch.exp(-err_sq / std**2)


# Action-space terms index actions by actuator id; this assumes the joint position
# action term spans all robot actuators (actuator_names=(".*",)) in entity order.
def arm_action_rate_penalty(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize rapid changes in arm control actions to enforce smooth trajectories."""
  current_action = env.action_manager.action[:, asset_cfg.actuator_ids]
  prev_action = env.action_manager.prev_action[:, asset_cfg.actuator_ids]
  return torch.sum(torch.square(current_action - prev_action), dim=-1)


def arm_action_acc_penalty(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize arm action second differences (jerk/jitter) for clean motor execution."""
  curr_action = env.action_manager.action[:, asset_cfg.actuator_ids]
  prev_action = env.action_manager.prev_action[:, asset_cfg.actuator_ids]
  prev2_action = env.action_manager.prev_prev_action[:, asset_cfg.actuator_ids]
  action_acc = curr_action - 2.0 * prev_action + prev2_action
  return torch.sum(torch.square(action_acc), dim=-1)


def arm_side_mask(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """[2, J] mask of arm joints per side; rows are left, right."""
  names = env.command_manager.get_term(command_name).arm_joint_names
  return torch.tensor([[n.startswith(side) for n in names] for side in ("left", "right")], device=env.device)


def arm_joints_holding(env: ManagerBasedRlEnv, command_name: str, command_threshold: float) -> torch.Tensor:
  """[B, J]: the joint's P-controlled arm velocity command is below command_threshold."""
  return env.command_manager.get_term(command_name).arm_command.abs() < command_threshold


def arm_joint_vel_penalty(
  env: ManagerBasedRlEnv,
  command_name: str,
  command_threshold: float = 0.05,
) -> torch.Tensor:
  """Penalize arm joint velocities on joints whose commanded velocity is ~0 (holding)."""
  command_term = env.command_manager.get_term(command_name)
  qd = command_term.robot.data.joint_vel[:, command_term.arm_joint_ids]
  holding = arm_joints_holding(env, command_name, command_threshold)
  return torch.sum(torch.square(qd) * holding, dim=-1)


class palm_vel_torso_penalty:
  """Penalize palm speed relative to the torso on arms with no target (target = default pose)."""

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    # Rows follow the palm site order: left, right.
    self.side_mask = arm_side_mask(env, cfg.params["command_name"])

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    command_name: str,
    max_speed: float,
    asset_cfg: SceneEntityCfg,
  ) -> torch.Tensor:
    asset: Entity = env.scene[asset_cfg.name]
    torso = asset_cfg.body_ids[0]
    r = asset.data.site_pos_w[:, asset_cfg.site_ids] - asset.data.body_link_pos_w[:, torso, None]
    w = asset.data.body_link_ang_vel_w[:, torso, None].expand_as(r)
    v_torso = asset.data.body_link_lin_vel_w[:, torso, None] + torch.cross(w, r, dim=-1)
    # Speed is frame-invariant once the torso's own motion is removed. The clamp keeps
    # the penalty bounded so it can never make falling early pay off.
    speed = (asset.data.site_lin_vel_w[:, asset_cfg.site_ids] - v_torso).norm(dim=-1).clamp(max=max_speed)
    # Gate on the sampled target, not on arm state: state gates were gamed by parking a
    # joint just outside the holding band.
    term = env.command_manager.get_term(command_name)
    off = term.arm_q_target != term.default_arm_q
    idle = ~(off[:, None] & self.side_mask).any(-1)
    return torch.sum(speed.square() * idle, dim=-1)


def arm_joint_acc_penalty(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize high arm joint accelerations to reduce strain on wrist/elbow motors."""
  asset: Entity = env.scene[asset_cfg.name]
  return torch.sum(torch.square(asset.data.joint_acc[:, asset_cfg.joint_ids]), dim=-1)


def arm_torque_penalty(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize arm actuator forces to limit motor heating."""
  asset: Entity = env.scene[asset_cfg.name]
  return torch.sum(torch.square(asset.data.actuator_force[:, asset_cfg.actuator_ids]), dim=-1)


def arm_joint_limits_penalty(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  threshold: float = 0.85,
) -> torch.Tensor:
  """Penalize arm joint positions beyond `threshold` of their half-range from center."""
  asset: Entity = env.scene[asset_cfg.name]
  current_q = asset.data.joint_pos[:, asset_cfg.joint_ids]
  limits = asset.data.joint_pos_limits[:, asset_cfg.joint_ids]
  q_center = (limits[..., 1] + limits[..., 0]) / 2.0
  q_half_range = (limits[..., 1] - limits[..., 0]) / 2.0
  normalized_pos = torch.abs((current_q - q_center) / q_half_range)
  out_of_bounds = torch.clamp(normalized_pos - threshold, min=0.0)
  return torch.sum(torch.square(out_of_bounds), dim=-1)
