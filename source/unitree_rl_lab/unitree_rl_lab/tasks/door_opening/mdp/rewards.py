"""Stage-based reward functions for the B2W+Z1 door-opening task.

Stage progression (computed from physical state each step):
    0 — Approach door
    1 — Pre-grasp (arm reaching toward handle)
    2 — Grasp (gripper closing on handle)
    3 — Open door (depress handle + push hinge)
    4 — Swing door wide open
    5 — Pass through doorway

All reward functions follow the standard Isaac Lab signature::

    def reward_fn(env, ..., **params) -> torch.Tensor:  # shape (num_envs,)
"""

from __future__ import annotations

import math
import torch
from typing import TYPE_CHECKING

from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


# ===================================================================
# Stage computation
# ===================================================================

# Thresholds for stage transitions
_DIST_TO_DOOR_STAGE1 = 1.0          # m — close enough to start reaching
_DIST_EE_HANDLE_STAGE2 = 0.10       # m — EE near handle
_GRIPPER_CLOSED_THRESHOLD = -0.8     # rad — jointGripper angle when closed
_HANDLE_DEPRESSED_THRESHOLD = -0.5   # rad — handle pressed down
_HINGE_MOVING_THRESHOLD = 0.1        # rad — hinge started opening
_HINGE_WIDE_OPEN = 1.0              # rad (~57 deg) — door wide open


def _resolve_idx(art: Articulation, name: str, cache: dict, key: str, kind: str = "joint") -> int:
    """Look up and cache a joint or body index by name."""
    if key not in cache:
        names = art.data.joint_names if kind == "joint" else art.data.body_names
        cache[key] = names.index(name)
    return cache[key]


def _compute_stage(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Compute the current stage index for every environment.

    Result is cached on ``env._door_stage`` and invalidated each step
    by checking ``env._door_stage_step``.
    """
    step = env.common_step_counter
    if hasattr(env, "_door_stage_step") and env._door_stage_step == step:
        return env._door_stage

    robot: Articulation = env.scene["robot"]
    door: Articulation = env.scene["door"]

    if not hasattr(env, "_door_reward_cache"):
        env._door_reward_cache = {}
    c = env._door_reward_cache

    hinge_idx = _resolve_idx(door, "door_hinge_joint", c, "hinge_j")
    handle_idx = _resolve_idx(door, "handle_joint", c, "handle_j")
    gripper_j_idx = _resolve_idx(robot, "jointGripper", c, "gripper_j")
    ee_b_idx = _resolve_idx(robot, "link06", c, "ee_b", kind="body")
    handle_b_idx = _resolve_idx(door, "handle", c, "handle_b", kind="body")

    hinge_angle = door.data.joint_pos[:, hinge_idx]
    handle_angle = door.data.joint_pos[:, handle_idx]
    gripper_angle = robot.data.joint_pos[:, gripper_j_idx]

    dist_to_door = torch.norm(
        robot.data.root_pos_w[:, :2] - door.data.root_pos_w[:, :2], dim=-1
    )
    dist_ee_handle = torch.norm(
        robot.data.body_pos_w[:, ee_b_idx, :] - door.data.body_pos_w[:, handle_b_idx, :], dim=-1
    )

    stage = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)
    stage = torch.where(dist_to_door < _DIST_TO_DOOR_STAGE1, torch.ones_like(stage), stage)
    stage = torch.where((stage >= 1) & (dist_ee_handle < _DIST_EE_HANDLE_STAGE2), torch.full_like(stage, 2), stage)
    stage = torch.where((stage >= 2) & (gripper_angle < _GRIPPER_CLOSED_THRESHOLD), torch.full_like(stage, 3), stage)
    stage = torch.where(
        (stage >= 3) & (handle_angle < _HANDLE_DEPRESSED_THRESHOLD) & (hinge_angle > _HINGE_MOVING_THRESHOLD),
        torch.full_like(stage, 4),
        stage,
    )
    stage = torch.where((stage >= 4) & (hinge_angle > _HINGE_WIDE_OPEN), torch.full_like(stage, 5), stage)

    env._door_stage = stage
    env._door_stage_step = step
    return stage


def _stage_mask(env: ManagerBasedRLEnv, lo: int, hi: int) -> torch.Tensor:
    """Return a float mask that is 1.0 where the current stage is in [lo, hi]."""
    stage = _compute_stage(env)
    return ((stage >= lo) & (stage <= hi)).float()


# ===================================================================
# Always-on rewards
# ===================================================================


def stage_progress(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Reward equal to the current stage index (0-5)."""
    return _compute_stage(env).float()


def task_completion(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Binary bonus when the task reaches stage 5."""
    return (_compute_stage(env) >= 5).float()


# ===================================================================
# Stage 0 — Approach door
# ===================================================================


def drive_toward_door(
    env: ManagerBasedRLEnv,
    std: float = 0.5,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    door_cfg: SceneEntityCfg = SceneEntityCfg("door"),
) -> torch.Tensor:
    """Gaussian reward for reducing XY distance to the door. Active in stage 0."""
    robot: Articulation = env.scene[robot_cfg.name]
    door: Articulation = env.scene[door_cfg.name]
    dist = torch.norm(robot.data.root_pos_w[:, :2] - door.data.root_pos_w[:, :2], dim=-1)
    reward = torch.exp(-dist**2 / (2.0 * std**2))
    return reward * _stage_mask(env, 0, 0)


def face_door(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    door_cfg: SceneEntityCfg = SceneEntityCfg("door"),
) -> torch.Tensor:
    """Reward for the robot facing the door (cosine of heading error). Active stages 0-2."""
    robot: Articulation = env.scene[robot_cfg.name]
    door: Articulation = env.scene[door_cfg.name]

    try:
        from isaaclab.utils.math import quat_apply
    except ImportError:
        from isaaclab.utils.math import quat_rotate as quat_apply

    fwd_local = torch.tensor([[1.0, 0.0, 0.0]], device=env.device).expand(env.num_envs, -1)
    fwd_w = quat_apply(robot.data.root_quat_w, fwd_local)

    to_door = door.data.root_pos_w[:, :2] - robot.data.root_pos_w[:, :2]
    to_door_norm = torch.norm(to_door, dim=-1, keepdim=True).clamp(min=1e-6)
    to_door_unit = to_door / to_door_norm

    cos_angle = fwd_w[:, 0] * to_door_unit[:, 0] + fwd_w[:, 1] * to_door_unit[:, 1]
    return cos_angle.clamp(min=0.0) * _stage_mask(env, 0, 2)


def arm_home_pose(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names=["joint[1-6]", "jointGripper"]),
) -> torch.Tensor:
    """Penalise arm deviation from default pose. Active in stage 0 (keep arm tucked while driving)."""
    asset: Articulation = env.scene[asset_cfg.name]
    diff = asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    return torch.sum(torch.abs(diff), dim=-1) * _stage_mask(env, 0, 0)


# ===================================================================
# Stage 1 — Pre-grasp
# ===================================================================


def ee_to_handle_dist(
    env: ManagerBasedRLEnv,
    std: float = 0.15,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    door_cfg: SceneEntityCfg = SceneEntityCfg("door"),
    ee_body_name: str = "link06",
    handle_body_name: str = "handle",
) -> torch.Tensor:
    """Gaussian reward for end-effector proximity to the handle. Active stages 1-4."""
    robot: Articulation = env.scene[robot_cfg.name]
    door: Articulation = env.scene[door_cfg.name]

    if not hasattr(env, "_door_reward_cache"):
        env._door_reward_cache = {}
    c = env._door_reward_cache
    ee_idx = _resolve_idx(robot, ee_body_name, c, "ee_b", kind="body")
    handle_idx = _resolve_idx(door, handle_body_name, c, "handle_b", kind="body")

    dist = torch.norm(
        robot.data.body_pos_w[:, ee_idx, :] - door.data.body_pos_w[:, handle_idx, :], dim=-1
    )
    reward = torch.exp(-dist**2 / (2.0 * std**2))
    return reward * _stage_mask(env, 1, 4)


def base_stability(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalise base XY velocity during manipulation (stages 1-3)."""
    asset: Articulation = env.scene[asset_cfg.name]
    vel_xy_sq = torch.sum(asset.data.root_lin_vel_b[:, :2] ** 2, dim=-1)
    return vel_xy_sq * _stage_mask(env, 1, 3)


def manipulation_stand_still(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalise base linear and angular velocity during pre-grasp + grasp (stages 1-2).

    Stronger version of ``base_stability``: also penalises yaw rate so the robot
    cannot pivot in place while reaching for the handle.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    lin_vel_sq = torch.sum(asset.data.root_lin_vel_b[:, :2] ** 2, dim=-1)
    yaw_rate_sq = asset.data.root_ang_vel_b[:, 2] ** 2
    return (lin_vel_sq + yaw_rate_sq) * _stage_mask(env, 1, 2)


def wheel_brake(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names=[".*_foot_joint"]),
) -> torch.Tensor:
    """Penalise wheel rotation during manipulation (stages 1-3)."""
    asset: Articulation = env.scene[asset_cfg.name]
    wheel_vel_sq = torch.sum(asset.data.joint_vel[:, asset_cfg.joint_ids] ** 2, dim=-1)
    return wheel_vel_sq * _stage_mask(env, 1, 3)


# ===================================================================
# Stage 2 — Grasp
# ===================================================================


def gripper_close(
    env: ManagerBasedRLEnv,
    target_angle: float = -1.4,
    std: float = 0.3,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names=["jointGripper"]),
) -> torch.Tensor:
    """Reward gripper closing toward *target_angle* when near the handle. Active stages 2-4."""
    asset: Articulation = env.scene[asset_cfg.name]
    gripper_pos = asset.data.joint_pos[:, asset_cfg.joint_ids].squeeze(-1)
    error = torch.abs(gripper_pos - target_angle)
    reward = torch.exp(-error**2 / (2.0 * std**2))
    return reward * _stage_mask(env, 2, 4)


def grasp_force(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("door_contact_forces", body_names=["handle"]),
) -> torch.Tensor:
    """Reward contact force on the door handle (indicates grip). Active stages 2-4."""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    forces = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, :]  # (N, 1, 3)
    force_mag = torch.norm(forces, dim=-1).sum(dim=-1)  # (N,)
    return force_mag.clamp(max=20.0) * _stage_mask(env, 2, 4)


# ===================================================================
# Stage 3 — Open door (depress handle + push hinge)
# ===================================================================


def push_handle(
    env: ManagerBasedRLEnv,
    door_cfg: SceneEntityCfg = SceneEntityCfg("door"),
) -> torch.Tensor:
    """Reward for depressing the door handle. Active in stage 3.

    reward = handle_velocity (toward depression) + normalised handle angle
    """
    door: Articulation = env.scene[door_cfg.name]
    if not hasattr(env, "_door_reward_cache"):
        env._door_reward_cache = {}
    c = env._door_reward_cache
    handle_idx = _resolve_idx(door, "handle_joint", c, "handle_j")

    handle_angle = door.data.joint_pos[:, handle_idx]     # negative when depressed
    handle_vel = door.data.joint_vel[:, handle_idx]        # negative when depressing

    # handle goes from ~-0.087 (rest) to ~-1.047 (fully depressed)
    # normalise depression progress to [0, 1]
    depression_progress = torch.clamp(-handle_angle, 0.0, math.radians(60)) / math.radians(60)
    reward = -handle_vel + depression_progress  # negative vel = depressing = positive reward
    return reward.clamp(min=0.0) * _stage_mask(env, 3, 3)


def push_hinge(
    env: ManagerBasedRLEnv,
    door_cfg: SceneEntityCfg = SceneEntityCfg("door"),
) -> torch.Tensor:
    """Reward for opening the door hinge. Active stages 3-4.

    reward = 10 * hinge_velocity + normalised hinge angle
    """
    door: Articulation = env.scene[door_cfg.name]
    if not hasattr(env, "_door_reward_cache"):
        env._door_reward_cache = {}
    c = env._door_reward_cache
    hinge_idx = _resolve_idx(door, "door_hinge_joint", c, "hinge_j")

    hinge_angle = door.data.joint_pos[:, hinge_idx]
    hinge_vel = door.data.joint_vel[:, hinge_idx]

    angle_progress = torch.clamp(hinge_angle, 0.0, math.radians(90)) / math.radians(90)
    reward = 10.0 * hinge_vel.clamp(min=0.0) + angle_progress
    return reward * _stage_mask(env, 3, 4)


# ===================================================================
# Stage 4-5 — Swing door open & pass through
# ===================================================================


def release_handle(
    env: ManagerBasedRLEnv,
    door_cfg: SceneEntityCfg = SceneEntityCfg("door"),
) -> torch.Tensor:
    """Reward for letting the handle return to rest. Active stages 4-5."""
    door: Articulation = env.scene[door_cfg.name]
    if not hasattr(env, "_door_reward_cache"):
        env._door_reward_cache = {}
    c = env._door_reward_cache
    handle_idx = _resolve_idx(door, "handle_joint", c, "handle_j")

    handle_angle = door.data.joint_pos[:, handle_idx]
    handle_vel = door.data.joint_vel[:, handle_idx]

    # handle_angle is negative; closer to 0 means more returned
    return_progress = (math.radians(60) + handle_angle).clamp(min=0.0) / math.radians(60)
    reward = handle_vel.clamp(min=0.0) + return_progress  # positive vel = returning
    return reward * _stage_mask(env, 4, 5)


def drive_through(
    env: ManagerBasedRLEnv,
    std: float = 0.3,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    door_cfg: SceneEntityCfg = SceneEntityCfg("door"),
) -> torch.Tensor:
    """Reward for driving through the doorway. Active stages 4-5.

    The target is ~1.0m past the door position in the door's forward (X) direction.
    """
    robot: Articulation = env.scene[robot_cfg.name]
    door: Articulation = env.scene[door_cfg.name]

    # Target: 1.0m past the door in X
    target_pos = door.data.root_pos_w[:, :2].clone()
    target_pos[:, 0] += 1.0

    dist = torch.norm(robot.data.root_pos_w[:, :2] - target_pos, dim=-1)
    # Also reward forward velocity toward target
    vel_toward = robot.data.root_lin_vel_b[:, 0].clamp(min=0.0)
    reward = torch.exp(-dist**2 / (2.0 * std**2)) + 0.3 * vel_toward
    return reward * _stage_mask(env, 4, 5)


# ===================================================================
# Generic penalties (always active)
# ===================================================================


def door_frame_contact(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces"),
    door_cfg: SceneEntityCfg = SceneEntityCfg("door"),
    door_frame_body: str = "doorframe",
) -> torch.Tensor:
    """Penalise robot contact forces on the door frame."""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    door: Articulation = env.scene[door_cfg.name]

    if not hasattr(env, "_door_reward_cache"):
        env._door_reward_cache = {}
    c = env._door_reward_cache

    # We use the door contact sensor to detect forces on the frame
    door_contact: ContactSensor = env.scene.sensors["door_contact_forces"]
    frame_idx = _resolve_idx(door, door_frame_body, c, "frame_b", kind="body")

    forces = door_contact.data.net_forces_w[:, frame_idx, :]  # (N, 3)
    return torch.norm(forces, dim=-1)


def door_panel_contact(
    env: ManagerBasedRLEnv,
    door_cfg: SceneEntityCfg = SceneEntityCfg("door"),
    door_panel_body: str = "door_panel",
) -> torch.Tensor:
    """Penalise robot contact forces on the door panel."""
    door: Articulation = env.scene[door_cfg.name]

    if not hasattr(env, "_door_reward_cache"):
        env._door_reward_cache = {}
    c = env._door_reward_cache

    door_contact: ContactSensor = env.scene.sensors["door_contact_forces"]
    panel_idx = _resolve_idx(door, door_panel_body, c, "panel_b", kind="body")

    forces = door_contact.data.net_forces_w[:, panel_idx, :]  # (N, 3)
    return torch.norm(forces, dim=-1)
