"""Custom observation functions for the door-opening task.

All functions return tensors of shape ``(num_envs, N)`` and follow the
standard Isaac Lab observation-term signature.
"""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

try:
    from isaaclab.utils.math import quat_apply_inverse
except ImportError:
    from isaaclab.utils.math import quat_rotate_inverse as quat_apply_inverse

from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv, ManagerBasedRLEnv


# ---------------------------------------------------------------------------
# joint_pos_rel_without_wheel — corrected version
#
# robot_lab's version indexes into the already-sliced tensor with GLOBAL joint
# indices, which is fine for their 16-DOF B2W but out-of-bounds for our 23-DOF
# B2W+Z1 (arm + gripper push wheel global indices past 16). We map the wheel
# global indices into the local positions inside `asset_cfg.joint_ids` before
# writing zeros. Defined here so that the `from .observations import *` after
# the robot_lab wildcard in mdp/__init__.py shadows the buggy import.
# ---------------------------------------------------------------------------

def joint_pos_rel_without_wheel(
    env: "ManagerBasedEnv",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    wheel_asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Joint position relative to default, with wheel entries zeroed."""
    asset: Articulation = env.scene[asset_cfg.name]
    joint_pos_rel = (
        asset.data.joint_pos[:, asset_cfg.joint_ids]
        - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    )

    # Map global wheel joint indices → local positions inside asset_cfg.joint_ids.
    if isinstance(asset_cfg.joint_ids, slice):
        local_wheel_ids = wheel_asset_cfg.joint_ids
    else:
        global_ids = list(asset_cfg.joint_ids)
        wheel_ids = wheel_asset_cfg.joint_ids
        if isinstance(wheel_ids, slice):
            wheel_ids = list(range(asset.num_joints))[wheel_ids]
        local_wheel_ids = [global_ids.index(w) for w in wheel_ids]

    joint_pos_rel[:, local_wheel_ids] = 0.0
    return joint_pos_rel


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _resolve_body_idx(art: Articulation, name: str, cache: dict, key: str) -> int:
    """Resolve and cache a body index by name."""
    if key not in cache:
        names = art.data.body_names
        cache[key] = names.index(name)
    return cache[key]


# ---------------------------------------------------------------------------
# Observation terms
# ---------------------------------------------------------------------------

def robot_to_door_vec(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    door_cfg: SceneEntityCfg = SceneEntityCfg("door"),
) -> torch.Tensor:
    """Vector from robot base to door root, expressed in the robot body frame.

    Returns:
        Tensor of shape ``(num_envs, 3)``.
    """
    robot: Articulation = env.scene[robot_cfg.name]
    door: Articulation = env.scene[door_cfg.name]

    vec_w = door.data.root_pos_w - robot.data.root_pos_w  # (N, 3)
    return quat_apply_inverse(robot.data.root_quat_w, vec_w)


def ee_to_handle_vec(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    door_cfg: SceneEntityCfg = SceneEntityCfg("door"),
    ee_body_name: str = "link06",
    handle_body_name: str = "handle",
) -> torch.Tensor:
    """Vector from the gripper end-effector to the door handle, in robot body frame.

    Returns:
        Tensor of shape ``(num_envs, 3)``.
    """
    robot: Articulation = env.scene[robot_cfg.name]
    door: Articulation = env.scene[door_cfg.name]

    if not hasattr(env, "_door_obs_body_cache"):
        env._door_obs_body_cache = {}
    cache = env._door_obs_body_cache

    ee_idx = _resolve_body_idx(robot, ee_body_name, cache, "ee")
    handle_idx = _resolve_body_idx(door, handle_body_name, cache, "handle")

    ee_pos_w = robot.data.body_pos_w[:, ee_idx, :]      # (N, 3)
    handle_pos_w = door.data.body_pos_w[:, handle_idx, :]  # (N, 3)

    vec_w = handle_pos_w - ee_pos_w
    return quat_apply_inverse(robot.data.root_quat_w, vec_w)


def robot_facing_door(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    door_cfg: SceneEntityCfg = SceneEntityCfg("door"),
) -> torch.Tensor:
    """Cosine of the angle between the robot's forward direction and the door direction.

    A value of 1.0 means the robot faces directly toward the door.

    Returns:
        Tensor of shape ``(num_envs, 1)``.
    """
    robot: Articulation = env.scene[robot_cfg.name]
    door: Articulation = env.scene[door_cfg.name]

    # Robot forward direction in world frame: rotate [1, 0, 0] by root quaternion
    forward_local = torch.tensor([[1.0, 0.0, 0.0]], device=env.device).expand(env.num_envs, -1)
    # quat_apply_inverse rotates world→body; we need body→world, so use the inverse direction
    # Instead, apply quat directly: body_forward_w = quat_apply(quat, forward_local)
    try:
        from isaaclab.utils.math import quat_apply
    except ImportError:
        from isaaclab.utils.math import quat_rotate as quat_apply
    forward_w = quat_apply(robot.data.root_quat_w, forward_local)  # (N, 3)

    # Direction from robot to door (XY plane only)
    to_door = door.data.root_pos_w[:, :2] - robot.data.root_pos_w[:, :2]  # (N, 2)
    to_door_norm = torch.norm(to_door, dim=-1, keepdim=True).clamp(min=1e-6)
    to_door_unit = to_door / to_door_norm  # (N, 2)

    # Cosine between forward XY and to-door XY
    cos_angle = (forward_w[:, 0] * to_door_unit[:, 0] + forward_w[:, 1] * to_door_unit[:, 1]).unsqueeze(-1)
    return cos_angle
