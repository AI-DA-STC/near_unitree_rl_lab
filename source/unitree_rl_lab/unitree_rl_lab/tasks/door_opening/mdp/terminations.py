"""Custom termination functions for the door-opening task."""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def robot_too_far_from_door(
    env: ManagerBasedRLEnv,
    max_distance: float,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    door_cfg: SceneEntityCfg = SceneEntityCfg("door"),
) -> torch.Tensor:
    """Terminate if the robot's XY distance to the door exceeds *max_distance*."""
    robot: Articulation = env.scene[robot_cfg.name]
    door: Articulation = env.scene[door_cfg.name]
    dist_xy = torch.norm(
        robot.data.root_pos_w[:, :2] - door.data.root_pos_w[:, :2], dim=-1
    )
    return dist_xy > max_distance
