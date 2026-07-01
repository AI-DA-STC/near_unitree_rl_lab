"""Door-derived velocity command for the door-opening task.

Subclasses the IsaacLab UniformVelocityCommand and overrides _update_command()
so the per-step command points the robot at the door root, with forward speed
ramping to zero as the robot gets close.

Why this exists: locomotion-style rewards (track_lin_vel_xy_exp, track_ang_vel_z_exp)
need a 3-dim velocity command. A random command (the locomotion default) doesn't
encode the door's location, so the robot has no signal to drive there. This term
keeps the locomotion reward shape but supplies a goal-directed command.
"""

from __future__ import annotations

from dataclasses import MISSING
from typing import TYPE_CHECKING

import torch

from isaaclab.envs.mdp.commands import UniformVelocityCommand
from isaaclab.envs.mdp.commands.commands_cfg import UniformVelocityCommandCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import wrap_to_pi

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


class DoorDirectedVelocityCommand(UniformVelocityCommand):
    """Velocity command that points the robot at the door, recomputed each step."""

    cfg: "DoorDirectedVelocityCommandCfg"

    def __init__(self, cfg: "DoorDirectedVelocityCommandCfg", env: "ManagerBasedEnv"):
        super().__init__(cfg, env)
        # Door asset is looked up lazily on first update so the scene is fully built.
        self._door = None

    def _update_command(self):
        # Resolve door asset once.
        if self._door is None:
            self._door = self._env.scene[self.cfg.door_asset_name]

        robot_pos_w = self.robot.data.root_pos_w[:, :2]
        door_pos_w = self._door.data.root_pos_w[:, :2]
        robot_quat_w = self.robot.data.root_quat_w  # (N, 4) wxyz

        to_door_w = door_pos_w - robot_pos_w               # (N, 2)
        dist = torch.norm(to_door_w, dim=-1)               # (N,)

        # Desired heading (yaw) toward the door in the world frame.
        desired_heading_w = torch.atan2(to_door_w[:, 1], to_door_w[:, 0])  # (N,)
        current_heading_w = self.robot.data.heading_w  # (N,) yaw of base in world frame
        heading_error = wrap_to_pi(desired_heading_w - current_heading_w)  # (N,)

        # Forward speed: ramps from 0 at close_distance to max_lin_vel beyond ramp_distance.
        # Note: no facing-gate. Earlier we multiplied this by cos(heading_error).clamp(min=0)
        # so the command was 0 until the robot was already facing the door. That created a
        # trap: track_lin_vel_xy_exp rewarded standing still (current_vel matches 0-command),
        # so the policy never learned to drive. Yaw-rate command below handles turning.
        ramp = ((dist - self.cfg.close_distance) / max(self.cfg.ramp_distance, 1e-6)).clamp(0.0, 1.0)
        forward_speed = self.cfg.max_lin_vel * ramp  # (N,)

        # Yaw rate: P controller on heading error, clipped to ±max_ang_vel.
        yaw_rate = (self.cfg.heading_gain * heading_error).clamp(
            -self.cfg.max_ang_vel, self.cfg.max_ang_vel
        )

        # Commands are in the base frame: lin_vel_x = forward, lin_vel_y = 0, ang_vel_z = yaw_rate.
        self.vel_command_b[:, 0] = forward_speed
        self.vel_command_b[:, 1] = 0.0
        self.vel_command_b[:, 2] = yaw_rate

    def _resample_command(self, env_ids):
        # No sampling: command is fully derived from world state each step.
        # Keep parent's standing-env / heading-env bookkeeping inert.
        self.vel_command_b[env_ids] = 0.0


@configclass
class DoorDirectedVelocityCommandCfg(UniformVelocityCommandCfg):
    """Config for DoorDirectedVelocityCommand."""

    class_type: type = DoorDirectedVelocityCommand

    door_asset_name: str = "door"
    """Name of the door articulation in the scene."""

    max_lin_vel: float = 1.0
    """Maximum forward speed command sent to the policy (m/s)."""

    max_ang_vel: float = 1.0
    """Maximum yaw rate command (rad/s)."""

    close_distance: float = 0.6
    """Forward speed ramps to 0 once XY distance to door drops below this (m)."""

    ramp_distance: float = 0.5
    """Forward speed reaches max once XY distance exceeds close_distance + ramp_distance (m)."""

    heading_gain: float = 1.0
    """P gain mapping heading error (rad) to yaw rate command (rad/s)."""

    # Parent class requires these; supply trivial defaults so we don't crash on init.
    heading_command: bool = False
    rel_standing_envs: float = 0.0
    rel_heading_envs: float = 0.0

    @configclass
    class Ranges:
        # Required by parent's Ranges check but unused (we don't sample).
        lin_vel_x: tuple[float, float] = (0.0, 0.0)
        lin_vel_y: tuple[float, float] = (0.0, 0.0)
        ang_vel_z: tuple[float, float] = (0.0, 0.0)
        heading: tuple[float, float] | None = None

    ranges: Ranges = Ranges()
