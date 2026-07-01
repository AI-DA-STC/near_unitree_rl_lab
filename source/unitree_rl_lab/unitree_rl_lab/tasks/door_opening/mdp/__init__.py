"""MDP components for the door-opening task.

The import order matters: robot_lab's locomotion MDP is brought in first so its
functions (track_lin_vel_xy_exp, upward, joint_pos_penalty, wheel_vel_penalty,
joint_mirror, joint_pos_rel_without_wheel, randomize_rigid_body_com, etc.) are
available under `mdp.*`. Local door-specific modules import last so they win
on name collisions if any.
"""

# Bring in IsaacLab base MDP, isaaclab_tasks' locomotion MDP, and robot_lab's
# locomotion-velocity MDP. The robot_lab __init__ already chains the first two,
# so a single wildcard import here covers everything we need.
from robot_lab.tasks.manager_based.locomotion.velocity.mdp import *  # noqa: F401, F403

# Local door-opening MDP (custom observations, rewards, terminations, commands).
from .commands import *  # noqa: F401, F403
from .observations import *  # noqa: F401, F403
from .rewards import *  # noqa: F401, F403
from .terminations import *  # noqa: F401, F403
