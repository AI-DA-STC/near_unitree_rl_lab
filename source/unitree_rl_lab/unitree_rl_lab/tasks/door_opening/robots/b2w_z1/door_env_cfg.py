"""ManagerBasedRLEnvCfg for the B2W+Z1 door-opening task.

Mirrors robot_lab's wheeled-quadruped locomotion config (actions, observations,
commands, events, rewards) and adds door-specific observations and rewards on
top. The policy receives a velocity command that points at the door, plus
direct door-state observations, so it can learn to stand/drive (from the
locomotion rewards) and to grasp/open (from the stage rewards).

Action space: 23 dims
    - 12 leg joints (position) — order: FR/FL/RR/RL × (hip, thigh, calf)
    - 4 wheels (velocity)      — order: FR/FL/RR/RL foot joint
    - 6 arm joints (position)
    - 1 gripper (position)
"""

import math
import os

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

# Cross-package asset imports (project's robot + door).
from door_opening_env.assets.robots.b2w_z1_cfg import B2W_Z1_CFG
from door_opening_env.assets.door.door_cfg import make_door_cfg
from door_opening_env.assets.door.generator import DOOR_PARAMS

# Task MDP — includes robot_lab locomotion MDP via wildcard re-export.
from unitree_rl_lab.tasks.door_opening import mdp


# ---------------------------------------------------------------------------
# Joint name constants — match robot_lab's FR/FL/RR/RL ordering
# ---------------------------------------------------------------------------

LEG_JOINT_NAMES = [
    "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
    "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
    "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
    "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
]
WHEEL_JOINT_NAMES = [
    "FR_foot_joint", "FL_foot_joint", "RR_foot_joint", "RL_foot_joint",
]
ALL_LEG_AND_WHEEL = LEG_JOINT_NAMES + WHEEL_JOINT_NAMES
ARM_JOINT_NAMES = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]
GRIPPER_JOINT_NAMES = ["jointGripper"]


# ---------------------------------------------------------------------------
# Door asset wiring
# ---------------------------------------------------------------------------

_PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "..", "..", "..", "..", "..")
)
_DOOR_USD = os.path.join(_PROJECT_ROOT, "src", "generated_assets", "test_door.usda")

_DOOR_CFG = make_door_cfg(
    usd_path=_DOOR_USD,
    params=DOOR_PARAMS,
    prim_path="{ENV_REGEX_NS}/Door",
)
# Enable contact sensors, rotate 90° CW (door plane faces +X — passthrough along +X),
# place 1.8 m in front of robot. Hinge damping is overridden (40) to suppress
# underdamped oscillation of the 100 kg panel.
_DOOR_CFG = _DOOR_CFG.replace(
    spawn=sim_utils.UsdFileCfg(
        usd_path=_DOOR_USD,
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            max_depenetration_velocity=5.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=4,
            solver_velocity_iteration_count=0,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(1.8, 0.0, 0.0),
        rot=(0.7071068, 0.0, 0.0, -0.7071068),  # 90° CW about Z
        joint_pos={"door_hinge_joint": 0.0, "handle_joint": -0.08727},
    ),
    actuators={
        "hinge": ImplicitActuatorCfg(
            joint_names_expr=["door_hinge_joint"],
            effort_limit_sim=float(DOOR_PARAMS["hinge_max_force"]),
            stiffness=float(DOOR_PARAMS["hinge_stiffness"]),
            damping=40.0,
        ),
        "handle": ImplicitActuatorCfg(
            joint_names_expr=["handle_joint"],
            effort_limit_sim=float(DOOR_PARAMS["handle_max_force"]),
            stiffness=float(DOOR_PARAMS["handle_stiffness"]),
            damping=float(DOOR_PARAMS["handle_damping"]),
        ),
    },
)


# ============================================================================
# Scene
# ============================================================================


@configclass
class DoorOpeningSceneCfg(InteractiveSceneCfg):
    """Flat ground + B2W+Z1 robot + articulated door."""

    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.5,
            dynamic_friction=1.2,
        ),
        debug_vis=False,
    )

    robot: ArticulationCfg = B2W_Z1_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    # joint_sdk_names is a Unitree-specific attribute consumed by export_deploy_cfg.
    robot.joint_sdk_names = LEG_JOINT_NAMES + WHEEL_JOINT_NAMES + ARM_JOINT_NAMES + GRIPPER_JOINT_NAMES

    door: ArticulationCfg = _DOOR_CFG

    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*",
        history_length=3,
        track_air_time=True,  # robot_lab uses True; needed for feet_air_time-style metrics
    )
    door_contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Door/.*",
        history_length=1,
        track_air_time=False,
    )

    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=750.0,
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )


# ============================================================================
# Commands — door-derived velocity command
# ============================================================================


@configclass
class CommandsCfg:
    base_velocity = mdp.DoorDirectedVelocityCommandCfg(
        asset_name="robot",
        door_asset_name="door",
        resampling_time_range=(10.0, 10.0),  # nominal; command is recomputed every step
        debug_vis=True,
        max_lin_vel=1.0,
        max_ang_vel=1.0,
        close_distance=0.6,
        ramp_distance=0.5,
        heading_gain=1.0,
    )


# ============================================================================
# Actions — 12 legs + 4 wheels + 6 arm + 1 gripper = 23 dims
# ============================================================================


@configclass
class ActionsCfg:
    # Legs (12): position control with per-joint scale matching robot_lab.
    joint_pos = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=LEG_JOINT_NAMES,
        scale=0.25,
        use_default_offset=True,
        preserve_order=True,
        clip={".*": (-100.0, 100.0)},
    )
    # Wheels (4): velocity control.
    joint_vel = mdp.JointVelocityActionCfg(
        asset_name="robot",
        joint_names=WHEEL_JOINT_NAMES,
        scale=5.0,
        use_default_offset=True,
        preserve_order=True,
        clip={".*": (-100.0, 100.0)},
    )
    # Arm (6): position control, small scale.
    arm_position = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=ARM_JOINT_NAMES,
        scale=0.1,
        use_default_offset=True,
        preserve_order=True,
    )
    # Gripper (1): position control.
    gripper_position = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=GRIPPER_JOINT_NAMES,
        scale=0.5,
        use_default_offset=True,
    )


# ============================================================================
# Observations — locomotion-style core + door state
# ============================================================================


@configclass
class ObservationsCfg:

    @configclass
    class PolicyCfg(ObsGroup):
        # Locomotion-style core (matches robot_lab ordering and scales)
        base_ang_vel = ObsTerm(
            func=mdp.base_ang_vel, scale=0.25, clip=(-100.0, 100.0),
            noise=Unoise(n_min=-0.2, n_max=0.2),
        )
        projected_gravity = ObsTerm(
            func=mdp.projected_gravity, clip=(-100.0, 100.0),
            noise=Unoise(n_min=-0.05, n_max=0.05),
        )
        velocity_commands = ObsTerm(
            func=mdp.generated_commands, clip=(-100.0, 100.0),
            params={"command_name": "base_velocity"},
        )
        joint_pos = ObsTerm(
            func=mdp.joint_pos_rel_without_wheel,
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=ALL_LEG_AND_WHEEL, preserve_order=True),
                "wheel_asset_cfg": SceneEntityCfg("robot", joint_names=WHEEL_JOINT_NAMES, preserve_order=True),
            },
            scale=1.0, clip=(-100.0, 100.0),
            noise=Unoise(n_min=-0.01, n_max=0.01),
        )
        joint_vel = ObsTerm(
            func=mdp.joint_vel_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=ALL_LEG_AND_WHEEL, preserve_order=True)},
            scale=0.05, clip=(-100.0, 100.0),
            noise=Unoise(n_min=-1.5, n_max=1.5),
        )
        actions = ObsTerm(func=mdp.last_action, clip=(-100.0, 100.0))

        # Door-specific observations (kept in policy by design decision).
        robot_to_door = ObsTerm(
            func=mdp.robot_to_door_vec, clip=(-10.0, 10.0),
            noise=Unoise(n_min=-0.02, n_max=0.02),
        )
        ee_to_handle = ObsTerm(
            func=mdp.ee_to_handle_vec, clip=(-10.0, 10.0),
            noise=Unoise(n_min=-0.02, n_max=0.02),
        )
        facing_door = ObsTerm(func=mdp.robot_facing_door, clip=(-1.0, 1.0))
        door_hinge_angle = ObsTerm(
            func=mdp.joint_pos,
            params={"asset_cfg": SceneEntityCfg("door", joint_names=["door_hinge_joint"])},
            clip=(-100.0, 100.0),
            noise=Unoise(n_min=-0.01, n_max=0.01),
        )
        door_handle_angle = ObsTerm(
            func=mdp.joint_pos,
            params={"asset_cfg": SceneEntityCfg("door", joint_names=["handle_joint"])},
            clip=(-100.0, 100.0),
            noise=Unoise(n_min=-0.01, n_max=0.01),
        )
        arm_pos_rel = ObsTerm(
            func=mdp.joint_pos_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=ARM_JOINT_NAMES, preserve_order=True)},
            clip=(-100.0, 100.0),
            noise=Unoise(n_min=-0.01, n_max=0.01),
        )
        gripper_pos = ObsTerm(
            func=mdp.joint_pos,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=GRIPPER_JOINT_NAMES)},
            clip=(-100.0, 100.0),
            noise=Unoise(n_min=-0.01, n_max=0.01),
        )

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()

    @configclass
    class CriticCfg(ObsGroup):
        # Critic gets policy obs (no noise) + privileged extras.
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel, clip=(-100.0, 100.0))
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, scale=0.25, clip=(-100.0, 100.0))
        projected_gravity = ObsTerm(func=mdp.projected_gravity, clip=(-100.0, 100.0))
        velocity_commands = ObsTerm(
            func=mdp.generated_commands, clip=(-100.0, 100.0),
            params={"command_name": "base_velocity"},
        )
        joint_pos = ObsTerm(
            func=mdp.joint_pos_rel_without_wheel,
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=ALL_LEG_AND_WHEEL, preserve_order=True),
                "wheel_asset_cfg": SceneEntityCfg("robot", joint_names=WHEEL_JOINT_NAMES, preserve_order=True),
            },
            clip=(-100.0, 100.0),
        )
        joint_vel = ObsTerm(
            func=mdp.joint_vel_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=ALL_LEG_AND_WHEEL, preserve_order=True)},
            scale=0.05, clip=(-100.0, 100.0),
        )
        actions = ObsTerm(func=mdp.last_action, clip=(-100.0, 100.0))

        robot_to_door = ObsTerm(func=mdp.robot_to_door_vec, clip=(-10.0, 10.0))
        ee_to_handle = ObsTerm(func=mdp.ee_to_handle_vec, clip=(-10.0, 10.0))
        facing_door = ObsTerm(func=mdp.robot_facing_door, clip=(-1.0, 1.0))
        door_hinge_angle = ObsTerm(
            func=mdp.joint_pos,
            params={"asset_cfg": SceneEntityCfg("door", joint_names=["door_hinge_joint"])},
            clip=(-100.0, 100.0),
        )
        door_handle_angle = ObsTerm(
            func=mdp.joint_pos,
            params={"asset_cfg": SceneEntityCfg("door", joint_names=["handle_joint"])},
            clip=(-100.0, 100.0),
        )
        arm_pos_rel = ObsTerm(
            func=mdp.joint_pos_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=ARM_JOINT_NAMES, preserve_order=True)},
            clip=(-100.0, 100.0),
        )
        gripper_pos = ObsTerm(
            func=mdp.joint_pos,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=GRIPPER_JOINT_NAMES)},
            clip=(-100.0, 100.0),
        )

        # Privileged: door velocities + applied joint efforts (full robot).
        door_hinge_vel = ObsTerm(
            func=mdp.joint_vel,
            params={"asset_cfg": SceneEntityCfg("door", joint_names=["door_hinge_joint"])},
            clip=(-100.0, 100.0),
        )
        door_handle_vel = ObsTerm(
            func=mdp.joint_vel,
            params={"asset_cfg": SceneEntityCfg("door", joint_names=["handle_joint"])},
            clip=(-100.0, 100.0),
        )
        joint_effort = ObsTerm(
            func=mdp.joint_effort,
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot",
                    joint_names=LEG_JOINT_NAMES + WHEEL_JOINT_NAMES + ARM_JOINT_NAMES + GRIPPER_JOINT_NAMES,
                    preserve_order=True,
                ),
            },
            scale=0.01, clip=(-100.0, 100.0),
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    critic: CriticCfg = CriticCfg()


# ============================================================================
# Events — startup randomization, reset perturbation, periodic push
# ============================================================================


@configclass
class EventCfg:

    # ---- startup ----
    randomize_rigid_body_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.3, 1.0),
            "dynamic_friction_range": (0.3, 0.8),
            "restitution_range": (0.0, 0.5),
            "num_buckets": 64,
        },
    )
    randomize_rigid_body_mass_base = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=["base_link"]),
            "mass_distribution_params": (-1.0, 3.0),
            "operation": "add",
            "recompute_inertia": True,
        },
    )
    randomize_rigid_body_mass_others = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=["^(?!base_link).*"]),
            "mass_distribution_params": (0.7, 1.3),
            "operation": "scale",
            "recompute_inertia": True,
        },
    )
    randomize_com_positions = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=["base_link"]),
            "com_range": {"x": (-0.05, 0.05), "y": (-0.05, 0.05), "z": (-0.05, 0.05)},
        },
    )

    # ---- reset ----
    apply_external_force_torque = EventTerm(
        func=mdp.apply_external_force_torque,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=["base_link"]),
            "force_range": (-30.0, 30.0),
            "torque_range": (-10.0, 10.0),
        },
    )
    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.3, 0.3), "y": (-0.3, 0.3), "yaw": (-0.3, 0.3)},
            "velocity_range": {
                "x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0),
                "roll": (0.0, 0.0), "pitch": (0.0, 0.0), "yaw": (0.0, 0.0),
            },
        },
    )
    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={"position_range": (1.0, 1.0), "velocity_range": (0.0, 0.0)},
    )
    reset_door_joints = EventTerm(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("door"),
            "position_range": (1.0, 1.0),
            "velocity_range": (0.0, 0.0),
        },
    )
    randomize_actuator_gains = EventTerm(
        func=mdp.randomize_actuator_gains,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINT_NAMES + WHEEL_JOINT_NAMES),
            "stiffness_distribution_params": (0.5, 2.0),
            "damping_distribution_params": (0.5, 2.0),
            "operation": "scale",
            "distribution": "uniform",
        },
    )

    # ---- interval ----
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(10.0, 15.0),
        params={"velocity_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5)}},
    )


# ============================================================================
# Rewards — locomotion shaping (from robot_lab) + door-opening stage rewards
# ============================================================================


@configclass
class RewardsCfg:

    # ---------- Locomotion: velocity tracking ----------
    track_lin_vel_xy_exp = RewTerm(
        func=mdp.track_lin_vel_xy_exp, weight=3.0,
        params={"command_name": "base_velocity", "std": math.sqrt(0.25)},
    )
    track_ang_vel_z_exp = RewTerm(
        func=mdp.track_ang_vel_z_exp, weight=1.5,
        params={"command_name": "base_velocity", "std": math.sqrt(0.25)},
    )

    # ---------- Locomotion: posture/stability ----------
    upward = RewTerm(func=mdp.upward, weight=3.0)
    lin_vel_z_l2 = RewTerm(func=mdp.lin_vel_z_l2, weight=-2.0)
    ang_vel_xy_l2 = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.05)

    # ---------- Locomotion: joint usage penalties (legs only) ----------
    joint_torques_l2 = RewTerm(
        func=mdp.joint_torques_l2, weight=-1e-5,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINT_NAMES)},
    )
    joint_acc_l2 = RewTerm(
        func=mdp.joint_acc_l2, weight=-1e-7,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINT_NAMES)},
    )
    joint_acc_wheel_l2 = RewTerm(
        func=mdp.joint_acc_l2, weight=-2.5e-10,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=WHEEL_JOINT_NAMES)},
    )
    joint_pos_limits = RewTerm(
        func=mdp.joint_pos_limits, weight=-5.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINT_NAMES)},
    )
    joint_power = RewTerm(
        func=mdp.joint_power, weight=-1e-5,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINT_NAMES)},
    )

    # ---------- Locomotion: stand-still / symmetry shaping ----------
    stand_still = RewTerm(
        func=mdp.stand_still, weight=-2.0,
        params={
            "command_name": "base_velocity",
            "command_threshold": 0.1,
            "asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINT_NAMES),
        },
    )
    joint_pos_penalty = RewTerm(
        func=mdp.joint_pos_penalty, weight=-1.0,
        params={
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINT_NAMES),
            "stand_still_scale": 5.0,
            "velocity_threshold": 0.5,
            "command_threshold": 0.1,
        },
    )
    joint_mirror = RewTerm(
        func=mdp.joint_mirror, weight=-0.05,
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "mirror_joints": [
                ["FR_(hip|thigh|calf).*", "RL_(hip|thigh|calf).*"],
                ["FL_(hip|thigh|calf).*", "RR_(hip|thigh|calf).*"],
            ],
        },
    )
    feet_contact_without_cmd = RewTerm(
        func=mdp.feet_contact_without_cmd, weight=0.1,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=[".*_foot"]),
        },
    )

    # ---------- Locomotion: action / contact penalties ----------
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.01)
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts, weight=-1.0,
        params={
            "threshold": 1.0,
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=["base_link", ".*_hip", ".*_thigh", ".*_calf"],
            ),
        },
    )
    contact_forces = RewTerm(
        func=mdp.contact_forces, weight=-1.5e-4,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=[".*_foot"]),
            "threshold": 100.0,
        },
    )

    # ---------- Door: stage rewards (kept, see mdp/rewards.py) ----------
    stage_progress = RewTerm(func=mdp.stage_progress, weight=1.0)
    task_completion = RewTerm(func=mdp.task_completion, weight=4.0)

    # Stage 0 — approach & face the door.
    drive_toward_door = RewTerm(func=mdp.drive_toward_door, weight=5.0, params={"std": 0.5})
    face_door = RewTerm(func=mdp.face_door, weight=1.0)

    # Stages 1–3 — keep the base still while the arm manipulates the handle.
    base_stability = RewTerm(func=mdp.base_stability, weight=-0.5)
    manipulation_stand_still = RewTerm(func=mdp.manipulation_stand_still, weight=-15.0)
    wheel_brake = RewTerm(
        func=mdp.wheel_brake, weight=-1e-3,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=WHEEL_JOINT_NAMES)},
    )

    ee_to_handle_dist = RewTerm(
        func=mdp.ee_to_handle_dist, weight=3.0,
        params={"std": 0.15},
    )
    gripper_close = RewTerm(
        func=mdp.gripper_close, weight=2.0,
        params={
            "target_angle": -1.4, "std": 0.3,
            "asset_cfg": SceneEntityCfg("robot", joint_names=GRIPPER_JOINT_NAMES),
        },
    )
    grasp_force = RewTerm(
        func=mdp.grasp_force, weight=0.2,
        params={"sensor_cfg": SceneEntityCfg("door_contact_forces", body_names=["handle"])},
    )
    push_handle = RewTerm(func=mdp.push_handle, weight=4.0)
    push_hinge = RewTerm(func=mdp.push_hinge, weight=4.0)
    release_handle = RewTerm(func=mdp.release_handle, weight=2.0)
    drive_through = RewTerm(
        func=mdp.drive_through, weight=6.0, params={"std": 0.3},
    )
    door_frame_contact = RewTerm(func=mdp.door_frame_contact, weight=-0.1)
    door_panel_contact = RewTerm(func=mdp.door_panel_contact, weight=-0.1)

    arm_home_pose = RewTerm(
        func=mdp.arm_home_pose, weight=-0.5,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=ARM_JOINT_NAMES + GRIPPER_JOINT_NAMES)},
    )
    arm_joint_vel = RewTerm(
        func=mdp.joint_vel_l2, weight=-0.001,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=ARM_JOINT_NAMES)},
    )
    arm_joint_acc = RewTerm(
        func=mdp.joint_acc_l2, weight=-1e-5,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=ARM_JOINT_NAMES)},
    )


# ============================================================================
# Terminations
# ============================================================================


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    bad_orientation = DoneTerm(
        func=mdp.bad_orientation, params={"limit_angle": 0.8},
    )
    base_height = DoneTerm(
        func=mdp.root_height_below_minimum, params={"minimum_height": 0.25},
    )
    far_from_door = DoneTerm(
        func=mdp.robot_too_far_from_door, params={"max_distance": 4.0},
    )


# ============================================================================
# Top-level configs
# ============================================================================


@configclass
class DoorOpeningEnvCfg(ManagerBasedRLEnvCfg):
    scene: DoorOpeningSceneCfg = DoorOpeningSceneCfg(num_envs=2048, env_spacing=5.0)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()

    def __post_init__(self):
        self.decimation = 4
        self.episode_length_s = 30.0
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physx.gpu_max_rigid_patch_count = 10 * 2**15

        self.scene.contact_forces.update_period = self.sim.dt
        self.scene.door_contact_forces.update_period = self.sim.dt


@configclass
class DoorOpeningPlayEnvCfg(DoorOpeningEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
