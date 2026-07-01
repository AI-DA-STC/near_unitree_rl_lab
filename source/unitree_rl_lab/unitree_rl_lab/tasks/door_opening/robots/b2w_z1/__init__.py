import gymnasium as gym

gym.register(
    id="Unitree-B2W-Z1-DoorOpening",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.door_env_cfg:DoorOpeningEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.door_env_cfg:DoorOpeningPlayEnvCfg",
        "rsl_rl_cfg_entry_point": "unitree_rl_lab.tasks.door_opening.agents.rsl_rl_ppo_cfg:DoorOpeningPPORunnerCfg",
    },
)
