# import gymnasium as gym

# import agents


# print(f"[INFO] __name__ = {__name__}; agents.name = {agents.__name__}; __package__ = {__package__}")
# gym.register(
#     id="Isaac-ShadowHand-Grasp-v0",
#     entry_point=f"env.shadow_hand_grasp_env:ShadowHandGraspEnv",
#     disable_env_checker=True,
#     kwargs={
#         "env_cfg_entry_point": f"env.shadow_hand_grasp_env_cfg:ShadowHandGraspEnvCfg",
#         "skrl_cfg_entry_point": f"{agents.__name__}:skrl_ppo_cfg.yaml",
#     },
# )

# print("Done")