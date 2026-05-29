import argparse
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Run anything quickly for testing.")
parser.add_argument("--num_envs", type=int, default=16, help="Number of environments to spawn.")

# append AppLauncher cli args

AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli = parser.parse_args()

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

""" sim app launched """

import torch
from isaaclab.envs import ManagerBasedRLEnv
from env import env_hand_cfg_deprecated
from env.env_hand_cfg_deprecated import GraspEnvCfg


def run_env_hand():
    env_cfg = GraspEnvCfg()
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.sim.device = args_cli.device

    env = ManagerBasedRLEnv(cfg=env_cfg)
