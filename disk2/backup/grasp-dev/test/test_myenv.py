import argparse
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="visualize the officially provided shadowhand env")
# parser.add_argument("--num_envs", type=int, default=1, help="Number of environments to spawn.")

AppLauncher.add_app_launcher_args(parser)

args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import numpy as np
import torch

import isaacsim
from isaaclab.sim import SimulationContext

import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from env.shadowhand_grasp_env_cfg import ShadowHandGraspEnvCfg, ShadowHandGraspWristFreeEnvCfg
from env.shadowhand_grasp_env import ShadowHandGraspEnv
from LPI.LPI import LPI

def main():
    print("[INFO] Initializing simulation context...")

    # env_cfg = ShadowHandGraspEnvCfg()
    env_cfg = ShadowHandGraspWristFreeEnvCfg()
    env = ShadowHandGraspEnv(cfg=env_cfg, render_mode="gui")

    # 获取动作维度
    num_actions_per_hand = 28
    print(f"Number of actions per hand: {num_actions_per_hand}")

    obs, _ = env.reset()

    count = 0
    while simulation_app.is_running():
        if count % 1000 == 0:
            count = 0
            obs, _ = env.reset()
            print("[MAIN]: Resetting environment...")

        # generate actions
        t = count * 0.01
        amplitude = 1.0  # 动作幅度（[-1, 1] 范围）
        frequency = 1.0  # 动作频率（Hz）
        phase = np.sin(2 * np.pi * frequency * t)

        # 创建动作张量
        actions = torch.zeros(
            (env.num_envs, num_actions_per_hand), dtype=torch.float, device=env.device
        )
        # actions = torch.full(
        #     (env.num_envs, num_actions_per_hand), amplitude * phase, dtype=torch.float, device=env.device
        # )

        result = env.step(actions)

        count += 1

    # 清理
    env.close()

if __name__ == "__main__":
    model = LPI()
    main()
    simulation_app.close()