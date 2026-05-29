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

from isaaclab.sim import SimulationContext

import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from test_std_env.shadow_hand_over_env_cfg import ShadowHandOverEnvCfg
from test_std_env.shadow_hand_over_env import ShadowHandOverEnv

def main():
    print("[INFO] Initializing simulation context...")

    env_cfg = ShadowHandOverEnvCfg()
    env = ShadowHandOverEnv(cfg=env_cfg, render_mode="gui")

    # 获取动作维度
    num_actions_per_hand = len(env.actuated_dof_indices)
    print(f"Number of actions per hand: {num_actions_per_hand}")

    obs, _ = env.reset()

    count = 0
    while simulation_app.is_running():
        if count % 300 == 0:
            count = 0
            obs, _ = env.reset()
            print("[INFO]: Resetting environment...")

        # 生成周期性动作（正弦波）
        t = count * 0.01
        amplitude = 1.0  # 动作幅度（[-1, 1] 范围）
        frequency = 1.0  # 动作频率（Hz）
        phase = np.sin(2 * np.pi * frequency * t)

        # 创建动作张量
        right_hand_action = torch.full(
            (env.num_envs, num_actions_per_hand), amplitude * phase, dtype=torch.float, device=env.device
        )
        left_hand_action = torch.full(
            (env.num_envs, num_actions_per_hand), -amplitude * phase, dtype=torch.float, device=env.device
        )  # 左手反向运动

        # 构造动作字典
        actions = {
            "right_hand": right_hand_action,
            "left_hand": left_hand_action,
        }

        result = env.step(actions)

        count += 1

    # 清理
    env.close()

if __name__ == "__main__":
    main()
    simulation_app.close()