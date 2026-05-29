import argparse
import sys, os, time
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import argparse
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="visualize the officially provided shadowhand env")
parser.add_argument("--obj_code", type=str, default="core-bottle-1a7ba1f4c892e2da30711cdbdbc73924",
                    help="Object code from dexgraspnet dataset")

AppLauncher.add_app_launcher_args(parser)

args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import numpy as np
import torch

import isaacsim
import isaaclab.sim as sim_utils
from isaaclab.sim import SimulationContext

# from env.shadowhand_grasp_env_cfg import ShadowHandGraspEnvCfg, ShadowHandGraspWristFreeEnvCfg
from env.shadowhand_grasp_demo_env_cfg import ShadowHandGraspWristFreeEnvCfg
from env.shadowhand_grasp_demo_env import ShadowHandGraspEnv
from LPI.LPI import LPI

ws_path = "D:\\Internship\\2025_Spring\\Data"
dataset_path = os.path.join(ws_path, "dexgraspnet")

def run_simulation_for_object(obj_code):
    object_folder = os.path.join(dataset_path, obj_code)
    scale_path = os.path.join(object_folder, "scale.npy")
    if not os.path.exists(scale_path):
        raise FileNotFoundError(f"Scale file not found for object {obj_code} at {scale_path}")

    scale_list = np.load(scale_path)
    num_envs = len(scale_list)
    
    # 创建环境配置
    env_cfg = ShadowHandGraspWristFreeEnvCfg()
    
    # 更新物体特定路径
    env_cfg.demo_path = os.path.join(object_folder, "qpos.pt")
    env_cfg.valid_demo_path = os.path.join(object_folder, "valid_demo.txt")
    env_cfg.sample_path = os.path.join(object_folder, "sample.npy")
    env_cfg.object_sdf_matrix_path = os.path.join(object_folder, "sdf.npz")
    env_cfg.lpi_path = os.path.join(object_folder, "lpi_local.pt")
    
    # 设置环境数量
    env_cfg.num_envs = 3
    
    # 生成资产配置
    assets_cfg = [
        sim_utils.UsdFileCfg(
            usd_path=os.path.join(object_folder, "usd", f"scaled-{s}.usd"),
        ) for s in scale_list
    ]
    
    # 更新场景配置
    env_cfg.scene.object.spawn.assets_cfg = assets_cfg
    
    print(f"\n{'='*80}")
    print(f"[INFO] Starting simulation for {obj_code} with {num_envs} environments")
    print(f"{'='*80}")
    
    # 创建并运行环境
    env = ShadowHandGraspEnv(cfg=env_cfg, render_mode="gui")
    num_actions_per_hand = env_cfg.action_space
    obs, _ = env.reset()
    
    count = 0
    max_steps = 2000
    while simulation_app.is_running():
        if count >= max_steps:
            print(f"[SIM] Reached max steps ({max_steps}) for {obj_code}, resetting environment")
            env.reset()
            # break

        actions = torch.zeros(
            (env.num_envs, num_actions_per_hand), 
            dtype=torch.float, 
            device=env.device
        )
        env.step(actions)
        count += 1
    
    env.close()
    print(f"[INFO] Completed simulation for {obj_code}")
    
    torch.cuda.empty_cache()

def main():
    obj_code = args_cli.obj_code
    
    print(f"[MAIN] Running simulation for object: {obj_code}")
    run_simulation_for_object(obj_code)

    print("[MAIN] Simulation completed.")

if __name__ == "__main__":
    model = LPI()
    main()
    simulation_app.close()