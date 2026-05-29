"""Last modified date: 2026.01.13
Author: Wenzhuang Lyu
Description: Multi-object dataset creation script for imitation learning on ShadowHandGraspEnv
"""

import os
import sys
import shutil
import math
import gc
import argparse

import torch
import wandb

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from torch.utils.data import Dataset
from tqdm import tqdm
from isaaclab.app import AppLauncher

# ============ argparse ============
parser = argparse.ArgumentParser(description="Data Collection for ShadowHandGraspEnv (Multi-Object Version)")
parser.add_argument("--gpu", default=0, type=int)
parser.add_argument("--obj_list_file", type=str, default=None,
                    help="Path to txt file containing list of object codes, one per line")
parser.add_argument("--num_envs", type=int, default=1, help="Number of parallel environments")
parser.add_argument("--traj_len", type=int, default=75, help="Length of each trajectory")
parser.add_argument("--num_demos", type=int, default=100, help="Number of demonstrations per object")
parser.add_argument("--dataset_dir", type=str, default="/media/disk3/wenzhuang/Data/dexgraspnet",
                    help="Path to the dataset root. Contains lpi.pt, sample.npy, sdf.npz and usd dir")
parser.add_argument("--demo_dir", type=str, default="/media/disk3/wenzhuang/dexgraspnet-data")
parser.add_argument("--save_dir", type=str, default="./trajectory_data")
parser.add_argument("--save_name", type=str)
parser.add_argument("--half", action="store_true", help="Store data in bfloat16 to save space")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.device = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"

# ============ IsaacLab setup ============
# app_launcher = AppLauncher(args)
# simulation_app = app_launcher.app

# import isaaclab.utils.math as math_utils
# from isaacsim.core.api.world import World
# from env.shadowhand_grasp_env import ShadowHandGraspEnv
# from env.shadowhand_grasp_env_cfg import ShadowHandGraspWREnvCfg
# from grasp_utils.math_utils import interpolate_grasp_trajectory_tensor, global_to_local_euler, sample_initial_guess
# from grasp_utils.extract_demo import extract_demo2
# from LPI.LPI import LPI

# ============ Dataset Class ============
class ImitationLearningDataset(Dataset):
    """Dataset class for collecting imitation learning demonstrations.
    
    Args:
        dataset_dir: Path to dataset root containing object subfolders with qpos.pt files
        demo_dir: Path to demo directory containing .npy files
        obj_code: Object identifier code
        gpu: GPU device index
        num_demos: Number of demonstrations to collect per object
        traj_len: Length of each trajectory
    """
    
    def __init__(self, dataset_dir: str, demo_dir: str = None, obj_code: str = None,
                 gpu: int = 0, num_demos: int = None, traj_len: int = 50):
        self.dataset_dir = dataset_dir
        self.demo_dir = demo_dir
        self.obj_code = obj_code
        self.num_demos = num_demos
        self.traj_len = traj_len
        self.device = f"cuda:{gpu}" if torch.cuda.is_available() else "cpu"
        
        # Load demonstration and dataset
        self.demo_qpos, _ = extract_demo2(demo_dir, obj_code, joints="full")
        self._load_dataset()
        
        # Initialize storage
        self.observations = []
        self.actions = []
        self.trajectory = []
        self.trajectory_indices = []

    def _load_dataset(self):
        """Load the qpos dataset for the current object."""
        demo_file = os.path.join(self.dataset_dir, self.obj_code, "qpos.pt")
        self.dataset = torch.load(demo_file, weights_only=False).to(self.device)
        
        if not isinstance(self.dataset, torch.Tensor):
            raise TypeError(f"Expected dataset to be tensor, got {type(self.dataset)}")
        
        # Clamp num_demos to valid range
        if self.num_demos is None or self.num_demos > self.dataset.shape[0] or self.num_demos <= 0:
            self.num_demos = self.dataset.shape[0]
        
        self.demo_qpos = self.demo_qpos.to(self.device)

    def collect_demonstrations(self, num_envs: int, grasp_steps: int = 10, hold_steps: int = 10, half: bool = False):
        """Collect grasp demonstrations for this object."""
        print(f"\n[INFO] Collecting demonstrations for object: {self.obj_code}")
        num_demos = self.num_demos
        demo_indices_full = list(range(num_demos))
        failed_envs = []
        max_iter = math.ceil(num_demos / num_envs)
        demo_cnt = 0

        for iter in range(max_iter):
            demo_indices = demo_indices_full[demo_cnt: min(demo_cnt + num_envs, num_demos)]
            if len(demo_indices) < num_envs:
                pad_count = num_envs - len(demo_indices)
                pad_indices = [demo_indices[-1]] * pad_count
                demo_indices = demo_indices + pad_indices

            env_cfg = ShadowHandGraspWREnvCfg(
                num_envs=num_envs,
                dataset_dir=self.dataset_dir,
                demo_dir=self.demo_dir,
                object_code=self.obj_code,
                demo_indices=demo_indices,
                action_mode="discrete"
            )
            env = ShadowHandGraspEnv(env_cfg, render_mode=None)
            assert args.device == self.device and self.device == env.device, \
                f"Device mismatch: args {args.device}, dataset {self.device}, env {env.device}"

            trajectories_iter = [[] for _ in range(num_envs)]
            obs_full = env.reset()
            obs = obs_full[0]
            hand_dof_upper_limits = env.hand_dof_upper_limits
            hand_dof_lower_limits = env.hand_dof_lower_limits

            target_qpos = self.dataset[demo_indices].clone()
            target_t = target_qpos[:, :3]
            target_r_euler_xyz = target_qpos[:, 3:6]
            init_t, init_r = sample_initial_guess(target_t, target_r_euler_xyz, device=self.device)

            initial_qpos = torch.zeros_like(target_qpos, dtype=torch.float, device=env.device)
            initial_qpos[:, :3], initial_qpos[:, 3:6] = init_t, init_r
            interpolated_qpos = interpolate_grasp_trajectory_tensor(
                initial_qpos, target_qpos, num_intermediate_pts=self.traj_len,
                mode="uneven", density_exponent=2.3
            )
            initial_qpos[:, 3:6] = global_to_local_euler(initial_qpos[:, 3:6])
            initial_vel = torch.zeros_like(initial_qpos, dtype=torch.float, device=env.device)
            env.set_hand_state(initial_qpos, initial_vel)

            prev_action = math_utils.scale_transform(
                initial_qpos[:, env.actuated_dof_indices],
                hand_dof_lower_limits, hand_dof_upper_limits
            )

            traj_len = interpolated_qpos.shape[1] - 1
            for step in range(traj_len):
                expert_action_raw = interpolated_qpos[:, step + 1, env.actuated_dof_indices]
                expert_action_raw[:, 3:6] = global_to_local_euler(expert_action_raw[:, 3:6])
                expert_action = math_utils.scale_transform(
                    expert_action_raw, hand_dof_lower_limits, hand_dof_upper_limits
                )
                expert_actions_delta = expert_action - prev_action
                for env_idx in range(env.num_envs):
                    trajectories_iter[env_idx].append((
                        obs["policy"][env_idx].detach().cpu(),
                        expert_actions_delta[env_idx].detach().cpu(),
                    ))
                obs, _, _, _, _ = env.step(expert_action)
                prev_action = expert_action.clone()

            # Post-grasp closing and holding
            fingerbase_dof_indices = env.fingerbase_dof_indices
            for _ in range(grasp_steps):
                target_action = prev_action.clone()
                target_action[:, fingerbase_dof_indices] = torch.clamp(
                    prev_action[:, fingerbase_dof_indices] + 0.01, min=-1.0, max=1.0
                )
                expert_actions_delta = target_action - prev_action
                for env_idx in range(env.num_envs):
                    trajectories_iter[env_idx].append((
                        obs["policy"][env_idx].detach().cpu(),
                        expert_actions_delta[env_idx].detach().cpu(),
                    ))
                obs, _, _, _, _ = env.step(target_action)
                prev_action = target_action.clone()

            for _ in range(hold_steps):
                zero_action = torch.zeros_like(prev_action, device=env.device)
                for env_idx in range(env.num_envs):
                    trajectories_iter[env_idx].append((
                        obs["policy"][env_idx].detach().cpu(),
                        zero_action[env_idx].detach().cpu(),
                    ))
                obs, _, _, _, _ = env.step(prev_action)

            Q1 = env.get_Q1().cpu()
            failed_indices = torch.nonzero(Q1 <= 0.001, as_tuple=False).view(-1).tolist()
            failed_envs.extend([demo_indices[i] for i in failed_indices])
            self.trajectory.extend(trajectories_iter)

            print(f"Collected {len(demo_indices)} demos for {self.obj_code} [{iter+1}/{max_iter}]")
            demo_cnt += len(demo_indices)

            # cleanup
            world = World(env.sim)
            env.close()
            if world.is_playing():
                world.stop()
            world.clear()
            world.clear_instance()
            del env
            gc.collect()
            torch.cuda.empty_cache()

        invalid_cnt = 0
        for traj in self.trajectory:
            start_idx = len(self.observations)
            for o, a in traj:
                if half:
                    o = o.to(torch.bfloat16)
                    a = a.to(torch.bfloat16)
                if not (torch.isfinite(o).all() and torch.isfinite(a).all()):
                    invalid_cnt += 1
                    continue
                self.observations.append(o)
                self.actions.append(a)
            end_idx = len(self.observations)
            self.trajectory_indices.append((start_idx, end_idx))

        print(f"[INFO] Removed {invalid_cnt} / {len(self.observations) + invalid_cnt} invalid samples due to NaN/Inf values.")
        print(f"[INFO] Done: {self.obj_code} | {len(self.observations)} samples | Failed: {failed_envs}")

# ============ Entry ============

def build():
    """Build the dataset by collecting demonstrations for all specified objects."""
    # Gather all object codes from file
    if not args.obj_list_file or not os.path.exists(args.obj_list_file):
        raise ValueError("Please provide a valid --obj_list_file")
    
    with open(args.obj_list_file, "r") as f:
        object_codes = [line.strip() for line in f if line.strip() and not line.startswith("#")]
    
    if not object_codes:
        raise ValueError(f"No valid object codes found in {args.obj_list_file}")

    # remove existing temp dir and create a new one
    temp_dir = os.path.join(args.save_dir, "temp")
    # if os.path.exists(temp_dir):
    #     shutil.rmtree(temp_dir)
    os.makedirs(temp_dir, exist_ok=True)

    print(f"[INFO] Collecting for {len(object_codes)} objects")

    # for each object, collect and save trajectories
    for i, obj_code in enumerate(object_codes):
        obj_save_file = os.path.join(args.save_dir, "temp", f"{obj_code}_traj.pt")
        if os.path.exists(obj_save_file):
            print(f"[SKIP] {obj_code} already exists at {obj_save_file}")
            continue

        dataset = ImitationLearningDataset(
            dataset_dir=args.dataset_dir,
            demo_dir=args.demo_dir,
            obj_code=obj_code,
            gpu=args.gpu,
            num_demos=args.num_demos,
            traj_len=args.traj_len,
        )
        dataset.collect_demonstrations(num_envs=args.num_envs, half=args.half)

        torch.save({
            "observations": dataset.observations,
            "actions": dataset.actions,
            "trajectory_indices": dataset.trajectory_indices
        }, obj_save_file)
        print(f"[INFO] Saved object {obj_code} -> {obj_save_file}")

        wandb.log({
            "object_index": i + 1,
            "object_code": obj_code,
            "num_samples": len(dataset.observations),
        })

    print(f"✅ [INFO] Data collection completed for all objects.")

def merge_obj_trajectories(save_dir, merged_save_name, max_objs_per_batch=500, dtype=torch.float):
    all_obs, all_actions = [], []
    all_traj_indices = []
    offset = 0

    temp_dir = os.path.join(save_dir, "temp")
    # temp_dir = "/media/disk3/wenzhuang/grasp-dev/train/trajectory_data/temp"

    files = [f for f in os.listdir(temp_dir) if f.endswith(".pt")]
    print(f"Found {len(files)} files to merge in {temp_dir}")
    num_batches = (len(files) + max_objs_per_batch - 1) // max_objs_per_batch
    print(f"[INFO] Merging {len(files)} object trajectory files in {num_batches} batches...")
    for batch_idx in range(num_batches):
        # if batch_idx != 2:
        #     continue
        start_idx = batch_idx * max_objs_per_batch
        end_idx = min((batch_idx + 1) * max_objs_per_batch, len(files))
        batch_files = files[start_idx : end_idx]
        print(f"[INFO] Merging batch {batch_idx + 1}/{num_batches}")
        
        all_obs, all_actions = [], []
        all_traj_indices = []
        offset = 0
        
        for file in tqdm(batch_files, desc="Merging trajectories", unit="file"):
            if not file.endswith(".pt") and not file.endswith(".pth"):
                continue
            try:
                data = torch.load(os.path.join(temp_dir, file), weights_only=False)
            except Exception as e:
                print(f"\n跳过损坏文件: {file}")
                print(f"原因: {e}")
                continue

            obs = data["observations"]
            act = data["actions"]

            # 如果是 list of tensors -> stack 一次
            if isinstance(obs, list):
                obs = torch.stack(obs)
            if isinstance(act, list):
                act = torch.stack(act)

            # 转 dtype 一次
            obs = obs.to(dtype)
            act = act.to(dtype)

            all_obs.append(obs)
            all_actions.append(act)

            for s, e in data["trajectory_indices"]:
                all_traj_indices.append((s + offset, e + offset))
            offset += obs.shape[0]

        all_obs = torch.cat(all_obs, dim=0)
        all_actions = torch.cat(all_actions, dim=0)
        
        save_path = os.path.join(save_dir, merged_save_name + f"_batch{batch_idx+1}.pt")
        torch.save({
            "observations": all_obs,
            "actions": all_actions,
            "trajectory_indices": all_traj_indices,
            "object_range": (start_idx, end_idx)
        }, save_path)
        
        print(f"[INFO] Saved merged batch {batch_idx + 1} to {save_path}")

def main():
    """Main entry point for data collection."""
    run_name = args.save_name.replace(".pt", "") if args.save_name else "collect-multi-obj-data"
    wandb.init(project="grasp-training", name=run_name)
    
    if not os.path.exists(args.save_dir):
        os.makedirs(args.save_dir, exist_ok=True)
    
    build()
    
    # Merge all object trajectories
    # dtype = torch.bfloat16 if args.half else torch.float
    # merge_obj_trajectories(args.save_dir, args.save_name, dtype)
    wandb.finish()


if __name__ == "__main__":
    model = LPI()
    main()
    simulation_app.close()
