"""
Last modified data: 2025.09.09
Author: Wenzhuang Lyu (simplified for data collection only)
Description: Dataset creation script for imitation learning on ShadowHandGraspEnv
"""

import os, sys, math, gc, torch
import numpy as np
from torch.utils.data import Dataset
from collections import deque
import argparse
from isaaclab.app import AppLauncher

# ============ argparse ============

parser = argparse.ArgumentParser(description="Data Collection for ShadowHandGraspEnv")
parser.add_argument("--gpu", default=0, type=int)
parser.add_argument("--obj_code", type=str, default="core-bottle-1a7ba1f4c892e2da30711cdbdbc73924")
parser.add_argument("--num_envs", type=int, default=1, help="Number of parallel environments")
parser.add_argument("--traj_len", type=int, default=75, help="Length of each trajectory")
parser.add_argument("--num_demos", type=int, default=100, help="Number of demonstrations to generate")
parser.add_argument("--dataset_dir", type=str, default="/media/disk3/wenzhuang/Data/dexgraspnet")
parser.add_argument("--demo_dir", type=str, default="/media/disk3/wenzhuang/dexgraspnet-data")
parser.add_argument("--save_dir", type=str, default="./checkpoints")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.device = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"

# ============ IsaacLab setup ============
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import isaaclab.sim as sim_utils
import isaaclab.utils.math as math_utils
from isaacsim.core.api.world import World
from env.shadowhand_grasp_env import ShadowHandGraspEnv
from env.shadowhand_grasp_env_cfg import ShadowHandGraspWREnvCfg
from grasp_utils.math_utils import interpolate_grasp_trajectory_tensor, global_to_local_euler, sample_initial_guess


# ============ Dataset Class ============

class ImitationLearningDataset(Dataset):
    def __init__(self, demo_path: str, object_scale_path: str,
                 gpu: int=0, num_demos: int=None, traj_len: int=50):
        self.demo_path = demo_path
        self.object_scale_path = object_scale_path
        self.num_demos = num_demos
        self.traj_len = traj_len
        self.device = f"cuda:{gpu}" if torch.cuda.is_available() else "cpu"
        self._load_dataset()
        self.observations, self.actions = [], []
        self.trajectory, self.trajectory_indices = [], []

    def _load_dataset(self):
        with open(self.demo_path, "rb") as f:
            self.dataset = torch.load(f, weights_only=False).to(self.device)
            if not isinstance(self.dataset, torch.Tensor):
                raise TypeError(f"Expected dataset to be tensor, got {type(self.dataset)}")
        if self.num_demos is None or self.num_demos > self.dataset.shape[0]:
            self.num_demos = self.dataset.shape[0]
        with open(self.object_scale_path, "rb") as f:
            self.object_scale = torch.tensor(np.load(f, allow_pickle=True), dtype=float, device=self.device)
        return self.dataset

    def collect_demonstrations(self, random_sample: bool = False, grasp_steps: int = 10, hold_steps: int = 10):
        """Collect grasp demonstrations from simulation."""
        print(f"Collecting {self.num_demos} demonstrations...")
        obj_code = args.obj_code
        num_envs = args.num_envs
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
                dataset_dir=args.dataset_dir,
                demo_dir=args.demo_dir,
                object_code=obj_code,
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

            # post grasp steps
            root_dof = 6
            close_rate = 0.01
            fingerbase_dof_indices = env.fingerbase_dof_indices
            for _ in range(grasp_steps):
                target_action = prev_action.clone()
                target_action[:, fingerbase_dof_indices] = torch.clamp(
                    prev_action[:, fingerbase_dof_indices] + close_rate, min=-1.0, max=1.0
                )
                expert_actions_delta = target_action - prev_action
                for env_idx in range(env.num_envs):
                    trajectories_iter[env_idx].append((
                        obs["policy"][env_idx].detach().cpu(),
                        expert_actions_delta[env_idx].detach().cpu(),
                    ))
                obs, _, _, _, _ = env.step(target_action)
                prev_action = target_action.clone()

            if not env.success.any():
                print(f"[WARNING][Dataset] No successful grasp in iteration {iter+1}")

            # hold steps
            for _ in range(hold_steps):
                zero_action = torch.zeros_like(expert_action, device=env.device)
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

            print(f"Collected demonstration {iter+1}/{max_iter}")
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

        # flatten trajectories
        assert len(self.observations) == 0 and len(self.actions) == 0
        for traj in self.trajectory:
            start_idx = len(self.observations)
            for o, a in traj:
                self.observations.append(o)
                self.actions.append(a)
            end_idx = len(self.observations)
            self.trajectory_indices.append((start_idx, end_idx))

        print(f"Dataset created with {len(self.observations)} samples")
        print(f"Failed demos (Q1 <= 0.001): {failed_envs}")

    def __len__(self):
        return len(self.observations)

    def __getitem__(self, idx):
        return (self.observations[idx].flatten(), self.actions[idx].flatten())


# ============ Entry ============

def main():
    demo_path = os.path.join(args.dataset_dir, args.obj_code, "qpos.pt")
    object_scale_path = os.path.join(args.dataset_dir, args.obj_code, "scale.npy")
    dataset = ImitationLearningDataset(
        demo_path=demo_path,
        object_scale_path=object_scale_path,
        gpu=args.gpu,
        num_demos=args.num_demos,
        traj_len=args.traj_len,
    )
    dataset.collect_demonstrations(random_sample=False)

    # Save collected dataset
    save_path = os.path.join(args.save_dir, f"{args.obj_code}_dataset.pt")
    os.makedirs(args.save_dir, exist_ok=True)
    torch.save({
        "observations": dataset.observations,
        "actions": dataset.actions,
        "trajectory_indices": dataset.trajectory_indices
    }, save_path)
    print(f"[INFO] Dataset saved to {save_path}")


if __name__ == "__main__":
    main()
    simulation_app.close()
