"""
Last modified data: 2025.09.09
Author: Wenzhuang Lyu
Description: Dataset creation and training script for imitation learning on ShadowHandGraspEnv
"""
import os, sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import math
import gc
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset, random_split
import numpy as np
from collections import deque
import argparse
from isaaclab.app import AppLauncher

# Add command line arguments
parser = argparse.ArgumentParser(description="Imitation Learning Training for ShadowHandGraspEnv")
parser.add_argument("--gpu", default=0, type=int)
parser.add_argument("--obj_code", type=str, default="core-bottle-1a7ba1f4c892e2da30711cdbdbc73924", help="a unique code for the object")
parser.add_argument("--model_name", type=str, default="best_model", help="Name of the model trained")
parser.add_argument("--num_envs", type=int, default=1, help="Number of parallel environments")
parser.add_argument("--batch_size", type=int, default=64, help="Training batch size")
parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs")
parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
parser.add_argument("--noise_scale", type=float, default=0.0, help="standard deviation of Gaussian noise on actions")
parser.add_argument("--dataset_dir", type=str, default="D:\\Internship\\2025_Spring\\Data\\dexgraspnet", 
                    help="Path to the dataset root. Contains lpi.pt, sample.npy, sdf.npz and usd dir")
parser.add_argument("--demo_dir", type=str, default="/media/disk3/wenzhuang/dexgraspnet-data",
                    help="Path to the demo directory. Contains <obj_code>.npy file")
parser.add_argument("--save_dir", type=str, default="./checkpoints", help="Directory to save checkpoints")
parser.add_argument("--save_best_only", action="store_true", 
    help="If set, only save best_model.pth (skip checkpoints and final_model.pth)")
parser.add_argument("--result_suffix", type=str, default="all_obs_act.pt", help="Filename to save collected dataset")
parser.add_argument("--traj_len", type=int, default=75, help="Length of each trajectory")
parser.add_argument("--num_demos", type=int, default=100, help="Number of demonstrations to generate")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.device = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"

# Create application launcher
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import isaaclab.sim as sim_utils
from isaaclab.sim import SimulationContext
import isaaclab.utils.math as math_utils
from isaacsim.core.api.world import World
import isaacsim.core.utils.stage as stage_utils
from env.shadowhand_grasp_env import ShadowHandGraspEnv
from env.shadowhand_grasp_env_cfg import ShadowHandGraspEnvCfg, ShadowHandGraspWristFreeEnvCfg, ShadowHandGraspWREnvCfg
from models.policy import GraspingPolicy
from grasp_utils.math_utils import interpolate_grasp_trajectory_tensor, global_to_local_euler, sample_initial_guess
from LPI.LPI import LPI

# Simulation and environment setup
class ImitationLearningDataset(Dataset):
    def __init__(self, 
                 demo_path: str,
                 object_scale_path: str,
                 gpu: int=0,
                 num_demos: int=None, 
                 traj_len: int=50,
                 load_path=None, 
                 save_path: str=None):
        self.demo_path = demo_path
        self.object_scale_path = object_scale_path
        self.num_demos = num_demos # demos to be used (not all)
        self.traj_len = traj_len
        self.device: str = f"cuda:{gpu}" if torch.cuda.is_available() else "cpu"
        self._load_dataset()
        self.observations, self.actions = [], []
        self.trajectory, self.trajectory_indices = [], []

    def _load_dataset(self):
        with open(self.demo_path, "rb") as f:
            self.dataset = torch.load(f, weights_only=False).to(self.device) # [num_demos, num_joints]
            if not isinstance(self.dataset, torch.Tensor):
                raise TypeError(f"Expected dataset to be a tensor, got {type(self.dataset)}")
            if self.dataset.ndim != 2:
                raise ValueError(f"Expected dataset to be 2D, got {self.dataset.ndim}D with dimension: {self.dataset.shape}")
        
        if self.num_demos is None or self.num_demos > self.dataset.shape[0] or self.num_demos <= 0:
            self.num_demos = self.dataset.shape[0]
        
        with open(self.object_scale_path, "rb") as f:
            self.object_scale = torch.tensor(np.load(f, allow_pickle=True), dtype=float, device=self.device)

        return self.dataset
        
    # def collect_demonstrations_single_env(self, env: ShadowHandGraspEnv, random_sample: bool = True, grasp_steps: int = 10, hold_steps: int = 10):
    #     """ This function 1. interpolate poses to build trajectory; 2. run the trajectory in the env to collect obs and acts. """

    #     print(f"Collecting {self.num_demos} demonstrations...")
    #     obs_full = env.reset()
    #     obs = obs_full[0]
    #     hand_dof_upper_limits = env.hand_dof_upper_limits
    #     hand_dof_lower_limits = env.hand_dof_lower_limits

    #     env._reset_idx(torch.arange(env.num_envs, device=env.device))
        
    #     max_iter = math.ceil(self.num_demos / env.num_envs)
    #     demo_counter, total_samples = 0, 0
    #     for iter in range(max_iter):
    #         # 随机采样目标姿态
    #         if random_sample:
    #             demo_indices = torch.randint(0, self.dataset.shape[0], (env.num_envs,))
    #         else:
    #             start_idx = demo_counter
    #             end_idx = min(start_idx + env.num_envs, self.dataset.shape[0])
    #             demo_indices = torch.arange(start_idx, end_idx)
    #             # 如果不足 num_envs，用最后一个补齐
    #             if demo_indices.shape[0] < env.num_envs:
    #                 pad_count = env.num_envs - demo_indices.shape[0]
    #                 pad_indices = demo_indices[-1].repeat(pad_count)
    #                 demo_indices = torch.cat([demo_indices, pad_indices])
    #             demo_counter += env.num_envs
    #         ### special operation
    #         # demo_indices += 3
    #         # self.dataset[1] = self.dataset[0]
    #         # self.object_scale[1] = self.object_scale[0]
    #         ### ends
    #         object_scale = self.object_scale[demo_indices]
    #         env.set_object_scale(object_scale)
    #         env.reset_object_state()

    #         target_qpos = self.dataset[demo_indices].clone()
    #         target_t = target_qpos[:, :3]
    #         target_r_euler_xyz = target_qpos[:, 3:6]
    #         init_t, init_r = sample_initial_guess(target_t, target_r_euler_xyz)

    #         initial_qpos = torch.zeros_like(target_qpos, dtype=torch.float, device=env.device)
    #         initial_qpos[:, :3], initial_qpos[:, 3:6] = init_t, init_r
    #         interpolated_qpos = interpolate_grasp_trajectory_tensor(
    #             initial_qpos, target_qpos, num_intermediate_pts=self.traj_len
    #         ) # (num_envs, num_intermediate_pts+2, num_joints)
    #         initial_qpos[:, 3:6] = global_to_local_euler(initial_qpos[:, 3:6])
    #         initial_vel = torch.zeros_like(initial_qpos, dtype=torch.float, device=env.device)
    #         env.set_hand_state(initial_qpos, initial_vel)

    #         prev_action = math_utils.scale_transform(
    #             initial_qpos[:, env.actuated_dof_indices],
    #             hand_dof_lower_limits,
    #             hand_dof_upper_limits
    #         )

    #         # expert trajectory
    #         traj_len = interpolated_qpos.shape[1] - 1
    #         for step in range(traj_len):
    #             expert_action_raw = interpolated_qpos[:, step + 1, env.actuated_dof_indices]
    #             expert_action_raw[:, 3:6] = global_to_local_euler(expert_action_raw[:, 3:6])
    #             expert_action = math_utils.scale_transform(
    #                 expert_action_raw, hand_dof_lower_limits, hand_dof_upper_limits
    #             )

    #             expert_actions_delta = expert_action - prev_action # (num_envs, act_dim)

    #             # 存储单环境的数据，而不是 flatten 所有 env
    #             for env_idx in range(env.num_envs):
    #                 self.observations.append(obs["policy"][env_idx].cpu().detach().numpy().copy())
    #                 self.actions.append(expert_actions_delta[env_idx].cpu().detach().numpy().copy())

    #             obs, _, _, _, _ = env.step(expert_action)
    #             # print(f"[DEBUG][train]: step {step}: raw observation: {obs}")
    #             prev_action = expert_action.clone()

    #         # post grasp trajectory - try to grasp as tight as possible
    #         root_dof = 6
    #         close_rate = 0.01
    #         n_dof = prev_action.shape[1]
    #         fingerbase_dof_indices = env.fingerbase_dof_indices # curl the first joint of each finger only
    #         hand_indices = torch.arange(root_dof, n_dof, device=env.device) # curl all joints of each finger

    #         for _ in range(grasp_steps):
    #             target_action = prev_action.clone()
    #             target_action[:, fingerbase_dof_indices] = torch.clamp(
    #                 prev_action[:, fingerbase_dof_indices] + close_rate, min=-1.0, max=1.0
    #             )

    #             expert_actions_delta = target_action - prev_action

    #             for env_idx in range(env.num_envs):
    #                 self.observations.append(obs["policy"][env_idx].cpu().detach().numpy().copy())
    #                 self.actions.append(expert_actions_delta[env_idx].cpu().detach().numpy().copy())

    #             obs, _, _, _, _ = env.step(target_action)
    #             prev_action = target_action.clone()

    #         if not env.success.any():
    #             print(f"[WARNING][Dataset] No successful grasp in iteration {iter+1}")

    #         # hold steps - keep the hand still
    #         for _ in range(hold_steps):
    #             zero_action = torch.zeros_like(expert_action, device=env.device)

    #             for env_idx in range(env.num_envs):
    #                 self.observations.append(obs["policy"][env_idx].cpu().detach().numpy().copy())
    #                 self.actions.append(zero_action[env_idx].cpu().detach().numpy().copy())

    #             obs, _, _, _, _ = env.step(prev_action)

    #         print(f"Collected demonstration {iter+1}/{max_iter}")

    #     print(f"Dataset created with {len(self.observations)} samples")
    #     env.close()

    def collect_demonstrations(self, random_sample: bool = False, grasp_steps: int = 10, hold_steps: int = 10):
        """ Since dynamic add and remove objs in the issaclab env is not supported, """
        
        print(f"Collecting {self.num_demos} demonstrations...")

        obj_code = args.obj_code
        num_envs = args.num_envs # number of envs to run in parallel
        num_demos = self.num_demos
        demo_indices_full: list = list(range(num_demos))
        failed_envs = []

        max_iter = math.ceil(num_demos / num_envs)
        demo_cnt = 0
        for iter in range(max_iter):
            # extract demos to be used in this iteration
            demo_indices = demo_indices_full[demo_cnt: min(demo_cnt + num_envs, num_demos)] # (num_envs)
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
            print("fuck3")
            env = ShadowHandGraspEnv(env_cfg, render_mode=None)
            assert args.device == self.device and self.device == env.device, f"Device mismatch: args {args.device}, dataset {self.device}, env {env.device}"
            print("fuck4")
            # this list maintains data for each env(traj) separately, which will be consistent after flattening
            trajectories_iter = [[] for _ in range(num_envs)]

            # start collecting data
            obs_full = env.reset()
            obs = obs_full[0]
            hand_dof_upper_limits = env.hand_dof_upper_limits
            hand_dof_lower_limits = env.hand_dof_lower_limits

            # sample initial hand pose
            target_qpos = self.dataset[demo_indices].clone()
            target_t = target_qpos[:, :3]
            target_r_euler_xyz = target_qpos[:, 3:6]
            init_t, init_r = sample_initial_guess(target_t, target_r_euler_xyz, device=self.device)

            initial_qpos = torch.zeros_like(target_qpos, dtype=torch.float, device=env.device)
            initial_qpos[:, :3], initial_qpos[:, 3:6] = init_t, init_r
            interpolated_qpos = interpolate_grasp_trajectory_tensor(
                initial_qpos, target_qpos, num_intermediate_pts=self.traj_len, mode="uneven", density_exponent=2.3
            ) # (num_envs, num_intermediate_pts+2, num_joints)
            initial_qpos[:, 3:6] = global_to_local_euler(initial_qpos[:, 3:6])
            initial_vel = torch.zeros_like(initial_qpos, dtype=torch.float, device=env.device)
            env.set_hand_state(initial_qpos, initial_vel)

            prev_action = math_utils.scale_transform(
                initial_qpos[:, env.actuated_dof_indices],
                hand_dof_lower_limits,
                hand_dof_upper_limits
            )

            # expert trajectory
            traj_len = interpolated_qpos.shape[1] - 1
            for step in range(traj_len):
                expert_action_raw = interpolated_qpos[:, step + 1, env.actuated_dof_indices]
                expert_action_raw[:, 3:6] = global_to_local_euler(expert_action_raw[:, 3:6])
                expert_action = math_utils.scale_transform(
                    expert_action_raw, hand_dof_lower_limits, hand_dof_upper_limits
                )

                expert_actions_delta = expert_action - prev_action # (num_envs, act_dim)

                # 存储单环境的数据，而不是 flatten 所有 env
                for env_idx in range(env.num_envs):
                    trajectories_iter[env_idx].append((
                        obs["policy"][env_idx].detach().cpu(),
                        expert_actions_delta[env_idx].detach().cpu(),
                    ))

                obs, _, _, _, _ = env.step(expert_action)
                # print(f"[DEBUG][train]: step {step}: raw observation: {obs}")
                prev_action = expert_action.clone()

            # post grasp trajectory - try to grasp as tight as possible
            root_dof = 6
            close_rate = 0.01
            n_dof = prev_action.shape[1]
            fingerbase_dof_indices = env.fingerbase_dof_indices # curl the first joint of each finger only
            hand_indices = torch.arange(root_dof, n_dof, device=env.device) # curl all joints of each finger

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

            # hold steps - keep the hand still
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
            world: World = World(env.sim)
            env.close()
            # clean up world
            if world.is_playing():
                world.stop()
                
            """Clear the current stage leaving the PhysicsScene and /World"""
            world.clear()
            """Destroys the World instance"""
            world.clear_instance()
            del env
            gc.collect()
            torch.cuda.empty_cache()

        # flatten the trajectory data
        assert len(self.observations) == 0 and len(self.actions) == 0, "Observations and actions should be empty before flattening."
        for traj in self.trajectory:
            start_idx = len(self.observations)
            for o, a in traj:
                self.observations.append(o)
                self.actions.append(a)
            end_idx = len(self.observations)
            self.trajectory_indices.append((start_idx, end_idx))
        
        print(f"Dataset created with {len(self.observations)} samples")
        print(f"Failed demos (Q1 <= 0.001): {failed_envs}")

    def filter(self, inplace=True):
        obs = torch.stack(self.observations)
        act = torch.stack(self.actions)
        good = torch.isfinite(obs).all(dim=1) & torch.isfinite(act).all(dim=1)
        if not good.all():
            print(f"[WARNING] removing {(~good).sum().item()} / {len(good)} samples with NaN or Inf values")


        new_obs, new_act = obs[good], act[good]

        new_traj_indices = []
        cursor = 0
        for (start, end) in self.trajectory_indices:
            mask = good[start:end]
            kept = int(mask.sum().item())
            if kept > 0:
                new_traj_indices.append((cursor, cursor + kept))
                cursor += kept

        if inplace:
            self.observations: list = [o for o  in new_obs]
            self.actions: list = [a for a in new_act]
            self.trajectory_indices = new_traj_indices
        return new_obs, new_act, new_traj_indices

    def __len__(self):
        return len(self.observations)
    
    def __getitem__(self, idx):
        return (
            self.observations[idx].flatten(),
            self.actions[idx].flatten()
        )

def main():
    # path
    dataset_dir = args.dataset_dir
    demo_path = os.path.join(dataset_dir, args.obj_code, "qpos.pt")
    object_scale_path = os.path.join(dataset_dir, args.obj_code, "scale.npy")
    # Environment configuration
    # env_cfg = ShadowHandGraspWristFreeEnvCfg(
    #     num_envs=args.num_envs, 
    #     object_code=args.obj_code,
    #     action_mode="discrete"
    # )
    # env = ShadowHandGraspEnv(env_cfg, render_mode=None)
    
    # Create dataset
    dataset = ImitationLearningDataset(
        demo_path=demo_path,
        object_scale_path=object_scale_path,
        gpu=args.gpu,
        num_demos=args.num_demos,
        traj_len=args.traj_len,
    )
    dataset.collect_demonstrations(random_sample=False)
    dataset.filter()
    
    # Split dataset
    num_trajectory = len(dataset.trajectory_indices)
    num_train = round(0.9 * num_trajectory)
    # shuffle the trajectories
    perm = torch.randperm(num_trajectory).tolist()
    trajectory_indices = [dataset.trajectory_indices[i] for i in perm]
    train_trajectory = trajectory_indices[:num_train]
    val_trajectory = trajectory_indices[num_train:]

    train_indices = [i for (start, end) in train_trajectory for i in range(start, end)]
    val_indices = [i for (start, end) in val_trajectory for i in range(start, end)]

    train_dataset = Subset(dataset, train_indices)
    val_dataset = Subset(dataset, val_indices)
    if len(train_dataset) == 0 or len(val_dataset) == 0:
        train_size = int(0.9 * len(dataset))
        val_size = len(dataset) - train_size
        train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
        print("[WARNING]: Not enough trajectories to split. Use random_split instead.")

    print(f"[INFO]: Dataset is built. Train trajecotries: {len(train_trajectory)}.")
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset, 
        batch_size=args.batch_size, 
        shuffle=True,
        num_workers=0,
        pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=args.batch_size, 
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )
    
    # Initialize policy network
    sample_obs, sample_act = dataset[0] # flattened (num_envs * obs_dim_single)
    obs_dim = sample_obs.shape[0]
    act_dim = sample_act.shape[0]
    print(f"[INFO]: sample_obs shape: {sample_obs.shape}, sample_act shape: {sample_act.shape}")

    policy = GraspingPolicy(obs_dim, act_dim).cuda() # a simple MLP
    
    # Loss and optimizer
    criterion = nn.L1Loss()
    optimizer = optim.Adam(policy.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5
    )
    
    # Create save directory
    save_dir = os.path.join(args.save_dir, args.obj_code)
    os.makedirs(save_dir, exist_ok=True)
    
    # Training loop
    best_val_loss = float('inf')
    print(f"[INFO]: Starting training for {args.epochs} epochs...")
    for epoch in range(args.epochs):
        # Training phase
        policy.train()
        train_loss = 0.0
        for batch_idx, (obs, actions) in enumerate(train_loader):
            if not torch.isfinite(obs).all() or not torch.isfinite(actions).all():
                print(f"[SKIP] non-finite batch at {batch_idx}, skipping")
                continue

            obs, actions = obs.cuda(), actions.cuda() # (batch_size, dim)

            if args.noise_scale > 0.0:
                action_noise = 1.0 + torch.randn_like(actions) * args.noise_scale
                actions = actions * action_noise
            
            # Forward pass
            pred_actions = policy(obs)
            loss = criterion(pred_actions, actions)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            
            if batch_idx % 100 == 0:
                print(f"Epoch {epoch+1}/{args.epochs} | Batch {batch_idx}/{len(train_loader)} | Loss: {loss.item():.6f}")
        
        avg_train_loss = train_loss / len(train_loader)
        
        # Validation phase
        policy.eval()
        val_loss = 0.0
        with torch.no_grad():
            for obs, actions in val_loader:
                obs, actions = obs.cuda(), actions.cuda()
                pred_actions = policy(obs)
                loss = criterion(pred_actions, actions)
                val_loss += loss.item()
        
        avg_val_loss = val_loss / len(val_loader)
        scheduler.step(avg_val_loss)
        
        print(f"Epoch {epoch+1}/{args.epochs} | "
              f"Train Loss: {avg_train_loss:.6f} | Val Loss: {avg_val_loss:.6f}")
        
        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': policy.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': avg_val_loss,
            }, os.path.join(save_dir, f"{args.model_name}.pth"))
            print(f"Saved new best model with val loss: {avg_val_loss:.6f}")
        
        # Save periodic checkpoint
        if not args.save_best_only and (epoch + 1) % 10 == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': policy.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': avg_val_loss,
            }, os.path.join(save_dir, f"checkpoint_epoch_{epoch+1}.pth"))
    
    # Final evaluation and save
    print("Training completed!")
    torch.save(policy.state_dict(), os.path.join(save_dir, f"{args.model_name}_final.pth"))

if __name__ == "__main__":
    model = LPI()
    main()
    simulation_app.close()