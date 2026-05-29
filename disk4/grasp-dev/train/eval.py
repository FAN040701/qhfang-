import os, sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import argparse
import torch
import torch.nn as nn
import numpy as np
import logging

from isaaclab.app import AppLauncher
parser = argparse.ArgumentParser("Run inference for trained GraspingPolicy")
parser.add_argument("--obj_code", type=str, default="core-bottle-1a7ba1f4c892e2da30711cdbdbc73924")
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--checkpoint", type=str, default=None)
parser.add_argument("--traj_len", type=int, default=75, help="Length of each trajectory")
parser.add_argument("--max_steps", type=int, default=300)
parser.add_argument("--episodes", type=int, default=3)
parser.add_argument("--save_video", action="store_true", help="若你接好了录像器，可自行在 env 内部实现")
# 继承 AppLauncher 参数（包含 --headless 等）
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.checkpoint is None:
    args.checkpoint = os.path.join("checkpoints", args.obj_code, "best_model.pth")

# 启动 Isaac App
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import isaaclab.utils.math as math_utils  # 若需要，可移除
from env.shadowhand_grasp_env import ShadowHandGraspEnv
from env.shadowhand_grasp_env_cfg import ShadowHandGraspWristFreeEnvCfg
from LPI.LPI import LPI  # 与训练脚本保持一致（某些初始化可能依赖）
from models.policy import GraspingPolicy
from utils.math_utils import interpolate_grasp_trajectory_tensor, global_to_local_euler, sample_initial_guess

def load_policy(checkpoint_path, input_dim, act_dim, device):
    policy = GraspingPolicy(input_dim, act_dim).to(device)
    if not os.path.exists(checkpoint_path):
        # 兼容 best_model.pth / final_model.pth 两种保存方式
        alt1 = os.path.join(os.path.dirname(checkpoint_path), "best_model.pth")
        alt2 = os.path.join(os.path.dirname(checkpoint_path), "final_model.pth")
        if os.path.exists(alt1): checkpoint_path = alt1
        elif os.path.exists(alt2): checkpoint_path = alt2
        else:
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location=device)
    state_dict = ckpt.get("model_state_dict", ckpt)
    policy.load_state_dict(state_dict, strict=True)
    policy.eval()
    print(f"[INFO] Loaded checkpoint: {checkpoint_path}")
    return policy

def infer_episode(env, policy, device, traj_len, max_steps=150, demo_idx: list = None, render=False):
    """
    推理一整集：策略预测动作增量 -> 与上一步动作相加 -> 形成绝对动作（[-1,1]） -> env.step(action)
    """
    # === 新增：加载演示数据 ===
    with open(env.cfg.demo_path, "rb") as f:
        dataset = torch.load(f, weights_only=False).to(env.device)  # [num_demos, num_joints]
        if not isinstance(dataset, torch.Tensor):
            raise TypeError(f"Expected dataset to be a tensor, got {type(dataset)}")
        if dataset.ndim != 2:
            raise ValueError(f"Expected dataset to be 2D, got {dataset.ndim}D with shape {dataset.shape}")

    with open(env.cfg.object_scale_path, "rb") as f:
        object_scale = torch.tensor(np.load(f, allow_pickle=True), dtype=float, device=env.device)

    # 按数据集随机采样一个 demo
    if demo_idx is None:
        demo_idx = torch.randint(0, dataset.shape[0], (env.num_envs,))
    else:
        demo_idx = torch.tensor(demo_idx, dtype=int, device=env.device)

    # demo_idx += 3
    # logging.debug(f"Using demo indices: {demo_idx.cpu().numpy()}")
    # logging.debug(f"dataset shape: {dataset.shape}")
    target_qpos = dataset[demo_idx].clone()
    target_t = target_qpos[:, :3]
    target_r_euler_xyz = target_qpos[:, 3:6]

    # === reset 环境 ===
    obs_full = env.reset()
    obs = obs_full[0]  # 与训练/采集数据一致：第一个返回是 dict
    obs_tensor = torch.as_tensor(obs["policy"], dtype=torch.float32, device=device)
    num_envs = obs_tensor.shape[0]

    # === 用与采集一致的方式初始化手部位置 ===
    hand_dof_upper_limits = env.hand_dof_upper_limits
    hand_dof_lower_limits = env.hand_dof_lower_limits
    init_t, init_r = sample_initial_guess(target_t, target_r_euler_xyz, num_envs=num_envs)
    initial_qpos = torch.zeros_like(target_qpos, dtype=torch.float, device=env.device)
    initial_qpos[:, :3], initial_qpos[:, 3:6] = init_t, init_r
    interpolated_qpos = interpolate_grasp_trajectory_tensor(
        initial_qpos, target_qpos, num_intermediate_pts=traj_len
    ) # (num_envs, num_intermediate_pts+2, num_joints)
    initial_qpos[:, 3:6] = global_to_local_euler(initial_qpos[:, 3:6])
    initial_vel = torch.zeros_like(initial_qpos, dtype=torch.float, device=env.device)
    env.set_hand_state(initial_qpos, initial_vel)

    # 动作维度：优先使用 env.actuated_dof_indices；否则退回 action_space
    if hasattr(env, "actuated_dof_indices"):
        act_dim = len(env.actuated_dof_indices)
    else:
        try:
            act_dim = env.action_space.shape[0]
        except Exception:
            raise RuntimeError("无法从环境推断 action 维度，请确认 env 提供 actuated_dof_indices 或 action_space")

    # normalized abs prev action 初始化为初始手部位置（与训练保持一致）
    prev_action = math_utils.scale_transform(
        initial_qpos[:, env.actuated_dof_indices], 
        hand_dof_lower_limits, 
        hand_dof_upper_limits
    )

    criterion = nn.MSELoss()
    ep_rewards = torch.zeros(num_envs, dtype=torch.float32, device=device)
    for t in range(max_steps):
        obs_tensor = torch.as_tensor(obs["policy"][0], dtype=torch.float32, device=device).view(num_envs, -1)

        with torch.no_grad():
            action_delta = policy(obs_tensor)

            expert_action_raw = interpolated_qpos[:, min(t+1, traj_len+1), env.actuated_dof_indices]
            expert_action_raw[:, 3:6] = global_to_local_euler(expert_action_raw[:, 3:6])
            expert_action = math_utils.scale_transform(
                expert_action_raw, hand_dof_lower_limits, hand_dof_upper_limits
            )
            expert_delta = expert_action - prev_action

            loss = criterion(action_delta, expert_delta)
            if t == 0:
                first_step_loss = loss.item()
                print(f"[DEBUG][eval] First step MSE loss: {first_step_loss:.6f}")

            # do not apply action if success
            success_mask = torch.as_tensor(env.success, dtype=torch.bool, device=device)
            if success_mask.any():
                print(f"[INFO][eval] Episode {t+1}/{max_steps}: {success_mask.sum()} environments already succeeded, skipping action.")
                action_delta[success_mask] = 0.0

            action_abs = torch.clamp(prev_action + action_delta, -1.0, 1.0)

        obs, reward, terminated, truncated, info = env.step(action_abs)
        prev_action = action_abs.detach()

        ep_rewards += torch.as_tensor(reward, dtype=torch.float32, device=device)

        if render and hasattr(env, "render"):
            try:
                env.render()
            except Exception:
                pass

        # if isinstance(terminated, (np.ndarray, torch.Tensor)) or isinstance(truncated, (np.ndarray, torch.Tensor)):
        #     done_mask = torch.as_tensor(terminated, dtype=torch.bool, device=device) | torch.as_tensor(truncated, dtype=torch.bool, device=device)
        #     if done_mask.any():
        #         done_ids = torch.nonzero(done_mask, as_tuple=False).squeeze(-1)
        #         if hasattr(env, "_reset_idx"):
        #             env._reset_idx(done_ids)
        #         prev_action[done_ids] = torch.zeros((len(done_ids), act_dim), device=device)
        # else:
        #     if terminated or truncated:
        #         if hasattr(env, "reset"):
        #             obs_full = env.reset()
        #             obs = obs_full[0]
        #             prev_action.zero_()
        #             continue

    return ep_rewards.detach().cpu().numpy()

def main():
    # （可选）与训练保持一致
    _lpi = LPI()

    # 构建环境（与训练时相同的 cfg）
    env_cfg = ShadowHandGraspWristFreeEnvCfg(
        num_envs=args.num_envs,
        object_code=args.obj_code,
        action_mode="discrete",   # 与训练保持一致
    )
    # 可视化：不传 render_mode 或传 None 时，Isaac 一般会根据 headless 决定是否开窗
    env = ShadowHandGraspEnv(env_cfg, render_mode=None)

    # 通过一次 reset/obs 推断维度，保证与训练一致
    obs_full = env.reset()
    obs = obs_full[0] # {'policy': (tensor([[]], device='cuda:0', grad_fn=<CatBackward0>),)}
    print(f"[DEBUG]: observation: {obs}")
    obs_dim = int(np.prod(obs["policy"].shape[1:]))  # 每个 env 的观测维度（flatten）
    if hasattr(env, "actuated_dof_indices"):
        act_dim = len(env.actuated_dof_indices)
    else:
        try:
            act_dim = env.action_space.shape[0]
        except Exception:
            raise RuntimeError("无法从环境推断 action 维度。")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy = load_policy(args.checkpoint, obs_dim, act_dim, device)

    # 运行多集评估/可视化
    all_returns = []
    for ep in range(args.episodes):
        ep_ret = infer_episode(env, policy, device, traj_len=args.traj_len, max_steps=args.max_steps, demo_idx=[0])
        all_returns.append(ep_ret)
        print(f"[INFO] Episode {ep+1}/{args.episodes} return (per-env): {np.round(ep_ret, 3)}")

    # 清理
    env.close()
    simulation_app.close()

if __name__ == "__main__":
    logging.basicConfig(level=logging.DEBUG)
    main()

"""
用法示例：
1) 可视化（不开 --headless）：
   python eval.py --obj_code core-bottle-1a7ba1f4c892e2da30711cdbdbc73924 --num_envs 2 --episodes 2 --max_steps 400

2) 纯无头跑（适合远程/服务器）：
   python eval.py --headless --num_envs 8 --episodes 5 --max_steps 300

3) 指定模型：
   python eval.py --checkpoint ./checkpoints/best_model.pth
"""
