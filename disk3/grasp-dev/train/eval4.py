"""
Eval4: Evaluation for GraspNetV4 (Progressive Fusion + Residual)

评估 GraspNetV4 训练的策略:
- 主分支 (HCO): 仅使用 hand-centric observation 的基础策略
- 辅助分支 (OCO): 点云信息作为残差补充
- 门控融合: 可学习权重控制两分支贡献

Author: Wenzhuang Lyu
"""

import os, sys, math, gc, json, time
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import argparse
import wandb
import torch
import torch.nn as nn
import numpy as np
import logging

from isaaclab.app import AppLauncher
parser = argparse.ArgumentParser("Run inference for trained GraspNetV4 Policy")
parser.add_argument("--gpu", default=0, type=int)
parser.add_argument("--obj_list_file", type=str, default=None,
                    help="Path to txt file containing list of object codes, one per line")
parser.add_argument("--obj_code", type=str, default="core-bottle-1ae823260851f7d9ea600d1a6d9f6e07")
parser.add_argument("--num_tests", type=int, default=10, 
                    help="Number of tests to run. episodes_to_run = num_tests // num_envs")
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--checkpoint", type=str, default="checkpoints/v4")
parser.add_argument("--model", type=str, default="graspnet_v4_best")
parser.add_argument("--model_type", type=str, default="v4", choices=["v4", "hco", "oco"])
parser.add_argument("--dataset_dir", type=str, default="/media/disk3/wenzhuang/Data/dexgraspnet", 
                    help="Path to the dataset root")
parser.add_argument("--demo_dir", type=str, default="/media/disk3/wenzhuang/DexGraspNet/data/dataset",
                    help="Path to the demo directory. Contains <obj_code>.npy files")
parser.add_argument("--summary", type=str, default=None)
parser.add_argument("--half_traj", action="store_true", 
                    help="Whether to start from the middle of the trajectory")
parser.add_argument("--traj_len", type=int, default=75, 
                    help="Length of each trajectory")
parser.add_argument("--max_steps", type=int, default=200, 
                    help="Max steps per episode")
# GraspNetV4 specific
parser.add_argument("--hidden_dim", type=int, default=256, help="Hidden dimension")
parser.add_argument("--oco_points", type=int, default=1000, help="Number of point cloud points")
parser.add_argument("--oco_feat_dim", type=int, default=4, help="Point feature dimension")
parser.add_argument("--use_hco_only", action="store_true", 
                    help="Whether to use HCO branch only (no point cloud)")
# 继承 AppLauncher 参数（包含 --headless 等）
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.device = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"

# 启动 Isaac App
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

from isaacsim.core.api.world import World
import isaaclab.utils.math as math_utils
from env.shadowhand_grasp_env import ShadowHandGraspEnv
from env.shadowhand_grasp_env_cfg import ShadowHandGraspWristFreeEnvCfg, ShadowHandGraspWREnvCfg
from LPI.LPI import LPI
from grasp_utils.math_utils import interpolate_grasp_trajectory_tensor, global_to_local_euler, sample_initial_guess
from grasp_utils.extract_demo import extract_demo2
from grasp_utils.dataset_utils import normalize_oco_batch
from models.advanced_policy import GraspNetV4, GraspNetV4_HCO, GraspNetV4_OCO, GraspNetV4_OCO_MLP
from grasp_utils.obs_config import (
    SDF_DIM, GRAD_DIM, HCO_DIM, OCO_DIM, HAND_DOF_DIM, MAIN_DIM, ACT_DIM, OBS_DIM,
    split_observation
)


# ============ GraspNetV4 Wrapper with Input Normalization ============
class GraspNetV4Wrapper(nn.Module):
    """GraspNetV4 with input normalization for stable training."""
    def __init__(
        self,
        model_type: str,
        hco_dim: int = HCO_DIM,
        oco_points: int = 1000,
        oco_feat_dim: int = 4,
        hand_pose_dim: int = HAND_DOF_DIM,
        action_dim: int = ACT_DIM,
        hidden_dim: int = 256,
        oco_dropout: float = 0.3,
    ):
        super().__init__()
        self.model_type = model_type
        
        self.hco_dim = hco_dim
        self.oco_points = oco_points
        self.oco_feat_dim = oco_feat_dim
        
        if self.model_type in ['v4', 'hco']:
            self.hco_norm = nn.LayerNorm(hco_dim)
        else:
            # 在 oco 模式下不注册这个参数，避免 DDP 报错
            self.hco_norm = None 

        if self.model_type in ['v4', 'oco']:
            self.oco_norm = nn.LayerNorm(oco_feat_dim)
        else:
            self.oco_norm = None
            
        self.hand_pose_norm = nn.LayerNorm(hand_pose_dim)
        
        if self.model_type == 'v4':
            print("[INFO] Initializing GraspNetV4 full model")
            self.model = GraspNetV4(
                hco_dim=hco_dim,
                oco_feat_dim=oco_feat_dim,
                action_dim=action_dim,
                hidden_dim=hidden_dim,
                oco_dropout=oco_dropout,
            )
        elif self.model_type == 'hco':
            print("[INFO] Initializing GraspNetV4 HCO-only model")
            self.model = GraspNetV4_HCO(
                hco_dim = HCO_DIM,
                hand_pose_dim = HAND_DOF_DIM,
                action_dim=action_dim,
                hidden_dim=hidden_dim
            )
        elif self.model_type == 'oco':
            print("[INFO] Initializing GraspNetV4 OCO-only model")
            self.model = GraspNetV4_OCO(
                oco_feat_dim=oco_feat_dim,
                hand_pose_dim=HAND_DOF_DIM,
                action_dim=action_dim,
                hidden_dim=hidden_dim 
            )
            # self.model = GraspNetV4_OCO_MLP(
            #     num_points=1000,
            #     oco_feat_dim=oco_feat_dim,
            #     hand_pose_dim=HAND_DOF_DIM,
            #     action_dim=action_dim,
            #     hidden_dim=hidden_dim
            # )
        
    def forward(self, hco: torch.Tensor, oco: torch.Tensor, hand_pose: torch.Tensor, use_oco: bool = True) -> torch.Tensor:
        hco = torch.nan_to_num(hco, nan=0.0, posinf=0.0, neginf=0.0)
        oco = torch.nan_to_num(oco, nan=0.0, posinf=0.0, neginf=0.0)
        hand_pose = torch.nan_to_num(hand_pose, nan=0.0, posinf=0.0, neginf=0.0)
        
        if self.model_type == 'v4':
            hco = self.hco_norm(hco)
            oco = self.oco_norm(oco)
            hand_pose = self.hand_pose_norm(hand_pose)
            return self.model(hco, oco, use_oco=use_oco)
        
        elif self.model_type == 'hco':
            hco = self.hco_norm(hco)
            hand_pose = self.hand_pose_norm(hand_pose)
            return self.model(hco, hand_pose)
        
        elif self.model_type == 'oco':
            oco = self.oco_norm(oco)
            hand_pose = self.hand_pose_norm(hand_pose)
            return self.model(oco, hand_pose)
    
    def get_fusion_gate(self) -> float:
        if self.model_type == 'v4':
            return torch.sigmoid(self.model.fusion_gate).item()
        else:
            return 0.0


def load_policy_v4(checkpoint_path, device, model_type, hidden_dim=256, oco_points=1000, oco_feat_dim=4):
    """Load GraspNetV4 policy from checkpoint."""
    print(f"[INFO] Loading GraspNetV4 policy from {checkpoint_path} ...")
    
    policy = GraspNetV4Wrapper(
        model_type=model_type,
        hco_dim=HCO_DIM,
        oco_points=oco_points,
        oco_feat_dim=oco_feat_dim,
        action_dim=ACT_DIM,
        hidden_dim=hidden_dim,
        oco_dropout=0.0
    ).to(device)
    
    if not os.path.exists(checkpoint_path):
        # Try alternative checkpoint paths
        alt1 = os.path.join(os.path.dirname(checkpoint_path), "graspnet_v4_best.pth")
        alt2 = os.path.join(os.path.dirname(checkpoint_path), "graspnet_v4_final.pth")
        if os.path.exists(alt1): 
            checkpoint_path = alt1
        elif os.path.exists(alt2): 
            checkpoint_path = alt2
        else:
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    
    ckpt = torch.load(checkpoint_path, map_location=device)
    state_dict = ckpt.get("model_state_dict", ckpt)
    new_state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
    policy.load_state_dict(new_state_dict, strict=True)
    policy.eval()
    
    # Print model info
    if "fusion_gate" in ckpt:
        print(f"[INFO] Loaded checkpoint fusion_gate: {ckpt['fusion_gate']:.4f}")
    if "val_loss" in ckpt:
        print(f"[INFO] Loaded checkpoint val_loss: {ckpt['val_loss']:.6f}")
    
    print(f"[INFO] Loaded checkpoint: {checkpoint_path}")
    return policy


def infer_episode(policy, obj_code, demo, scale, traj_len, max_steps=150, 
                  demo_indices: list=None, start_idx=0, use_hco_only=False):
    """
    推理一整集：策略预测动作增量 -> 与上一步动作相加 -> 形成绝对动作（[-1,1]） -> env.step(action)
    
    Args:
        use_hco_only: If True, only use HCO branch (no point cloud)
    """
    # build env
    env_cfg = ShadowHandGraspWREnvCfg(
        num_envs=args.num_envs,
        dataset_dir=args.dataset_dir,
        demo_dir=args.demo_dir,
        object_code=obj_code,
        demo_indices=demo_indices,
        action_mode="discrete",
    )
    env = ShadowHandGraspEnv(env_cfg, render_mode=None)
    device = env.device

    # === 加载演示数据 ===
    dataset = demo.to(dtype=torch.float32, device=device)
    obj_scale = scale.to(dtype=torch.float32, device=device)

    if demo_indices is None:
        demo_indices = torch.randint(0, dataset.shape[0], (env.num_envs,))
    else:
        demo_indices = torch.tensor(demo_indices, dtype=int, device=device)

    target_qpos = dataset[demo_indices].clone()
    target_t = target_qpos[:, :3]
    target_r_euler_xyz = target_qpos[:, 3:6]

    # === reset 环境 ===
    obs_full = env.reset()
    obs = obs_full[0]
    obs_tensor = obs["policy"]
    num_envs = obs_tensor.shape[0]

    # === initialize hand pos ===
    hand_dof_upper_limits = env.hand_dof_upper_limits
    hand_dof_lower_limits = env.hand_dof_lower_limits
    init_t, init_r = sample_initial_guess(target_t, target_r_euler_xyz, num_envs=num_envs, device=device)
    initial_qpos = torch.zeros_like(target_qpos)
    initial_qpos[:, :3], initial_qpos[:, 3:6] = init_t, init_r
    
    # build expert trajectory
    interpolated_qpos = interpolate_grasp_trajectory_tensor(
        initial_qpos, target_qpos, num_intermediate_pts=traj_len, mode="uneven", density_exponent=2.5
    )

    start_idx = int(np.clip(start_idx, 0, traj_len + 1))
    start_qpos = interpolated_qpos[:, start_idx].clone()
    start_qpos[:, 3:6] = global_to_local_euler(start_qpos[:, 3:6])
    start_vel = torch.zeros_like(start_qpos, dtype=torch.float, device=env.device)
    env.set_hand_state(start_qpos, start_vel)

    if hasattr(env, "transZ_dof_index"):
        palm_z_idx = env.transZ_dof_index
    else:
        palm_z_idx = 2

    # normalized abs prev action 初始化为初始手部位置
    action_abs = None
    prev_action = math_utils.scale_transform(
        start_qpos[:, env.actuated_dof_indices], 
        hand_dof_lower_limits, 
        hand_dof_upper_limits
    )

    criterion = nn.L1Loss()
    loss_values = []
    ep_rewards = torch.zeros(num_envs, dtype=torch.float32, device=device)
    lift_speed = 0.005
    ep_success_mask = torch.zeros(num_envs, dtype=torch.bool, device=device)
    
    # snapshot for new success
    saved = torch.zeros(num_envs, dtype=torch.bool, device=device)
    saved_action = [None] * num_envs
    saved_scale = [None] * num_envs
    all_Q1, success_Q1 = [], []
    max_Q1_per_env = torch.full((num_envs,), 0.0, device=device)
    
    for t in range(max_steps):
        obs_tensor = obs["policy"].view(num_envs, -1)

        # === Split obs into hco and oco ===
        obs_split = split_observation(obs_tensor)
        hco = obs_split['hco']  # (num_envs, MAIN_DIM)
        oco_flat = obs_split['oco']  # (num_envs, OCO_DIM)
        hand_pose = obs_split['hand_pose']
        
        # Reshape OCO to (B, N, C) for PointNet
        oco = oco_flat.view(num_envs, args.oco_points, args.oco_feat_dim)
        
        # Replace NaN/Inf and clip
        hco = torch.nan_to_num(hco, nan=0.0, posinf=0.0, neginf=0.0)
        oco = torch.nan_to_num(oco, nan=0.0, posinf=0.0, neginf=0.0)
        hand_pose = torch.nan_to_num(hand_pose, nan=0.0, posinf=0.0, neginf=0.0)
        hco = torch.clamp(hco, min=-1000.0, max=1000.0)
        oco = torch.clamp(oco, min=-1000.0, max=1000.0)
        hand_pose = torch.clamp(hand_pose, min=-1000.0, max=1000.0)

        with torch.no_grad():
            action_delta = policy(hco, oco, hand_pose, use_oco=not use_hco_only)

        Q1 = env.get_Q1()
        max_Q1_per_env = torch.maximum(max_Q1_per_env, Q1)
        all_Q1.append(Q1.detach().cpu())

        expert_action_raw = interpolated_qpos[:, min(start_idx + t + 1, traj_len+1), env.actuated_dof_indices]
        expert_action_raw[:, 3:6] = global_to_local_euler(expert_action_raw[:, 3:6])
        expert_action = math_utils.scale_transform(
            expert_action_raw, hand_dof_lower_limits, hand_dof_upper_limits
        )
        expert_delta = expert_action - prev_action

        loss = criterion(action_delta, expert_delta)
        loss_values.append(loss.item())

        # do not apply action if success
        success_mask_step = (torch.as_tensor(env.success, dtype=torch.bool, device=device)) \
                            & (Q1 > env.cfg.Q1_success_threshold)
        new_success = success_mask_step & (~saved)
        if new_success.any():
            for idx in torch.where(new_success)[0]:
                saved[idx] = True
                saved_action[idx] = action_abs[idx].detach().cpu().clone()
                saved_scale[idx] = obj_scale[idx].detach().cpu().clone()

        ep_success_mask |= success_mask_step
        if ep_success_mask.any():
            print(f"[INFO][eval] Episode {t+1}/{max_steps}: {ep_success_mask.sum()} environments succeeded.")
            success_Q1.append(Q1[ep_success_mask].detach().cpu())
            action_delta[ep_success_mask] = 0.0

        action_abs = torch.clamp(prev_action + action_delta, -1.0, 1.0)

        obs, reward, terminated, truncated, info = env.step(action_abs)
        prev_action = action_abs.detach()

        ep_rewards += torch.as_tensor(reward, dtype=torch.float32, device=device)

    """ end and wrap up return values """
    clean_up(env)
    all_Q1 = max_Q1_per_env.detach().cpu().numpy()
    success_Q1 = max_Q1_per_env[ep_success_mask].detach().cpu().numpy()
    saved_action = [x.numpy() for x in saved_action if x is not None]
    saved_scale = [x.numpy() for x in saved_scale if x is not None]
    avg_loss = float(np.mean(loss_values)) if len(loss_values) > 0 else 0.0
    if len(saved_action) > 0:
        saved_action = np.stack(saved_action)
        saved_scale = np.stack(saved_scale)
    else:
        saved_action, saved_scale = np.array([]), np.array([])
    return (
        ep_rewards.detach().cpu().numpy(), 
        ep_success_mask.detach().cpu().numpy(),
        all_Q1,
        success_Q1,
        saved_action,
        saved_scale,
        avg_loss
    )


def clean_up(env):
    world: World = World(env.sim)
    env.close()
    if world.is_playing():
        world.stop() 
    world.clear()
    world.clear_instance()
    del env
    gc.collect()
    torch.cuda.empty_cache()


def evaluate_single_object(obj_code: str, policy):
    demo_tensor, scale_tensor = extract_demo2(args.demo_dir, obj_code)
    num_tests = args.num_tests
    if args.num_tests < 1:
        num_tests = demo_tensor.shape[0]

    # 运行多集评估
    ret: list = []
    successes: list = []
    all_Q1_values, success_Q1_values = [], []
    all_success_q, all_success_scale = [], []
    all_losses = []
    max_iter = math.ceil(num_tests / args.num_envs)
    demo_indices_full = list(range(num_tests))
    demo_cnt = 0
    
    for ep in range(max_iter):
        demo_indices = demo_indices_full[demo_cnt: min(demo_cnt + args.num_envs, num_tests)]
        if len(demo_indices) < args.num_envs:
            pad_count = args.num_envs - len(demo_indices)
            pad_indices = [demo_indices[-1]] * pad_count
            demo_indices = demo_indices + pad_indices

        start_idx = 30 if args.half_traj else 0
        ep_ret, ep_success, all_Q1, success_Q1, ep_saved_actions, ep_saved_scales, ep_avg_loss = infer_episode(
            policy, obj_code, demo_tensor, scale_tensor, 
            traj_len=args.traj_len, max_steps=args.max_steps, 
            demo_indices=demo_indices, start_idx=start_idx,
            use_hco_only=args.use_hco_only
        )
        ret.append(ep_ret)
        successes.extend(ep_success)
        all_Q1_values.extend(all_Q1)
        success_Q1_values.extend(success_Q1)
        all_success_q.extend(ep_saved_actions)
        all_success_scale.extend(ep_saved_scales)
        all_losses.append(ep_avg_loss)
        print(f"[INFO] Episode {ep+1}/{max_iter} return (per-env): {np.round(ep_ret, 3)}")
        demo_cnt += args.num_envs

    success_rate = np.mean(successes)
    avg_Q1_all = np.mean(all_Q1_values)
    avg_Q1_success = np.mean(success_Q1_values) if len(success_Q1_values) > 0 else 0.0
    diversity_std = np.std(all_success_q, axis=0).mean() if len(all_success_q) > 0 else 0.0
    avg_loss = np.mean(all_losses)

    result = {
        "obj_code": obj_code,
        "success_rate": float(success_rate),
        "num_success": int(sum(successes)),
        "num_total": int(len(successes)),
        "avg_Q1_all": float(avg_Q1_all),
        "avg_Q1_success": float(avg_Q1_success),
        "diversity": float(diversity_std),
        "avg_loss": float(avg_loss),
        "use_hco_only": args.use_hco_only,
    }

    if args.summary is not None:
        summary_path = os.path.join(args.summary, obj_code)
        os.makedirs(summary_path, exist_ok=True)
        with open(os.path.join(summary_path, "summary.json"), "w", encoding="utf-8") as f:
            json.dump(result, f, indent=4, ensure_ascii=False)
        np.savez_compressed(
            os.path.join(summary_path, "successful_poses.npz"),
            qpos=np.array(all_success_q) if len(all_success_q) > 0 else np.array([]),
            scale=np.array(all_success_scale) if len(all_success_scale) > 0 else np.array([])
        )
        print(f"[INFO] Summary written to {summary_path}/summary.json")

    print(f"[RESULT] {obj_code} success: {success_rate*100:.2f}% "
          f"Q1={avg_Q1_all:.4f} (succ={avg_Q1_success:.4f}) div={diversity_std:.4f}")
    return result


def evaluate_multi():
    device = args.device
    
    # Load policy once for all objects
    checkpoint = os.path.join(args.checkpoint, args.model + ".pth")
    policy = load_policy_v4(
        checkpoint, device, 
        model_type=args.model_type,
        hidden_dim=args.hidden_dim,
        oco_points=args.oco_points,
        oco_feat_dim=args.oco_feat_dim
    )
    
    # Get fusion gate value
    fusion_gate = policy.get_fusion_gate()
    print(f"[INFO] Model fusion gate: {fusion_gate:.4f}")
    
    if args.obj_list_file:
        with open(args.obj_list_file, "r") as f:
            obj_codes = [line.strip() for line in f.readlines() if line.strip()]
    elif args.obj_code:
        obj_codes = [args.obj_code]
    else:
        raise ValueError("You must specify either --obj_code or --obj_list_file")
    
    all_results = []
    for i, obj_code in enumerate(obj_codes):
        try:
            result = evaluate_single_object(obj_code, policy)
            all_results.append(result)
            wandb.log({
                "num_object": i + 1,
                "object_code": obj_code,
                "success_rate": result["success_rate"],
                "avg_Q1_all": result["avg_Q1_all"],
                "avg_Q1_success": result["avg_Q1_success"],
                "avg_loss": result["avg_loss"],
                "fusion_gate": fusion_gate,
            })
        except Exception as e:
            print(f"[ERROR] Failed to evaluate {obj_code}: {e}")
            import traceback
            traceback.print_exc()

    # 汇总整体统计
    if len(all_results) > 0 and args.summary is not None:
        all_summary_path = os.path.join(args.summary, "all_summary.json")
        os.makedirs(args.summary, exist_ok=True)
        overall = {
            "num_objects": len(all_results),
            "avg_success_rate": float(np.mean([r["success_rate"] for r in all_results])),
            "avg_Q1_all": float(np.mean([r["avg_Q1_all"] for r in all_results])),
            "avg_Q1_success": float(np.mean([r["avg_Q1_success"] for r in all_results if r["avg_Q1_success"] > 0])),
            "avg_diversity": float(np.mean([r["diversity"] for r in all_results])),
            "fusion_gate": fusion_gate,
            "use_hco_only": args.use_hco_only,
        }
        with open(all_summary_path, "w", encoding="utf-8") as f:
            json.dump({"overall": overall, "per_object": all_results}, f, indent=4, ensure_ascii=False)
        print(f"\n[INFO] All-object summary saved to: {all_summary_path}")
        if wandb.run is not None:
            wandb.save(all_summary_path)
        print(json.dumps(overall, indent=4))
    
    
if __name__ == "__main__":
    logging.basicConfig(level=logging.DEBUG)
    _lpi = LPI()
    
    eval_name = "graspnetv4-eval"
    if args.use_hco_only:
        eval_name += "-hco-only"
    wandb.init(project="grasp-eval", name=eval_name)
    
    evaluate_multi()
    wandb.finish()
    
    # 清理
    simulation_app.close()
