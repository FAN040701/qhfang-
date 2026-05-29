"""
Train4: Imitation Learning with GraspNetV4 (Progressive Fusion + Residual)

使用 GraspNetV4 方案训练抓取策略:
- 主分支 (HCO): 仅使用 hand-centric observation 学习基础策略
- 辅助分支 (OCO): 点云信息作为残差补充
- 门控融合: 可学习权重控制两分支贡献
- OCO Dropout: 训练时随机 drop 点云分支，增强主分支鲁棒性

Author: Wenzhuang Lyu
"""

import os, sys, gc
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import wandb
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset, random_split
from tqdm import tqdm

from models.advanced_policy import GraspNetV4, PointNetEncoder
from grasp_utils.obs_config import (
    SDF_DIM, GRAD_DIM, OCO_DIM, HAND_DOF_DIM, MAIN_DIM, ACT_DIM, OBS_DIM,
    split_observation
)


# ============ Dataset Wrapper ============
class ImitationLearningDatasetV4(Dataset):
    """
    Dataset wrapper for GraspNetV4.
    Returns separated HCO (hand-centric) and OCO (object-centric) observations.
    """
    def __init__(self, data_path: str, oco_points: int = 1000, oco_feat_dim: int = 4, half: bool = False):
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"Dataset file not found: {data_path}")
        print(f"[INFO] Loading dataset from {data_path}")
        raw = torch.load(data_path, weights_only=False)

        self.observations = [torch.as_tensor(o) for o in raw["observations"]]
        self.actions = [torch.as_tensor(a) for a in raw["actions"]]
        self.trajectory_indices = raw.get("trajectory_indices", [])
        self.object_labels = raw.get("object_labels", None)

        self.oco_points = oco_points
        self.oco_feat_dim = oco_feat_dim
        self.half = half

        if half:
            self.observations = [o.to(torch.bfloat16) for o in self.observations]
            self.actions = [a.to(torch.bfloat16) for a in self.actions]

        assert len(self.observations) == len(self.actions), \
            f"Observation and action count mismatch: {len(self.observations)} vs {len(self.actions)}"
        print(f"[INFO] Loaded {len(self.observations)} samples, {len(self.trajectory_indices)} trajectories")
        print(f"[INFO] OCO config: {oco_points} points x {oco_feat_dim} features = {oco_points * oco_feat_dim} dim")
        
        # Data quality check
        self._check_data_quality()

    def _check_data_quality(self):
        """Check for NaN/Inf in the dataset and print statistics for HCO and OCO separately."""
        print("[INFO] Checking data quality...")
        nan_obs_count = 0
        nan_act_count = 0
        inf_obs_count = 0
        inf_act_count = 0
        
        # Sample a subset for statistics
        sample_size = min(1000, len(self.observations))
        sample_indices = torch.randperm(len(self.observations))[:sample_size]
        
        hco_samples = []
        oco_samples = []
        act_samples = []
        
        for idx in sample_indices:
            obs = self.observations[idx].flatten()
            act = self.actions[idx].flatten()
            
            # Split observation
            obs_split = split_observation(obs)
            hco = obs_split['main']
            oco = obs_split['oco']
            
            if torch.isnan(obs).any():
                nan_obs_count += 1
            if torch.isnan(act).any():
                nan_act_count += 1
            if torch.isinf(obs).any():
                inf_obs_count += 1
            if torch.isinf(act).any():
                inf_act_count += 1
                
            hco_samples.append(hco)
            oco_samples.append(oco)
            act_samples.append(act)
        
        hco_stack = torch.stack(hco_samples)
        oco_stack = torch.stack(oco_samples)
        act_stack = torch.stack(act_samples)
        
        print(f"[INFO] Data statistics (sampled {sample_size} samples):")
        print(f"  HCO - min: {hco_stack.min():.4f}, max: {hco_stack.max():.4f}, mean: {hco_stack.mean():.4f}, std: {hco_stack.std():.4f}")
        print(f"  OCO - min: {oco_stack.min():.4f}, max: {oco_stack.max():.4f}, mean: {oco_stack.mean():.4f}, std: {oco_stack.std():.4f}")
        print(f"  Act - min: {act_stack.min():.4f}, max: {act_stack.max():.4f}, mean: {act_stack.mean():.4f}, std: {act_stack.std():.4f}")
        print(f"  NaN obs: {nan_obs_count}, NaN act: {nan_act_count}")
        print(f"  Inf obs: {inf_obs_count}, Inf act: {inf_act_count}")
        
        if nan_obs_count > 0 or nan_act_count > 0 or inf_obs_count > 0 or inf_act_count > 0:
            print("[WARNING] Dataset contains NaN or Inf values! These will be replaced with 0 during training.")
        
        # Check for extreme values
        if oco_stack.abs().max() > 1e6:
            print(f"[WARNING] OCO contains extreme values (max abs: {oco_stack.abs().max():.2e})! Consider clipping.")

    def __len__(self):
        return len(self.observations)

    def __getitem__(self, idx):
        obs = self.observations[idx].flatten()
        act = self.actions[idx].flatten()

        # Split observation into components
        obs_split = split_observation(obs)
        
        # HCO: main branch input (sdf + grad + hand_pose)
        hco = obs_split['main']  # (MAIN_DIM,) = (124,)
        
        # OCO: point cloud, reshape to (N, C)
        oco_flat = obs_split['oco']  # (OCO_DIM,) = (4000,)
        oco = oco_flat.view(self.oco_points, self.oco_feat_dim)  # (1000, 4)

        # Replace NaN/Inf with 0 for stability
        hco = torch.nan_to_num(hco, nan=0.0, posinf=0.0, neginf=0.0)
        oco = torch.nan_to_num(oco, nan=0.0, posinf=0.0, neginf=0.0)
        act = torch.nan_to_num(act, nan=0.0, posinf=0.0, neginf=0.0)
        
        # Clip extreme values to prevent gradient explosion
        # OCO (point cloud) should be clipped to reasonable range
        oco = torch.clamp(oco, min=-1000.0, max=1000.0)
        # HCO should also be clipped
        hco = torch.clamp(hco, min=-1000.0, max=1000.0)

        return hco, oco, act


# ============ GraspNetV4 Wrapper with Input Normalization ============
class GraspNetV4Wrapper(nn.Module):
    """
    GraspNetV4 with input normalization for stable training.
    """
    def __init__(
        self,
        hco_dim: int = MAIN_DIM,
        oco_points: int = 1000,
        oco_feat_dim: int = 4,
        action_dim: int = ACT_DIM,
        hidden_dim: int = 256,
        oco_dropout: float = 0.3,
    ):
        super().__init__()
        
        self.hco_dim = hco_dim
        self.oco_points = oco_points
        self.oco_feat_dim = oco_feat_dim
        
        # Input normalization (important for stability!)
        self.hco_norm = nn.LayerNorm(hco_dim)
        self.oco_norm = nn.LayerNorm(oco_feat_dim)
        
        # Core model
        self.model = GraspNetV4(
            hco_dim=hco_dim,
            oco_feat_dim=oco_feat_dim,
            action_dim=action_dim,
            hidden_dim=hidden_dim,
            oco_dropout=oco_dropout,
        )
        
    def forward(self, hco: torch.Tensor, oco: torch.Tensor, use_oco: bool = True) -> torch.Tensor:
        """
        Args:
            hco: (B, hco_dim) hand-centric observation
            oco: (B, N, C) object point cloud
            use_oco: whether to use point cloud branch
        """
        # Replace NaN/Inf for safety
        hco = torch.nan_to_num(hco, nan=0.0, posinf=0.0, neginf=0.0)
        oco = torch.nan_to_num(oco, nan=0.0, posinf=0.0, neginf=0.0)
        
        # Normalize inputs
        hco = self.hco_norm(hco)
        oco = self.oco_norm(oco)
        
        return self.model(hco, oco, use_oco=use_oco)
    
    def get_fusion_gate(self) -> float:
        """Get current fusion gate value for monitoring."""
        return torch.sigmoid(self.model.fusion_gate).item()


# ============ Training Loop ============
def train_policy(args):
    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)

    # Load dataset
    trajectory_file = os.path.join(args.dataset_path, args.trajectory)
    dataset = ImitationLearningDatasetV4(
        trajectory_file, 
        oco_points=args.oco_points,
        oco_feat_dim=args.oco_feat_dim,
        half=args.half
    )

    # Split by trajectories
    num_traj = len(dataset.trajectory_indices)
    num_train = round(0.9 * num_traj)
    
    if num_traj == 0:
        train_size = int(0.9 * len(dataset))
        val_size = len(dataset) - train_size
        train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
        print("[WARNING]: trajectory_indices empty, use random split instead.")
    else:
        perm = torch.randperm(num_traj).tolist()
        shuffled_traj = [dataset.trajectory_indices[i] for i in perm]
        train_traj = shuffled_traj[:num_train]
        val_traj = shuffled_traj[num_train:]

        train_indices = [i for (start, end) in train_traj for i in range(start, end)]
        val_indices = [i for (start, end) in val_traj for i in range(start, end)]

        train_dataset = Subset(dataset, train_indices)
        val_dataset = Subset(dataset, val_indices)

    print(f"[INFO] Train trajectories: {num_train}, Val trajectories: {num_traj - num_train}")
    print(f"[INFO] Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")

    # Dataloaders
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True)

    # Init GraspNetV4 policy
    policy = GraspNetV4Wrapper(
        hco_dim=MAIN_DIM,
        oco_points=args.oco_points,
        oco_feat_dim=args.oco_feat_dim,
        action_dim=ACT_DIM,
        hidden_dim=args.hidden_dim,
        oco_dropout=args.oco_dropout,
    ).to(device)
    
    if args.half:
        policy = policy.to(dtype=torch.bfloat16)
    
    # Print model info
    num_params = sum(p.numel() for p in policy.parameters())
    print(f"[INFO] GraspNetV4 initialized with {num_params:,} parameters")
    print(f"[INFO] HCO dim: {MAIN_DIM}, OCO: {args.oco_points}x{args.oco_feat_dim}, Action dim: {ACT_DIM}")
    print(f"[INFO] Hidden dim: {args.hidden_dim}, OCO dropout: {args.oco_dropout}")

    criterion = nn.L1Loss()
    optimizer = optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)

    # Save dir
    os.makedirs(args.save_dir, exist_ok=True)
    save_path_best = os.path.join(args.save_dir, f"{args.model_name}_best.pth")
    save_path_final = os.path.join(args.save_dir, f"{args.model_name}_final.pth")

    best_val_loss = float("inf")
    print(f"[INFO] Start training for {args.epochs} epochs...")

    # ============ wandb init ============
    wandb.watch(policy, log="parameters", log_freq=500)
    wandb.config.update(vars(args))
    wandb.define_metric("epoch")
    wandb.define_metric("train_loss", step_metric="epoch")
    wandb.define_metric("val_loss", step_metric="epoch")
    wandb.define_metric("val_loss_hco_only", step_metric="epoch")
    wandb.define_metric("fusion_gate", step_metric="epoch")
    wandb.define_metric("lr", step_metric="epoch")

    for epoch in range(args.epochs):
        # ========== Train ==========
        policy.train()
        train_loss = 0.0
        nan_batches = 0
        
        for hco, oco, act in tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs} [Train]", leave=False):
            hco = hco.to(device)
            oco = oco.to(device)
            act = act.to(device)
            
            # Check for NaN in input data
            if torch.isnan(hco).any() or torch.isnan(oco).any() or torch.isnan(act).any():
                nan_batches += 1
                continue

            # Optional noise augmentation
            if args.noise_scale > 0.0:
                act = act * (1.0 + torch.randn_like(act) * args.noise_scale)

            # Forward with both branches (OCO dropout happens inside model)
            pred = policy(hco, oco, use_oco=True)
            loss = criterion(pred, act)
            
            # Skip if loss is NaN
            if torch.isnan(loss):
                nan_batches += 1
                continue
            
            optimizer.zero_grad()
            loss.backward()
            
            # Gradient clipping for stability
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(policy.parameters(), args.grad_clip)
            
            optimizer.step()
            train_loss += loss.item()
        
        if nan_batches > 0:
            print(f"[WARNING] Epoch {epoch+1}: Skipped {nan_batches} batches due to NaN")

        avg_train_loss = train_loss / max(len(train_loader) - nan_batches, 1)

        # ========== Validation ==========
        policy.eval()
        val_loss = 0.0
        val_loss_hco_only = 0.0
        
        with torch.no_grad():
            for hco, oco, act in tqdm(val_loader, desc=f"Epoch {epoch+1}/{args.epochs} [Val]", leave=False):
                hco = hco.to(device)
                oco = oco.to(device)
                act = act.to(device)

                # Full model validation
                pred = policy(hco, oco, use_oco=True)
                loss = criterion(pred, act)
                val_loss += loss.item()
                
                # HCO-only validation (to monitor main branch quality)
                pred_hco = policy(hco, oco, use_oco=False)
                loss_hco = criterion(pred_hco, act)
                val_loss_hco_only += loss_hco.item()

        avg_val_loss = val_loss / len(val_loader)
        avg_val_loss_hco_only = val_loss_hco_only / len(val_loader)
        fusion_gate = policy.get_fusion_gate()
        
        scheduler.step(avg_val_loss)

        print(f"Epoch {epoch+1:03d} | Train: {avg_train_loss:.6f} | Val: {avg_val_loss:.6f} | "
              f"Val(HCO): {avg_val_loss_hco_only:.6f} | Gate: {fusion_gate:.4f}")

        # ========== wandb log ==========
        wandb.log({
            "epoch": epoch + 1,
            "train_loss": avg_train_loss,
            "val_loss": avg_val_loss,
            "val_loss_hco_only": avg_val_loss_hco_only,
            "fusion_gate": fusion_gate,
            "lr": optimizer.param_groups[0]['lr']
        })

        # ========== Save ==========
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save({
                "epoch": epoch,
                "model_state_dict": policy.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": avg_val_loss,
                "val_loss_hco_only": avg_val_loss_hco_only,
                "fusion_gate": fusion_gate,
                "args": vars(args),
            }, save_path_best)
            print(f"[INFO] Saved new best model (val loss: {avg_val_loss:.6f})")
            wandb.run.summary["best_val_loss"] = best_val_loss
            wandb.run.summary["best_fusion_gate"] = fusion_gate

        if (epoch + 1) % 10 == 0 and not args.save_best_only:
            torch.save(policy.state_dict(), os.path.join(args.save_dir, f"{args.model_name}_epoch{epoch+1}.pth"))

        gc.collect()
        torch.cuda.empty_cache()

    # Final save
    torch.save({
        "model_state_dict": policy.state_dict(),
        "args": vars(args),
    }, save_path_final)
    print(f"✅ [INFO] Training complete. Final model saved at: {save_path_final}")


# ============ CLI ============
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Train GraspNetV4 policy with progressive fusion")
    
    # Basic settings
    parser.add_argument("--gpu", type=int, default=0, help="GPU index")
    parser.add_argument("--dataset_path", type=str, required=True, help="Path to dataset directory")
    parser.add_argument("--trajectory", type=str, required=True, help="Trajectory file name")
    parser.add_argument("--save_dir", type=str, default="./checkpoints")
    parser.add_argument("--model_name", type=str, default="graspnet_v4")
    
    # Training hyperparameters
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=3e-5)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--noise_scale", type=float, default=0.0)
    parser.add_argument("--grad_clip", type=float, default=1.0, help="Gradient clipping norm")
    parser.add_argument("--num_workers", type=int, default=4)
    
    # GraspNetV4 specific
    parser.add_argument("--hidden_dim", type=int, default=256, help="Hidden dimension")
    parser.add_argument("--oco_points", type=int, default=1000, help="Number of point cloud points")
    parser.add_argument("--oco_feat_dim", type=int, default=4, help="Point feature dimension")
    parser.add_argument("--oco_dropout", type=float, default=0.0, 
                        help="Probability of dropping OCO branch during training")
    
    # Misc
    parser.add_argument("--half", action="store_true", help="Use bfloat16 training")
    parser.add_argument("--save_best_only", action="store_true")
    parser.add_argument("--wandb_project", type=str, default="grasp-training")
    parser.add_argument("--wandb_name", type=str, default="graspnet-v4")
    
    args = parser.parse_args()
    
    # Initialize wandb
    wandb.init(project=args.wandb_project, name=args.wandb_name)
    
    train_policy(args)
