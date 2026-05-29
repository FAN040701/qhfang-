import os, sys, gc
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import wandb
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset, random_split
from torch.utils.data import TensorDataset
from tqdm import tqdm
from models.policy import GraspingPolicy

# ============ Policy Network ============
# class GraspingPolicy(nn.Module):
#     def __init__(self, input_dim, output_dim):
#         super(GraspingPolicy, self).__init__()
#         self.net = nn.Sequential(
#             nn.Linear(input_dim, 512),
#             nn.LayerNorm(512),
#             nn.ReLU(),
#             nn.Linear(512, 512),
#             nn.LayerNorm(512),
#             nn.ReLU(),
#             nn.Linear(512, 512),
#             nn.LayerNorm(512),
#             nn.ReLU(),
#             nn.Linear(512, 256),
#             nn.LayerNorm(256),
#             nn.ReLU(),
#             nn.Linear(256, output_dim),
#             # nn.Tanh(),
#         )
    
#     def forward(self, x):
#         return self.net(x)

# ============ Dataset Wrapper ============
class ImitationLearningDataset(Dataset):
    """Dataset wrapper for multi-object imitation data"""
    def __init__(self, data_path: str, half=False):
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"Dataset file not found: {data_path}")
        print(f"[INFO] Loading dataset from {data_path}")
        raw = torch.load(data_path, weights_only=False)

        self.observations = [torch.as_tensor(o) for o in raw["observations"]]
        self.actions = [torch.as_tensor(a) for a in raw["actions"]]
        self.trajectory_indices = raw.get("trajectory_indices", [])
        self.object_labels = raw.get("object_labels", None)  # optional
        if half:
            self.observations = [o.to(torch.bfloat16) for o in self.observations]
            self.actions = [a.to(torch.bfloat16) for a in self.actions]

        assert len(self.observations) == len(self.actions), \
            f"Observation and action count mismatch: {len(self.observations)} vs {len(self.actions)}"
        print(f"[INFO] Loaded {len(self.observations)} samples, {len(self.trajectory_indices)} trajectories")

    def __len__(self):
        return len(self.observations)

    def __getitem__(self, idx):
        obs = self.observations[idx].flatten()
        act = self.actions[idx].flatten()
        
        return obs, act


# ============ Training Loop ============
def train_policy(args):
    # Load dataset
    trajectory_file = os.path.join(args.dataset_path, args.trajectory)
    dataset = ImitationLearningDataset(trajectory_file, args.half)

    num_traj = len(dataset.trajectory_indices)
    num_train = round(0.9 * num_traj)
    if num_traj == 0:
        # fallback to full split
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
                              num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False,
                            num_workers=0, pin_memory=True)

    # Init policy
    sample_obs, sample_act = dataset[0][:2]
    obs_dim = sample_obs.shape[0]
    act_dim = sample_act.shape[0]
    print(f"[INFO] Obs dim: {obs_dim}, Act dim: {act_dim}")

    policy = GraspingPolicy(obs_dim, act_dim).cuda()
    if args.half:
        policy.to(torch.bfloat16)
    criterion = nn.L1Loss()
    optimizer = optim.Adam(policy.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)

    # Save dir
    os.makedirs(args.save_dir, exist_ok=True)
    save_path_best = os.path.join(args.save_dir, f"{args.model_name}_best.pth")
    save_path_final = os.path.join(args.save_dir, f"{args.model_name}_final.pth")

    best_val_loss = float("inf")
    print(f"[INFO] Start training for {args.epochs} epochs...")

    # ============ wandb init ============
    wandb.watch(policy)
    wandb.config.update(vars(args))
    wandb.define_metric("epoch")
    wandb.define_metric("train_loss", step_metric="epoch")
    wandb.define_metric("val_loss", step_metric="epoch")
    wandb.define_metric("lr", step_metric="epoch")

    for epoch in range(args.epochs):
        # ========== Train ==========
        policy.train()
        train_loss = 0.0
        for obs, act in tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs} [Train]", leave=False):
            obs, act = obs.cuda(), act.cuda()

            # optional noise
            if args.noise_scale > 0.0:
                act = act * (1.0 + torch.randn_like(act) * args.noise_scale)

            pred = policy(obs)
            loss = criterion(pred, act)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        avg_train_loss = train_loss / len(train_loader)

        # ========== Validation ==========
        policy.eval()
        val_loss = 0.0
        with torch.no_grad():
            for obs, act in tqdm(val_loader, desc=f"Epoch {epoch+1}/{args.epochs} [Val]", leave=False):
                obs, act = obs.cuda(), act.cuda()
                pred = policy(obs)
                loss = criterion(pred, act)
                val_loss += loss.item()

        avg_val_loss = val_loss / len(val_loader)
        scheduler.step(avg_val_loss)

        print(f"Epoch {epoch+1:03d} | Train: {avg_train_loss:.6f} | Val: {avg_val_loss:.6f}")

        # ========== wandb log ==========
        wandb.log({
            "epoch": epoch + 1,
            "train_loss": avg_train_loss,
            "val_loss": avg_val_loss,
            "lr": optimizer.param_groups[0]['lr'],
        })

        # ========== Save ==========
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save({
                "epoch": epoch,
                "model_state_dict": policy.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": avg_val_loss,
            }, save_path_best)
            print(f"[INFO] Saved new best model (val loss: {avg_val_loss:.6f})")
            wandb.run.summary["best_val_loss"] = best_val_loss

        if (epoch + 1) % 10 == 0 and not args.save_best_only:
            torch.save(policy.state_dict(), os.path.join(args.save_dir, f"{args.model_name}_epoch{epoch+1}.pth"))

        gc.collect()
        torch.cuda.empty_cache()

    torch.save(policy.state_dict(), save_path_final)
    print(f"✅ [INFO] Training complete. Final model saved at: {save_path_final}")


# ============ CLI ============
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Train imitation learning policy from multi-object dataset")
    parser.add_argument("--dataset_path", type=str, required=True,
                        help="Path to multi-object dataset .pt file")
    parser.add_argument("--save_dir", type=str, default="./checkpoints")
    parser.add_argument("--trajectory", type=str)
    parser.add_argument("--model_name", type=str, default="best_model")
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--noise_scale", type=float, default=0.0)
    parser.add_argument("--half", action="store_true", help="Use half-precision training")
    parser.add_argument("--save_best_only", action="store_true")
    args = parser.parse_args()
    
    wandb.init(project="grasp-training", name="policy-training")

    train_policy(args)
