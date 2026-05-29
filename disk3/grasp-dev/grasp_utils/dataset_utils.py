import os
import torch
from tqdm import tqdm

def merge_obj_trajectories(save_dir, merged_save_name, dtype=torch.float, max_objs_per_batch=500):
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
            data = torch.load(os.path.join(temp_dir, file), weights_only=False)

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

def normalize_oco(obs, oco_start_idx, oco_dim, scale_weight=1.0):
    """
    Normalize only OCO xyz (columns 0,1,2) and scale only xyz.
    contact_flag (column 3) is untouched.

    Args:
        obs (Tensor): flattened observation
        oco_start_idx (int): start index of OCO
        oco_dim (int): total dims of OCO = num_points * 4
        scale_weight (float): scale factor applied ONLY to xyz after normalization
    """

    oco_end_idx = oco_start_idx + oco_dim
    oco = obs[oco_start_idx:oco_end_idx].view(-1, 4)

    xyz = oco[:, :3]

    # normalize xyz
    mean = xyz.mean(dim=0)      # (3,)
    std = xyz.std(dim=0) + 1e-6 # (3,)
    xyz = (xyz - mean) / std

    # scale xyz
    if scale_weight != 1.0:
        xyz = xyz * scale_weight

    oco[:, :3] = xyz

    obs[oco_start_idx:oco_end_idx] = oco.reshape(-1)
    return obs

def normalize_oco_batch(obs_batch: torch.Tensor, oco_start_idx, oco_dim, scale_weight=1.0):
    """
    Batch version of normalize_oco.
    obs_batch: (B, obs_dim) flattened observations
    """

    # (B, oco_dim)
    oco = obs_batch[:, oco_start_idx:oco_start_idx + oco_dim]

    # reshape to (B, N, 4)
    oco = oco.view(oco.shape[0], -1, 4)

    # split xyz + contact
    xyz = oco[:, :, :3]          # (B, N, 3)
    contact = oco[:, :, 3:]      # (B, N, 1)

    # === per-sample normalize ===
    # mean/std computed along N dimension ONLY
    mean = xyz.mean(dim=1, keepdim=True)       # (B,1,3)
    std = xyz.std(dim=1, keepdim=True) + 1e-6  # (B,1,3)

    xyz = (xyz - mean) / std

    # scale
    if scale_weight != 1.0:
        xyz = xyz * scale_weight

    # merge back
    oco_norm = torch.cat([xyz, contact], dim=-1)  # (B, N, 4)

    # write back
    obs_batch[:, oco_start_idx:oco_start_idx + oco_dim] = oco_norm.reshape(obs_batch.shape[0], -1)

    return obs_batch