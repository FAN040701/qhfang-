
"""
Train Parallel: Distributed Training with Large-Scale Dataset Support (GraspNetV4)

支持 400GB+ 大规模数据集训练:
- 懒加载 (Lazy Loading): 按需加载，避免一次性加载全部数据到内存
- 多文件数据集 (Sharded): 支持多个 .pt 文件拼接，自动索引
- 流式数据集 (Streaming): 极端大数据集，边读边训练
- 多GPU DDP: PyTorch DistributedDataParallel 分布式训练
- 自动分片: DistributedSampler 按 GPU 分配数据
- 混合精度: AMP + BFloat16 降低显存占用

Usage:
    # 单机多卡 (推荐)
    torchrun --nproc_per_node=4 train_parallel.py \\
        --dataset_path /path/to/data \\
        --trajectory "*.pt"
    
    # 流式模式（最低内存占用）
    torchrun --nproc_per_node=4 train_parallel.py \\
        --dataset_path /path/to/data \\
        --trajectory "*.pt" \\
        --use_streaming

Author: Wenzhuang Lyu
"""

import os
import sys
import gc
import glob
import math
import random
from pathlib import Path
from typing import List, Optional, Tuple, Dict, Any

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import wandb
import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset, DataLoader, Subset, random_split
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

from models.advanced_policy import (
    GraspNetV4, 
    GraspNetV4_SingleHead,
    GraspNetV4_HCO, 
    GraspNetV4_OCO, 
    GraspNetV4_OCO_MLP
)

from grasp_utils.obs_config import (
    SDF_DIM, GRAD_DIM, HCO_DIM, OCO_DIM, HAND_DOF_DIM, MAIN_DIM, ACT_DIM, OBS_DIM,
    split_observation
)


# ============ Distributed Utils ============
def setup_distributed():
    """Initialize distributed training environment."""
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        rank = int(os.environ['RANK'])
        world_size = int(os.environ['WORLD_SIZE'])
        local_rank = int(os.environ.get('LOCAL_RANK', 0))
    elif 'SLURM_PROCID' in os.environ:
        rank = int(os.environ['SLURM_PROCID'])
        world_size = int(os.environ['SLURM_NTASKS'])
        local_rank = rank % torch.cuda.device_count()
    else:
        print("[WARNING] Not running in distributed mode, using single GPU")
        return 0, 1, 0, False
    
    torch.cuda.set_device(local_rank)
    dist.init_process_group(
        backend='nccl',
        init_method='env://',
        world_size=world_size,
        rank=rank
    )
    
    return rank, world_size, local_rank, True


def cleanup_distributed():
    """Clean up distributed training."""
    if dist.is_initialized():
        dist.destroy_process_group()


def is_main_process(rank: int) -> bool:
    """Check if current process is the main process."""
    return rank == 0


def print_rank0(msg: str, rank: int = 0):
    """Print only on rank 0."""
    if is_main_process(rank):
        print(msg)


# ============ LRU Cache for File Loading ============
class LRUCache:
    """Simple LRU cache for loaded data files."""
    def __init__(self, max_size: int = 3):
        self.max_size = max_size
        self.cache = {}
        self.order = []
    
    def get(self, key):
        if key in self.cache:
            self.order.remove(key)
            self.order.append(key)
            return self.cache[key]
        return None
    
    def put(self, key, value):
        if key in self.cache:
            self.order.remove(key)
        elif len(self.cache) >= self.max_size:
            oldest = self.order.pop(0)
            del self.cache[oldest]
            gc.collect()
        self.cache[key] = value
        self.order.append(key)
    
    def clear(self):
        self.cache.clear()
        self.order.clear()
        gc.collect()

"""
datset: hco: 96
        oco: 4000
        hand pose: 28
        total: 4124
"""
# ============ Lazy Loading Dataset for Large Files ============
class LazyLoadDatasetV4(Dataset):
    """
    Memory-efficient dataset with lazy loading for GraspNetV4.
    Supports loading from folder with multiple .pt files.
    
    For 400GB+ datasets:
    - Builds global index without loading data
    - Loads file data on-demand with LRU caching
    - Returns (hco, oco, action) tuples
    """
    def __init__(
        self, 
        data_dir: str, 
        oco_points: int = 1000, 
        oco_feat_dim: int = 4,
        cache_size: int = 3,
        rank: int = 0
    ):
        if not os.path.exists(data_dir):
            raise FileNotFoundError(f"Dataset path not found: {data_dir}")
        
        self.oco_points = oco_points
        self.oco_feat_dim = oco_feat_dim
        self.rank = rank
        
        # Check if directory or single file
        if os.path.isdir(data_dir):
            self.data_files = sorted([
                os.path.join(data_dir, f)
                for f in os.listdir(data_dir)
                if f.endswith(".pt")
            ])
        else:
            self.data_files = [data_dir]
        
        if len(self.data_files) == 0:
            raise RuntimeError(f"No .pt files found in {data_dir}")
        
        print_rank0(f"[INFO] Found {len(self.data_files)} data files", rank)
        
        # LRU cache for loaded files
        self.cache = LRUCache(max_size=cache_size)
        
        # Build global index: (file_idx, local_idx)
        self._build_index()
    
    def _build_index(self):
        """Build global index mapping without loading all data."""
        self.file_index_map = []  # [(file_idx, local_idx)]
        self.file_lengths = []
        self.trajectory_indices = []
        
        total_samples = 0
        
        for file_idx, fpath in tqdm(enumerate(self.data_files),
                                    total=len(self.data_files),
                                    desc="Building index",
                                    disable=not is_main_process(self.rank)):
            # Load only metadata
            try:
                meta = torch.load(fpath, map_location="cpu", weights_only=False)
                if isinstance(meta["observations"], list):
                    n = len(meta["observations"])
                else:
                    n = meta["observations"].shape[0]
                
                self.file_lengths.append(n)
                self.file_index_map.extend([(file_idx, i) for i in range(n)])
                
                # Convert local trajectory indices to global
                file_traj = meta.get("trajectory_indices", [])
                for (s, e) in file_traj:
                    self.trajectory_indices.append((s + total_samples, e + total_samples))
                
                total_samples += n
                
                # Free memory
                del meta
                
            except Exception as e:
                print_rank0(f"[WARNING] Failed to load {fpath}: {e}", self.rank)
                continue
        
        self._total_length = total_samples
        print_rank0(f"[INFO] Total samples: {total_samples}, Trajectories: {len(self.trajectory_indices)}", self.rank)
        gc.collect()
    
    def __len__(self):
        return self._total_length
    
    def _load_file(self, file_idx: int):
        """Load a data file with caching."""
        fpath = self.data_files[file_idx]
        
        cached = self.cache.get(fpath)
        if cached is not None:
            return cached
        
        data = torch.load(fpath, map_location="cpu", weights_only=False)
        self.cache.put(fpath, data)
        return data
    
    def __getitem__(self, idx):
        if idx == 0 and self.rank == 0:
            print("getitem called")
        file_idx, local_idx = self.file_index_map[idx]
        data = self._load_file(file_idx)
        
        if isinstance(data["observations"], list):
            obs = torch.as_tensor(data["observations"][local_idx])
            act = torch.as_tensor(data["actions"][local_idx])
        else:
            obs = data["observations"][local_idx]
            act = data["actions"][local_idx]
        
        return self._process_sample(obs, act)
    
    def _process_sample(self, obs: torch.Tensor, act: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Process observation into HCO, OCO, action format for GraspNetV4."""
        obs = obs.flatten().float()
        act = act.flatten().float()
        
        # Split observation
        obs_split = split_observation(obs)
        
        # HCO: main branch input (sdf + grad)
        hco = obs_split['hco']  # (HCO_DIM,)
        
        # OCO: point cloud
        oco_flat = obs_split['oco']  # (OCO_DIM,)
        oco = oco_flat.view(self.oco_points, self.oco_feat_dim)  # (N, C)

        # hand pose
        hand_pose = obs_split['hand_pose']
        
        # Clean data
        hco = torch.nan_to_num(hco, nan=0.0, posinf=0.0, neginf=0.0)
        oco = torch.nan_to_num(oco, nan=0.0, posinf=0.0, neginf=0.0)
        hand_pose = torch.nan_to_num(hand_pose, nan=0.0, posinf=0.0, neginf=0.0)
        act = torch.nan_to_num(act, nan=0.0, posinf=0.0, neginf=0.0)
        
        # Clip extreme values
        hco = torch.clamp(hco, min=-1000.0, max=1000.0)
        oco = torch.clamp(oco, min=-1000.0, max=1000.0)
        hand_pose = torch.clamp(hand_pose, min=-1000.0, max=1000.0)
        
        return hco, oco, hand_pose, act


# ============ Streaming Dataset (Minimal Memory) ============
class StreamingDatasetV4(torch.utils.data.IterableDataset):
    """
    Streaming dataset for extremely large datasets (400GB+).
    Iterates through files without loading all into memory.
    
    Features:
    - Minimal memory footprint
    - Automatic work distribution across workers and ranks
    - Shuffle buffer for within-file randomization
    """
    def __init__(
        self,
        data_dir: str,
        model_type: str = 'v4',
        oco_points: int = 1000,
        oco_feat_dim: int = 4,
        rank: int = 0,
        world_size: int = 1,
        shuffle_files: bool = True,
        shuffle_buffer_size: int = 10000,
    ):
        if os.path.isdir(data_dir):
            self.data_files = sorted([
                os.path.join(data_dir, f)
                for f in os.listdir(data_dir)
                if f.endswith(".pt")
            ])
        else:
            self.data_files = [data_dir]

        self.model_type = model_type
        
        self.oco_points = oco_points
        self.oco_feat_dim = oco_feat_dim
        self.rank = rank
        self.world_size = world_size
        self.shuffle_files = shuffle_files
        self.shuffle_buffer_size = shuffle_buffer_size
        
        # Estimate total length
        self._estimate_length()

    def _estimate_length(self):
        """Estimate total dataset length."""
        total = 0
        for path in tqdm(self.data_files, desc="Estimating dataset length", unit="file"):
            try:
                raw = torch.load(path, weights_only=False, map_location='cpu')
                if isinstance(raw["observations"], list):
                    total += len(raw["observations"])
                else:
                    total += raw["observations"].shape[0]
                del raw
            except Exception as e:
                print(f"[WARNING] Failed to load {path}: {e}")
        gc.collect()
        self._total_length = total

    def __len__(self):
        return self._total_length // self.world_size

    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()
        
        if worker_info is None:
            worker_id = 0
            num_workers = 1
        else:
            worker_id = worker_info.id
            num_workers = worker_info.num_workers
        
        # Distribute files across workers and ranks
        total_workers = self.world_size * num_workers
        global_worker_id = self.rank * num_workers + worker_id
        
        while True:
            file_list = self.data_files.copy()
            if self.shuffle_files:
                random.shuffle(file_list)

            # Assign files to this worker
            my_files = file_list[global_worker_id::total_workers]
            
            # Shuffle buffer for within-file shuffling
            buffer = []
            
            for path in my_files:
                try:
                    raw = torch.load(path, weights_only=False, map_location='cpu')
                    
                    if isinstance(raw["observations"], list):
                        obs_list = raw["observations"]
                        act_list = raw["actions"]
                    else:
                        obs_list = list(raw["observations"])
                        act_list = list(raw["actions"])
                    
                    for obs, act in zip(obs_list, act_list):
                        obs_t = torch.as_tensor(obs)
                        act_t = torch.as_tensor(act)
                        if obs_t.numel() != OBS_DIM or act_t.numel() != ACT_DIM:
                            continue
                        sample = self._process_sample(
                            obs_t, 
                            act_t
                        )
                        if not isinstance(sample, tuple) or len(sample) != 4:
                            print(f"[BAD SAMPLE] type={type(sample)}, len={len(sample) if isinstance(sample, tuple) else 'NA'}")
                            continue
                        
                        buffer.append(sample)
                        
                        if len(buffer) >= self.shuffle_buffer_size:
                            random.shuffle(buffer)
                            for item in buffer[:self.shuffle_buffer_size // 2]:
                                yield item
                            buffer = buffer[self.shuffle_buffer_size // 2:]
                    
                    del raw
                    gc.collect()
                    
                except Exception as e:
                    print(f"[WARNING] Failed to load {path}: {e}")
                    continue
            
            # Yield remaining samples
            random.shuffle(buffer)
            for item in buffer:
                yield item

    def _process_sample(self, obs: torch.Tensor, act: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Process observation into HCO, OCO, action format."""
        obs = obs.flatten().float()
        act = act.flatten().float()
        
        obs_split = split_observation(obs)
        hco = obs_split['hco']
        oco_flat = obs_split['oco']
        oco = oco_flat.view(self.oco_points, self.oco_feat_dim)
        hand_pose = obs_split['hand_pose']
        
        hco = torch.nan_to_num(hco, nan=0.0, posinf=0.0, neginf=0.0)
        oco = torch.nan_to_num(oco, nan=0.0, posinf=0.0, neginf=0.0)
        hand_pose = torch.nan_to_num(hand_pose, nan=0.0, posinf=0.0, neginf=0.0)
        act = torch.nan_to_num(act, nan=0.0, posinf=0.0, neginf=0.0)
        
        hco = torch.clamp(hco, min=-1000.0, max=1000.0)
        oco = torch.clamp(oco, min=-1000.0, max=1000.0)
        hand_pose = torch.clamp(hand_pose, min=-1000.0, max=1000.0)
        
        return hco, oco, hand_pose, act


# ============ GraspNetV4 Wrapper ============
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
        oco_dropout: float = 0,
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
            # print("[INFO] Initializing GraspNetV4 full model")
            # self.model = GraspNetV4(
            #     hco_dim=hco_dim,
            #     oco_feat_dim=oco_feat_dim,
            #     hand_pose_dim = HAND_DOF_DIM,
            #     action_dim=action_dim,
            #     hidden_dim=hidden_dim,
            #     oco_dropout=oco_dropout,
            # )
            print("[INFO] Initializing GraspNetV4_SingleHead full model")
            self.model = GraspNetV4_SingleHead(
                hco_dim=hco_dim,
                oco_feat_dim=oco_feat_dim,
                hand_pose_dim = HAND_DOF_DIM,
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
            # self.model = GraspNetV4_OCO(
            #     oco_feat_dim=oco_feat_dim,
            #     hand_pose_dim=HAND_DOF_DIM,
            #     action_dim=action_dim,
            #     hidden_dim=hidden_dim 
            # )
            self.model = GraspNetV4_OCO_MLP(
                num_points=1000,
                oco_feat_dim=oco_feat_dim,
                hand_pose_dim=HAND_DOF_DIM,
                action_dim=action_dim,
                hidden_dim=hidden_dim
            )
        
    def forward(self, hco: torch.Tensor, oco: torch.Tensor, hand_pose: torch.Tensor, use_oco: bool = True) -> torch.Tensor:
        hco = torch.nan_to_num(hco, nan=0.0, posinf=0.0, neginf=0.0)
        oco = torch.nan_to_num(oco, nan=0.0, posinf=0.0, neginf=0.0)
        hand_pose = torch.nan_to_num(hand_pose, nan=0.0, posinf=0.0, neginf=0.0)
        
        if self.model_type == 'v4':
            hco = self.hco_norm(hco)
            oco = self.oco_norm(oco)
            hand_pose = self.hand_pose_norm(hand_pose)
            return self.model(hco, oco, hand_pose, use_oco=use_oco)
        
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

# ============ Distributed Training Loop ============
def train_policy(args):
    # Setup distributed
    rank, world_size, local_rank, is_distributed = setup_distributed()
    device = torch.device(f"cuda:{local_rank}")
    
    print_rank0(f"[INFO] Distributed training: {is_distributed}, world_size: {world_size}", rank)
    print_rank0(f"[INFO] Using device: {device}", rank)
    
    # Build dataset
    data_dir = os.path.join(args.dataset_path, args.trajectory) if args.trajectory else args.dataset_path
    
    # Check if it's a glob pattern
    if '*' in data_dir:
        data_files = sorted(glob.glob(data_dir))
        if data_files:
            data_dir = os.path.dirname(data_files[0])
        else:
            raise FileNotFoundError(f"No files matching pattern: {data_dir}")
    
    if args.use_streaming:
        print_rank0("[INFO] Using StreamingDatasetV4 for minimal memory usage", rank)
        train_dataset = StreamingDatasetV4(
            data_dir=data_dir,
            oco_points=args.oco_points,
            oco_feat_dim=args.oco_feat_dim,
            rank=rank,
            world_size=world_size,
            shuffle_buffer_size=args.shuffle_buffer_size,
        )
        val_dataset = None
        train_sampler = None
        val_sampler = None
    else:
        print_rank0("[INFO] Using LazyLoadDatasetV4 with LRU caching", rank)
        full_dataset = LazyLoadDatasetV4(
            data_dir=data_dir,
            oco_points=args.oco_points,
            oco_feat_dim=args.oco_feat_dim,
            cache_size=args.cache_size,
            rank=rank,
        )
        
        # Split by trajectories if available
        num_traj = len(full_dataset.trajectory_indices)
        if num_traj > 0:
            num_train = round(0.9 * num_traj)
            perm = torch.randperm(num_traj).tolist()
            shuffled_traj = [full_dataset.trajectory_indices[i] for i in perm]
            train_traj = shuffled_traj[:num_train]
            val_traj = shuffled_traj[num_train:]
            
            train_indices = [i for (start, end) in train_traj for i in range(start, end)]
            val_indices = [i for (start, end) in val_traj for i in range(start, end)]
            
            train_dataset = Subset(full_dataset, train_indices)
            val_dataset = Subset(full_dataset, val_indices)
            
            print_rank0(f"[INFO] Train trajectories: {num_train}, Val trajectories: {num_traj - num_train}", rank)
        else:
            # Random split
            train_size = int(0.9 * len(full_dataset))
            val_size = len(full_dataset) - train_size
            train_dataset, val_dataset = random_split(
                full_dataset, [train_size, val_size],
                generator=torch.Generator().manual_seed(42)
            )
            print_rank0("[WARNING] No trajectory indices, using random split", rank)
        
        # Distributed samplers
        train_sampler = DistributedSampler(
            train_dataset, num_replicas=world_size, rank=rank, shuffle=True
        ) if is_distributed else None
        
        val_sampler = DistributedSampler(
            val_dataset, num_replicas=world_size, rank=rank, shuffle=False
        ) if is_distributed else None
    
    print_rank0(f"[INFO] Train samples: ~{len(train_dataset)}", rank)
    print_rank0(f"[INFO] Val samples: ~{len(val_dataset) if val_dataset else 0}", rank)
    print_rank0(f"[INFO] Batch size per GPU: {args.batch_size}, Effective: {args.batch_size * world_size}", rank)

    # DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=(train_sampler is None) and not args.use_streaming,
        sampler=train_sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        prefetch_factor=args.prefetch_factor if args.num_workers > 0 else None,
        persistent_workers=args.num_workers > 0,
    )
    
    if val_dataset is not None:
        val_loader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            sampler=val_sampler,
            num_workers=args.num_workers,
            pin_memory=True,
            prefetch_factor=args.prefetch_factor if args.num_workers > 0 else None,
        )
    else:
        val_loader = None

    # Init model
    policy = GraspNetV4Wrapper(
        model_type=args.model_type,
        hco_dim=HCO_DIM,
        oco_points=args.oco_points,
        oco_feat_dim=args.oco_feat_dim,
        action_dim=ACT_DIM,
        hidden_dim=args.hidden_dim,
        oco_dropout=args.oco_dropout,
    ).to(device)
    
    if args.half:
        policy = policy.to(dtype=torch.bfloat16)
    
    # Load checkpoint if resuming
    start_epoch = 0
    if args.resume and os.path.exists(args.resume):
        print_rank0(f"[INFO] Resuming from checkpoint: {args.resume}", rank)
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        policy.load_state_dict(checkpoint['model_state_dict'])
        start_epoch = checkpoint.get('epoch', 0) + 1
        print_rank0(f"[INFO] Resumed from epoch {start_epoch}", rank)
    
    # Wrap with DDP
    if is_distributed:
        policy = DDP(
            policy,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=False,
            # find_unused_parameters=True
        )
    
    # Print model info
    if is_main_process(rank):
        num_params = sum(p.numel() for p in policy.parameters())
        print(f"[INFO] GraspNetV4 initialized with {num_params:,} parameters")
        if args.model_type == 'v4':
            print(f"[INFO] HCO dim: {MAIN_DIM}, OCO: {args.oco_points}x{args.oco_feat_dim}, Action dim: {ACT_DIM}")
        print(f"[INFO] Hidden dim: {args.hidden_dim}, OCO dropout: {args.oco_dropout}")

    # Optimizer & Scheduler
    criterion = nn.L1Loss()
    optimizer = optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    
    # Warmup + Cosine scheduler
    total_steps = args.epochs * len(train_loader)
    warmup_steps = int(args.warmup_ratio * total_steps)
    
    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.1, 0.5 * (1 + math.cos(math.pi * progress)))
    
    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # Gradient scaler for mixed precision
    scaler = torch.amp.GradScaler('cuda', enabled=args.amp)

    # Save directory
    os.makedirs(args.save_dir, exist_ok=True)
    save_path_best = os.path.join(args.save_dir, f"{args.model_name}_best.pth")
    save_path_final = os.path.join(args.save_dir, f"{args.model_name}_final.pth")

    best_val_loss = float("inf")
    print_rank0(f"[INFO] Start training for {args.epochs} epochs...", rank)

    # wandb init (only on rank 0)
    if is_main_process(rank) and not args.no_wandb:
        wandb.init(project=args.wandb_project, name=args.wandb_name, config=vars(args))
        wandb.watch(policy, log="parameters", log_freq=500)
        wandb.define_metric("epoch")
        wandb.define_metric("train_loss", step_metric="epoch")
        wandb.define_metric("val_loss", step_metric="epoch")
        wandb.define_metric("val_loss_hco_only", step_metric="epoch")
        wandb.define_metric("fusion_gate", step_metric="epoch")
        wandb.define_metric("lr", step_metric="epoch")

    if is_main_process(rank):
        steps_per_epoch = len(train_dataset) // (args.batch_size * world_size)

    steps_per_epoch = len(train_loader)

    print("steps_per_epoch:", steps_per_epoch)
    # exit(0)

    for epoch in range(start_epoch, args.epochs):
        # Set epoch for sampler
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        
        # ========== Train ==========
        policy.train()
        train_loss = 0.0
        num_batches = 0
        nan_batches = 0
        
        pbar = tqdm(train_loader,
                    total=steps_per_epoch, 
                    desc=f"Epoch {epoch+1}/{args.epochs} [Train]", 
                    disable=not is_main_process(rank), leave=False)
        
        for step, batch in enumerate(pbar):
            if step >= steps_per_epoch:
                break

            hco, oco, hand_pose, act = batch
            hco = hco.to(device, non_blocking=True)
            oco = oco.to(device, non_blocking=True)
            hand_pose = hand_pose.to(device, non_blocking=True)
            act = act.to(device, non_blocking=True)
            
            # 每个 rank 在一个 epoch 内，yield 的 batch 数必须完全一致
            # Skip NaN batches
            valid = (
                not torch.isnan(hco).any() 
                and not torch.isnan(oco).any()
                and not torch.isnan(hand_pose).any()
                and not torch.isnan(act).any()
            )
            # if torch.isnan(hco).any() or torch.isnan(oco).any() or torch.isnan(act).any():
            #     nan_batches += 1
            #     continue

            # Optional noise augmentation
            if args.noise_scale > 0.0:
                act = act * (1.0 + torch.randn_like(act) * args.noise_scale)

            optimizer.zero_grad(set_to_none=True)
            
            # Mixed precision forward
            with torch.amp.autocast('cuda', enabled=args.amp, dtype=torch.bfloat16):
                pred = policy(hco, oco, hand_pose, use_oco=True)
                loss = criterion(pred, act)
            
            # if torch.isnan(loss):
            #     nan_batches += 1
            #     continue
            if not valid or torch.isnan(loss):
                nan_batches += 1
                loss = loss * 0.0
            
            # Backward with gradient scaling
            scaler.scale(loss).backward()
            
            if args.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(policy.parameters(), args.grad_clip)
            
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            
            train_loss += loss.item()
            num_batches += 1
            
            pbar.set_postfix(loss=f"{loss.item():.4f}")
        
        if nan_batches > 0:
            print_rank0(f"[WARNING] Epoch {epoch+1}: Skipped {nan_batches} NaN batches", rank)

        avg_train_loss = train_loss / max(num_batches, 1)

        # ========== Validation ==========
        avg_val_loss = avg_train_loss
        avg_val_loss_hco_only = 0.0
        
        if val_loader is not None:
            policy.eval()
            val_loss = 0.0
            val_loss_hco_only = 0.0
            val_batches = 0
            
            with torch.no_grad():
                for batch in tqdm(val_loader, desc=f"Epoch {epoch+1} [Val]", 
                                  disable=not is_main_process(rank), leave=False):
                    hco, oco, hand_pose, act = batch
                    hco = hco.to(device, non_blocking=True)
                    oco = oco.to(device, non_blocking=True)
                    hand_pose = hand_pose.to(device, non_blocking=True)
                    act = act.to(device, non_blocking=True)

                    with torch.amp.autocast('cuda', enabled=args.amp, dtype=torch.bfloat16):
                        pred = policy(hco, oco, hand_pose, use_oco=True)
                        loss = criterion(pred, act)
                        
                        pred_hco = policy(hco, oco, hand_pose, use_oco=False)
                        loss_hco = criterion(pred_hco, act)
                    
                    val_loss += loss.item()
                    val_loss_hco_only += loss_hco.item()
                    val_batches += 1

            avg_val_loss = val_loss / max(val_batches, 1)
            avg_val_loss_hco_only = val_loss_hco_only / max(val_batches, 1)
        
        # Get fusion gate value
        model_ref = policy.module if is_distributed else policy
        fusion_gate = model_ref.get_fusion_gate()
        
        # All-reduce losses for logging
        if is_distributed:
            loss_tensor = torch.tensor([avg_train_loss, avg_val_loss], device=device)
            dist.all_reduce(loss_tensor, op=dist.ReduceOp.AVG)
            avg_train_loss, avg_val_loss = loss_tensor.tolist()

        if is_main_process(rank):
            current_lr = scheduler.get_last_lr()[0]
            print(f"Epoch {epoch+1:03d} | Train: {avg_train_loss:.6f} | Val: {avg_val_loss:.6f} | "
                  f"Val(HCO): {avg_val_loss_hco_only:.6f} | Gate: {fusion_gate:.4f} | LR: {current_lr:.2e}")
            
            if not args.no_wandb:
                wandb.log({
                    "epoch": epoch + 1,
                    "train_loss": avg_train_loss,
                    "val_loss": avg_val_loss,
                    "val_loss_hco_only": avg_val_loss_hco_only,
                    "fusion_gate": fusion_gate,
                    "lr": current_lr,
                })

        # ========== Save (rank 0 only) ==========
        if is_main_process(rank):
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": model_ref.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "val_loss": avg_val_loss,
                    "val_loss_hco_only": avg_val_loss_hco_only,
                    "fusion_gate": fusion_gate,
                    "args": vars(args),
                }, save_path_best)
                print(f"[INFO] Saved new best model (val loss: {avg_val_loss:.6f})")
                
                if not args.no_wandb:
                    wandb.run.summary["best_val_loss"] = best_val_loss
                    wandb.run.summary["best_fusion_gate"] = fusion_gate

            if (epoch + 1) % args.save_interval == 0 and not args.save_best_only:
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": model_ref.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "args": vars(args),
                }, os.path.join(args.save_dir, f"{args.model_name}_epoch{epoch+1}.pth"))

        # Sync before next epoch
        if is_distributed:
            dist.barrier()
        
        gc.collect()
        torch.cuda.empty_cache()

    # Final save
    if is_main_process(rank):
        model_ref = policy.module if is_distributed else policy
        torch.save({
            "model_state_dict": model_ref.state_dict(),
            "args": vars(args),
        }, save_path_final)
        print(f"✅ [INFO] Training complete. Final model saved at: {save_path_final}")
        
        if not args.no_wandb:
            wandb.finish()
    
    cleanup_distributed()


# ============ CLI ============
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Distributed training for GraspNetV4 with large-scale datasets")
    
    # Basic settings
    parser.add_argument("--dataset_path", type=str, required=True, help="Path to dataset directory")
    parser.add_argument("--trajectory", type=str, default="*.pt",
                        help="Subdirectory or glob pattern (e.g., 'temp' or '*.pt')")
    parser.add_argument("--save_dir", type=str, default="./checkpoints/v4_parallel")
    parser.add_argument("--model_name", type=str, default="graspnet_v4_parallel_MORE_OCO")
    
    # Training hyperparameters
    parser.add_argument("--batch_size", type=int, default=256, help="Batch size per GPU")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=2e-5)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--warmup_ratio", type=float, default=0.04, help="Warmup ratio of total steps")
    parser.add_argument("--noise_scale", type=float, default=0.001)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--prefetch_factor", type=int, default=2)
    
    # GraspNetV4 specific
    parser.add_argument("--model_type", type=str, default="v4", choices=["v4", "hco", "oco"])
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--oco_points", type=int, default=1000)
    parser.add_argument("--oco_feat_dim", type=int, default=4)
    parser.add_argument("--oco_dropout", type=float, default=0)
    
    # Memory optimization
    parser.add_argument("--use_streaming", action="store_true", 
                        help="Use streaming dataset for minimal memory (no validation)")
    parser.add_argument("--cache_size", type=int, default=3,
                        help="Number of data files to cache in memory (for lazy loading)")
    parser.add_argument("--shuffle_buffer_size", type=int, default=10000,
                        help="Shuffle buffer size for streaming dataset")
    parser.add_argument("--amp", action="store_true", default=False, 
                        help="Use automatic mixed precision")
    parser.add_argument("--half", action="store_true", help="Use bfloat16 for model")
    
    # Checkpoint
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume from")
    parser.add_argument("--save_best_only", action="store_true")
    parser.add_argument("--save_interval", type=int, default=10)
    
    # Logging
    parser.add_argument("--wandb_project", type=str, default="grasp-training")
    parser.add_argument("--wandb_name", type=str, default="graspnet-v4-parallel")
    parser.add_argument("--no_wandb", action="store_true", help="Disable wandb logging")
    
    args = parser.parse_args()
    
    train_policy(args)

"""
torchrun --nproc_per_node=6 train_parallel.py \
  --dataset_path /media/disk2/wenzhuang/trajectory_data \
  --trajectory trajectory_450_obj.pt \
  --save_dir ./checkpoints/v4 \
  --model_name graspnet_v4 \
  --batch_size 512 \
  --lr 1e-4 \
  --weight_decay 1e-5 \
  --epochs 200 \
  --noise_scale 0.001 \
  --grad_clip 1.0 \
  --num_workers 4 \
  --hidden_dim 256 \
  --oco_points 1000 \
  --oco_feat_dim 4 \
  --oco_dropout 0.3 \
  --wandb_project grasp-training \
  --wandb_name graspnet-v4
"""