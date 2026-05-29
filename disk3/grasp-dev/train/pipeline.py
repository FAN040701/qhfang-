"""
1. find available objs, split into train/test
train -> collect_data_multi.py -> train2.py / train3.py / train4.py
test -> eval.py

Supported training modes:
- train3: Basic MLP policy (HCO only)
- train4: GraspNetV4 with progressive fusion (HCO + OCO)
"""
import os, sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import subprocess
import random
import glob
import argparse
import yaml

def run_cmd(cmd: str):
    print(f"\n>>> Running: {cmd}")
    result = subprocess.run(cmd, shell=True)
    if result.returncode != 0:
        raise RuntimeError(f"Command failed with return code {result.returncode}: {cmd}")


def build_train4_cmd(cfg: dict) -> str:
    """
    Build command line for train4.py (GraspNetV4).
    Supports all GraspNetV4 specific parameters.
    """
    cmd_parts = [
        f"python train4.py",
        f"--gpu {cfg['gpu']}",
        f"--dataset_path {cfg['dataset_path']}",
        f"--trajectory {cfg['trajectory']}",
        f"--save_dir {cfg['save_dir']}",
        f"--model_name {cfg['model_name']}",
        # Training hyperparameters
        f"--batch_size {cfg['batch_size']}",
        f"--lr {cfg['lr']}",
        f"--weight_decay {cfg['weight_decay']}",
        f"--epochs {cfg['epochs']}",
        f"--noise_scale {cfg['noise_scale']}",
        f"--grad_clip {cfg['grad_clip']}",
        f"--num_workers {cfg['num_workers']}",
        # GraspNetV4 architecture
        f"--hidden_dim {cfg['hidden_dim']}",
        f"--oco_points {cfg['oco_points']}",
        f"--oco_feat_dim {cfg['oco_feat_dim']}",
        f"--oco_dropout {cfg['oco_dropout']}",
        # Wandb
        f"--wandb_project {cfg['wandb_project']}",
        f"--wandb_name {cfg['wandb_name']}",
    ]
    
    # Boolean flags
    if cfg.get('half', False):
        cmd_parts.append("--half")
    if cfg.get('save_best_only', False):
        cmd_parts.append("--save_best_only")
    
    return " \\\n        ".join(cmd_parts)


def build_train3_cmd(cfg: dict) -> str:
    """
    Build command line for train3.py (basic MLP policy).
    """
    cmd_parts = [
        f"python train3.py",
        f"--gpu {cfg['gpu']}",
        f"--dataset_path {cfg['trajectory_dir']}",
        f"--trajectory {cfg['trajectory_name']}",
        f"--save_dir {cfg['checkpoint_dir']}",
        f"--model_name {cfg['model_name']}",
        f"--batch_size {cfg['batch_size']}",
        f"--epochs {cfg['epochs']}",
        f"--noise_scale {cfg['noise_scale']}",
    ]
    
    if cfg.get('save_best_only', False):
        cmd_parts.append("--save_best_only")
    
    return " \\\n        ".join(cmd_parts)
    
def ready(path: str) -> bool:
    required_patterns = ["lpi*.pt", "sample.npy", "sdf.npz", "usd"]
    for pattern in required_patterns:
        if not glob.glob(os.path.join(path, pattern)):
            return False
    return True
    
def find_and_split_objs(obj_root: str, train_split: float, args, num_obj: int = None):
    objs = [d for d in os.listdir(obj_root) if os.path.isdir(os.path.join(obj_root, d))]
    objs = [d for d in objs if ready(os.path.join(obj_root, d))]
    objs.sort()
    random.shuffle(objs)
    if num_obj is not None:
        objs = objs[:num_obj]
    n_train = int(len(objs) * train_split)
    train_objs, test_objs = objs[:n_train], objs[n_train:]
    print(f"Found {len(objs)} objects → train={len(train_objs)}, test={len(test_objs)}")
    with open(args.config, 'r') as f:
        cfg = yaml.safe_load(f)
    cfg["trajectory_name"] = f"trajectory_{n_train}_obj.pt"
    with open(args.config, 'w') as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return train_objs, test_objs, cfg

def save_split(train_objs, test_objs):
    os.makedirs("splits", exist_ok=True)
    with open("splits/train.txt", "w") as f:
        f.write("\n".join(train_objs))
    with open("splits/test.txt", "w") as f:
        f.write("\n".join(test_objs))
    print("Saved train/test split to splits/train.txt & splits/test.txt")
    obj_train_list = os.path.abspath("splits/train.txt")
    obj_test_list = os.path.abspath("splits/test.txt")
    return obj_train_list, obj_test_list

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train imitation learning policy from multi-object dataset")
    parser.add_argument("--config", type=str, default="config/pipeline.yaml",
                        help="Path to main pipeline config (for data collection & eval)")
    parser.add_argument("--train_config", type=str, default=None,
                        help="Path to training config (e.g., config/train/v4.yaml). If provided, uses this for training.")
    parser.add_argument("--mode", type=str, default="train3", choices=["train3", "train4", "all"],
                        help="Training mode: train3 (basic MLP), train4 (GraspNetV4), or all")
    parser.add_argument("--skip_data", action="store_true", help="Skip data collection step")
    parser.add_argument("--skip_train", action="store_true", help="Skip training step")
    parser.add_argument("--skip_eval", action="store_true", help="Skip evaluation step")
    args = parser.parse_args()
    
    # Load main config
    with open(args.config, 'r') as f:
        cfg = yaml.safe_load(f)

    # Load training config if provided
    train_cfg = None
    if args.train_config:
        with open(args.train_config, 'r') as f:
            train_cfg = yaml.safe_load(f)
        print(f"[INFO] Loaded training config from: {args.train_config}")

    # train_objs, test_objs, cfg = find_and_split_objs(cfg["object_dir"], cfg["train_split"], args, cfg["num_obj"])
    # obj_train_list, obj_test_list = save_split(train_objs, test_objs)

    obj_train_list = os.path.abspath("splits/train.txt")
    obj_test_list = os.path.abspath("splits/test.txt")

    # ========== Data Collection ==========
    if not args.skip_data:
        print("\n" + "="*60)
        print("STAGE 1: Data Collection")
        print("="*60)
        # run_cmd(f"python collect_data_multi.py --gpu {cfg['gpu']}\
        #         --dataset_dir {cfg['object_dir']} --demo_dir {cfg['demo_dir']} --save_dir {cfg['trajectory_dir']} --save_name {cfg['trajectory_name']} --obj_list_file {obj_train_list} \
        #         --num_demos {cfg['num_demos']} --num_envs {cfg['num_envs']} --headless")
        print("[SKIP] Data collection is commented out. Uncomment to enable.")
    
    # ========== Training ==========
    if not args.skip_train:
        print("\n" + "="*60)
        print(f"STAGE 2: Training (mode={args.mode})")
        print("="*60)
        
        if args.mode == "train3" or args.mode == "all":
            print("\n>>> Training with train3.py (Basic MLP policy)")
            cmd = build_train3_cmd(cfg)
            run_cmd(cmd)
        
        if args.mode == "train4" or args.mode == "all":
            print("\n>>> Training with train4.py (GraspNetV4 with progressive fusion)")
            if train_cfg is None:
                # Use default v4 config
                default_v4_config = "config/train/v4.yaml"
                if os.path.exists(default_v4_config):
                    with open(default_v4_config, 'r') as f:
                        train_cfg = yaml.safe_load(f)
                    print(f"[INFO] Using default v4 config: {default_v4_config}")
                else:
                    raise FileNotFoundError(f"Training config not found. Please provide --train_config or create {default_v4_config}")
            
            cmd = build_train4_cmd(train_cfg)
            run_cmd(cmd)
    
    # ========== Distributed Training ==========
    # run_cmd(f"torchrun --nproc_per_node=1 train_parallel.py --dataset_path {cfg['trajectory_dir']} --trajectory {cfg['trajectory_name']} \
    #         --batch_size {cfg['batch_size']} --epochs {cfg['epochs']} --noise_scale {cfg['noise_scale']} \
    #         --save_dir {cfg['checkpoint_dir']} --model_name {cfg['model_name']}")
    
    # ========== Evaluation ==========
    if not args.skip_eval:
        print("\n" + "="*60)
        print("STAGE 3: Evaluation")
        print("="*60)
        # run_cmd(f"python eval2.py --dataset_dir {cfg['object_dir']} --obj_list_file {obj_test_list} --demo_dir {cfg['filtered_demo_dir']} \
        #         --num_tests {cfg['num_tests']} --num_envs {cfg['num_envs']} --checkpoint {cfg['checkpoint_dir']} --model {cfg['eval_model_name']} \
        #         --summary {cfg['summary']} --headless")
        print("[SKIP] Evaluation is commented out. Uncomment to enable.")
    
    print("\n" + "="*60)
    print("Pipeline completed!")
    print("="*60)