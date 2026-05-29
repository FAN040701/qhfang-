#!/usr/bin/env python3
"""
Parallel data collection script for running multiple collect_data_multi.py instances
on different GPUs simultaneously.

Usage:
    python run_collect_parallel.py --gpus 0,1,2,3 --total_objects 1500 --num_demos 100

This script:
1. Reads available object codes from the demo directory
2. Filters out objects already in splits/train.bak and splits/test.bak
3. Splits the new objects evenly across specified GPUs
4. Runs collect_data_multi.py in parallel on each GPU
"""

import os
import sys
import argparse
import subprocess
from pathlib import Path
from datetime import datetime
import time

import yaml


def load_yaml_config(config_path: str) -> dict:
    """Load configuration from a YAML file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def parse_args():
    parser = argparse.ArgumentParser(description="Parallel data collection launcher")
    parser.add_argument("--config", type=str, default=None,
                        help="Path to YAML config file (overrides other arguments)")
    parser.add_argument("--gpus", type=str, default="0,1,2,3",
                        help="Comma-separated list of GPU IDs to use (e.g., '0,1,2,3')")
    parser.add_argument("--total_objects", type=int, default=1500,
                        help="Total number of new objects to collect")
    parser.add_argument("--num_demos", type=int, default=100,
                        help="Number of demonstrations per object")
    parser.add_argument("--num_envs", type=int, default=1,
                        help="Number of parallel environments per GPU")
    parser.add_argument("--traj_len", type=int, default=75,
                        help="Trajectory length for each demonstration")
    parser.add_argument("--half", action="store_true",
                        help="Use bfloat16 to save storage")
    parser.add_argument("--demo_dir", type=str, 
                        default="/media/disk3/wenzhuang/dexgraspnet-data",
                        help="Directory containing .npy demo files")
    parser.add_argument("--dataset_dir", type=str,
                        default="/media/disk3/wenzhuang/Data/dexgraspnet",
                        help="Dataset directory with qpos.pt files")
    parser.add_argument("--save_dir", type=str,
                        default="./trajectory_data",
                        help="Base directory to save collected trajectories")
    parser.add_argument("--splits_dir", type=str,
                        default="./splits",
                        help="Directory containing train.bak and test.bak files")
    parser.add_argument("--dry_run", action="store_true",
                        help="Print commands without executing")
    parser.add_argument("--launch_delay", type=int, default=30,
                        help="Seconds to wait between launching each GPU process (default: 60)")
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to previous run directory to resume from")
    
    args = parser.parse_args()
    
    # If config file is provided, load it and override defaults
    if args.config and os.path.exists(args.config):
        print(f"[INFO] Loading config from: {args.config}")
        config = load_yaml_config(args.config)
        for key, value in config.items():
            if hasattr(args, key):
                setattr(args, key, value)
    
    return args


def read_excluded_objects(splits_dir: str) -> set:
    """Read object codes from train.bak and test.bak to exclude."""
    excluded = set()
    
    for filename in ["train.bak", "train_phase2.bak", "train_phase3.bak", "test.bak"]:
        filepath = os.path.join(splits_dir, filename)
        if os.path.exists(filepath):
            with open(filepath, "r") as f:
                for line in f:
                    line = line.strip()
                    # Skip comments and empty lines
                    if line and not line.startswith("#"):
                        excluded.add(line)
            print(f"[INFO] Loaded {len(excluded)} objects from {filename}")
    
    return excluded


def get_available_objects(demo_dir: str, dataset_dir: str) -> list:
    """Get list of object codes that have both demo and all required dataset files."""
    # Required files in dataset_dir/obj_code/
    required_files = ["qpos.pt", "sample.npy", "sdf.npz", "lpi_local.pt", "scale.npy"]
    
    # Get objects with .npy demo files
    demo_objects = set()
    for f in os.listdir(demo_dir):
        if f.endswith(".npy"):
            obj_code = f.replace(".npy", "")
            demo_objects.add(obj_code)
    
    # Filter to objects that have all required files in dataset_dir
    available = []
    for obj_code in demo_objects:
        obj_dir = os.path.join(dataset_dir, obj_code)
        if not os.path.isdir(obj_dir):
            continue
        
        # Check all required files exist
        has_all_files = all(
            os.path.exists(os.path.join(obj_dir, fname))
            for fname in required_files
        )
        if has_all_files:
            available.append(obj_code)
    
    return sorted(available)


def write_object_list(objects: list, filepath: str):
    """Write a list of object codes to a file."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "w") as f:
        f.write(f"# Generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"# Total objects: {len(objects)}\n")
        for obj in objects:
            f.write(f"{obj}\n")
    print(f"[INFO] Wrote {len(objects)} objects to {filepath}")


def split_objects_for_gpus(objects: list, num_gpus: int) -> list:
    """Split objects evenly across GPUs."""
    splits = [[] for _ in range(num_gpus)]
    for i, obj in enumerate(objects):
        splits[i % num_gpus].append(obj)
    return splits

def read_object_list(filepath: str) -> list:
    """Read object codes from a file, skipping comments"""
    objects = []
    if os.path.exists(filepath):
        with open(filepath, "r") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#"):
                    objects.append(line)
    return objects
    
def main():
    args = parse_args()
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Parse GPU list
    gpu_ids = [int(g.strip()) for g in args.gpus.split(",")]
    num_gpus = len(gpu_ids)
    print(f"[INFO] Using {num_gpus} GPUs: {gpu_ids}")
    
    if args.resume:
        run_dir = args.resume
        if not os.path.exists(run_dir):
            print("[ERROR] Resume directory does not exist:", run_dir)
            sys.exit(1)
        print(f"[INFO] Resuming from directory: {run_dir}")
        
        list_files = []
        gpu_splits = []
        for gpu_id in gpu_ids:
            list_file = os.path.join(run_dir, f"gpu{gpu_id}_objects.txt")
            if not os.path.exists(list_file):
                print(f"[ERROR] Missing object list file for GPU {gpu_id}: {list_file}")
                sys.exit(1)
            objects = read_object_list(list_file)
            gpu_splits.append(objects)
            list_files.append(list_file)
            print(f"[INFO] Loaded {len(objects)} objects for GPU {gpu_id} from {list_file}")
    
    else:
        # Read excluded objects
        excluded = read_excluded_objects(args.splits_dir)
        print(f"[INFO] Total excluded objects (train.bak + test.bak): {len(excluded)}")
        
        # Get available objects
        all_objects = get_available_objects(args.demo_dir, args.dataset_dir)
        print(f"[INFO] Total available objects with demo and dataset: {len(all_objects)}")
        
        # Filter out excluded objects
        new_objects = [obj for obj in all_objects if obj not in excluded]
        print(f"[INFO] New objects available for collection: {len(new_objects)}")
        
        # Limit to requested number
        if len(new_objects) < args.total_objects:
            print(f"[WARNING] Only {len(new_objects)} objects available, " 
                f"requested {args.total_objects}")
            selected_objects = new_objects
        else:
            selected_objects = new_objects[:args.total_objects]
        print(f"[INFO] Selected {len(selected_objects)} objects for collection")
        
        # Create timestamp for this run
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = os.path.join(args.save_dir, f"run_{timestamp}")
        os.makedirs(run_dir, exist_ok=True)
        
        # Write full list for reference
        full_list_path = os.path.join(run_dir, "all_objects.txt")
        write_object_list(selected_objects, full_list_path)
        
        # Split objects across GPUs
        gpu_splits = split_objects_for_gpus(selected_objects, num_gpus)
        
        # Create object list files for each GPU
        list_files = []
        for i, (gpu_id, objects) in enumerate(zip(gpu_ids, gpu_splits)):
            list_file = os.path.join(run_dir, f"gpu{gpu_id}_objects.txt")
            write_object_list(objects, list_file)
            list_files.append(list_file)
            print(f"[INFO] GPU {gpu_id}: {len(objects)} objects")
    
    # Prepare and launch subprocesses
    processes = []
    log_files = []
    
    collect_script = os.path.join(script_dir, "collect_data_multi.py")
    
    for i, (gpu_id, list_file, objects) in enumerate(zip(gpu_ids, list_files, gpu_splits)):
        if not objects:
            print(f"[SKIP] GPU {gpu_id}: No objects assigned")
            continue
        
        save_name = f"gpu{gpu_id}_trajectory.pt"
        log_file = os.path.join(run_dir, f"gpu{gpu_id}.log")
        
        cmd = [
            sys.executable,
            collect_script,
            f"--gpu={gpu_id}",
            f"--obj_list_file={list_file}",
            f"--num_envs={args.num_envs}",
            f"--num_demos={args.num_demos}",
            f"--traj_len={args.traj_len}",
            f"--dataset_dir={args.dataset_dir}",
            f"--demo_dir={args.demo_dir}",
            f"--save_dir={run_dir}",
            f"--save_name={save_name}",
            "--headless",
        ]
        
        if args.half:
            cmd.append("--half")
        
        cmd_str = " ".join(cmd)
        print(f"\n[CMD] GPU {gpu_id}: {cmd_str}")
        
        if args.dry_run:
            continue
        
        # Open log file and launch subprocess
        log_f = open(log_file, "w")
        log_files.append(log_f)
        
        # Don't use CUDA_VISIBLE_DEVICES as it causes issues with IsaacSim
        # Instead, rely on --gpu argument to select the correct device
        proc = subprocess.Popen(
            cmd,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            cwd=script_dir
        )
        processes.append((gpu_id, proc))
        print(f"[INFO] Started process on GPU {gpu_id}, PID: {proc.pid}, log: {log_file}")
        
        # Delay between launches to allow IsaacSim to fully initialize
        if i < len(gpu_ids) - 1:  # Don't wait after the last one
            print(f"[INFO] Waiting {args.launch_delay}s before launching next process...")
            time.sleep(args.launch_delay)
    
    if args.dry_run:
        print("\n[DRY RUN] Commands printed above, no processes started.")
        return
    
    # Wait for all processes to complete
    print(f"\n[INFO] Waiting for {len(processes)} processes to complete...")
    print(f"[INFO] Monitor logs in: {run_dir}")
    
    failed = []
    for gpu_id, proc in processes:
        print(f"[INFO] Waiting for GPU {gpu_id} (PID {proc.pid})...")
        ret = proc.wait()
        if ret != 0:
            print(f"[ERROR] GPU {gpu_id} exited with code {ret}")
            failed.append(gpu_id)
        else:
            print(f"[OK] GPU {gpu_id} completed successfully")
    
    # Close log files
    for log_f in log_files:
        log_f.close()
    
    # Print summary
    print("\n" + "=" * 60)
    print("COLLECTION SUMMARY")
    print("=" * 60)
    print(f"Output directory: {run_dir}")
    print(f"Total objects: {len(selected_objects)}")
    print(f"GPUs used: {gpu_ids}")
    
    if failed:
        print(f"\n[WARNING] {len(failed)} GPU(s) failed: {failed}")
        print("Check log files for details.")
    else:
        print("\n[SUCCESS] All processes completed successfully!")
        print("\nTo merge all GPU outputs, run:")
        print(f"  python -c \"import torch; from collect_data_multi import merge_obj_trajectories; " 
              f"merge_obj_trajectories('{run_dir}', 'merged_trajectory.pt')\"")


if __name__ == "__main__":
    main()
