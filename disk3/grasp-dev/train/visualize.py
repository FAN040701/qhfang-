import os, sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import subprocess
import random
import shutil
import glob
import argparse
import yaml

def run_cmd(cmd: str):
    print(f"\n>>> Running: {cmd}")
    result = subprocess.run(cmd, shell=True)
    if result.returncode != 0:
        raise RuntimeError(f"Command failed with return code {result.returncode}: {cmd}")
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize/evaluate trained policy")
    parser.add_argument("--config", type=str, default="config/visualize.yaml")
    parser.add_argument("--v4", action="store_true", help="Use GraspNetV4 (eval4.py) instead of eval3.py")
    args = parser.parse_args()
    with open(args.config, 'r') as f:
        cfg = yaml.safe_load(f)

    obj_test_list = os.path.abspath(cfg['obj_test_list'])
    
    # Choose eval script based on model version
    if args.v4 or cfg.get('use_v4', False):
        # GraspNetV4 evaluation with point cloud fusion
        eval_script = "eval4.py"
        
        # V4 specific parameters
        hidden_dim = cfg.get('hidden_dim', 256)
        oco_points = cfg.get('oco_points', 1000)
        oco_feat_dim = cfg.get('oco_feat_dim', 4)
        use_hco_only = cfg.get('use_hco_only', False)
        
        hco_only_flag = "--use_hco_only" if use_hco_only else ""
        half_traj_flag = "--half_traj" if cfg.get('half_traj', True) else ""
        
        run_cmd(f"python {eval_script} --gpu {cfg['gpu']} --dataset_dir {cfg['object_dir']} --obj_list_file {obj_test_list} --demo_dir {cfg['filtered_demo_dir']} \
                --num_tests {cfg['num_tests']} --num_envs {cfg['num_envs']} --checkpoint {cfg['checkpoint_dir']} --model {cfg['eval_model_name']} \
                --model_type {cfg['model_type']} --summary {cfg['summary']} --hidden_dim {hidden_dim} --oco_points {oco_points} --oco_feat_dim {oco_feat_dim} \
                {hco_only_flag} {half_traj_flag} --headless")
    else:
        # Original eval3.py for legacy models
        eval_script = "eval3.py"
        half_traj_flag = "--half_traj" if cfg.get('half_traj', True) else ""
        
        run_cmd(f"python {eval_script} --gpu {cfg['gpu']} --dataset_dir {cfg['object_dir']} --obj_list_file {obj_test_list} --demo_dir {cfg['filtered_demo_dir']} \
                --num_tests {cfg['num_tests']} --num_envs {cfg['num_envs']} --checkpoint {cfg['checkpoint_dir']} --model {cfg['eval_model_name']} \
                --summary {cfg['summary']} {half_traj_flag} --headless")
    