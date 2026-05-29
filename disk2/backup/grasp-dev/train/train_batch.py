import argparse
import os, glob
import logging

os.environ["CUDA_VISIBLE_DEVICES"] = "4, 5, 6, 7"

def is_setup(path):
    required_patterns = ["lpi*.pt", "sample.npy", "sdf.npz", "usd"]
    for pattern in required_patterns:
        if not glob.glob(os.path.join(path, pattern)):
            return False
    return True

def is_trained(path):
    ckpts = ["best_model.pth", "final_model.pth"]
    return all(os.path.exists(os.path.join(path, f)) for f in ckpts)

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    parser = argparse.ArgumentParser()
    parser.add_argument('--src', default="../data/graspdata", type=str) # src dataset dir where all object folders are
    parser.add_argument("--demo_dir", type=str, default="/media/disk3/wenzhuang/dexgraspnet-data",
        help="Path to the demo directory. Contains <obj_code>.npy file")
    parser.add_argument("--num_envs", type=int, default=1, help="Number of parallel environments")
    parser.add_argument("--batch_size", type=int, default=64, help="Training batch size")
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--noise_scale", type=float, default=0.0, help="standard deviation of Gaussian noise on actions")
    parser.add_argument("--save_dir", type=str, default="./checkpoints", help="Directory to save checkpoints")
    parser.add_argument("--save_best_only", action="store_true", 
        help="If set, only save best_model.pth (skip checkpoints and final_model.pth)")
    parser.add_argument("--model_name", type=str, default="best_model", help="Name of the model trained")
    parser.add_argument("--traj_len", type=int, default=75, help="Length of each trajectory")
    parser.add_argument("--num_demos", type=int, default=100, help="Number of demonstrations to generate")
    args = parser.parse_args()

    if ("CUDA_VISIBLE_DEVICES" not in os.environ.keys()):
        print("Please set CUDA_VISIBLE_DEVICES")
        print("Perhaps you want to run: `export CUDA_VISIBLE_DEVICES=0,1,2,3`")
        exit()

    gpu_list = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    print(f'gpu_list: {gpu_list}')

    gpu_cnt = 0

    with open("run.sh", "w") as f:
        for obj_code in os.listdir(args.src):
            path = os.path.join(args.src, obj_code)
            ckpt_path = os.path.join(args.save_dir, obj_code)
            # if os.path.exists(ckpt_path) and is_trained(ckpt_path):
            #     logging.info(f"Skipping {obj_code}, already trained.")
            #     continue
            if not os.path.isdir(path) or not is_setup(path):
                logging.warning(f"Skipping {obj_code}, not properly set up.")
                continue
            
            cmd = (
                f"python train.py --gpu {gpu_list[gpu_cnt%len(gpu_list)]} "
                f"--dataset_dir {args.src} --demo_dir {args.demo_dir} --obj_code {obj_code} --model_name {args.model_name} "
                f"--num_demos {args.num_demos} --num_envs {args.num_envs} "
                f"--noise_scale {args.noise_scale} --traj_len {args.traj_len} "
                f"--epochs {args.epochs} --headless"
            )

            if args.save_best_only:
                cmd += " --save_best_only"

            f.write(cmd + "\n")
            gpu_cnt += 1