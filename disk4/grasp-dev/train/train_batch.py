import argparse
import os

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--src', default="../data/graspdata", type=str)
    parser.add_argument("--num_envs", type=int, default=1, help="Number of parallel environments")
    parser.add_argument("--batch_size", type=int, default=64, help="Training batch size")
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--noise_scale", type=float, default=0.0, help="standard deviation of Gaussian noise on actions")
    parser.add_argument("--save_dir", type=str, default="./checkpoints", help="Directory to save checkpoints")
    parser.add_argument("--traj_len", type=int, default=75, help="Length of each trajectory")
    parser.add_argument("--num_demos", type=int, default=100, help="Number of demonstrations to generate")
    args = parser.parse_args()

    gpu_cnt = 0

    with open("run.sh", "w") as f:
        for obj_code in os.listdir(args.src):
            f.write(
                f"python train.py --obj_code {obj_code} --num_demos {args.num_demos} --num_envs {args.num_envs} --noise_scale {args.noise_scale} --traj_len {args.traj_len} --epochs {args.epochs}\n"
            )
            gpu_cnt += 1