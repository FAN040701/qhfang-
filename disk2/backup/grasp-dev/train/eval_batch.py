import argparse
import os
import logging

os.environ["CUDA_VISIBLE_DEVICES"] = "0, 1, 2, 3"

def is_setup(path):
    required_files = ["best_model.pth"]
    return all(os.path.exists(os.path.join(path, f)) for f in required_files)

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    parser = argparse.ArgumentParser()
    parser.add_argument('--src', default="../data/graspdata", type=str) # src dataset dir where all object folders are
    parser.add_argument('--ckpt', type=str, default="checkpoints")
    parser.add_argument('--num_tests', type=int, default=150)
    parser.add_argument('--num_envs', type=int, default=10)
    parser.add_argument('--model', type=str, default="best_model")
    parser.add_argument('--summary', type=str)
    parser.add_argument('--max_steps', type=int, default=200)
    args = parser.parse_args()

    if ("CUDA_VISIBLE_DEVICES" not in os.environ.keys()):
        print("Please set CUDA_VISIBLE_DEVICES")
        print("Perhaps you want to run: `export CUDA_VISIBLE_DEVICES=0,1,2,3`")
        exit()
    
    gpu_list = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    print(f'gpu_list: {gpu_list}')

    gpu_cnt = 0

    with open("eval.sh", "w") as f:
        for obj_code in os.listdir(args.ckpt):
            ckpt_path = os.path.join(args.ckpt, obj_code)
            if not os.path.isdir(ckpt_path) or not is_setup(ckpt_path):
                logging.warning(f"Skipping {obj_code}, not properly set up. Perhaps not trained")
                continue

            f.write(
                f"python eval.py --gpu {gpu_list[gpu_cnt%len(gpu_list)]} --dataset_path {args.src} --checkpoint {args.ckpt} --summary {args.summary} --obj_code {obj_code} --model {args.model} --num_tests {args.num_tests} --num_envs {args.num_envs} --max_steps {args.max_steps} --headless\n"
            )
            gpu_cnt += 1