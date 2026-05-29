import numpy as np
import os
import argparse

def show_demo_structure(demo_path, idx = 0):
    if not os.path.exists(demo_path):
        print(f"[ERROR] Demo file {demo_path} does not exist.")
        return
    data = np.load(demo_path, allow_pickle=True)
    print(f">>>> Displaying demo number: {idx} >>>>")
    print(f"data shape: {data.shape}")
    print(f"data content: {data[idx]}")
    print("qpos type: ", type(data[idx]['qpos']['robot0:FFJ3']))
    print("joint nums: ", len(data[idx]['qpos'].keys()))
    print("-" * 40)
    for key in data[idx].keys():
        print(f"Key: {key}")
        print("data shape:", data[idx][key])
        print("-" * 40)

def main():
    parser = argparse.ArgumentParser(description="Display structure of a demo .npy file.")
    parser.add_argument('--demo_name', type=str, default="core-bottle-1a7ba1f4c892e2da30711cdbdbc73924.npy",
                        help="Name of the demo .npy file")
    parser.add_argument('--idx', type=int, default=0,
                        help="Index of the data array to inspect")
    args = parser.parse_args()

    demo_file = "D:\\Internship\\2025_Spring\\dexgraspnet-data"
    demo_path = os.path.join(demo_file, args.demo_name)
    show_demo_structure(demo_path, args.idx)

if __name__ == "__main__":
    main()