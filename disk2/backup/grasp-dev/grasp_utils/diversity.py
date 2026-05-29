import os, sys
import numpy as np
import argparse
import warnings

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

def compute_diversity(success_q):
    """
    Args:
        success_q (np.ndarray): Array of shape (N, D) where N is the number of successful grasps and D is the dimension of qpos.
    """
    return np.std(success_q, axis=0).mean()

def collect_qpos(summary_dir, success_q_filename="successful_poses.npz"):
    all_success_q = []
    obj_cnt, valid_obj_cnt = 0, 0
    for obj_code in os.listdir(summary_dir):
        obj_dir = os.path.join(summary_dir, obj_code)
        if not os.path.isdir(obj_dir):
            continue
        success_q_file = os.path.join(obj_dir, success_q_filename)
        if os.path.exists(success_q_file):
            data = np.load(success_q_file)
            if "qpos" in data:
                all_success_q.append(data["qpos"])
                valid_obj_cnt += 1
        obj_cnt += 1
    if obj_cnt > valid_obj_cnt:
        print(f"[WARNING] Only {valid_obj_cnt}/{obj_cnt} objects have successful grasps.")
    elif obj_cnt == valid_obj_cnt:
        print(f"[INFO] All {obj_cnt} objects have successful grasps.")
    if all_success_q:
        return np.vstack(all_success_q)
    else:
        return np.array([])
    
if __name__ == "__main__":
    warnings.simplefilter(action='ignore', category=FutureWarning)
    parser = argparse.ArgumentParser(description="Compute diversity of successful grasps.")
    parser.add_argument("--summary_dir", type=str, required=True, help="Directory containing summary subdirectories for each object.")

    args = parser.parse_args()

    all_success_q = collect_qpos(args.summary_dir)
    if all_success_q.size == 0:
        print("No successful grasps found.")
        exit(0)
    diversity = compute_diversity(all_success_q)
    print(f"Diversity (mean std of qpos): {diversity:.6f}")
