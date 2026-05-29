import os
import torch
import argparse

def split_dataset(file_path, output_dir):
    assert os.path.exists(file_path), f"File not found: {file_path}"
    os.makedirs(output_dir, exist_ok=True)

    print(f"[INFO] Loading dataset: {file_path}")
    raw = torch.load(file_path, weights_only=False)

    observations = raw["observations"]
    actions = raw["actions"]
    traj_indices = raw.get("trajectory_indices", None)
    object_labels = raw.get("object_labels", None)

    # ============= Case 1: No trajectory_indices -> even split =============
    if traj_indices is None or len(traj_indices) == 0:
        print("[WARNING] No trajectory_indices found. Splitting evenly by samples.")

        N = len(observations)
        part_size = N // 3

        for i in range(3):
            start = i * part_size
            end = (i + 1) * part_size if i < 2 else N

            sub = {
                "observations": observations[start:end],
                "actions": actions[start:end],
            }
            if object_labels is not None:
                sub["object_labels"] = object_labels[start:end]

            outname = f"no_traj_part{i+1}.pt"
            torch.save(sub, os.path.join(output_dir, outname))
            print(f"[SAVED] {outname}: samples {start} → {end}")

        return

    # ============= Case 2: Split by trajectory_indices =============
    num_traj = len(traj_indices)
    print(f"[INFO] Found {num_traj} trajectories")

    # shuffle traj order
    perm = torch.randperm(num_traj).tolist()
    traj_shuffled = [traj_indices[i] for i in perm]

    # split indices into 3 subsets
    k = num_traj // 3
    parts = [
        traj_shuffled[:k],
        traj_shuffled[k:2*k],
        traj_shuffled[2*k:]
    ]

    # For each part, gather samples
    for p_idx, traj_group in enumerate(parts):
        sample_ids = []
        for (s, e) in traj_group:
            sample_ids.extend(list(range(s, e)))

        print(f"[INFO] Part {p_idx+1}: trajectories={len(traj_group)}, samples={len(sample_ids)}")

        sub_obs = [observations[i] for i in sample_ids]
        sub_act = [actions[i] for i in sample_ids]

        sub = {
            "observations": sub_obs,
            "actions": sub_act,
            "trajectory_indices": traj_group,
        }
        if object_labels is not None:
            sub["object_labels"] = [object_labels[i] for i in sample_ids]

        outname = f"{num_traj}_part{p_idx+1}.pt"
        torch.save(sub, os.path.join(output_dir, outname))
        print(f"[SAVED] {outname}")

    print("[DONE] Dataset successfully split into 3 parts.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", type=str, required=True,
                        help="Path to original dataset file (.pt)")
    parser.add_argument("--out", type=str, required=True,
                        help="Output directory")

    args = parser.parse_args()
    split_dataset(args.file, args.out)
