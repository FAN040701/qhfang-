import argparse
import os
import glob

def process_dir(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"The file {path} does not exist.")
    
    has_demo, has_sample, has_lpi, has_sdf_field = False, False, False, False
    
    if os.path.exists(os.path.join(path, "usd")) and os.path.exists(os.path.join(path, "qpos.pt")):
        has_demo = True

    if os.path.exists(os.path.join(path, "sample.npy")):
        has_sample = True

    pattern = os.path.join(path, "lpi*")
    if glob.glob(pattern):
        has_lpi = True

    if os.path.exists(os.path.join(path, "sdf.npz")):
        has_sdf_field = True

    return {
        "has_demo": has_demo,
        "has_sample": has_sample,
        "has_lpi": has_lpi,
        "has_sdf_field": has_sdf_field,
    }

def main():
    parser = argparse.ArgumentParser(description="Process some metadata.")
    parser.add_argument("--dataset", type=str, required=True, help="Path to the dataset")
    args = parser.parse_args()

    has_demo, has_sample, has_lpi, has_sdf_field, cnt = 0, 0, 0, 0, 0
    for subdir in os.listdir(args.dataset):
        path = os.path.join(args.dataset, subdir)
        if os.path.isdir(path):
            metadata = process_dir(path)
            cnt += 1
            has_demo += metadata["has_demo"]
            has_sample += metadata["has_sample"]
            has_lpi += metadata["has_lpi"]
            has_sdf_field += metadata["has_sdf_field"]

    print("===== Summary =====")
    print(f"Total directories processed: {cnt}")
    print(f"Directories with demo: {has_demo} ({(has_demo/cnt)*100:.2f}%)")
    print(f"Directories with sample: {has_sample} ({(has_sample/cnt)*100:.2f}%)")
    print(f"Directories with LPI: {has_lpi} ({(has_lpi/cnt)*100:.2f}%)")
    print(f"Directories with SDF field: {has_sdf_field} ({(has_sdf_field/cnt)*100:.2f}%)")
    print("===== End =====")

if __name__ == "__main__":
    main()