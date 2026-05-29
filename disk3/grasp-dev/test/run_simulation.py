import os
import subprocess
import glob
import time

# Path to the original script
ORIGINAL_SCRIPT = "test_grasp.py"  # Replace with the actual path to your script
DATASET_PATH = "D:\\Internship\\2025_Spring\\Data\\dexgraspnet"

def get_object_codes():
    """Get all object codes from the dataset directory."""
    object_codes = []
    for folder in glob.glob(os.path.join(DATASET_PATH, "*")):
        if os.path.isdir(folder):
            obj_code = os.path.basename(folder)
            object_codes.append(obj_code)
    return sorted(object_codes)

def run_for_all_objects():
    """Run the original script for each object code sequentially."""
    object_codes = get_object_codes()
    total_objects = len(object_codes)
    
    print(f"[INFO] Found {total_objects} object codes to process")
    print(f"[INFO] Starting sequential execution...")
    
    for i, obj_code in enumerate(object_codes, 1):
        if not os.path.exists(os.path.join(DATASET_PATH, obj_code, "qpos.pt")):
            print(f"[WARNING] Skipping {obj_code} as qpos.pt does not exist")
            continue
        if not os.path.exists(os.path.join(DATASET_PATH, obj_code, "scale.npy")):
            print(f"[WARNING] Skipping {obj_code} as scale.npy does not exist")
            continue
        print(f"\n{'='*80}")
        print(f"[INFO] Processing object {i}/{total_objects}: {obj_code}")
        print(f"{'='*80}")
        
        try:
            # Run the original script with the current object code
            cmd = ["python", ORIGINAL_SCRIPT, "--obj_code", obj_code]
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=True
            )
            
            print(f"[SUCCESS] Completed processing {obj_code}")
            print(f"[STDOUT]\n{result.stdout}")
            if result.stderr:
                print(f"[STDERR]\n{result.stderr}")
                
        except subprocess.CalledProcessError as e:
            print(f"[ERROR] Failed to process {obj_code}")
            print(f"[STDERR]\n{e.stderr}")
        except Exception as e:
            print(f"[ERROR] Unexpected error while processing {obj_code}: {str(e)}")
            
        # Small delay to ensure resources are properly released
        time.sleep(1)
    
    print(f"\n{'='*80}")
    print(f"[INFO] Completed processing all {total_objects} objects")
    print(f"{'='*80}")

if __name__ == "__main__":
    run_for_all_objects()