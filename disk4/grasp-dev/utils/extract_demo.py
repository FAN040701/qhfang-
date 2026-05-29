import torch
import numpy as np
import os
import argparse

from obj2usd import scale_single_obj

def extrace_demo(demo_file: str, 
                 obj_code: str, 
                 mesh_dir: str, 
                 output_dir: str, 
                 joints: str, 
                 force_conversion: bool, 
                 save: bool = True):
    """ Extract grasp pos data to tensors """
    demo_path = os.path.join(demo_file, obj_code + ".npy")
    if not os.path.exists(demo_path):
        print(f"[ERROR] Demo file {demo_path} does not exist.")
        return
    data = np.load(demo_path, allow_pickle=True)
    scale = [data[i]["scale"] for i in range(len(data))]

    key_order_full = ['robot0_D6Joint_transX', 'robot0_D6Joint_transY', 'robot0_D6Joint_transZ', 'robot0_D6Joint_rotX', 
        'robot0_D6Joint_rotY', 'robot0_D6Joint_rotZ', 
        'robot0_FFJ3', 'robot0_MFJ3', 'robot0_RFJ3', 'robot0_LFJ4', 'robot0_THJ4', 
        'robot0_FFJ2', 'robot0_MFJ2', 'robot0_RFJ2', 'robot0_LFJ3', 'robot0_THJ3', 
        'robot0_FFJ1', 'robot0_MFJ1', 'robot0_RFJ1', 'robot0_LFJ2', 'robot0_THJ2', 
        'robot0_FFJ0', 'robot0_MFJ0', 'robot0_RFJ0', 'robot0_LFJ1', 'robot0_THJ1', 
        'robot0_LFJ0', 'robot0_THJ0'
    ]

    key_order_truncated = ['robot0_D6Joint_transX', 'robot0_D6Joint_transY', 'robot0_D6Joint_transZ', 'robot0_D6Joint_rotX', 
        'robot0_D6Joint_rotY', 'robot0_D6Joint_rotZ', 
        'robot0_FFJ3', 'robot0_MFJ3', 'robot0_RFJ3', 'robot0_LFJ4', 'robot0_THJ4', 
        'robot0_FFJ2', 'robot0_MFJ2', 'robot0_RFJ2', 'robot0_LFJ3', 'robot0_THJ3', 
        'robot0_FFJ1', 'robot0_MFJ1', 'robot0_RFJ1', 'robot0_LFJ2', 'robot0_THJ2', 
        'robot0_LFJ1', 'robot0_THJ1', 
        'robot0_THJ0'
    ]

    key_mapping = {
        'robot0_D6Joint_transX': 'WRJTx',
        'robot0_D6Joint_transY': 'WRJTy',
        'robot0_D6Joint_transZ': 'WRJTz',
        'robot0_D6Joint_rotX': 'WRJRx',
        'robot0_D6Joint_rotY': 'WRJRy',
        'robot0_D6Joint_rotZ': 'WRJRz',
    }

    if joints == "full":
        key_order = key_order_full
    elif joints == "truncated":
        key_order = key_order_truncated
    else:
        raise ValueError(f"Invalid joints parameter: {joints}. Must be 'full' or 'truncated'.")

    qpos_list = []
    scale_list = []
    for env_data in data:
        qpos = env_data["qpos"]
        scale = env_data["scale"]

        qpos_vec = []
        for key in key_order:
            if key in key_mapping:
                qpos_vec.append(qpos[key_mapping[key]])
            else:
                qpos_key = 'robot0:' + key.split('_')[1]
                qpos_vec.append(qpos[qpos_key])

        qpos_list.append(qpos_vec)
        scale_list.append(scale)

    qpos_tensor = torch.tensor(qpos_list, dtype=torch.float32)

    scale_single_obj(
        start_dir=os.path.join(mesh_dir, obj_code),
        output_dir=os.path.join(output_dir, obj_code, "usd"),
        scale=scale_list,
        force_conversion=force_conversion
    )

    print(f"[INFO] obtained qpos data shape: {qpos_tensor.shape}")
    print(f"[INFO] obtained scale data shape: {len(scale_list)}")
    if save:
        qpos_save_path = os.path.join(output_dir, obj_code, "qpos.pt")
        torch.save(qpos_tensor, qpos_save_path)
        scale_save_path = os.path.join(output_dir, obj_code, "scale.npy")
        np.save(scale_save_path, np.array(scale_list))

    return qpos_list, scale_list

def main():
    parser = argparse.ArgumentParser(description="Extract grasp position data to tensors")
    parser.add_argument("--ws_dir", type=str, default="D:\\Internship\\2025_Spring", help="Workspace directory")
    parser.add_argument("--joints", type=str, default="full", choices=["full", "truncated"],
                        help="Specify joint set to use: 'full' (28 joints) or 'truncated' (24 joints). Default: full")
    parser.add_argument("--force_conversion", action="store_true",
                        help="Force conversion of obj to usd even if the usd file already exists.")
    parser.add_argument("--all", action="store_true",
                        help="Extract all demos in the dexgraspnet-data directory.")
    args = parser.parse_args()

    ws_dir = args.ws_dir
    demo_dir = os.path.join(ws_dir, "dexgraspnet-data")
    obj_code = "core-bottle-1a7ba1f4c892e2da30711cdbdbc73924"
    mesh_dir = os.path.join(ws_dir, "meshdata")
    output_dir = os.path.join(ws_dir, "Data", "dexgraspnet")

    if not args.all:
        extrace_demo(demo_dir, obj_code, mesh_dir, output_dir, joints=args.joints, force_conversion=args.force_conversion)
    else:
        for obj_code in os.listdir(demo_dir):
            if not obj_code.endswith(".npy"):
                continue
            obj_code = obj_code[:-4]
            extrace_demo(demo_dir, obj_code, mesh_dir, output_dir, joints=args.joints, force_conversion=args.force_conversion)

if __name__ == "__main__":
    main()