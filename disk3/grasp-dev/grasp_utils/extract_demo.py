import torch
import numpy as np
import os, sys
import argparse
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from grasp_utils.obj2usd import scale_single_obj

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

def extrace_demo(demo_file: str, 
                 obj_code: str, 
                 mesh_dir: str, 
                 output_dir: str, 
                 joints: str = "full", 
                 force_conversion: bool = False, 
                 save: bool = True):
    """ Extract grasp pos data to tensors """
    demo_path = os.path.join(demo_file, obj_code + ".npy")
    if not os.path.exists(demo_path):
        print(f"[ERROR] Demo file {demo_path} does not exist.")
        return
    data = np.load(demo_path, allow_pickle=True)
    scale = [data[i]["scale"] for i in range(len(data))]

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
    for scale in scale_list:
        print(f"[INFO] scale: {scale}")
    if save:
        qpos_save_path = os.path.join(output_dir, obj_code, "qpos.pt")
        torch.save(qpos_tensor, qpos_save_path)
        scale_save_path = os.path.join(output_dir, obj_code, "scale.npy")
        np.save(scale_save_path, np.array(scale_list))

    return qpos_list, scale_list

def extract_demo2(demo_dir: str, 
                 obj_code: str, 
                 joints: str = "full"):
    """ 
    extract demo data to tensors in runtime
    return:
        qpos_tensor: torch.Tensor, shape (N, 28) or (N, 24)
        scale_tensor: torch.Tensor, shape (N,) 
    """
    demo_path = os.path.join(demo_dir, obj_code + ".npy")
    if not os.path.exists(demo_path):
        print(f"[ERROR] Demo file {demo_path} does not exist.")
        return
    data = np.load(demo_path, allow_pickle=True)
    scale = [data[i]["scale"] for i in range(len(data))]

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

    qpos_tensor = torch.tensor(qpos_list, dtype=torch.float64)
    scale_tensor = torch.tensor(scale_list, dtype=torch.float64)
    assert scale_tensor.ndim == 1 and scale_tensor.shape[0] == qpos_tensor.shape[0], \
        f"Scale tensor shape {scale_tensor.shape} does not match qpos tensor shape {qpos_tensor.shape}"
    print(f"[INFO] obtained qpos data shape: {qpos_tensor.shape}")
    print(f"[INFO] obtained scale data shape: {len(scale_list)}")
    
    return qpos_tensor, scale_tensor

def main():
    parser = argparse.ArgumentParser(description="Extract grasp position data to tensors")
    parser.add_argument("--demo_dir", type=str, default="dexgraspnet-data",
                        help="Directory containing the dexgraspnet demo .npy files.")
    parser.add_argument("--joints", type=str, default="full", choices=["full", "truncated"],
                        help="Specify joint set to use: 'full' (28 joints) or 'truncated' (24 joints). Default: full")
    parser.add_argument("--force_conversion", action="store_true",
                        help="Force conversion of obj to usd even if the usd file already exists.")
    parser.add_argument("--all", action="store_true",
                        help="Extract all demos in the dexgraspnet-data directory.")
    parser.add_argument("--obj_code", type=str, default="core-bottle-1a7ba1f4c892e2da30711cdbdbc73924",
                        help="Object code to extract if not using --all.")
    args = parser.parse_args()
    
    ws_dir = "D:\\Internship\\2025_Spring"
    demo_dir = os.path.join(ws_dir, args.demo_dir)
    obj_code = args.obj_code
    mesh_dir = os.path.join(ws_dir, "meshdata")
    output_dir = os.path.join(ws_dir, "Data", "dexgraspnet")

    if not args.all:
        # extrace_demo(demo_dir, obj_code, mesh_dir, output_dir, joints=args.joints, force_conversion=args.force_conversion)
        extract_demo2(demo_dir, obj_code, joints=args.joints)
    else:
        for obj_code in os.listdir(demo_dir):
            if not obj_code.endswith(".npy"):
                continue
            obj_code = obj_code[:-4]
            extrace_demo(demo_dir, obj_code, mesh_dir, output_dir, joints=args.joints, force_conversion=args.force_conversion)

if __name__ == "__main__":
    main()