import numpy as np
import os

if __name__ == "__main__":
    dataset_path = "D:\\Internship\\2025_Spring\\dexgraspnet"
    mesh_path = os.path.join(dataset_path, "core-bottle-1a7ba1f4c892e2da30711cdbdbc73924.npy")

    data = np.load(mesh_path, allow_pickle=True)

    print("Shape:", data.shape)
    print("Data dtype:", data.dtype)
    print("Sample data: ", data[:3])