""" compute SDF of vertices on a grid that encloses the object """
import os
import igl
import numpy as np
import open3d as o3d  # 用于保存mesh
import argparse

def compute_sdf(src_path, filename, grid_size=64, padding_scale=0.0, save_sdf=False, iso_value=0, save_obj=False):
    file_path = os.path.join(src_path, filename)
    V, F = igl.read_triangle_mesh(file_path)

    # 创建一个包围盒内的体素 grid
    bb_min = V.min(axis=0) # bbox 的左下角
    bb_max = V.max(axis=0) # bbox 的右上角
    obj_size_raw = np.max(bb_max - bb_min)
    padding = padding_scale * obj_size_raw
    bb_min -= padding
    bb_max += padding

    # 构建体素网格点
    x = np.linspace(bb_min[0], bb_max[0], grid_size)
    y = np.linspace(bb_min[1], bb_max[1], grid_size)
    z = np.linspace(bb_min[2], bb_max[2], grid_size)
    X, Y, Z = np.meshgrid(x, y, z, indexing='ij')
    grid_points = np.stack([X, Y, Z], axis=-1).reshape(-1, 3)

    """ compute sdf """
    sdf = igl.signed_distance(grid_points, V, F)[0]
    # 将 SDF reshape 成三维体积
    sdf_volume = sdf.reshape((grid_size, grid_size, grid_size))

    if save_sdf:
        sdf_file = os.path.join(src_path, "sdf.npz")
        if os.path.exists(sdf_file):
            os.remove(sdf_file)
            
        np.savez(
            sdf_file,
            sdf_volume=sdf_volume,
            bb_min=bb_min,
            bb_max=bb_max,
            grid_size=grid_size,
            padding_scale=padding_scale,
        )
        print(f"保存 SDF 数据到 {sdf_file}")

    if save_obj:
        # marching cubes 提取等值面
        nx, ny, nz = grid_size, grid_size, grid_size
        verts, faces = igl.marching_cubes(sdf, grid_points, nx, ny, nz, iso_value)

        mesh = o3d.geometry.TriangleMesh()
        mesh.vertices = o3d.utility.Vector3dVector(verts)
        mesh.triangles = o3d.utility.Vector3iVector(faces)
        mesh.compute_vertex_normals()

        target_file = os.path.join(src_path, "merged.obj")
        if os.path.exists(target_file):
            os.remove(target_file)

        # mesh.triangle_normals = o3d.utility.Vector3dVector()  # 清空三角面法线
        o3d.io.write_triangle_mesh(target_file, mesh)
        print(f"保存 OBJ 文件到 {target_file}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--src_path', type=str, required=True)
    parser.add_argument('--grid_size', type=int, default=64, help='the resolution of the grid used to compute the SDF')
    parser.add_argument('--padding_scale', type=float, default=1.0, help='a fixed value used to pad the bounding box, allowing the query points to be farther away from the object')
    args = parser.parse_args()

    src_path = args.src_path
    if not os.path.exists(src_path):
        print(f"源路径 {src_path} 不存在")
        return

    cnt, errors = 0, 0
    for subfolder in os.listdir(src_path):
        subfolder_path = os.path.join(src_path, subfolder)
        if os.path.isdir(subfolder_path):
            try:
                compute_sdf(subfolder_path, 
                            "decomposed.obj", 
                            grid_size=64,
                            padding_scale=args.padding_scale,
                            save_sdf=True, 
                            iso_value=0, 
                            save_obj=False)
                cnt += 1
            except Exception as e:
                print(f"处理 {subfolder_path} 时出错: {e}")
                errors += 1
                continue

    print(f"Processed {cnt} objects.")
    print(f"Encountered {errors} errors.")

if __name__ == "__main__":
    main()
