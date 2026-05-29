import os
import numpy as np
import glob
import shutil
import argparse

def merge_obj_files(mesh_path, target_path):
    input_files = glob.glob(os.path.join(mesh_path, "coacd*.obj"))
    if len(input_files) == 0:
        print(f"没有找到 OBJ 文件在 {mesh_path} 中")
        return

    vertices = []
    faces = []
    vertex_offset = 0

    for file in input_files:
        with open(file, 'r') as f:
            for line in f:
                if line.startswith('v '):
                    vertices.append(line)
                elif line.startswith('f '):
                    # 调整面的顶点索引
                    face_data = line.split()[1:]
                    adjusted_face = [
                        f"{int(idx.split('/')[0]) + vertex_offset}"
                        + ('/' + '/'.join(idx.split('/')[1:]) if '/' in idx else '')
                        for idx in face_data
                    ]
                    faces.append('f ' + ' '.join(adjusted_face) + '\n')
            vertex_offset = len(vertices)

    dst_file = os.path.join(target_path, "merged.obj")
    if os.path.exists(dst_file):
        os.remove(dst_file)
    with open(dst_file, 'w') as f:
        f.writelines(vertices)
        f.writelines(faces)

def move_obj(src_path, dst_path):
    mesh = os.path.join(src_path, "decomposed.obj")
    if not os.path.exists(mesh):
        print(f"[ERROR]: 没有找到 OBJ 文件在 {src_path} 中")
        return
    
    dst_mesh = os.path.join(dst_path, "decomposed.obj")
    if os.path.exists(dst_mesh):
        os.remove(dst_mesh)
    
    shutil.copy(mesh, dst_mesh)

def main(source_path, target_path):
    if not os.path.exists(source_path):
        print(f"源路径 {source_path} 不存在")
        return
    
    if not os.path.exists(target_path):
        os.makedirs(target_path)
    else:
        print(f"Saving to existing path: {target_path}")
    
    cnt = 0
    error_cnt = 0
    for subfolder in os.listdir(source_path):
        subfolder_path = os.path.join(source_path, subfolder)
        mesh_path = os.path.join(subfolder_path, "coacd")
        
        if os.path.isdir(mesh_path):
            new_folder_path = os.path.join(target_path, subfolder)
            os.makedirs(new_folder_path, exist_ok=True)
            
            try:
                # merge_obj_files(mesh_path, new_folder_path)
                move_obj(mesh_path, new_folder_path)
            except Exception as e:
                error_cnt += 1
                print(f"处理 {subfolder} 时出错: {e}")
        
            cnt += 1
    
    print(f"Processed {cnt} objects. Errors: {error_cnt}")

if __name__ == "__main__":
    source_path = "/media/disk4/wenzhuang/meshdata"
    target_path = "/media/disk4/wenzhuang/Data/dexgraspnet"
    
    main(source_path, target_path)

    print("Done.")
