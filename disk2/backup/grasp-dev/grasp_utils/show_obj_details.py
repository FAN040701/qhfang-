import trimesh
import sys
import os

def check_obj(mesh_path):
    if not os.path.exists(mesh_path):
        print(f"[ERROR] Mesh file {mesh_path} does not exist.")
        return False
    try:
        # 加载网格
        mesh = trimesh.load(mesh_path, force='mesh')
        
        # 检查是否水密
        is_watertight = mesh.is_watertight
        has_volume = mesh.volume > 0
        is_manifold = not mesh.is_empty and mesh.is_winding_consistent
        
        # 输出诊断信息
        print(f"\n网格文件：{mesh_path}")
        print(f"是否水密：{'是' if is_watertight else '否'}")
        print(f"是否有正体积：{'是' if has_volume else '否'}")
        print(f"是否流形：{'是' if is_manifold else '否'}")
        
        # 额外检查：边界边数量
        if not is_watertight:
            boundary_edges = mesh.edges[trimesh.grouping.group_rows(mesh.edges_sorted, require_count=1)]
            print(f"检测到 {len(boundary_edges)} 条边界边，可能存在孔洞")
        
        # 综合判断
        if is_watertight and has_volume and is_manifold:
            print("结论：网格是水密的，适合用于物理仿真或3D打印")
        else:
            print("结论：网格不是水密的，可能存在孔洞、非流形边或拓扑错误")
            mesh.fill_holes()
            if mesh.is_watertight:
                print("经过修复后，网格现在是水密的")
            else:
                print("修复后网格仍然不是水密的")
        
        if mesh.is_winding_consistent:
            print("网格法线方向一致")
        else:
            print("网格法线方向不一致，可能需要重新计算法线")
    
    except Exception as e:
        print(f"处理网格时出错：{e}")
        return False
    
    return True
    
def main():
    data_path = "D:\\Internship\\2025_Spring\\meshdata"
    obj_name = "core-bottle-1a7ba1f4c892e2da30711cdbdbc73924"
    mesh_path = os.path.join(data_path, obj_name, "coacd", "decomposed.obj")

    check_obj(mesh_path)

if __name__ == "__main__":
    main()