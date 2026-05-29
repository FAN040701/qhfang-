import os
from isaaclab.app import AppLauncher

launcher = AppLauncher(headless=True)
simulation_app = launcher.app

import isaaclab.sim as sim_utils
from isaaclab.sim.converters import MeshConverter, MeshConverterCfg
import trimesh

def convert_obj_to_usd(obj_path: str, output_dir: str, usd_file_name: str = "from_obj.usd", scale: float = 0.2):
    if not os.path.exists(obj_path):
        raise FileNotFoundError(f"Source path {obj_path} does not exist")
    
    os.makedirs(output_dir, exist_ok=True)

    cfg = MeshConverterCfg(
        asset_path=obj_path,
        usd_dir=output_dir,
        usd_file_name=usd_file_name,
        translation=(0.0, 0.0, 0.0),
        rotation=(1.0, 0.0, 0.0, 0.0),
        make_instanceable=True,
        force_usd_conversion=True,
        mass_props=sim_utils.MassPropertiesCfg(density=1.0),
        collision_props=sim_utils.CollisionPropertiesCfg(),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            kinematic_enabled=True,
            disable_gravity=False,
            enable_gyroscopic_forces=True,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=0,
            sleep_threshold=0.005,
            stabilization_threshold=0.0025,
            max_depenetration_velocity=1000.0,
            rigid_body_enabled=True,
        ), 
        scale=(scale, scale, scale),
    )
    # convert obj to usd
    converter = MeshConverter(cfg)

    if os.path.exists(converter.usd_path):
        print(f"[INFO] USD file generated successfully: {converter.usd_path}")
    else:
        raise RuntimeError(f"[ERROR] Failed to generate USD file: {converter.usd_path}")

    # scale the original mesh
    mesh = trimesh.load(obj_path, force='mesh')
    mesh.apply_scale(scale)
    mesh.export(os.path.join(output_dir, f"scaled_{scale}.obj"))
    
if __name__ == "__main__":
    # src_path = "D:\\Internship\\2025_Spring\\Data\\dexgraspnet"
    src_path = "D:\\Internship\\2025_Spring\\meshdata"

    object_code = "core-bottle-1ae823260851f7d9ea600d1a6d9f6e07"

    # obj_path = os.path.join(src_path, object_code, "merged.obj")
    obj_path = os.path.join(src_path, object_code, "coacd", "decomposed.obj")

    target_path = os.path.join("D:\\Internship\\2025_Spring\\grasp-dev\\objects", object_code)

    convert_obj_to_usd(obj_path, target_path)
    simulation_app.close()
    print(f"Converted {obj_path} to USD format.")