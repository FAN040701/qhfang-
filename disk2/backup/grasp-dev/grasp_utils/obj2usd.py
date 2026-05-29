import os, argparse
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
        make_instanceable=False,
        force_usd_conversion=True,
        mass_props=sim_utils.MassPropertiesCfg(density=500.0),
        collision_props=sim_utils.CollisionPropertiesCfg(
            collision_enabled=True,
            contact_offset=0.001,
        ),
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

def scale_single_obj(start_dir: str, output_dir: str, scale: list[float], force_conversion: bool = False):
    """ scales a single object to multiple usd files with scales in the list """

    if not os.path.exists(start_dir):
        raise FileNotFoundError(f"Source path {start_dir} does not exist")
    
    os.makedirs(output_dir, exist_ok=True)
    for s in scale:
        usd_file_name = f"scaled-{s}.usd"
        if os.path.exists(os.path.join(output_dir, usd_file_name)) and not force_conversion:
            print(f"[INFO] USD file {usd_file_name} already exists in {output_dir}. Skipping conversion.")
            continue
        
        obj_path = os.path.join(start_dir, "coacd", "decomposed.obj")
        convert_obj_to_usd(obj_path, output_dir, usd_file_name, scale=s * 0.92)
    
if __name__ == "__main__":
    # src_path = "D:\\Internship\\2025_Spring\\Data\\dexgraspnet"
    parser = argparse.ArgumentParser(description="Convert OBJ to USD format")
    parser.add_argument("--src_path", type=str, required=False, default="D:\\Internship\\2025_Spring\\meshdata",
                        help="Source path of the object directory")
    parser.add_argument("--target_path", type=str, required=False, default="D:\\Internship\\2025_Spring\\grasp-dev\\objects",
                        help="Target path to save the USD files")
    parser.add_argument("--obj_code", type=str, required=False, default="core-bottle-1a7ba1f4c892e2da30711cdbdbc73924",
                        help="Object code for the specific object to convert")
    parser.add_argument("--all", action="store_true", help="convert all objects")
    args = parser.parse_args()

    src_path = args.src_path
    object_code = args.obj_code

    # obj_path = os.path.join(src_path, object_code, "merged.obj")
    obj_path = os.path.join(src_path, object_code, "coacd", "decomposed.obj")

    target_path = os.path.join(args.target_path, object_code)

    convert_obj_to_usd(obj_path, target_path, scale=0.055)
    simulation_app.close()
    print(f"Converted {obj_path} to USD format.")