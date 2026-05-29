import argparse
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Portable simulation environment setup.")
parser.add_argument("--num_envs", type=int, default=1, help="Number of environments to spawn.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import os, sys
import torch
import isaaclab.sim as sim_utils
import isaaclab.utils.math as math_utils
from isaaclab.assets import RigidObjectCfg, ArticulationCfg, AssetBaseCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sim import SimulationContext
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from robot_cfg import ShadowHandCfg
from utils.math_utils import global_to_local_euler, interpolate_grasp_trajectory_tensor

from grasp_scene_cfg import GraspSceneCfg

def run_simulator(sim: sim_utils.SimulationContext, scene: InteractiveSceneCfg):
    num_envs = scene.num_envs
    env_indices = torch.arange(num_envs, dtype=torch.int32, device="cuda")

    hand = scene["hand"]
    num_hand_dofs = hand.num_joints
    hand_dof_targets = torch.zeros(
        (num_envs, num_hand_dofs), dtype=torch.float, device="cuda"
    )
    actuated_dof_indices = list()
    for joint_name in ShadowHandCfg.actuated_joint_names_full:
        actuated_dof_indices.append(hand.joint_names.index(joint_name))
    actuated_dof_indices.sort()
    d6_indices, hand_indices = actuated_dof_indices[:6], actuated_dof_indices[6:]

    object = scene["object"]

    scene.articulations["robot"] = hand
    scene.rigid_objects["object"] = object

    object_folder = "D:\\Internship\\2025_Spring\\Data\\dexgraspnet\\core-bottle-1a7ba1f4c892e2da30711cdbdbc73924"
    dataset = read_demo(os.path.join(object_folder, 'qpos.pt'), first_only=False) # [num_demos, num_joints]
    dataset = dataset[env_indices]  # [num_envs, num_joints]
    target_t = dataset[:, :3]
    target_r_euler_xyz = dataset[:, 3:6]

    sim_dt = sim.get_physics_dt()
    count = 0
    while simulation_app.is_running():
        if count % 750 == 0:
            """ Reset """
            trajectory_step = 0
            count = 0
            root_state = hand.data.default_root_state.clone()
            zero_t = torch.zeros_like(root_state[:, :3], dtype=torch.float, device="cuda")
            zero_r = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float, device="cuda").unsqueeze(0).expand(num_envs, -1)
            zero_state = torch.cat((zero_t, zero_r, root_state[:, 7:]), dim=1)
            print(f"[DEBUG]: Default root state: {root_state}")
            root_state[:, :3] += scene.env_origins
            """ Note: very strange bug here: 在本环境中, 如果直接写入root_state, 反而会再应用一遍
            定义在SHADOW_HAND_ALL_ACTUATED中的init_state变换(手的初始位置不在原点). 解决方案: 不要
            使用write_root_pose_to_sim. 可能原因: 和fix_root_link有关? 不能确定 :( """
            # hand.write_root_pose_to_sim(zero_state[:, :7])
            hand.write_root_velocity_to_sim(zero_state[:, 7:])

            joint_pos, joint_vel = hand.data.default_joint_pos.clone(), hand.data.default_joint_vel.clone()
            print(f"[DEBUG]: Default joint positions: {joint_pos}")
            hand.write_joint_state_to_sim(joint_pos, joint_vel)

            scene.reset()
            print("[INFO]: Reset robot state...")

            """ sample initial guess """
            root_t, root_r = sample_initial_guess(target_t, target_r_euler_xyz, num_envs)
            initial_qpos = torch.zeros_like(joint_pos, dtype=torch.float, device="cuda")
            initial_qpos[:, :3], initial_qpos[:, 3:6] = root_t, root_r
            # TODO: 将手在sim中设置为initial_qpos
            interpolated_qpos = interpolate_grasp_trajectory_tensor(initial_qpos, dataset, num_intermediate_pts=50) # [num_envs, num_intermediate_pts+2, num_joints]
            print(f"[INFO]: Generated trajectory with {interpolated_qpos.shape[1]} points for each environment.")
            initial_qpos[:, 3:6] = global_to_local_euler(initial_qpos[:, 3:6])
            hand.write_joint_state_to_sim(initial_qpos, joint_vel)

        """ Apply action """
        if interpolated_qpos is not None and trajectory_step < interpolated_qpos.shape[1]:
            current_qpos = interpolated_qpos[:, trajectory_step, :]

            hand_dof_targets[:, :3] = current_qpos[:, :3]
            hand_dof_targets[:, 3:6] = global_to_local_euler(current_qpos[:, 3:6])
            hand_dof_targets[:, hand_indices] = current_qpos[:, 6:]

            hand.set_joint_position_target(hand_dof_targets, joint_ids=actuated_dof_indices)

            trajectory_step += 1 

        # standard procedure
        scene.write_data_to_sim()
        sim.step()
        count += 1
        scene.update(sim_dt)

def read_demo(demo_path: str, first_only: bool = True, device: str = "cuda"):
    with open(demo_path, 'rb') as f:
        dataset = torch.load(f, weights_only=False).to(device=device)
        if not isinstance(dataset, torch.Tensor):
            raise TypeError(f"Expected dataset to be a tensor, got {type(dataset)}")
        if dataset.ndim != 2:
            raise ValueError(f"Expected dataset to be 2D, got {dataset.ndim}D with dimension: {dataset.shape}")
    if first_only:
        return dataset[0]
    return dataset

def sample_initial_guess(target_t: torch.Tensor, target_r_euler_xyz: torch.Tensor, num_envs: int, radius: float = 1.0, max_perturb_deg: float = 5.0):
    """
    Samples initial guesses for the hand's root pose for each environment.

    Args:
        target_t (torch.Tensor): Tensor of shape [num_demos, 3] with hand positions.
        target_r_euler (torch.Tensor): Tensor of shape [num_demos, 3] with Euler angles (roll, pitch, yaw).
        num_envs (int): Number of environments.
        radius (float): Desired distance from the origin for the new position.

    Returns:
        tuple: (translations, rotations), where translations is a [num_envs, 3] tensor and rotations is a [num_envs, 3] tensor of XYZ Euler angles.
    """
    num_demos = target_t.shape[0]
    # Map demos to environments (cycle through demos if num_demos < num_envs)
    indices = torch.arange(num_envs) % num_demos
    p = target_t[indices]  # [num_envs, 3]
    euler = target_r_euler_xyz[indices]  # [num_envs, 3]
    roll, pitch, yaw = euler[:, 0], euler[:, 1], euler[:, 2]

    # Compute palm directions for all environments
    default_palm_dir_expanded = torch.tensor(defalt_palm_dir:=[0.0, -1.0, 0.0], dtype=torch.float, device='cuda').unsqueeze(0).expand(num_envs, -1)
    palm_directions = rotate_palm_from_euler(roll, pitch, yaw, default_palm_dir_expanded)  # [num_envs, 3]

    # Initialize output tensors
    translations = torch.zeros_like(p)
    
    for i in range(num_envs):
        # Solve for t for each environment
        p_i = p[i]
        d_i = palm_directions[i]
        p_dot_d = torch.dot(p_i, d_i)
        p_norm_sq = torch.sum(p_i**2)
        discriminant = p_dot_d**2 - (p_norm_sq - radius**2)

        if discriminant < 0:
            raise ValueError(f"No real solution exists for environment {i} with position {p_i} and direction {d_i}.")

        # Quadratic formula: t = (p · d) ± sqrt((p · d)^2 - (||p||^2 - radius^2))
        t1 = p_dot_d + torch.sqrt(discriminant)
        t2 = p_dot_d - torch.sqrt(discriminant)

        # Select the smallest positive t
        if t1 > 0 and t2 > 0:
            t = min(t1, t2)
        elif t1 > 0:
            t = t1
        elif t2 > 0:
            t = t2
        else:
            raise ValueError(f"No positive solution for t in environment {i}.")

        # Compute new position
        translations[i] = p_i - t * d_i

    max_perturb_rad = torch.deg2rad(torch.tensor(max_perturb_deg))
    perturb_euler = (torch.rand((num_envs, 3), device=euler.device) * 2 - 1) * max_perturb_rad
    euler = euler + perturb_euler

    return translations, euler

def rotate_palm_from_euler(roll: torch.Tensor, pitch: torch.Tensor, yaw: torch.Tensor,
                default_palm_dir: torch.Tensor = torch.tensor([[0.0, 1.0, 0.0]], dtype=torch.float32, device='cuda')) -> torch.Tensor:
    """
    Rotate the palm direction to align with the default palm direction.
    """
    quat = math_utils.quat_from_euler_xyz(roll, pitch, yaw)
    palm_directions = math_utils.quat_rotate(quat, default_palm_dir)
    palm_directions = math_utils.normalize(palm_directions)
    return palm_directions

def main():
    sim_cfg = sim_utils.SimulationCfg(device=args_cli.device)
    sim = SimulationContext(sim_cfg)

    sim.set_camera_view([2.5, 0.0, 4.0], [0.0, 0.0, 2.0])

    scene_cfg = GraspSceneCfg(num_envs=args_cli.num_envs, env_spacing=2.5, replicate_physics=False)
    scene = InteractiveScene(scene_cfg)
    sim.reset()

    print("[INFO]: Setup complete...")
    run_simulator(sim, scene)

if __name__ == "__main__":
    main()
    simulation_app.close()
