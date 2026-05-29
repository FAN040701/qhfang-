from __future__ import annotations

"""Launch Isaac Sim Simulator first."""


import argparse

from isaaclab.app import AppLauncher

# add argparse arguments
parser = argparse.ArgumentParser(description="Demo on spawning different objects in multiple environments.")
parser.add_argument("--num_envs", type=int, default=512, help="Number of environments to spawn.")
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli = parser.parse_args()

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import os
import numpy as np

from isaacsim.core.api.sensors import RigidContactView
import isaaclab.envs.mdp as mdp
import isaaclab.sim as sim_utils
from isaaclab.actuators.actuator_cfg import ImplicitActuatorCfg
from isaaclab.assets import (
    Articulation,
    ArticulationCfg,
    AssetBaseCfg,
    RigidObject,
    RigidObjectCfg,
    RigidObjectCollection,
    RigidObjectCollectionCfg,
)
from isaaclab.envs import DirectRLEnvCfg, DirectMARLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.markers import VisualizationMarkersCfg
from isaaclab.scene import InteractiveSceneCfg, InteractiveScene
from isaaclab.sim import PhysxCfg, SimulationCfg, SimulationContext
from isaaclab.sim.spawners.materials.physics_materials_cfg import RigidBodyMaterialCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.markers import VisualizationMarkersCfg
from isaaclab.utils import configclass
from .robot_cfg import (
    SHADOW_HAND_CFG, 
    SHADOW_HAND_ALL_ACTUATED_CFG, 
    contact_body_names, 
    actuated_joint_names, 
    actuated_joint_names_full,
    fingertip_body_names
)
from utils.math_utils import global_to_local_euler

# path
dataset_path = "D:\\Internship\\2025_Spring\\Data\\dexgraspnet"
object_code = "core-bottle-1a7ba1f4c892e2da30711cdbdbc73924"
object_folder = os.path.join(dataset_path, object_code)
demo_path = os.path.join(object_folder, "qpos.pt")
scale_path = os.path.join(object_folder, "scale.npy")

scale_list = np.load(scale_path)

assets_cfg = [
    sim_utils.UsdFileCfg(
        # usd_path="D:\\Internship\\2025_Spring\\grasp-dev\\objects\\core-bottle-1a7ba1f4c892e2da30711cdbdbc73924\\from_obj.usd",
        usd_path=os.path.join("D:\\Internship\\2025_Spring\\Data\\dexgraspnet\\core-bottle-1a7ba1f4c892e2da30711cdbdbc73924", "usd", f"scaled-{s}.usd"),
    ) for s in scale_list
]

@configclass
class MultiObjectSceneCfg(InteractiveSceneCfg):
    """Configuration for a multi-object scene."""

    # TODO: import dexgraspnet dataset
    # object_cfg: RigidObjectCfg = RigidObjectCfg(
    #     prim_path="/World/envs/env_.*/object",
    #     spawn=sim_utils.MultiAssetSpawnerCfg(
    #         assets_cfg=assets_cfg,
    #         random_choice=False,
    #         rigid_props=sim_utils.RigidBodyPropertiesCfg(
    #             kinematic_enabled=False,
    #             disable_gravity=True,
    #             enable_gyroscopic_forces=False,
    #             solver_position_iteration_count=8,
    #             solver_velocity_iteration_count=0,
    #             sleep_threshold=0.005,
    #             stabilization_threshold=0.0025,
    #             max_depenetration_velocity=1000.0,
    #             rigid_body_enabled=True,
    #         ),
    #         collision_props=sim_utils.CollisionPropertiesCfg(),
    #         mass_props=sim_utils.MassPropertiesCfg(density=500.0),
    #         activate_contact_sensors=True,
    #     ),
    #     init_state=RigidObjectCfg.InitialStateCfg(
    #         pos=(0.0, 0.0, 0.0),
    #         rot=(1.0, 0.0, 0.0, 0.0),
    #     ),
    # )
    object: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/object",
        spawn=sim_utils.MultiAssetSpawnerCfg(
            assets_cfg=[
                sim_utils.ConeCfg(
                    radius=0.3,
                    height=0.6,
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 1.0, 0.0), metallic=0.2),
                ),
                sim_utils.CuboidCfg(
                    size=(0.3, 0.3, 0.3),
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.0, 0.0), metallic=0.2),
                ),
                sim_utils.SphereCfg(
                    radius=0.3,
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 0.0, 1.0), metallic=0.2),
                ),
            ],
            random_choice=False,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=True,
                solver_position_iteration_count=4, solver_velocity_iteration_count=0
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=1.0),
            collision_props=sim_utils.CollisionPropertiesCfg(),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 2.0)),
    )

    # articulation
    robot: ArticulationCfg = SHADOW_HAND_ALL_ACTUATED_CFG

@configclass
class ShadowHandGraspWristFreeEnvCfg(DirectRLEnvCfg):
    # path
    sample_path = os.path.join(object_folder, "sample.npy")
    object_sdf_matrix_path = os.path.join(object_folder, "sdf.npz")
    lpi_path = os.path.join(object_folder, "lpi_local.pt")

    np.set_printoptions(precision=25, suppress=True)
    print(scale_list[0:5])
    
    num_envs = 3
    # env - notice that the variable names should not be changed
    decimation = 2
    episode_length_s = 7.5
    action_space = 24
    observation_space = 247
    state_space = 0
    obs_type = "full"

    # simulation
    sim: SimulationCfg = SimulationCfg(
        dt=1 / 120,
        render_interval=decimation,
        physics_material=RigidBodyMaterialCfg(
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        physx=PhysxCfg(
            bounce_threshold_velocity=0.2,
        ),
        gravity=(0.0, 0.0, 0.0),
    )

    actuated_joint_names = actuated_joint_names_full
    fingertip_body_names = fingertip_body_names
    contact_body_names = contact_body_names

    contact_views_cfg = []
    for i in range(num_envs):
        filter_paths = []
        for body_name in contact_body_names:
            filter_paths.append(f"/World/envs/env_{i}/RightRobot/{body_name}")

        view_cfg = {
            "name": f"contact_view_env_{i}",
            "prim_paths_expr": [f"/World/envs/env_{i}/object"],
            "filter_paths_expr": filter_paths,
            "prepare_contact_sensors": True,
            "max_contact_count": 150,
        }
        contact_views_cfg.append(view_cfg)

    scene: InteractiveSceneCfg = MultiObjectSceneCfg(num_envs=num_envs, env_spacing=2.5, replicate_physics=False)

    markers_cfg: VisualizationMarkersCfg = VisualizationMarkersCfg(
        prim_path="/World/Visuals/axesMarkers",
        markers={
            "origin": sim_utils.SphereCfg(
                radius=0.015,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 1.0, 1.0)),
            ),
            "axis_x": sim_utils.CylinderCfg(
                radius=0.005,
                height=0.5,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.0, 0.0)),
            ),
            # Y轴标记 (绿色圆柱体)
            "axis_y": sim_utils.CylinderCfg(
                radius=0.005,
                height=0.5,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 1.0, 0.0)),
            ),
            # Z轴标记 (蓝色圆柱体)
            "axis_z": sim_utils.CylinderCfg(
                radius=0.005,
                height=0.5,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 0.0, 1.0)),
            )
        }
    )

    # scales and constants
    fall_dist = 0.24
    vel_obs_scale = 0.2
    act_moving_average = 1.0
    # reward-related scales
    omega_s = 150.0  # 抓取成功权重
    omega_q = 1000.0  # 抓取质量权重
    r_f = -3.0  # 中间步骤惩罚
    delta_d = 0.005  # 接触距离阈值（0.5厘米，单位为米）
    delta_m = 3  # 最小接触点数
    delta_n = 3  # 最大碰撞点数
    eta = 40.0  # 接触奖励上限

def run_simulator(sim: SimulationContext, scene: InteractiveScene):
    rigid_object: RigidObject = scene["object"]
    robot: Articulation = scene["robot"]
    sim_dt = sim.get_physics_dt()
    count = 0
    while simulation_app.is_running():
        if count % 250 == 0:
            """ reset """
            count = 0
