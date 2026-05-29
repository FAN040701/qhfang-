import os
import numpy as np

from isaacsim.core.api.sensors import RigidContactView
import isaaclab.envs.mdp as mdp
import isaaclab.sim as sim_utils
from isaaclab.actuators.actuator_cfg import ImplicitActuatorCfg
from isaaclab.assets import (
    Articulation,
    ArticulationCfg,
    RigidObject,
    RigidObjectCfg,
    RigidObjectCollectionCfg,
)
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.markers import VisualizationMarkersCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import PhysxCfg, SimulationCfg
from isaaclab.sim.spawners.materials.physics_materials_cfg import RigidBodyMaterialCfg
from isaaclab.markers import VisualizationMarkersCfg
from isaaclab.utils import configclass
from .robot_cfg import ShadowHandCfg, ShadowHandWRCfg
from utils.math_utils import global_to_local_euler

# path
ws_path = "D:\\Internship\\2025_Spring\\Data"
dataset_path = os.path.join(ws_path, "dexgraspnet")
object_code = "core-bottle-1a7ba1f4c892e2da30711cdbdbc73924"
object_folder = os.path.join(dataset_path, object_code)
scale_path = os.path.join(object_folder, "scale.npy")

scale_list = np.load(scale_path)

assets_cfg = [
    sim_utils.UsdFileCfg(
        # usd_path="D:\\Internship\\2025_Spring\\grasp-dev\\objects\\core-bottle-1a7ba1f4c892e2da30711cdbdbc73924\\from_obj.usd",
        usd_path=os.path.join(object_folder, "usd", f"scaled-{s}.usd"),
    ) for s in scale_list
]

@configclass
class EventCfg:
    robot_physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="reset",
        min_step_count_between_reset=720,
        params={
            "asset_cfg": SceneEntityCfg("RightRobot"), # func的对象
            "static_friction_range": (70, 130), # 静摩擦系数
            "dynamic_friction_range": (100, 100),
            # "restitution_range": (1.0, 1.0),     # 完全弹性碰撞
            "num_buckets": 250,                  # 离散化
        }
    )

@configclass
class MultiObjectSceneCfg(InteractiveSceneCfg):
    """Configuration for a multi-object scene."""

    # TODO: import dexgraspnet dataset
    object: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/object",
        spawn=sim_utils.MultiAssetSpawnerCfg(
            assets_cfg=assets_cfg,
            random_choice=False,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                kinematic_enabled=True,
                disable_gravity=True,
                enable_gyroscopic_forces=False,
                solver_position_iteration_count=8,
                solver_velocity_iteration_count=0,
                sleep_threshold=0.005,
                stabilization_threshold=0.0025,
                max_depenetration_velocity=1000.0,
                rigid_body_enabled=True,
            ),
            collision_props=sim_utils.CollisionPropertiesCfg(
                contact_offset=0.0001,
            ),
            mass_props=sim_utils.MassPropertiesCfg(density=500.0),
            activate_contact_sensors=True,
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.0),
            rot=(1.0, 0.0, 0.0, 0.0),
        ),
    )

    # articulation
    robot: ArticulationCfg = ShadowHandCfg.SHADOW_HAND_ALL_ACTUATED_CFG

@configclass
class ShadowHandGraspWristFreeEnvCfg(DirectRLEnvCfg):
    # path
    demo_path = os.path.join(object_folder, "qpos.pt")
    valid_demo_path = os.path.join(object_folder, "valid_demo.txt")
    sample_path = os.path.join(object_folder, "sample.npy")
    object_sdf_matrix_path = os.path.join(object_folder, "sdf.npz")
    lpi_path = os.path.join(object_folder, "lpi_local.pt")

    lpi_scale = 3.0
    
    num_envs = 1
    use_default_hand = False
    # env - notice that the variable names should not be changed
    decimation = 2
    episode_length_s = 15
    action_space = 24 if use_default_hand else 28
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

    actuated_joint_names = ShadowHandCfg.actuated_joint_names_full
    fingertip_body_names = ShadowHandCfg.fingertip_body_names
    fingerbase_joint_names = ShadowHandCfg.fingerbase_joint_names
    contact_body_names = ShadowHandCfg.contact_body_names

    # contact_view_cfg = []
    # for i in range(num_envs):
    #     filter_paths = []
    #     for body_name in contact_body_names:
    #         filter_paths.append(f"/World/envs/env_{i}/RightRobot/{body_name}")

    #     view_cfg = {
    #         "name": f"contact_view_env_{i}",
    #         "prim_paths_expr": [f"/World/envs/env_{i}/object"],
    #         "filter_paths_expr": filter_paths,
    #         "prepare_contact_sensors": True,
    #         "max_contact_count": 150,
    #     }
    #     contact_view_cfg.append(view_cfg)
    contact_view_cfg: dict = {
        "name": "RigidContactView",
        "prim_paths_expr": ["/World/envs/env_.*/object"],
        "filter_paths_expr": [f"/World/envs/env_.*/RightRobot/{body_name}" for body_name in contact_body_names],
        "prepare_contact_sensors": True,
        "max_contact_count": 40 * num_envs,
    }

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
    act_moving_average = 0.9
    Q1_success_threshold = 0.005
    # reward-related scales
    omega_s = 150.0  # 抓取成功权重
    omega_q = 1000.0  # 抓取质量权重
    r_f = -3.0  # 中间步骤惩罚
    delta_d = 0.005  # 接触距离阈值（0.5厘米，单位为米）
    delta_m = 1  # 最小接触点数
    delta_n = 3  # 最大碰撞(穿透)点数
    eta = 40.0  # 接触奖励上限
