import os
import numpy as np
import torch
from dataclasses import MISSING

from isaacsim.core.api.sensors import RigidContactView
import isaaclab.envs.mdp as mdp
import isaaclab.sim as sim_utils
from isaaclab.actuators.actuator_cfg import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, RigidObjectCfg
from isaaclab.envs import DirectRLEnvCfg, DirectMARLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.markers import VisualizationMarkersCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import PhysxCfg, SimulationCfg
from isaaclab.sim.spawners.materials.physics_materials_cfg import RigidBodyMaterialCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.markers import VisualizationMarkersCfg
from isaaclab.utils import configclass
from env.robot_cfg import ShadowHandCfg
from grasp_utils.math_utils import global_to_local_euler
from grasp_utils.extract_demo import extract_demo2

assets_cfg = []

@configclass
class EventCfg:
    # -- robot
    robot_physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="reset",
        min_step_count_between_reset=720,
        params={
            "asset_cfg": SceneEntityCfg("hand"), # func的对象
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
    # object: RigidObjectCfg = RigidObjectCfg(
    #     prim_path="/World/envs/env_.*/object",
    #     spawn=sim_utils.UsdFileCfg(
    #         usd_path=os.path.join(object_folder, "usd", "scaled-0.05999999542236363.usd"),
    #         rigid_props=sim_utils.RigidBodyPropertiesCfg(
    #             kinematic_enabled=True,
    #             disable_gravity=True,
    #             enable_gyroscopic_forces=False,
    #             solver_position_iteration_count=8,
    #             solver_velocity_iteration_count=0,
    #             sleep_threshold=0.005,
    #             stabilization_threshold=0.0025,
    #             max_depenetration_velocity=1000.0,
    #             rigid_body_enabled=True,
    #         ),
    #         collision_props=sim_utils.CollisionPropertiesCfg(
    #             contact_offset=0.0001,
    #         ),
    #         mass_props=sim_utils.MassPropertiesCfg(density=500.0),
    #         activate_contact_sensors=True,
    #     ),
    #     init_state=RigidObjectCfg.InitialStateCfg(
    #         pos=(0.0, 0.0, 0.0),
    #         rot=(1.0, 0.0, 0.0, 0.0),
    #     ),
    # )

    # articulation
    robot: ArticulationCfg = ShadowHandCfg.SHADOW_HAND_ALL_ACTUATED_CFG

@configclass
class ShadowHandGraspEnvCfg(DirectRLEnvCfg):
    # path
    object_folder = "D:\\Internship\\2025_Spring\\Data\\dexgraspnet\\core-bottle-1a7ba1f4c892e2da30711cdbdbc73924"
    sample_path = os.path.join(object_folder, "sample.npy")
    object_sdf_matrix_path = os.path.join(object_folder, "sdf.npz")
    lpi_path = os.path.join(object_folder, "lpi_local.pt")
    
    num_envs = 2
    # env - notice that the variable names should not be changed
    decimation = 2
    episode_length_s = 10.5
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

    # robot
    robot_cfg: ArticulationCfg = ShadowHandCfg.SHADOW_HAND_ALL_ACTUATED_CFG

    actuated_joint_names = ShadowHandCfg.actuated_joint_names
    fingertip_body_names = ShadowHandCfg.fingertip_body_names
    fingerbase_joint_names = ShadowHandCfg.fingerbase_joint_names
    hand_body_names = ShadowHandCfg.hand_body_names
    contact_body_names = ShadowHandCfg.contact_body_names

    # TODO: import dexgraspnet dataset
    object_cfg: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/object",
        spawn=sim_utils.UsdFileCfg(
            usd_path ="D:\\Internship\\2025_Spring\\grasp-dev\\objects\\core-bottle-1ae823260851f7d9ea600d1a6d9f6e07\\from_obj.usd",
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
            collision_props=sim_utils.CollisionPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(density=500.0),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(0.0, 0.0, 1.5),
            rot=(1.0, 0.0, 0.0, 0.0),
        )
    )

    contact_view_cfg: dict = {
        "name": "RigidContactView",
        "prim_paths_expr": ["/World/envs/env_*/object"],
        "filter_paths_expr": [f"/World/envs/env_.*/RightRobot/{body_name}" for body_name in contact_body_names],
        "prepare_contact_sensors": True,
        "max_contact_count": 35 * num_envs
    }

    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=num_envs, env_spacing=2.5, replicate_physics=False)

    # reset
    add_noise = False
    reset_position_noise = 0.01  # range of position at reset
    reset_dof_pos_noise = 0.2  # range of dof pos at reset
    reset_dof_vel_noise = 0.0  # range of dof vel at reset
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

@configclass
class ShadowHandGraspWristFreeEnvCfg(DirectRLEnvCfg):
    # path
    ws_path = "D:\\Internship\\2025_Spring\\Data"
    object_code = "core-bottle-1a7ba1f4c892e2da30711cdbdbc73924"
    
    local_sdf = True
    lpi_scale = 3.0
    
    num_envs: int = 3
    # env - notice that the variable names should not be changed
    decimation = 2
    episode_length_s = 10.5
    action_mode: str = "smooth"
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

    # robot
    actuated_joint_names = ShadowHandCfg.actuated_joint_names_full
    fingertip_body_names = ShadowHandCfg.fingertip_body_names
    fingerbase_joint_names = ShadowHandCfg.fingerbase_joint_names
    contact_body_names = ShadowHandCfg.contact_body_names

    """contact sensor cfg and scene cfg are moved to __post_init__"""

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
            "axis_y": sim_utils.CylinderCfg(
                radius=0.005,
                height=0.5,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 1.0, 0.0)),
            ),
            "axis_z": sim_utils.CylinderCfg(
                radius=0.005,
                height=0.5,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 0.0, 1.0)),
            )
        }
    )
    
    # reset
    reset_add_noise = False
    reset_position_noise = 0.01  # range of position at reset
    reset_dof_pos_noise = 0.2  # range of dof pos at reset
    reset_dof_vel_noise = 0.0  # range of dof vel at reset
    # scales and constants
    fall_dist = 0.24
    vel_obs_scale = 0.2
    act_moving_average = 1.0
    Q1_success_threshold = 0.005
    # reward-related scales
    omega_s = 150.0  # 抓取成功权重
    omega_q = 1000.0  # 抓取质量权重
    r_f = -3.0  # 中间步骤惩罚
    delta_d = 0.005  # 接触距离阈值（0.5厘米，单位为米）
    delta_m = 3  # 最小接触点数
    delta_n = 3  # 最大碰撞点数
    eta = 40.0  # 接触奖励上限

    def __post_init__(self):
        # path
        self.dataset_path = os.path.join(self.ws_path, "dexgraspnet")
        self.object_folder = os.path.join(self.dataset_path, self.object_code)
        self.demo_path = os.path.join(self.object_folder, "qpos.pt")
        self.valid_demo_path = os.path.join(self.object_folder, "valid_demo.txt")
        self.sample_path = os.path.join(self.object_folder, "sample.npy")
        self.object_sdf_matrix_path = os.path.join(self.object_folder, "sdf.npz")
        self.lpi_path = os.path.join(self.object_folder, "lpi_local.pt")
        self.object_scale_path = os.path.join(self.object_folder, "scale.npy")
        # cfg
        self.contact_view_cfg: dict = {
            "name": "RigidContactView",
            "prim_paths_expr": ["/World/envs/env_*/object"],
            "filter_paths_expr": [f"/World/envs/env_.*/RightRobot/{body_name}" for body_name in self.contact_body_names],
            "prepare_contact_sensors": True,
            "max_contact_count": 35 * self.num_envs
        }
        self.scene: InteractiveSceneCfg = MultiObjectSceneCfg(num_envs=self.num_envs, env_spacing=2.5, replicate_physics=False)

@configclass
class ShadowHandGraspWREnvCfg(DirectRLEnvCfg):
    # path
    dataset_dir = "D:\\Internship\\2025_Spring\\Data\\dexgraspnet"
    demo_dir = "D:\\Internship\\2025_Spring\\dexgraspnet-data"
    object_code = "core-bottle-1a7ba1f4c892e2da30711cdbdbc73924"
    
    local_sdf = True
    lpi_scale = 3.0
    
    num_envs: int = 3
    device: str = "cuda" # inferred from AppLauncher
    # env - notice that the variable names should not be changed
    decimation = 2
    episode_length_s = 10.5
    action_mode: str = "smooth"
    action_space = 24
    observation_space = 247
    state_space = 0
    obs_type = "full"

    # robot
    actuated_joint_names = ShadowHandCfg.actuated_joint_names_full
    fingertip_body_names = ShadowHandCfg.fingertip_body_names
    fingerbase_joint_names = ShadowHandCfg.fingerbase_joint_names
    contact_body_names = ShadowHandCfg.contact_body_names
    robot_cfg: ArticulationCfg = ShadowHandCfg.SHADOW_HAND_ALL_ACTUATED_CFG
    # object
    demo_indices: list = MISSING

    """contact sensor cfg and scene cfg are moved to __post_init__"""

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
            "axis_y": sim_utils.CylinderCfg(
                radius=0.005,
                height=0.5,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 1.0, 0.0)),
            ),
            "axis_z": sim_utils.CylinderCfg(
                radius=0.005,
                height=0.5,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 0.0, 1.0)),
            )
        }
    )

    # oco
    n_oco_samples: int = 1000
    # Q1 computation
    max_contact_per_env = 100
    # reset
    reset_add_noise = False
    reset_position_noise = 0.01  # range of position at reset
    reset_dof_pos_noise = 0.2  # range of dof pos at reset
    reset_dof_vel_noise = 0.0  # range of dof vel at reset
    # scales and constants
    fall_dist = 0.24
    vel_obs_scale = 0.2
    act_moving_average = 1.0
    Q1_success_threshold = 0.01
    # reward-related scales
    omega_s = 150.0  # 抓取成功权重
    omega_q = 1000.0  # 抓取质量权重
    r_f = -3.0  # 中间步骤惩罚
    delta_d = 0.005  # 接触距离阈值（0.5厘米，单位为米）
    delta_m = 3  # 最小接触点数
    delta_n = 3  # 最大碰撞点数
    eta = 40.0  # 接触奖励上限

    def __post_init__(self):
        # path
        self.object_folder = os.path.join(self.dataset_dir, self.object_code)
        self.demo_path = os.path.join(self.object_folder, "qpos.pt")
        self.sample_path = os.path.join(self.object_folder, "sample.npy")
        self.object_sdf_matrix_path = os.path.join(self.object_folder, "sdf.npz")
        self.lpi_path = os.path.join(self.object_folder, "lpi_local.pt")
        self.object_scale_path = os.path.join(self.object_folder, "scale.npy")
        self.demo_tensor, self.scale_tensor = extract_demo2(self.demo_dir, self.object_code)
        # scale_list = np.load(self.object_scale_path)
        # sim
        self.sim: SimulationCfg = SimulationCfg(
            device=self.device,
            dt=1 / 5000,
            render_interval=self.decimation,
            physics_material=RigidBodyMaterialCfg(
                static_friction=1.0,
                dynamic_friction=1.0,
            ),
            physx=PhysxCfg(
                enable_ccd=False,
                enable_stabilization=False,
                bounce_threshold_velocity=0.2,
            ),
            gravity=(0.0, 0.0, 0.0),
        )
        # object
        assets_cfg = [
            sim_utils.UsdFileCfg(
                # usd_path="D:\\Internship\\2025_Spring\\grasp-dev\\objects\\core-bottle-1a7ba1f4c892e2da30711cdbdbc73924\\from_obj.usd",
                usd_path=os.path.join(self.object_folder, "usd", f"scaled-{s}.usd"),
            ) for s in self.scale_tensor
        ]
        if assets_cfg is None or len(assets_cfg) == 0:
            raise ValueError("assets_cfg is empty. Please provide valid asset configurations.")
        self.multi_object_cfg: list = [assets_cfg[i] for i in self.demo_indices]
        self.object_cfg: RigidObjectCfg = RigidObjectCfg(
            prim_path="/World/envs/env_.*/object",
            spawn=sim_utils.MultiAssetSpawnerCfg(
                assets_cfg=self.multi_object_cfg,
                random_choice=False,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(
                    kinematic_enabled=True,
                    disable_gravity=True,
                    enable_gyroscopic_forces=False,
                    solver_position_iteration_count=12,
                    solver_velocity_iteration_count=4,
                    sleep_threshold=0.005,               # meter; default 0.005
                    stabilization_threshold=0.0025,      # meter; default 0.0025
                    max_depenetration_velocity=100.0,
                    rigid_body_enabled=True,
                ),
                collision_props=sim_utils.CollisionPropertiesCfg(
                    contact_offset=0.005,
                ),
                mass_props=sim_utils.MassPropertiesCfg(density=500.0),
                activate_contact_sensors=True,
            ),
            init_state=RigidObjectCfg.InitialStateCfg(
                pos=(0.0, 0.0, 0.0),
                rot=(1.0, 0.0, 0.0, 0.0),
            ),
        )
        # contact view
        self.contact_view_cfg: dict = {
            "name": "RigidContactView",
            "prim_paths_expr": ["/World/envs/env_*/object"],
            "filter_paths_expr": [f"/World/envs/env_.*/RightRobot/{body_name}" for body_name in self.contact_body_names],
            "prepare_contact_sensors": True,
            "max_contact_count": self.max_contact_per_env * self.num_envs
        }
        self.scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=self.num_envs, env_spacing=2.5, replicate_physics=False)