import os, sys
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
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.markers import VisualizationMarkersCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim.spawners.materials.physics_materials_cfg import RigidBodyMaterialCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass
from env.robot_cfg import ShadowHandCfg, ShadowHandWRCfg
from utils.math_utils import global_to_local_euler

@configclass
class GraspSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(
        prim_path="/World/defaultGroundPlane", 
        spawn=sim_utils.GroundPlaneCfg(),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(0.0, 0.0, -1.5),            
        )
    )

    dome_light = AssetBaseCfg(
        prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75))
    )

    hand: ArticulationCfg = ShadowHandCfg.SHADOW_HAND_ALL_ACTUATED_CFG

    object: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/object",  
        spawn=sim_utils.SphereCfg(
            radius=0.05,
            visible=True,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                kinematic_enabled=False,
                disable_gravity=True,
                rigid_body_enabled=True,
            )
        ),
        init_state=RigidObjectCfg.InitialStateCfg(),
    )

    # markers: VisualizationMarkersCfg = VisualizationMarkersCfg(
    #     prim_path="/World/Visuals/axesMarkers",
    #     markers={
    #         "origin": sim_utils.SphereCfg(
    #             radius=0.015,
    #             visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 1.0, 1.0)),
    #         ),
    #         "axis_x": sim_utils.CylinderCfg(
    #             radius=0.005,
    #             height=0.5,
    #             visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.0, 0.0)),
    #         ),
    #         # Y轴标记 (绿色圆柱体)
    #         "axis_y": sim_utils.CylinderCfg(
    #             radius=0.005,
    #             height=0.5,
    #             visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 1.0, 0.0)),
    #         ),
    #         # Z轴标记 (蓝色圆柱体)
    #         "axis_z": sim_utils.CylinderCfg(
    #             radius=0.005,
    #             height=0.5,
    #             visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 0.0, 1.0)),
    #         )
    #     }
    # )