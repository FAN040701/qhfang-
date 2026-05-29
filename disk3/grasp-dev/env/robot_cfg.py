import os, sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg
from isaaclab.actuators.actuator_cfg import ImplicitActuatorCfg
from isaaclab_assets.robots.shadow_hand import SHADOW_HAND_CFG
from grasp_utils.math_utils import global_to_local_euler

root_pos = (-5.35207783e-14, -0.00999997669, -0.290000043)
root_rot = (-8.963203655196555e-07, -8.963236953459377e-07, 0.7071080450075151, -0.7071054820125628)

# joint_pos = {'robot0_FFJ3': -0.04641898721456528, 'robot0_FFJ2': 0.391437292098999, 
#             'robot0_FFJ1': 0.5700079202651978, 'robot0_FFJ0': 0.0039414335042238235, 
#             'robot0_MFJ3': -0.009107553400099277, 'robot0_MFJ2': 0.3615639805793762, 
#             'robot0_MFJ1': 0.8641483187675476, 'robot0_MFJ0': 0.013943723402917385, 
#             'robot0_RFJ3': 0.06297177076339722, 'robot0_RFJ2': 0.19181965291500092, 
#             'robot0_RFJ1': 1.131969690322876, 'robot0_RFJ0': 0.17486783862113953, 
#             'robot0_LFJ4': 0.24559180438518524, 'robot0_LFJ3': 0.00103875738568604, 
#             'robot0_LFJ2': 0.16623683273792267, 'robot0_LFJ1': 0.8341066241264343, 
#             'robot0_LFJ0': 0.5128607153892517, 'robot0_THJ4': 0.3601868748664856, 
#             'robot0_THJ3': 1.1723904609680176, 'robot0_THJ2': 0.11325011402368546, 
#             'robot0_THJ1': -0.20400331914424896, 'robot0_THJ0': 2.9741067919530906e-07, 
#             'robot0_D6Joint_rotX': 2.169472099143977, 'robot0_D6Joint_rotY': -0.7578917975823966, 'robot0_D6Joint_rotZ': 1.5994112868237294, 
#             'robot0_D6Joint_transX': -0.05692640691995621, 'robot0_D6Joint_transY': -0.10096327215433121, 'robot0_D6Joint_transZ': 0.0718875378370285
# }

joint_pos = {'robot0_FFJ3': 0.09989195317029953, 'robot0_FFJ2': 0.13452959060668945, 
            'robot0_FFJ1': 0.08943171054124832, 'robot0_FFJ0': 0.00011064180580433458, 
            'robot0_MFJ3': 0.0077730147168040276, 'robot0_MFJ2': 0.10600601881742477, 
            'robot0_MFJ1': 0.15531058609485626, 'robot0_MFJ0': 0.00019973510643467307, 
            'robot0_RFJ3': -0.06997248530387878, 'robot0_RFJ2': 0.09694582968950272, 
            'robot0_RFJ1': 0.17936590313911438, 'robot0_RFJ0': 3.985385410487652e-05, 
            'robot0_LFJ4': 0.09955455362796783, 'robot0_LFJ3': -0.33011379837989807, 
            'robot0_LFJ2': 0.06979186087846756, 'robot0_LFJ1': 0.738793134689331, 
            'robot0_LFJ0': 0.21895630657672882, 'robot0_THJ4': 0.2441169023513794, 
            'robot0_THJ3': 1.1154547929763794, 'robot0_THJ2': 0.022506872192025185, 
            'robot0_THJ1': 0.05654340237379074, 'robot0_THJ0': -0.0005620137671940029, 
            'robot0_D6Joint_rotX': -0.14414382682528173, 'robot0_D6Joint_rotY': -0.06687132307983969, 'robot0_D6Joint_rotZ': -3.123827409115228, 
            'robot0_D6Joint_transX': 0.012397652491927147, 'robot0_D6Joint_transY': -0.09428659826517105, 'robot0_D6Joint_transZ': -0.15408098697662354}

angles = torch.tensor([joint_pos['robot0_D6Joint_rotX'], joint_pos['robot0_D6Joint_rotY'], joint_pos['robot0_D6Joint_rotZ']], 
                      dtype=torch.float32, device='cuda' if torch.cuda.is_available() else 'cpu').unsqueeze(0)
local_angles = global_to_local_euler(angles)

joint_pos['robot0_D6Joint_rotX'] = local_angles[0, 0].item()
joint_pos['robot0_D6Joint_rotY'] = local_angles[0, 1].item()
joint_pos['robot0_D6Joint_rotZ'] = local_angles[0, 2].item()

default_pos = {'.*': 0.0}

class ShadowHandBaseCfg:
    actuated_joint_names = [
        "robot0_WRJ1", "robot0_WRJ0",
        "robot0_FFJ3", "robot0_FFJ2", "robot0_FFJ1",
        "robot0_MFJ3", "robot0_MFJ2", "robot0_MFJ1",
        "robot0_RFJ3", "robot0_RFJ2", "robot0_RFJ1",
        "robot0_LFJ4", "robot0_LFJ3", "robot0_LFJ2", "robot0_LFJ1",
        "robot0_THJ4", "robot0_THJ3", "robot0_THJ2", "robot0_THJ1", "robot0_THJ0",
    ]

    contact_body_names = [
        'robot0_palm', 
        'robot0_ffknuckle', 'robot0_mfknuckle', 'robot0_rfknuckle', 'robot0_lfmetacarpal', 
        'robot0_thbase', 'robot0_ffproximal', 'robot0_mfproximal', 'robot0_rfproximal', 
        'robot0_lfknuckle', 'robot0_thproximal', 'robot0_ffmiddle', 'robot0_mfmiddle', 
        'robot0_rfmiddle', 'robot0_lfproximal', 'robot0_thhub', 'robot0_ffdistal', 
        'robot0_mfdistal', 'robot0_rfdistal', 'robot0_lfmiddle', 'robot0_thmiddle', 
        'robot0_lfdistal', 'robot0_thdistal'
    ]

    fingertip_body_names = [
        "robot0_ffdistal",
        "robot0_mfdistal",
        "robot0_rfdistal",
        "robot0_lfdistal",
        "robot0_thdistal",
    ]

    fingerbase_joint_names = [
        "robot0_FFJ3", "robot0_FFJ2",
        "robot0_MFJ3", "robot0_MFJ2",
        "robot0_RFJ3", "robot0_RFJ2",
        "robot0_LFJ3", "robot0_LFJ2",
        "robot0_THJ4",
    ]

class ShadowHandCfg(ShadowHandBaseCfg):
    SHADOW_HAND_CFG = ArticulationCfg(
        prim_path="/World/envs/env_.*/RightRobot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=f"D:\\Internship\\2025_Spring\\grasp-dev\\assets\\usd\\shadow_hand_wrist_free1.usda",
            activate_contact_sensors=True,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=True,
                retain_accelerations=True,
                max_depenetration_velocity=1000.0,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=True,
                solver_position_iteration_count=8,
                solver_velocity_iteration_count=0,
                sleep_threshold=0.005,
                stabilization_threshold=0.0005,
                fix_root_link=True,
            ),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            joint_drive_props=sim_utils.JointDrivePropertiesCfg(drive_type="force"),
            fixed_tendons_props=sim_utils.FixedTendonPropertiesCfg(limit_stiffness=30.0, damping=0.1),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=root_pos,
            rot=root_rot,
            joint_pos=joint_pos,
        ),
        actuators={
            "d6_joint": ImplicitActuatorCfg(
                joint_names_expr=["robot0_D6Joint.*"],
                effort_limit_sim={
                    "robot0_D6Joint_transX": 100.0,
                    "robot0_D6Joint_transY": 100.0,
                    "robot0_D6Joint_transZ": 100.0,
                    "robot0_D6Joint_rotX": 100.0,
                    "robot0_D6Joint_rotY": 100.0,
                    "robot0_D6Joint_rotZ": 100.0,
                },
                stiffness={
                    "robot0_D6Joint_transX": 900,
                    "robot0_D6Joint_transY": 900,
                    "robot0_D6Joint_transZ": 900,
                    "robot0_D6Joint_rotX": 900,
                    "robot0_D6Joint_rotY": 900,
                    "robot0_D6Joint_rotZ": 900,
                },
                damping={
                    "robot0_D6Joint_transX": 999,
                    "robot0_D6Joint_transY": 999,
                    "robot0_D6Joint_transZ": 999,
                    "robot0_D6Joint_rotX": 999,
                    "robot0_D6Joint_rotY": 999,
                    "robot0_D6Joint_rotZ": 999,
                },
            ),
            "fingers": ImplicitActuatorCfg(
                joint_names_expr=["robot0_(FF|MF|RF|LF|TH)J(3|2|1)", "robot0_(LF|TH)J4", "robot0_THJ0"],
                effort_limit_sim={
                    "robot0_(FF|MF|RF|LF)J1": 0.7245,
                    "robot0_FFJ(3|2)": 0.9,
                    "robot0_MFJ(3|2)": 0.9,
                    "robot0_RFJ(3|2)": 0.9,
                    "robot0_LFJ(4|3|2)": 0.9,
                    "robot0_THJ4": 2.3722,
                    "robot0_THJ3": 1.45,
                    "robot0_THJ(2|1)": 0.99,
                    "robot0_THJ0": 0.81,
                },
                stiffness={
                    "robot0_(FF|MF|RF|LF|TH)J(3|2|1)": 1.0,
                    "robot0_(LF|TH)J4": 1.0,
                    "robot0_THJ0": 1.0,
                },
                damping={
                    "robot0_(FF|MF|RF|LF|TH)J(3|2|1)": 0.1,
                    "robot0_(LF|TH)J4": 0.1,
                    "robot0_THJ0": 0.1,
                },
            ),
        },
        soft_joint_pos_limit_factor=1.0,
    )

    SHADOW_HAND_ALL_ACTUATED_CFG = ArticulationCfg(
        prim_path="/World/envs/env_.*/RightRobot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=f"/media/disk3/wenzhuang/grasp-dev/assets/usd/shadow_hand_wrist_free1.usda",
            activate_contact_sensors=True,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=True,
                retain_accelerations=True,
                max_depenetration_velocity=1000.0,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=True,
                solver_position_iteration_count=24,
                solver_velocity_iteration_count=4,
                sleep_threshold=0.005,  # meter: default 0.005
                stabilization_threshold=0.003, # meter: default 0.0005
                fix_root_link=True,
            ),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            joint_drive_props=sim_utils.JointDrivePropertiesCfg(drive_type="force"),
            # fixed_tendons_props=sim_utils.FixedTendonPropertiesCfg(limit_stiffness=30.0, damping=0.1),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=root_pos,
            rot=root_rot,
            joint_pos=default_pos,
        ),
        actuators={
            "d6_joint": ImplicitActuatorCfg(
                joint_names_expr=["robot0_D6Joint.*"],
                effort_limit_sim={
                    "robot0_D6Joint_transX": 10.0,
                    "robot0_D6Joint_transY": 10.0,
                    "robot0_D6Joint_transZ": 10.0,
                    "robot0_D6Joint_rotX": 10.0,
                    "robot0_D6Joint_rotY": 10.0,
                    "robot0_D6Joint_rotZ": 10.0,
                },
                stiffness={
                    "robot0_D6Joint_transX": 1.5,
                    "robot0_D6Joint_transY": 1.5,
                    "robot0_D6Joint_transZ": 1.5,
                    "robot0_D6Joint_rotX": 1.5,
                    "robot0_D6Joint_rotY": 1.5,
                    "robot0_D6Joint_rotZ": 1.5,
                },
                damping={
                    "robot0_D6Joint_transX": 1.5,
                    "robot0_D6Joint_transY": 1.5,
                    "robot0_D6Joint_transZ": 1.5,
                    "robot0_D6Joint_rotX": 1.5,
                    "robot0_D6Joint_rotY": 1.5,
                    "robot0_D6Joint_rotZ": 1.5,
                },
            ),
            "fingers": ImplicitActuatorCfg(
                joint_names_expr=["robot0_(FF|MF|RF|LF|TH)J(3|2|1)", "robot0_(LF|TH)J4", "robot0_THJ0", "robot0_(FF|MF|RF|LF)J0"],
                effort_limit_sim={
                    "robot0_(FF|MF|RF|LF)J1": 0.7245,
                    "robot0_FFJ(3|2)": 0.9,
                    "robot0_MFJ(3|2)": 0.9,
                    "robot0_RFJ(3|2)": 0.9,
                    "robot0_LFJ(4|3|2)": 0.9,
                    "robot0_THJ4": 2.3722,
                    "robot0_THJ3": 1.45,
                    "robot0_THJ(2|1)": 0.99,
                    "robot0_THJ0": 0.81,
                    "robot0_(FF|MF|RF|LF)J0": 0.5,
                },
                stiffness={
                    "robot0_(FF|MF|RF|LF)J(3|2|1)": 1.2,
                    "robot0_(LF)J4": 1.2,
                    "robot0_(FF|MF|RF|LF)J0": 1.2,
                    "robot0_THJ0": 1.2,
                    "robot0_THJ1": 1.2,
                    "robot0_THJ(3|2)": 1.2,
                    "robot0_THJ4": 1.2,
                },
                damping={
                    "robot0_(FF|MF|RF|LF)J(3|2|1)": 0.4,
                    "robot0_(LF)J4": 0.4,
                    "robot0_(FF|MF|RF|LF)J0": 0.4,
                    "robot0_THJ0": 0.4,
                    "robot0_THJ1": 0.4,
                    "robot0_THJ(3|2)": 0.4,
                    "robot0_THJ4": 0.4,
                },
            ),
        },
        soft_joint_pos_limit_factor=1.0,
    )

    SHADOW_HAND_DEFAULT_CFG = ArticulationCfg(
        prim_path="/World/envs/env_.*/RightRobot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=f"D:\\Internship\\2025_Spring\\grasp-dev\\assets\\usd\\shadow_hand_wrist_free1.usda",
            activate_contact_sensors=True,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=True,
                retain_accelerations=True,
                max_depenetration_velocity=1000.0,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=True,
                solver_position_iteration_count=8,
                solver_velocity_iteration_count=0,
                sleep_threshold=0.005,
                stabilization_threshold=0.0005,
                fix_root_link=True,
            ),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            joint_drive_props=sim_utils.JointDrivePropertiesCfg(drive_type="force"),
            fixed_tendons_props=sim_utils.FixedTendonPropertiesCfg(limit_stiffness=30.0, damping=0.1),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=root_pos,
            rot=root_rot,
            joint_pos=joint_pos,
        ),
        actuators={
            "d6_joint": ImplicitActuatorCfg(
                joint_names_expr=["robot0_D6Joint.*"],
                effort_limit_sim={
                    "robot0_D6Joint_transX": 100.0,
                    "robot0_D6Joint_transY": 100.0,
                    "robot0_D6Joint_transZ": 100.0,
                    "robot0_D6Joint_rotX": 100.0,
                    "robot0_D6Joint_rotY": 100.0,
                    "robot0_D6Joint_rotZ": 100.0,
                },
                stiffness={
                    "robot0_D6Joint_transX": 900,
                    "robot0_D6Joint_transY": 900,
                    "robot0_D6Joint_transZ": 900,
                    "robot0_D6Joint_rotX": 900,
                    "robot0_D6Joint_rotY": 900,
                    "robot0_D6Joint_rotZ": 900,
                },
                damping={
                    "robot0_D6Joint_transX": 999,
                    "robot0_D6Joint_transY": 999,
                    "robot0_D6Joint_transZ": 999,
                    "robot0_D6Joint_rotX": 999,
                    "robot0_D6Joint_rotY": 999,
                    "robot0_D6Joint_rotZ": 999,
                },
            ),
            "fingers": ImplicitActuatorCfg(
                joint_names_expr=["robot0_(FF|MF|RF|LF|TH)J(3|2|1)", "robot0_(LF|TH)J4", "robot0_THJ0"],
                effort_limit_sim={
                    "robot0_(FF|MF|RF|LF)J1": 0.7245,
                    "robot0_FFJ(3|2)": 0.9,
                    "robot0_MFJ(3|2)": 0.9,
                    "robot0_RFJ(3|2)": 0.9,
                    "robot0_LFJ(4|3|2)": 0.9,
                    "robot0_THJ4": 2.3722,
                    "robot0_THJ3": 1.45,
                    "robot0_THJ(2|1)": 0.99,
                    "robot0_THJ0": 0.81,
                },
                stiffness={
                    "robot0_(FF|MF|RF|LF|TH)J(3|2|1)": 1.0,
                    "robot0_(LF|TH)J4": 1.0,
                    "robot0_THJ0": 1.0,
                },
                damping={
                    "robot0_(FF|MF|RF|LF|TH)J(3|2|1)": 0.1,
                    "robot0_(LF|TH)J4": 0.1,
                    "robot0_THJ0": 0.1,
                },
            ),
        },
        soft_joint_pos_limit_factor=1.0,
    )

    actuated_joint_names = [
            "robot0_D6Joint_transX", "robot0_D6Joint_transY", "robot0_D6Joint_transZ",
            "robot0_D6Joint_rotX", "robot0_D6Joint_rotY", "robot0_D6Joint_rotZ",
            "robot0_FFJ3", "robot0_FFJ2", "robot0_FFJ1",
            "robot0_MFJ3", "robot0_MFJ2", "robot0_MFJ1",
            "robot0_RFJ3", "robot0_RFJ2", "robot0_RFJ1",
            "robot0_LFJ4", "robot0_LFJ3", "robot0_LFJ2", "robot0_LFJ1",
            "robot0_THJ4", "robot0_THJ3", "robot0_THJ2", "robot0_THJ1", "robot0_THJ0",
    ]

    actuated_joint_names_full = [
        "robot0_D6Joint_transX", "robot0_D6Joint_transY", "robot0_D6Joint_transZ",
        "robot0_D6Joint_rotX", "robot0_D6Joint_rotY", "robot0_D6Joint_rotZ",
        "robot0_FFJ3", "robot0_FFJ2", "robot0_FFJ1", "robot0_FFJ0",
        "robot0_MFJ3", "robot0_MFJ2", "robot0_MFJ1", "robot0_MFJ0",
        "robot0_RFJ3", "robot0_RFJ2", "robot0_RFJ1", "robot0_RFJ0",
        "robot0_LFJ4", "robot0_LFJ3", "robot0_LFJ2", "robot0_LFJ1", "robot0_LFJ0",
        "robot0_THJ4", "robot0_THJ3", "robot0_THJ2", "robot0_THJ1", "robot0_THJ0",
    ]

    hand_body_names = [
        'robot0_hand_mount', 'trans_x_link', 'trans_y_link', 'trans_z_link', 'rot_x_link', 
        'rot_y_link', 'rot_z_link', 'robot0_palm', 
        'robot0_ffknuckle', 'robot0_mfknuckle', 'robot0_rfknuckle', 'robot0_lfmetacarpal', 
        'robot0_thbase', 'robot0_ffproximal', 'robot0_mfproximal', 'robot0_rfproximal', 
        'robot0_lfknuckle', 'robot0_thproximal', 'robot0_ffmiddle', 'robot0_mfmiddle', 
        'robot0_rfmiddle', 'robot0_lfproximal', 'robot0_thhub', 'robot0_ffdistal', 
        'robot0_mfdistal', 'robot0_rfdistal', 'robot0_lfmiddle', 'robot0_thmiddle', 
        'robot0_lfdistal', 'robot0_thdistal'
    ]

# The following uses instanceable USD to load multiple Shadow Hands more efficiently.
class ShadowHandWRCfg(ShadowHandBaseCfg): 
    SHADOW_HAND_WR_CFG = ArticulationCfg(
        prim_path="/World/envs/env_.*/RightRobot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=f"D:\\Internship\\2025_Spring\\grasp-dev\\assets\\usd\\shadow_hand_wrist_free_instanceable.usda",
            activate_contact_sensors=True,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=True,
                retain_accelerations=True,
                max_depenetration_velocity=1000.0,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=True,
                solver_position_iteration_count=8,
                solver_velocity_iteration_count=0,
                sleep_threshold=0.005,
                stabilization_threshold=0.0005,
                fix_root_link=False,
            ),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            joint_drive_props=sim_utils.JointDrivePropertiesCfg(drive_type="force"),
            fixed_tendons_props=sim_utils.FixedTendonPropertiesCfg(limit_stiffness=30.0, damping=0.1),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=root_pos,
            rot=root_rot,
            joint_pos=default_pos,
        ),
        actuators={
            "fingers": ImplicitActuatorCfg(
                joint_names_expr=["robot0_(FF|MF|RF|LF|TH)J(3|2|1)", "robot0_(LF|TH)J4", "robot0_THJ0"],
                effort_limit_sim={
                    "robot0_(FF|MF|RF|LF)J1": 0.7245,
                    "robot0_FFJ(3|2)": 0.9,
                    "robot0_MFJ(3|2)": 0.9,
                    "robot0_RFJ(3|2)": 0.9,
                    "robot0_LFJ(4|3|2)": 0.9,
                    "robot0_THJ4": 2.3722,
                    "robot0_THJ3": 1.45,
                    "robot0_THJ(2|1)": 0.99,
                    "robot0_THJ0": 0.81,
                },
                stiffness={
                    "robot0_(FF|MF|RF|LF|TH)J(3|2|1)": 1.0,
                    "robot0_(LF|TH)J4": 1.0,
                    "robot0_THJ0": 1.0,
                },
                damping={
                    "robot0_(FF|MF|RF|LF|TH)J(3|2|1)": 0.1,
                    "robot0_(LF|TH)J4": 0.1,
                    "robot0_THJ0": 0.1,
                },
            ),
        },
        soft_joint_pos_limit_factor=1.0,
    )

    actuated_joint_names = [
        "robot0_FFJ3", "robot0_FFJ2", "robot0_FFJ1",
        "robot0_MFJ3", "robot0_MFJ2", "robot0_MFJ1",
        "robot0_RFJ3", "robot0_RFJ2", "robot0_RFJ1",
        "robot0_LFJ4", "robot0_LFJ3", "robot0_LFJ2", "robot0_LFJ1",
        "robot0_THJ4", "robot0_THJ3", "robot0_THJ2", "robot0_THJ1", "robot0_THJ0",
    ]

    actuated_joint_names_full = [
        "robot0_FFJ3", "robot0_FFJ2", "robot0_FFJ1", "robot0_FFJ0",
        "robot0_MFJ3", "robot0_MFJ2", "robot0_MFJ1", "robot0_MFJ0",
        "robot0_RFJ3", "robot0_RFJ2", "robot0_RFJ1", "robot0_RFJ0",
        "robot0_LFJ4", "robot0_LFJ3", "robot0_LFJ2", "robot0_LFJ1", "robot0_LFJ0",
        "robot0_THJ4", "robot0_THJ3", "robot0_THJ2", "robot0_THJ1", "robot0_THJ0",
    ]