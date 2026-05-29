from __future__ import annotations

import numpy as np
import torch
from collections.abc import Sequence

from pxr import UsdGeom
import isaacsim
from isaacsim.core.api.sensors import RigidContactView
import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, RigidObject
from isaaclab.envs import DirectRLEnv, DirectMARLEnv
from isaaclab.markers import VisualizationMarkers
from isaaclab.scene import InteractiveScene
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane
from isaaclab.sensors import ContactSensor
from isaaclab.utils.math import quat_conjugate, quat_from_angle_axis, quat_from_euler_xyz, quat_mul, sample_uniform, saturate

from .shadowhand_grasp_env_cfg import ShadowHandGraspEnvCfg
from .shadowhand_grasp_demo_env_cfg import ShadowHandGraspWristFreeEnvCfg
from utils.math_utils import global_to_local_euler
from LPI.LPI import LPI


class ShadowHandGraspEnv(DirectRLEnv):
    cfg: ShadowHandGraspEnvCfg | ShadowHandGraspWristFreeEnvCfg

    def __init__(self, cfg: ShadowHandGraspEnvCfg | ShadowHandGraspWristFreeEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        self.num_hand_dofs = self.hand.num_joints
        if self.num_hand_dofs == 22:
            print('[DEBUG] wrist free hand')
            self.hand_type = "wrist_free"
        elif self.num_hand_dofs == 28:
            print('[DEBUG] D6 hand')
            self.hand_type = "wrist_D6" 
        
        self.num_hand_bodies = self.hand.num_bodies
        self.num_contact_bodies = len(self.cfg.contact_body_names)
        self.num_current_contacts = torch.zeros(
            self.num_envs, dtype=torch.int, device=self.device
        )

        # buffers for position targets
        self.hand_dof_targets = torch.zeros(
            (self.num_envs, self.num_hand_dofs), dtype=torch.float, device=self.device
        )
        self.hand_prev_targets = torch.zeros(
            (self.num_envs, self.num_hand_dofs), dtype=torch.float, device=self.device
        )
        self.hand_curr_targets = torch.zeros(
            (self.num_envs, self.num_hand_dofs), dtype=torch.float, device=self.device
        )

        # list of actuated joints
        self.actuated_dof_indices = list()
        for joint_name in cfg.actuated_joint_names:
            self.actuated_dof_indices.append(self.hand.joint_names.index(joint_name))
        self.actuated_dof_indices.sort()

        # finger bodies
        self.finger_bodies = list()
        for body_name in self.cfg.fingertip_body_names:
            self.finger_bodies.append(self.hand.body_names.index(body_name))
        self.finger_bodies.sort()
        self.num_fingertips = len(self.finger_bodies)

        # finger base joints
        self.fingerbase_dof_indices = list()
        for joint_name in cfg.fingerbase_joint_names:
            self.fingerbase_dof_indices.append(self.hand.joint_names.index(joint_name))
        self.fingerbase_dof_indices.sort()

        # joint limits
        joint_pos_limits = self.hand.root_physx_view.get_dof_limits().to(self.device)
        self.hand_dof_lower_limits = joint_pos_limits[..., 0]
        self.hand_dof_upper_limits = joint_pos_limits[..., 1]

        # unit tensors
        self.x_unit_tensor = torch.tensor([1, 0, 0], dtype=torch.float, device=self.device).repeat((self.num_envs, 1))
        self.y_unit_tensor = torch.tensor([0, 1, 0], dtype=torch.float, device=self.device).repeat((self.num_envs, 1))
        self.z_unit_tensor = torch.tensor([0, 0, 1], dtype=torch.float, device=self.device).repeat((self.num_envs, 1))

        self.success = torch.zeros(self.num_envs, dtype=torch.bool, device= self.device)

        # hand pos data
        self.dataset = self._load_dataset().to(self.device)

        self.Q1 = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)

        # HCO - samples
        sample = np.load(self.cfg.sample_path, allow_pickle=True).item()
        min_bound = torch.from_numpy(sample["min_bound"]).float().to(self.device)
        max_bound = torch.from_numpy(sample["max_bound"]).float().to(self.device)
        self.sample_mean_bound = (max_bound + min_bound).unsqueeze(0) / 2
        self.sample_scale = (max_bound.unsqueeze(0) - self.sample_mean_bound).max()

        self.samples = torch.from_numpy(sample["samples"]).float().to(self.device)

        # HCO - LPI
        self.lpi = LPI()
        self.lpi = torch.load(self.cfg.lpi_path, weights_only=False)[0]
        self.lpi.train()
        self.lpi_scale = self.cfg.lpi_scale
        if self.lpi_scale:
            self.sample_mean_bound = torch.zeros_like(self.sample_mean_bound, device=self.device)
            self.sample_scale = self.lpi_scale
        self.center = torch.from_numpy(sample["center"]).float().to(self.device)
        self.patter_num = self.center.shape[0]
        self.center = self.center - self.sample_mean_bound
        self.center = self.center / self.sample_scale
        self.center = self.center.unsqueeze(0)
        self.center.requires_grad = True # size: (1, PATTERN_NUM, 3)

        # HCO - obs
        self.local_sdf = torch.zeros(
            (self.num_envs, self.num_hand_bodies, self.patter_num), dtype=torch.float, device=self.device
        ) # 
        self.local_grad_normal = torch.zeros(
            (self.num_envs, self.num_hand_bodies, 3), dtype=torch.float, device=self.device
        )

        # OCO - object sdf matrix
        sdf_data = np.load(self.cfg.object_sdf_matrix_path, allow_pickle=True)
        self.object_sdf_matrix = torch.from_numpy(sdf_data['sdf_volume']).float().to(self.device)
        self.grid_min_bound = torch.from_numpy(sdf_data['bb_min']).float().to(self.device)
        self.grid_max_bound = torch.from_numpy(sdf_data['bb_max']).float().to(self.device)
        self.grid_size = int(sdf_data['grid_size'])
        
        self.iso_value = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.hand_bodies_2_iso_surface = torch.zeros(
            (self.num_envs, self.num_hand_bodies), dtype=torch.float, device=self.device
        )

    def _load_dataset(self):
        with open(self.cfg.demo_path, "rb") as f:
            dataset = torch.load(f, weights_only=False)
            if not isinstance(dataset, torch.Tensor):
                raise TypeError(f"Expected dataset to be a tensor, got {type(dataset)}")
            if dataset.ndim != 2:
                raise ValueError(f"Expected dataset to be 2D, got {dataset.ndim}D with dimension: {dataset.shape}")

        return dataset

    def _setup_scene(self):
        # add hand, in-hand object
        self.hand = self.scene["robot"]
        self.object = self.scene["object"]
        # self.hand = Articulation(self.cfg.scene.robot)
        # self.object = RigidObject(self.cfg.scene.object)
        self.object_contact_view = RigidContactView(**self.cfg.contact_view_cfg)

        # add ground plane
        spawn_ground_plane(prim_path="/World/ground", cfg=GroundPlaneCfg(), translation=(0, 0, -1))
        """ To use diff objs in the same scene, disable the clone_environments option."""
        # clone and replicate (no need to filter for this environment)
        # self.scene.clone_environments(copy_from_source=False)
        # add articulation to scene - we must register to scene to randomize with EventManager
        self.scene.articulations["robot"] = self.hand
        self.scene.rigid_objects["object"] = self.object
        self.scene.extras["object_contact_view"] = self.object_contact_view

        # add lights
        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)
        # TEST
        self.axes_markers = VisualizationMarkers(self.cfg.markers_cfg)

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self.actions = actions

    def _apply_action(self) -> None:
        d6_indices = self.actuated_dof_indices[:6]
        hand_indices = self.actuated_dof_indices[6:]
        
        """ extract hand pose from dataset """
        # print(f"[DEBUG] self.hand_curr_targets[:, d6_indices] shape: {self.hand_curr_targets[:, d6_indices].shape}")
        # print(f"[DEBUG] self.dataset[row_indices, d6_indices] shape: {self.dataset[:self.num_envs, d6_indices].shape}")
        d6_pos = self.dataset[:self.num_envs, d6_indices]
        d6_trans = d6_pos[:, :3]  # 平移部分
        d6_rot = d6_pos[:, 3:6]  # 旋转部分

        local_angles = global_to_local_euler(d6_rot)

        d6_targets = torch.cat([d6_trans, local_angles], dim=1)
        self.hand_curr_targets[:, d6_indices] = d6_targets
        
        # curl all hand joints inward
        self.hand_curr_targets[:, hand_indices] = self.hand_dof_upper_limits[:, hand_indices]
        
        # standard process
        self.hand_curr_targets[:, self.actuated_dof_indices] = (
            self.cfg.act_moving_average * self.hand_curr_targets[:, self.actuated_dof_indices]
            + (1.0 - self.cfg.act_moving_average) * self.hand_prev_targets[:, self.actuated_dof_indices]
        )

        self.hand_curr_targets[:, self.actuated_dof_indices] = saturate(
            self.hand_curr_targets[:, self.actuated_dof_indices],
            self.hand_dof_lower_limits[:, self.actuated_dof_indices],
            self.hand_dof_upper_limits[:, self.actuated_dof_indices],
        )

        # save current targets
        self.hand_prev_targets[:, self.actuated_dof_indices] = self.hand_curr_targets[
            :, self.actuated_dof_indices
        ]

        # set targets
        self.hand.set_joint_position_target(
            self.hand_curr_targets[:, self.actuated_dof_indices], joint_ids=self.actuated_dof_indices
        )

        # TEST
        env_origins = self.scene.env_origins
        world_positions = self.hand.data.body_link_pos_w
        
        # 计算环境坐标系中的位置（世界坐标 - 环境原点）
        # 需要扩展env_origins维度以匹配world_positions
        env_positions = world_positions - env_origins.unsqueeze(1)  # [num_envs, 1, 3]
        # self.print_body_positions(self.hand.body_names, env_positions)
        # self.print_joint_poses(self.hand.joint_names, self.hand.data.joint_pos)
        normal_forces, points, normals, _, pair_contacts_count, pair_contacts_start_indices = self.object_contact_view.get_contact_force_data()
        # print(f"[DEBUG] Contact forces shape: {normal_forces.shape}")
        # print(f"[DEBUG] Contact points shape: {points.shape}")
        # print(f"[DEBUG] Contact normals shape: {normals.shape}")
        # print(f"[DEBUG] Pair contacts count shape: {pair_contacts_count.shape}")
        # print(f"[DEBUG] Pair contacts start indices shape: {pair_contacts_start_indices.shape}")

    def _apply_lift(self, env_ids: torch.Tensor, lift_offset: float):
        d6_indices = self.actuated_dof_indices[:6]
        transZ_joint_idx = self.hand.joint_names.index("robot0_D6Joint_transZ")
        hand_indices = self.actuated_dof_indices[6:]
        
        self.hand_curr_targets[:, transZ_joint_idx] += lift_offset
        
        self.hand_curr_targets[:, hand_indices] = self.hand_dof_upper_limits[:, hand_indices]
        
        self.hand_curr_targets[:, self.actuated_dof_indices] = (
            self.cfg.act_moving_average * self.hand_curr_targets[:, self.actuated_dof_indices]
            + (1.0 - self.cfg.act_moving_average) * self.hand_prev_targets[:, self.actuated_dof_indices]
        )

        self.hand_curr_targets[:, self.actuated_dof_indices] = saturate(
            self.hand_curr_targets[:, self.actuated_dof_indices],
            self.hand_dof_lower_limits[:, self.actuated_dof_indices],
            self.hand_dof_upper_limits[:, self.actuated_dof_indices],
        )

        self.hand_prev_targets[:, self.actuated_dof_indices] = self.hand_curr_targets[
            :, self.actuated_dof_indices
        ]

        self.hand.set_joint_position_target(
            self.hand_curr_targets[:, self.actuated_dof_indices], joint_ids=self.actuated_dof_indices
        )

    def _get_observations(self) -> dict[str, torch.Tensor]:
        obs = torch.cat(
                (
                    # ---- hand ----
                    # DOF positions (24)
                    unscale(self.hand_dof_pos, self.hand_dof_lower_limits, self.hand_dof_upper_limits),
                    # DOF velocities (24)
                    self.cfg.vel_obs_scale * self.hand_dof_vel,
                    # fingertip positions (5 * 3)
                    self.fingertip_pos.view(self.num_envs, self.num_fingertips * 3),
                    # fingertip rotations (5 * 4)
                    self.fingertip_rot.view(self.num_envs, self.num_fingertips * 4),
                    # fingertip linear and angular velocities (5 * 6)
                    self.fingertip_velocities.view(self.num_envs, self.num_fingertips * 6),
                    # applied actions (20)
                    self.actions,
                    # ---- object ----
                    # positions (3)
                    self.object_pos,
                    # rotations (4)
                    self.object_rot,
                    # linear velocities (3)
                    self.object_linvel,
                    # angular velocities (3)
                    self.cfg.vel_obs_scale * self.object_angvel,
                    # ---- HCO ----
                    # (24)
                    self.local_sdf.view(self.num_envs, self.num_hand_bodies * self.patter_num),
                    # (24 * 3)
                    self.local_grad_normal.view(self.num_envs, self.num_hand_bodies * 3),
                    # ---- OCO ----
                    # (1)
                    self.iso_value.view(self.num_envs, 1),
                    # (24)
                    self.hand_bodies_2_iso_surface,
                ),
                dim=-1,
            ),
        
        observations = {"policy": obs}
        return observations

    def _get_rewards(self) -> torch.Tensor:
        # compute R_g 
        self.Q1 = self._compute_traditional_q1()
        print(f"[DEBUG] Q1: {self.Q1}")

        self.check_grasp_success()
        # print(f"[DEBUG] self.success shape: {self.success.shape}")
        R_g = torch.where(self.success, self.cfg.omega_s + self.cfg.omega_q * self.Q1, self.cfg.r_f + self.cfg.omega_q * self.Q1)

        # compute R_c
        R_c = torch.zeros_like(self.pair_contacts_count, dtype=torch.float, device=self.device)
        mask = self.pair_contacts_count >= self.cfg.delta_m
        R_c[mask] = torch.min(self.pair_contacts_count[mask], torch.tensor(self.cfg.eta, device=self.device))
                        
        rewards = R_g + R_c.sum(dim=-1)

        return rewards
    
    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        self._compute_intermediate_values()

        # terminated: 当物体被完全抓取时终止
        terminated = self.success

        # time_out: 达到最大步数时终止
        time_out = self.episode_length_buf >= self.max_episode_length - 1

        return terminated, time_out

    def _reset_idx(self, env_ids: Sequence[int] | torch.Tensor | None):
        print("[INFO] Resetting environments")
        if env_ids is None:
            env_ids = self.hand._ALL_INDICES
        # reset articulation and rigid body attributes
        super()._reset_idx(env_ids)

        self._create_markers()

        # initialize contact views
        self.object_contact_view.initialize()

        valid_env_ids = torch.where(self.Q1 > 0.05)[0]
        with open(self.cfg.valid_demo_path, 'w') as f:
            for env_id in valid_env_ids.tolist():
                f.write(f"{env_id}\n")
        self.Q1 = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)

        self._reset_assets(env_ids)

        self._compute_intermediate_values()

    def _reset_assets(self, env_ids: Sequence[int] | torch.Tensor | None = None):
        """ Reset assets in the environment. """
        # reset object to default state with env_origins offset
        object_default_state = self.object.data.default_root_state.clone()[env_ids]
        object_default_state[:, 0:3] += self.scene.env_origins[env_ids]
        object_default_state[:, 7:] = 0  # set velocities to zero
        self.object.write_root_pose_to_sim(object_default_state[:, :7], env_ids)
        self.object.write_root_velocity_to_sim(object_default_state[:, 7:], env_ids)

        # reset hand to default state without env_origins offset
        num_demos = self.dataset.shape[0]
        demo_indices = env_ids % num_demos
        if self.hand_type == "wrist_free":
            print("[DEBUG] Resetting wrist free hand")
            root_t = self.dataset[demo_indices, :3]
            root_r_euler = self.dataset[demo_indices, 3:6]
            roll, yaw, pitch = root_r_euler[:, 0], root_r_euler[:, 1], root_r_euler[:, 2]
            root_r = quat_from_euler_xyz(roll, yaw, pitch)
            root_state = torch.cat([root_t, root_r, torch.zeros(len(env_ids), 6, device=self.device)], dim=1)
            self.hand.write_root_link_state_to_sim(root_state, env_ids)
            dof_pos = self.dataset[demo_indices, 6:]
            dof_vel = torch.zeros_like(dof_pos)
        elif self.hand_type == "wrist_D6":
            print("[DEBUG] Resetting D6 hand")
            dof_pos = self.dataset[demo_indices]
            d6_indices = self.actuated_dof_indices[:6]
            d6_trans = dof_pos[:, :3]  # 平移部分
            d6_rot = dof_pos[:, 3:6]  # 旋转部分
            local_angles = global_to_local_euler(d6_rot)
            d6_pos = torch.cat([d6_trans, local_angles], dim=1)
            dof_pos[:, d6_indices] = d6_pos
            dof_vel = torch.zeros_like(dof_pos)
        self.hand_prev_targets[env_ids] = dof_pos
        self.hand_curr_targets[env_ids] = dof_pos
        self.hand_dof_targets[env_ids] = dof_pos
        self.hand.set_joint_position_target(dof_pos, env_ids=env_ids)
        self.hand.write_joint_state_to_sim(dof_pos, dof_vel, env_ids=env_ids)

    def _compute_intermediate_values(self):
        # data for right hand
        self.fingertip_pos = self.hand.data.body_pos_w[:, self.finger_bodies]
        self.fingertip_rot = self.hand.data.body_quat_w[:, self.finger_bodies]
        self.fingertip_pos -= self.scene.env_origins.repeat((1, self.num_fingertips)).reshape(
            self.num_envs, self.num_fingertips, 3
        )
        self.fingertip_velocities = self.hand.data.body_vel_w[:, self.finger_bodies]

        self.hand_bodies_pos = self.hand.data.body_pos_w

        self.hand_dof_pos = self.hand.data.joint_pos
        self.hand_dof_vel = self.hand.data.joint_vel

        # data for object
        self.object_pos = self.object.data.root_pos_w - self.scene.env_origins
        self.object_rot = self.object.data.root_quat_w
        self.object_velocities = self.object.data.root_vel_w
        self.object_linvel = self.object.data.root_lin_vel_w
        self.object_angvel = self.object.data.root_ang_vel_w

        # HCO
        env_ids = np.arange(self.num_envs, dtype=int)
        # map hand bodies to object coordinate system
        object_rot_conjugate = quat_conjugate(self.object_rot)
        body_pos_world = self.hand_bodies_pos
        relative_pos = body_pos_world - self.object_pos.unsqueeze(1)
        body_pos_local = rotate_points(relative_pos, object_rot_conjugate)
        normalized_pos = (body_pos_local - self.sample_mean_bound) / self.sample_scale
        # apply LPI one by one 
        for env_id in env_ids:
            with torch.enable_grad():
                input_points_3d = normalized_pos[env_id].unsqueeze(0).clone().detach().requires_grad_(True)
                # print(f"[DEBUG] input_points_3d shape: {input_points_3d.shape}; self.center.shape: {self.center.shape}")
                _, local_sdf, local_grad_normal = self.lpi(input_points_3d, self.center)
            self.local_sdf[env_id] = local_sdf
            self.local_grad_normal[env_id] = local_grad_normal.squeeze(1)
        # # apply LPI in batch (LPI does not support batch inference yet)
        # with torch.enable_grad():
        #     input_points_3d = normalized_pos.clone().detach().requires_grad_(True)  # [num_envs, num_points, 3]
        #     centers = self.center.repeat(self.num_envs, 1, 1)  # [num_envs, PATTERN_NUM, 3]
        #     print(f"[DEBUG] input_points_3d shape: {input_points_3d.shape}; centers.shape: {centers.shape}")
        #     _, local_sdf, local_grad_normal = self.lpi(input_points_3d, centers)
        
        # 更新 local_sdf 和 local_grad_normal
        # self.local_sdf[env_ids] = local_sdf
        # self.local_grad_normal[env_ids] = local_grad_normal.squeeze(1)

        # OCO
        iso_value, sdf_values = self._compute_iso_value()
        self.iso_value = iso_value
        self.hand_bodies_2_iso_surface = torch.abs(sdf_values - iso_value.unsqueeze(-1))
        
        # TEST
    
    def _compute_traditional_q1(self):
        Q1 = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        mu = 0.5
        FORCE_THRESHOLD = 1e-5
        disturbance_directions = torch.tensor([
            [ 1, 0, 0, 0, 0, 0],   # +x force
            [-1, 0, 0, 0, 0, 0],  # -x force
            [0,  1, 0, 0, 0, 0],   # +y force
            [0, -1, 0, 0, 0, 0],  # -y force
            [0, 0,  1, 0, 0, 0],   # +z force
            [0, 0, -1, 0, 0, 0],  # -z force
            [0, 0, 0,  1, 0, 0],   # +x torque
            [0, 0, 0, -1, 0, 0],  # -x torque
            [0, 0, 0, 0,  1, 0],   # +y torque
            [0, 0, 0, 0, -1, 0],  # -y torque
            [0, 0, 0, 0, 0,  1],   # +z torque
            [0, 0, 0, 0, 0, -1]   # -z torque
        ], dtype=torch.float, device=self.device)
        crossX = torch.tensor([[0,0,0], [0,0,-1], [0,1,0]], device=self.device)
        crossY = torch.tensor([[0,0,1], [0,0,0], [-1,0,0]], device=self.device)
        crossZ = torch.tensor([[0,-1,0], [1,0,0], [0,0,0]], device=self.device)

        normal_forces, points, normals, _, self.pair_contacts_count, pair_contacts_start_indices = self.object_contact_view.get_contact_force_data()
        """ 
        normal_forces: [num_envs * max_contacts, 1]
        points: [num_envs * max_contacts, 3]  
        normals: [num_envs * max_contacts, 3]
        pair_contacts_count: [num_envs, num_contact_bodies]
        pair_contacts_start_indices: [num_envs, num_contact_bodies]
        """
        # print(f"[DEBUG] normal_forces shape: {normal_forces.shape}; normal_forces: {normal_forces}")
        # print(f"[DEBUG] points shape: {points.shape}; points: {points}")
        # print(f"[DEBUG] pair_counts_count shape: {pair_contacts_count.shape}; pair_contacts_count: {pair_contacts_count}")
        # print(f"[DEBUG] pair_contacts_start_indices shape: {pair_contacts_start_indices.shape}; pair_contacts_start_indices: {pair_contacts_start_indices}")

        num_envs = self.num_envs
        max_contacts = points.shape[0] // num_envs
        n_contacts = self.pair_contacts_count.sum(dim=1)
        
        contact_positions = torch.zeros((num_envs, max_contacts, 3), dtype=torch.float, device=self.device)
        contact_normals = torch.zeros((num_envs, max_contacts, 3), dtype=torch.float, device=self.device)
        start_indices = torch.cat([torch.tensor([0], device=self.device),
                                   torch.cumsum(n_contacts, dim=0)])
        self.num_current_contacts = torch.zeros(num_envs, dtype=torch.int, device=self.device)
        mask = (torch.abs(normal_forces) >= FORCE_THRESHOLD).squeeze()

        for env_idx in range(num_envs):
            start = start_indices[env_idx]
            end = start + n_contacts[env_idx]

            env_mask = mask[start:end]

            selected_local_indices = torch.where(env_mask)[0][:max_contacts]
            selected_indices = start + selected_local_indices
            n_selected = selected_indices.shape[0]
            if n_selected > 0:
                contact_positions[env_idx, :n_selected] = points[selected_indices]
                contact_normals[env_idx, :n_selected] = normals[selected_indices]

            self.num_current_contacts[env_idx] = n_selected
        
        # 如果没有有效接触点，直接返回0
        if self.num_current_contacts.sum() == 0:
            print("[DEBUG] No valid contact points found, returning zero Q1.")
            return Q1
        
        valid_mask = torch.arange(max_contacts, device=self.device).unsqueeze(0) < self.num_current_contacts.unsqueeze(1)
        valid_mask = valid_mask.unsqueeze(-1).expand(-1, -1, 12)  # [num_envs, max_contacts, 12]
        
        # 2. 转换到物体坐标系
        object_pos = self.object_pos.unsqueeze(1)  # [num_envs, 1, 3]
        object_rot_conjugate = quat_conjugate(self.object_rot)  # [num_envs, 4]
        
        # 批量旋转点
        relative_pos = contact_positions - object_pos
        # print(f"[DEBUG] relative_pos: {relative_pos}")
        contact_positions_local = rotate_points(
            relative_pos, 
            object_rot_conjugate
        ).view(num_envs, max_contacts, 3)
        # print(f"[DEBUG] contact_positions_local: {contact_positions_local}")
        contact_normals_local = rotate_points(
            contact_normals,
            object_rot_conjugate
        ).view(num_envs, max_contacts, 3)
        # print(f"[DEBUG] contact_normals_local: {contact_normals_local}")
        # 3. 构建力到力矩的转换矩阵 [num_envs, max_contacts, 6, 3]
        # 叉乘矩阵: [num_envs, max_contacts, 3, 3]
        cross_mat = (
            contact_positions_local[..., 0].unsqueeze(-1).unsqueeze(-1) * crossX +
            contact_positions_local[..., 1].unsqueeze(-1).unsqueeze(-1) * crossY +
            contact_positions_local[..., 2].unsqueeze(-1).unsqueeze(-1) * crossZ
        )
        
        # 单位矩阵部分
        identity = torch.eye(3, device=self.device).repeat(num_envs, max_contacts, 1, 1)
        
        # 组合成力到力矩矩阵
        force2wrench = torch.cat([identity, cross_mat], dim=2)  # [num_envs, max_contacts, 6, 3]
        
        # 4. 计算法向和切向分量
        normals_expanded = contact_normals_local.unsqueeze(-1)  # [num_envs, max_contacts, 3, 1]
        force2wrench_n = torch.matmul(force2wrench, normals_expanded)  # [num_envs, max_contacts, 6, 1]
        
        # 切向分量 = 总分量 - 法向分量
        force2wrench_t = force2wrench - torch.matmul(
            force2wrench_n, contact_normals_local.unsqueeze(2)
        )  # [num_envs, max_contacts, 6, 3]
        
        # 5. 计算扰动力响应
        dist_dir = disturbance_directions.unsqueeze(0)  # [1, 1, 12, 6]
        
        # 法向响应
        w_perp = torch.matmul(
            dist_dir, 
            force2wrench_n  # [num_envs, max_contacts, 6, 1]
        ).squeeze(-1)  # [num_envs, max_contacts, 12]
        
        # 切向响应 (取范数)
        w_parallel_vec = torch.matmul(
            dist_dir, 
            force2wrench_t  # [num_envs, max_contacts, 6, 3]
        )  # [num_envs, max_contacts, 12, 3]
        w_para = torch.norm(w_parallel_vec, dim=-1)  # [num_envs, max_contacts, 12]

        # 6. 计算支撑值
        cond = w_perp * mu > w_para
        in_cone = w_perp + w_para**2 / (w_perp + 1e-8)  # 防止除零
        not_in_cone = torch.clamp(w_perp + mu * w_para, min=0)
        support = torch.where(cond, in_cone, not_in_cone) # [num_envs, max_contacts, 12]
        
        # 7. 处理无效接触点
        support_masked = support.clone()
        support_masked[~valid_mask] = -torch.inf # [num_envs, max_contacts, 12]
        
        # 8. 计算每个扰动方向的最大支撑值
        max_support_per_dir, _ = support_masked.max(dim=1)  # [num_envs, 12]
        
        # 9. 取所有方向的最小支撑值作为Q1
        min_support, _ = max_support_per_dir.min(dim=1)  # [num_envs]
        
        # 10. 处理无效环境
        min_support[min_support == -torch.inf] = 0
        Q1 = min_support
        
        return Q1
    
    def check_grasp_success(self):
        # self.success = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        # print(f"[DEBUG] num_current_contacts: {self.num_current_contacts}")
        # valid = (self.num_current_contacts >= 3) & (self.episode_length_buf > self.max_episode_length * 0.5)
        # valid_env_ids = torch.where(valid)[0]

        # if len(valid_env_ids) == 0:
        #     print("[DEBUG] No valid environments for success check.")
        #     return self.success

        # original_hand_pos = self.hand.data.joint_pos[valid_env_ids].clone()
        # original_hand_vel = self.hand.data.joint_vel[valid_env_ids].clone()
        # original_object_pos = self.object.data.root_pos_w[valid_env_ids].clone()

        # transZ_joint_idx = self.hand.joint_names.index("robot0_D6Joint_transZ")

        # # 应用新位置并执行物理模拟
        # lift_offset = 0.1
        # lift_steps = 160
        # lift_per_step = lift_offset / lift_steps
        # print(f"[DEBUG] Applying lift: {lift_offset} over {lift_steps} steps")
        # for step in range(lift_steps):
        #     current_lift = lift_per_step * (step + 1)
        #     self._apply_lift(valid_env_ids, current_lift)
        #     new_hand_pos = original_hand_pos.clone()
        #     new_hand_pos[:, transZ_joint_idx] += current_lift
        #     self.hand.write_joint_state_to_sim(
        #         new_hand_pos, original_hand_vel, env_ids=valid_env_ids
        #     )
        #     self.sim.step()
        
        # # 检测物体高度变化
        # new_object_pos = self.object.data.root_pos_w[valid_env_ids]
        # height_diff = new_object_pos[:, 2] - original_object_pos[:, 2]
        # followed = height_diff >= 0.015  # 物体至少上升1.5cm
        
        # # 恢复原始状态
        # self._reset_assets(valid_env_ids)
        # self.sim.step()  # 恢复状态后需要再执行一步

        # self.success[valid_env_ids] = followed
        """ an unreliable method """
        self.success = self.Q1 > self.cfg.Q1_success_threshold
        

    def _compute_iso_value(self):
        # map hand bodies to object coordinate system
        body_pos = self.hand_bodies_pos
        object_rot_conjugate = quat_conjugate(self.object_rot)
        vertices_relative = body_pos - self.object_pos.unsqueeze(1)
        
        vertices_local = rotate_points(vertices_relative, object_rot_conjugate)

        # map vertices to SDF grid coordinates
        vertices_normalized = (vertices_local - self.grid_min_bound) / (self.grid_max_bound - self.grid_min_bound)
        vertices_grid_coord = vertices_normalized * self.grid_size

        sdf_values = trilinear_interpolate(self.object_sdf_matrix, vertices_grid_coord)

        iso_value = sdf_values.min(dim=-1)[0]

        return iso_value, sdf_values
    
    def _create_markers(self):
        num_envs = self.num_envs
        env_spacing = self.cfg.scene.env_spacing
        
        # 计算每个环境的原点位置 (沿X轴排列)
        translations = np.zeros((4 * num_envs, 3))  # 每个环境4个标记 (原点 + XYZ轴)
        orientations = np.zeros((4 * num_envs, 4))  # 每个标记的四元数方向
        # 为每个环境设置标记位置
        for env_idx in range(num_envs):
            env_origin = self.scene.env_origins[env_idx].cpu().numpy()
            marker_pos = env_origin
            
            # 原点位置
            translations[4 * env_idx] = marker_pos
            orientations[4 * env_idx] = [1.0, 0.0, 0.0, 0.0]  # 原点标记的方向为单位四元数
            # 轴位置 (原点 + 半轴长度)
            translations[4 * env_idx + 1] = marker_pos + [0.25, 0.0, 0.0]  # X轴标记位置
            orientations[4 * env_idx + 1] = [0.707, 0.0, -0.707, 0.0]
            translations[4 * env_idx + 2] = marker_pos + [0.0, 0.25, 0.0]  # Y轴标记位置
            orientations[4 * env_idx + 2] = [0.707, 0.707, 0.0, 0.0]
            translations[4 * env_idx + 3] = marker_pos + [0.0, 0.0, 0.25]  # Z轴标记位置
            orientations[4 * env_idx + 3] = [1.0, 0.0, 0.0, 0.0]  # Z轴标记的方向为单位四元数
        
        # 设置标记类型索引 [0=原点, 1=X轴, 2=Y轴, 3=Z轴]
        marker_indices = np.array(
            [0, 1, 2, 3] * num_envs,
            dtype=np.int32
        )
        # 可视化所有标记
        self.axes_markers.visualize(
            translations=translations,
            orientations=orientations,
            marker_indices=marker_indices
        )

    def print_body_positions(self, body_names, env_positions, num_envs: int | None = None):
        """
        打印身体部位名称及其对应的环境位置坐标，按行显示。
        
        参数:
            body_names (list): 身体部位名称列表
            env_positions (torch.Tensor): 形状为 (num_envs, num_bodies, 3) 的张量，表示每个环境中的身体部位坐标
        """
        if num_envs is None:
            num_envs = env_positions.shape[0]  # 环境数量
        num_bodies = len(body_names)       # 身体部位数量
        
        print("[DEBUG] Body Names and Positions:")
        for env_idx in range(num_envs):
            print(f"Environment {env_idx}:")
            for body_idx in range(num_bodies):
                # 获取当前身体部位的名称和坐标
                body_name = body_names[body_idx]
                pos = env_positions[env_idx, body_idx].cpu().numpy()  # 转换为 numpy 数组以便格式化输出
                # 按行打印，坐标保留 4 位小数
                print(f"  {body_name}: [x: {pos[0]:.4f}, y: {pos[1]:.4f}, z: {pos[2]:.4f}]")   

    def print_joint_poses(self, joint_names, joint_pos, num_envs: int | None = None):
        if num_envs is None:
            num_envs = joint_pos.shape[0]
        for env_idx in range(num_envs):
            print(f"[DEBUG] env {env_idx} joint poses: ")
            for joint_idx in range(len(joint_names)):
                joint_name = joint_names[joint_idx]
                pos = joint_pos[env_idx, joint_idx].item()
                print(f"  {joint_name}: {pos:.4f}")

@torch.jit.script
def scale(x, lower, upper):
    return 0.5 * (x + 1.0) * (upper - lower) + lower


@torch.jit.script
def unscale(x, lower, upper):
    return (2.0 * x - upper - lower) / (upper - lower)


@torch.jit.script
def randomize_rotation(rand0, rand1, x_unit_tensor, y_unit_tensor):
    return quat_mul(
        quat_from_angle_axis(rand0 * np.pi, x_unit_tensor), quat_from_angle_axis(rand1 * np.pi, y_unit_tensor)
    )

@torch.jit.script
def randomize_rotation_3D(rand0, rand1, rand2, x_unit_tensor, y_unit_tensor, z_unit_tensor):
    rot_x = quat_from_angle_axis(rand0 * np.pi, x_unit_tensor)
    rot_y = quat_from_angle_axis(rand1 * np.pi, y_unit_tensor)
    rot_z = quat_from_angle_axis(rand2 * np.pi, z_unit_tensor)
    return quat_mul(quat_mul(rot_x, rot_y), rot_z)

@torch.jit.script
def rotate_points(points: torch.Tensor, quat: torch.Tensor) -> torch.Tensor:
    is_single_env = points.dim() == 2
    if is_single_env:
        points = points.unsqueeze(0)  # 增加 batch 维度，变为 [1, num_points, 3]
    
    if quat.dim() == 1:
        quat = quat.unsqueeze(0)  # 增加 batch 维度，变为 [1, 4]

    num_points = points.shape[1]  # [num_envs, num_points, 3]
    quat = quat.unsqueeze(1).expand(-1, num_points, -1)  # [2, 4] -> [2, 1, 4] -> [2, 26, 4]
    p_quat = torch.cat([torch.zeros_like(points[..., :1]), points], dim=-1)  # [2, 26, 4]
    quat_conj = quat_conjugate(quat)  # [2, 26, 4]
    rotated = quat_mul(quat, quat_mul(p_quat, quat_conj))  # 均为 [2, 26, 4]
    result = rotated[..., 1:]

    if is_single_env:
        result = result.squeeze(0)
    return result

@torch.jit.script
def trilinear_interpolate(sdf_grid, points):
    grid_size = sdf_grid.shape[0]
    points = torch.clamp(points, 0, grid_size - 1 - 1e-6)
    x, y, z = points[..., 0], points[..., 1], points[..., 2]

    x0, y0, z0 = torch.floor(x).long(), torch.floor(y).long(), torch.floor(z).long()
    x1, y1, z1 = x0 + 1, y0 + 1, z0 + 1
    xd, yd, zd = x - x0.float(), y - y0.float(), z - z0.float()

    x0, x1 = torch.clamp(x0, 0, grid_size - 1), torch.clamp(x1, 0, grid_size - 1)
    y0, y1 = torch.clamp(y0, 0, grid_size - 1), torch.clamp(y1, 0, grid_size - 1)
    z0, z1 = torch.clamp(z0, 0, grid_size - 1), torch.clamp(z1, 0, grid_size - 1)

    c000 = sdf_grid[x0, y0, z0]
    c001 = sdf_grid[x0, y0, z1]
    c010 = sdf_grid[x0, y1, z0]
    c011 = sdf_grid[x0, y1, z1]
    c100 = sdf_grid[x1, y0, z0]
    c101 = sdf_grid[x1, y0, z1]
    c110 = sdf_grid[x1, y1, z0]
    c111 = sdf_grid[x1, y1, z1]

    c00 = c000 * (1 - xd) + c100 * xd
    c01 = c001 * (1 - xd) + c101 * xd
    c10 = c010 * (1 - xd) + c110 * xd
    c11 = c011 * (1 - xd) + c111 * xd
    c0 = c00 * (1 - yd) + c10 * yd
    c1 = c01 * (1 - yd) + c11 * yd
    sdf_values = c0 * (1 - zd) + c1 * zd

    return sdf_values

# @torch.jit.script
# def rotate_points(points: torch.Tensor, quat: torch.Tensor) -> torch.Tensor:
#     is_single_env = points.dim() == 2
#     if is_single_env:
#         points = points.unsqueeze(0)  # 增加 batch 维度，变为 [1, num_points, 3]
    
#     if quat.dim() == 1:
#         quat = quat.unsqueeze(0)  # 增加 batch 维度，变为 [1, 4]

#     num_points = points.shape[1]  # [num_envs, num_points, 3]
#     quat = quat.unsqueeze(1).expand(-1, num_points, -1)  # [2, 4] -> [2, 1, 4] -> [2, 26, 4]
#     p_quat = torch.cat([torch.zeros_like(points[..., :1]), points], dim=-1)  # [2, 26, 4]
#     quat_conj = quat_conjugate(quat)  # [2, 26, 4]
#     rotated = quat_mul(quat, quat_mul(p_quat, quat_conj))  # 均为 [2, 26, 4]
#     result = rotated[..., 1:]

#     if is_single_env:
#         result = result.squeeze(0)
#     return result

# def _compute_traditional_q1(self):
#         Q1 = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
#         mu = 0.5

#         # 预定义的扰动方向 (6个方向: ±x, ±y, ±z)
#         disturbance_directions = torch.tensor([
#             [1, 0, 0, 0, 0, 0],   # +x 力
#             [-1, 0, 0, 0, 0, 0],  # -x 力
#             [0, 1, 0, 0, 0, 0],   # +y 力
#             [0, -1, 0, 0, 0, 0],  # -y 力
#             [0, 0, 1, 0, 0, 0],   # +z 力
#             [0, 0, -1, 0, 0, 0],  # -z 力
#             [0, 0, 0, 1, 0, 0],   # +x 扭矩
#             [0, 0, 0, -1, 0, 0],  # -x 扭矩
#             [0, 0, 0, 0, 1, 0],   # +y 扭矩
#             [0, 0, 0, 0, -1, 0],  # -y 扭矩
#             [0, 0, 0, 0, 0, 1],   # +z 扭矩
#             [0, 0, 0, 0, 0, -1]   # -z 扭矩
#         ], dtype=torch.float, device=self.device)

#         self.num_current_contacts.zero_()
#         for env_idx in range(self.num_envs):
#             contact_view = self.object_contact_view[env_idx]
#             normal_forces, points, normals, _, pair_contacts_count, pair_contacts_start_indices = contact_view.get_contact_force_data()

#             contact_positions = []
#             contact_normals = []

#             for body_idx in range(self.num_contact_bodies):
#                 n_contacts = pair_contacts_count[0, body_idx].item()
#                 start_idx = pair_contacts_start_indices[0, body_idx].item()

#                 # filter contacts
#                 for i in range(start_idx, start_idx + n_contacts):
#                     try:
#                         if abs(normal_forces[i, 0]) < FORCE_THRESHOLD:
#                             # print(f"Skipping contact {i} with low force: {normal_forces[i, 0]}")
#                             continue
#                         else:
#                             self.num_current_contacts[env_idx] += 1

#                     except IndexError:
#                         print(f"IndexError: Skipping contact {i} due to truncated data. You may want to increase max_contacts_count")
#                         continue

#                     contact_positions.append(points[i])
#                     contact_normals.append(normals[i])
#             if not contact_positions:
#                 Q1[env_idx] = 0.0
#                 continue

#             contact_positions = torch.stack(contact_positions)
#             contact_normals = torch.stack(contact_normals)

#             # transform to object coordinate
#             object_pos = self.object_pos[env_idx]
#             object_rot = self.object_rot[env_idx]
#             object_rot_conjugate = quat_conjugate(object_rot)

#             relative_pos = contact_positions - object_pos.unsqueeze(0)
#             contact_positions_local = rotate_points(relative_pos, object_rot_conjugate)
#             contact_normals_local = rotate_points(contact_normals, object_rot_conjugate)

#             crossX = torch.tensor([[0,0,0], [0, 0, -1], [0, 1, 0]], dtype=torch.float, device=self.device)
#             crossY = torch.tensor([[0, 0, 1], [0, 0, 0], [-1, 0, 0]], dtype=torch.float, device=self.device)
#             crossZ = torch.tensor([[0, -1, 0], [1, 0, 0], [0, 0, 0]], dtype=torch.float, device=self.device)

#             # build force to wrench matrix
#             force2wrench = []
#             for pos, normal in zip(contact_positions_local, contact_normals_local):
#                 cross_mat = (pos[0] * crossX + pos[1] * crossY + pos[2] * crossZ)
#                 f2w = torch.cat([
#                     torch.eye(3, device=self.device),
#                     cross_mat
#                 ], dim=0)
#                 force2wrench.append(f2w) # [6, 3]
#             force2wrench = torch.stack(force2wrench) # [n_contacts, 6, 3]

#             n_expanded = contact_normals_local.unsqueeze(-1) # [n_contacts, 3, 1]
#             force2wrench_n = torch.matmul(force2wrench, n_expanded)
#             w_perp = torch.matmul(disturbance_directions.unsqueeze(0), force2wrench_n)
#             w_perp = w_perp.squeeze(-1)

#             force2wrench_tangent = force2wrench - torch.matmul(
#                 force2wrench_n, contact_normals_local.unsqueeze(1)
#             )   
#             w_parallel = torch.matmul(disturbance_directions.unsqueeze(0), force2wrench_tangent)
#             w_parallel = torch.norm(w_parallel, dim=-1)

#             cond = w_perp * mu > w_parallel
#             in_cone = w_perp + w_parallel**2 / w_perp
#             not_in_cone = torch.clamp(w_perp + mu * w_parallel, min=0)
#             support = torch.where(cond, in_cone, not_in_cone)

#             max_support_per_contact, _ = torch.max(support, dim=0)

#             min_support, _ = torch.min(max_support_per_contact, dim=0)
#             Q1[env_idx] = min_support.item()

#         return Q1