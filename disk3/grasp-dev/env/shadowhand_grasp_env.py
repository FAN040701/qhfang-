from __future__ import annotations

import numpy as np
import torch
from collections.abc import Sequence
from typing import Any

import isaacsim
from isaacsim.core.api.sensors import RigidContactView
import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, RigidObject
from isaaclab.envs import DirectRLEnv, DirectMARLEnv
from isaaclab.markers import VisualizationMarkers
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane
from isaaclab.sensors import ContactSensor
from isaaclab.utils.math import quat_conjugate, quat_from_angle_axis, quat_mul, sample_uniform, saturate
import isaaclab.utils.math as math_utils

from .shadowhand_grasp_env_cfg import ShadowHandGraspEnvCfg, ShadowHandGraspWristFreeEnvCfg, ShadowHandGraspWREnvCfg
from LPI.LPI import LPI
from grasp_utils.math_utils import global_to_local_euler, farthest_point_sampling
from grasp_utils.Directions import Directions


class ShadowHandGraspEnv(DirectRLEnv):
    cfg: ShadowHandGraspEnvCfg | ShadowHandGraspWristFreeEnvCfg | ShadowHandGraspWREnvCfg

    def __init__(self, cfg: ShadowHandGraspEnvCfg | ShadowHandGraspWristFreeEnvCfg | ShadowHandGraspWREnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        self.num_hand_dofs = self.hand.num_joints
        self.num_hand_bodies = self.hand.num_bodies
        self.num_hand_bodies_with_mesh = self.num_hand_bodies - 6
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
        # print("joint names:", self.hand.joint_names)
        self.actuated_dof_indices = list()
        for joint_name in cfg.actuated_joint_names:
            self.actuated_dof_indices.append(self.hand.joint_names.index(joint_name))
        self.actuated_dof_indices.sort()
        self.transZ_dof_index = 2

        # finger bodies
        # print("body names:", self.hand.data.body_names)
        self.body_start_idx = (num_d6_joints := 6)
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

        # hand pos data
        # self.dataset = self._load_dataset().to(self.device)
        self.demo_data = self.cfg.demo_tensor.to(dtype=torch.float, device=self.device)
        # object scales
        # self.object_scale = torch.tensor(np.load(self.cfg.object_scale_path, allow_pickle=True), dtype=torch.float, device=self.device) # (num_demos)
        self.object_scale = self.cfg.scale_tensor.to(dtype=torch.float, device=self.device)
        assert self.demo_data.shape[0] == self.object_scale.shape[0], "demo data and object scale should have the same number of samples"
        if hasattr(self.cfg, "demo_indices") and self.cfg.demo_indices is not None:
            self.object_scale = self.object_scale[self.cfg.demo_indices] # (num_envs)

        self.success = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        # Q1
        self.Q1 = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.default_dirs = torch.tensor([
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
        self.dirs = np.array(Directions(res=2).dirs)
        self.dirs = torch.tensor(self.dirs, dtype=torch.float, device=self.device)
        
        # HCO - samples
        sample = np.load(self.cfg.sample_path, allow_pickle=True).item()
        min_bound = torch.from_numpy(sample["min_bound"]).float().to(self.device)
        max_bound = torch.from_numpy(sample["max_bound"]).float().to(self.device)
        self.sample_mean_bound = (max_bound + min_bound) / 2
        self.sample_scale = (max_bound - self.sample_mean_bound).max() # (1,)
        self.center = torch.from_numpy(sample["center"]).float().to(self.device) # (PATTERN_NUM, 3)
        self.pattern_num = self.center.shape[0]
        # print("center:", self.center, " with shape:", self.center.shape, " and pattern_num:", self.pattern_num)

        self.center = self.center - self.sample_mean_bound.unsqueeze(0)
        self.center = self.center / self.sample_scale.unsqueeze(0)
        self.center = self.center.unsqueeze(0)
        self.center.requires_grad = True # (1, PATTERN_NUM, 3)

        self.sample_points = torch.from_numpy(sample["samples"]).float().to(self.device)
        self.sample_normals = torch.from_numpy(sample["normals"]).float().to(self.device)

        # HCO - LPI
        self.lpi = LPI()
        self.lpi = torch.load(self.cfg.lpi_path, map_location=self.device, weights_only=False)[0]
        self.lpi.to(self.device)
        self.lpi.eval()
        # print(f"[DEBUG]: self.lpi.sdf_layer: {self.lpi.sdf_layer}")

        # HCO - obs
        self.local_sdf = torch.zeros(
            (self.num_envs, self.num_hand_bodies_with_mesh, 1), dtype=torch.float, device=self.device
        ) # 
        self.local_grad_normal = torch.zeros(
            (self.num_envs, self.num_hand_bodies_with_mesh, 3), dtype=torch.float, device=self.device
        )

        # OCO - object sdf matrix
        sdf_data = np.load(self.cfg.object_sdf_matrix_path, allow_pickle=True)
        self.object_sdf_matrix = torch.from_numpy(sdf_data['sdf_volume']).float().to(self.device)
        self.grid_min_bound = torch.from_numpy(sdf_data['bb_min']).float().to(self.device) # bbox 左下角(坐标最小)
        self.grid_max_bound = torch.from_numpy(sdf_data['bb_max']).float().to(self.device) # bbox 右上角
        self.grid_size = int(sdf_data['grid_size'])
        
        self.iso_value = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.hand_bodies_2_iso_surface = torch.zeros(
            (self.num_envs, self.num_hand_bodies), dtype=torch.float, device=self.device
        )
        
        n_samples: int = self.cfg.n_oco_samples
        self.sample_idx = farthest_point_sampling(self.sample_points, n_samples)

    def _load_dataset(self):
        """ Deprecated: use extract_demo2 instead """
        with open(self.cfg.demo_path, "rb") as f:
            dataset = torch.load(f, weights_only=False)
            if not isinstance(dataset, torch.Tensor):
                raise TypeError(f"Expected dataset to be a tensor, got {type(dataset)}")
            if dataset.ndim != 2:
                raise ValueError(f"Expected dataset to be 2D, got {dataset.ndim}D with dimension: {dataset.shape}")
        
        if hasattr(self.cfg, "demo_indices") and self.cfg.demo_indices is not None:
            dataset = dataset[self.cfg.demo_indices] # (num_envs, dim)
        dataset[:, 3:6] = global_to_local_euler(dataset[:, 3:6])

        return dataset

    def _setup_scene(self):
        if isinstance(self.cfg, ShadowHandGraspWristFreeEnvCfg):
            # add hand, in-hand object
            self.hand = self.scene["robot"]
            self.object = self.scene["object"]
            self.contact_view = RigidContactView(**self.cfg.contact_view_cfg)

            # add ground plane
            spawn_ground_plane(prim_path="/World/ground", cfg=GroundPlaneCfg(), translation=(0, 0, -1.5))
            
            # add articulation to scene - we must register to scene to randomize with EventManager
            self.scene.articulations["robot"] = self.hand
            self.scene.rigid_objects["object"] = self.object
            self.scene.extras["contact_view"] = self.contact_view

            # add lights
            light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
            light_cfg.func("/World/Light", light_cfg)
            # test
            self.axes_markers = VisualizationMarkers(self.cfg.markers_cfg)
        elif isinstance(self.cfg, ShadowHandGraspWREnvCfg):
            self.hand = Articulation(self.cfg.robot_cfg)
            self.object = RigidObject(self.cfg.object_cfg)
            self.contact_view = RigidContactView(**self.cfg.contact_view_cfg)
            spawn_ground_plane(prim_path="/World/ground", cfg=GroundPlaneCfg(), translation=(0, 0, -1.5))
            self.scene.articulations["robot"] = self.hand
            self.scene.rigid_objects["object"] = self.object
            self.scene.extras["contact_view"] = self.contact_view
            light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
            light_cfg.func("/World/Light", light_cfg)
            self.axes_markers = VisualizationMarkers(self.cfg.markers_cfg)

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self.actions = actions

    def _apply_action(self) -> None:
        # hand target
        self.hand_curr_targets[:, self.actuated_dof_indices] = scale(
            self.actions,
            self.hand_dof_lower_limits[:, self.actuated_dof_indices],
            self.hand_dof_upper_limits[:, self.actuated_dof_indices],
        )
        if self.cfg.action_mode == "smooth":
            self.hand_curr_targets[:, self.actuated_dof_indices] = (
                self.cfg.act_moving_average * self.hand_curr_targets[:, self.actuated_dof_indices]
                + (1.0 - self.cfg.act_moving_average) * self.hand_prev_targets[:, self.actuated_dof_indices]
            )
            self.hand_curr_targets[:, self.actuated_dof_indices] = saturate(
                self.hand_curr_targets[:, self.actuated_dof_indices],
                self.hand_dof_lower_limits[:, self.actuated_dof_indices],
                self.hand_dof_upper_limits[:, self.actuated_dof_indices],
            )
            # print("[DEBUG] hand_curr_targets:", self.hand_curr_targets, " with hand_dof_indices:", self.actuated_dof_indices)

            # save current targets
            self.hand_prev_targets[:, self.actuated_dof_indices] = self.hand_curr_targets[
                :, self.actuated_dof_indices
            ]

            # set targets
            self.hand.set_joint_position_target(
                self.hand_curr_targets[:, self.actuated_dof_indices], joint_ids=self.actuated_dof_indices
            )
        else:
            self.hand.write_joint_position_to_sim(
                self.hand_curr_targets[:, self.actuated_dof_indices]
            )

    def _get_observations(self) -> dict[str, torch.Tensor]:
        obs = torch.cat(
                (   
                    # # hand pose
                    # # self.hand_dof_pos[:, self.actuated_dof_indices].view(self.num_envs, -1),
                    # ---- HCO ----
                    # (24)
                    self.local_sdf.view(self.num_envs, self.num_hand_bodies_with_mesh),
                    # (24 * 3)
                    self.local_grad_normal.view(self.num_envs, self.num_hand_bodies_with_mesh * 3),
                    # ---- OCO ----
                    # (n_samples * 4)
                    self.oco_matrix.view(self.num_envs, -1), # (num_envs, n_samples * 4)
                    # self.oco_matrix.view(self.num_envs, -1) + torch.randn_like(self.oco_matrix.view(self.num_envs, -1)) * 100,
                    # # (1)
                    # self.iso_value.view(self.num_envs, 1),
                    # # (24)
                    # self.hand_bodies_2_iso_surface,

                    # ---- TEST ----
                    # hand pose
                    self.hand_dof_pos[:, self.actuated_dof_indices].view(self.num_envs, -1),
                    # target pose
                    # self.dataset[:, self.actuated_dof_indices].view(self.num_envs, -1),
                ),
                dim=-1,
            )
        
        observations = {"policy": obs}
        return observations

    def _get_rewards(self) -> torch.Tensor:
        # compute R_g 
        self.Q1 = self._compute_traditional_q1(mode = "dense")
        # print(f"[DEBUG] Q1: {self.Q1}")

        R_g = torch.where(self.success, self.cfg.omega_s + self.cfg.omega_q * self.Q1, self.cfg.r_f + self.cfg.omega_q * self.Q1)

        # compute R_c
        R_c = torch.zeros_like(self.pair_contacts_count, dtype=torch.float, device=self.device) # [num_envs, num_contact_bodies]
        mask = self.pair_contacts_count >= self.cfg.delta_m
        R_c[mask] = torch.min(self.pair_contacts_count[mask], torch.tensor(self.cfg.eta, device=self.device))
                        
        rewards = R_g + R_c.sum(dim=-1)

        return rewards
    
    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        self._compute_intermediate_values()
        self._check_grasp_success()

        # terminated: never
        terminated = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        # time_out: 达到最大步数时终止
        time_out = self.episode_length_buf >= self.max_episode_length - 1

        return terminated, time_out

    def _reset_idx(self, env_ids: Sequence[int] | torch.Tensor | None):
        print("[INFO][ENV] Resetting environment indices:", env_ids, "; self.episode_length_buf:", self.episode_length_buf, "; self.max_episode_length:", self.max_episode_length)
        if env_ids is None:
            env_ids = self.hand._ALL_INDICES
        # reset articulation and rigid body attributes
        super()._reset_idx(env_ids)
        self._create_markers()
        self.success[env_ids] = False
        
        # initialize contact views
        self.contact_view.initialize()

        # reset object
        object_default_state = self.object.data.default_root_state.clone()[env_ids]
        if self.cfg.reset_add_noise:
            pos_noise = sample_uniform(-1.0, 1.0, (len(env_ids), 3), device=self.device)

            object_default_state[:, 0:3] = (
                object_default_state[:, 0:3] + self.cfg.reset_position_noise * pos_noise + self.scene.env_origins[env_ids]
            )

            rot_noise = sample_uniform(-1.0, 1.0, (len(env_ids), 3), device=self.device)  # noise for X, Y, Z rotation
            object_default_state[:, 3:7] = randomize_rotation(
                rot_noise[:, 0], rot_noise[:, 1], rot_noise[:, 2], 
                self.x_unit_tensor[env_ids], self.y_unit_tensor[env_ids], self.z_unit_tensor[env_ids]
            )

            object_default_state[:, 7:] = torch.zeros_like(self.object.data.default_root_state[env_ids, 7:])
        else:
            object_default_state[:, 0:3] += self.scene.env_origins[env_ids]
            object_default_state[:, 7:] = torch.zeros_like(self.object.data.default_root_state[env_ids, 7:])
        self.object.write_root_pose_to_sim(object_default_state[:, :7], env_ids)
        self.object.write_root_velocity_to_sim(object_default_state[:, 7:], env_ids)

        # reset hand
        delta_max = self.hand_dof_upper_limits[env_ids] - self.hand.data.default_joint_pos[env_ids]
        delta_min = self.hand_dof_lower_limits[env_ids] - self.hand.data.default_joint_pos[env_ids]

        dof_pos_noise = sample_uniform(-1.0, 1.0, (len(env_ids), self.num_hand_dofs), device=self.device)
        rand_delta = delta_min + (delta_max - delta_min) * 0.5 * dof_pos_noise
        dof_pos = self.hand.data.default_joint_pos[env_ids] + self.cfg.reset_dof_pos_noise * rand_delta

        dof_vel_noise = sample_uniform(-1.0, 1.0, (len(env_ids), self.num_hand_dofs), device=self.device)
        dof_vel = self.hand.data.default_joint_vel[env_ids] + self.cfg.reset_dof_vel_noise * dof_vel_noise

        self.hand_prev_targets[env_ids] = dof_pos
        self.hand_curr_targets[env_ids] = dof_pos
        self.hand_dof_targets[env_ids] = dof_pos

        self.hand.set_joint_position_target(dof_pos, env_ids=env_ids)
        self.hand.write_joint_state_to_sim(dof_pos, dof_vel, env_ids=env_ids)

        self._compute_intermediate_values()

    def _compute_intermediate_values(self):
        # data for right hand
        self.fingertip_pos = self.hand.data.body_pos_w[:, self.finger_bodies]
        self.fingertip_rot = self.hand.data.body_quat_w[:, self.finger_bodies]
        self.fingertip_pos -= self.scene.env_origins.repeat((1, self.num_fingertips)).reshape(
            self.num_envs, self.num_fingertips, 3
        )
        self.fingertip_velocities = self.hand.data.body_vel_w[:, self.finger_bodies]

        self.hand_bodies_pos = self.hand.data.body_pos_w[:, self.body_start_idx:] - self.scene.env_origins.unsqueeze(1)

        self.hand_dof_pos = self.hand.data.joint_pos
        self.hand_dof_vel = self.hand.data.joint_vel

        # data for object
        self.object_pos = self.object.data.root_pos_w - self.scene.env_origins
        self.object_rot = self.object.data.root_quat_w
        self.object_velocities = self.object.data.root_vel_w
        self.object_linvel = self.object.data.root_lin_vel_w
        self.object_angvel = self.object.data.root_ang_vel_w

        self.object_scale = self.object_scale[:self.num_envs].view(-1, 1).float() # (num_envs, 1)

        # HCO
        body_pos_local = rotate_2_object(self.hand_bodies_pos, self.object_pos, self.object_rot, self.object_scale, inv_scale=True)
        normalized_pos = (body_pos_local - self.sample_mean_bound) / self.sample_scale.unsqueeze(0)
        # apply LPI one by one 
        env_ids = np.arange(self.num_envs, dtype=int)
        with torch.enable_grad():
            for env_id in env_ids:
                input_points_3d = normalized_pos[env_id].unsqueeze(0).clone().detach().requires_grad_(True)
                _, local_sdf, local_grad_normal = self.lpi(input_points_3d, self.center) # local_sdf: (1, num_hand_bodies, 1)
                self.local_sdf[env_id] = local_sdf
                self.local_grad_normal[env_id] = local_grad_normal

        self.local_sdf = self.local_sdf * self.object_scale.view(-1, 1, 1)
        # debug_print_lpi(env_id=0, local_sdf=self.local_sdf, local_grad_normal=self.local_grad_normal)
        # apply LPI in batch
        """ LPI model does not support batch inference """
        # OCO
        # iso_value, sdf_values = self._compute_iso_value()
        # self.iso_value = iso_value
        # self.hand_bodies_2_iso_surface = torch.abs(sdf_values - iso_value.unsqueeze(-1))
        self._compute_oco(tau=0.01, eps=0.001, seed=42)
        # debug_print_oco(env_id=0, oco_matrix=self.oco_matrix, contact_only=True)
        
        # TEST

    def _compute_oco(self, tau: float, eps: float = 1e-3, seed: int = None):
        """
        Args:
            n_samples: number of points that form the isosurface
            tau: threshold to determine contact
            eps: threshold that determines whether a points is on the isosurface
        return: 
            oco_points: (num_envs, n_samples, 4), representing (x, y, z, contact_flag)
        """
        assert self.sample_points.shape[0] == self.sample_normals.shape[0], "sample points and normals should have the same number of points"
        n_pts = self.sample_points.shape[0]
        
        # ---- Step1: compute the real minimal sdf value ----
        d_ho = self._compute_iso_value() # (num_envs)
        # print(f"[DEBUG] d_ho: {d_ho}")

        # ---- Step2: sample from the isosurface
        # method 1. rejection sampling: find points that satisfy |sdf - d_ho| < eps (expected to be very bad)
        # oversample = n_samples * 50
        # q = torch.rand((self.num_envs, oversample, 3), device=self.device) * 2 - 1.0
        # sdf_q = self._query_sdf(q) # (num_envs, samples)
        # mask = torch.abs(sdf_q - d_ho.unsqueeze(-1)) < eps
        
        # samples: list = []
        # for env_id in range(self.num_envs):
        #     idx = torch.nonzero(mask[env_id], as_tuple=False).squeeze(-1)
        #     if idx.numel() >= n_samples:
        #         chosen = idx[torch.randperm(idx.numel(), device=self.device)[:n_samples]]
        #         env_samples = q[env_id, chosen]
        #     else:
        #         pad_num = n_samples - idx.numel()
        #         pad = torch.rand((pad_num, 3), device=self.device) * 2 - 1.0
        #         env_samples = torch.cat([q[env_id, idx]], dim=0)
        #     samples.append(env_samples)
        # isosurface = torch.stack(samples, dim=0)

        # method 2. using precalculated points and normals
        sampled_points = self.sample_points[self.sample_idx] # (num_envs, n_samples, 3)
        sampled_points = rotate_2_object(sampled_points, self.object_pos, self.object_rot, self.object_scale, scale=True)
        sampled_normals = self.sample_normals[self.sample_idx]
        sampled_normals = rotate_2_object(sampled_normals, self.object_pos, self.object_rot, self.object_scale)
        sampled_normals= math_utils.normalize(sampled_normals)

        d_expanded = d_ho.view(self.num_envs, 1, 1) # (num_envs, 1, 1)
        isosurface = sampled_points + (d_expanded * sampled_normals)

        # method 3. marching cubes

        # ---- Step3: compute contact flag
        body_pos_local = rotate_2_object(self.hand_bodies_pos, self.object_pos, self.object_rot, self.object_scale, False, False)
        diff = isosurface.unsqueeze(2) - body_pos_local.unsqueeze(1)
        dist = torch.norm(diff, dim=-1)
        min_dist, _ = dist.min(dim=-1) # (num_envs, n_samples)
        contact = (min_dist < tau).float().unsqueeze(-1)

        self.oco_matrix = torch.cat([isosurface, contact], dim=-1) # (num_envs, n_samples, 4)
    
    def _compute_traditional_q1(self, mu: float = 0.5, FORCE_THRESHOLD: float = 1e-5, mode = "axis"):
        Q1 = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        if mode == "axis":
            disturbance_directions = self.default_dirs
        elif mode == "dense":
            disturbance_directions = self.dirs
        n_dirs = disturbance_directions.size(dim=0)
        crossX = torch.tensor([[0,0,0], [0,0,-1], [0,1,0]], device=self.device)
        crossY = torch.tensor([[0,0,1], [0,0,0], [-1,0,0]], device=self.device)
        crossZ = torch.tensor([[0,-1,0], [1,0,0], [0,0,0]], device=self.device)

        normal_forces, points, normals, _, self.pair_contacts_count, pair_contacts_start_indices = self.contact_view.get_contact_force_data()
        """ 
        normal_forces: [num_envs * max_contacts, 1]
        points: [num_envs * max_contacts, 3]  
        normals: [num_envs * max_contacts, 3]
        pair_contacts_count: [num_envs, num_contact_bodies]
        pair_contacts_start_indices: [num_envs, num_contact_bodies]
        """
        # print(f"[DEBUG] pair_contacts_count: {self.pair_contacts_count}")

        num_envs = self.num_envs
        max_contacts = self.cfg.max_contact_per_env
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
        
        # debug("contact_positions", contact_positions.shape)
        # 如果没有有效接触点，直接返回0
        if self.num_current_contacts.sum() == 0:
            # print("[DEBUG] No valid contact points found, returning zero Q1.")
            return Q1
        
        contact_positions = contact_positions - self.scene.env_origins.unsqueeze(1)
        
        valid_mask = torch.arange(max_contacts, device=self.device).unsqueeze(0) < self.num_current_contacts.unsqueeze(1)
        valid_mask = valid_mask.unsqueeze(-1).expand(-1, -1, n_dirs)  # [num_envs, max_contacts, 12]
        
        # # 2. 转换到物体坐标系
        contact_positions_local = rotate_2_object(contact_positions, self.object_pos, self.object_rot)
        contact_normals_local = rotate_2_object(contact_normals, self.object_pos, self.object_rot)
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
    
    def _check_grasp_success(self, method: str = "Q1", mode: str = "once"):
        # self.success = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        # sufficient_contacts = self.num_current_contacts >= 3 # (indices, )
        # valid_env_ids = torch.where(sufficient_contacts)[0]

        # if len(valid_env_ids) == 0:
        #     return self.success

        # original_hand_pos = self.hand.data.joint_pos[valid_env_ids].clone()
        # original_hand_vel = self.hand.data.joint_vel[valid_env_ids].clone()
        # original_object_pos = self.object.data.root_pos_w[valid_env_ids].clone()
        # original_object_rot = self.object.data.root_quat_w[valid_env_ids].clone()
        # original_object_linvel = self.object.data.root_lin_vel_w[valid_env_ids].clone()
        # original_object_angvel = self.object.data.root_ang_vel_w[valid_env_ids].clone()

        # # 将手上移2cm（通过修改关节位置）
        # lift_offset = torch.tensor([0, 0, 0.02], device=self.device)
        # new_hand_pos = original_hand_pos.clone()
        
        # # 找到手掌根关节（假设是第一个关节）
        # transZ_joint_index = 2  # 根据您的关节结构调整
        # new_hand_pos[:, transZ_joint_index, 2] += lift_offset[2]

        # # 应用新位置并执行物理模拟
        # self.hand.write_joint_state_to_sim(new_hand_pos, original_hand_vel, env_ids=valid_env_ids)
        # self.sim.step()  # 关键：执行物理模拟
        
        # # 检测物体高度变化
        # new_object_pos = self.object.data.root_pos_w[valid_env_ids]
        # height_diff = new_object_pos[:, 2] - original_object_pos[:, 2]
        # followed = height_diff >= 0.015  # 物体至少上升1.5cm
        
        # # 恢复原始状态
        # self.hand.write_joint_state_to_sim(original_hand_pos, original_hand_vel, env_ids=valid_env_ids)
        # self.object.write_root_pose_to_sim(
        #     torch.cat([original_object_pos, original_object_rot], dim=-1),
        #     env_ids=valid_env_ids
        # )
        # self.object.write_root_velocity_to_sim(
        #     torch.cat([original_object_linvel, original_object_angvel], dim=-1),
        #     env_ids=valid_env_ids
        # )
        # self.sim.step()  # 恢复状态后需要再执行一步

        # self.success[valid_env_ids] = followed
        """ an unreliable method """
        if method == "Q1":
            if mode == "once":
                self.success = self.success | (self.Q1 >= self.cfg.Q1_success_threshold)
            else:
                self.success = self.Q1 >= self.cfg.Q1_success_threshold

    def _compute_iso_value(self):
        """ compute the real minimal sdf value (iso_value) """
        # map hand bodies to object coordinate system
        body_pos_local = rotate_2_object(self.hand_bodies_pos, self.object_pos, self.object_rot, self.object_scale, inv_scale=True) # (num_envs, n_hand_bodies, 3)

        grid_range = self.grid_max_bound - self.grid_min_bound

        # map vertices to SDF grid coordinates
        body_pos_normalized = (body_pos_local - self.grid_min_bound) / grid_range
        if (body_pos_normalized < 0).any() or (body_pos_normalized > 1).any():
            # print("[WARNING] Some query points are outside the precomputed SDF bounding box.")
            pass

        vertices_grid_coord = body_pos_normalized * (self.grid_size - 1) # range: [0, grid_size - 1]

        sdf_values = trilinear_interpolate(self.object_sdf_matrix, vertices_grid_coord) # [num_envs, n_hand_bodies]
        sdf_values = sdf_values * self.object_scale

        iso_value = sdf_values.min(dim=-1)[0]

        return iso_value
    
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

    def close(self):
        if not self._is_closed:
            if hasattr(self, "contact_view"):
                del self.contact_view
            if hasattr(self, "axes_markers"):
                del self.axes_markers
            if hasattr(self, "lpi"):
                del self.lpi
        super().close()
    
    def set_hand_state(self, joint_pos: torch.Tensor, joint_vel: torch.Tensor):
        """hand state can be set from outside. The changes will take effect immediately"""
        self.hand.write_joint_state_to_sim(joint_pos, joint_vel)
    
    def set_object_scale(self, scale: torch.Tensor):
        """ Allow dynamic setting of object scale. This is used to generate observations when building the dataset.
        Args:
            scale: (torch.Tensor): shape (num_envs,)
        """
        self.object_scale = scale.to(self.device).clone()

    def get_Q1(self):
        return self.Q1.clone()

    def reset_object_state(self):
        object_dafault_state = self.object.data.default_root_state.clone()
        object_dafault_state[:, 0:3] += self.scene.env_origins
        object_dafault_state[:, 7:] = torch.zeros_like(self.object.data.default_root_state[:, 7:])
        self.object.write_root_pose_to_sim(object_dafault_state[:, :7])
        self.object.write_root_velocity_to_sim(object_dafault_state[:, 7:])

@torch.jit.script
def scale(x, lower, upper):
    return 0.5 * (x + 1.0) * (upper - lower) + lower

@torch.jit.script
def unscale(x, lower, upper):
    return (2.0 * x - upper - lower) / (upper - lower)

@torch.jit.script
def randomize_rotation0(rand0, rand1, x_unit_tensor, y_unit_tensor):
    return quat_mul(
        quat_from_angle_axis(rand0 * np.pi, x_unit_tensor), quat_from_angle_axis(rand1 * np.pi, y_unit_tensor)
    )

@torch.jit.script
def randomize_rotation(rand0, rand1, rand2, x_unit_tensor, y_unit_tensor, z_unit_tensor):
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
def rotate_2_object(query_points: torch.Tensor, 
                    object_pos: torch.Tensor, 
                    object_rot: torch.Tensor, 
                    object_scale: torch.Tensor = torch.ones(1, 1), 
                    scale: bool=False, inv_scale: bool=False) -> torch.Tensor:
    """
    rotate query points to object local coordinate system
    Args:
        query_points: shape (num_envs, n_points, 3)
        object_pos: shape (num_envs, 3). Notice that in the env, object_pos is relative to sub-env origin, 
            so before calling this function, make sure to subtract env origin from query_points
        object_scale: shape (num_envs, 1)
    return:
        pos_local: shape (num_envs, n_points, 3)
    """
    object_rot_conj = quat_conjugate(object_rot)
    pos_relative = query_points - object_pos.unsqueeze(1)
    pos_local = rotate_points(pos_relative, object_rot_conj)
    assert not (inv_scale and scale), "inv_scale and scale cannot be True at the same time"
    if inv_scale:
        inverse_scale = 1.0 / object_scale.view(-1, 1, 1).float()
        pos_local = pos_local * inverse_scale
    elif scale:
        pos_local = pos_local * object_scale.view(-1, 1, 1).float()
    return pos_local

@torch.jit.script
def trilinear_interpolate(sdf_grid, points):
    """
    Note:
        If a query point lies outside the SDF grid range, the function will 
        automatically clamp it to the valid boundary instead of raising an error.
    """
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

def debug_print_lpi(env_id: int, local_sdf: torch.Tensor, local_grad_normal: torch.Tensor = None):
    """
    格式化输出 LPI 计算结果，方便调试。
    local_sdf: shape [num_envs, num_hand_bodies, pattern_num]
    local_grad_normal: shape [num_envs, num_hand_bodies, 3]
    """
    # 取单个 env
    sdf_env = local_sdf[env_id].cpu().detach().numpy()
    grad_env = local_grad_normal[env_id].cpu().detach().numpy()

    print(f"\n[DEBUG] LPI Output for env {env_id}")
    print(f"  local_sdf shape: {sdf_env.shape}, local_grad_normal shape: {grad_env.shape}")
    print("  -------------------------------------------------------")
    for body_idx in range(sdf_env.shape[0]):
        sdf_vals = ", ".join(f"{v: .4f}" for v in sdf_env[body_idx])
        grad_vals = f"({grad_env[body_idx][0]: .4f}, {grad_env[body_idx][1]: .4f}, {grad_env[body_idx][2]: .4f})"
        print(f"  Body[{body_idx:02d}]: SDF: [{sdf_vals}] | Grad {grad_vals}")
    print("  -------------------------------------------------------\n")

def debug_print_oco(env_id: int = None, oco_matrix: torch.Tensor = None, contact_only: bool = False):
    """
    格式化输出 OCO 计算结果
    oco_matrix: shape [num_envs, n_samples, 4], (x, y, z, contact_flag)
    """
    assert oco_matrix is not None, "oco_matrix cannot be None"
    num_envs = oco_matrix.shape[0]

    if env_id is None:
        env_ids = range(num_envs)
    else:
        env_ids = [env_id]

    for eid in env_ids:
        oco_env = oco_matrix[eid].cpu().detach().numpy()  # (n_samples, 4)
        contact_mask = oco_env[:, 3] > 0.5
        contact_count = int(contact_mask.sum())

        print(f"\n[DEBUG] OCO Output for env {eid}")
        print(f"  oco_matrix shape: {oco_env.shape}")
        print(f"  Contact points: {contact_count}/{oco_env.shape[0]}")
        print("  -------------------------------------------------------")

        for i, (x, y, z, contact) in enumerate(oco_env):
            if contact_only and contact <= 0.5:
                continue
            contact_str = "✔️" if contact > 0.5 else "✘"
            print(f"  Sample[{i:03d}]: (x={x: .4f}, y={y: .4f}, z={z: .4f}) | Contact: {contact_str}")

        print("  -------------------------------------------------------\n")

def debug(key: str, message: Any):
    print(f"[DEBUG] {key}: {message}")