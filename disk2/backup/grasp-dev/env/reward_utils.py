import torch
import torch.nn.functional as F
from typing import Any
from utils import palm_idx, tip_idx, ray_triangle_intersection_distance

def compute_rank_reward(env: Any, eye_scale: float = 0.01) -> torch.Tensor:
    """Compute reward for grasp matrix rank."""
    grasp_matrix = env.model_state.contact_matrix[env.box_contact_inds][palm_idx].permute(1, 2, 0).reshape(6, -1)
    temp = torch.eye(6, device=env.device, dtype=torch.float32) * eye_scale
    temp = torch.matmul(grasp_matrix, grasp_matrix.transpose(0, 1)) - temp
    eigval = torch.linalg.eigh(temp)[0]
    rnev = F.relu(-eigval)
    return -torch.sum(rnev * rnev, dim=-1)

def compute_net_wrench_reward(env: Any, torque_scale: float = 0.001) -> torch.Tensor:
    """Compute reward for net wrench."""
    net_wrench = torch.matmul(
        env.model_state.contact_matrix[env.box_contact_inds][palm_idx],
        env.model_state.contact_world_n[env.box_contact_inds][palm_idx].unsqueeze(-1)
    )
    net_wrench[:, 3:] *= torque_scale
    net_wrench = net_wrench.mean(dim=0)
    return -(net_wrench * net_wrench).sum(dim=-1)

def compute_distance_reward(env: Any, func_dis: str, dis_norm: float) -> torch.Tensor:
    """Compute reward for contact distance."""
    dist = env.model_state.contact_world_dist[env.box_contact_inds][palm_idx]
    if func_dis == "exp":
        return -torch.mean(torch.exp(dist / dis_norm), dim=-1)
    elif func_dis == "l2":
        return -torch.mean(dist * dist, dim=-1)
    elif func_dis == "l1":
        return -torch.mean(dist.abs(), dim=-1)
    else:
        raise ValueError(f"Invalid func_dis: {func_dis}")

def compute_tip_distance_reward(env: Any) -> torch.Tensor:
    """Compute reward for fingertip contact distance."""
    return -torch.mean(env.model_state.contact_world_dist[env.box_contact_inds][tip_idx].abs(), dim=-1)

def compute_normal_reward(env: Any) -> torch.Tensor:
    """Compute reward for hand normal alignment."""
    from pytorch3d.structures import Meshes
    hand_mesh = Meshes(
        env.model_state.contact_world_pos[env.box_contact_inds].unsqueeze(0),
        env.mano_layer.th_faces.unsqueeze(0)
    )
    hand_normals = hand_mesh.verts_normals_packed()
    r_normal = 1 + torch.sum(
        hand_normals[palm_idx] * env.model_state.contact_world_n[env.box_contact_inds][palm_idx],
        dim=-1
    )
    return -torch.mean(torch.abs(r_normal), dim=-1)

def compute_pose_reward(env: Any) -> torch.Tensor:
    """Compute reward for pose regularization."""
    _, mano_q = env.current_pose
    return -torch.norm(mano_q, dim=-1)

def compute_penetration_reward(env: Any) -> torch.Tensor:
    """Compute reward for penetration penalty."""
    dist = env.model_state.contact_world_dist[env.box_contact_inds]
    return -torch.sum(F.relu(-dist), dim=-1)

def compute_region_reward(env: Any, threshold: float, normalization: float) -> torch.Tensor:
    """Compute reward for region-based contact."""
    ray_start = env.samples * 2.0
    ray_vector = env.sample_normals
    triangles = env.model_state.contact_world_pos[env.box_contact_inds][env.mano_layer.th_faces, :]
    distance = ray_triangle_intersection_distance(ray_start, ray_vector, triangles)
    return (distance < threshold).sum(dim=-1) / normalization

def timeout_check(env: Any) -> bool:
    if (env.succ_stage == None) and (env.steps >= env.max_steps):
        return True
    elif (env.succ_stage != None) and (env.steps >= env.succ_stage_max_steps[env.succ_stage]):
        return True 
    else:
        return False

def compute_success_reward(
    env: Any,
    only_dis: bool,
    r_dis: float,
    dis_threshold: float,
    dis_reward_threshold: float,
    func_dis: str,
    dis_norm: float
) -> torch.Tensor:
    """Compute success reward."""
    
    if only_dis:
        if env.model_state.contact_world_dist[env.box_contact_inds][palm_idx].abs().max() < 0.02 and -r_dis<3e-5:
            r_success = env.r_succ
        elif timeout_check(env):
            r_success = 0
        else:
            r_success = 0 
    else:
        success, r_success = env.success_check()
        if success:
            r_success = r_success
        elif timeout_check(env):
            r_success = r_success - 1
        else:
            r_success = r_success - 1

    return r_success