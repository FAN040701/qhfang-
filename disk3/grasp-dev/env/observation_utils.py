import torch
import numpy as np

def get_palm_contact_distance(env):
    return env.model_state.contact_world_dist[env.box_contact_inds][env.palm_idx].clone().reshape(-1)

def get_palm_contact_normal(env):
    return env.model_state.contact_world_n[env.box_contact_inds][env.palm_idx].clone().reshape(-1)

def get_hand_joint_pose(env):
    hand_q, _ = env.current_pose
    return hand_q.clone()

def get_mano_params(env):
    _, mano_q = env.current_pose
    return mano_q.clone().reshape(-1)

def get_local_sdf(env):
    if not hasattr(env, 'local_sdf') or not env.local_sdf:
        return torch.tensor([], device=env.device)
    contact_world_pos = env.model_state.contact_world_pos[env.box_contact_inds][env.palm_idx].detach() / 2.0
    palm_pos = (contact_world_pos - env.sample_mean_bound) / env.sample_scale
    palm_pos = palm_pos.unsqueeze(0)
    _, local_sdf, _ = env.lpi(palm_pos, env.center)
    local_sdf = local_sdf * 2.0 * env.sample_scale
    local_sdf = local_sdf[:, :, :10]
    return local_sdf.reshape(-1)

def get_local_grad_norm(env):
    if not hasattr(env, 'local_sdf') or not env.local_sdf:
        return torch.tensor([], device=env.device)
    contact_world_pos = env.model_state.contact_world_pos[env.box_contact_inds][env.palm_idx].detach() / 2.0
    palm_pos = (contact_world_pos - env.sample_mean_bound) / env.sample_scale
    palm_pos = palm_pos.unsqueeze(0)
    _, _, local_grad_norm = env.lpi(palm_pos, env.center)
    local_grad_norm = local_grad_norm[:, :, :10, :]
    return local_grad_norm.reshape(-1)