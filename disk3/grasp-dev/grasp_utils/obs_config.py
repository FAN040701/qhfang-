"""
Observation dimensions configuration for the grasping task.
Centralized definition to avoid duplication and errors.
"""

# ============ Observation Dimensions ============
SDF_DIM = 24          # Signed distance field dimension
GRAD_DIM = 72         # Gradient dimension (3 * SDF_DIM)
HCO_DIM = SDF_DIM + GRAD_DIM  # Hand-centric observation dimension
OCO_DIM = 4000        # Object-centric observation dimension
HAND_DOF_DIM = 28     # Hand degrees of freedom

# ============ Derived Dimensions ============
MAIN_DIM = SDF_DIM + GRAD_DIM + HAND_DOF_DIM  # 124
OBS_DIM = SDF_DIM + GRAD_DIM + OCO_DIM + HAND_DOF_DIM  # 4124
ACT_DIM = 28          # Action dimension (same as HAND_DOF_DIM)

# ============ Index Ranges ============
SDF_START = 0
SDF_END = SDF_DIM

GRAD_START = SDF_END
GRAD_END = GRAD_START + GRAD_DIM

OCO_START = GRAD_END
OCO_END = OCO_START + OCO_DIM

HAND_START = OCO_END
HAND_END = HAND_START + HAND_DOF_DIM


def split_observation(obs):
    """
    Split observation tensor into components.
    
    Args:
        obs: Tensor of shape (..., OBS_DIM)
    
    Returns:
        dict with keys: 'sdf', 'grad', 'oco', 'hand_pose', 'main'
    """
    sdf = obs[..., SDF_START:SDF_END]
    grad = obs[..., GRAD_START:GRAD_END]
    hco = obs[..., SDF_START:GRAD_END]
    oco = obs[..., OCO_START:OCO_END]
    hand_pose = obs[..., HAND_START:HAND_END]
    
    import torch
    main = torch.cat([sdf, grad, hand_pose], dim=-1)
    
    return {
        'sdf': sdf,
        'grad': grad,
        'hco': hco,
        'oco': oco,
        'hand_pose': hand_pose,
        'main': main
    }
