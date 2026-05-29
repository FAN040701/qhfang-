from typing import Tuple, Optional, Any, Union
from loguru import logger
from copy import deepcopy

from dataclasses import dataclass
from omegaconf import OmegaConf

import os, sys


@dataclass
class Env:
    name: str = 'FormClosureAutoResetEnv-v0'
    object_name: str = '009_gelatin_box'
    device: str = 'cuda'
    mano_path: str = '/apdcephfs/private_qihangfang/Data/fcdata/assets_mano'
    dataset: str = 'IBS'
    primitive_type: str = 'mesh_sdf'
    rescale: float = 0.2
    mesh_path: str = '/apdcephfs/share_1330077/qihangfang/Data/ibs'
    sdf_path: str = '/apdcephfs/share_1330077/qihangfang/Data/ibs'
    max_steps: int = 100
    #succ_thres: float = 5
    succ_thres: float = 0.1
    use_pca: bool = True
    ncomps: int = 44
    w_contact1: float = 0
    w_contact2: float = 0
    w_rank: float = 0.
    w_net: float = 1.
    w_dis: float = 1.
    w_tip: float = 1.
    w_normal: float = 0.01
    w_pose: float = 0
    w_penetration: float = 0.1
    r_succ: float = 300.
    local_sdf: bool = False
    region_reward: bool = False

    #w_rank: float = 1000.
    #w_net: float = 3.
    #w_dis: float = 1.
    #w_tip: float = 1.
    #w_normal: float = 0.01
    #w_pose: float = 0.01
    #w_penetration: float = 1.
    #r_succ: float = 300.


    contact_thres: float = 0.01
    pini_scale: float = 10.
    woleaky: bool = False
    func_dis: str = 'l1'
    vis: bool = False
    dis_norm: float = 10.
    use_sample: bool = False
    reward_scaling: bool = True
    reward_scaling_gamma: float = 0.99
    succ_stage: int = 0
    max_succ_stage: int = 0
    min_succ_thres: float = 0.
    max_succ_thres: float = -3.
    min_succ_max_steps: int = 100
    max_succ_max_steps: int = 100
    geometry_succ: bool = True
    clip_action: float = 0.05
    vis_worker: str = 'None'
    hacker_start: bool = True
    only_dis: bool = False
    physics: bool = False
    penetration_pinish: float = 0.

    train: bool=1

@dataclass
class Config:
    expr_id: str = 'test'
    seed: int = 3047
    cuda: bool = True
    cuda_deterministic: bool = True
    log_dir: str = '/apdcephfs/private_qihangfang/results/basic-2.9'
    save_dir: str = '/apdcephfs/private_qihangfang/results/basic-2.9'
    
    hacker_updates: int = 0

    env_name: str = 'FormClosureIBSISOLazyEnv'
    num_processes: int = 10
    num_steps: int = 500
    num_updates: int = 10000

    use_gae: bool = True
    gamma: float = 0.99
    gae_lambda: float = 0.95
    recurrent_policy: bool = False
    use_proper_time_limits: bool = False
    
    algo: str = 'ppo'
    clip_param: float = 0.2
    ppo_epoch: int = 4
    num_mini_batch: int = 10
    value_loss_coef: float = 0.5
    norm_loss_coef: float = 0
    entropy_coef: float = 0.001
    lr: float = 1e-5
    eps: float = 1e-5
    max_grad_norm: float = 0.5

    gail: bool = False
    gail_epoch: int = 4

    use_linear_lr_decay: bool = True
    
    save_interval: int = 100
    log_interval: int = 1
    eval_interval: int = 5

    env: Env = Env()
    
conf = OmegaConf.structured(Config)