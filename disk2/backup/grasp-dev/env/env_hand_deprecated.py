import torch
from isaaclab.managers import ManagerBaseRLEnv
from env.env_hand_cfg_deprecated import GraspEnvCfg

class GraspEnv(ManagerBaseRLEnv):
    def __init__(self, cfg: GraspEnvCfg, nun_envs: int = 1):
        super().__init__(cfg, num_envs=nun_envs)

    def reset(self, initial_pose=None):
        super().reset()
        self.steps = 0
        
        with torch.no_grad():
            if initial_pose is None:
                initial_pose = self.sample_initial_guess()
            self.current_pose = initial_pose