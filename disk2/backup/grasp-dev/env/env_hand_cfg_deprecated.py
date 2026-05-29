import math

from typing import Optional, Literal
import numpy as np
import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ModifierCfg
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewardTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass
from reward_utils import *
from observation_utils import *
from utils import palm_idx

from utils import *

@configclass
class GraspSceneCfg(InteractiveSceneCfg):
    """ Configuration for the hand scene. """
    
    # ground plane
    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(size=(100.0, 100.0)),
    )

    # lights
    dome_lights = AssetBaseCfg(
        prim_path="/World/DomeLight",
        spawn=sim_utils.DomeLightCfg(
            color=(0.9, 0.9, 0.9), 
            intensity=500.0
        )
    )

    # hand
    hand_model = ArticulationCfg(
        prim_path="/World/hand",
        spawn=sim_utils.UsdFileCfg(
            usd_path="",
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                rigit_body_enabled=True,
            )
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.5),
            rot=(1.0, 0.0, 0.0, 0.0),
            joint_pos=[0.0] * 51,
            joint_vel=[0.0] * 51
        ),
        fix_base=False
    )
@configclass
class ActionsCfg:

    pass

@configclass
class ObservationsCfg:
    """ Action specifications for the MDP """
    
    class GraspObsGroupCfg(ObsGroup):
        def __init__(self, concatenate_terms: bool = False, enable_corruption: bool = False, history_length: int = 0, flatten_history_dim: bool = False):
            self.concatenate_terms = concatenate_terms
            self.enable_corruption = enable_corruption
            self.history_length = history_length
            self.flatten_history_dim = flatten_history_dim

        palm_contact_dist = ObsTerm(
            func=get_palm_contact_distance,
            noise=None,
            clip=None,
            scale=1.0,
            history_length=0,
            params={},
        )

        palm_contact_normal = ObsTerm(
            func=get_palm_contact_normal,
            noise=None,
            clip=None,
            scale=1.0,
            history_length=0,
            params={},
        )

        hand_joint_pose = ObsTerm(
            func=get_hand_joint_pose,
            noise=None,
            clip=None,
            scale=1.0,
            history_length=0,
            params={},
        )

        mano_params = ObsTerm(
            func=get_mano_params,
            noise=None,
            clip=None,
            scale=1.0,
            history_length=0,
            params={},
        )

        local_sdf = ObsTerm(
            func=get_local_sdf,
            noise=None,
            clip=None,
            scale=1.0,
            history_length=0,
            params={},
        )

        local_grad_norm = ObsTerm(
            func=get_local_grad_norm,
            noise=None,
            clip=None,
            scale=1.0,
            history_length=0,
            params={},
        )


@configclass
class EventCfg:
    pass

@configclass
class RewardsCfg:
    """Configuration for reward computation in the MANO dexterous hand grasping environment."""
    
    # Reward terms
    rank = RewardTerm(
        func=compute_rank_reward,
        weight=1.0,
        params={"eye_scale": 0.01}
    )
    """Reward term for grasp matrix rank."""
    
    net_wrench = RewardTerm(
        func=compute_net_wrench_reward,
        weight=1.0,
        params={"torque_scale": 0.001}
    )
    """Reward term for net wrench."""
    
    distance = RewardTerm(
        func=compute_distance_reward,
        weight=1.0,
        params={"func_dis": "l2", "dis_norm": 0.01}
    )
    """Reward term for contact distance."""
    
    tip_distance = RewardTerm(
        func=compute_tip_distance_reward,
        weight=1.0
    )
    """Reward term for fingertip contact distance."""
    
    normal = RewardTerm(
        func=compute_normal_reward,
        weight=1.0
    )
    """Reward term for hand normal alignment."""
    
    pose = RewardTerm(
        func=compute_pose_reward,
        weight=1.0
    )
    """Reward term for pose regularization."""
    
    penetration = RewardTerm(
        func=compute_penetration_reward,
        weight=1.0
    )
    """Reward term for penetration penalty."""
    
    region = RewardTerm(
        func=compute_region_reward,
        weight=1.0,
        params={"threshold": 0.01, "normalization": 1000.0}
    )
    """Reward term for region-based contact."""
    
    success = RewardTerm(
        func=compute_success_reward,
        weight=1.0,
        params={
            "only_dis": False,
            "dis_threshold": 0.02,
            "dis_reward_threshold": 3e-5,
            "func_dis": "l2",
            "dis_norm": 0.01,
            "r_succ": 10.0
        }
    )
    """Reward term for success conditions."""
    
    # Additional parameters
    reward_scaling: bool = True
    """Whether to apply running reward scaling."""
    
    def __post_init__(self):
        """Validate configuration parameters."""
        assert self.rank.weight >= 0, "rank weight must be non-negative"
        assert self.net_wrench.weight >= 0, "net_wrench weight must be non-negative"
        assert self.distance.weight >= 0, "distance weight must be non-negative"
        assert self.tip_distance.weight >= 0, "tip_distance weight must be non-negative"
        assert self.normal.weight >= 0, "normal weight must be non-negative"
        assert self.pose.weight >= 0, "pose weight must be non-negative"
        assert self.penetration.weight >= 0, "penetration weight must be non-negative"
        assert self.region.weight >= 0, "region weight must be non-negative"
        assert self.success.weight >= 0, "success weight must be non-negative"
        assert self.distance.params["dis_norm"] > 0, "dis_norm must be positive"
        assert self.region.params["threshold"] > 0, "region threshold must be positive"
        assert self.region.params["normalization"] > 0, "region normalization must be positive"
        assert self.success.params["dis_threshold"] > 0, "dis_threshold must be positive"
        assert self.success.params["dis_reward_threshold"] > 0, "dis_reward_threshold must be positive"

@configclass
class TerminationsCfg:
    """ Termination terms for the MDP """
    pass

@configclass
class GraspEnvCfg(ManagerBasedRLEnvCfg):

    rescale: float = 0.2
    succ_thres: float = 0.1
    use_pca: bool = True
    ncomps: int = 44
    local_sdf: bool = False
    lpi = None
    if use_pca:
        mano_space = ncomps + 3
    else:
        mano_space = 48

    action_shape = mano_space + 7
    observation_shape = 831 - 48 + mano_space

    if local_sdf:
        observation_shape += len(palm_idx) * 10 * 4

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

    region_reward: bool = False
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
    penetration_pinish: float = 0.1

    num_envs: int = 1
    """ Configuration for the hand grasping environment. """
    hand_articulation_model: ArticulationCfg = ArticulationCfg(
        
    )

    decimation: int = None

    episode_length_s: float = 100

    sim: SimulationCfg = sim_utils.SimulationCfg(
        dt=1e-5,
        device="cuda:0",
        gravity=(0.0, 0.0, 0.0),
    )
    
    scene: GraspSceneCfg = GraspSceneCfg(num_envs=num_envs)

    observations: ObservationsCfg = ObservationsCfg()

    actions: ActionsCfg = ActionsCfg()

    events: EventCfg = EventCfg()

    rewards: RewardsCfg = RewardsCfg()

    terminations: TerminationsCfg = TerminationsCfg()

    def __post_init__(self) -> None:
        """ Post initialization """
        self.decimation = 2
        
        