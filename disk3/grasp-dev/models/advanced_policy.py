"""
ShadowHand Grasp Planning Networks with Multi-Modal Fusion

观测空间: 4124维
- hco (hand-centric observation): 124维 - 手部本体感知
- oco (object-centric observation): 4000维 - 点云 (假设是 N x 3 或 N x C 格式)

问题: 直接concat + MLP导致训练不稳定
原因:
1. 维度不平衡 (4000 >> 124)
2. 点云需要permutation invariant处理
3. 缺乏有效的跨模态交互

以下提供多种改进方案
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional


# =============================================================================
# 方案1: PointNet编码器 + 分层融合
# =============================================================================

class PointNetEncoder(nn.Module):
    """
    PointNet风格的点云编码器
    将无序点云编码为固定维度的全局特征
    """
    def __init__(self, input_dim: int = 3, output_dim: int = 256):
        super().__init__()
        # 逐点MLP
        self.conv1 = nn.Conv1d(input_dim, 64, 1)
        self.conv2 = nn.Conv1d(64, 128, 1)
        self.conv3 = nn.Conv1d(128, 256, 1)
        self.conv4 = nn.Conv1d(256, output_dim, 1)
        
        # 使用 LayerNorm 代替 BatchNorm，对点数维度归一化，更稳定
        # 注意: LayerNorm 作用于最后一个维度，所以这里在 N 维度上归一化
        self.ln1 = nn.LayerNorm(64)
        self.ln2 = nn.LayerNorm(128)
        self.ln3 = nn.LayerNorm(256)
        self.ln4 = nn.LayerNorm(output_dim)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, N, C) 点云，N是点数，C是特征维度(通常是3或6)
        Returns:
            (B, output_dim) 全局特征
        """
        x = x.transpose(1, 2)  # (B, C, N)
        
        # Conv1d: (B, C, N) -> LayerNorm 需要 (B, N, C)
        x = self.conv1(x).transpose(1, 2)  # (B, N, 64)
        x = F.relu(self.ln1(x)).transpose(1, 2)  # (B, 64, N)
        
        x = self.conv2(x).transpose(1, 2)  # (B, N, 128)
        x = F.relu(self.ln2(x)).transpose(1, 2)  # (B, 128, N)
        
        x = self.conv3(x).transpose(1, 2)  # (B, N, 256)
        x = F.relu(self.ln3(x)).transpose(1, 2)  # (B, 256, N)
        
        x = self.conv4(x).transpose(1, 2)  # (B, N, output_dim)
        x = F.relu(self.ln4(x))  # (B, N, output_dim)
        
        # Max pooling实现permutation invariance
        x_max = torch.max(x, dim=1)[0]  # (B, output_dim)
        x_avg = torch.mean(x, dim=1)
        return x_max + x_avg


class GraspNetV1(nn.Module):
    """
    方案1: 分离编码 + 层次融合
    
    思路:
    - 用PointNet单独编码点云到低维空间
    - 用MLP单独编码手部状态
    - 两个编码映射到相同维度后融合
    """
    def __init__(
        self,
        hco_dim: int = 124,
        oco_points: int = 1000,  # 假设4000 = 1000点 x 4特征 或 调整
        oco_feat_dim: int = 4,
        action_dim: int = 20,  # ShadowHand通常20DoF
        hidden_dim: int = 256,
    ):
        super().__init__()
        
        # 手部状态编码器 - 映射到与点云特征相同维度
        self.hco_encoder = nn.Sequential(
            nn.Linear(hco_dim, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Linear(128, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )
        
        # 点云编码器
        self.oco_encoder = PointNetEncoder(
            input_dim=oco_feat_dim, 
            output_dim=hidden_dim
        )
        
        # 融合后的策略网络
        self.policy = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )
        
    def forward(self, hco: torch.Tensor, oco: torch.Tensor) -> torch.Tensor:
        """
        Args:
            hco: (B, 124) 手部状态
            oco: (B, N, C) 点云
        """
        h_feat = self.hco_encoder(hco)  # (B, hidden_dim)
        o_feat = self.oco_encoder(oco)  # (B, hidden_dim)
        
        # Concat融合
        fused = torch.cat([h_feat, o_feat], dim=-1)
        action = self.policy(fused)
        return action


# =============================================================================
# 方案2: 注意力融合 (推荐)
# =============================================================================

class CrossModalAttention(nn.Module):
    """
    跨模态注意力: 让手部状态query点云特征
    
    直觉: 手在抓取时，不同手指应该关注物体的不同部分
    """
    def __init__(self, query_dim: int, key_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.query_proj = nn.Linear(query_dim, hidden_dim)
        self.key_proj = nn.Linear(key_dim, hidden_dim)
        self.value_proj = nn.Linear(key_dim, hidden_dim)
        self.scale = hidden_dim ** -0.5
        
    def forward(self, query: torch.Tensor, key_value: torch.Tensor) -> torch.Tensor:
        """
        Args:
            query: (B, D_q) 手部状态作为query
            key_value: (B, N, D_k) 点云点作为key和value
        Returns:
            (B, hidden_dim) 注意力加权的点云特征
        """
        Q = self.query_proj(query).unsqueeze(1)  # (B, 1, H)
        K = self.key_proj(key_value)  # (B, N, H)
        V = self.value_proj(key_value)  # (B, N, H)
        
        attn = torch.softmax(torch.bmm(Q, K.transpose(1, 2)) * self.scale, dim=-1)
        out = torch.bmm(attn, V).squeeze(1)  # (B, H)
        return out


class GraspNetV2(nn.Module):
    """
    方案2: 跨模态注意力融合
    
    优势:
    - 手部状态可以"查询"物体的相关部分
    - 动态特征融合，而非静态concat
    - 可解释性更好（可以可视化attention）
    """
    def __init__(
        self,
        hco_dim: int = 124,
        oco_feat_dim: int = 4,
        action_dim: int = 20,
        hidden_dim: int = 256,
    ):
        super().__init__()
        
        # 手部状态编码
        self.hco_encoder = nn.Sequential(
            nn.Linear(hco_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )
        
        # 点云逐点编码
        self.point_encoder = nn.Sequential(
            nn.Linear(oco_feat_dim, 64),
            nn.ReLU(),
            nn.Linear(64, hidden_dim),
        )
        
        # 跨模态注意力
        self.cross_attn = CrossModalAttention(
            query_dim=hidden_dim,
            key_dim=hidden_dim,
            hidden_dim=hidden_dim,
        )
        
        # PointNet风格的全局特征（作为补充）
        self.global_pool = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        
        # 策略头
        self.policy = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )
        
    def forward(self, hco: torch.Tensor, oco: torch.Tensor) -> torch.Tensor:
        """
        Args:
            hco: (B, 124)
            oco: (B, N, C)
        """
        # 编码
        h_feat = self.hco_encoder(hco)  # (B, H)
        o_points = self.point_encoder(oco)  # (B, N, H)
        
        # 全局点云特征
        o_global = self.global_pool(o_points.max(dim=1)[0])  # (B, H)
        
        # 跨模态注意力: 手部状态关注点云
        cross_feat = self.cross_attn(h_feat, o_points)  # (B, H)
        
        # 融合三种特征
        fused = torch.cat([h_feat, o_global, cross_feat], dim=-1)
        action = self.policy(fused)
        return action


# =============================================================================
# 方案3: 特征调制 (FiLM风格)
# =============================================================================

class FiLMLayer(nn.Module):
    """
    Feature-wise Linear Modulation
    用一个模态的特征去调制另一个模态
    """
    def __init__(self, cond_dim: int, feat_dim: int):
        super().__init__()
        self.gamma_fc = nn.Linear(cond_dim, feat_dim)
        self.beta_fc = nn.Linear(cond_dim, feat_dim)
        
    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        gamma = self.gamma_fc(cond)
        beta = self.beta_fc(cond)
        return gamma * x + beta


class GraspNetV3(nn.Module):
    """
    方案3: FiLM条件调制
    
    思路: 用手部状态调制点云特征处理过程
    这样点云的编码是"手部状态感知"的
    """
    def __init__(
        self,
        hco_dim: int = 124,
        oco_feat_dim: int = 4,
        action_dim: int = 20,
        hidden_dim: int = 256,
    ):
        super().__init__()
        
        # 手部状态编码器
        self.hco_encoder = nn.Sequential(
            nn.Linear(hco_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )
        
        # 点云编码层
        self.point_fc1 = nn.Linear(oco_feat_dim, 64)
        self.point_fc2 = nn.Linear(64, 128)
        self.point_fc3 = nn.Linear(128, hidden_dim)
        
        # FiLM调制层
        self.film1 = FiLMLayer(hidden_dim, 64)
        self.film2 = FiLMLayer(hidden_dim, 128)
        self.film3 = FiLMLayer(hidden_dim, hidden_dim)
        
        # 策略网络
        self.policy = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )
        
    def forward(self, hco: torch.Tensor, oco: torch.Tensor) -> torch.Tensor:
        # 编码手部状态作为条件
        h_cond = self.hco_encoder(hco)  # (B, H)
        
        # FiLM条件化的点云编码
        x = self.point_fc1(oco)  # (B, N, 64)
        x = self.film1(x, h_cond.unsqueeze(1))
        x = F.relu(x)
        
        x = self.point_fc2(x)  # (B, N, 128)
        x = self.film2(x, h_cond.unsqueeze(1))
        x = F.relu(x)
        
        x = self.point_fc3(x)  # (B, N, H)
        x = self.film3(x, h_cond.unsqueeze(1))
        x = F.relu(x)
        
        # 全局池化
        o_feat = x.max(dim=1)[0]  # (B, H)
        
        # 融合
        fused = torch.cat([h_cond, o_feat], dim=-1)
        action = self.policy(fused)
        return action


# =============================================================================
# 方案4: 渐进式融合 + 残差连接 (适合模仿学习的稳定版本)
# =============================================================================

class GraspNetV4(nn.Module):
    """
    方案4: 渐进式多尺度融合
    
    obs dim: hco: 96
             oco: 4000
             hand pose: 28 (mixed with hco in the following code)
    解决问题:
    1. 先让hco分支学会基础策略（类似你60%的baseline）
    2. oco分支作为残差补充
    3. 训练时可以用loss权重或dropout控制两个分支

    @TODO: fusion gate: scalar -> vector; RELU -> GELU
    """
    def __init__(
        self,
        hco_dim: int = 96,
        oco_feat_dim: int = 4,
        hand_pose_dim = 28,
        action_dim: int = 20,
        hidden_dim: int = 256,
        oco_dropout: float = 0.2,  # 训练时随机drop点云分支
    ):
        super().__init__()
        self.oco_dropout = oco_dropout
        
        # ========== 主分支: 仅hco + hand_pose ==========
        input_dim = hco_dim + hand_pose_dim
        self.hco_branch = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )
        self.hco_policy = nn.Linear(hidden_dim, action_dim)
        
        # ========== 辅助分支: oco编码 ==========
        self.oco_encoder = PointNetEncoder(
            input_dim=oco_feat_dim,
            output_dim=hidden_dim
        )
        
        # ========== 融合残差 ==========
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )
        self.residual_policy = nn.Linear(hidden_dim, action_dim)
        
        # 可学习的融合权重
        # self.fusion_gate = nn.Parameter(torch.zeros(1))
        self.fusion_gate = nn.Parameter(torch.tensor(2.0))
        
    def forward(
        self, 
        hco: torch.Tensor, 
        oco: torch.Tensor,
        hand_pose: torch.Tensor,
        use_oco: bool = True,
    ) -> torch.Tensor:
        # 主分支
        if hand_pose is not None:
            hco = torch.cat([hco, hand_pose], dim=-1)
        h_feat = self.hco_branch(hco)
        base_action = self.hco_policy(h_feat)

        # 点云分支
        o_feat = self.oco_encoder(oco)

        # 融合残差
        fused = self.fusion(torch.cat([h_feat, o_feat], dim=-1))
        residual_action = self.residual_policy(fused)
        
        use_flag = float(use_oco)
            
        # 训练时随机drop oco分支，增强hco分支的鲁棒性
        if self.training and torch.rand(1).item() < self.oco_dropout:
            use_flag = 0.0
        
        residual_action = residual_action * use_flag
        
        # 门控融合
        gate = torch.sigmoid(self.fusion_gate)
        final_action = base_action + gate * residual_action
        
        return final_action


class GraspNetV4_SingleHead(nn.Module):
    """
    GraspNetV4 的单头版本：结构与 V4 完全对称，但融合后只有一个 policy 头。

    输入输出与 GraspNetV4 完全相同：
        hco:       (B, hco_dim)
        oco:       (B, N, oco_feat_dim)
        hand_pose: (B, hand_pose_dim)
        use_oco:   bool，推理时是否使用点云分支

    主要区别：
    - 删除 hco_policy / residual_policy / fusion_gate
    - 融合后接单一 policy 头
    - use_oco / oco_dropout 通过对 o_feat 直接置零实现
    """
    def __init__(
        self,
        hco_dim: int = 96,
        oco_feat_dim: int = 4,
        hand_pose_dim: int = 28,
        action_dim: int = 20,
        hidden_dim: int = 256,
        oco_dropout: float = 0.2,
    ):
        super().__init__()
        self.oco_dropout = oco_dropout

        input_dim = hco_dim + hand_pose_dim
        self.hco_branch = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )

        self.oco_encoder = PointNetEncoder(
            input_dim=oco_feat_dim,
            output_dim=hidden_dim,
        )

        # ========== 单头融合 ==========
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )
        self.policy = nn.Linear(hidden_dim, action_dim)

    def forward(
        self,
        hco: torch.Tensor,
        oco: torch.Tensor,
        hand_pose: torch.Tensor,
        use_oco: bool = True,
    ) -> torch.Tensor:
        # hco 分支
        if hand_pose is not None:
            hco = torch.cat([hco, hand_pose], dim=-1)
        h_feat = self.hco_branch(hco)

        # oco 分支
        o_feat = self.oco_encoder(oco)

        # use_oco / dropout 控制
        use_flag = float(use_oco)
        if self.training and torch.rand(1).item() < self.oco_dropout:
            use_flag = 0.0
        o_feat = o_feat * use_flag

        # 单头输出
        fused = self.fusion(torch.cat([h_feat, o_feat], dim=-1))
        action = self.policy(fused)
        return action


class GraspNetV4_HCO(nn.Module):
    """
    Ablation A: HCO + Hand Pose only
    """
    def __init__(
        self,
        hco_dim: int = 96,
        hand_pose_dim: int = 28,
        action_dim: int = 20,
        hidden_dim: int = 256,
    ):
        super().__init__()

        input_dim = hco_dim + hand_pose_dim

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )

        self.policy = nn.Linear(hidden_dim, action_dim)

    def forward(
        self,
        hco: torch.Tensor,
        hand_pose: torch.Tensor,
    ) -> torch.Tensor:
        x = torch.cat([hco, hand_pose], dim=-1)
        feat = self.encoder(x)
        action = self.policy(feat)
        return action

class GraspNetV4_OCO(nn.Module):
    """
    Ablation B: OCO + Hand Pose only
    """
    def __init__(
        self,
        oco_feat_dim: int = 4,
        hand_pose_dim: int = 28,
        action_dim: int = 20,
        hidden_dim: int = 256,
    ):
        super().__init__()

        self.oco_encoder = PointNetEncoder(
            input_dim=oco_feat_dim,
            output_dim=hidden_dim
        )

        self.hand_encoder = nn.Sequential(
            nn.Linear(hand_pose_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )

        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )

        self.policy = nn.Linear(hidden_dim, action_dim)

    def forward(
        self,
        oco: torch.Tensor,
        hand_pose: torch.Tensor,
    ) -> torch.Tensor:
        o_feat = self.oco_encoder(oco)
        h_feat = self.hand_encoder(hand_pose)

        fused = self.fusion(torch.cat([o_feat, h_feat], dim=-1))
        action = self.policy(fused)
        return action


class GraspNetV4_OCO_Strict(nn.Module):
    """
    Ablation B (Strict): OCO + Hand Pose only
    GraspNetV4的严格做减法版本：唯一区别是去掉hco输入，
    其余结构（双头+门控、2层hand_branch、fusion、residual）与V4完全一致。
    """
    def __init__(
        self,
        oco_feat_dim: int = 4,
        hand_pose_dim: int = 28,
        action_dim: int = 20,
        hidden_dim: int = 256,
    ):
        super().__init__()

        # ========== 主分支: 仅hand_pose，2层MLP，对应V4的hco_branch ==========
        self.hand_branch = nn.Sequential(
            nn.Linear(hand_pose_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )
        self.base_policy = nn.Linear(hidden_dim, action_dim)

        # ========== 辅助分支: oco编码，与V4完全相同 ==========
        self.oco_encoder = PointNetEncoder(
            input_dim=oco_feat_dim,
            output_dim=hidden_dim
        )

        # ========== 融合残差，与V4完全相同 ==========
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )
        self.residual_policy = nn.Linear(hidden_dim, action_dim)

        # 可学习的融合门控，与V4完全相同
        self.fusion_gate = nn.Parameter(torch.tensor(2.0))

    def forward(
        self,
        oco: torch.Tensor,
        hand_pose: torch.Tensor,
    ) -> torch.Tensor:
        # 主分支
        h_feat = self.hand_branch(hand_pose)
        base_action = self.base_policy(h_feat)

        # 点云分支
        o_feat = self.oco_encoder(oco)

        # 融合残差
        fused = self.fusion(torch.cat([h_feat, o_feat], dim=-1))
        residual_action = self.residual_policy(fused)

        # 门控融合
        gate = torch.sigmoid(self.fusion_gate)
        final_action = base_action + gate * residual_action

        return final_action


class GraspNetV4_OCO_MLP(nn.Module):
    """
    Ablation B Variant:
    OCO processed by >=3-layer MLP with flattened input
    Input OCO shape: (B, N, C)
    MLP input: (B, N*C)
    """
    def __init__(
        self,
        num_points: int,
        oco_feat_dim: int = 4,
        hand_pose_dim: int = 28,
        action_dim: int = 20,
        hidden_dim: int = 256,
    ):
        super().__init__()

        self.oco_input_dim = num_points * oco_feat_dim

        # ---- OCO Encoder (>=3 layer MLP) ----
        self.oco_encoder = nn.Sequential(
            nn.Linear(self.oco_input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),

            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),

            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )

        self.hand_encoder = nn.Sequential(
            nn.Linear(hand_pose_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )

        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )

        self.policy = nn.Linear(hidden_dim, action_dim)

    def forward(
        self,
        oco: torch.Tensor,        # (B, N, C)
        hand_pose: torch.Tensor, # (B, hand_pose_dim)
    ) -> torch.Tensor:

        B = oco.shape[0]
        oco = oco.reshape(B, -1)   # (B, N*C)

        o_feat = self.oco_encoder(oco)
        h_feat = self.hand_encoder(hand_pose)

        fused = self.fusion(torch.cat([o_feat, h_feat], dim=-1))
        action = self.policy(fused)

        return action

# =============================================================================
# 方案5: Transformer编码器 (适合更复杂的场景)
# =============================================================================

class PointTransformerEncoder(nn.Module):
    """简化版Point Transformer"""
    def __init__(self, input_dim: int, hidden_dim: int, num_heads: int = 4):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.self_attn = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
        self.norm = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_proj(x)
        attn_out, _ = self.self_attn(x, x, x)
        x = self.norm(x + attn_out)
        x = x + self.ffn(x)
        return x


class GraspNetV5(nn.Module):
    """
    方案5: Transformer风格的融合
    
    将手部状态作为特殊token，与点云一起做self-attention
    """
    def __init__(
        self,
        hco_dim: int = 124,
        oco_feat_dim: int = 4,
        action_dim: int = 20,
        hidden_dim: int = 256,
        num_heads: int = 4,
        num_layers: int = 2,
    ):
        super().__init__()
        
        # 投影到统一维度
        self.hco_proj = nn.Linear(hco_dim, hidden_dim)
        self.oco_proj = nn.Linear(oco_feat_dim, hidden_dim)
        
        # 可学习的位置编码
        self.hand_token = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)
        
        # Transformer层
        self.layers = nn.ModuleList([
            PointTransformerEncoder(hidden_dim, hidden_dim, num_heads)
            for _ in range(num_layers)
        ])
        
        # 策略头
        self.policy = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, action_dim),
        )
        
    def forward(self, hco: torch.Tensor, oco: torch.Tensor) -> torch.Tensor:
        B = hco.shape[0]
        
        # 编码
        h_token = self.hco_proj(hco).unsqueeze(1)  # (B, 1, H)
        h_token = h_token + self.hand_token.expand(B, -1, -1)
        
        o_tokens = self.oco_proj(oco)  # (B, N, H)
        
        # 拼接: [hand_token, point_tokens]
        tokens = torch.cat([h_token, o_tokens], dim=1)  # (B, 1+N, H)
        
        # Transformer编码
        for layer in self.layers:
            tokens = layer(tokens)
        
        # 用hand token的输出作为最终表示
        hand_feat = tokens[:, 0]  # (B, H)
        
        action = self.policy(hand_feat)
        return action


# =============================================================================
# 训练技巧
# =============================================================================

class GraspTrainingWrapper(nn.Module):
    """
    训练时的wrapper，包含一些稳定训练的技巧
    """
    def __init__(self, model: nn.Module, hco_dim: int = 124, oco_points: int = 1000, oco_feat_dim: int = 4):
        super().__init__()
        self.model = model
        self.hco_dim = hco_dim
        self.oco_points = oco_points
        self.oco_feat_dim = oco_feat_dim
        
        # 输入归一化（很重要！）
        self.hco_norm = nn.LayerNorm(hco_dim)
        self.oco_norm = nn.LayerNorm(oco_feat_dim)
        
    def preprocess_observation(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        将4124维观测分解为hco和oco
        
        Args:
            obs: (B, 4124) 完整观测
        Returns:
            hco: (B, 124)
            oco: (B, N, C) 点云
        """
        hco = obs[:, :self.hco_dim]  # (B, 124)
        oco_flat = obs[:, self.hco_dim:]  # (B, 4000)
        
        # 重塑点云: 假设4000 = 1000点 x 4特征
        # 或者根据你的实际格式调整
        oco = oco_flat.view(-1, self.oco_points, self.oco_feat_dim)  # (B, N, C)
        
        return hco, oco
    
    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        hco, oco = self.preprocess_observation(obs)
        
        # 归一化
        hco = self.hco_norm(hco)
        oco = self.oco_norm(oco)
        
        return self.model(hco, oco)


# =============================================================================
# 使用示例
# =============================================================================

def create_grasp_policy(
    version: str = "v4",
    hco_dim: int = 124,
    oco_points: int = 1000,
    oco_feat_dim: int = 4,
    action_dim: int = 20,
) -> nn.Module:
    """
    工厂函数创建抓取策略网络
    
    推荐:
    - v2: 跨模态注意力，可解释性好
    - v4: 渐进式融合，训练最稳定（推荐先尝试这个）
    """
    models = {
        "v1": GraspNetV1,
        "v2": GraspNetV2,
        "v3": GraspNetV3,
        "v4": GraspNetV4,
        "v5": GraspNetV5,
    }
    
    model_cls = models[version]
    model = model_cls(
        hco_dim=hco_dim,
        oco_feat_dim=oco_feat_dim,
        action_dim=action_dim,
    )
    
    return GraspTrainingWrapper(
        model=model,
        hco_dim=hco_dim,
        oco_points=oco_points,
        oco_feat_dim=oco_feat_dim,
    )


if __name__ == "__main__":
    # 测试
    batch_size = 32
    obs = torch.randn(batch_size, 4124)  # 完整观测
    
    for version in ["v1", "v2", "v3", "v4", "v5"]:
        policy = create_grasp_policy(version=version)
        action = policy(obs)
        print(f"GraspNet{version}: input {obs.shape} -> output {action.shape}")
        
        # 统计参数量
        num_params = sum(p.numel() for p in policy.parameters())
        print(f"  Parameters: {num_params:,}")