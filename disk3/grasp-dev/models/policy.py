import os, sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split

class GraspingPolicy(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(GraspingPolicy, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Linear(256, output_dim),
            # nn.Tanh(),
        )
    
    def forward(self, x):
        return self.net(x)

# class GraspingPolicy(nn.Module):
#     """
#     Dual-branch policy with learnable OCO gate.
#     output = main(other) + gate(oco) * oco_head(oco)
#     """

#     def __init__(self, main_dim: int, oco_dim: int, act_dim: int):
#         super().__init__()

#         # ==== Main branch (HCO + hand state) ====
#         self.main_net = nn.Sequential(
#             nn.Linear(main_dim, 512),
#             nn.LayerNorm(512),
#             nn.ReLU(),
#             nn.Linear(512, 512),
#             nn.LayerNorm(512),
#             nn.ReLU(),
#             nn.Linear(512, act_dim),
#         )

#         # ==== OCO branch ====
#         self.oco_feat = nn.Sequential(
#             nn.Linear(oco_dim, 256),
#             nn.LayerNorm(256),
#             nn.ReLU(),
#         )

#         self.oco_head = nn.Linear(256, act_dim)

#         self.oco_gate = nn.Sequential(
#             nn.Linear(256, act_dim),
#             nn.Sigmoid(),
#         )

#     def forward(self, main_feat: torch.Tensor, oco_feat: torch.Tensor):
#         """
#         hco_feat: (B, hco_dim)
#         oco_feat: (B, oco_dim)
#         """
#         main_out = self.main_net(main_feat)

#         oco_hidden = self.oco_feat(oco_feat)
#         oco_out = self.oco_head(oco_hidden)
#         gate = self.oco_gate(oco_hidden)

#         return main_out + gate * oco_out