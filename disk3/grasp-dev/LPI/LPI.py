# -*- coding: utf-8 -*-
"""
Created on Thu Jul 23 16:44:22 2020

@author: Administrator
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PATTERN_NUM=10
GAUSS_VALUE=1

def pair_distance(pred, gt):
    pred = pred.unsqueeze(1)
    gt = gt.unsqueeze(2)
    diff = (pred - gt)**2
    dist = torch.sqrt(torch.sum(diff, dim=3) + 1e-16)
    return dist

def safe_norm(x, epsilon=1e-12, dim=None):
  return torch.sqrt(torch.sum(x ** 2, dim=dim) + epsilon)


class LPI(nn.Module):
    def __init__(self):
        super(LPI, self).__init__()
        
        self.init_layer = nn.Linear(PATTERN_NUM, PATTERN_NUM)

        self.onehot_learn_layer = nn.Linear(PATTERN_NUM, 64)
        self.pc_layer = nn.Linear(3+64, 256)
        self.relu = nn.ReLU()

        self.decoder = []
        for i in range(8):
            layer = nn.Linear(256, 256)
            nn.init.normal_(layer.weight.data, std=np.sqrt(2) / np.sqrt(256))
            nn.init.constant_(layer.bias.data, val=0.0)
            self.decoder.append(layer)
            self.decoder.append(nn.ReLU())
        self.decoder = nn.Sequential(*self.decoder)

        # Note: in training, self.sdf_layer = nn.Linear(256, 1)
        self.sdf_layer = nn.Linear(256, PATTERN_NUM+1)
        nn.init.normal_(self.sdf_layer.weight.data, std=0.000001)
        nn.init.constant_(self.sdf_layer.bias.data, val=-0.5)

    def local_weight(self, local_id, latent_code, points_to_centers):
        abc = 128*128
        
        selected_index = local_id
        min_index = torch.argmin(points_to_centers, 1)   # BS, POINT_NUM
        index_with_selected_index = torch.where(min_index == selected_index)   # N, 2
        index_with_selected_index = index_with_selected_index[1].unsqueeze(0).unsqueeze(-1).repeat(1, 1, PATTERN_NUM)  # N, 1
        index_not_with_selected_index = torch.where(min_index != selected_index)
        index_not_with_selected_index = index_not_with_selected_index[1].unsqueeze(0).unsqueeze(-1).repeat(1, 1, PATTERN_NUM)

        updates = torch.gather(latent_code, 1, index_with_selected_index)    # BS, N, 100
        scatter = torch.zeros_like(latent_code).float().to(latent_code.device)
        scatter = scatter.scatter(1, index_with_selected_index, updates)
            
        updates_not = 0 * torch.gather(latent_code, 1, index_not_with_selected_index) + 9999
        scatter_not = torch.zeros_like(latent_code).float().to(latent_code.device)
        scatter_not = scatter_not.scatter(1, index_not_with_selected_index, updates_not) 
                

        weight = scatter + scatter_not

        return weight

    def forward(self, input_points_3d, center, local_id=None):
        init_latent_code = torch.diag(torch.ones(PATTERN_NUM)).to(input_points_3d.device) #100, 100
        init_latent_code = self.init_layer(init_latent_code) #100, 100
        mm = init_latent_code.unsqueeze(1).repeat(1,input_points_3d.shape[1],1) # 100, POINT_NUM, 100 
        mm = mm.unsqueeze(0)  #1, 100, 5000, 100 

        points_to_centers = pair_distance(input_points_3d, center) # latent code weight, add exp   BS, 100, POINT_NUM
        latent_code_weight = F.softmax(torch.exp(-points_to_centers/GAUSS_VALUE), 1) #[BS, PATTERN_NUM, POINT_NUM] BS, 100, POINT_NUM
        latent_code_weight = latent_code_weight.unsqueeze(-1).repeat(1, 1, 1, PATTERN_NUM) #[BS, PATTERN_NUM, POINT_NUM, LATENT_CODE_DIM]  BS, 100, POINT_NUM, 100
        if local_id == None:
            weights = torch.sum(latent_code_weight*mm, 1)   #   BS, POINT_NUM, 100   
        else:
            weights = (latent_code_weight*mm)[:, local_id, :, :]

        #if local_id == None:
        #    weights = latent_code
        #else:
        #    weights = self.local_weight(local_id, latent_code, points_to_centers)

        onehot_learned = self.onehot_learn_layer(weights)
        pc_one = torch.cat([input_points_3d, onehot_learned], dim=2)
        feature = self.relu(self.pc_layer(pc_one))
        feature = self.decoder(feature)

        sdf = self.sdf_layer(feature)
        #print('sdf',sdf)
        # grad = []
        # for i in range(PATTERN_NUM+1):
        #     grad.append(torch.autograd.grad(sdf[:, :, i], input_points_3d, torch.ones_like(sdf[:, :, i]), retain_graph=True)[0].unsqueeze(2))

        # grad = torch.cat(grad, dim=2)
        grad = torch.autograd.grad(sdf, input_points_3d, torch.ones_like(sdf), retain_graph=True)[0]
        
        #grad = torch.autograd.grad(sdf, input_points_3d, torch.ones_like(sdf), retain_graph=True)
        #print(len(grad), grad[0].shape)
        #print('grad',grad)
        normal_p_lenght = safe_norm(grad, dim=-1).unsqueeze(-1)
        #print('normal_p_lenght',normal_p_lenght)
        grad_norm = grad/normal_p_lenght
        #print('grad_norm',grad_norm)
        
        """下方报错！"""
        # print(f"[DEBUG] input_points_3d.unsqueeze(2).shape: {input_points_3d[:, :, :3].unsqueeze(2).shape}; sdf.unsqueeze(-1).shape: {sdf.unsqueeze(-1).shape}; grad_norm.shape: {grad_norm.shape}")
        # grad_norm = grad_norm.unsqueeze(2)
        g_points = input_points_3d[:, :, :3].unsqueeze(2) - sdf.unsqueeze(-1) * grad_norm
        return g_points, sdf, grad_norm


    def local_sdf(self, input_points_3d, center):
        init_latent_code = torch.diag(torch.ones(PATTERN_NUM)).to(input_points_3d.device) #100, 100
        init_latent_code = self.init_layer(init_latent_code) #100, 100
        mm = init_latent_code.unsqueeze(1).repeat(1,input_points_3d.shape[1],1) # 100, POINT_NUM, 100 
        mm = mm.unsqueeze(0)  #1, 100, 5000, 100 

        points_to_centers = pair_distance(input_points_3d, center) # latent code weight, add exp   BS, 100, POINT_NUM
        latent_code_weight = F.softmax(torch.exp(-points_to_centers/GAUSS_VALUE), 1) #[BS, PATTERN_NUM, POINT_NUM] BS, 100, POINT_NUM
        latent_code_weight = latent_code_weight.unsqueeze(-1).repeat(1, 1, 1, PATTERN_NUM) #[BS, PATTERN_NUM, POINT_NUM, LATENT_CODE_DIM]  BS, PATTERN_NUM, POINT_NUM, PATTERN_NUM
        latent_code = latent_code_weight*mm
        part_id = torch.argmin(points_to_centers, 1).unsqueeze(1).unsqueeze(-1).repeat(1,1,1,PATTERN_NUM)  #BS, 1, POINT_NUM, PATTERN_NUM
        weights = torch.gather(latent_code, 1, part_id).squeeze(1)

        onehot_learned = self.onehot_learn_layer(weights)
        pc_one = torch.cat([input_points_3d, onehot_learned], dim=2)
        feature = self.relu(self.pc_layer(pc_one))
        feature = self.decoder(feature)

        sdf = self.sdf_layer(feature)
        #print('sdf',sdf)
        grad = torch.autograd.grad(sdf, input_points_3d, torch.ones_like(sdf), retain_graph=True)[0]
        #print('grad',grad)
        normal_p_lenght = safe_norm(grad, dim=-1).unsqueeze(-1)
        #print('normal_p_lenght',normal_p_lenght)
        grad_norm = grad/normal_p_lenght
        #print('grad_norm',grad_norm)

        g_points = input_points_3d[:, :, :3] - sdf * grad_norm
        return g_points, sdf, grad_norm
