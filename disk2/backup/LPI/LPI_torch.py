import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

""" pip install chamferdist """
from chamferdist import ChamferDistance as chamfer_dist
from torch.utils.tensorboard import SummaryWriter
import argparse
import numpy as np
import os
import open3d as o3d

chd = chamfer_dist()
chd = chd.to('cuda')


parser = argparse.ArgumentParser()
parser.add_argument('--train',action='store_true')
parser.add_argument('--object_name',type=str, required=True)
parser.add_argument('--pattern_num', type=int, default=10)
parser.add_argument('--batch_size', type=int, default=1)
parser.add_argument('--test_local', type=int, default=None)
parser.add_argument('--gauss_value', type=float, default=1.0)
a = parser.parse_args()



BS = a.batch_size
POINT_NUM = 5000
POINT_NUM_GT = 20000
PATTERN_NUM = a.pattern_num
GAUSS_VALUE = a.gauss_value
TEST_LOCAL = a.test_local
PATTERN_POINT_NUM = int(POINT_NUM / PATTERN_NUM)

TRAIN = a.train

def safe_norm(x, epsilon=1e-12, dim=None):
  return torch.sqrt(torch.sum(x ** 2, dim=dim) + epsilon)

def distance(pred, gt):
    pred = pred.unsqueeze(1)
    gt = gt.unsqueeze(2)
    diff = (pred - gt)**2
    dist = torch.sqrt(torch.sum(diff, dim=3) + 1e-16)
    return dist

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

        self.sdf_layer = nn.Linear(256, 1)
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

        points_to_centers = distance(input_points_3d, center) # latent code weight, add exp   BS, 100, POINT_NUM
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
        grad = torch.autograd.grad(sdf, input_points_3d, torch.ones_like(sdf), retain_graph=True)[0]
        
        #print('grad',grad)
        normal_p_lenght = safe_norm(grad, dim=-1).unsqueeze(-1)
        #print('normal_p_lenght',normal_p_lenght)
        grad_norm = grad/normal_p_lenght
        #print('grad_norm',grad_norm)

        g_points = input_points_3d[:, :, :3] - sdf * grad_norm
        return g_points, sdf, grad_norm


    def local_sdf(self, input_points_3d, center):
        init_latent_code = torch.diag(torch.ones(PATTERN_NUM)).to(input_points_3d.device) #100, 100
        init_latent_code = self.init_layer(init_latent_code) #100, 100
        mm = init_latent_code.unsqueeze(1).repeat(1,input_points_3d.shape[1],1) # 100, POINT_NUM, 100 
        mm = mm.unsqueeze(0)  #1, 100, 5000, 100 

        points_to_centers = distance(input_points_3d, center) # latent code weight, add exp   BS, 100, POINT_NUM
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


def test(scale, mean_bound, center, gt_points, local_sdf=False, local_id=None):

    x = torch.linspace(-1, 1, 32)
    y = torch.linspace(-1, 1, 32)
    z = torch.linspace(-1, 1, 32)
    input_points_2d_bs = []
    for i in x:
        for j in y:
            for k in z:
                input_points_2d_bs.append([i,j,k])
    input_points_2d_bs = torch.tensor(input_points_2d_bs).view((32,32,32,3)).to('cuda')
    input_points_2d_bs.requires_grad = True

    output_points = []

    for i in range(32):
        inputs = input_points_2d_bs[i].view(1, 32*32, 3)
        if not local_sdf:
            g_points, sdf, grad_norm = lpi(inputs, center, local_id)
        else:
            g_points, sdf, grad_norm = lpi.local_sdf(inputs, center)
        output_points.append(g_points)

    output_points = torch.cat(output_points, dim=1)

    #output_id = torch.ones(1, 32*32*32, 3).float().cuda() * 0.1 * local_id
    #output_id[:, :, 1] = 0
    #output_id[:, :, 2] = 1 - output_id[:, :, 2]
    #output = torch.cat([output_points, output_id], dim=-1)


    #print(output_points)
    #print(gt_points)

    dist1 = chd(output_points, gt_points, point_reduction=None, batch_reduction=None)  # [1, 5000]
    dist2 = chd(gt_points, output_points, point_reduction=None, batch_reduction=None)  # [1, 756]
    loss = dist1.mean(dim=-1) + dist2.mean(dim=-1)


    output_points = output_points * scale + mean_bound.unsqueeze(0).unsqueeze(0)

    np.savetxt('D:\\Internship\\2025_Spring\\test.txt', input_points_2d_bs.reshape(-1, 3).clone().detach().cpu().numpy())
    np.savetxt(f'D:\\Internship\\2025_Spring\\gene{local_id}.txt', output_points[0].clone().detach().cpu().numpy())
    np.savetxt('D:\\Internship\\2025_Spring\\gt.txt', gt_points[0].clone().detach().cpu().numpy())

    # visualize(output_points[0], gt_points[0])

    return loss, dist1, dist2

def visualize(g_points, gt_points_selected=None):
# Convert tensors to NumPy arrays and ensure correct shape and dtype
    g_points_np = g_points.clone().detach().cpu().numpy().reshape(-1, 3)

    if g_points_np.ndim != 2 or g_points_np.shape[1] != 3:
        raise ValueError(f"g_points must have shape (N, 3), but got {g_points_np.shape}")

    g_points_np = g_points_np.astype(np.float32)

    # Create Open3D point cloud for g_points
    pcd_gt = o3d.geometry.PointCloud()
    pcd_gt.points = o3d.utility.Vector3dVector(g_points_np)
    pcd_gt.paint_uniform_color([0, 0.8, 0])

    geometries = [pcd_gt]

    if gt_points_selected is not None:
        gt_points_selected_np = gt_points_selected.clone().detach().cpu().numpy().reshape(-1, 3)
        if gt_points_selected_np.ndim != 2 or gt_points_selected_np.shape[1] != 3:
            raise ValueError(f"gt_points_selected must have shape (N, 3), but got {gt_points_selected_np.shape}")
        
        gt_points_selected_np = gt_points_selected_np.astype(np.float32)
        pcd_centers = o3d.geometry.PointCloud()
        pcd_centers.points = o3d.utility.Vector3dVector(gt_points_selected_np)
        pcd_centers.paint_uniform_color([1, 0, 0])
        geometries.append(pcd_centers)

    # Visualize the point clouds
    o3d.visualization.draw_geometries(geometries)

if __name__ == "__main__":
    sample = np.load(f'D:\\Internship\\2025_Spring\\Data\\dexgraspnet\\{a.object_name}\\sample.npy', allow_pickle=True).item()
    #sample = np.load(f'/apdcephfs/private_qihangfang/Data/fcdata/ycb/{a.object_name}/google_16k/sample.npy', allow_pickle=True).item()
    
    min_bound = torch.from_numpy(sample['min_bound']).float().to('cuda')
    max_bound = torch.from_numpy(sample['max_bound']).float().to('cuda')
    mean_bound = (max_bound + min_bound) / 2
    scale = (max_bound - mean_bound).max()
        
    gt_points = torch.from_numpy(sample['samples']).float().to('cuda')
    #np.savetxt('/apdcephfs/private_qihangfang/gt.txt', gt_points.clone().detach().cpu().numpy())
    center = torch.from_numpy(sample['center']).float().to('cuda')
    
    gt_points = gt_points - mean_bound.unsqueeze(0)
    gt_points = gt_points / scale # Normalized, [-1, 1]
    center = center - mean_bound.unsqueeze(0)
    center = center / scale
    

    #normal = torch.from_numpy
    np.savetxt('D:\\Internship\\2025_Spring\\center.txt', center.clone().detach().cpu().numpy())
    #max_bound = mean_bound + scale
    #min_bound = mean_bound - scale

    lpi = LPI()    
    lpi = lpi.to('cuda')


    if TRAIN:
        try:
            os.makedirs(f'D:\\Internship\\2025_Spring\\lpi\\{a.object_name}l')
        except OSError:
            pass

        swriter = SummaryWriter(log_dir=f'D:\\Internship\\2025_Spring\\lpi\\{a.object_name}l\\summaries')    

        center = center.unsqueeze(0)
        center = torch.tile(center, [a.batch_size, 1, 1])
        center.requires_grad = True

        #scale = max_bound - min_bound
        #scale = scale.unsqueeze(0).unsqueeze(0)
        #scale = torch.tile(scale, [a.batch_size, POINT_NUM, 1])
        #min_bound = min_bound.unsqueeze(0).unsqueeze(0)
        #min_bound = torch.tile(min_bound, [a.batch_size, POINT_NUM, 1])
        gt_points = gt_points.unsqueeze(0)
        gt_points = torch.tile(gt_points, [a.batch_size, 1, 1])
        print("gt_points shape:", gt_points.shape)
        print("center shape:", center.shape)
        exit()

        optimizer = optim.Adam(lpi.parameters(), lr=0.00001)

        #inputs = torch.rand(a.batch_size, POINT_NUM, 1).float().cuda()
        #inputs = inputs * scale + min_bound
        #inputs.requires_grad=True

        """ train whole object """
        for i in range(10000):
            lpi.train()

            inputs = torch.rand(a.batch_size, POINT_NUM, 3).float().cuda()
            inputs = inputs * 2 - 1.0
            #inputs = inputs * scale + min_bound            
            inputs.requires_grad=True

            g_points, sdf, grad_norm = lpi(inputs, center)
            #g_points = g_points * scale + mean_bound.unsqueeze(0).unsqueeze(0)
            optimizer.zero_grad()
            # dist1, dist2, _, _ = chd(g_points, gt_points)
            dist1 = chd(g_points, gt_points, point_reduction=None, batch_reduction=None)  # [1, 5000]
            dist2 = chd(gt_points, g_points, point_reduction=None, batch_reduction=None)  # [1, 756]
            loss = dist1.mean(dim=-1) + dist2.mean(dim=-1)
            loss.backward()
            optimizer.step()

            swriter.add_scalar('train/loss', loss.item(), i)  
            swriter.add_scalar('train/dist1', dist1.mean(dim=-1).item(), i)  
            swriter.add_scalar('train/dist2', dist2.mean(dim=-1).item(), i)  

            #if i == 0 or loss.item() < best_loss:
            #    best_loss = loss.item()
            #    torch.save([
            #        lpi,
            #    ], os.path.join(f'/apdcephfs/share_1330077/qihangfang/Data/ibs/{a.object_name}/lpi_global.pt'))


            print(f'Train loss: total={loss.item()}, dist1={dist1.mean(dim=-1).item()}, dist2={dist2.mean(dim=-1).item()}')

            if i % 100 == 0:
                loss, dist1, dist2 = test(scale, mean_bound, center, gt_points, False)

                swriter.add_scalar('test/loss', loss.item(), i)  
                swriter.add_scalar('test/dist1', dist1.mean(dim=-1).item(), i)  
                swriter.add_scalar('test/dist2', dist2.mean(dim=-1).item(), i)  

                print(f'Evaluation: total={loss.item()}, dist1={dist1.mean(dim=-1).item()}, dist2={dist2.mean(dim=-1).item()}')

            #if i % 1000 == 0:
            #    torch.save([
            #        lpi,
            #    ], os.path.join(f'/apdcephfs/private_qihangfang/lpi/{a.object_name}l/{i}.pt'))
        visualize(g_points, gt_points)

        """ train by part """
        # best_loss = 9999999
        # gtcdis = distance(gt_points, center)
        # gtc_part = torch.argmin(gtcdis, dim=1)

        # for i in range(10000):
        #     lpi.train()

        #     part_id = 0
        #     gt_points_selected_index = torch.where(gtc_part == part_id)     # 2, N
        #     gt_points_selected_index = gt_points_selected_index[1].unsqueeze(0).unsqueeze(-1).repeat(1, 1, gt_points.shape[2])  # 1, N, 3

        #     gt_points_selected = torch.gather(gt_points, 1, gt_points_selected_index) 


        #     inputs = torch.rand(a.batch_size, POINT_NUM, 3).float().cuda()
        #     inputs = inputs * 2 - 1.0
        #     #inputs = inputs * scale + min_bound            
        #     inputs.requires_grad=True

        #     g_points, sdf, grad_norm = lpi(inputs, center, part_id)

        #     optimizer.zero_grad()
        #     # may change if you use a different chamfer distance implementation
        #     dist1 = chd(g_points, gt_points_selected, point_reduction=None, batch_reduction=None)  # [1, 5000]
        #     dist2 = chd(gt_points_selected, g_points, point_reduction=None, batch_reduction=None)  # [1, 756]
        #     loss = dist1.mean(dim=-1) + dist2.mean(dim=-1)
        #     loss.backward()
        #     optimizer.step()

        #     swriter.add_scalar('train/loss', loss.item(), i+1000)  
        #     swriter.add_scalar('train/dist1', dist1.mean(dim=-1).item(), i+1000)  
        #     swriter.add_scalar('train/dist2', dist2.mean(dim=-1).item(), i+1000)  

            
        #     print(f'Train loss: total={loss.item()}, dist1={dist1.mean(dim=-1).item()}, dist2={dist2.mean(dim=-1).item()}')

        #     if i % 100 == 0:
        #         _, dist1, dist2 = test(scale, mean_bound, center, gt_points, True)

        #         swriter.add_scalar('test/loss', loss.item(), i+1000)  
        #         swriter.add_scalar('test/dist1', dist1.mean(dim=-1).item(), i+1000)  
        #         swriter.add_scalar('test/dist2', dist2.mean(dim=-1).item(), i+1000)  

        #         print(f'Evaluation: total={loss.item()}, dist1={dist1.mean(dim=-1).item()}, dist2={dist2.mean(dim=-1).item()}')

        #         #if i == 0 or loss.item() < best_loss:
        #         #    best_loss = loss.item()
        #         #    torch.save([
        #         #        lpi,
        #         #    ], os.path.join(f'/apdcephfs/share_1330077/qihangfang/Data/ibs/{a.object_name}/lpi_local.pt'))

        #         if loss.item() < best_loss:
        #             best_loss = loss.item()
        #             print('Found best loss: ', best_loss)
        #             best_g_points = g_points
        #             best_gt_points_selected = gt_points_selected
        #             torch.save([
        #                 lpi,
        #             ], os.path.join(f'D:\\Internship\\2025_Spring\\Data\\dexgraspnet\\{a.object_name}\\lpi_local.pt'))


        #     #if i % 1000 == 0:
        #     #    torch.save([
        #     #        lpi,
        #     #    ], os.path.join(f'/apdcephfs/private_qihangfang/lpi/{a.object_name}l/{i}.pt'))

        # print('best loss:', best_loss) 
        visualize(g_points, gt_points)
        print('[INFO] training done. Start testing')
        g_points = torch.rand(a.batch_size, POINT_NUM, 3).float().cuda()
        g_points = g_points * 2 - 1.0
        #inputs = inputs * scale + min_bound            
        g_points.requires_grad=True
        
        """ validate """
        for i in range(32):
            lpi.train()

            g_points, sdf, grad_norm = lpi(g_points, center)
            
            dist1 = chd(g_points, gt_points, point_reduction=None, batch_reduction=None)  # [1, 5000]
            dist2 = chd(gt_points, g_points, point_reduction=None, batch_reduction=None)  # [1, 756]
            loss = dist1.mean(dim=-1) + dist2.mean(dim=-1)
            visualize(g_points, gt_points_selected)
            print(f'Train loss: total={loss.item()}, dist1={dist1.mean(dim=-1).item()}, dist2={dist2.mean(dim=-1).item()}')
            
        visualize(g_points, gt_points_selected)
        

    else:
        print('old bound:', min_bound, max_bound)
        min_bound = torch.min(gt_points, dim=1)[0] - 0.2
        max_bound = torch.max(gt_points, dim=1)[0] + 0.2
        print('new bound:', min_bound, max_bound)
        
        
        print('load ckpt from')
        print('/apdcephfs/private_qihangfang/Data/fcdata/ycb/009_gelatin_box/google_16k/lpi_local.pt')
        lpi = torch.load('/apdcephfs/private_qihangfang/Data/fcdata/ycb/009_gelatin_box/google_16k/lpi_local.pt')[0]

        gt_points = gt_points.unsqueeze(0)
        gt_points = torch.tile(gt_points, [a.batch_size, 1, 1])


        center = center.unsqueeze(0)
        center = torch.tile(center, [a.batch_size, 1, 1])
        center.requires_grad = True
        
        gtcdis = distance(gt_points, center)
        gtc_part = torch.argmin(gtcdis, dim=1)
        
        for i in range(10):
            
            gt_points_selected_index = torch.where(gtc_part == i)     # 2, N
            gt_points_selected_index = gt_points_selected_index[1].unsqueeze(0).unsqueeze(-1).repeat(1, 1, gt_points.shape[2])  # 1, N, 3

            gt_points_selected = torch.gather(gt_points, 1, gt_points_selected_index) 


            loss, dist1, dist2 = test(scale, mean_bound, center, gt_points_selected, False, i)
            print(loss.item(), dist1.mean().item(), dist2.mean().item())