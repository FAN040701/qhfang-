def compute_traditional_q1(self):
    Q1 = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
    mu = 0.5
    FORCE_THRESHOLD = 1e-5
    disturbance_directions = torch.tensor([
        [1, 0, 0, 0, 0, 0],   # +x force
        [-1, 0, 0, 0, 0, 0],  # -x force
        [0, 1, 0, 0, 0, 0],   # +y force
        [0, -1, 0, 0, 0, 0],  # -y force
        [0, 0, 1, 0, 0, 0],   # +z force
        [0, 0, -1, 0, 0, 0],  # -z force
        [0, 0, 0, 1, 0, 0],   # +x torque
        [0, 0, 0, -1, 0, 0],  # -x torque
        [0, 0, 0, 0, 1, 0],   # +y torque
        [0, 0, 0, 0, -1, 0],  # -y torque
        [0, 0, 0, 0, 0, 1],   # +z torque
        [0, 0, 0, 0, 0, -1]   # -z torque
    ], dtype=torch.float, device=self.device)
    
    crossX = torch.tensor([[0,0,0], [0,0,-1], [0,1,0]], device=self.device)
    crossY = torch.tensor([[0,0,1], [0,0,0], [-1,0,0]], device=self.device)
    crossZ = torch.tensor([[0,-1,0], [1,0,0], [0,0,0]], device=self.device)

    normal_forces, points, normals, _, pair_contacts_count, pair_contacts_start_indices = self.object_contact_view.get_contact_force_data()
    
    num_envs = self.num_envs
    max_contacts = points.shape[0] // num_envs
    n_contacts_per_env = pair_contacts_count.sum(dim=1)
    
    # ====== 修改的关键部分：构建正确的有效接触点掩码 ======
    # 1. 创建全局索引数组
    global_indices = torch.arange(num_envs * max_contacts, device=self.device)
    
    # 2. 为每个环境创建有效接触点掩码
    valid_mask = torch.zeros((num_envs, max_contacts), dtype=torch.bool, device=self.device)
    
    # 3. 遍历每个环境和每个接触体
    for env_idx in range(num_envs):
        # 计算当前环境在全局数组中的起始位置
        # env_start_idx = env_idx * max_contacts
        
        # 遍历该环境中的所有接触体
        for body_idx in range(pair_contacts_count.shape[1]):
            # 获取当前接触体的起始索引和接触点数量
            start_idx = pair_contacts_start_indices[env_idx, body_idx]
            count = pair_contacts_count[env_idx, body_idx]
            
            # 跳过没有接触点的接触体
            if count == 0:
                continue
            
            # 计算在环境内的局部索引
            local_start = start_idx - env_start_idx
            local_end = local_start + count
            
            # 确保索引在环境范围内
            if local_start >= 0 and local_end <= max_contacts:
                valid_mask[env_idx, local_start:local_end] = True
    
    # 4. 处理力阈值
    normal_forces = normal_forces.view(num_envs, max_contacts, -1)
    force_mask = normal_forces.squeeze(-1).abs() > FORCE_THRESHOLD
    
    # 5. 合并两个掩码
    valid_mask_total = valid_mask & force_mask
    
    # 更新当前接触点数
    self.num_current_contacts = valid_mask_total.sum(dim=1)
    
    # 如果没有有效接触点，直接返回0
    if valid_mask_total.sum() == 0:
        return Q1
    
    # ====== 后续计算保持不变 ======
    # 转换到物体坐标系
    object_pos = self.object_pos.unsqueeze(1)
    object_rot_conjugate = quat_conjugate(self.object_rot)
    
    # 批量旋转点
    relative_pos = points.view(num_envs, max_contacts, 3) - object_pos
    contact_positions_local = rotate_points(
        relative_pos, 
        object_rot_conjugate
    ).view(num_envs, max_contacts, 3)
    
    contact_normals_local = rotate_points(
        normals.view(num_envs, max_contacts, 3),
        object_rot_conjugate
    ).view(num_envs, max_contacts, 3)
    
    # 构建力到力矩的转换矩阵
    cross_mat = (
        contact_positions_local[..., 0].unsqueeze(-1).unsqueeze(-1) * crossX +
        contact_positions_local[..., 1].unsqueeze(-1).unsqueeze(-1) * crossY +
        contact_positions_local[..., 2].unsqueeze(-1).unsqueeze(-1) * crossZ
    )
    
    identity = torch.eye(3, device=self.device).repeat(num_envs, max_contacts, 1, 1)
    force2wrench = torch.cat([identity, cross_mat], dim=2)
    
    # 计算法向和切向分量
    normals_expanded = contact_normals_local.unsqueeze(-1)
    force2wrench_n = torch.matmul(force2wrench, normals_expanded)
    
    force2wrench_t = force2wrench - torch.matmul(
        force2wrench_n, contact_normals_local.unsqueeze(2)
    )
    
    # 计算扰动力响应
    dist_dir = disturbance_directions.unsqueeze(0)
    w_perp = torch.matmul(dist_dir, force2wrench_n).squeeze(-1)
    w_parallel_vec = torch.matmul(dist_dir, force2wrench_t)
    w_para = torch.norm(w_parallel_vec, dim=-1)
    
    # 计算支撑值
    cond = w_perp * mu > w_para
    in_cone = w_perp + w_para**2 / (w_perp + 1e-8)
    not_in_cone = torch.clamp(w_perp + mu * w_para, min=0)
    support = torch.where(cond, in_cone, not_in_cone)
    
    # 处理无效接触点
    support_masked = support.clone()
    support_masked[~valid_mask_total] = -torch.inf
    
    # 计算每个扰动方向的最大支撑值
    max_support_per_dir, _ = support_masked.max(dim=1)
    
    # 取所有方向的最小支撑值作为Q1
    min_support, _ = max_support_per_dir.min(dim=1)
    min_support[min_support == -torch.inf] = 0
    Q1 = min_support
    
    return Q1

def compute_traditional_q1(self):
        Q1 = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        mu = 0.5

        # 预定义的扰动方向 (6个方向: ±x, ±y, ±z)
        disturbance_directions = torch.tensor([
            [1, 0, 0, 0, 0, 0],   # +x 力
            [-1, 0, 0, 0, 0, 0],  # -x 力
            [0, 1, 0, 0, 0, 0],   # +y 力
            [0, -1, 0, 0, 0, 0],  # -y 力
            [0, 0, 1, 0, 0, 0],   # +z 力
            [0, 0, -1, 0, 0, 0],  # -z 力
            [0, 0, 0, 1, 0, 0],   # +x 扭矩
            [0, 0, 0, -1, 0, 0],  # -x 扭矩
            [0, 0, 0, 0, 1, 0],   # +y 扭矩
            [0, 0, 0, 0, -1, 0],  # -y 扭矩
            [0, 0, 0, 0, 0, 1],   # +z 扭矩
            [0, 0, 0, 0, 0, -1]   # -z 扭矩
        ], dtype=torch.float, device=self.device)

        self.num_current_contacts.zero_()
        for env_idx in range(self.num_envs):
            contact_view = self.object_contact_view[env_idx]
            normal_forces, points, normals, _, pair_contacts_count, pair_contacts_start_indices = contact_view.get_contact_force_data()

            contact_positions = []
            contact_normals = []

            for body_idx in range(self.num_contact_bodies):
                n_contacts = pair_contacts_count[0, body_idx].item()
                start_idx = pair_contacts_start_indices[0, body_idx].item()

                # filter contacts
                for i in range(start_idx, start_idx + n_contacts):
                    try:
                        if abs(normal_forces[i, 0]) < FORCE_THRESHOLD:
                            # print(f"Skipping contact {i} with low force: {normal_forces[i, 0]}")
                            continue
                        else:
                            self.num_current_contacts[env_idx] += 1

                    except IndexError:
                        print(f"IndexError: Skipping contact {i} due to truncated data. You may want to increase max_contacts_count")
                        continue

                    contact_positions.append(points[i])
                    contact_normals.append(normals[i])
            if not contact_positions:
                Q1[env_idx] = 0.0
                continue

            contact_positions = torch.stack(contact_positions)
            contact_normals = torch.stack(contact_normals)

            # transform to object coordinate
            object_pos = self.object_pos[env_idx]
            object_rot = self.object_rot[env_idx]
            object_rot_conjugate = quat_conjugate(object_rot)

            relative_pos = contact_positions - object_pos.unsqueeze(0)
            contact_positions_local = rotate_points(relative_pos, object_rot_conjugate)
            contact_normals_local = rotate_points(contact_normals, object_rot_conjugate)

            crossX = torch.tensor([[0,0,0], [0, 0, -1], [0, 1, 0]], dtype=torch.float, device=self.device)
            crossY = torch.tensor([[0, 0, 1], [0, 0, 0], [-1, 0, 0]], dtype=torch.float, device=self.device)
            crossZ = torch.tensor([[0, -1, 0], [1, 0, 0], [0, 0, 0]], dtype=torch.float, device=self.device)

            # build force to wrench matrix
            force2wrench = []
            for pos, normal in zip(contact_positions_local, contact_normals_local):
                cross_mat = (pos[0] * crossX + pos[1] * crossY + pos[2] * crossZ)
                f2w = torch.cat([
                    torch.eye(3, device=self.device),
                    cross_mat
                ], dim=0)
                force2wrench.append(f2w) # [6, 3]
            force2wrench = torch.stack(force2wrench) # [n_contacts, 6, 3]

            n_expanded = contact_normals_local.unsqueeze(-1) # [n_contacts, 3, 1]
            force2wrench_n = torch.matmul(force2wrench, n_expanded)
            w_perp = torch.matmul(disturbance_directions.unsqueeze(0), force2wrench_n)
            w_perp = w_perp.squeeze(-1)

            force2wrench_tangent = force2wrench - torch.matmul(
                force2wrench_n, contact_normals_local.unsqueeze(1)
            )   
            w_parallel = torch.matmul(disturbance_directions.unsqueeze(0), force2wrench_tangent)
            w_parallel = torch.norm(w_parallel, dim=-1)

            cond = w_perp * mu > w_parallel
            in_cone = w_perp + w_parallel**2 / w_perp
            not_in_cone = torch.clamp(w_perp + mu * w_parallel, min=0)
            support = torch.where(cond, in_cone, not_in_cone)

            max_support_per_contact, _ = torch.max(support, dim=0)

            min_support, _ = torch.min(max_support_per_contact, dim=0)
            Q1[env_idx] = min_support.item()

        return Q1