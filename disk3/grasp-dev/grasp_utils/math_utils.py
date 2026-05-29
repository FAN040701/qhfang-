import numpy as np
import torch
import torch.nn.functional as F
import math
import re
from scipy.spatial.transform import Rotation
from scipy.interpolate import CubicSpline
import isaaclab.utils.math as math_utils

def compute_inverse_transform(transform):
    """
    Compute the inverse of a 4x4 homogeneous transformation matrix.
    
    Parameters
    ----------
    transform : np.ndarray
        4x4 homogeneous transformation matrix
    
    Returns
    -------
    np.ndarray
        Inverse 4x4 homogeneous transformation matrix
    """
    # Ensure input is a 4x4 numpy array
    transform = np.array(transform, dtype=np.float64)
    
    # Compute inverse using NumPy
    inverse_transform = np.linalg.inv(transform)
    
    return inverse_transform

def euler_to_quaternion(roll, pitch, yaw, order='ZYX'):
    """
    Convert Euler angles to quaternion.

    Parameters
    ----------
    roll : float
        Rotation around X axis in radians
    pitch : float
        Rotation around Y axis in radians
    yaw : float
        Rotation around Z axis in radians
    order : str
        Rotation order, default 'ZYX' (Z->Y->X)

    Returns
    -------
    np.ndarray
        Quaternion [w, x, y, z]
    """
    cr = np.cos(roll / 2)
    sr = np.sin(roll / 2)
    cp = np.cos(pitch / 2)
    sp = np.sin(pitch / 2)
    cy = np.cos(yaw / 2)
    sy = np.sin(yaw / 2)

    if order == 'ZYX':
        # ZYX order: q = q_x * q_y * q_z
        w = cr * cp * cy + sr * sp * sy
        x = sr * cp * cy - cr * sp * sy
        y = cr * sp * cy + sr * cp * sy
        z = cr * cp * sy - sr * sp * cy
    else:
        raise ValueError("Only ZYX order is supported in this program.")

    q = np.array([w, x, y, z])
    # Normalize quaternion
    norm = np.linalg.norm(q)
    if norm > 0:
        q /= norm
    return q

def matrix_to_pos_rot(matrix_str):
    """ decompose a rotation matrix string into translation and rotation in quaternion format. """
    # 解析矩阵字符串
    numbers = re.findall(r"[-+]?\d*\.?\d+[eE][-+]?\d+", matrix_str)
    if len(numbers) != 16:
        raise ValueError("Invalid matrix format")
    
    # 将字符串转换为浮点数
    floats = [float(num) for num in numbers]
    
    # 构建4x4矩阵
    matrix = [
        floats[0:4],
        floats[4:8],
        floats[8:12],
        floats[12:16]
    ]
    
    # 提取平移向量 (第四行前三个元素)
    tx, ty, tz = matrix[3][0], matrix[3][1], matrix[3][2]
    
    # 提取旋转矩阵 (前三行前三列)
    rot_matrix = [
        [matrix[0][0], matrix[0][1], matrix[0][2]],
        [matrix[1][0], matrix[1][1], matrix[1][2]],
        [matrix[2][0], matrix[2][1], matrix[2][2]]
    ]
    
    # 将旋转矩阵转换为四元数
    def rot_matrix_to_quat(m):
        tr = m[0][0] + m[1][1] + m[2][2]
        if tr > 0:
            S = math.sqrt(tr + 1.0) * 2
            qw = 0.25 * S
            qx = (m[2][1] - m[1][2]) / S
            qy = (m[0][2] - m[2][0]) / S
            qz = (m[1][0] - m[0][1]) / S
        elif (m[0][0] > m[1][1]) and (m[0][0] > m[2][2]):
            S = math.sqrt(1.0 + m[0][0] - m[1][1] - m[2][2]) * 2
            qw = (m[2][1] - m[1][2]) / S
            qx = 0.25 * S
            qy = (m[0][1] + m[1][0]) / S
            qz = (m[0][2] + m[2][0]) / S
        elif m[1][1] > m[2][2]:
            S = math.sqrt(1.0 + m[1][1] - m[0][0] - m[2][2]) * 2
            qw = (m[0][2] - m[2][0]) / S
            qx = (m[0][1] + m[1][0]) / S
            qy = 0.25 * S
            qz = (m[1][2] + m[2][1]) / S
        else:
            S = math.sqrt(1.0 + m[2][2] - m[0][0] - m[1][1]) * 2
            qw = (m[1][0] - m[0][1]) / S
            qx = (m[0][2] + m[2][0]) / S
            qy = (m[1][2] + m[2][1]) / S
            qz = 0.25 * S
        
        return qw, qx, qy, qz
    
    qw, qx, qy, qz = rot_matrix_to_quat(rot_matrix)
    
    # 返回格式化结果
    return f"pos=({tx}, {ty}, {tz}),\nrot=({qw}, {qx}, {qy}, {qz})"

# def global_to_local_euler(rotx, roty, rotz):
#     """
#     将全局坐标系下的欧拉角(rotx, roty, rotz)转换为本地关节顺序(XYZ)的运动链欧拉角
#     输入输出均为弧度制
#     """
#     # 计算全局XYZ旋转的旋转矩阵元素
#     crx, srx = np.cos(rotx), np.sin(rotx)
#     cry, sry = np.cos(roty), np.sin(roty)
#     crz, srz = np.cos(rotz), np.sin(rotz)
    
#     # 计算旋转矩阵的关键元素
#     r02 = crx * sry * crz + srx * srz
#     r01 = srx * sry * crz - crx * srz
#     r00 = cry * crz
#     r12 = crx * sry * srz - srx * crz
#     r22 = crx * cry
    
#     # 计算Y轴关节角度
#     q2 = np.arcsin(np.clip(r02, -1.0, 1.0))
    
#     # 检查万向节死锁情况 (cos(q2) ≈ 0)
#     if abs(np.cos(q2)) > 1e-6:
#         # 正常情况
#         q1 = np.arctan2(-r12, r22)
#         q3 = np.arctan2(-r01, r00)
#     else:
#         # 万向节死锁处理 (q2接近±π/2)
#         r10 = cry * srz
#         r11 = srx * sry * srz + crx * crz
        
#         if q2 > 0:  # q2 = π/2
#             q1 = np.arctan2(r10, r11)
#             q3 = 0.0
#         else:       # q2 = -π/2
#             q1 = np.arctan2(-r10, -r11)
#             q3 = 0.0
    
#     return float(q1), float(q2), float(q3)

@torch.jit.script
def farthest_point_sampling(points: torch.Tensor, n_samples: int) -> torch.Tensor:
    """
    points: (N, d) torch.Tensor
    n_samples: int
    return: (n_samples,) indices
    """
    n_samples = int(n_samples)
    N, _ = points.shape
    assert n_samples <= N, "n_samples should be less than or equal to number of points"
    indices = torch.zeros(n_samples, dtype=torch.long, device=points.device)
    # 随机选第一个点 (或者直接选 0 号点也行，保证确定性)
    indices[0] = 0
    # 记录每个点到已选点集的最小距离
    dist = torch.full((N,), float("inf"), device=points.device)

    for i in range(1, n_samples):
        # 更新每个点到当前选中点的距离
        last = points[indices[i-1]].unsqueeze(0)  # (1, d)
        dist = torch.minimum(dist, torch.norm(points - last, dim=1))
        # 选最远的那个点
        indices[i] = torch.argmax(dist)

    return indices

@torch.jit.script
def global_to_local_euler(angles: torch.Tensor, device: str = 'cpu') -> torch.Tensor:
    """
    将全局坐标系下的欧拉角转换为本地关节顺序(XYZ)的运动链欧拉角。
    
    Args:
        angles: 形状为 (num_envs, 3) 的张量，包含全局欧拉角 (rotx, roty, rotz)，单位为弧度。
        device: 张量设备，默认为 'cpu'。
    
    Returns:
        形状为 (num_envs, 3) 的张量，包含本地欧拉角 (q1, q2, q3)。
    """
    if angles.ndim != 2 or angles.shape[1] != 3:
        raise ValueError("张量输入必须为形状 (num_envs, 3)")

    # 提取旋转角度
    rotx, roty, rotz = angles[:, 0], angles[:, 1], angles[:, 2]

    # 计算旋转矩阵元素
    crx, srx = torch.cos(rotx), torch.sin(rotx)
    cry, sry = torch.cos(roty), torch.sin(roty)
    crz, srz = torch.cos(rotz), torch.sin(rotz)

    r02 = crx * sry * crz + srx * srz
    r01 = srx * sry * crz - crx * srz
    r00 = cry * crz
    r12 = crx * sry * srz - srx * crz
    r22 = crx * cry
    r10 = cry * srz
    r11 = srx * sry * srz + crx * crz

    # 计算 q2 并处理万向节死锁
    q2 = torch.asin(torch.clamp(r02, -1.0, 1.0))
    cos_q2 = torch.cos(q2)
    mask_normal = torch.abs(cos_q2) > 1e-6

    # 计算 q1 和 q3，处理正常和万向节死锁情况
    q1 = torch.where(mask_normal, torch.atan2(-r12, r22),
                     torch.where(q2 > 0, torch.atan2(r10, r11),
                                 torch.atan2(-r10, -r11)))
    q3 = torch.where(mask_normal, torch.atan2(-r01, r00), torch.zeros_like(q2))

    return torch.stack([q1, q2, q3], dim=1)

def interpolate_grasp_trajectory(initial_pose, target_pose, num_intermediate_pts: int = 10):
    """
    对两个抓取位姿的关节角度进行三次样条插值，生成连续轨迹。

    Args:
        initial_pose (dict): 初始抓取位姿，包含 'qpos' (28个关节角度的字典) 和 'scale' (标量值)
        target_pose (dict): 目标抓取位姿，包含 'qpos' 和 'scale'
        num_intermediate (int): 中间插值点数量，默认为10

    Returns:
        list: 包含初始点、10个中间点和目标点的轨迹列表，每个点为 {'qpos': dict, 'scale': float}
    """
    joint_names = list(target_pose['qpos'].keys())
    initial_qpos = np.array([initial_pose['qpos'][key] for key in joint_names])
    target_qpos = np.array([target_pose['qpos'][key] for key in joint_names])

    start_t, end_t = 0.0, 1.0
    t = np.array([start_t, end_t])
    qpos = np.vstack((initial_qpos, target_qpos)) # [2, num_joints]

    cs = CubicSpline(t, qpos, axis=0, bc_type='natural')

    t_interpolated = np.linspace(start_t, end_t, num_intermediate_pts + 2)
    interpolated_qpos = cs(t_interpolated) # [num_intermediate_pts + 2, num_joints]

    trajectory = []
    for i in range(len(t_interpolated)):
        qpos_dict = {joint_names[j]: interpolated_qpos[i, j] for j in range(len(joint_names))}
        pose = {'qpos': qpos_dict, 'scale': target_pose['scale']}
        trajectory.append(pose)

    return trajectory


def interpolate_grasp_trajectory_tensor(initial_pose, target_pose, 
                                        root_dof_indices: list = list(range(6)),
                                        num_intermediate_pts: int = 10,
                                        noise_scale: float = 0.01,
                                        num_noise_points: int = 0,
                                        mode: str = "even",
                                        density_exponent: float = 2.0,
                                        smooth_kernel_size: int = 3):
    """
    Batch interpolate grasp trajectory with noise and smoothing.

    Args:
        initial_pose (Tensor): 初始抓取位姿张量，形状 (num_envs, num_joints)
        target_pose (Tensor): 目标抓取位姿张量，形状 (num_envs, num_joints)
        num_intermediate_pts (int): 中间插值点数量，默认为10
        noise_scale (float): 高斯噪声的标准差，默认为0.01
        num_noise_points (int): 添加噪声的中间点数量，默认为5

    Returns:
        Tensor: 轨迹张量，形状 (num_envs, num_intermediate_pts+2, num_joints)
    """
    device, dtype = initial_pose.device, initial_pose.dtype
    num_envs, num_joints = initial_pose.shape[0], initial_pose.shape[1]
    trajectory, final_trajectory = None, None
    
    if mode == "even":
        # 1. 初始线性插值
        t = torch.linspace(0, 1, num_intermediate_pts + 2, device=device, dtype=dtype)
        t = t.view(1, -1, 1)
        trajectory = (1 - t) * initial_pose.unsqueeze(1) + t * target_pose.unsqueeze(1)

        # 2. 添加噪声
        if num_noise_points > 0 and noise_scale > 0:
            # 均匀采样中间点索引 (跳过首尾)
            noise_indices = torch.linspace(
                1, num_intermediate_pts, num_noise_points, device=device
            ).round().long().unique()

            noise = torch.randn(
                (num_envs, noise_indices.numel(), num_joints),
                device=device, dtype=dtype
            ) * noise_scale

            trajectory.index_add_(1, noise_indices, noise)

        # 3. 平滑处理 (GPU 卷积)
        if smooth_kernel_size > 1:
            kernel = torch.ones(1, 1, smooth_kernel_size, device=device, dtype=dtype)
            kernel = kernel / kernel.sum()
            traj = trajectory.permute(0, 2, 1)  # (env, joint, time)
            traj = F.pad(traj, (smooth_kernel_size//2, smooth_kernel_size//2), mode="replicate")
            traj = F.conv1d(traj, kernel.expand(num_joints, -1, -1), groups=num_joints)
            trajectory = traj.permute(0, 2, 1)  # (env, time, joint)

        # 4. 固定起点和终点
        trajectory[:, 0, :] = initial_pose
        trajectory[:, -1, :] = target_pose
    elif mode == "uneven":
        uniform_t = torch.linspace(0, 1, num_intermediate_pts + 2, device=device, dtype=dtype)
        non_uniform_t = uniform_t ** density_exponent
        non_uniform_t = non_uniform_t / non_uniform_t[-1]
        t = non_uniform_t.view(1, -1, 1)

        trajectory = (1 - t) * initial_pose.unsqueeze(1) + t * target_pose.unsqueeze(1)

        # add noise
        if num_noise_points > 0 and noise_scale > 0:
            base_indices = torch.linspace(0, 1, num_noise_points, device=device, dtype=dtype)
            biased_indices = (base_indices ** density_exponent) * num_intermediate_pts
            noise_indices = biased_indices.round().long().clamp(1, num_intermediate_pts)

            noise = torch.randn((num_envs, num_noise_points, num_joints), device=device, dtype=dtype) * noise_scale
            trajectory[:, noise_indices, :] += noise

        # GPU smoothing
        if smooth_kernel_size > 1:
            kernel = torch.ones(1, 1, smooth_kernel_size, device=device, dtype=dtype)
            kernel = kernel / kernel.sum()
            # (Batch, C, L) 格式卷积
            traj = trajectory.permute(0, 2, 1)  # (env, joint, time)
            traj = F.pad(traj, (smooth_kernel_size//2, smooth_kernel_size//2), mode="replicate")
            traj = F.conv1d(traj, kernel.expand(num_joints, -1, -1), groups=num_joints)
            trajectory = traj.permute(0, 2, 1)  # (env, time, joint)

        # 5. 固定起点和终点
        trajectory[:, 0, :] = initial_pose
        trajectory[:, -1, :] = target_pose

    # root_dof_indices 应该包含 d6 对应的关节索引
    final_trajectory = trajectory
    if root_dof_indices is not None:
        t_lin = torch.linspace(0, 1, num_intermediate_pts + 2, device=device, dtype=dtype).view(1, -1, 1)
        linear_traj = (1 - t_lin) * initial_pose[:, root_dof_indices].unsqueeze(1) \
                    + t_lin * target_pose[:, root_dof_indices].unsqueeze(1)
        final_trajectory[:, :, root_dof_indices] = linear_traj
    
    return final_trajectory

def sample_initial_guess(target_t: torch.Tensor, 
                         target_r_euler_xyz: torch.Tensor, 
                         num_envs: int = None, 
                         radius: float = 1.0, 
                         max_perturb_deg: float = 2.0, 
                         random_sample: bool = False,
                         device: str = 'cuda'):
    """
    Samples initial guesses for the hand's root pose for each environment. 
    Steps: given the initial target position and orientation, compute the palm direction and move the hand back along this direction

    Args:
        target_t (torch.Tensor): Tensor of shape [num_demos, 3] with hand positions.
        target_r_euler (torch.Tensor): Tensor of shape [num_demos, 3] with Euler angles (roll, pitch, yaw).
        num_envs (int): Number of environments.
        radius (float): Desired distance from the origin for the new position.

    Returns:
        tuple: (translations, rotations), where translations is a [num_envs, 3] tensor and rotations is a [num_envs, 3] tensor of XYZ Euler angles.
    """
    if not random_sample:
        num_demos = target_t.shape[0]
        if not num_envs:
            num_envs = num_demos
        # Map demos to environments (cycle through demos if num_demos < num_envs)
        indices = torch.arange(num_envs) % num_demos
        p = target_t[indices]  # [num_envs, 3]
        euler = target_r_euler_xyz[indices]  # [num_envs, 3]
        roll, pitch, yaw = euler[:, 0], euler[:, 1], euler[:, 2]

        # Compute palm directions for all environments
        default_palm_dir_expanded = torch.tensor(defalt_palm_dir:=[0.0, -1.0, 0.0], dtype=torch.float, device=device).unsqueeze(0).expand(num_envs, -1)
        palm_directions = rotate_palm_from_euler(roll, pitch, yaw, default_palm_dir_expanded)  # [num_envs, 3]

        # Initialize output tensors
        translations = torch.zeros_like(p)
        
        for i in range(num_envs):
            # Solve for t for each environment
            p_i = p[i]
            d_i = palm_directions[i]
            p_dot_d = torch.dot(p_i, d_i)
            p_norm_sq = torch.sum(p_i**2)
            discriminant = p_dot_d**2 - (p_norm_sq - radius**2)

            if discriminant < 0:
                raise ValueError(f"No real solution exists for environment {i} with position {p_i} and direction {d_i}.")

            # Quadratic formula: t = (p · d) ± sqrt((p · d)^2 - (||p||^2 - radius^2))
            t1 = p_dot_d + torch.sqrt(discriminant)
            t2 = p_dot_d - torch.sqrt(discriminant)

            # Select the smallest positive t
            if t1 > 0 and t2 > 0:
                t = min(t1, t2)
            elif t1 > 0:
                t = t1
            elif t2 > 0:
                t = t2
            else:
                raise ValueError(f"No positive solution for t in environment {i}.")

            # Compute new position
            translations[i] = p_i - t * d_i

    else:
        rand = torch.randn((num_envs, 3), device=device)
        rand = rand / rand.norm(dim=1, keepdim=True).clamp(min=1e-6)
        translations = rand * radius

        d = - translations / translations.norm(dim=1, keepdim=True).clamp(min=1e-6)

        default_palm_dir = torch.tensor([0.0, -1.0, 0.0], device=device).expand_as(d)
        euler_list = []
        for i in range(num_envs):
            v1 = default_palm_dir[i]
            v2 = d[i]
            v1, v2 = v1 / v1.norm(), v2 / v2.norm()
            axis = torch.cross(v1, v2)
            if axis.norm() < 1e-6:
                R = torch.eye(3, device=device)
                if torch.dot(v1, v2) < 0:
                    R = -R
            else:
                axis = axis / axis.norm()
                angle = torch.acos(torch.clamp(torch.dot(v1, v2), -1.0, 1.0))
                K = torch.tensor([[0, -axis[2], axis[1]],
                                  [axis[2], 0, -axis[0]],
                                  [-axis[1], axis[0], 0]], device=device)
                R = torch.eye(3, device=device) + torch.sin(angle) * K + (1 - torch.cos(angle)) * (K @ K)

            # 4. 提取 Euler XYZ
            sy = torch.sqrt(R[0,0]**2 + R[1,0]**2)
            singular = sy < 1e-6
            if not singular:
                roll = torch.atan2(R[2,1], R[2,2])
                pitch = torch.atan2(-R[2,0], sy)
                yaw = torch.atan2(R[1,0], R[0,0])
            else:
                roll = torch.atan2(-R[1,2], R[1,1])
                pitch = torch.atan2(-R[2,0], sy)
                yaw = 0.0
            euler_list.append(torch.tensor([roll, pitch, yaw], device=device))

        euler = torch.stack(euler_list, dim=0)
        
    # add random perturbation
    max_perturb_rad = torch.deg2rad(torch.tensor(max_perturb_deg))
    perturb_euler = (torch.rand((num_envs, 3), device=euler.device) * 2 - 1) * max_perturb_rad
    euler = euler + perturb_euler

    return translations, euler

@torch.jit.script
def rotate_palm_from_euler(roll: torch.Tensor, pitch: torch.Tensor, yaw: torch.Tensor,
                default_palm_dir: torch.Tensor = torch.tensor([[0.0, 1.0, 0.0]], dtype=torch.float32, device='cuda')) -> torch.Tensor:
    """
    Rotate the palm direction to align with the default palm direction.
    """
    quat = math_utils.quat_from_euler_xyz(roll, pitch, yaw)
    palm_directions = math_utils.quat_apply(quat, default_palm_dir)
    palm_directions = math_utils.normalize(palm_directions)
    return palm_directions

if __name__ == "__main__":
    # 测试用例：期望绕全局X轴旋转90度
    rotx, roty, rotz = np.radians(90), np.radians(90), 0
    q1, q2, q3 = global_to_local_euler(rotx, roty, rotz)
    print(f"输入角度: {np.degrees(rotx):.1f}, {np.degrees(roty):.1f}, {np.degrees(rotz):.1f} deg")
    print(f"输出角度: {np.degrees(q1):.1f}, {np.degrees(q2):.1f}, {np.degrees(q3):.1f} deg")
    
    # 测试用例：期望绕全局Y轴旋转90度
    rotx, roty, rotz = 0, np.radians(90), 0
    q1, q2, q3 = global_to_local_euler(rotx, roty, rotz)
    print(f"\n输入角度: {np.degrees(rotx):.1f}, {np.degrees(roty):.1f}, {np.degrees(rotz):.1f} deg")
    print(f"输出角度: {np.degrees(q1):.1f}, {np.degrees(q2):.1f}, {np.degrees(q3):.1f} deg")
    
    # 测试用例：期望绕全局Z轴旋转90度
    rotx, roty, rotz = 0, 0, np.radians(90)
    q1, q2, q3 = global_to_local_euler(rotx, roty, rotz)
    print(f"\n输入角度: {np.degrees(rotx):.1f}, {np.degrees(roty):.1f}, {np.degrees(rotz):.1f} deg")
    print(f"输出角度: {np.degrees(q1):.1f}, {np.degrees(q2):.1f}, {np.degrees(q3):.1f} deg")