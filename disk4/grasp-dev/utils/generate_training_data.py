import os
import trimesh
from scipy.spatial import cKDTree
import numpy as np
import matplotlib.pyplot as plt
import alphashape
import open3d as o3d

PATTERN_NUM = 10

def load_mesh(file_path):
    mesh = trimesh.load(file_path)
    return mesh

def visualize_pcl(samples, save_histogram=False, normal_length=0.05):
    gt_points = samples['samples']
    query_points = samples.get('query_points', None)
    center_points = samples['center']
    gt_normals = samples.get('normals', None)  # <<<<<< 新增

    # ground truth 点云
    pcd_gt = o3d.geometry.PointCloud()
    pcd_gt.points = o3d.utility.Vector3dVector(gt_points)
    pcd_gt.paint_uniform_color([0, 0.8, 0])

    # 如果有法线，附加到点云上（Open3D会显示法线）
    geometries = [pcd_gt]
    if gt_normals is not None and gt_normals.shape[0] == gt_points.shape[0]:
        pcd_gt.normals = o3d.utility.Vector3dVector(gt_normals)

        # 用 LineSet 来显示法线
        lines = []
        line_points = []
        for i in range(len(gt_points)):
            p0 = gt_points[i]
            p1 = gt_points[i] + gt_normals[i] * normal_length
            line_points.append(p0)
            line_points.append(p1)
            lines.append([2 * i, 2 * i + 1])
        line_set = o3d.geometry.LineSet(
            points=o3d.utility.Vector3dVector(line_points),
            lines=o3d.utility.Vector2iVector(lines),
        )
        line_set.paint_uniform_color([0, 0, 0])  # 黑色法线
        geometries.append(line_set)

    # 中心点
    pcd_centers = o3d.geometry.PointCloud()
    pcd_centers.points = o3d.utility.Vector3dVector(center_points)
    pcd_centers.paint_uniform_color([1, 0, 0])
    geometries.append(pcd_centers)

    if query_points is not None:
        pcd_query = o3d.geometry.PointCloud()
        pcd_query.points = o3d.utility.Vector3dVector(query_points)
        pcd_query.paint_uniform_color([0, 0, 1])
        geometries.append(pcd_query)

    print(f"gt_points: {gt_points.shape}, center_points: {center_points.shape}, "
          f"normals: {None if gt_normals is None else gt_normals.shape}")

    # 最近邻分布统计
    def compute_stats(points, name):
        tree = cKDTree(points)
        distances, _ = tree.query(points, k=2)
        return distances[:, 1]

    gt_dist = compute_stats(gt_points, "地面真实点")
    center_dist = compute_stats(center_points, "中心点")
    if query_points is not None:
        query_dist = compute_stats(query_points, "查询点")

    if save_histogram:
        plt.figure(figsize=(10, 6))
        plt.hist(gt_dist, bins=50, alpha=0.5, label='地面真实点', color='green')
        plt.hist(center_dist, bins=50, alpha=0.5, label='中心点', color='red')
        if query_points is not None:
            plt.hist(query_dist, bins=50, alpha=0.5, label='查询点', color='blue')
        plt.xlabel('最近邻距离')
        plt.ylabel('频次')
        plt.title('点云最近邻距离分布')
        plt.legend()
        plt.close()

    o3d.visualization.draw_geometries(geometries, window_name="LPI点云可视化")


def generate_query_points_ray_casting(mesh, n_query_points, padding_size=0.5):
    bounds = mesh.bounds
    min_bound, max_bound = bounds[0], bounds[1]
    
    # Create a larger bounding box (cube) that encloses the mesh
    padding = (max_bound - min_bound).max() * padding_size  # 50% padding
    cube_min = min_bound - padding
    cube_max = max_bound + padding
    
    # Generate points on cube faces
    face_points = []
    face_normals = []
    
    # For each face of the cube (6 faces)
    faces = [
        ([cube_min[0], cube_min[1], cube_min[2]], [cube_min[0], cube_max[1], cube_max[2]], [0, 1], [-1, 0, 0]),  # Left
        ([cube_max[0], cube_min[1], cube_min[2]], [cube_max[0], cube_max[1], cube_max[2]], [0, 1], [1, 0, 0]),   # Right
        ([cube_min[0], cube_min[1], cube_min[2]], [cube_max[0], cube_min[1], cube_max[2]], [0, 2], [0, -1, 0]),  # Bottom
        ([cube_min[0], cube_max[1], cube_min[2]], [cube_max[0], cube_max[1], cube_max[2]], [0, 2], [0, 1, 0]),   # Top
        ([cube_min[0], cube_min[1], cube_min[2]], [cube_max[0], cube_max[1], cube_min[2]], [0, 1], [0, 0, -1]),  # Front
        ([cube_min[0], cube_min[1], cube_max[2]], [cube_max[0], cube_max[1], cube_max[2]], [0, 1], [0, 0, 1])    # Back
    ]
    
    points_per_face = n_query_points // 6
    for face_start, face_end, varying_axes, normal in faces:
        u = np.linspace(0, 1, int(np.sqrt(points_per_face)))
        v = np.linspace(0, 1, int(np.sqrt(points_per_face)))
        u, v = np.meshgrid(u, v)
        u, v = u.flatten(), v.flatten()
        
        points = np.zeros((len(u), 3))
        points[:, varying_axes[0]] = face_start[varying_axes[0]] + u * (face_end[varying_axes[0]] - face_start[varying_axes[0]])
        points[:, varying_axes[1]] = face_start[varying_axes[1]] + v * (face_end[varying_axes[1]] - face_start[varying_axes[1]])
        points[:, 3 - varying_axes[0] - varying_axes[1]] = face_start[3 - varying_axes[0] - varying_axes[1]]
        
        face_points.append(points)
        face_normals.append(np.tile(normal, (len(points), 1)))
    
    # Combine all face points and normals
    origins = np.vstack(face_points)
    directions = np.vstack(face_normals)
    
    # Cast rays towards the mesh
    intersections, ray_indices, tri_indices = mesh.ray.intersects_location(
        ray_origins=origins,
        ray_directions=-directions  # Point towards mesh (inward)
    )
    
    # Filter to get first intersection for each ray
    unique_rays = np.unique(ray_indices)
    valid_intersections = []
    for ray_idx in unique_rays:
        mask = ray_indices == ray_idx
        if mask.any():
            # Get the closest intersection point (first hit)
            ray_intersections = intersections[mask]
            distances = np.sum((ray_intersections - origins[ray_idx]) ** 2, axis=1)
            closest_idx = np.argmin(distances)
            valid_intersections.append(ray_intersections[closest_idx])
    
    query_points = np.array(valid_intersections)
    print(f"Generated {len(query_points)} sample points from ray casting")
    
    # If we have fewer points than requested, sample additional points from the surface
    # if len(query_points) < n_query_points:
    #     additional_points, _ = trimesh.sample.sample_surface(mesh, n_query_points - len(query_points))
    #     query_points = np.vstack([query_points, additional_points])
    
    # If we have more points, randomly subsample
    if len(query_points) > n_query_points:
        indices = np.random.choice(len(query_points), n_query_points, replace=False)
        query_points = query_points[indices]
    
    return query_points

def generate_query_points_ray_casting2(mesh, n_query_points, padding_size=0.75, perturbation_strength=0.4):
    bounds = mesh.bounds
    min_bound, max_bound = bounds[0], bounds[1]
    
    # Create a larger bounding box (cube) that encloses the mesh
    padding = (max_bound - min_bound).max() * padding_size  # 50% padding
    cube_min = min_bound - padding
    cube_max = max_bound + padding
    
    # Generate points on cube faces
    face_points = []
    face_normals = []
    
    # For each face of the cube (6 faces)
    # faces = [
    #     ([cube_min[0], cube_min[1], cube_min[2]], [cube_min[0], cube_max[1], cube_max[2]], [0, 1], [-1, 0, 0]),  # Left
    #     ([cube_max[0], cube_min[1], cube_min[2]], [cube_max[0], cube_max[1], cube_max[2]], [0, 1], [1, 0, 0]),   # Right
    #     ([cube_min[0], cube_min[1], cube_min[2]], [cube_max[0], cube_min[1], cube_max[2]], [0, 2], [0, -1, 0]),  # Bottom
    #     ([cube_min[0], cube_max[1], cube_min[2]], [cube_max[0], cube_max[1], cube_max[2]], [0, 2], [0, 1, 0]),   # Top
    #     ([cube_min[0], cube_min[1], cube_min[2]], [cube_max[0], cube_max[1], cube_min[2]], [0, 1], [0, 0, -1]),  # Front
    #     ([cube_min[0], cube_min[1], cube_max[2]], [cube_max[0], cube_max[1], cube_max[2]], [0, 1], [0, 0, 1])    # Back
    # ]
    faces = [
        ([cube_min[0], cube_min[1], cube_min[2]], [cube_min[0], cube_max[1], cube_max[2]], [1, 2], [-1, 0, 0]),  # Left (vary y,z)
        ([cube_max[0], cube_min[1], cube_min[2]], [cube_max[0], cube_max[1], cube_max[2]], [1, 2], [1, 0, 0]),   # Right
        ([cube_min[0], cube_min[1], cube_min[2]], [cube_max[0], cube_min[1], cube_max[2]], [0, 2], [0, -1, 0]),  # Bottom
        ([cube_min[0], cube_max[1], cube_min[2]], [cube_max[0], cube_max[1], cube_max[2]], [0, 2], [0, 1, 0]),   # Top
        ([cube_min[0], cube_min[1], cube_min[2]], [cube_max[0], cube_max[1], cube_min[2]], [0, 1], [0, 0, -1]),  # Front
        ([cube_min[0], cube_min[1], cube_max[2]], [cube_max[0], cube_max[1], cube_max[2]], [0, 1], [0, 0, 1])    # Back
    ]

    points_per_face = n_query_points // 6
    for face_start, face_end, varying_axes, normal in faces:
        u = np.linspace(0, 1, int(np.sqrt(points_per_face)))
        v = np.linspace(0, 1, int(np.sqrt(points_per_face)))
        u, v = np.meshgrid(u, v)
        u, v = u.flatten(), v.flatten()
        
        points = np.zeros((len(u), 3))
        points[:, varying_axes[0]] = face_start[varying_axes[0]] + u * (face_end[varying_axes[0]] - face_start[varying_axes[0]])
        points[:, varying_axes[1]] = face_start[varying_axes[1]] + v * (face_end[varying_axes[1]] - face_start[varying_axes[1]])
        points[:, 3 - varying_axes[0] - varying_axes[1]] = face_start[3 - varying_axes[0] - varying_axes[1]]
        
        face_points.append(points)
        face_normals.append(np.tile(normal, (len(points), 1)))
    
    # Combine all face points and normals
    origins = np.vstack(face_points)
    directions = np.vstack(face_normals)
    
    # Introduce random perturbation to the ray directions
    random_perturbations = np.random.uniform(-perturbation_strength, perturbation_strength, directions.shape)
    perturbed_directions = directions + random_perturbations
    
    # Normalize the perturbed directions
    norms = np.linalg.norm(perturbed_directions, axis=1, keepdims=True)
    perturbed_directions /= norms  # Normalize to unit length

    # Cast rays towards the mesh
    intersections, ray_indices, tri_indices = mesh.ray.intersects_location(
        ray_origins=origins,
        ray_directions=-perturbed_directions  # Point towards mesh (inward)
    )

    # Filter to get the closest intersection for each ray
    unique_rays = np.unique(ray_indices)
    valid_intersections, valid_normals = [], []
    for ray_idx in unique_rays:
        mask = ray_indices == ray_idx
        if mask.any():
            ray_intersections = intersections[mask]
            distances = np.sum((ray_intersections - origins[ray_idx]) ** 2, axis=1)
            closest_idx = np.argmin(distances)
            valid_intersections.append(ray_intersections[closest_idx])
            # normals
            tri_hits = tri_indices[mask]
            valid_normals.append(mesh.face_normals[tri_hits[closest_idx]])

    query_points = np.array(valid_intersections)
    query_normals = np.array(valid_normals)
    
    # If we have more points, randomly subsample
    if len(query_points) > n_query_points:
        indices = np.random.choice(len(query_points), n_query_points, replace=False)
        query_points = query_points[indices]
        query_normals = query_normals[indices]

    return query_points, query_normals

def sample_visible_points(mesh, n_query_points, n_views=20):
    points, _ = trimesh.sample.sample_surface(mesh, n_query_points * 2)

    # 生成多个观察方向（这里用球面均匀分布）
    sphere = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
    view_dirs = sphere.vertices[:n_views]

    visible_mask = np.zeros(len(points), dtype=bool)

    for v in view_dirs:
        print(f"Processing view direction: {v}")
        # 虚拟相机放在包围盒外远一点
        cam_origin = mesh.bounds.mean(axis=0) + v * np.linalg.norm(mesh.bounds[1] - mesh.bounds[0]) * 2

        ray_directions = points - cam_origin
        ray_directions /= np.linalg.norm(ray_directions, axis=1, keepdims=True)

        locations, index_ray, index_tri = mesh.ray.intersects_location(
            ray_origins=np.tile(cam_origin, (len(points), 1)),
            ray_directions=ray_directions
        )

        for i, ray_idx in enumerate(index_ray):
            if not visible_mask[ray_idx]:
                dist_query = np.linalg.norm(points[ray_idx] - cam_origin)
                dist_hit = np.linalg.norm(locations[i] - cam_origin)
                if np.isclose(dist_query, dist_hit, atol=1e-2):
                    visible_mask[ray_idx] = True

    return points[visible_mask]

def sample_convex_hull(mesh, n_samples=5000):
    """ quick, but too rough """
    points, _ = trimesh.sample.sample_surface(mesh, n_samples * 2)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)

    # 构建凸包
    hull, _ = pcd.compute_convex_hull()
    hull = hull.compute_triangle_normals()

    # 在凸包上均匀采样
    sampled_pcd = hull.sample_points_poisson_disk(n_samples)
    return np.asarray(sampled_pcd.points)

def sample_poisson_surface(mesh, n_samples=5000, depth=8):
    points, _ = trimesh.sample.sample_surface(mesh, n_samples * 2)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.estimate_normals()

    # Poisson 重建
    poisson_mesh, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=depth)
    poisson_mesh = poisson_mesh.compute_triangle_normals()

    # 在重建外壳上采样
    sampled_pcd = poisson_mesh.sample_points_poisson_disk(n_samples)
    return np.asarray(sampled_pcd.points)

def main(object_name, save_npy=False):
    mesh_path = os.path.join("D:\\Internship\\2025_Spring\\Data\\dexgraspnet", object_name, "merged.obj")
    mesh = load_mesh(mesh_path)

    n_gt_points = 150000
    # n_gt_points = 1000
    gt_points, gt_normals = generate_query_points_ray_casting2(mesh, n_gt_points)
    # gt_points = sample_visible_points(mesh, n_gt_points)
    # gt_points = sample_convex_hull(mesh, n_gt_points)
    # gt_points = sample_poisson_surface(mesh, n_gt_points)
    if gt_points is None or gt_points.shape[0] == 0:
        print("[ERROR] No points sampled from the mesh")
    print(f"Generated {gt_points.shape[0]} ground truth points, shape: {gt_points.shape}")

    bounds = mesh.bounds
    min_bound, max_bound = bounds[0], bounds[1]
    print(f"[INFO] Mesh min bound: {min_bound}, max bound: {max_bound}")

    # n_query_points = 20000
    # query_points = generate_query_points_ray_casting(mesh, n_query_points)
    # print(f"Generated {n_query_points} query points, shape: {query_points.shape}")

    def farthest_point_sampling(points, n_samples):
        n_points = points.shape[0]
        selected_indices = [0]
        distances = np.full(n_points, np.inf)

        for _ in range(n_samples - 1):
            last_point = points[selected_indices[-1]]
            dist = np.sum((points - last_point) ** 2, axis=1)
            distances = np.minimum(distances, dist)
            next_idx = np.argmax(distances)
            selected_indices.append(next_idx)

        return points[selected_indices]

    n_centers = PATTERN_NUM
    center_points = farthest_point_sampling(gt_points, n_centers)

    if gt_normals is not None:
        samples = {
            'min_bound': min_bound,
            'max_bound': max_bound,
            'samples': gt_points,
            'normals': gt_normals,
            'center': center_points,
            # 'query_points': query_points,
        }
    else:
        samples = {
            'min_bound': min_bound,
            'max_bound': max_bound,
            'samples': gt_points,
            'center': center_points,
            # 'query_points': query_points,
        }

    if save_npy:
        np.save(f'sample.npy', samples)
        print("Saved samples file: samples_merged_model.npy")

    visualize_pcl(samples, save_histogram=False)

if __name__ == "__main__":
    object_name = "core-bottle-1a7ba1f4c892e2da30711cdbdbc73924"
    main(object_name, save_npy=False)