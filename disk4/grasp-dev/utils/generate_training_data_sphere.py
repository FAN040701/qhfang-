import os
import trimesh
from scipy.spatial import cKDTree
import numpy as np
import matplotlib.pyplot as plt
import open3d as o3d

PATTERN_NUM = 10

def load_mesh(file_path):
    mesh = trimesh.load(file_path)
    return mesh

def visualize_pcl(samples, save_histogram=False):
    gt_points = samples['samples']
    query_points = samples.get('query_points', None)
    center_points = samples['center']
    
    pcd_gt = o3d.geometry.PointCloud()
    pcd_gt.points = o3d.utility.Vector3dVector(gt_points)
    pcd_gt.paint_uniform_color([0, 0.8, 0])
    
    pcd_centers = o3d.geometry.PointCloud()
    pcd_centers.points = o3d.utility.Vector3dVector(center_points)
    pcd_centers.paint_uniform_color([1, 0, 0])

    print(f"gt_points: {gt_points.shape}, center_points: {center_points.shape}")
    
    geometries = [pcd_gt, pcd_centers]
    
    if query_points is not None:
        pcd_query = o3d.geometry.PointCloud()
        pcd_query.points = o3d.utility.Vector3dVector(query_points)
        pcd_query.paint_uniform_color([0, 0, 1])
        geometries.append(pcd_query)
    
    def compute_stats(points, name):
        tree = cKDTree(points)
        distances, _ = tree.query(points, k=2)
        mean_dist = np.mean(distances[:, 1])
        std_dist = np.std(distances[:, 1])
        min_dist = np.min(distances[:, 1])
        max_dist = np.max(distances[:, 1])
        bounds = np.max(points, axis=0) - np.min(points, axis=0)
        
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

def generate_query_points_ray_casting(mesh, n_query_points, padding_size=0.75, perturbation_strength=0.4):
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
    
    # Introduce random perturbation to the ray directions
    random_perturbations = np.random.uniform(-perturbation_strength, perturbation_strength, directions.shape)
    perturbed_directions = directions + random_perturbations
    
    # Normalize the perturbed directions
    norms = np.linalg.norm(perturbed_directions, axis=1, keepdims=True)
    perturbed_directions /= norms  # Normalize to unit length

    # Cast rays towards the mesh
    intersections, ray_indices, _ = mesh.ray.intersects_location(
        ray_origins=origins,
        ray_directions=-perturbed_directions  # Point towards mesh (inward)
    )

    # Filter to get the closest intersection for each ray
    unique_rays = np.unique(ray_indices)
    valid_intersections = []
    for ray_idx in unique_rays:
        mask = ray_indices == ray_idx
        if mask.any():
            ray_intersections = intersections[mask]
            distances = np.sum((ray_intersections - origins[ray_idx]) ** 2, axis=1)
            closest_idx = np.argmin(distances)
            valid_intersections.append(ray_intersections[closest_idx])

    query_points = np.array(valid_intersections)
    print(f"Generated {len(query_points)} sample points from ray casting")

    # If we have more points, randomly subsample
    if len(query_points) > n_query_points:
        indices = np.random.choice(len(query_points), n_query_points, replace=False)
        query_points = query_points[indices]

    return query_points

def main(object_name, save_npy=True):
    mesh_path = os.path.join("D:\\Internship\\2025_Spring\\Data\\dexgraspnet", object_name, "merged.obj")
    mesh = load_mesh(mesh_path)

    n_gt_points = 200000
    gt_points = generate_query_points_ray_casting(mesh, n_gt_points)
    print(f"Generated {n_gt_points} ground truth points, shape: {gt_points.shape}")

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

    samples = {
        'min_bound': min_bound,
        'max_bound': max_bound,
        'samples': gt_points,
        'center': center_points,
        # 'query_points': query_points,
    }

    if save_npy:
        np.save(f'sample.npy', samples)
        print("Generated samples file: samples_merged_model.npy")

    visualize_pcl(samples, save_histogram=False)

if __name__ == "__main__":
    object_name = "core-bottle-1a7ba1f4c892e2da30711cdbdbc73924"
    main(object_name, save_npy=False)