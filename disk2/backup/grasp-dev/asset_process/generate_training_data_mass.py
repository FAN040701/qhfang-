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
    
    # If we have more points, randomly subsample
    if len(query_points) > n_query_points:
        indices = np.random.choice(len(query_points), n_query_points, replace=False)
        query_points = query_points[indices]

    return query_points

def sample(target_path, save_npy=True):
    mesh_path = os.path.join(target_path, "merged.obj")
    mesh = load_mesh(mesh_path)

    n_gt_points = 200000
    gt_points = generate_query_points_ray_casting(mesh, n_gt_points)
    
    bounds = mesh.bounds
    min_bound, max_bound = bounds[0], bounds[1]
    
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
        save_path = os.path.join(target_path, "sample.npy")
        if os.path.exists(save_path):
            os.remove(save_path)

        np.save(save_path, samples)
        print(f"Saved samples to {save_path}")

if __name__ == "__main__":
    source_path = "D:\\Internship\\2025_Spring\\Data\\dexgraspnet"
    cnt = 0
    error_lst = []
    for subfolder in os.listdir(source_path):
        subfolder_path = os.path.join(source_path, subfolder)
        if os.path.isdir(subfolder_path):
            try:
                sample(subfolder_path, save_npy=True)
                cnt += 1
            except Exception as e:
                error_lst.append(subfolder_path)
                print(f"处理 {subfolder_path} 时出错: {e}")
                continue

    print(f"Processed {cnt} objects.")
    if error_lst:
        print(f"Errors occurred in the following objects: {error_lst}")
    else:
        print("No errors occurred.")
