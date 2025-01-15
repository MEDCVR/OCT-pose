import numpy as np
import matplotlib.pyplot as plt
import math
import time
import torch

def adjust_black_white_levels_numpy(data, black_threshold, white_threshold):
    image = np.clip(data, black_threshold, white_threshold)
    image = (image - black_threshold) / (white_threshold - black_threshold)
    image = image * 255
    return image.astype(np.uint8)

def euler_angles_to_rotation_matrix(yaw, pitch, roll):
    cy = math.cos(yaw); sy = math.sin(yaw)
    cp = math.cos(pitch); sp = math.sin(pitch)
    cr = math.cos(roll); sr = math.sin(roll)
    R_z = np.array([[cy, -sy, 0.0], [sy,  cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    R_y = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp,0.0, cp]], dtype=np.float64)
    R_x = np.array([[1.0,    0.0,   0.0], [0.0,   cr,  -sr], [0.0,   sr,   cr]], dtype=np.float64)
    return R_z @ (R_y @ R_x)

def create_camera_matrix(focal_length, cx, cy):
    return np.array([[focal_length, 0.0, cx], [0.0, focal_length, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

def generate_hemisphere_viewpoints(num_views_pitch, num_views_yaw):
    """Generates viewpoints covering the upper hemisphere.

    Args:
      num_views_pitch: Number of pitch angles to sample.
      num_views_yaw: Number of yaw angles to sample.

    Returns:
      A list of dictionaries, where each dictionary contains 'yaw', 'pitch', and 'roll' angles (in radians).
    """

    viewpoints = []

    for i in range(num_views_pitch):
      pitch = math.radians(i * 90 / (num_views_pitch - 1)) # 0 to 90 degrees
    
      for j in range(num_views_yaw):
          yaw = math.radians(j * 360 / num_views_yaw) # 0 to 360 degrees
          viewpoints.append({'yaw': yaw, 'pitch': pitch, 'roll': 0.0})

    return viewpoints

def generate_all_mip_views_torch(volume, scaling, all_R, inv_cam, camera_positions, box_min, box_max, step_factor=0.5):
    device = volume.device
    num_views, img_h, img_w = camera_positions.shape[0], 128, 128
    
    # Create coordinate grid
    u, v = torch.meshgrid(torch.arange(img_w, device=device), 
                         torch.arange(img_h, device=device),
                         indexing='xy')
    
    # Expand coordinates for batch processing
    u = u.unsqueeze(0).expand(num_views, -1, -1)
    v = v.unsqueeze(0).expand(num_views, -1, -1)
    
    # Calculate ray directions in camera space
    ray_cam = torch.stack([
        inv_cam[0,0]*u + inv_cam[0,1]*v + inv_cam[0,2],
        inv_cam[1,0]*u + inv_cam[1,1]*v + inv_cam[1,2],
        inv_cam[2,0]*u + inv_cam[2,1]*v + inv_cam[2,2]
    ], dim=-1)
    
    # Normalize ray directions
    ray_cam = ray_cam / torch.norm(ray_cam, dim=-1, keepdim=True).clamp(min=1e-10)
    
    # Transform rays to world space
    all_R = all_R.to(device)
    ray_world = torch.bmm(all_R, ray_cam.reshape(num_views, -1, 3).transpose(1, 2))
    ray_world = ray_world.transpose(1, 2).reshape(num_views, img_h, img_w, 3)
    ray_world = ray_world / torch.norm(ray_world, dim=-1, keepdim=True).clamp(min=1e-10)
    
    # Prepare camera positions for broadcasting
    camera_positions = camera_positions.view(num_views, 1, 1, 3).expand(-1, img_h, img_w, 3)
    
    # Calculate ray-box intersection
    box_min = box_min.to(device)
    box_max = box_max.to(device)
    
    # Vectorized ray-box intersection
    t1 = (box_min - camera_positions) / (ray_world + 1e-10)
    t2 = (box_max - camera_positions) / (ray_world + 1e-10)
    
    tmin = torch.max(torch.min(t1, t2), dim=-1)[0]
    tmax = torch.min(torch.max(t1, t2), dim=-1)[0]
    
    # Initialize result tensor
    all_mip_images = torch.zeros((num_views, img_h, img_w), device=device)
    
    # Sample points along rays
    smallest_step_world = min(scaling) * step_factor
    num_steps = int((tmax.max() - tmin.min()) / smallest_step_world) + 1
    t = torch.linspace(0, 1, num_steps, device=device)
    t = t.view(1, 1, 1, -1).expand(num_views, img_h, img_w, -1)
    tmin = tmin.unsqueeze(-1)
    tmax = tmax.unsqueeze(-1)
    t = tmin + (tmax - tmin) * t
    
    # Generate sample points
    ray_world = ray_world.unsqueeze(-2)
    camera_positions = camera_positions.unsqueeze(-2)
    points = camera_positions + t.unsqueeze(-1) * ray_world
    
    # Convert world coordinates to volume indices
    points = points / torch.tensor(scaling, device=device)
    points = points + torch.tensor([volume.shape[0]/2, volume.shape[1]/2, volume.shape[2]/2], device=device)
    points = points.round().long()
    
    # Mask valid points
    valid_points = (points[..., 0] >= 0) & (points[..., 0] < volume.shape[0]) & \
                  (points[..., 1] >= 0) & (points[..., 1] < volume.shape[1]) & \
                  (points[..., 2] >= 0) & (points[..., 2] < volume.shape[2])
    
    # Sample volume
    values = torch.zeros_like(t)
    valid_points_expanded = valid_points.unsqueeze(-1).expand(-1, -1, -1, -1, 3)
    points[~valid_points_expanded] = 0
    values = volume[points[..., 0], points[..., 1], points[..., 2]]
    values[~valid_points] = 0
    
    # Get maximum values along ray
    all_mip_images = values.max(dim=-1)[0]
    
    return all_mip_images

if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load and preprocess volume
    downsample_factor = 16
    volume_path = "/home/medcvr/nirmal/data/July 2/mirror+occlusion/2_preview.npy"
    volume_path = "E:\\pose-estimation\\data\\July 2\\mirror\\2_preview.npy"
    oct_volume_full = np.load(volume_path)
    oct_volume = oct_volume_full[0, :, ::downsample_factor, ::downsample_factor]
    oct_volume = adjust_black_white_levels_numpy(oct_volume, black_threshold=130, white_threshold=160)
    oct_volume[:, :, :100//downsample_factor] = 0
    
    # Convert volume to PyTorch tensor
    volume_gpu = torch.from_numpy(oct_volume).to(device)
    
    scaling = (15.876 * 40, 13.481 * downsample_factor, 9.375 * downsample_factor)
    image_size = (128, 128)
    focal_length = 128.0
    principal_point = (image_size[1] / 2, image_size[0] / 2)
    camera_position = torch.tensor([0.0, 0.0, -40000.0], device=device)
    box_min = torch.tensor([-(oct_volume.shape[0]/2)*scaling[0], 
                           -(oct_volume.shape[1]/2)*scaling[1], 
                           -(oct_volume.shape[2]/2)*scaling[2]], device=device)
    box_max = -box_min

    num_views_pitch = 10
    num_views_yaw = 10
    viewpoints = generate_hemisphere_viewpoints(num_views_pitch, num_views_yaw)

    # Convert matrices to PyTorch tensors
    R_matrices = []
    camera_positions = []
    for vp in viewpoints:
        R = euler_angles_to_rotation_matrix(vp['yaw'], vp['pitch'], vp['roll'])
        R_matrices.append(R)
        new_camera_position = -(R @ -camera_position.cpu().numpy())
        camera_positions.append(new_camera_position)

    R_matrices = torch.tensor(np.array(R_matrices), device=device)
    camera_positions = torch.tensor(np.array(camera_positions), device=device)
    inv_cam = torch.tensor(np.linalg.inv(create_camera_matrix(focal_length, 
                          principal_point[0], principal_point[1])), device=device)

    # Warm-up run
    _ = generate_all_mip_views_torch(volume_gpu, scaling, R_matrices, inv_cam,
                                   camera_positions, box_min, box_max)
    
    # Benchmark
    start_time = time.time()
    for _ in range(5):
        all_mip_images = generate_all_mip_views_torch(volume_gpu, scaling, R_matrices,
                                                     inv_cam, camera_positions, 
                                                     box_min, box_max)
    torch.cuda.synchronize()
    end_time = time.time()
    
    avg_time = (end_time - start_time) / 5
    print(f"Average rendering time for all views (GPU): {avg_time:.2f}s")

    # Display results
    all_mip_images = all_mip_images.cpu().numpy()
    num_rows = 10
    num_cols = 10
    fig, axes = plt.subplots(num_rows, num_cols, figsize=(20, 10))
    plt.subplots_adjust(hspace=0.4, wspace=0.4)
    axes = axes.flatten()
    
    for i, mip_img in enumerate(all_mip_images):
        ax = axes[i]
        ax.imshow(mip_img, cmap='gray')
        ax.set_title(f"Yaw: {math.degrees(viewpoints[i]['yaw']):.0f}° \n"
                    f"Pitch:{math.degrees(viewpoints[i]['pitch']):.0f}° \n"
                    f"Roll: {math.degrees(viewpoints[i]['roll']):.0f}°")
        ax.axis('off')
    
    for j in range(i+1, num_rows*num_cols):
        axes[j].axis('off')

    plt.tight_layout()
    plt.show()