import numpy as np
import matplotlib.pyplot as plt
import math
import time
from numba import njit, cuda, float64, int32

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

@njit(fastmath=True)
def ray_direction_in_world_numba(u, v, inv_cam, R):
    ray_cam_x = inv_cam[0,0]*u + inv_cam[0,1]*v + inv_cam[0,2]*1.0
    ray_cam_y = inv_cam[1,0]*u + inv_cam[1,1]*v + inv_cam[1,2]*1.0
    ray_cam_z = inv_cam[2,0]*u + inv_cam[2,1]*v + inv_cam[2,2]*1.0
    norm = math.sqrt(ray_cam_x**2 + ray_cam_y**2 + ray_cam_z**2)
    if norm == 0.0: return np.array([0.0, 0.0, 1.0], dtype=np.float64)
    ray_cam_x /= norm; ray_cam_y /= norm; ray_cam_z /= norm
    dir_world_x = R[0,0]*ray_cam_x + R[0,1]*ray_cam_y + R[0,2]*ray_cam_z
    dir_world_y = R[1,0]*ray_cam_x + R[1,1]*ray_cam_y + R[1,2]*ray_cam_z
    dir_world_z = R[2,0]*ray_cam_x + R[2,1]*ray_cam_y + R[2,2]*ray_cam_z
    norm_world = math.sqrt(dir_world_x**2 + dir_world_y**2 + dir_world_z**2)
    if norm_world == 0.0: return np.array([0.0, 0.0, 1.0], dtype=np.float64)
    dir_world_x /= norm_world; dir_world_y /= norm_world; dir_world_z /= norm_world
    return np.array([dir_world_x, dir_world_y, dir_world_z], dtype=np.float64)

@njit(fastmath=True)
def intersect_ray_with_aabb_numba(ray_origin, ray_dir, box_min, box_max):
    tmin = -1e20; tmax = 1e20
    for i in range(3):
        if math.fabs(ray_dir[i]) < 1e-12:
            if ray_origin[i] < box_min[i] or ray_origin[i] > box_max[i]: return (-1.0, -1.0)
        else:
            t1 = (box_min[i] - ray_origin[i]) / ray_dir[i]
            t2 = (box_max[i] - ray_origin[i]) / ray_dir[i]
            t_near = min(t1, t2); t_far = max(t1, t2)
            if t_near > tmin: tmin = t_near
            if t_far < tmax: tmax = t_far
            if tmin > tmax: return (-1.0, -1.0)
    return (tmin, tmax)

@njit(fastmath=True)
def sample_volume_along_ray_numba(volume, sx, sy, sz, ray_origin, ray_dir, tmin, tmax, step_factor=0.5):
    D, H, W = volume.shape
    max_val = 0
    smallest_step_world = min(sx, sy, sz) * step_factor
    t = tmin if tmin > 0 else 0.0
    while t <= tmax:
        p0 = ray_origin[0] + t * ray_dir[0]
        p1 = ray_origin[1] + t * ray_dir[1]
        p2 = ray_origin[2] + t * ray_dir[2]
        x_idx = int(round(p0 / sx + D / 2))
        y_idx = int(round(p1 / sy + H / 2))
        z_idx = int(round(p2 / sz + W / 2))
        if 0 <= x_idx < D and 0 <= y_idx < H and 0 <= z_idx < W:
            val = volume[x_idx, y_idx, z_idx]
            if val > max_val: max_val = val
        t += smallest_step_world
    return max_val

@cuda.jit
def generate_all_mip_views_cuda(volume, scaling, all_R, inv_cam, camera_positions, box_min, box_max, all_mip_images, step_factor):
    block_x, block_y, block_z = cuda.blockIdx.x, cuda.blockIdx.y, cuda.blockIdx.z
    thread_x, thread_y = cuda.threadIdx.x, cuda.threadIdx.y
    bdim_x, bdim_y, bdim_z = cuda.blockDim.x, cuda.blockDim.y, cuda.blockDim.z

    j = block_x * bdim_x + thread_x
    i = block_y * bdim_y + thread_y
    view_index = block_z

    num_views = all_mip_images.shape[0]
    img_h, img_w = all_mip_images.shape[1:]

    if view_index >= num_views or i >= img_h or j >= img_w:
        return

    R = all_R[view_index]
    camera_position = camera_positions[view_index]

    u = j
    v = i

    ray_cam_x = inv_cam[0,0]*u + inv_cam[0,1]*v + inv_cam[0,2]*1.0
    ray_cam_y = inv_cam[1,0]*u + inv_cam[1,1]*v + inv_cam[1,2]*1.0
    ray_cam_z = inv_cam[2,0]*u + inv_cam[2,1]*v + inv_cam[2,2]*1.0

    norm = math.sqrt(ray_cam_x**2 + ray_cam_y**2 + ray_cam_z**2)
    if norm == 0.0:
        dir_world_x = 0.0; dir_world_y = 0.0; dir_world_z = 1.0
    else:
        ray_cam_x /= norm; ray_cam_y /= norm; ray_cam_z /= norm
        dir_world_x = R[0,0]*ray_cam_x + R[0,1]*ray_cam_y + R[0,2]*ray_cam_z
        dir_world_y = R[1,0]*ray_cam_x + R[1,1]*ray_cam_y + R[1,2]*ray_cam_z
        dir_world_z = R[2,0]*ray_cam_x + R[2,1]*ray_cam_y + R[2,2]*ray_cam_z
        norm_world = math.sqrt(dir_world_x**2 + dir_world_y**2 + dir_world_z**2)
        if norm_world == 0.0:
            dir_world_x = 0.0; dir_world_y = 0.0; dir_world_z = 1.0
        else:
            dir_world_x /= norm_world; dir_world_y /= norm_world; dir_world_z /= norm_world

    ox, oy, oz = camera_position[0], camera_position[1], camera_position[2]
    dx, dy, dz = dir_world_x, dir_world_y, dir_world_z

    tmin = -1e20; tmax = 1e20
    for k in range(3):
        if k == 0: origin = ox; direction = dx; bmin = box_min[0]; bmax = box_max[0]
        elif k == 1: origin = oy; direction = dy; bmin = box_min[1]; bmax = box_max[1]
        else: origin = oz; direction = dz; bmin = box_min[2]; bmax = box_max[2]

        if math.fabs(direction) < 1e-12:
            if origin < bmin or origin > bmax: tmin = 1e20; tmax = -1e20; break
            else: continue
        t1 = (bmin - origin) / direction
        t2 = (bmax - origin) / direction
        t_near = min(t1, t2); t_far = max(t1, t2)
        if t_near > tmin: tmin = t_near
        if t_far < tmax: tmax = t_far
        if tmin > tmax: break

    if tmin > tmax or tmax < 0.0:
        all_mip_images[view_index, i, j] = 0
        return

    if tmin < 0.0: tmin = 0.0

    max_val = 0
    smallest_step_world = min(scaling[0], scaling[1], scaling[2]) * step_factor
    t = tmin
    while t <= tmax:
        px = ox + t * dx
        py = oy + t * dy
        pz = oz + t * dz
        x_idx = int(round(px / scaling[0] + volume.shape[0] / 2))
        y_idx = int(round(py / scaling[1] + volume.shape[1] / 2))
        z_idx = int(round(pz / scaling[2] + volume.shape[2] / 2))
        if 0 <= x_idx < volume.shape[0] and 0 <= y_idx < volume.shape[1] and 0 <= z_idx < volume.shape[2]:
            val = volume[x_idx, y_idx, z_idx]
            if val > max_val: max_val = val
        t += smallest_step_world

    all_mip_images[view_index, i, j] = max_val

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


if __name__ == "__main__":
    # Load and preprocess volume
    downsample_factor = 16
    volume_path = "/home/medcvr/nirmal/data/July 2/mirror+occlusion/2_preview.npy"
    oct_volume_full = np.load(volume_path)
    oct_volume = oct_volume_full[0, :, ::downsample_factor, ::downsample_factor]
    oct_volume = adjust_black_white_levels_numpy(oct_volume, black_threshold=130, white_threshold=160)
    oct_volume[:, :, :100//downsample_factor] = 0
    scaling = (15.876 * 40, 13.481 * downsample_factor, 9.375 * downsample_factor)
    image_size = (128, 128)
    focal_length = 128.0
    principal_point = (image_size[1] / 2, image_size[0] / 2)
    camera_position = np.array([0.0, 0.0, -40000.0], dtype=np.float64)
    box_min = np.array([-(oct_volume.shape[0]/2)*scaling[0], -(oct_volume.shape[1]/2)*scaling[1], -(oct_volume.shape[2]/2)*scaling[2]], dtype=np.float64)
    box_max = np.array([(oct_volume.shape[0]/2)*scaling[0], (oct_volume.shape[1]/2)*scaling[1], (oct_volume.shape[2]/2)*scaling[2]], dtype=np.float64)

   # Define different viewpoints (50)
    num_views = 100

    num_views_pitch = 10  # Adjust for desired density in pitch
    num_views_yaw = 10   # Adjust for desired density in yaw
    # Viewpoints generator
    viewpoints = generate_hemisphere_viewpoints(num_views_pitch, num_views_yaw)


    R_matrices = []
    camera_positions = []
    for vp in viewpoints:
        # Calculate the rotation matrix
        R = euler_angles_to_rotation_matrix(vp['yaw'], vp['pitch'], vp['roll'])
        R_matrices.append(R)
        # Move camera from origin using transformation
        new_camera_position = - (R @ -camera_position)
        camera_positions.append(new_camera_position)
        
    
    volume_gpu = cuda.to_device(oct_volume)
    R_matrices_gpu = cuda.to_device(np.array(R_matrices))
    camera_positions_gpu = cuda.to_device(np.array(camera_positions))
    inv_cam_gpu = cuda.to_device(np.linalg.inv(create_camera_matrix(focal_length, principal_point[0], principal_point[1])))
    box_min_gpu = cuda.to_device(box_min)
    box_max_gpu = cuda.to_device(box_max)
    # Allocate memory for all MIP images on the GPU
    all_mip_images_gpu = cuda.device_array((num_views, image_size[0], image_size[1]), dtype=np.uint8)

    # Define CUDA grid dimensions for 3D grid
    threads_per_block = (16, 16, 1)
    blocks_per_grid_x = math.ceil(image_size[1] / threads_per_block[0])
    blocks_per_grid_y = math.ceil(image_size[0] / threads_per_block[1])
    blocks_per_grid_z = num_views
    blocks_per_grid = (int(blocks_per_grid_x), int(blocks_per_grid_y), int(blocks_per_grid_z))


    # Launch the CUDA kernel
    generate_all_mip_views_cuda[blocks_per_grid, threads_per_block](
        volume_gpu,
        scaling,
        R_matrices_gpu,
        inv_cam_gpu,
        camera_positions_gpu,
        box_min_gpu,
        box_max_gpu,
        all_mip_images_gpu,
        0.5
    )

    # Wait for the kernel to finish
    cuda.synchronize()
    
    # Start the timer after the warm-up
    start_time = time.time()
    for _ in range(5):
        # Launch the CUDA kernel
        generate_all_mip_views_cuda[blocks_per_grid, threads_per_block](
            volume_gpu,
            scaling,
            R_matrices_gpu,
            inv_cam_gpu,
            camera_positions_gpu,
            box_min_gpu,
            box_max_gpu,
            all_mip_images_gpu,
            0.5
        )

    # Wait for the kernel to finish
    cuda.synchronize()
    
    # Retrieve the MIP images from the GPU
    all_mip_images = all_mip_images_gpu.copy_to_host()

    # End the timer
    end_time = time.time()
    
    total_time = end_time - start_time
    avg_time = total_time/5

    print("Average rendering time for all views (GPU): {:.2f}s".format(avg_time))


    # Display the generated MIP images
    num_rows = 10  # You can adjust these based on what you need
    num_cols = 10  # Adjust as needed for more space
    fig, axes = plt.subplots(num_rows, num_cols, figsize=(20, 10))
    plt.subplots_adjust(hspace=0.4, wspace=0.4)  # Add horizontal and vertical spacing
    axes = axes.flatten()
    for i, mip_img in enumerate(all_mip_images):
        ax = axes[i]
        ax.imshow(mip_img, cmap='gray')
        ax.set_title(f"Yaw: {math.degrees(viewpoints[i]['yaw']):.0f}° Pitch:{math.degrees(viewpoints[i]['pitch']):.0f}° Roll: {math.degrees(viewpoints[i]['roll']):.0f}°")
        ax.axis('off')
    for j in range (i+1, num_rows*num_cols): # Remove the unused axes
        axes[j].axis('off')

    plt.tight_layout()
    plt.show()