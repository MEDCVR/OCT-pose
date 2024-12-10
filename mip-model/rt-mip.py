import numpy as np
import matplotlib.pyplot as plt
import math
import time
from numba import njit, cuda, float64, int32

def adjust_black_white_levels_numpy(data, black_threshold, white_threshold):
    """
    Adjusts the black and white levels of the volume data.
    Args:
        data (np.ndarray): The input volume data.
        black_threshold (int): The lower intensity threshold.
        white_threshold (int): The upper intensity threshold.
    Returns:
        np.ndarray: The adjusted volume data with intensities scaled to 0-255.
    """
    image = np.clip(data, black_threshold, white_threshold)
    image = (image - black_threshold) / (white_threshold - black_threshold)
    image = image * 255
    return image.astype(np.uint8)


# Non-Numba functions to compute rotation matrix and camera matrix
def euler_angles_to_rotation_matrix(yaw, pitch, roll):
    """
    Converts Euler angles (yaw, pitch, roll) to a rotation matrix.

    Args:
        yaw (float): Rotation around Z-axis in radians.
        pitch (float): Rotation around Y-axis in radians.
        roll (float): Rotation around X-axis in radians.

    Returns:
        np.ndarray: The 3x3 rotation matrix.
    """
    cy = math.cos(yaw); sy = math.sin(yaw)
    cp = math.cos(pitch); sp = math.sin(pitch)
    cr = math.cos(roll); sr = math.sin(roll)
    # Rotation about Z (yaw)
    R_z = np.array([
        [cy, -sy, 0.0],
        [sy,  cy, 0.0],
        [0.0, 0.0, 1.0]
    ], dtype=np.float64)
    # Rotation about Y (pitch)
    R_y = np.array([
        [cp, 0.0, sp],
        [0.0, 1.0, 0.0],
        [-sp,0.0, cp]
    ], dtype=np.float64)
    # Rotation about X (roll)
    R_x = np.array([
        [1.0,    0.0,   0.0],
        [0.0,   cr,  -sr],
        [0.0,   sr,   cr]
    ], dtype=np.float64)
    R = R_z @ (R_y @ R_x)
    return R

def create_camera_matrix(focal_length, cx, cy):
    """
    Creates a camera intrinsic matrix.

    Args:
        focal_length (float): Focal length in pixels.
        cx (float): Principal point x-coordinate.
        cy (float): Principal point y-coordinate.

    Returns:
        np.ndarray: The 3x3 camera intrinsic matrix.
    """
    return np.array([
        [focal_length, 0.0, cx],
        [0.0, focal_length, cy],
        [0.0, 0.0, 1.0]
    ], dtype=np.float64)

@njit(fastmath=True)
def ray_direction_in_world_numba(u, v, inv_cam, R):
    """
    Computes the world-space ray direction for a given pixel.

    Args:
        u (int): Pixel x-coordinate.
        v (int): Pixel y-coordinate.
        inv_cam (np.ndarray): Inverse of the camera intrinsic matrix.
        R (np.ndarray): Rotation matrix from camera to world coordinates.

    Returns:
        np.ndarray: The normalized direction vector in world coordinates.
    """
    # Homogeneous pixel coordinates
    ray_cam_x = inv_cam[0,0]*u + inv_cam[0,1]*v + inv_cam[0,2]*1.0
    ray_cam_y = inv_cam[1,0]*u + inv_cam[1,1]*v + inv_cam[1,2]*1.0
    ray_cam_z = inv_cam[2,0]*u + inv_cam[2,1]*v + inv_cam[2,2]*1.0

    # Normalize
    norm = math.sqrt(ray_cam_x**2 + ray_cam_y**2 + ray_cam_z**2)
    if norm == 0.0:
        return np.array([0.0, 0.0, 1.0], dtype=np.float64)  # Default direction
    ray_cam_x /= norm
    ray_cam_y /= norm
    ray_cam_z /= norm

    # Rotate to world coordinates
    dir_world_x = R[0,0]*ray_cam_x + R[0,1]*ray_cam_y + R[0,2]*ray_cam_z
    dir_world_y = R[1,0]*ray_cam_x + R[1,1]*ray_cam_y + R[1,2]*ray_cam_z
    dir_world_z = R[2,0]*ray_cam_x + R[2,1]*ray_cam_y + R[2,2]*ray_cam_z

    # Normalize the direction in world coordinates
    norm_world = math.sqrt(dir_world_x**2 + dir_world_y**2 + dir_world_z**2)
    if norm_world == 0.0:
        return np.array([0.0, 0.0, 1.0], dtype=np.float64)  # Default direction
    dir_world_x /= norm_world
    dir_world_y /= norm_world
    dir_world_z /= norm_world

    return np.array([dir_world_x, dir_world_y, dir_world_z], dtype=np.float64)

@njit(fastmath=True)
def intersect_ray_with_aabb_numba(ray_origin, ray_dir, box_min, box_max):
    """
    Finds the intersection of a ray with an Axis-Aligned Bounding Box (AABB).

    Args:
        ray_origin (np.ndarray): Origin of the ray.
        ray_dir (np.ndarray): Direction of the ray.
        box_min (np.ndarray): Minimum corner of the AABB.
        box_max (np.ndarray): Maximum corner of the AABB.

    Returns:
        tuple: (tmin, tmax) where tmin is the entry distance and tmax is the exit distance.
               Returns (-1.0, -1.0) if there's no intersection.
    """
    tmin = -1e20
    tmax = 1e20
    for i in range(3):
        if math.fabs(ray_dir[i]) < 1e-12:
            if ray_origin[i] < box_min[i] or ray_origin[i] > box_max[i]:
                return (-1.0, -1.0)  # No intersection
        else:
            t1 = (box_min[i] - ray_origin[i]) / ray_dir[i]
            t2 = (box_max[i] - ray_origin[i]) / ray_dir[i]
            t_near = min(t1, t2)
            t_far = max(t1, t2)
            if t_near > tmin:
                tmin = t_near
            if t_far < tmax:
                tmax = t_far
            if tmin > tmax:
                return (-1.0, -1.0)  # No intersection
    return (tmin, tmax)

@njit(fastmath=True)
def sample_volume_along_ray_numba(volume, sx, sy, sz, ray_origin, ray_dir, tmin, tmax, step_factor=0.5):
    """
    Samples the volume along a ray and finds the maximum intensity.

    Args:
        volume (np.ndarray): The 3D volume data.
        sx (float): Scaling factor in the X direction.
        sy (float): Scaling factor in the Y direction.
        sz (float): Scaling factor in the Z direction.
        ray_origin (np.ndarray): Origin of the ray.
        ray_dir (np.ndarray): Direction of the ray.
        tmin (float): Minimum t parameter for intersection.
        tmax (float): Maximum t parameter for intersection.
        step_factor (float): Factor to determine the step size.

    Returns:
        int: The maximum intensity encountered along the ray.
    """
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
            if val > max_val:
                max_val = val

        t += smallest_step_world
    return max_val

@njit(parallel=True, fastmath=True)
def generate_mip_numba(volume, scaling, camera_position, R, inv_cam, img_h, img_w, box_min, box_max, step_factor=0.5):
    """
    Generates a Maximum Intensity Projection (MIP) image using ray-casting.

    Args:
        volume (np.ndarray): The 3D volume data.
        scaling (tuple): Scaling factors (sx, sy, sz).
        camera_position (np.ndarray): Position of the camera in world coordinates.
        R (np.ndarray): Rotation matrix from camera to world coordinates.
        inv_cam (np.ndarray): Inverse of the camera intrinsic matrix.
        img_h (int): Height of the output image.
        img_w (int): Width of the output image.
        box_min (np.ndarray): Minimum corner of the AABB.
        box_max (np.ndarray): Maximum corner of the AABB.
        step_factor (float): Step factor for ray sampling.

    Returns:
        np.ndarray: The generated MIP image.
    """
    D, H, W = volume.shape
    sx, sy, sz = scaling

    mip_image = np.zeros((img_h, img_w), dtype=np.uint8)
    
    for v in prange(img_h):
        for u in range(img_w):
            # Compute ray direction
            dir_world = ray_direction_in_world_numba(u, v, inv_cam, R)
            # Compute intersection with the volume
            tmin, tmax = intersect_ray_with_aabb_numba(camera_position, dir_world, box_min, box_max)
            if tmin >= 0.0 and tmax > tmin:
                # Sample along the ray
                val = sample_volume_along_ray_numba(volume, sx, sy, sz, camera_position, dir_world, tmin, tmax, step_factor)
                mip_image[v, u] = val
    return mip_image

@cuda.jit
def generate_mip_cuda(volume, scaling, R, inv_cam, camera_position, box_min, box_max, mip_image, step_factor):
    """
    CUDA kernel to generate MIP image via ray-casting.
    """
    i, j = cuda.grid(2)
    img_h, img_w = mip_image.shape

    if i >= img_h or j >= img_w:
        return

    # Compute normalized device coordinates
    u = j
    v = i

    # Ray direction in camera coordinates
    ray_cam_x = inv_cam[0,0]*u + inv_cam[0,1]*v + inv_cam[0,2]*1.0
    ray_cam_y = inv_cam[1,0]*u + inv_cam[1,1]*v + inv_cam[1,2]*1.0
    ray_cam_z = inv_cam[2,0]*u + inv_cam[2,1]*v + inv_cam[2,2]*1.0

    # Normalize the ray direction
    norm = math.sqrt(ray_cam_x**2 + ray_cam_y**2 + ray_cam_z**2)
    if norm == 0.0:
        dir_world_x = 0.0
        dir_world_y = 0.0
        dir_world_z = 1.0
    else:
        ray_cam_x /= norm
        ray_cam_y /= norm
        ray_cam_z /= norm

        # Rotate to world coordinates
        dir_world_x = R[0,0]*ray_cam_x + R[0,1]*ray_cam_y + R[0,2]*ray_cam_z
        dir_world_y = R[1,0]*ray_cam_x + R[1,1]*ray_cam_y + R[1,2]*ray_cam_z
        dir_world_z = R[2,0]*ray_cam_x + R[2,1]*ray_cam_y + R[2,2]*ray_cam_z

        # Normalize the world direction
        norm_world = math.sqrt(dir_world_x**2 + dir_world_y**2 + dir_world_z**2)
        if norm_world == 0.0:
            dir_world_x = 0.0
            dir_world_y = 0.0
            dir_world_z = 1.0
        else:
            dir_world_x /= norm_world
            dir_world_y /= norm_world
            dir_world_z /= norm_world

    # Ray origin
    ox, oy, oz = camera_position[0], camera_position[1], camera_position[2]

    # Ray direction
    dx, dy, dz = dir_world_x, dir_world_y, dir_world_z

    # Ray-box intersection
    tmin = -1e20
    tmax = 1e20
    for k in range(3):
        if k == 0:
            origin = ox
            direction = dx
            bmin = box_min[0]
            bmax = box_max[0]
        elif k == 1:
            origin = oy
            direction = dy
            bmin = box_min[1]
            bmax = box_max[1]
        else:
            origin = oz
            direction = dz
            bmin = box_min[2]
            bmax = box_max[2]

        if math.fabs(direction) < 1e-12:
            if origin < bmin or origin > bmax:
                tmin = 1e20
                tmax = -1e20
                break
            else:
                continue
        t1 = (bmin - origin) / direction
        t2 = (bmax - origin) / direction
        t_near = min(t1, t2)
        t_far = max(t1, t2)

        if t_near > tmin:
            tmin = t_near
        if t_far < tmax:
            tmax = t_far
        if tmin > tmax:
            break

    if tmin > tmax or tmax < 0.0:
        mip_image[i, j] = 0
        return

    if tmin < 0.0:
        tmin = 0.0

    # Sampling along the ray
    max_val = 0
    smallest_step_world = min(scaling[0], scaling[1], scaling[2]) * step_factor
    t = tmin
    while t <= tmax:
        px = ox + t * dx
        py = oy + t * dy
        pz = oz + t * dz

        # Convert world coordinates to voxel indices
        x_idx = int(round(px / scaling[0] + volume.shape[0] / 2))
        y_idx = int(round(py / scaling[1] + volume.shape[1] / 2))
        z_idx = int(round(pz / scaling[2] + volume.shape[2] / 2))

        if 0 <= x_idx < volume.shape[0] and 0 <= y_idx < volume.shape[1] and 0 <= z_idx < volume.shape[2]:
            val = volume[x_idx, y_idx, z_idx]
            if val > max_val:
                max_val = val

        t += smallest_step_world

    mip_image[i, j] = max_val


if __name__ == "__main__":
    # Load and preprocess volume
    downsample_factor = 16
    volume_path = "/home/medcvr/nirmal/data/July 2/mirror+occlusion/2_preview.npy"
    oct_volume_full = np.load(volume_path)
    print("Original Volume Shape:", oct_volume_full.shape)

    # Remove noise at the top of volume (optional)
    oct_volume_full[0, :, :, :100] = 0

    # Downsample the last two dimensions by the specified factor
    oct_volume = oct_volume_full[0, :, ::downsample_factor, ::downsample_factor]
    print("Downsampled Volume Shape:", oct_volume.shape)

    # Adjust black and white levels using NumPy
    oct_volume = adjust_black_white_levels_numpy(oct_volume, black_threshold=130, white_threshold=160)
    print("Adjusted Volume Stats:", oct_volume.shape, oct_volume.dtype, oct_volume.min(), oct_volume.max())

    # Define scaling after downsampling
    scaling = (
        15.876 * 40,                   # D dimension scaling
        13.481 * downsample_factor,    # H dimension scaling
        9.375 * downsample_factor      # W dimension scaling
    )
    print("Scaling Factors:", scaling)

    # Image and camera parameters
    image_size = (128, 128)  # (height, width)
    focal_length = 128.0
    principal_point = (image_size[1] / 2, image_size[0] / 2)

    # Define camera orientation for a 45-degree view
    yaw = math.radians(45)
    pitch = 0.0
    roll = 0.0

    # Compute rotation matrix
    R = euler_angles_to_rotation_matrix(yaw, pitch, roll)

    # Compute camera matrix and its inverse
    camera_matrix = create_camera_matrix(focal_length, principal_point[0], principal_point[1])
    inv_cam = np.linalg.inv(camera_matrix)

    # Define camera position far along negative Z-axis
    camera_position = np.array([0.0, 0.0, -40000.0], dtype=np.float64)

    # Define volume bounding box
    box_min = np.array([
        -(oct_volume.shape[0]/2)*scaling[0],
        -(oct_volume.shape[1]/2)*scaling[1],
        -(oct_volume.shape[2]/2)*scaling[2]
    ], dtype=np.float64)
    box_max = np.array([
        (oct_volume.shape[0]/2)*scaling[0],
        (oct_volume.shape[1]/2)*scaling[1],
        (oct_volume.shape[2]/2)*scaling[2]
    ], dtype=np.float64)

    # Transfer data to GPU
    volume_gpu = cuda.to_device(oct_volume)
    R_gpu = cuda.to_device(R)
    inv_cam_gpu = cuda.to_device(inv_cam)
    camera_position_gpu = cuda.to_device(camera_position)
    box_min_gpu = cuda.to_device(box_min)
    box_max_gpu = cuda.to_device(box_max)

    # Allocate memory for the MIP image on the GPU
    mip_image_gpu = cuda.device_array(image_size, dtype=np.uint8)

    # Define CUDA grid dimensions
    threads_per_block = (16, 16)
    blocks_per_grid_x = math.ceil(image_size[0] / threads_per_block[0])
    blocks_per_grid_y = math.ceil(image_size[1] / threads_per_block[1])
    blocks_per_grid = (blocks_per_grid_x, blocks_per_grid_y)

    # Start the timer
    start_time = time.time()

    # Launch the CUDA kernel
    generate_mip_cuda[blocks_per_grid, threads_per_block](
        volume_gpu,
        scaling,
        R_gpu,
        inv_cam_gpu,
        camera_position_gpu,
        box_min_gpu,
        box_max_gpu,
        mip_image_gpu,
        0.5  # step_factor
    )

    # Wait for the kernel to finish
    cuda.synchronize()

    # Retrieve the MIP image from the GPU
    mip_img = mip_image_gpu.copy_to_host()

    # End the timer
    end_time = time.time()

    print("Max pixel value in MIP:", mip_img.max())
    print("Rendering time: {:.2f}s".format(end_time - start_time))

    # Display the MIP image
    plt.figure(figsize=(6,6))
    plt.imshow(mip_img, cmap='gray')
    plt.title("45° MIP View (GPU-Accelerated)")
    plt.axis('off')
    plt.show()
