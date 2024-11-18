import math

import numpy as np
from scipy.spatial.transform import Rotation
from stl import mesh


def rotate_3d_points(points, angles_degrees, center):
    """
    Rotate 3D points around the origin
    :param points: array of 3D points [n, 3]
    :param angles_degrees: angles in degrees along each axis [x, y, z]
    :param center: center of rotation. For 3D volumes, this is usually the center of the volume
    :return:
    """
    angles_radians = np.radians(angles_degrees)

    rotation_x = Rotation.from_euler('x', angles_radians[0])
    rotation_y = Rotation.from_euler('y', angles_radians[1])
    rotation_z = Rotation.from_euler('z', angles_radians[2])

    total_rotation = rotation_z * rotation_y * rotation_x

    # Translate to the origin, rotate, and translate back
    translated_points = points - center
    rotated_points = total_rotation.apply(translated_points)
    rotated_points += center

    return rotated_points


def rescale_keypoints(keypoints, keypoints_min, keypoints_max, target_shape):
    keypoints = (keypoints - keypoints_min) / (keypoints_max - keypoints_min)  # normalize keypoints to range [0, 1]
    return keypoints * target_shape  # scale keypoints to the target shape


def flip_keypoints(keypoints, volume_shape, axis):
    # Flipping a volume can be easily done by np.flip(volume, axis)
    mirrored_keypoints = keypoints.copy()

    # Find the middle of the volume along the axis
    middle = volume_shape[axis] / 2

    # Calculate displacement from the middle along the axis
    displacement = keypoints[:, axis] - middle

    # Flip coordinate relative to the middle of the volume
    mirrored_keypoints[:, axis] = middle - displacement

    return mirrored_keypoints


def pad_volume_until_divisible_by(volume: np.ndarray, divisible_by: int):
    """
    Pads the volume with zeros until each dimension is divisible by the specified number.
    This is useful for the V2V-Posenet model, which requires the input volume to be divisible by 8.
    :param volume: 3D volume
    :param divisible_by: number to which each dimension must be divisible
    :return: padded volume with dimensions divisible by the specified number
    """
    remainder = [dim % divisible_by for dim in volume.shape]
    pad_width = [(0, divisible_by - r) if r != 0 else (0, 0) for r in remainder]
    # noinspection PyTypeChecker
    return np.pad(volume, pad_width, mode='constant', constant_values=0)


def open3d_to_numpy_stl(o3d_mesh):
    vertices = np.asarray(o3d_mesh.vertices)
    faces = np.asarray(o3d_mesh.triangles)

    stl_mesh_obj = mesh.Mesh(np.zeros(faces.shape[0], dtype=mesh.Mesh.dtype))
    for i, f in enumerate(faces):
        for j in range(3):
            stl_mesh_obj.vectors[i][j] = vertices[f[j]]

    return stl_mesh_obj


def trim_volume_to_size(volume, target_size):
    target_size = tuple(min(volume.shape[i], target_size[i]) for i in range(3))
    return volume[:target_size[0], :target_size[1], :target_size[2]]


def calc_volume_size(width: int):
    """
    Calculates volume size based on the depth of the original volume.
    The volume size is returned as a tuple (width, height, depth) where depth equals given depth.
    TODO: this is imprecise which might cause 'non-uniform scaling' impacting keypoints angles
    """
    # DEPTH, HEIGHT, WIDTH = 373, 154, 249 # Original volume is (1936, 1096, 1152) -> (WIDTH, DEPTH, HEIGHT)
    WIDTH, HEIGHT, DEPTH = 1936, 1152, 28 # Comes from (1936 -> take every 7th, 1096 -> 28, 1152 -> take every 7th to 165)

    width_new = width
    #depth_new = round(DEPTH * width_new / WIDTH)
    depth_new = round(28)
    height_new = round(HEIGHT * width_new / WIDTH)

    return np.array([depth_new, height_new, width_new])


def volume_to_depth(volume):
    volume[:, -10:, :] = 0  # Remove the noise at the top of volume

    width, height, depth = volume.shape
    depth_map = np.full((width, depth), height, dtype=np.float32)

    for x in range(width):
        for z in range(depth):
            for y in range(height - 1, -1, -1):
                if volume[x, y, z] > 0:
                    depth_map[x, z] = height - y
                    break

    import matplotlib.pyplot as plt
    plt.imshow(depth_map, cmap='gray')
    plt.colorbar(label='Depth')
    plt.title('Depth Map')
    plt.show()

    # from utils.preprocessing import signal_loss_depthwise
    # volume = signal_loss_depthwise(volume, threshold=0.0, base_attenuation_rate=0.0, depth_attenuation_factor=100)

    return depth_map


def measure_inference_time(model):
    import torch
    import torch.backends.cudnn as cudnn
    from tqdm import tqdm
    import time

    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    dtype = torch.float32

    if device == torch.device('cuda'):
        torch.backends.cudnn.enabled = True
        cudnn.benchmark = True
    print('cudnn.enabled: ', torch.backends.cudnn.enabled)
    print('cudnn.benchmark: ', cudnn.benchmark)

    model = model.to(device, dtype)
    model.eval()

    num_samples = 200
    time_accum = 0
    total_start_time = time.time()
    skip_first = True
    with torch.no_grad():
        for _ in tqdm(range(num_samples)):
            x = torch.randn(1, 1, 32, 88, 144, dtype=dtype)
            x = x.to(device, dtype)

            time_start = time.time()
            res = model(x)
            # [DANGER] DO NOT REMOVE THE PRINT STATEMENT BELOW. It forces CUDA synchronization.
            # On CUDA, res = model(x) is executed asynchronously. I.e., the input is queued for GPU execution and the
            # control is returned to CPU. If the result is never used, CPU will never wait for GPU to finish execution
            # and thus time measurement will depict the amount of time it takes to QUEUE the input and not the amount
            # of time it takes to RUN the model.
            print(res.view(-1)[0])
            time_end = time.time()

            if skip_first:
                skip_first = False
                continue

            time_accum += time_end - time_start
            # print(f"Execution Time: {time_end - time_start}")

    total_end_time = time.time()
    print(f"Total Execution Time: {total_end_time - total_start_time}")
    print(f"Execution Time Average: {time_accum / (num_samples - 1)}")


def check_if_kp_within_axis_bounds(kp, axis, vol_shape):

    return kp[axis] < vol_shape[axis] and kp[axis] > 0

def check_if_kp_within_multi_axes_bounds(kp, axes, vol_shape, exhaustive_check=False):

    if exhaustive_check:
        out_of_view_axes = []
        for i in range(len(axes)):
            current_axis = axes[i]
            if not check_if_kp_within_axis_bounds(kp, current_axis, vol_shape):
                out_of_view_axes.append(current_axis)
        return tuple(out_of_view_axes)
    else:
        for i in range(len(axes)):
            current_axis = axes[i]
            if not check_if_kp_within_axis_bounds(kp, current_axis, vol_shape):
                return False
        
        return True

def translate_keypoint_into_vol(kp_out, kp_link, out_of_view_axes, vol_shape, stepsize=0.5):
    '''
    Moves a keypoint that is out of the field of view of the oct volume
    along a links axis until it is within view. 

    Parameters:
    - kp_out: the keypoint that is outside of the field of view 
    - kp_link: the other keypoint on the same link as kp_out. This
    keypoint must be in the OCT volumes field of view
    - vol_shape: (tuple) shape of volume
    - out_of_view_axes: tuple containing axes along which the keypoint is outside of 
    the field of view. 
    '''

    link = kp_link - kp_out
    link_length = np.linalg.norm(link)
    unit_link = link/link_length

    trans_dist = 0
    while trans_dist < link_length:
        trans_dist += stepsize
        l = unit_link * trans_dist
        kp_out_new = kp_out + l

        if len(out_of_view_axes) == 1:
            if check_if_kp_within_axis_bounds(kp_out_new, int(out_of_view_axes[0]), vol_shape):
                return kp_out_new    
        else:
            if check_if_kp_within_multi_axes_bounds(kp_out_new, out_of_view_axes, vol_shape):
                return kp_out_new
    
    raise Exception("The keypoint could not be translated into the OCT's field of view. Please \
                    double check that the other keypoint on the same link is within the field of view")


def ensure_keypoints_within_OCT_vol(keypoints, vol_shape, stepsize=0.5):
    '''Checks if keypoints are within OCT volumes field of view. If one or more
        are not, those keypoints are translated along their links axis until they are. 
        This assumes that each link of the magbot has at least one keypoint that 
        is within the field of view of the OCT volume. 
    '''

    for i in range(keypoints.shape[0]):
        keypoint = keypoints[i, :]

        out_of_view_axes = check_if_kp_within_multi_axes_bounds(keypoint, (0, 1, 2), vol_shape, exhaustive_check=True)
        if len(out_of_view_axes) > 0:
            if i % 2 == 0:
                kp_link = keypoints[i+1, :]
            else:
                kp_link = keypoints[i-1, :]
            
            keypoints[i, :] = translate_keypoint_into_vol(keypoint, kp_link, out_of_view_axes, vol_shape, stepsize)

    return keypoints
        

