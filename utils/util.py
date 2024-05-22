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


def calc_volume_size(depth: int):
    """
    Calculates volume size based on the depth of the original volume.
    The volume size is returned as a tuple (width, height, depth) where depth equals given depth.
    TODO: this is imprecise which might cause 'non-uniform scaling' impacting keypoints angles
    """
    DEPTH, HEIGHT, WIDTH = 373, 154, 249

    depth_new = depth
    height_new = round(HEIGHT * depth_new / DEPTH)
    width_new = round(WIDTH * depth_new / DEPTH)

    return np.array([width_new, height_new, depth_new])


def volume_to_depth(volume):
    # volume[:, -10:, :] = 0  # Remove the noise at the top of volume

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
