import numpy as np
from scipy.ndimage import zoom
from scipy.spatial.transform import Rotation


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


def flip_keypoints(keypoints, volume_shape, axis):
    # Flipping a volume can be easily done by np.flip(volume, axis)
    mirrored_keypoints = keypoints.copy()

    # Find the middle of the volume along the axis
    middle = volume_shape[axis] // 2

    # Calculate displacement from the middle along the axis
    displacement = keypoints[:, axis] - middle

    # Flip coordinate relative to the middle of the volume
    mirrored_keypoints[:, axis] = middle - displacement

    return mirrored_keypoints


def resize_volume_and_keypoints(volume, keypoints, new_shape):
    # Resize volume
    resized_volume = zoom(volume, new_shape / np.array(volume.shape), order=3)  # higher order -> better quality, slower

    # Resize keypoints
    scaling_factors = np.array(new_shape) / np.array(volume.shape)
    resized_keypoints = (np.array(keypoints) * scaling_factors).astype(int)

    return resized_volume, resized_keypoints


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
