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


def angle_between_vectors(v1, v2):
    """
    Calculates the smallest angle between the two vectors.
    v1 and v2 are assumed to be normalized.
    Does NOT take into account directions of the vectors.
    Always returns a positive angle. Returns 0 if one or both vectors have zero length.
    """
    dot_product = np.dot(v1, v2)
    norm_v1 = np.linalg.norm(v1)
    norm_v2 = np.linalg.norm(v2)

    # Avoid division by zero
    if norm_v1 == 0 or norm_v2 == 0:
        return 0
        # raise ValueError("One or both vectors have zero length.")

    cosine_theta = dot_product / (norm_v1 * norm_v2)
    cosine_theta = np.clip(cosine_theta, -1.0, 1.0)

    angle_rad = np.arccos(cosine_theta)
    angle_deg = np.degrees(angle_rad)

    return angle_deg


def resize_volume_and_keypoints(volume, keypoints, new_shape):
    # Resize volume
    resized_volume = zoom(volume, new_shape / np.array(volume.shape), order=3)  # higher order -> better quality, slower

    # Resize keypoints
    scaling_factors = np.array(new_shape) / np.array(volume.shape)
    resized_keypoints = (np.array(keypoints) * scaling_factors).astype(int)

    return resized_volume, resized_keypoints


def compute_dist_acc(pred, gt, dist):
    """
    Computes Percentage of Correct Keypoints within a Tolerance (PCK) metric

    pred: (N, K, 3)
    gt: (N, K, 3)
    dist: (M, )

    return acc: (K, M)
    """
    assert pred.shape == gt.shape
    assert len(pred.shape) == 3

    N, K = pred.shape[0], pred.shape[1]
    err_dist = np.sqrt(np.sum((pred - gt) ** 2, axis=2))  # (N, K)

    acc = np.zeros((K, dist.shape[0]))

    for i, d in enumerate(dist):
        acc_d = (err_dist < d).sum(axis=0) / N
        acc[:, i] = acc_d

    return acc
