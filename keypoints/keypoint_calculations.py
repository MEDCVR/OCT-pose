############################################################################################
# The file contains utility functions to calculate targets from keypoints.
# The targets are position, orientation, theta1, and theta2.
# The input keypoints are expected to be PyTorch tensors and have a batch dimension.
# All functions are differentiable.
############################################################################################

import numpy as np
import torch


def calc_angle_between_vectors_np(v1, v2, eps=1e-6):
    assert v1.shape == v2.shape, "v1 and v2 must have the same shape"

    dim_expanded = False  # calc angle below expect a batched input, so we need to expand the dimension
    if v1.ndim == 1:  # if no batch dimension, add one and remove later
        v1 = np.expand_dims(v1, axis=0)
        v2 = np.expand_dims(v2, axis=0)
        dim_expanded = True

    v1 = torch.from_numpy(v1).to(dtype=torch.float64)
    v2 = torch.from_numpy(v2).to(dtype=torch.float64)
    angles = calc_angle_between_vectors(v1, v2, eps=eps).numpy()

    if dim_expanded:
        angles = angles[0]

    return angles


def calc_angle_between_vectors(v1, v2, eps=1e-6):
    """
    Calculates the smallest angle between the two vectors.
    Accepts batched inputs only.
    v1 and v2 are assumed to be normalized.
    Does NOT take into account directions of the vectors.
    Always returns a positive angle. Returns 0 if one or both vectors have zero length.
    eps: the derivative of the arccosine function is undefined at -1 and 1, which can lead to NaN gradients. To avoid
    this, add small constant
    """
    dot_product = torch.sum(v1 * v2, dim=-1)
    norm_v1 = torch.norm(v1, dim=-1)
    norm_v2 = torch.norm(v2, dim=-1)

    cosine_theta = dot_product / (norm_v1 * norm_v2 + eps)
    cosine_theta = torch.clamp(cosine_theta, -1.0 + eps, 1.0 - eps)

    angle_rad = torch.acos(cosine_theta)
    angle_deg = torch.rad2deg(angle_rad)

    return angle_deg


def calc_targets_np(keypoints_np):
    """
    A wrapper function to convert the input keypoints from numpy to PyTorch tensors, perform the calculations, and then
    convert the results back to numpy. Accepts a batch of keypoints but can also work with a single set of keypoints.
    """
    dim_expanded = False  # calc functions below expect a batched input, so we need to expand the dimension
    if keypoints_np.ndim == 2:  # if no batch dimension, add one and remove later
        keypoints_np = np.expand_dims(keypoints_np, axis=0)
        dim_expanded = True

    keypoints = torch.from_numpy(keypoints_np).to(dtype=torch.float64)
    position, orientation, theta1, theta2 = calc_targets(keypoints)
    position, orientation, theta1, theta2 = position.numpy(), orientation.numpy(), theta1.numpy(), theta2.numpy()

    if dim_expanded:
        position, orientation, theta1, theta2 = position[0], orientation[0], theta1[0], theta2[0]

    return position, orientation, theta1, theta2


def calc_targets(keypoints):
    position = calc_position(keypoints)
    orientation = calc_orientation(keypoints)
    theta1 = calc_theta1(keypoints)
    theta2 = calc_theta2(keypoints)

    return position, orientation, theta1, theta2


def calc_position(keypoints):
    return keypoints[:, 0]  # return the gripper base coordinate


def calc_orientation(keypoints):
    base0 = keypoints[:, 0]
    base1 = keypoints[:, 1]
    return norm_vector(base0, base1)


def calc_theta1(keypoints):
    base0 = keypoints[:, 0]
    base1 = keypoints[:, 1]
    base_vector = norm_vector(base0, base1)

    part2 = keypoints[:, 2]
    part3 = keypoints[:, 3]
    part = norm_vector(part2, part3)

    angles = calc_angle_between_vectors(base_vector, part)

    # Check if the cross product is positive or negative to determine the bending direction.
    # If the gripper is bending left, the angle should be negative.
    # Use vec_up to correctly handle top and bottom view of the gripper
    part5 = keypoints[:, 5]
    vec_up = norm_vector(part3, part5)

    cross_product = torch.cross(base_vector, part, dim=1)
    cross_product = cross_product / (torch.norm(cross_product, dim=1, keepdim=True) + 1e-8)

    dot_product = torch.sum(cross_product * vec_up, dim=1)
    mask = dot_product < 0  # bending right
    angles[mask] = -angles[mask]

    return angles


def calc_theta2(keypoints):
    part2 = keypoints[:, 2]
    part3 = keypoints[:, 3]
    part = norm_vector(part2, part3)

    tip4 = keypoints[:, 4]
    tip5 = keypoints[:, 5]
    tip = norm_vector(tip4, tip5)

    return calc_angle_between_vectors(part, tip)


def norm_vector(p1, p2, epsilon=1e-8):
    v = p2 - p1
    v_norm = torch.norm(v, dim=1, keepdim=True)
    v_normalized = v / (v_norm + epsilon)
    return v_normalized


if __name__ == '__main__':
    from keypoints.keypoint_model import get_keypoints
    from utils.util import rotate_3d_points, flip_keypoints
    from tqdm import tqdm

    # Test the differentiable property for calc_targets
    keypoints = np.array([
        get_keypoints(10, 10), get_keypoints(30, 30), get_keypoints(50, 50)
    ])
    keypoints = torch.from_numpy(keypoints)
    keypoints.requires_grad = True

    position, orientation, theta1, theta2 = calc_targets(keypoints)

    loss = torch.sum(position + orientation + theta1 + theta2)
    loss.backward()
    print(keypoints.grad)

    # Test the differentiable property for calc_angle_between_vectors
    v1 = torch.tensor([[0, 1, 0], [1, 0, 0]], dtype=torch.float32)
    v2 = torch.tensor([[0, 1, 0], [1, 0, 0]], dtype=torch.float32)
    v1.requires_grad = True
    v2.requires_grad = True
    loss = torch.sum(calc_angle_between_vectors(v1, v2))
    loss.backward()
    print(v1.grad)
    print(v2.grad)

    # Test that we can correctly handle bending angles of different directions (left/right)
    keypoints = get_keypoints(0, 0)
    assert keypoints[3][1] < keypoints[5][1], "Keypoint 5 must be above keypoint 3"
    for rx in tqdm(range(0, 360, 30)):
        for ry in range(0, 360, 30):
            for rz in range(0, 360, 30):
                keypoints = get_keypoints(45, 45)  # specific angles do not matter
                keypoints = rotate_3d_points(keypoints, (rx, ry, rz), center=np.array([0, 0, 0]))

                _, _, theta1, _ = calc_targets_np(keypoints)
                if theta1 < 0:
                    print(f"Fail Left {rx}, {ry}, {rz}")

                # Flip keypoints to simulate the gripper bending in the opposite direction
                keypoints = flip_keypoints(keypoints, [10, 10, 10], axis=0)

                _, _, theta1, _ = calc_targets_np(keypoints)
                if theta1 > 0:
                    print(f"Fail Right {rx}, {ry}, {rz}")
