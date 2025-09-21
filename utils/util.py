import math

import numpy as np
from scipy.spatial.transform import Rotation
from stl import mesh
from torch.utils.data import Subset



def uniform_split(dataset, validation_size, corrupt_indices=None):
    if validation_size == 0:
        empty_dataset = Subset(dataset, [])
        if corrupt_indices:
            return Subset(dataset, [idx for idx in range(len(dataset)) if idx not in corrupt_indices]), empty_dataset
        return dataset, empty_dataset

    train_indices = []
    val_indices = []

    total_size = len(dataset)
    val_size = int(total_size * validation_size)
    val_every_nth = total_size // val_size

    for idx in range(len(dataset)):
        if corrupt_indices and idx in corrupt_indices:
            continue  # Skip corrupt indices
        if idx % val_every_nth == 0:
            val_indices.append(idx)
        else:
            train_indices.append(idx)

    train_dataset = Subset(dataset, train_indices)
    val_dataset = Subset(dataset, val_indices)

    return train_dataset, val_dataset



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
    return np.pad(volume, pad_width, mode='constant', constant_values=0), pad_width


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

def ensure_euler_keypoints_within_OCT_vol2(kp2, extra_keypoints, vol_shape, stepsize=0.5):
    
        for i in range(extra_keypoints.shape[0]):
            keypoint = extra_keypoints[i, :]
    
            out_of_view_axes = check_if_kp_within_multi_axes_bounds(keypoint, (0, 1, 2), vol_shape, exhaustive_check=True)
            if len(out_of_view_axes) > 0:
                if i == 0:
                    kp_link = extra_keypoints[1, :]
                elif i == 1:
                    kp_link = extra_keypoints[0, :]
                elif i == 2:
                    kp_link = extra_keypoints[3, :]
                elif i == 3:
                    kp_link = extra_keypoints[2, :]
                else:
                    kp_link = kp2
                extra_keypoints[i, :] = translate_keypoint_into_vol(keypoint, kp_link, out_of_view_axes, vol_shape, stepsize)
    
        return extra_keypoints


def ensure_euler_keypoints_within_OCT_vol(kp1, kpx, kpy, vol_shape, stepsize=0.5):

    out_of_view_axes = check_if_kp_within_multi_axes_bounds(kpx, (0, 1, 2), vol_shape, exhaustive_check=True)
    if len(out_of_view_axes) > 0:
        kpx = translate_keypoint_into_vol(kpx, kp1, out_of_view_axes, vol_shape, stepsize)
    out_of_view_axes = check_if_kp_within_multi_axes_bounds(kpy, (0, 1, 2), vol_shape, exhaustive_check=True)
    if len(out_of_view_axes) > 0:
        kpy = translate_keypoint_into_vol(kpy, kp1, out_of_view_axes, vol_shape, stepsize)

    return kpx, kpy    

############ Extra keypoints for Euler Angles in KP Detection ##########
def get_euler_keypoints(keypoints, boxes, distance):

    kp2 = keypoints[2, :]
    bbox1 = boxes['bbox1']
    if distance is None:
        w = bbox1['w'] / 2
        h = bbox1['h'] / 2
    else:
        w = bbox1['w']/2 + distance
        h = bbox1['h']/2 + distance
    keypoints_extra = np.zeros((2, 3))
    R = euler_to_rotation_matrix(bbox1['rx'], bbox1['ry'], bbox1['rz'])
    e_x = R[:, 0] / np.linalg.norm(R[:, 0])
    e_y = R[:, 1] / np.linalg.norm(R[:, 1])
    keypoints_extra[0, :] = kp2 + e_x*(w)
    keypoints_extra[1, :] = kp2 + e_y*(h)

    return keypoints_extra

def distance_and_projection_point_to_plane(p4, p2, n):
    """
    Calculate both the distance of a point p to the plane spanned by v1 and v2
    (assuming that the plane passes through the origin) and the projection of
    that point onto the plane.

    Parameters
    ----------
    p : array_like
        3D coordinates of the point, e.g., [px, py, pz].
    v1 : array_like
        3D vector for the first direction of the plane.
    v2 : array_like
        3D vector for the second direction of the plane.

    Returns
    -------
    distance : float
        The distance from p to the plane spanned by v1 and v2.
    p_proj : ndarray
        A 3D NumPy array representing the projection of p onto the plane.
    """

    n = n / np.linalg.norm(n)  # Normalize the normal vector
    p = p4 - p2  # Translate the point to the origin of the plane

    # Distance from p to plane
    distance = abs(np.dot(p, n)) / np.linalg.norm(n)

    # Projection of p onto the plane

    p_proj1 = p4 + distance*n
    p_proj2 = p4 - distance*n

    if np.linalg.norm(p_proj1 - p2) < np.linalg.norm(p_proj2 - p2):
        p_proj = p_proj1
    else:
        p_proj = p_proj2

    return distance, p_proj

def check_if_bbox1_correct(keypoints, R):
    """ Ensures bbox1 is rotated the right way"""

    e_y = R[:, 1] / np.linalg.norm(R[:, 1])

    n = e_y / np.linalg.norm(e_y)  # Normalize the normal vector
    p = keypoints[4, :] - keypoints[2, :]  # Translate the point to the origin of the plane

    # Distance from p to plane
    distance = abs(np.dot(p, n)) / np.linalg.norm(n)

    # Projection of p onto the plane

    p_proj1 = keypoints[4, :] + distance*n
    p_proj2 = keypoints[4, :] - distance*n

    if np.linalg.norm(p_proj1 - keypoints[2, :]) > np.linalg.norm(p_proj2 - keypoints[2, :]):
        return R, False, p_proj2
    else:
        R_180 = euler_to_rotation_matrix(0, 0, 180)
        return R @ R_180, True, p_proj1

def get_euler_keypoints2(keypoints, boxes):
    '''New euler keypoint setup'''
    kp2 = keypoints[2, :]
    kp3 = keypoints[3, :]
    bbox1 = boxes['bbox1']
    keypoints_extra = np.zeros((5, 3))
    R = euler_to_rotation_matrix(bbox1['rx'], bbox1['ry'], bbox1['rz'])
    R, _, _ = check_if_bbox1_correct(keypoints, R)
    e_x = R[:, 0] / np.linalg.norm(R[:, 0])
    e_y = R[:, 1] / np.linalg.norm(R[:, 1])
    e_z = R[:, 2] / np.linalg.norm(R[:, 2])
    distance_z = np.linalg.norm(kp3 - kp2) * 0.5
    w = bbox1['w'] / 2
    h = bbox1['h'] / 2

    keypoints_extra[0, :] = kp2 + e_x*(w)
    keypoints_extra[1, :] = kp2 - e_x*(w)
    keypoints_extra[2, :] = kp2 + e_x*(w) + e_z*(distance_z)
    keypoints_extra[3, :] = kp2 - e_x*(w) + e_z*(distance_z)
    keypoints_extra[4, :] = kp2 + e_y*(h) # helper keypoint

    return keypoints_extra, R


################## -------------------- Angle regression functions ----------------------- ##################
from math import sin, cos, radians as rad, degrees as deg

def euler_to_rotation_matrix(rx, ry, rz):
    """ Convert Euler angles (roll, pitch, yaw) to a rotation matrix.
        This assumes ZYX (yaw-pitch-roll) convention for Euler angles.
    """
    # Convert degrees to radians
    roll = np.deg2rad(rx)
    pitch = np.deg2rad(ry)
    yaw = np.deg2rad(rz)

    # Rotation matrix for roll (rotation about the x-axis)
    R_x = np.array([[1, 0, 0],
                    [0, np.cos(roll), -np.sin(roll)],
                    [0, np.sin(roll), np.cos(roll)]])

    # Rotation matrix for pitch (rotation about the y-axis)
    R_y = np.array([[np.cos(pitch), 0, np.sin(pitch)],
                    [0, 1, 0],
                    [-np.sin(pitch), 0, np.cos(pitch)]])

    # Rotation matrix for yaw (rotation about the z-axis)
    R_z = np.array([[np.cos(yaw), -np.sin(yaw), 0],
                    [np.sin(yaw), np.cos(yaw), 0],
                    [0, 0, 1]])

    # Combine the rotations (ZYX convention: yaw -> pitch -> roll)
    return R_z@R_y@R_x

def transform_rotation_matrix(R, scaling_factors):
    sx, sy, sz = scaling_factors
    # Scaling matrix: the diagonal entries are the scaling factors
    S = np.diag([sx, sy, sz])
    # Apply the scaling to the rotation matrix (scaling affects rotation axes)
    R_scaled = np.dot(S, R)
    return R_scaled

def rotation_matrix_to_euler(R):
    """ Convert a rotation matrix back to Euler angles, handling sign ambiguity """
    pitch = np.arcsin(-R[2, 0])
    
    # Handle gimbal lock (singularity when pitch is near ±90°)
    if np.abs(R[2, 0]) == 1:
        roll = np.arctan2(R[0, 1], R[0, 2])
        yaw = 0  # Arbitrary yaw angle when pitch is ±90°
    else:
        roll = np.arctan2(R[2, 1], R[2, 2])
        yaw = np.arctan2(R[1, 0], R[0, 0])

    return np.rad2deg(roll), np.rad2deg(pitch), np.rad2deg(yaw)

def normalize_euler(rx, ry, rz):
    """ Ensure Euler angles are within a consistent range """
    # Wrap angles into [-180, 180]
    rx = (rx + 180) % 360 - 180
    rz = (rz + 180) % 360 - 180

    # Pitch (ry) should be in [-90, 90] to avoid gimbal lock issues
    if ry > 90:
        ry = 180 - ry
        rx += 180
        rz += 180
    elif ry < -90:
        ry = -180 - ry
        rx += 180
        rz += 180

    # Ensure all angles are wrapped properly
    rx = (rx + 180) % 360 - 180
    ry = (ry + 180) % 360 - 180
    rz = (rz + 180) % 360 - 180

    return rx, ry, rz

def transform_euler_angles(roll, pitch, yaw, scaling_factors):
    """ Transform Euler angles given non-uniform scaling. """
    
    # Convert Euler angles to rotation matrix in the original coordinate system
    R = euler_to_rotation_matrix(roll, pitch, yaw)
    
    # Extract the new Euler angles from the scaled rotation matrix
    # This assumes that the original rotation was ZYX, so we need to reverse-engineer the Euler angles
    # from the scaled rotation matrix (we'll use the inverse of the rotation sequence).
    R_scaled = transform_rotation_matrix(R, scaling_factors)
    # Compute the new Euler angles based on the scaled rotation matrix
    # The inverse of ZYX is still ZYX, but we are interpreting it in the new scaled frame
    roll_new, pitch_new, yaw_new = rotation_matrix_to_euler(R_scaled)

    # Convert the angles back to degrees
    return deg(roll_new), deg(pitch_new), deg(yaw_new)

############# 6D Angle Reg Helper Functions ############################
def get_rot_and_trans(boxes):

    ts = []
    Rs = []
    for key in boxes:
        if not key == 'vol_shape_orig':
            item = boxes[key]
            ts.append(np.array([item["x"], item["y"], item["z"]]))
            Rs.append(euler_to_rotation_matrix(item["rx"], item["ry"], item["rz"]))
    return Rs, ts

def get_orien_kps(Rs, ts):

    orien_kps = np.zeros((len(Rs)*3, 3))
    for i in range(len(Rs)):
        R = Rs[i]
        t = ts[i]
        orien_kps[i*3, :] = t #R@np.array([0, 0, 0]) + t
        orien_kps[i*3+1, :] = R[:, 1] + t #R@np.array([1, 0, 0]) + t
        orien_kps[i*3+2, :] = R[:, 2] + t #R@np.array([0, 1, 0]) + t
    return orien_kps

def normalize(vector):
    return vector / np.linalg.norm(vector)

def gram_schmidt(e_x, e_y, e_z, eps=1e-6):
    """ Orthogonalize the vectors to ensure a right-handed coordinate system """
    e_x = e_x / np.linalg.norm(e_x+eps)
    e_y = e_y - np.dot(e_y, e_x) * e_x
    e_y = e_y / np.linalg.norm(e_y+eps)
    e_z = np.cross(e_x, e_y)
    e_z = e_z / np.linalg.norm(e_z+eps)
    return e_x, e_y, e_z

def gram_schmidt_process2(e_y, e_z):
    # Normalize e_z to ensure it's a unit vector
    e_z = normalize(e_z)
    
    # Orthogonalize e_x with respect to e_z
    e_y = e_y - np.dot(e_y, e_z) * e_z
    e_y = normalize(e_y)
    
    # Calculate e_x from cross product
    e_x = np.cross(e_y, e_z)
    
    return e_x, e_y, e_z

def pose_from_6Dangle_reg2(pose_ds, vox2mm, trans_pad, final_vol_shape):
    """At the moment, we don't know which way theta1 is pointing. Fix this later."""
    rz0, ry1, rz1, rz2, t = pose_ds[:3], pose_ds[3:6], pose_ds[6:9], pose_ds[9:12], pose_ds[12:15]
    rz0 = np.multiply(rz0, vox2mm)
    ry1 = np.multiply(ry1, vox2mm)
    rz1 = np.multiply(rz1, vox2mm)
    rz2 = np.multiply(rz2, vox2mm)
    t = np.multiply(t, final_vol_shape)
    t = np.multiply(t-trans_pad, vox2mm)

    dotprod1 = np.dot(rz0, rz1)/(np.linalg.norm(rz0)*np.linalg.norm(rz1))
    if dotprod1 > 1:
        dotprod1 = 1
    elif dotprod1 < -1:
        dotprod1 = -1
    theta1 = deg(acos(dotprod1))
    if theta1 > 90:
        theta1 = 180 - theta1
    dotprod = np.dot(rz2, rz1)/(np.linalg.norm(rz2)*np.linalg.norm(rz1))
    if dotprod > 1:
        dotprod = 1
    elif dotprod < -1:
        dotprod = -1
    
    theta2 = deg(acos(dotprod))

    e_x, e_y, e_z = gram_schmidt_process2(ry1, rz1)

    R = np.concatenate((e_x[:, None], e_y[:, None], e_z[:, None]), axis=1)
    rx, ry, rz = rotation_matrix_to_euler(R)

    pose = np.zeros(8)
    pose[:3] = t
    pose[3:6] = np.array([deg(rx), deg(ry), deg(rz)])
    pose[6] = theta1
    pose[7] = theta2

    return pose

def rotation_angle_around_y(R0, R1):
    # Compute the relative rotation matrix
    R_rel = np.dot(np.linalg.inv(R0), R1)
    
    # Extract the angle of rotation around the y-axis from the relative rotation matrix
    # Note: We use the (0, 0) and (2, 0) elements to extract the angle
    angle_y = np.arctan2(R_rel[0, 2], R_rel[2, 2])
    
    # Convert the angle from radians to degrees if needed
    angle_y_degrees = np.degrees(angle_y)
    
    return angle_y, angle_y_degrees

from math import acos, degrees as deg, radians as rad
def get_pose_from_boxes(boxes, scaling):

    links = []
    Rs = []
    for key in boxes:
        if not key == "vol_shape_orig":
            item = boxes[key]
            R = euler_to_rotation_matrix(item["rx"], item["ry"], item["rz"])
            Rs.append(R)
            l = R[:, 2]
            links.append(l)

    _, theta1 = rotation_angle_around_y(Rs[0], Rs[1])
    theta2 = deg(acos(np.dot(links[1], links[2])/(np.linalg.norm(links[1])*np.linalg.norm(links[2]))))

    pose = np.zeros(8)
    b1 = boxes["bbox1"]
    pose[:3] = np.multiply(np.array([b1["x"], b1["y"], b1["z"]]), scaling)
    pose[3:6] = np.array([b1["rx"], b1["ry"], b1["rz"]])
    pose[6:] = theta1, theta2

    return pose 


import numpy as np

def _is_rotation_matrix(R, atol=1e-8):
    """Check if R is a proper rotation matrix (orthonormal, det=+1)."""
    if R.shape != (3, 3):
        return False
    should_be_I = R.T @ R
    I = np.eye(3)
    return (np.allclose(should_be_I, I, atol=atol) and
            np.isclose(np.linalg.det(R), 1.0, atol=atol))

def _wrap_to_pi(a):
    """Wrap angle(s) to (-pi, pi]."""
    return (a + np.pi) % (2*np.pi) - np.pi

def euler_zyx_from_R(R, *, eps=1e-12):
    """
    Extract ZYX (yaw, pitch, roll) Euler angles from a proper rotation matrix R.
    Returns (yaw_z, pitch_y, roll_x) in radians.
    """
    # Numerical guard for asin domain
    sy = -R[2, 0]
    sy = np.clip(sy, -1.0, 1.0)

    pitch = np.arcsin(sy)

    # Check for gimbal lock (|cos(pitch)| ~ 0)
    if abs(np.cos(pitch)) > eps:
        yaw  = np.arctan2(R[1, 0], R[0, 0])
        roll = np.arctan2(R[2, 1], R[2, 2])
    else:
        # Gimbal lock: infinite solutions; choose yaw=0 convention
        yaw  = 0.0
        # roll absorbs the rotation around X+Z combined
        roll = np.arctan2(-R[0, 1], R[1, 1])

    return _wrap_to_pi(np.array([yaw, pitch, roll]))

def euler_between(R_a, R_b, *, check=True):
    """
    Given two rotation matrices R_a and R_b (3x3, right-handed, det=+1),
    compute the ZYX Euler angles of the relative rotation that takes
    coordinates from frame A to frame B.

        R_rel = R_b @ R_a.T

    Returns np.array([yaw_z, pitch_y, roll_x]) in radians.
    """
    R_a = np.asarray(R_a, dtype=float)
    R_b = np.asarray(R_b, dtype=float)

    if check:
        if not _is_rotation_matrix(R_a):
            raise ValueError("R_a is not a valid rotation matrix.")
        if not _is_rotation_matrix(R_b):
            raise ValueError("R_b is not a valid rotation matrix.")

    R_rel = R_b @ R_a.T
    # (Optional) re-orthogonalize very slightly to tame accumulated noise
    # via SVD projection to SO(3)
    U, _, Vt = np.linalg.svd(R_rel)
    R_rel = U @ Vt
    if np.linalg.det(R_rel) < 0:  # enforce det=+1
        U[:, -1] *= -1
        R_rel = U @ Vt

    return euler_zyx_from_R(R_rel)
