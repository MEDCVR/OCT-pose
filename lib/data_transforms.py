import os

import numpy as np
import torch
from datasets.util import farthest_point_sample, pc_normalize
from keypoints.keypoint_calculations import calc_targets_np
from utils.preprocessing import synthetic_to_real
from utils.util import pad_volume_until_divisible_by, rescale_keypoints
from v2v_pose_net.src.coordinate_adjuster import CoordinateAdjuster
from v2v_pose_net.src.v2v_util import generate_heatmap, generate_heatmap_onehot, TensorDict
import pointcloud.pcloud_util as pc_util
from utils.preprocessing import synthetic_to_real, flip_volume_and_keypoints
from utils.util import ensure_keypoints_within_OCT_vol


def transform_keypoints(volume, keypoints, volume_path, config, augmentations):
    volume_old_shape = volume.shape

    # If some keypoints are outside of FoV of OCT vol, translate them into vol
    # (added by Erik, remove if this causes issues)
    keypoints = ensure_keypoints_within_OCT_vol(keypoints, volume.shape, stepsize=1)

    # If the data is synthetic, apply the following preprocessing to make it more realistic
    # volume = synthetic_to_real(
    #     volume, config.remove_bright_voxels, config.signal_loss_depthwise, config.gaussian_noise, config.speckle_noise,
    #     config.rescale_to_oct, rescale_target_resolution=config.rescale_target_resolution,
    #     cache_path=os.path.join(config.cache_dir, volume_path) if config.cache_dir else None
    # )
    assert volume.shape[0] < volume.shape[1] < volume.shape[2], "Volume shape is NOT (width, height, depth)"

    # Downsample the volume
    if config.random_downsample_offset:
        xo, yo, zo = np.random.randint(0, config.downsample_factor, size=3)
    else:
        xo, yo, zo = 0, 0, 0

    if config.slices28:
        # volume = volume[::int(volume.shape[0] / 28), yo::config.downsample_factor, zo::config.downsample_factor]
        volume = volume[:, yo::config.downsample_factor, zo::config.downsample_factor]
        # volume = volume[:28, :, :]
    else:
        volume = volume[xo::config.downsample_factor, yo::config.downsample_factor, zo::config.downsample_factor]

    keypoints = rescale_keypoints(keypoints, np.array((0, 0, 0)), volume_old_shape, volume.shape)

    # Apply augmentations
    for augmentation in augmentations:
        volume, keypoints = augmentation(volume, keypoints)

    # V2V Network requires the input volume size to be divisible by 8
    volume = pad_volume_until_divisible_by(volume, 8)
    volume = volume[np.newaxis, :]

    volume_size = volume.shape[-3:]
    coordinate_adjuster = CoordinateAdjuster(volume_size, config.coordinate_adjuster_scale_factor)
    if config.one_hot_heatmap:
        heatmap = generate_heatmap_onehot(keypoints, volume_size, coordinate_adjuster)
    else:
        heatmap = generate_heatmap(keypoints, volume_size, coordinate_adjuster, std=1.7)

    position, orientation, theta1, theta2 = calc_targets_np(keypoints)

    if config.mixed_loss:
        # TensorDict extends built-in dict to add .to(device, type) function which is called in the training loop
        target = TensorDict({
            "heatmap": torch.from_numpy(heatmap),
            "keypoints": torch.from_numpy(keypoints),
            "position": torch.from_numpy(position),
            "orientation": torch.from_numpy(orientation),
            "theta1": torch.from_numpy(np.array(theta1)),
            "theta2": torch.from_numpy(np.array(theta2)),
        })
    else:
        target = torch.from_numpy(heatmap)

    return torch.from_numpy(volume), target, {
        "keypoints": keypoints,
        "position": position,
        "orientation": orientation,
        "theta1": theta1,
        "theta2": theta2,
    }


def transform_regression(volume, keypoints, volume_path, config, augmentations):
    volume_old_shape = volume.shape

    # If the data is synthetic, apply the following preprocessing to make it more realistic
    # volume = synthetic_to_real(
    #     volume, config.remove_bright_voxels, config.signal_loss_depthwise, config.gaussian_noise, config.speckle_noise,
    #     config.rescale_to_oct, rescale_target_resolution=config.rescale_target_resolution,
    #     cache_path=os.path.join(config.cache_dir, volume_path) if config.cache_dir else None
    # )
    assert volume.shape[0] < volume.shape[1] < volume.shape[2], "Volume shape is NOT (width, height, depth)"


    # Downsample the volume
    if config.random_downsample_offset:
        xo, yo, zo = np.random.randint(0, config.downsample_factor, size=3)
    else:
        xo, yo, zo = 0, 0, 0

    #print(volume.shape)
    if config.slices28:
        # volume = volume[::int(volume.shape[0] / 28), yo::config.downsample_factor, zo::config.downsample_factor]
        volume = volume[:, yo::config.downsample_factor, zo::config.downsample_factor]
        #print(volume.shape)
    else:
        volume = volume[xo::config.downsample_factor, yo::config.downsample_factor, zo::config.downsample_factor]

    # This is direct regression with no heatmap, the keypoints do not need to be scaled to volume
    # keypoints = rescale_keypoints(keypoints, np.array((0, 0, 0)), volume_old_shape, volume.shape)


    # Apply augmentations
    for augmentation in augmentations:
        volume, keypoints = augmentation(volume, keypoints)

    # V2V/Inception/ResNeXt requires the input volume size to be divisible by 8
    volume = pad_volume_until_divisible_by(volume, 8)
    volume = volume[np.newaxis, :]

    #print(volume.shape)

    position, orientation, theta1, theta2 = calc_targets_np(keypoints)

    target = np.zeros(8, dtype=np.float64)
    target[:3] = position / volume.shape[-3:]  # normalized [[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]]
    target[3:6] = orientation  # already normalized unit vector
    target[6] = theta1 / 90.0  # normalized [-1.0, 1.0]
    target[7] = theta2 / 90.0  # normalized [0.0, 1.0]

    return torch.from_numpy(volume), target, {
        "keypoints": keypoints,
        "position": position,
        "orientation": orientation,
        "theta1": theta1,
        "theta2": theta2,
        "volume_size": volume.shape[-3:],
    }




############# Erik's data transforms #########################


def transform_MedNet_modified(volume, keypoints, volume_path, config, augmentations=None):
    ''' Transforms real data for use for voxel-based models such as MedNet3D or even 
        v2v pose net. 
    '''
    # If some keypoints are outside of FoV of OCT vol, translate them into vol
    keypoints = ensure_keypoints_within_OCT_vol(keypoints, volume.shape, stepsize=1)

    if augmentations is not None:
        for augmentation in augmentations:
            volume, keypoints = augmentation(volume, keypoints)

    # Change volume shape to downsample with and height, and ensure that each
    # dimension is divisible by 8. The final shape of the volume is
    # (1, 32, 104, 112)
    old_vol_shape = volume.shape
    if config.cube:
        volume = volume[:, ::21, ::35] #output (28, 55, 56)
        vol_shape_pre_pad = volume.shape
        x_pad = 14
        y_pad = 1
        z_pad = 0
        volume = np.pad(volume, pad_width=((x_pad, x_pad), (y_pad, 0), (0, 0)))
        sigma = 3
    else:
        volume = volume[:, ::11, ::18] #output (28, 105, 106)
        volume = volume[:, :-1, :]
        vol_shape_pre_pad = volume.shape
        x_pad = 2
        y_pad = 0
        z_pad = 2
        volume = np.pad(volume, pad_width=((x_pad, x_pad), (0, 0), (z_pad, z_pad)))
        sigma = 5
    
    final_vol_shape = volume.shape
    volume = np.expand_dims(volume, axis=0) # Add channel dim

    # Transform keypoints to match the new volumes shape
    ratio = np.divide(vol_shape_pre_pad, old_vol_shape)
    keypoints_out = keypoints * ratio[None, :] + np.ones((keypoints.shape[0], 3)) * np.array([x_pad, y_pad, z_pad])[None, :]
    
    # Generate the heatmap 
    heatmap = pc_util.generate_3d_heatmap(keypoints_out, final_vol_shape, sigma=sigma)
    #heatmap = pc_util.generate_3d_heatmaps_norm(final_vol_shape, keypoints_out, sigma=sigma)

    return {
        'input' : torch.tensor(volume.copy(), dtype=torch.float32).to(config.device),
        'target' : torch.tensor(heatmap, dtype=torch.float32).to(config.device),
        'vol_path' : volume_path,
        'metrics_dict' : {
            'keypoints' : keypoints_out,
            'keypoints_mm' : keypoints * np.divide(config.size_mm, old_vol_shape)[None, :],
            'vol_path' : volume_path,
            'trans_pad' : np.array([x_pad, y_pad, z_pad]),
            "vox2mm_ratio" : np.divide(config.size_mm, vol_shape_pre_pad),
            "sigma" : sigma
            }

    }


def transform_MedNeXt_synthetic(volume, keypoints, volume_path, config, augmentations=None):
    ''' Transforms real data for use for voxel-based models such as MedNet3D or even
        v2v pose net.
    '''
    # If some keypoints are outside of FoV of OCT vol, translate them into vol
    keypoints = ensure_keypoints_within_OCT_vol(keypoints, volume.shape, stepsize=1)

    if augmentations is not None:
        for augmentation in augmentations:
            volume, keypoints = augmentation(volume, keypoints)

    # Change volume shape to downsample with and height, and ensure that each
    # dimension is divisible by 8. The final shape of the volume is
    # (1, 32, 104, 112)
    old_vol_shape = volume.shape
    if config.cube:
        volume = volume[:, ::4, ::2] #output (28, 64, 65)
        volume = volume[:, :, :-8]
        vol_shape_pre_pad = volume.shape
        x_pad = 18
        y_pad = 3
        z_pad = 0
        volume = np.pad(volume, pad_width=((x_pad, x_pad), (y_pad, 0), (0, 0)))
        sigma = 3
    else:
        volume = volume[:, ::12, ::20] #output (28, 96, 97)
        volume = volume[:, :, :-1]
        vol_shape_pre_pad = volume.shape
        x_pad = 2
        y_pad = 0
        z_pad = 2
        volume = np.pad(volume, pad_width=((x_pad, x_pad), (0, 0), (0, 0)))
        sigma = 3

    final_vol_shape = volume.shape
    volume = np.expand_dims(volume, axis=0) # Add channel dim

    # Transform keypoints to match the new volumes shape
    ratio = np.divide(vol_shape_pre_pad, old_vol_shape)
    keypoints_out = keypoints * ratio[None, :] + np.ones((keypoints.shape[0], 3)) * np.array([x_pad, y_pad, z_pad])[None, :]

    # Generate the heatmap 
    heatmap = pc_util.generate_3d_heatmap(keypoints_out, final_vol_shape, sigma=sigma)
    #heatmap = pc_util.generate_3d_heatmaps_norm(final_vol_shape, keypoints_out, sigma=sigma)

    return {
        'input' : torch.tensor(volume.copy(), dtype=torch.float32).to(config.device),
        'target' : torch.tensor(heatmap, dtype=torch.float32).to(config.device),
        'vol_path' : volume_path,
        'metrics_dict' : {
            'keypoints' : keypoints_out,
            'keypoints_mm' : keypoints * np.divide(config.size_mm, old_vol_shape)[None, :],
            'vol_path' : volume_path,
            'trans_pad' : np.array([x_pad, y_pad, z_pad]),
            "vox2mm_ratio" : np.divide(config.size_mm, vol_shape_pre_pad),
            "sigma" : sigma
            }
    }

def transform_MedNeXt(volume, keypoints, volume_path, config, augmentations=None):
    ''' Transforms real data for use for voxel-based models such as MedNet3D or even
        v2v pose net.
    '''
    # If some keypoints are outside of FoV of OCT vol, translate them into vol
    keypoints = ensure_keypoints_within_OCT_vol(keypoints, volume.shape, stepsize=1)

    if augmentations is not None:
        for augmentation in augmentations:
            volume, keypoints = augmentation(volume, keypoints)

    # Change volume shape to downsample with and height, and ensure that each
    # dimension is divisible by 8. The final shape of the volume is
    # (1, 32, 104, 112)
    old_vol_shape = volume.shape
    if config.cube:
        volume = volume[:, ::18, ::30] #output (28, 64, 65)
        volume = volume[:, :, :-1]
        vol_shape_pre_pad = volume.shape
        x_pad = 18
        y_pad = 0
        z_pad = 0
        volume = np.pad(volume, pad_width=((x_pad, x_pad), (y_pad, 0), (0, 0)))
        sigma = 3
    else:
        volume = volume[:, ::12, ::20] #output (28, 96, 97)
        volume = volume[:, :, :-1]
        vol_shape_pre_pad = volume.shape
        x_pad = 2
        y_pad = 0
        z_pad = 2
        volume = np.pad(volume, pad_width=((x_pad, x_pad), (0, 0), (0, 0)))
        sigma = 3

    final_vol_shape = volume.shape
    volume = np.expand_dims(volume, axis=0) # Add channel dim

    # Transform keypoints to match the new volumes shape
    ratio = np.divide(vol_shape_pre_pad, old_vol_shape)
    keypoints_out = keypoints * ratio[None, :] + np.ones((keypoints.shape[0], 3)) * np.array([x_pad, y_pad, z_pad])[None, :]
    
    l2l1 = np.linalg.norm(keypoints_out[2, :] - keypoints_out[1, :])
    l3l1 = np.linalg.norm(keypoints_out[3, :] - keypoints_out[1, :])
    l4l2 = np.linalg.norm(keypoints_out[4, :] - keypoints_out[2, :])
    l5l2 = np.linalg.norm(keypoints_out[5, :] - keypoints_out[2, :])

    assert l2l1 < l3l1, "Keypoints on link1 are not in the right order"
    assert l4l2 < l5l2, "Keypoints on link2 are not in the right order"

    # Generate the heatmap 
    heatmap = pc_util.generate_3d_heatmap(keypoints_out, final_vol_shape, sigma=sigma)
    #heatmap = pc_util.generate_3d_heatmaps_norm(final_vol_shape, keypoints_out, sigma=sigma)

    return {
        'input' : torch.tensor(volume.copy(), dtype=torch.float32).to(config.device),
        'target' : torch.tensor(heatmap, dtype=torch.float32).to(config.device),
        'vol_path' : volume_path,
        'metrics_dict' : {
            'keypoints' : keypoints_out,
            'keypoints_mm' : keypoints * np.divide(config.size_mm, old_vol_shape)[None, :],
            'vol_path' : volume_path,
            'trans_pad' : np.array([x_pad, y_pad, z_pad]),
            "vox2mm_ratio" : np.divide(config.size_mm, vol_shape_pre_pad),
            "sigma" : sigma
            }
    }


def transform_MedNet(volume, keypoints, volume_path, config, augmentations=None):
    ''' Transforms real data for use for voxel-based models such as MedNet3D or even 
        v2v pose net. 
    '''
    # If some keypoints are outside of FoV of OCT vol, translate them into vol
    keypoints = ensure_keypoints_within_OCT_vol(keypoints, volume.shape, stepsize=1)

    if augmentations is not None:
        for augmentation in augmentations:
            volume, keypoints = augmentation(volume, keypoints)
    # Change volume shape to downsample with and height, and ensure that each
    # dimension is divisible by 8. The final shape of the volume is
    # (1, 32, 104, 112)
    old_vol_shape = np.array(volume.shape)
    if config.cube:
        volume = volume[:, ::21, ::35] #output (28, 55, 56)
        vol_shape_pre_pad = volume.shape
        x_pad = 14
        y_pad = 1
        z_pad = 0
        volume = np.pad(volume, pad_width=((x_pad, x_pad), (y_pad, 0), (0, 0)))
    else:
        volume = volume[:, ::11, ::18] #output (28, 105, 106)
        volume = volume[:, :-1, :]
        vol_shape_pre_pad = volume.shape
        x_pad = 2
        y_pad = 0
        z_pad = 2
        volume = np.pad(volume, pad_width=((x_pad, x_pad), (0, 0), (z_pad, z_pad)))
    final_vol_shape = np.array(volume.shape)
    volume = np.expand_dims(volume, axis=0) # Add channel dim

    # Transform keypoints to match MedNets output shape
    # The original mednet will generate an output 1/4 the size of the input
    mednet_out_shape = tuple([dim // 4 for dim in final_vol_shape])
    ratio = np.divide(vol_shape_pre_pad, old_vol_shape)
    # These keypoints are going to be in the final vol's shape
    keypoints_out = keypoints * ratio[None, :] + np.ones((keypoints.shape[0], 3)) * np.array([x_pad, y_pad, z_pad])[None, :]
    # While these keypoints are going to be in the output shape of the mednet
    keypoints_out = keypoints_out * np.divide(mednet_out_shape, final_vol_shape)[None, :]
    
    sigma = 3
    # Generate the heatmap
    heatmap = pc_util.generate_3d_heatmap(keypoints_out, mednet_out_shape, sigma=sigma)

    return {
        'input' : torch.tensor(volume.copy(), dtype=torch.float32).to(config.device),
        'target' : torch.tensor(heatmap, dtype=torch.float32).to(config.device),
        'vol_path' : volume_path,
        'metrics_dict' : {
            'keypoints' : keypoints_out,
            'keypoints_mm' : keypoints * np.divide(config.size_mm, old_vol_shape)[None, :],
            'trans_pad' : np.array([x_pad, y_pad, z_pad]),
            "vox2mm_ratio" : np.divide(config.size_mm, vol_shape_pre_pad),
            "sigma" : sigma
            }
    }


############## Regression transforms ##############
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
            R = pc_util.euler_to_rotation_matrix(item["rx"], item["ry"], item["rz"])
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


def transform_MedNet_6Dangle_reg(volume, boxes, volume_path, config, augmentations=None):
    """Transforms links into angle representation from https://arxiv.org/pdf/1812.07035"""

    vol_shape_orig = boxes["vol_shape_orig"]
    pose_gt_mm = get_pose_from_boxes(boxes, np.divide(config.size_mm, vol_shape_orig))

    # Calculate all the orientation keypoints
    num_boxes = len(boxes) - 1
    itr = 0
    orien_kps = np.zeros((num_boxes*3, 3))
    for key in boxes:
        if not key == "vol_shape_orig":
            item = boxes[key]
            R = pc_util.euler_to_rotation_matrix(item["rx"], item["ry"], item["rz"])
            t = np.array([item["x"], item["y"], item["z"]])
            orien_kps[itr, :] = R@np.array([0, 0, 0]) + t
            orien_kps[itr+1, :] = R@np.array([1, 0, 0]) + t
            orien_kps[itr+2, :] = R@np.array([0, 1, 0]) + t
            itr += 3
    bbox1 = boxes["bbox1"]
    gripper_loc = np.array([bbox1["x"], bbox1["y"], bbox1["z"]])

    if augmentations is not None:
        for augmentation in augmentations:
            volume, orien_kps = augmentation(volume, orien_kps)
    
    if config.cube:
        volume = volume[:, ::21, ::35] #output (28, 55, 56)
        vol_shape_pre_pad = volume.shape
        x_pad = 14
        y_pad = 1
        z_pad = 0
        volume = np.pad(volume, pad_width=((x_pad, x_pad), (y_pad, 0), (0, 0)))
    else:
        volume = volume[:, ::11, ::18] #output (28, 105, 106)
        volume = volume[:, :-1, :]
        vol_shape_pre_pad = volume.shape
        x_pad = 2
        y_pad = 0
        z_pad = 2
        volume = np.pad(volume, pad_width=((x_pad, x_pad), (0, 0), (z_pad, z_pad)))
    final_vol_shape = np.array(volume.shape)
    volume = np.expand_dims(volume, axis=0) # Add channel dim

    ratio = np.divide(vol_shape_pre_pad, vol_shape_orig)
    # These keypoints are going to be in the final vol's shape
    #orien_kps = orien_kps * ratio[None, :] + np.ones((orien_kps.shape[0], 3)) * np.array([x_pad, y_pad, z_pad])[None, :]
    gripper_loc = np.multiply(gripper_loc, ratio) + np.array([x_pad, y_pad, z_pad])
    
    target = np.zeros(num_boxes*6 + 3)
    target[-3:] = gripper_loc / np.array(final_vol_shape) # Normalize the location of the gripper
    for i in range(num_boxes):
        x = orien_kps[i*3+1, :] - orien_kps[i*3, :]
        target[i*6:i*6+3] = x/np.linalg.norm(x)
        y = orien_kps[i*3+2, :] - orien_kps[i*3, :]
        target[i*6+3:i*6+6] = y/np.linalg.norm(y)
        angle = deg(acos(np.dot(x, y)/(np.linalg.norm(x)*np.linalg.norm(y))))
        assert round(angle) == 90, "The link coordinates are not orthogonal!"

    return {
        "input" : torch.tensor(volume, dtype=config.dtype).to(config.device),
        "target" : torch.tensor(target, dtype=config.dtype).to(config.device),
        "vol_path" : volume_path,
        "metrics_dict" : {
            "pose_gt_mm" : pose_gt_mm,
            "trans_pad" : np.array([x_pad, y_pad, z_pad]),
            "vox2mm_ratio" : np.divide(config.size_mm, vol_shape_pre_pad),
            "orientation_kps" : orien_kps
        }
    }

def get_rot_and_trans(boxes):

    ts = []
    Rs = []
    for key in boxes:
        if not key == 'vol_shape_orig':
            item = boxes[key]
            ts.append(np.array([item["x"], item["y"], item["z"]]))
            Rs.append(pc_util.euler_to_rotation_matrix(item["rx"], item["ry"], item["rz"]))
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

def gram_schmidt_process(e_x, e_y, e_z):
    # Normalize e_z to ensure it's a unit vector
    e_z = normalize(e_z)
    
    # Orthogonalize e_x with respect to e_z
    e_x = e_x - np.dot(e_x, e_z) * e_z
    e_x = normalize(e_x)
    
    # Orthogonalize e_y with respect to e_z and e_x
    e_y = e_y - np.dot(e_y, e_z) * e_z - np.dot(e_y, e_x) * e_x
    e_y = normalize(e_y)
    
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
    rx, ry, rz = pc_util.rotation_matrix_to_euler(R)

    pose = np.zeros(8)
    pose[:3] = t
    pose[3:6] = np.array([deg(rx), deg(ry), deg(rz)])
    pose[6] = theta1
    pose[7] = theta2

    return pose

def transform_MedNet_6Dangle_reg2(volume, boxes, volume_path, config, augmentations=None):
    """Transforms links into angle representation from https://arxiv.org/pdf/1812.07035
        When we downsample the volume, the non-uniform downsampling makes it so that 
        the local coordinate axes of links will no longer be orthogonal to each other. 
        In this transform, we simply accept this, and hope that any ML model will be able
        to regress both axes anyway. If that regression is close enough, the axes should 
        be othogonal again after scaling back to mm. 
    """

    vol_shape_orig = boxes["vol_shape_orig"]
    #pose_gt_mm = get_pose_from_boxes(boxes, np.divide(config.size_mm, vol_shape_orig))

    # Get rotation and translation
    Rs, ts = get_rot_and_trans(boxes)
    
    if config.cube:
        volume = volume[:, ::21, ::35] #output (28, 55, 56)
        vol_shape_pre_pad = volume.shape
        x_pad = 14
        y_pad = 1
        z_pad = 0
        volume = np.pad(volume, pad_width=((x_pad, x_pad), (y_pad, 0), (0, 0)))
    else:
        volume = volume[:, ::11, ::18] #output (28, 105, 106)
        volume = volume[:, :-1, :]
        vol_shape_pre_pad = volume.shape
        x_pad = 2
        y_pad = 0
        z_pad = 2
        volume = np.pad(volume, pad_width=((x_pad, x_pad), (0, 0), (z_pad, z_pad)))
    final_vol_shape = np.array(volume.shape)
    volume = np.expand_dims(volume, axis=0) # Add channel dim

    # Adjust translation vectors and rotation matrices to new coordinate system
    scaling = np.divide(vol_shape_pre_pad, vol_shape_orig)
    num_boxes = len(ts)
    for i in range(num_boxes):
        ts[i] = np.multiply(ts[i], scaling) + np.array([x_pad, y_pad, z_pad])
        Rs[i] = pc_util.transform_rotation_matrix(Rs[i], scaling)
        #rx, ry, rz = pc_util.rotation_matrix_to_euler(Rs[i])
        #ex, ey, ez = gram_schmidt_process(Rs[i][:, 0], Rs[i][:, 1], Rs[i][:, 2])
        #Rs[i] = np.concatenate((ex[:, None], ey[:, None], ez[:, None]), axis=1)

    # Get orientation keypoints (we do this both for visualization purposes and to make use 
    # of the augmentation functions that already exist)
    orien_kps = get_orien_kps(Rs, ts)
    
    if augmentations is not None:
        for augmentation in augmentations:
            volume, orien_kps = augmentation(volume, orien_kps)

    target = np.zeros(15)
    target[-3:] = ts[1] / np.array(final_vol_shape) # Normalize the location of the gripper
    target[:3] = (orien_kps[2, :] - orien_kps[0, :])/np.linalg.norm(orien_kps[2, :] - orien_kps[0, :])
    target[3:6] = (orien_kps[4, :] - orien_kps[3, :])/np.linalg.norm(orien_kps[4, :] - orien_kps[3, :])
    target[6:9] = (orien_kps[5, :] - orien_kps[3, :])/np.linalg.norm(orien_kps[5, :] - orien_kps[3, :])
    target[9:12] = (orien_kps[8, :] - orien_kps[6, :])/np.linalg.norm(orien_kps[8, :] - orien_kps[6, :])

    vox2mm = np.divide(config.size_mm, vol_shape_pre_pad)
    trans_pad = np.array([x_pad, y_pad, z_pad])
    pose_gt_mm2 = pose_from_6Dangle_reg2(target, vox2mm, trans_pad, final_vol_shape)    

    return {
        "input" : torch.tensor(volume, dtype=config.dtype).to(config.device),
        "target" : torch.tensor(target, dtype=config.dtype).to(config.device),
        "vol_path" : volume_path,
        "metrics_dict" : {
            "pose_gt_mm" : pose_gt_mm2,
            "trans_pad" : trans_pad,
            "vox2mm_ratio" : vox2mm,
            "vol_shape_orig" : vol_shape_orig,
            "final_vol_shape" : final_vol_shape,
            "orientation_kps" : orien_kps
        }
    }

##############

def transform_kitti_vox(volume, boxes, config, data_config, augmentations=None):
    """Data transformation for the kitti models. This function
        voxelizes point clouds in the format that PcDet wants. 
        For now, this works better for the OpenPcDet model.

        Parameters:
        - Volume: nx4 point cloud data 
        - boxes: boxes as numpy array
        - config: Data config for PcDet models (not the regular config)
        - augmentations: not really immplemented yet. 
    """
    voxel_size = data_config.voxel_size.tolist()
    coors_range = data_config.point_cloud_range.tolist()
    pcloud = torch.tensor(volume, dtype=config.dtype).to(config.device)
    voxel, voxel_num_points = pc_util.voxelize_point_cloud(pcloud, voxel_size, coors_range, data_config.num_point_features, 5)
    voxel_features, voxel_coords = pc_util.voxelize_points(volume, data_config.voxel_size, data_config.grid_size)
    
    # Voxel coords is oriented incorrectly, fix:
    voxel_coords_new = torch.tensor(voxel_coords, dtype=torch.float32)
    voxel_coords_new[:, 0] = voxel_coords[:, 2]
    voxel_coords_new[:, 2] = voxel_coords[:, 0]


    return {
        "voxels": voxel.to(config.device),
        "voxel_num_points": voxel_num_points.to(config.device),
        "voxel_features": voxel_features.to(config.device),
        "voxel_coords": voxel_coords_new.to(config.device),
        "gt_boxes": torch.tensor(boxes, dtype=torch.float32).to(config.device),
        "voxel_coords": voxel_coords_new.to(config.device),
        "gt_boxes": torch.tensor(boxes, dtype=torch.float32).cuda()
    }

def normalize_pcloud(pcloud, workspace_size):
    '''Normalize point cloud based on size of OCT workspace'''
    return pcloud / workspace_size[None, :]


def transform_PointNet_regression(volume, keypoints, volume_path, config, augmentations=None):
    '''Transformation function for regression-based pointnet++ model
        Params:
        - Volume: voxel volume with shape (D, H, W)
        - Keypoints: ndarray of keypoints with shape (num_keypoints, 3)
        - augmentations: data augmentation, this is not used here
        - regress_pose_directly: if true, this will create a target tensor containing the pose params, 
        including x,y, z position, joint angles and orientation. If False, this function create a target conisiting
        of keypoints.
    '''
    if augmentations is not None:
        for augmentation in augmentations:
            volume, keypoints = augmentation(volume, keypoints)

    # Convert the voxel volume to a list of points with shape (3, N),
    # Where N is the number of points.
    vol_shape_orig = np.array(volume.shape)
    volume = volume[:, ::5, ::5]
    vol_shape_ds = np.array(volume.shape)
    point_set = pc_util.convert_volume_to_pcloud(volume, 0.6)
    # Change npoints below depending on how many points in point cloud
    npoints = 13000
    point_set = farthest_point_sample(point_set, npoints)
    point_set = point_set / vol_shape_ds[None, :]
    point_set = np.transpose(point_set, (1, 0))
    
    volume_old_shape = config.size_voxels

    #normalize keypoints
    keypoints = keypoints.reshape((-1, 3))
    
    if config.regress_output == 1:
        # Convert keypoints to mm first
        ratio = np.divide(config.size_mm, vol_shape_orig)
        keypoints = keypoints / ratio[None, :]
        position, orientation, theta1, theta2 = calc_targets_np(keypoints)
        # For target, normalize stuff
        target = np.zeros(8, dtype=np.float64)
        target[:3] = position / config.size_mm
        target[3:6] = orientation 
        target[6] = theta1 / 90
        target[7] = theta2 / 90

        return {
            "input" : torch.tensor(point_set, dtype=torch.float32),
            "target" : torch.tensor(target, dtype=torch.float32),
            "keypoints": keypoints,
            "position": position,
            "orientation": orientation,
            "theta1": theta1,
            "theta2": theta2,
            "vol_path" : volume_path
        }
    else: 
        # Normalize keypoints from 0 to 1
        keypoints_norm = keypoints / vol_shape_orig[None, :]
        target = keypoints_norm.flatten()

        return {'input' : torch.tensor(point_set, dtype=config.dtype).to(config.device),
                'target' : torch.tensor(target, dtype=config.dtype).to(config.device),
                'vol_path' : volume_path,
                'metrics_dict' : {
                    'keypoints_vox' : torch.tensor(keypoints, dtype=config.dtype).to(config.device),
                    'keypoints_mm' : keypoints * np.divide(config.size_mm, vol_shape_orig)[None, :],
                    'trans_pad' : np.array([0, 0, 0]),
                    "vox2mm_ratio" : config.size_mm,
                }
                }


def transform_PointNet_heatmaps(volume, keypoints, volume_path, config, augmentations=None):
    
    if augmentations is not None:
        for augmentation in augmentations:
            volume, keypoints = augmentation(volume, keypoints)
    
    # If some keypoints are outside of FoV of OCT vol, translate them into vol
    keypoints = ensure_keypoints_within_OCT_vol(keypoints, volume.shape, stepsize=1)

    # Convert volume shape 
    vol_shape_orig = np.array(volume.shape)
    volume = volume[:, ::5, ::5]
    vol_shape_ds = np.array(volume.shape)
    point_set = pc_util.convert_volume_to_pcloud(volume, 0.6)
    npoints = 13000
    point_set = farthest_point_sample(point_set, npoints)
    point_set = point_set / vol_shape_ds[None, :]
    
    
    volume_old_shape = config.size_voxels

    #normalize keypoints
    keypoints = keypoints.reshape((-1, 3))
    keypoints = keypoints / vol_shape_orig[None, :]

    # Generate Heatmap    
    heatmap = pc_util.calc_pcheatmaps(point_set, keypoints, k=100, r=1/4)

    point_set = np.transpose(point_set, (1, 0))
    return {'input' : torch.tensor(point_set, dtype=config.dtype).to(config.device),
            'target' : torch.tensor(heatmap, dtype=config.dtype).to(config.device),
            'keypoints' : keypoints,
            'keypoints_mm' : keypoints * np.divide(config.size_mm, vol_shape_orig)[None, :],
            'vol_path' : volume_path,
            'trans_dict' : {
                    "trans_pad" : np.array([0, 0, 0]),
                    "vox2mm_ratio" : config.size_mm,
                }
        }


############# MIP Model data transforms #########################

def transform_StandardMIP(volume, keypoints, volume_path, config, augmentations=None):
    ''' Transforms data to convert 3D Volume into 2D MIP images from three sides of the volume
    '''

    # If some keypoints are outside of FoV of OCT vol, translate them into vol
    keypoints = ensure_keypoints_within_OCT_vol(keypoints, volume.shape, stepsize=1)

    if augmentations is not None:
        for augmentation in augmentations:
            volume, keypoints = augmentation(volume, keypoints)

    # Generate MIP images from different views
    # Top view MIP (XY plane, projection along Z-axis)
    mip_top_view = np.max(volume, axis=0)  # Shape will be (1152, 1936)

    # Side view MIP (YZ plane, projection along X-axis)
    mip_side_view = np.max(volume, axis=1)  # Shape will be (28, 1936)

    # Front view MIP (XZ plane, projection along Y-axis)
    mip_front_view = np.max(volume, axis=2)  # Shape will be (28, 1152)

    # Resize MIP images to 224x224
    mip_top_view_resized = resize_image(mip_top_view, new_shape=(224, 224))
    mip_side_view_resized = resize_image(mip_side_view, new_shape=(224, 224))
    mip_front_view_resized = resize_image(mip_front_view, new_shape=(224, 224))

    # Add channel dimension to make them (224, 224, 1)
    mip_top_view_resized = mip_top_view_resized[..., np.newaxis]
    mip_side_view_resized = mip_side_view_resized[..., np.newaxis]
    mip_front_view_resized = mip_front_view_resized[..., np.newaxis]

    # Stack the MIP images into 3 channels (top, side, front) to make a (224, 224, 3) image
    mip_combined = np.stack([mip_top_view_resized.squeeze(),
                         mip_side_view_resized.squeeze(),
                         mip_front_view_resized.squeeze()], axis=-1)

    position, orientation, theta1, theta2 = calc_targets_np(keypoints)

    target = np.zeros(8, dtype=np.float64)
    target[:3] = position / volume.shape[-3:]  # normalized [[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]]
    target[3:6] = orientation  # already normalized unit vector
    target[6] = theta1 / 90.0  # normalized [-1.0, 1.0]
    target[7] = theta2 / 90.0  # normalized [0.0, 1.0]

    return torch.from_numpy(mip_combined), target, {
        "keypoints": keypoints,
        "position": position,
        "orientation": orientation,
        "theta1": theta1,
        "theta2": theta2,
        "volume_size": volume.shape[-3:],
        "MIP_combined": mip_combined
    }
