import os
import numpy as np
import torch
from datasets.util import farthest_point_sample, pc_normalize
from keypoints.keypoint_calculations import calc_targets_np
from utils.preprocessing import synthetic_to_real
from utils.util import pad_volume_until_divisible_by, rescale_keypoints, get_euler_keypoints
from v2v_pose_net.src.coordinate_adjuster import CoordinateAdjuster
from v2v_pose_net.src.v2v_util import generate_heatmap, generate_heatmap_onehot, TensorDict
import utils.vox_util as vox_util
from utils.preprocessing import synthetic_to_real, flip_volume_and_keypoints
from utils.util import ensure_keypoints_within_OCT_vol, ensure_euler_keypoints_within_OCT_vol
from utils.preprocessing import adjust_black_white_levels
from scipy.ndimage import zoom
from config_utils import ModelZoo



def transform_dense_heatmap(volume, labels, volume_path, config, augmentations=None):

    vol_shape_orig = volume.shape

    # If we use additional keypoints to get the euler angles, calculate these here
        # If we use additional keypoints to get the euler angles, calculate these here
    if config.estimate_euler_angles:
        keypoints = labels['keypoints']
        vol_shape_label = labels['vol_shape_label']
        if config.euler_kp_dist is not None:
            euler_kp_dist = config.euler_kp_dist / config.size_mm * vol_shape_orig
        else:
            euler_kp_dist = None 
        euler_kps = get_euler_keypoints(keypoints, labels, euler_kp_dist)
        keypoints = np.concatenate((keypoints, euler_kps), axis=0) / vol_shape_label * vol_shape_orig
        rx, ry, rz = labels['bbox1']['rx'], labels['bbox1']['ry'], labels['bbox1']['rz']
        euler_angles = np.array([rx, ry, rz])
        ### Moves keypoints that are outside the field of view 
        keypoints[:6, :] = ensure_keypoints_within_OCT_vol(keypoints[:6, :], vol_shape_orig, stepsize=1)
        keypoints[6:, :] = ensure_euler_keypoints_within_OCT_vol(keypoints[2, :], keypoints[6, :], keypoints[7, :], vol_shape_orig, stepsize=1)
    else:
        keypoints = labels
        euler_angles = None # We won't need GT euler angles in this case
        ### Moves keypoints that are outside the field of view 
        keypoints = ensure_keypoints_within_OCT_vol(keypoints, volume.shape, stepsize=1)


    if config.slices28:
        volume = volume[:, ::config.downsample_factor[1], ::config.downsample_factor[2]]
    else:
        volume = volume[::config.downsample_factor[0], ::config.downsample_factor[1], ::config.downsample_factor[2]]
    
    div_factor = 16 if config.model == ModelZoo.MedNeXt else 8
    vol_shape_pre_pad = volume.shape
    volume, pad_width = pad_volume_until_divisible_by(volume, div_factor)
    final_vol_shape = volume.shape
    volume = np.expand_dims(volume, axis=0) # Add channel dim

    # Transform keypoints to match the new volumes shape
    ratio = np.divide(vol_shape_pre_pad, vol_shape_orig)
    keypoints_vox = keypoints * ratio[None, :] #+ np.ones((keypoints.shape[0], 3)) * np.array([x_pad, y_pad, z_pad])[None, :]
    
    # Generate the heatmap 
    heatmap = vox_util.generate_3d_heatmap(keypoints_vox, final_vol_shape, sigma=config.sigma)

    return {
        'input' : torch.tensor(volume.copy(), dtype=torch.float32).to(config.device),
        'target' : torch.tensor(heatmap, dtype=torch.float32).to(config.device),
        'vol_path' : volume_path,
        'metrics_dict' : {
            'keypoints' : keypoints_vox,
            'keypoints_mm' : keypoints * np.divide(config.size_mm, vol_shape_orig)[None, :],
            'vol_path' : volume_path,
            'trans_pad' : np.array([0, 0, 0]),
            "vox2mm_ratio" : np.divide(config.size_mm, vol_shape_pre_pad),
            "sigma" : config.sigma,
            "euler_angles": euler_angles
            }
    }

def transform_dense_regression(volume, labels, volume_path, config, augmentations=None):

    vol_shape_orig = volume.shape

    # If we use additional keypoints to get the euler angles, calculate these here
    if config.estimate_euler_angles:
        keypoints = labels['keypoints']
        vol_shape_label = labels['vol_shape_label']
        if config.euler_kp_dist is not None:
            euler_kp_dist = config.euler_kp_dist / config.size_mm * vol_shape_orig
        else:
            euler_kp_dist = None 
        euler_kps = get_euler_keypoints(keypoints, labels, euler_kp_dist)
        keypoints = np.concatenate((keypoints, euler_kps), axis=0) / vol_shape_label * vol_shape_orig
        rx, ry, rz = labels['bbox1']['rx'], labels['bbox1']['ry'], labels['bbox1']['rz']
        euler_angles = np.array([rx, ry, rz])
        ### Moves keypoints that are outside the field of view 
        keypoints[:6, :] = ensure_keypoints_within_OCT_vol(keypoints[:6, :], vol_shape_orig, stepsize=1)
        keypoints[6:, :] = ensure_euler_keypoints_within_OCT_vol(keypoints[2, :], keypoints[6, :], keypoints[7, :], vol_shape_orig, stepsize=1)
    else:
        keypoints = labels
        euler_angles = None # We won't need GT euler angles in this case
        ### Moves keypoints that are outside the field of view 
        keypoints = ensure_keypoints_within_OCT_vol(keypoints, volume.shape, stepsize=1)


    if config.slices28:
        volume = volume[:, ::config.downsample_factor[1], ::config.downsample_factor[2]]
    else:
        volume = volume[::config.downsample_factor[0], ::config.downsample_factor[1], ::config.downsample_factor[2]]
    
    volume, pad_width = pad_volume_until_divisible_by(volume, 8)
    final_vol_shape = volume.shape
    volume = np.expand_dims(volume, axis=0) # Add channel dim

    # Transform keypoints to match the new volumes shape
    ratio = np.divide(final_vol_shape, vol_shape_orig)
    keypoints_vox = keypoints * ratio[None, :] 

    keypoints_norm = keypoints_vox / final_vol_shape
    
    return {
        'input' : torch.tensor(volume.copy(), dtype=torch.float32).to(config.device),
        'target' : torch.tensor(keypoints_norm.flatten(), dtype=torch.float32).to(config.device),
        'vol_path' : volume_path,
        'metrics_dict' : {
            'keypoints_vox' : keypoints_vox,
            'keypoints_mm' : keypoints_norm * config.size_mm,
            'vol_path' : volume_path,
            'trans_pad' : np.array([0, 0, 0]),
            "vox2mm_ratio" : config.size_mm,
            "sigma" : config.sigma,
            "euler_angles": euler_angles
            }
    }
