import os
import numpy as np
import torch
from datasets.util import farthest_point_sample, pc_normalize
from keypoints.keypoint_calculations import calc_targets_np
from utils.preprocessing import synthetic_to_real
from utils.util import pad_volume_until_divisible_by, rescale_keypoints, get_euler_keypoints
from v2v_pose_net.src.coordinate_adjuster import CoordinateAdjuster
from v2v_pose_net.src.v2v_util import generate_heatmap, generate_heatmap_onehot, TensorDict
import pointcloud.pcloud_util as pc_util
from utils.preprocessing import synthetic_to_real, flip_volume_and_keypoints
from utils.util import ensure_keypoints_within_OCT_vol, ensure_euler_keypoints_within_OCT_vol
from utils.preprocessing import adjust_black_white_levels
from scipy.ndimage import zoom
from config_utils import EulerEstimation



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
        keypoints[6:, :] = ensure_euler_keypoints_within_OCT_vol(keypoints[6:, :], vol_shape_orig, stepsize=1)
    else:
        keypoints = labels
        euler_angles = None # We won't need GT euler angles in this case
        ### Moves keypoints that are outside the field of view 
        keypoints = ensure_keypoints_within_OCT_vol(keypoints, volume.shape, stepsize=1)
        

    if config.slices28:
        volume = volume[:, ::config.downsample_factor[1], ::config.downsample_factor[2]]
    else:
        volume = volume[::config.downsample_factor[0], ::config.downsample_factor[1], ::config.downsample_factor[2]]
    
    vol_shape_pre_pad = volume.shape
    volume, pad_width = pad_volume_until_divisible_by(volume, 8)
    final_vol_shape = volume.shape
    volume = np.expand_dims(volume, axis=0) # Add channel dim

    # Transform keypoints to match the new volumes shape
    ratio = np.divide(vol_shape_pre_pad, vol_shape_orig)
    keypoints_vox = keypoints * ratio[None, :] #+ np.ones((keypoints.shape[0], 3)) * np.array([x_pad, y_pad, z_pad])[None, :]
    
    # Generate the heatmap 
    heatmap = pc_util.generate_3d_heatmap(keypoints_vox, final_vol_shape, sigma=config.sigma)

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
        keypoints[6:, :] = ensure_euler_keypoints_within_OCT_vol(keypoints[6:, :], vol_shape_orig, stepsize=1)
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


############# MIP Model data transforms #########################

def transform_StandardMIP(volume, keypoints, volume_path, config, augmentations=None):
    ''' Transforms data to convert 3D Volume into 2D MIP images from three sides of the volume
    '''

    volume_old_shape = volume.shape

    # If the data is synthetic, apply the following preprocessing to make it more realistic
    # volume = synthetic_to_real(
    #     volume, config.remove_bright_voxels, config.signal_loss_depthwise, config.gaussian_noise, config.speckle_noise,
    #     config.rescale_to_oct, rescale_target_resolution=config.rescale_target_resolution,
    #     cache_path=os.path.join(config.cache_dir, volume_path) if config.cache_dir else None
    # )
    
    if not config.multiview:
        assert volume.shape[0] < volume.shape[1] < volume.shape[2], "Volume shape is NOT (width, height, depth)"
        xo, yo, zo = 0, 0, 0

        #print(volume.shape)
        if config.is_data_real:
            # volume = volume[::int(volume.shape[0] / 28), yo::config.downsample_factor, zo::config.downsample_factor]
            volume = volume[:, ::config.downsample_factor, ::config.downsample_factor]
            #print(volume.shape)
        else:
            volume = volume[xo::config.downsample_factor, yo::config.downsample_factor, zo::config.downsample_factor]


        #volume[:, -10:, :] = 0  # Remove the noise at the top of volume
        #volume[:, 580:680, :] = 0 # Remove the nyquist noise
        
        volume = generate_standard_mip(volume)
        volume = adjust_black_white_levels(volume, config.black_threshold, config.white_threshold)
    else:
        # Make a contiguous copy to avoid negative stride issues
        volume = np.ascontiguousarray(volume)
        volume = np.transpose(volume, (2, 0, 1))
    # This is direct regression with no heatmap, the keypoints do not need to be scaled to volume
    # keypoints = rescale_keypoints(keypoints, np.array((0, 0, 0)), volume_old_shape, volume.shape)


    # Apply augmentations
    # for augmentation in augmentations:
    #     volume, keypoints = augmentation(volume, keypoints)

    position, orientation, theta1, theta2 = calc_targets_np(keypoints)

    target = np.zeros(2, dtype=np.float64)
    target[0] = theta1 / 90.0  # normalized [-1.0, 1.0]
    target[1] = theta2 / 90.0  # normalized [0.0, 1.0]
    
    #print("Before permutation: ", volume.shape) 
    # Convert to torch tensor and permute dimensions from BHWC to BCHW format
    volume = torch.from_numpy(volume).permute(2, 0, 1)  # Change from (H,W,C) to (C,H,W)
    #print(volume.shape)
    return volume, target, {
        "keypoints": keypoints,
        "position": position,
        "orientation": orientation,
        "theta1": theta1,
        "theta2": theta2,
        "volume_size": volume.shape[-3:],
    }
    
def generate_standard_mip(volume):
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

    # Stack the MIP images along the last axis to create a (224, 224, 3) image
    mip_stack = np.stack([
        mip_top_view_resized,
        mip_side_view_resized,
        mip_front_view_resized
    ], axis=-1)

    #mip_stack = (mip_stack*255).astype(np.uint8)
    mip_stack = mip_stack.astype(np.float32)
    return mip_stack # numpy array of shape (224, 224, 3), float32

def resize_image(image, new_shape=(224, 224)):
    zoom_factors = (new_shape[0] / image.shape[0], new_shape[1] / image.shape[1])
    resized_image = zoom(image, zoom_factors)
    return resized_image