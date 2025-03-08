import utils.sparse_util as sp_util
from utils.util import ensure_keypoints_within_OCT_vol, get_euler_keypoints, ensure_euler_keypoints_within_OCT_vol, euler_to_rotation_matrix
import torch
import numpy as np

def transform_sparse_regression(volume, labels, volume_path, config, augmentations):
    """Data transform for minkFCNN"""

    vol_shape_orig = volume.shape

    # If we use additional keypoints to get the euler angles, calculate these here
    if config.estimate_euler_angles:
        keypoints = labels['keypoints']
        vol_shape_label = labels['vol_shape_label']
        euler_kps = get_euler_keypoints(keypoints, labels, config.euler_kp_dist)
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

    if augmentations is not None:
        for augmentation in augmentations:
            volume, keypoints = augmentation(volume, keypoints)


    if config.slices28:
        volume = volume[:, ::config.downsample_factor[1], ::config.downsample_factor[2]]
    else:
        volume = volume[::config.downsample_factor[0], ::config.downsample_factor[1], ::config.downsample_factor[2]]

    # Downsample volume
    vol_shape_ds = volume.shape
    keypoints_norm = keypoints * np.divide(np.ones(3), vol_shape_orig)[None, :]
    keypoints_vol = keypoints * np.divide(vol_shape_ds, vol_shape_orig)[None, :]

    volume = torch.tensor(volume.copy(), dtype=torch.float32).to(config.device)
    tensor_field, _ = sp_util.voxel_to_METensorField(volume, config.device, threshold=config.sparse_threshold, sparseTensor=True)

    vox2mm_ratio = config.size_mm
    keypoints_mm = keypoints_norm * vox2mm_ratio[None, :]

    metrics_dict = {
            "vox2mm_ratio": vox2mm_ratio,
            "keypoints_mm": keypoints_mm, 
            "keypoints_vol": keypoints_vol, 
            "trans_pad": np.array([0, 0, 0]),
        }
    if euler_angles is not None:
        metrics_dict.update({'euler_angles' : euler_angles})

    return {
        "input": tensor_field,
        "target": torch.tensor(keypoints_norm.flatten(), dtype=torch.float32).to(config.device),
        "metrics_dict" : metrics_dict
         }



def transform_voxelnext_spconv(volume, labels, volume_path, config, augmentations=None):

    vol_shape_orig = np.array(volume.shape)

    # If we use additional keypoints to get the euler angles, calculate these here
    if config.estimate_euler_angles:
        keypoints = labels['keypoints']
        vol_shape_label = labels['vol_shape_label']
        rx, ry, rz = labels['bbox1']['rx'], labels['bbox1']['ry'], labels['bbox1']['rz']
        #euler_kps = get_euler_keypoints(keypoints, labels, config.euler_kp_dist)
        euler_angles = np.array([rx, ry, rz])
        
        if config.regress_rot:
            R = euler_to_rotation_matrix(rx, ry, rz)
            rot = R[:, 1] / np.linalg.norm(R[:, 1]) # Chose e_y for regression
            ### Moves keypoints that are outside the field of view 
            keypoints = ensure_keypoints_within_OCT_vol(keypoints, vol_shape_label, stepsize=1)
            keypoints = np.concatenate((keypoints, rot[None, :]), axis=0) / vol_shape_label * vol_shape_orig
        else:
            euler_kps = get_euler_keypoints(keypoints, labels, config.euler_kp_dist)
            keypoints = np.concatenate((keypoints, euler_kps), axis=0) / vol_shape_label * vol_shape_orig
            keypoints[:6, :] = ensure_keypoints_within_OCT_vol(keypoints[:6, :], vol_shape_orig, stepsize=1)
            keypoints[6:, :] = ensure_euler_keypoints_within_OCT_vol(keypoints[2, :], keypoints[6, :], keypoints[7, :], vol_shape_orig, stepsize=1)
    else:
        keypoints = labels
        euler_angles = None # We won't need GT euler angles in this case
        ### Moves keypoints that are outside the field of view 
        keypoints = ensure_keypoints_within_OCT_vol(keypoints, volume.shape, stepsize=1)
    
    if augmentations is not None:
        for augmentation in augmentations:
            volume, keypoints = augmentation(volume, keypoints)
    

    # Convert volume shape 
    if config.slices28:
        volume = volume[:, ::config.downsample_factor[1], ::config.downsample_factor[2]]
    else:
        volume = volume[::config.downsample_factor[0], ::config.downsample_factor[1], ::config.downsample_factor[2]]

    vol_shape_ds = np.array(volume.shape)
    ratio_big = vol_shape_ds * np.array([15.876, 9.375, 13.381]) 
    vol_shape_desired = ratio_big / (ratio_big[2] / vol_shape_ds[2])
    vol_shape_desired[0] = (1096 / config.downsample_factor[1]) * 15.876 / (ratio_big[2] / vol_shape_ds[2])
    
    volume = torch.tensor(volume.copy(), dtype=torch.float32).to(config.device)
    if volume_path == '/workspaces/pose/Data/pose-estimation/data/July 11/out_of_view/8_preview.npy' or volume_path=='/workspaces/pose/Data/pose-estimation/data/ISMR/bot_1/set3_2_artprev.npy':
        n=1

    ratio_vol = np.divide(vol_shape_desired, vol_shape_ds)
    sp = sp_util.voxel_to_spconv(volume, device=config.device, batch_size=config.batch_size, 
                                 sparse_shape=torch.tensor(vol_shape_desired).to(config.device), 
                                 threshold=config.sparse_threshold, 
                                 coord_scale=torch.tensor(ratio_vol).to(config.device))
    
    keypoints.reshape((-1, 3))
    keypoints = keypoints * np.divide(vol_shape_desired, vol_shape_orig)[None, :]

    #keypoints_est = pc_util.get_keypoints_from_pcheatmap(coordinates, heatmap, num_keypoints=6, M=50, r=50)
    vox2mm_ratio = np.divide(config.size_mm, vol_shape_desired)
    metrics_dict = {
                'num_points': sp.indices.shape[0],
                'keypoints_mm' : keypoints * vox2mm_ratio[None, :],
                'vol_path' : volume_path,
                "trans_pad" : np.array([0, 0, 0]),
                "vox2mm_ratio" : vox2mm_ratio,
            }
    if euler_angles is not None:
        metrics_dict.update({'euler_angles' : euler_angles})
    
    if config.regress_rot:
        # Re-normalize the rotation vector
        keypoints[6, :] = keypoints[6, :] / np.linalg.norm(keypoints[6, :])


    #if not ('ISMR' in volume_path):
    #    n=1

    return {'input': sp,
            'vol_shape': torch.tensor(vol_shape_desired, dtype=torch.float32).to(config.device),
            'target_keypoints' : torch.tensor(keypoints, dtype=torch.float32).to(config.device),
            'metrics_dict': metrics_dict
        }