import utils.sparse_util as sp_util
import utils.util as util 
import torch
import numpy as np
from config import sparse_cfg

def transform_sparse_regression(volume, labels, volume_path, config, augmentations):
    """Data transform for minkFCNN"""

    vol_shape_orig = volume.shape

    # If we use additional keypoints to get the euler angles, calculate these here
    if config.estimate_euler_angles:
        keypoints = labels['keypoints']
        vol_shape_label = labels['vol_shape_label']
        euler_kps, R = util.get_euler_keypoints2(keypoints, labels)
        keypoints = np.concatenate((keypoints, euler_kps), axis=0) / vol_shape_label * vol_shape_orig
        orientation = R

        ### Moves keypoints that are outside the field of view 
        keypoints[:6, :] = util.ensure_keypoints_within_OCT_vol(keypoints[:6, :], vol_shape_orig, stepsize=1)
        keypoints[6:, :] = util.ensure_euler_keypoints_within_OCT_vol2(keypoints[2, :], keypoints[6:, :], vol_shape_orig, stepsize=0.5)
        
    else:
        keypoints = labels
        orientation = None # We won't need GT euler angles in this case
        ### Moves keypoints that are outside the field of view 
        keypoints = util.ensure_keypoints_within_OCT_vol(keypoints, volume.shape, stepsize=1)

    if augmentations is not None:
        for augmentation in augmentations:
            volume, keypoints = augmentation(volume, keypoints)

    if config.scale_coords:
        ratio_big = vol_shape_orig * np.array([15.876, 9.375, 13.381]) 
        vol_shape_desired = ratio_big / (ratio_big[2] / vol_shape_orig[2])
        vol_shape_desired[0] = (1096 / config.downsample_factor[1]) * 15.876 / (ratio_big[2] / vol_shape_orig[2])
        ratio_vol = torch.tensor(np.divide(vol_shape_desired, vol_shape_orig), dtype=torch.float32).to(config.device)
    else:
        ratio_vol = None

    # Downsample volume
    keypoints_norm = keypoints * np.divide(np.ones(3), vol_shape_orig)[None, :]

    volume = torch.tensor(volume.copy(), dtype=torch.float32).to(config.device)
    tensor_field, coords = sp_util.voxel_to_METensorField(volume, config.device, threshold=config.sparse_threshold, coord_scale=ratio_vol)

    vox2mm_ratio = config.size_mm
    keypoints_mm = keypoints_norm * vox2mm_ratio[None, :]

    metrics_dict = {
            "vox2mm_ratio": vox2mm_ratio,
            "keypoints_mm": keypoints_mm, 
            "keypoints_vol": keypoints,
            "vol_dense" : volume, 
            "trans_pad": np.array([0, 0, 0]),
        }
    if orientation is not None:
        metrics_dict.update({'orientation' : orientation})

    return {
        "input": tensor_field,
        "target": torch.tensor(keypoints_norm.flatten(), dtype=torch.float32).to(config.device),
        "metrics_dict" : metrics_dict
         }



def transform_regression_spconv(volume, labels, volume_path, config, augmentations=None):
    ''' Transform function for the spconv based ResNet model'''

    vol_shape_ds = volume.shape

    # If we use additional keypoints to get the euler angles, calculate these here
    if config.estimate_euler_angles:
        keypoints = labels['keypoints']
        vol_shape_label = labels['vol_shape_label']
        euler_kps, R = util.get_euler_keypoints2(keypoints, labels)
        keypoints = np.concatenate((keypoints, euler_kps), axis=0) / vol_shape_label * vol_shape_ds
        orientation = R

        ### Moves keypoints that are outside the field of view 
        keypoints[:6, :] = util.ensure_keypoints_within_OCT_vol(keypoints[:6, :], vol_shape_ds, stepsize=1)
        keypoints[6:, :] = util.ensure_euler_keypoints_within_OCT_vol2(keypoints[2, :], keypoints[6:, :], vol_shape_ds, stepsize=0.5)
        
    else:
        keypoints = labels
        orientation = None # We won't need GT euler angles in this case
        ### Moves keypoints that are outside the field of view 
        keypoints = util.ensure_keypoints_within_OCT_vol(keypoints, volume.shape, stepsize=1)

    if augmentations is not None:
        for augmentation in augmentations:
            volume, keypoints = augmentation(volume, keypoints)

    if config.scale_coords:
        ratio_big = vol_shape_ds * np.array([15.876, 9.375, 13.381]) 
        vol_shape_desired = ratio_big / (ratio_big[2] / vol_shape_ds[2])
        vol_shape_desired[0] = (1096 / config.downsample_factor[1]) * 15.876 / (ratio_big[2] / vol_shape_ds[2])
        ratio_vol = torch.tensor(np.divide(vol_shape_desired, vol_shape_ds), dtype=torch.float32).to(config.device)
        vol_shape_desired = torch.tensor(vol_shape_desired, dtype=torch.float32).to(config.device)
        vol_shape_desired_int = torch.round(vol_shape_desired, decimals=0).to(torch.int32)
    else:
        vol_shape_desired = torch.tensor(vol_shape_ds, dtype=torch.float32).to(config.device)
        vol_shape_desired_int = torch.round(vol_shape_desired, decimals=0).to(torch.int32)
        ratio_vol = None

    # Downsample volume
    keypoints_norm = keypoints * np.divide(np.ones(3), vol_shape_ds)[None, :]
    keypoints_vox = keypoints * np.divide(vol_shape_desired.detach().cpu().numpy(), vol_shape_ds)[None, :]
    keypoints_mm = keypoints * np.divide(config.size_mm, vol_shape_ds)[None, :]

    volume = torch.tensor(volume.copy(), dtype=torch.float32).to(config.device)
    sp, _ = sp_util.voxel_to_spconv(volume, config.device, batch_size=config.batch_size,
                                 sparse_shape=vol_shape_desired_int.to(config.device), 
                                 threshold=config.sparse_threshold, 
                                 coord_scale=ratio_vol)
    
    if sparse_cfg.normalize_target:
        target = keypoints_norm.flatten()
        vox2mm_ratio = config.size_mm
    else:
        target = keypoints_vox.flatten()
        vox2mm_ratio = np.divide(config.size_mm, vol_shape_desired.detach().cpu().numpy())


    metrics_dict = {
            "vox2mm_ratio": vox2mm_ratio,
            "keypoints_mm": keypoints_mm, 
            "keypoints_vol": keypoints_vox,
            "vol_dense" : volume, 
            "trans_pad": np.array([0, 0, 0]),
        }
    if orientation is not None:
        metrics_dict.update({'orientation' : orientation})

    
    return {
        "input": sp,
        "target": torch.tensor(target, dtype=torch.float32).to(config.device),
        "metrics_dict" : metrics_dict,
        'vol_shape': vol_shape_desired_int,
        "vol_path": volume_path,}

    

def transform_voxelnext_spconv(volume, labels, volume_path, config, augmentations=None):

    vol_shape_ds = np.array(volume.shape)

    # If we use additional keypoints to get the euler angles, calculate these here
    if config.estimate_euler_angles:
        keypoints = labels['keypoints']
        vol_shape_label = labels['vol_shape_label']
        
        if config.regress_rot:
            rx, ry, rz = labels['bbox1']['rx'], labels['bbox1']['ry'], labels['bbox1']['rz']
            R = util.euler_to_rotation_matrix(rx, ry, rz)
            rot = R[:, 1] / np.linalg.norm(R[:, 1]) # Chose e_y for regression
            ### Moves keypoints that are outside the field of view 
            keypoints = util.ensure_keypoints_within_OCT_vol(keypoints, vol_shape_label, stepsize=1)
            keypoints = np.concatenate((keypoints, rot[None, :]), axis=0) / vol_shape_label * vol_shape_ds
        else:
            euler_kps, R = util.get_euler_keypoints2(keypoints, labels)
            keypoints = np.concatenate((keypoints, euler_kps), axis=0) / vol_shape_label * vol_shape_ds
            keypoints[:6, :] = util.ensure_keypoints_within_OCT_vol(keypoints[:6, :], vol_shape_ds, stepsize=0.5)
            keypoints[6:, :] = util.ensure_euler_keypoints_within_OCT_vol2(keypoints[2, :], keypoints[6:, :], vol_shape_ds, stepsize=1)
        
        orientation = R  
    else:
        keypoints = labels
        orientation = None # We won't need GT euler angles in this case
        ### Moves keypoints that are outside the field of view 
        keypoints = util.ensure_keypoints_within_OCT_vol(keypoints, volume.shape, stepsize=1)
    
    if augmentations is not None:
        for augmentation in augmentations:
            volume, keypoints = augmentation(volume, keypoints)
    
    if config.scale_coords:
        ratio_big = vol_shape_ds * np.array([15.876, 9.375, 13.381]) 
        vol_shape_desired = ratio_big / (ratio_big[2] / vol_shape_ds[2])
        vol_shape_desired[0] = (1096 / config.downsample_factor[1]) * 15.876 / (ratio_big[2] / vol_shape_ds[2])
        ratio_vol = torch.tensor(np.divide(vol_shape_desired, vol_shape_ds), dtype=torch.float32).to(config.device)
        vol_shape_desired = torch.tensor(vol_shape_desired, dtype=torch.float32).to(config.device)
        vol_shape_desired_int = torch.round(vol_shape_desired, decimals=0).to(torch.int32)
    else:
        vol_shape_desired = torch.tensor(vol_shape_ds, dtype=torch.float32).to(config.device)
        vol_shape_desired_int = torch.round(vol_shape_desired, decimals=0).to(torch.int32)
        ratio_vol = None
    
    volume_np = volume.copy()
    volume = torch.tensor(volume.copy(), dtype=torch.float32).to(config.device)

    sp, coords = sp_util.voxel_to_spconv(volume, device=config.device, batch_size=config.batch_size, 
                                 sparse_shape=vol_shape_desired_int.to(config.device), 
                                 threshold=config.sparse_threshold, 
                                 coord_scale=ratio_vol)
    
    keypoints.reshape((-1, 3))
    keypoints_out = keypoints * np.divide(vol_shape_desired.detach().cpu().numpy(), vol_shape_ds)[None, :]

    #keypoints_est = pc_util.get_keypoints_from_pcheatmap(coordinates, heatmap, num_keypoints=6, M=50, r=50)
    vox2mm_ratio = np.divide(config.size_mm, vol_shape_desired.detach().cpu().numpy())
    metrics_dict = {
                'num_points': sp.indices.shape[0],
                'keypoints_mm' : keypoints_out * vox2mm_ratio[None, :],
                'vol_path' : volume_path,
                "trans_pad" : np.array([0, 0, 0]),
                "vol_dense" : volume_np,
                "keypoints_vol" : keypoints,
                "vox2mm_ratio" : vox2mm_ratio,
            }
    if orientation is not None:
        metrics_dict.update({'orientation' : R})
    
    if config.regress_rot:
        # Re-normalize the rotation vector
        keypoints_out[6, :] = keypoints_out[6, :] / np.linalg.norm(keypoints_out[6, :])

    return {'input': sp,
            'vol_shape': vol_shape_desired_int,
            'target_keypoints' : torch.tensor(keypoints_out, dtype=torch.float32).to(config.device),
            'vol_path' : volume_path,
            'metrics_dict': metrics_dict
        }