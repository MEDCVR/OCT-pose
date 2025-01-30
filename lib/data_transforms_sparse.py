import utils.sparse_util as sp_util
from utils.util import ensure_keypoints_within_OCT_vol
import torch
import numpy as np

def transform_mink_keypoints(volume, keypoints, volume_path, config, augmentations):
    """Data transform for minkFCNN"""

    old_vol_shape = volume.shape
    # If some keypoints are outside of FoV of OCT vol, translate them into vol
    keypoints = ensure_keypoints_within_OCT_vol(keypoints, volume.shape, stepsize=1)

    if augmentations is not None:
        for augmentation in augmentations:
            volume, keypoints = augmentation(volume, keypoints)

    # Downsample volume
    volume = volume[:, ::4, ::6]
    vol_shape_ds = volume.shape
    keypoints_norm = keypoints * np.divide(np.ones(3), old_vol_shape)[None, :]
    keypoints_vol = keypoints * np.divide(vol_shape_ds, old_vol_shape)[None, :]

    volume = torch.tensor(volume.copy(), dtype=torch.float32).to(config.device)
    tensor_field, coords = sp_util.voxel_to_METensorField(volume, config.device, threshold=0.55, sparseTensor=True)

    vox2mm_ratio = np.divide(vol_shape_ds, config.size_mm)
    keypoints_mm = keypoints_vol * vox2mm_ratio[None, :]


    return {
        "input": tensor_field,
        "target": torch.tensor(keypoints_vol.flatten(), dtype=torch.float32).to(config.device),
        "metrics_dict": {
            "vox2mm_ratio": vox2mm_ratio,
            "keypoints_mm": keypoints_mm, 
            "keypoints_vol": keypoints_vol, 
            "voxel_coords": coords,
            "trans_pad": np.array([0, 0, 0]),
            "volume": volume
        } }

def transform_voxelnext_spconv(volume, keypoints, volume_path, config, augmentations=None):
    
    if augmentations is not None:
        for augmentation in augmentations:
            volume, keypoints = augmentation(volume, keypoints)
    
    # If some keypoints are outside of FoV of OCT vol, translate them into vol
    keypoints = ensure_keypoints_within_OCT_vol(keypoints, volume.shape, stepsize=1)

    # Convert volume shape 
    vol_shape_orig = np.array(volume.shape)
    volume = volume[:, ::4, ::6]
    vol_shape_ds = np.array(volume.shape)
    volume = torch.tensor(volume.copy(), dtype=torch.float32).to(config.device)
    sp = sp_util.voxel_to_spconv(volume, device=config.device, batch_size=config.batch_size, 
                                 sparse_shape=vol_shape_ds, threshold=0.55)
    
    keypoints.reshape((-1, 3))
    keypoints = keypoints * np.divide(vol_shape_ds, vol_shape_orig)[None, :]

    #keypoints_est = pc_util.get_keypoints_from_pcheatmap(coordinates, heatmap, num_keypoints=6, M=50, r=50)
    vox2mm_ratio = np.divide(config.size_mm, vol_shape_ds)
    return {'input': sp,
            'vol_shape': torch.tensor(vol_shape_ds, dtype=torch.int32).to(config.device),
            'target_keypoints' : torch.tensor(keypoints, dtype=torch.float32).to(config.device),
            'metrics_dict': {
                'num_points': sp.indices.shape[0],
                'keypoints_mm' : keypoints * vox2mm_ratio[None, :],
                'vol_path' : volume_path,
                "trans_pad" : np.array([0, 0, 0]),
                "vox2mm_ratio" : vox2mm_ratio,
            }
        }