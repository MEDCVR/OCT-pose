import makepath
import os
import sys
import time
#sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

sys.path.append(os.path.abspath('/workspaces/pose'))
from dataclasses import dataclass, asdict
from functools import partial

import numpy as np
import torch
import torch.optim as optim
import wandb
from torch.utils.data import DataLoader
from torch.utils.data import default_collate

#from models import build_network, model_fn_decorator
from trainer import Trainer
import config
from config import BaseConfig
#from real_dataset import PointCloudDataset
from util import *
from keypoints.keypoint_calculations import calc_targets_np
from utils.augmentation import RandomFlip, RandomShift, RandomIntensity, RandomContrast, RandomOcclusion
from utils.util import ensure_keypoints_within_OCT_vol
from mixup import Mixup
#from v2v_pose_net.src.coordinate_adjuster import CoordinateAdjuster
#from utils.vis_util import visualize_tensor_volume_with_bounding_boxes
from datasets.real_dataset import RealDataset
from datasets.stl_keypoints_dataset_v3 import STLKeypointsDatasetMinimal
import pcloud_util as pc_util
#from pointcloud.new_models.minkowski import ResNet50, MinkUNetDual, MinkUNetReg 
#import MinkowskiEngine as ME
import lib.metrics as metr
#from utils.napari_visualization_test import visualize_in_napari
from lib.metrics import angle_between_direction_vecs, calc_errors_link_reg
from pointcloud.new_models.loss_funcs import VoxelNeXtLoss, FocalMSELoss, FocalLossSparse
#from utils.vis_util import visualize_pcheatmap_tensor
from easydict import EasyDict
from pointcloud.new_models.VoxelNeXtMini2 import VoxelNeXtMini3
import spconv.pytorch as spconv

######################################################################################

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
    tensor_field,_ = pc_util.voxel_to_METensorField(volume, config.device, threshold=0.55, sparseTensor=True)

    vox2mm_ratio = np.divide(vol_shape_ds, config.size_mm)
    keypoints_mm = keypoints_vol * vox2mm_ratio[None, :]


    return {
        "input": tensor_field,
        "target": torch.tensor(keypoints_vol.flatten(), dtype=torch.float32).to(config.device),
        "metrics_dict": {
            "vox2mm_ratio": vox2mm_ratio,
            "keypoints_mm": keypoints_mm, 
            "keypoints_vol": keypoints_vol, 
            "trans_pad": np.array([0, 0, 0]),
            "volume": volume
        }
    }

def transform_mink_6Dangle_reg(volume, boxes, volume_path, config, augmentations=None):
    """Transforms links into angle representation from https://arxiv.org/pdf/1812.07035
        When we downsample the volume, the non-uniform downsampling makes it so that 
        the local coordinate axes of links will no longer be orthogonal to each other. 
        In this transform, we simply accept this, and hope that any ML model will be able
        to regress both axes anyway. If that regression is close enough, the axes should 
        be othogonal again after scaling back to mm. 
    """

    vol_shape_orig = boxes["vol_shape_orig"]
    pose_gt_mm = pc_util.get_pose_from_boxes(boxes, np.divide(config.size_mm, vol_shape_orig))

    # Get rotation and translation
    Rs, ts = pc_util.get_rot_and_trans(boxes)
    
    volume = volume[:, ::4, ::6]
    final_vol_shape = np.array(volume.shape)
    volume = np.expand_dims(volume, axis=0) # Add channel dim

    # Adjust translation vectors and rotation matrices to new coordinate system
    scaling = np.divide(final_vol_shape, vol_shape_orig)
    num_boxes = len(ts)
    for i in range(num_boxes):
        ts[i] = np.multiply(ts[i], scaling) 
        Rs[i] = pc_util.transform_rotation_matrix(Rs[i], scaling)
        #rx, ry, rz = pc_util.rotation_matrix_to_euler(Rs[i])
        #ex, ey, ez = gram_schmidt_process(Rs[i][:, 0], Rs[i][:, 1], Rs[i][:, 2])
        #Rs[i] = np.concatenate((ex[:, None], ey[:, None], ez[:, None]), axis=1)

    # Get orientation keypoints (we do this both for visualization purposes and to make use 
    # of the augmentation functions that already exist)
    orien_kps = pc_util.get_orien_kps(Rs, ts)
    
    if augmentations is not None:
        for augmentation in augmentations:
            volume, orien_kps = augmentation(volume, orien_kps)

    target = np.zeros(15)
    target[-3:] = ts[1] / np.array(final_vol_shape) # Normalize the location of the gripper
    target[:3] = (orien_kps[2, :] - orien_kps[0, :])/np.linalg.norm(orien_kps[2, :] - orien_kps[0, :])
    target[3:6] = (orien_kps[4, :] - orien_kps[3, :])/np.linalg.norm(orien_kps[4, :] - orien_kps[3, :])
    target[6:9] = (orien_kps[5, :] - orien_kps[3, :])/np.linalg.norm(orien_kps[5, :] - orien_kps[3, :])
    target[9:12] = (orien_kps[8, :] - orien_kps[6, :])/np.linalg.norm(orien_kps[8, :] - orien_kps[6, :])

    vox2mm = np.divide(config.size_mm, final_vol_shape)
    trans_pad = np.array([0, 0, 0])
    pose_gt_mm2 = pc_util.pose_from_6Dangle_reg2(target, vox2mm, trans_pad, final_vol_shape)    

    volume = torch.tensor(volume.copy(), dtype=torch.float32).to(config.device)
    tensor_field = pc_util.voxel_to_METensorField(volume, config.device)

    return {
        "input" : tensor_field,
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

def transform_link_orien_reg(volume, keypoints, volume_path, config, augmentations=None):
    """Regress just link orientations"""
    old_vol_shape = volume.shape
    # If some keypoints are outside of FoV of OCT vol, translate them into vol
    keypoints = ensure_keypoints_within_OCT_vol(keypoints, volume.shape, stepsize=1)

    if augmentations is not None:
        for augmentation in augmentations:
            volume, keypoints = augmentation(volume, keypoints)

    volume = volume[:, ::4, ::6]
    final_vol_shape = volume.shape
    keypoints_ds = keypoints * np.divide(final_vol_shape, old_vol_shape)[None, :]

    # Create target 
    target = np.zeros(9)
    
    l1 = keypoints_ds[1, :] - keypoints_ds[0, :]
    target[:3] = l1/np.linalg.norm(l1)
    l2 = keypoints_ds[3, :] - keypoints_ds[2, :]
    target[3:6] = l2/np.linalg.norm(l2)
    l3 = keypoints_ds[5, :] - keypoints_ds[4, :]
    target[6:9] = l1/np.linalg.norm(l3)

    # Calculate join angles (in mm space)
    vox2mm = np.divide(config.size_mm, final_vol_shape)
    l1_mm = np.multiply(l1, vox2mm)
    l2_mm = np.multiply(l2, vox2mm)
    l3_mm = np.multiply(l3, vox2mm)
    theta1 = abs(angle_between_direction_vecs(l1_mm, l2_mm))
    if theta1 > 180:
        theta1 = 180 - theta1
    theta2 = angle_between_direction_vecs(l2_mm, l3_mm)

    volume = torch.tensor(volume.copy(), dtype=torch.float32).to(config.device)
    tensor_field = pc_util.voxel_to_METensorField(volume, config.device, sparseTensor=True)
    return {
        "input": tensor_field, 
        "target": torch.tensor(target, dtype=torch.float32).to(config.device), 
        "metrics_dict": {
            "vox2mm_ratio": vox2mm,
            "theta1": theta1,
            "theta2": theta2
        }
    }

def transform_mink_heatmaps(volume, keypoints, volume_path, config, augmentations=None):
    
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
    sp, coordinates = pc_util.voxel_to_METensorField(volume, config.device, threshold=0.55, sparseTensor=True)
    
    keypoints.reshape((-1, 3))
    keypoints = keypoints * np.divide(vol_shape_ds, vol_shape_orig)[None, :]
    
    #coordinates = coordinates.detach().cpu().numpy()
    #heatmap = pc_util.generate_sparse_3d_heatmaps(keypoints=keypoints, points=coordinates, r=100)

    #normalize keypoints and coordinates
    keypoints_norm = keypoints / vol_shape_ds

    #keypoints_est = pc_util.get_keypoints_from_pcheatmap(coordinates, heatmap, num_keypoints=6, M=50, r=50)
    vox2mm_ratio = config.size_mm
    return {'input': sp,
            'target_keypoints' : torch.tensor(keypoints, dtype=torch.float32).to(config.device),
            'target_reg' : torch.tensor(keypoints_norm.flatten(), dtype=torch.float32).to(config.device),
            'metrics_dict': {
                'num_points': coordinates.shape[0],
                'keypoints_mm' : keypoints_norm * vox2mm_ratio[None, :],
                'vol_path' : volume_path,
                "trans_pad" : np.array([0, 0, 0]),
                "vox2mm_ratio" : vox2mm_ratio,
            }
        }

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
    sp = pc_util.voxel_to_spconv(volume, device=config.device, batch_size=config.batch_size, 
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

def transform_sparse2dense_heatmaps(volume, keypoints, volume_path, config, augmentations=None):
    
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
    sp, coordinates = pc_util.voxel_to_METensorField(volume, config.device, threshold=0.55, sparseTensor=True)
    
    heatmap_shape = (16, 80, 80) # Code this in a better way later
    keypoints.reshape((-1, 3))
    keypoints = keypoints * np.divide(heatmap_shape, vol_shape_orig)[None, :]
    
    sigma = 3
    heatmaps = pc_util.generate_3d_heatmap(keypoints, shape=heatmap_shape, sigma=sigma)

    #keypoints_est = pc_util.get_keypoints_from_pcheatmap(coordinates, heatmap, num_keypoints=6, M=50, r=50)
    vox2mm_ratio = np.divide(config.size_mm, heatmap_shape)
    
    return {'input': sp,
            'target': torch.tensor(heatmaps, dtype=torch.float32).to(config.device),
            'metrics_dict': {
                'sigma': sigma,
                'keypoints_mm' : keypoints * vox2mm_ratio[None, :],
                'vol_path' : volume_path,
                "trans_pad" : np.array([0, 0, 0]),
                "vox2mm_ratio" : vox2mm_ratio,
            }
        }


def mink_collate_fn(batch):
    """
    Custom collate function for PyTorch DataLoader.

    Args:
        batch (list of dict): A batch of items where each item is a dictionary.

    Returns:
        dict: A batch dictionary where one key has custom collation, and others use default collation.
    """
    # Initialize the batch dictionary
    batch_dict = {}

    # Loop through all keys in the dictionary
    for key in batch[0]:
        if key == "input":
            # Custom collation logic for 'custom_key'
            # Example: If "custom_key" values are tensors, concatenate along the first dimension
            cntr=0
            for item in batch:
                num_points = item[key].F.shape[0]
                batch_idx = torch.ones((num_points, 1)).to(config.device) * int(cntr)
                if cntr == 0:
                    coords = torch.cat((batch_idx, item[key].C), dim=1).type(torch.int32)
                    features = item[key].F
                else:
                    coords_i = torch.cat((batch_idx, item[key].C), dim=1).type(torch.int32)
                    coords = torch.cat((coords, coords_i), dim=0)
                    features = torch.cat((features, item[key].F), dim=0).type(torch.float32)

                cntr += 1
            batch_dict[key] = ME.SparseTensor(coordinates=coords, features=features, device=config.device)
        else:
            # Default collation for all other keys
            batch_dict[key] = torch.utils.data.default_collate([item[key] for item in batch])

    return batch_dict

def spconv_collate_fn(batch):
    """
    Custom collate function for PyTorch DataLoader.

    Args:
        batch (list of dict): A batch of items where each item is a dictionary.

    Returns:
        dict: A batch dictionary where one key has custom collation, and others use default collation.
    """
    # Initialize the batch dictionary
    batch_dict = {}
    volume_size = batch[0]['vol_shape']

    # Loop through all keys in the dictionary
    for key in batch[0]:
        if key == "input":
            # Custom collation logic for 'custom_key'
            # Example: If "custom_key" values are tensors, concatenate along the first dimension
            cntr=0
            for item in batch:
                num_points = item[key].features.shape[0]
                batch_idx = torch.ones((num_points, 1)).to(config.device) * int(cntr)
                if cntr == 0:
                    coords = item[key].indices
                    coords[:, 0] *= int(cntr)
                    features = item[key].features
                else:
                    coords_i = item[key].indices
                    coords_i[:, 0] *= int(cntr)
                    coords = torch.cat((coords, coords_i), dim=0)
                    features = torch.cat((features, item[key].features), dim=0).type(torch.float32)

                cntr += 1
            batch_dict[key] = spconv.SparseConvTensor(features, coords, volume_size, config.batch_size)
        else:
            # Default collation for all other keys
            batch_dict[key] = torch.utils.data.default_collate([item[key] for item in batch])

    return batch_dict

def mink_unet_collate_fn(batch):
    """
    Custom collate function for PyTorch DataLoader.

    Args:
        batch (list of dict): A batch of items where each item is a dictionary.

    Returns:
        dict: A batch dictionary where one key has custom collation, and others use default collation.
    """
    # Initialize the batch dictionary
    batch_dict = {}

    # Loop through all keys in the dictionary
    for key in batch[0]:
        if key == "input":
            # Custom collation logic for 'custom_key'
            # Example: If "custom_key" values are tensors, concatenate along the first dimension
            cntr=0
            for item in batch:
                num_points = item[key].F.shape[0]
                batch_idx = torch.ones((num_points, 1)).to(config.device) * int(cntr)
                if cntr == 0:
                    coords = torch.cat((batch_idx, item[key].C), dim=1).type(torch.int32)
                    features = item[key].F
                else:
                    coords_i = torch.cat((batch_idx, item[key].C), dim=1).type(torch.int32)
                    coords = torch.cat((coords, coords_i), dim=0)
                    features = torch.cat((features, item[key].F), dim=0).type(torch.float32)

                cntr += 1
            batch_dict[key] = ME.SparseTensor(coordinates=coords, features=features, device=config.device)

        elif key == "target":
            cntr = 0
            for item in batch:
                if cntr == 0:
                    new_target = item[key]
                else:
                    new_target = torch.cat((new_target, item[key]), dim=0)
                cntr += 1
            batch_dict[key] = new_target
                
        elif key == "coordinates":
            cntr = 0
            for item in batch:
                num_points = item[key].shape[0]
                batch_idx = torch.ones((num_points, 1)).to(config.device) * int(cntr)
                if cntr == 0:
                    coords = torch.cat((batch_idx, item[key]), dim=1).type(torch.int32)
                else:
                    coords_i = torch.cat((batch_idx, item[key]), dim=1).type(torch.int32)
                    coords = torch.cat((coords, coords_i), dim=0)
                cntr += 1
            batch_dict[key] = coords
        

        else:
            # Default collation for all other keys
            batch_dict[key] = torch.utils.data.default_collate([item[key] for item in batch])

    return batch_dict

# Configurations
@dataclass(frozen=True)
class Config(BaseConfig):
    pass

if __name__ == '__main__':
    config = Config()
    print(asdict(config))

    # Uncomment below if you would like to use wandb (I don't know how to set this up)
    
    run = wandb.init(
        project="Minkowski-Pose-Estimation",
        name=f"{'VoxelNeXtMini3 - Regression Train'} {config.date_time}",
        config=asdict(config),
        tags=["Real-Dataset", "SmoothL1Loss(beta=0.08)", "Shared HM Head", "Separate Reg Heads", "Random k sampling (train)", "k=1 (inf.)"],
        mode="online" if config.logging_enabled else "disabled",
    )

    
    #run = None
    #######################################################################################
    # Data, transform, dataset and loader

    # Data
    print('==> Preparing data ..')

    #if not os.path.exists(config.checkpoint_dir):
    #    os.makedirs(config.checkpoint_dir)

    # Dataset and loader
    print(f'==> Preparing dataloaders with {config.loader_num_workers} workers ..')

    print(f"==> Creating Real Dataset. Data Root: {config.data_root}")

    dataset = RealDataset(config.data_root, config.label_root, return_boxes=False)
    
    train_set, val_set = uniform_split(dataset, config.val_split, {})
    # train_set, val_set = random_split(dataset, [1 - config.val_split, config.val_split])
    print(f"Train set size: {len(train_set)}, Val set size: {len(val_set)}")
    print(f"Train set indices: {train_set.indices}")
    print(f"Val set indices: {val_set.indices}")

    
    augmentations = []
    if config.random_flip:
        augmentations.append(RandomFlip())
    if config.random_shift:
        augmentations.append(RandomShift(dataset.get_input_size()))
    if config.random_intensity:
        augmentations.append(RandomIntensity())
    if config.random_contrast:
        augmentations.append(RandomContrast())
    if config.random_occlusion:
        augmentations.append(RandomOcclusion())
    

    train_set.dataset.transform = partial(transform_voxelnext_spconv, config=config, 
                                          augmentations=augmentations)
    val_set.dataset.transform = partial(transform_voxelnext_spconv, config=config, 
                                          augmentations=None)
    

    if config.mixup:
        mixup = Mixup(config.mixup_alpha)
        collate = lambda batch: mixup(*default_collate(batch))
    else:
        collate = None

    
    #print('Visualized volume path:', sample['vol_path'])

    train_loader = DataLoader(train_set, batch_size=config.batch_size,
                              shuffle=True, num_workers=config.loader_num_workers, 
                              collate_fn=spconv_collate_fn) 
    
    val_loader = DataLoader(val_set, batch_size=config.batch_size,
                            shuffle=False, num_workers=config.loader_num_workers, 
                            collate_fn=spconv_collate_fn) 

    #######################################################################################
    # Model, criterion and optimizer
    print('==> Constructing model ..')

    #coordinate_adjuster = CoordinateAdjuster(dataset.get_input_size(), config.coordinate_adjuster_scale_factor)
    metrics_func = None #metr.calc_errors_from_regr_kps
    # Load the model
    model = VoxelNeXtMini3(input_channels=1, num_keypoints=6, k=1)
    model.set_train_mode(train_mode='regression')
    model.train()
    model.to(config.device)
    
    #Remove this later!!

    # Some prints
    sample = train_set[0]
    print('Device:', config.device)
    print('Train Data Size:', len(train_set))
    print('Valid Data Size:', len(val_set))
    #print('Volume shape:', sample['input'].C.shape)

    # Visualize
    #visualize_in_napari(sample["metrics_dict"]["volume"].detach().cpu().numpy()*255, keypoints=sample["metrics_dict"]["keypoints_vol"])
    #visualize_pcheatmap_tensor(sample["metrics_dict"]["coordinates"], sample["target"], keypoints = sample["metrics_dict"]["keypoints"])
    
    # Train the network...
    optimizer = optim.Adam(params=model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    #criterion = pc_util.pcheatmap_loss
    criterion = torch.nn.SmoothL1Loss(beta=0.08) # FocalMSELoss(gamma=10) # #VoxelNeXtLoss(gamma=10, weights=(1, 1))
    #print('Sample Loss:', criterion(sample['target'], torch.zeros(sample['target'].shape).cuda()))
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, [100], gamma=0.2)
    trainer = Trainer(config, model, optimizer, criterion, config.size_mm, metrics_func=metrics_func, scheduler=scheduler, wandb_run=run)
    trainer.train(train_loader, train_set, val_loader, val_set, 'VoxelNeXtMini')

    
    