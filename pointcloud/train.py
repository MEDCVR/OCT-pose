import makepath
import os
import sys
import time
#sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dataclasses import dataclass, asdict
from functools import partial

import numpy as np
import torch
import torch.optim as optim
#import wandb
from torch.utils.data import DataLoader
from torch.utils.data import default_collate

#from models import build_network, model_fn_decorator
from trainer import Trainer
import config
from config import BaseConfig
#from real_dataset import PointCloudDataset
from util import uniform_split
from keypoints.keypoint_calculations import calc_targets_np
#from utils.augmentation import RandomFlip, RandomShift, RandomIntensity, RandomContrast, RandomOcclusion
from utils.preprocessing import synthetic_to_real, flip_volume_and_keypoints
from utils.util import pad_volume_until_divisible_by, rescale_keypoints, flip_keypoints
import pcloud_util as pc_util
from mixup import Mixup
#from v2v_pose_net.src.coordinate_adjuster import CoordinateAdjuster
#from utils.vis_util import visualize_tensor_volume_with_bounding_boxes
from datasets.real_dataset import PointCloudDataset, RealDataset
from datasets.stl_keypoints_dataset_v2 import STLKeypointsDataset
from datasets.util import farthest_point_sample, pc_normalize
from pointcloud.new_models.pointnet2_sem_seg_msg import get_model as PointNet2Seg
from pointcloud.new_models.pointnet2_cls_msg import get_model as get_pointnet2_model
from pointcloud.new_models.MedicalNetModified import resnet101
import lib.metrics as metric_funcs
import utils.vis_util as vis 
from v2v_pose_net.src.v2v_util import generate_heatmap_onehot

def transform_regression(volume, keypoints, volume_path, config):
    volume_old_shape = volume.shape
    volume = synthetic_to_real(
        volume, config.remove_bright_voxels, config.signal_loss_depthwise, config.gaussian_noise, config.speckle_noise,
        config.rescale_to_oct, rescale_target_resolution=config.rescale_target_resolution,
        cache_path=os.path.join(config.cache_dir, volume_path) if config.cache_dir else None)
    if config.slices28:
        volume = volume[::int(volume.shape[0] / 28), ::2, ::2]
        volume = volume[:28, :, :]
        # volume = zoom(volume, [28 / volume.shape[0], 1.0, 1.0], order=5)  # resize first dimension to 28 slices
    keypoints = rescale_keypoints(keypoints, np.array((0, 0, 0)), volume_old_shape, volume.shape)

    if config.random_flip:
        volume, keypoints = flip_volume_and_keypoints(volume, keypoints)

    # V2V Network requires the input volume size to be divisible by 8
    volume = pad_volume_until_divisible_by(volume, 8)
    volume = volume[np.newaxis, :]

    position, orientation, theta1, theta2 = calc_targets_np(keypoints)

    target = np.zeros(8, dtype=np.float64)
    target[:3] = position
    target[3:6] = orientation
    target[6] = theta1
    target[7] = theta2

    return torch.from_numpy(volume), torch.from_numpy(target), {
        "keypoints": keypoints,
        "position": position,
        "orientation": orientation,
        "theta1": theta1,
        "theta2": theta2,
    }

def transform_vox_real(volume, keypoints, volume_path, config, augmentations=None):
    ''' Transforms real data for use for voxel-based models such as MedNet3D or even 
        v2v pose net. 
    '''
    old_vol_shape = volume.shape
    volume = volume[:, ::11, ::18] #output (28, 105, 102)
    volume = np.pad(volume, pad_width=((2, 2), (0, 0), (2, 2)))
    volume = volume[:, :-1, :]
    new_vol_shape = volume.shape
    volume = np.expand_dims(volume, axis=0) # Add channel dim

    # Output from mednet is [6, 8, 28, 26]
    # Transform keypoints
    ratio = np.divide(new_vol_shape, old_vol_shape)
    keypoints_out = keypoints * ratio[None, :]

    heatmap = pc_util.generate_3d_heatmap(keypoints_out, new_vol_shape, sigma=1.5)
    
    #ratio2 = np.divide(new_vol_shape, old_vol_shape)
    #keypoints_vis = keypoints * ratio2[None, :]
    #heatmap_vis = pc_util.generate_3d_heatmap(keypoints_vis, new_vol_shape, sigma=1.25)
    #keypoints_est = np.zeros(keypoints.shape)
    #for i in range(keypoints.shape[0]):
    #    keypoints_est[i, :] = pc_util.heatmap_to_keypoints(heatmap[i, :, :, :], 1, sigma=0.75)


    return {
        'input' : torch.tensor(volume.copy(), dtype=torch.float32).to(config.device),
        'target' : torch.tensor(heatmap, dtype=torch.float32).to(config.device),
        'keypoints' : keypoints,
        #'heatmap vis' : heatmap_vis
    }

def transform_vox_kitti(volume, boxes, config, augmentations=None):
    """Data transform for voxel-based detectors amoung the kitti models"""
    volume_old_shape = volume.shape

    if config.slices28:
        volume = volume[::int(volume.shape[0] / 28), ::2, ::2]
        volume = volume[:28, :, :]
        # volume = zoom(volume, [28 / volume.shape[0], 1.0, 1.0], order=5)  # resize first dimension to 28 slices
        boxes = pc_util.transform_bounding_boxes(boxes, volume_old_shape, volume.shape)

    # V2V Network requires the input volume size to be divisible by 8
    volume = pad_volume_until_divisible_by(volume, 8)
    volume = volume[np.newaxis, :]

    return {
        "voxels" : torch.tensor(volume, dtype=config.dtype).to(config.device),
        "target" : torch.tensor(boxes, dtype=config.dtype).to(config.device),
        "voxel_num_points": volume.size
    }

def transform_pcloud(volume, boxes, config, data_config, augmentations=None):
    """Data transformation for the point cloud format. This function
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

def transform_pointNet(volume, keypoints, config, augmentations=None):
    ''' Transformation for PointNet based models'''

    point_set = volume[:, :3]
    npoints = 13000
    point_set = farthest_point_sample(point_set, npoints)
    point_set[:, 0:3] = normalize_pcloud(point_set[:, 0:3], config.size_voxels)
    point_set = np.transpose(point_set, (1, 0))

    # Normalize the keypoints based on workspace size
    keypoints = keypoints / config.size_voxels[None, :]

    keypoints = keypoints.flatten()

    return {'points' : torch.tensor(point_set, dtype=config.dtype).to(config.device),
            'target' : torch.tensor(keypoints, dtype=config.dtype).to(config.device)}

def transform_PointNet_regression(volume, keypoints, volume_path, config, augmentations=None):
    
    vol_shape_orig = np.array(volume.shape)
    volume = volume[:, ::5, ::5]
    vol_shape_ds = np.array(volume.shape)
    point_set = pc_util.convert_volume_to_pcloud(volume, 0.6)
    npoints = 13000
    point_set = farthest_point_sample(point_set, npoints)
    point_set = point_set / vol_shape_ds[None, :]
    point_set = np.transpose(point_set, (1, 0))
    
    volume_old_shape = config.size_voxels

    #normalize keypoints
    #keypoints = rescale_keypoints(keypoints, np.array((0, 0, 0)), vol_shape_orig, np.array([1, 1, 1]))
    keypoints = keypoints.reshape((-1, 3))
    keypoints = keypoints / vol_shape_orig[None, :]
    keypoints = keypoints.flatten()

    '''
    position, orientation, theta1, theta2 = calc_targets_np(keypoints)
    # For target, normalize stuff
    target = np.zeros(8, dtype=np.float64)
    target[:3] = position / config.size_mm
    target[3:6] = orientation 
    target[6] = theta1 / 90
    target[7] = theta2 / 90
    '''

    return {'points' : torch.tensor(point_set, dtype=config.dtype).to(config.device),
            'target' : torch.tensor(keypoints.flatten(), dtype=config.dtype).to(config.device)}
'''
    return {
        "points" : torch.tensor(point_set, dtype=torch.float32),
        "target" : torch.tensor(target, dtype=torch.float32),
        "keypoints": keypoints,
        "position": position,
        "orientation": orientation,
        "theta1": theta1,
        "theta2": theta2,
    }
'''

def transform_PointNet_heatmaps(volume, keypoints, volume_path, config, augmentations=None):
    
    vol_shape_orig = np.array(volume.shape)
    volume = volume[:, ::5, ::5]
    vol_shape_ds = np.array(volume.shape)
    point_set = pc_util.convert_volume_to_pcloud(volume, 0.6)
    npoints = 13000
    point_set = farthest_point_sample(point_set, npoints)
    point_set = point_set / vol_shape_ds[None, :]
    
    
    volume_old_shape = config.size_voxels

    #normalize keypoints
    #keypoints = rescale_keypoints(keypoints, np.array((0, 0, 0)), vol_shape_orig, np.array([1, 1, 1]))
    keypoints = keypoints.reshape((-1, 3))
    keypoints = keypoints / vol_shape_orig[None, :]
    
    heatmap = pc_util.calc_pcheatmaps(point_set, keypoints, k=100, r=1/4, volume_path=volume_path)
    keypoints_est = pc_util.get_keypoints_from_pcheatmap(point_set, heatmap, num_keypoints=6, M=25, r=1/4)

    point_set = np.transpose(point_set, (1, 0))
    return {'points' : torch.tensor(point_set, dtype=config.dtype).to(config.device),
            'target' : torch.tensor(heatmap, dtype=config.dtype).to(config.device),
            'keypoints' : keypoints
            }
            


######################################################################################
# Configurations
@dataclass(frozen=True)
class Config(BaseConfig):
    pass


if __name__ == '__main__':
    config = Config()
    print(asdict(config))


    # Load data config for Kitti Detectors
    #data_config = DataConfig()

    #run = wandb.init(
    #    project="Pose Estimation using OCT ICRA 2025",
    #    name=f"{'Keypoints Synthetic' if config.keypoints else 'Regression Synthetic'} {config.date_time}",
    #    config=asdict(config),
    #    tags=["synthetic-dataset", "V2V Pose Net"],
    #    mode="online" if config.logging_enabled else "disabled",
    #)

    #######################################################################################
    # Data, transform, dataset and loader

    # Data
    print('==> Preparing data ..')

    if not os.path.exists(config.checkpoint_dir):
        os.makedirs(config.checkpoint_dir)


    # Set the SPCONV_DEBUG_SAVE_PATH environment variable
    #os.environ['SPCONV_DEBUG_SAVE_PATH'] = '/home/microlab/Erik/pose/pointcloud'
    #os.environ['CUDA_LAUNCH_BLOCKING'] = '1'

    # Dataset and loader
    print(f'==> Preparing dataloaders with {config.loader_num_workers} workers ..')

    
    print(f"==> Creating Real Dataset. Data Root: {config.data_root}")
    #dataset = RealDataset(config.data_root, config.label_root)
    dataset = RealDataset(config.data_root, config.label_root)

    train_set, val_set = uniform_split(dataset, config.val_split, {})
    # train_set, val_set = random_split(dataset, [1 - config.val_split, config.val_split])
    print(f"Train set size: {len(train_set)}, Val set size: {len(val_set)}")
    print(f"Train set indices: {train_set.indices}")
    print(f"Val set indices: {val_set.indices}")

    '''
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
    '''

    train_set.dataset.transform = partial(transform_vox_real,
                                          config=config, augmentations=None)
    val_set.dataset.transform = partial(transform_vox_real,
                                        config=config, augmentations=None)
    
    # Set grid size in dataset config
    #data_config.grid_size = np.array(train_set[0]['voxels'].squeeze().shape)

    if config.mixup:
        mixup = Mixup(config.mixup_alpha)
        collate = lambda batch: mixup(*default_collate(batch))
    else:
        collate = None


    # Visualize an example as sanity check
    sample = train_set[0]
    #vis.visualize_point_cloud_tensor(sample['points'], None)
    #vis.visualize_pcheatmap_tensor(sample['points'], sample['target'], sample['keypoints'], keypoint_num=3)
    vis.visualize_volume(sample['input'].detach().cpu().numpy().squeeze(), heatmaps=sample['target'].detach().cpu().numpy())

    train_loader = DataLoader(train_set, batch_size=config.batch_size,
                              shuffle=False, num_workers=config.loader_num_workers, 
                              collate_fn=None) #pc_util.collate_batch_torch)
    
    val_loader = DataLoader(val_set, batch_size=config.batch_size,
                            shuffle=False, num_workers=config.loader_num_workers, 
                            collate_fn=None) #pc_util.collate_batch_torch)

    #######################################################################################
    # Model, criterion and optimizer
    print('==> Constructing model ..')

    #coordinate_adjuster = CoordinateAdjuster(dataset.get_input_size(), config.coordinate_adjuster_scale_factor)

    # TODO: Load Kitti Models
    #model = build_network(model_cfg=pcdet_cfg.MODEL, num_class=len(pcdet_cfg.CLASS_NAMES), dataset=data_config)
    model = resnet101(sample_input_D=32, sample_input_H=104, sample_input_W=112, num_seg_classes=6).to(config.device)
    model.cuda()
    example = train_set[0]
    #visualize_tensor_volume_with_bounding_boxes(example['volume'], example['target'])

    # Some prints
    print('Device:', config.device)
    print('Train Data Size:', len(train_set))
    print('Valid Data Size:', len(val_set))
    print('Volume shape:', example['input'].shape)


    # Train the network...
    model.cuda()
    optimizer = optim.Adam(params=model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    #criterion = pc_util.pcheatmap_loss
    criterion = torch.nn.MSELoss()
    trainer = Trainer(config, model, optimizer, criterion, config.size_mm, metrics_func=None)
    trainer.train(train_loader, train_set, val_loader, val_set, 'Medical Net Mod Real')
    