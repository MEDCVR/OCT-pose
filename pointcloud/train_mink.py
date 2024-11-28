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
from util import *
from keypoints.keypoint_calculations import calc_targets_np
from utils.augmentation import RandomFlip, RandomShift, RandomIntensity, RandomContrast, RandomOcclusion
from utils.util import ensure_keypoints_within_OCT_vol
from mixup import Mixup
#from v2v_pose_net.src.coordinate_adjuster import CoordinateAdjuster
#from utils.vis_util import visualize_tensor_volume_with_bounding_boxes
from datasets.real_dataset import RealDataset
from datasets.stl_keypoints_dataset_v3 import STLKeypointsDatasetMinimal
#from Swin3D.models import Swin3DUNet
import pcloud_util as pc_util
from pointcloud.new_models.minkowski import MinkowskiFCNN 

######################################################################################

def transform_Swin(volume, keypoints, volume_path, config, augmentations):
    """Data Transform for Swin3DUNet"""

    old_vol_shape = volume.shape
    # If some keypoints are outside of FoV of OCT vol, translate them into vol
    keypoints = ensure_keypoints_within_OCT_vol(keypoints, volume.shape, stepsize=1)

    if augmentations is not None:
        for augmentation in augmentations:
            volume, keypoints = augmentation(volume, keypoints)

def transform_minkFCNN(volume, keypoints, volume_path, config, augmentations):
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
    keypoints *= np.divide(vol_shape_ds, old_vol_shape)[None, :]

    sp, coords_sp = pc_util.voxel_to_minkowksi(volume)

    vox2mm_ratio = np.divide(config.size_mm, vol_shape_ds)
    keypoints_mm = keypoints * vox2mm_ratio[None, :]


    return {
        "sp" : sp,
        "coords_sp": coords_sp,
        "target": torch.tensor(keypoints, dtype=torch.float32).cuda(),
        "metrics_dict": {
            "vox2mm_ratio": vox2mm_ratio,
            "keypoints_mm": keypoints_mm
        }
    }

# Configurations
@dataclass(frozen=True)
class Config(BaseConfig):
    pass

if __name__ == '__main__':
    config = Config()
    print(asdict(config))

    # Uncomment below if you would like to use wandb (I don't know how to set this up)
    '''
    run = wandb.init(
        project="Pose Estimation using OCT ICRA 2025",
        name=f"{'Keypoints Synthetic' if config.keypoints else 'Regression Synthetic'} {config.date_time}",
        config=asdict(config),
        tags=["synthetic-dataset", "V2V Pose Net"],
        mode="online" if config.logging_enabled else "disabled",
    )
    '''

    #######################################################################################
    # Data, transform, dataset and loader

    # Data
    print('==> Preparing data ..')

    #if not os.path.exists(config.checkpoint_dir):
    #    os.makedirs(config.checkpoint_dir)



    # Dataset and loader
    print(f'==> Preparing dataloaders with {config.loader_num_workers} workers ..')

    print(f"==> Creating Real Dataset. Data Root: {config.data_root}")

    dataset = RealDataset(config.data_root, config.label_root, return_boxes=return_boxes)
    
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
    

    train_set.dataset.transform = partial(transform_minkFCNN, config=config, 
                                          augmentations=augmentations)
    val_set.dataset.transform = partial(transform_minkFCNN, config=config, 
                                          augmentations=None)
    

    if config.mixup:
        mixup = Mixup(config.mixup_alpha)
        collate = lambda batch: mixup(*default_collate(batch))
    else:
        collate = None

    
    #print('Visualized volume path:', sample['vol_path'])

    train_loader = DataLoader(train_set, batch_size=config.batch_size,
                              shuffle=True, num_workers=config.loader_num_workers, 
                              collate_fn=None) 
    
    val_loader = DataLoader(val_set, batch_size=config.batch_size,
                            shuffle=False, num_workers=config.loader_num_workers, 
                            collate_fn=None) 

    #######################################################################################
    # Model, criterion and optimizer
    print('==> Constructing model ..')

    #coordinate_adjuster = CoordinateAdjuster(dataset.get_input_size(), config.coordinate_adjuster_scale_factor)

    # Load the model
    model = MinkowskiFCNN(in_channel=1, out_channel=6)
    model.train()
    model.to(config.device)
    
    #Remove this later!!

    # Some prints
    sample = train_set[0]
    print('Device:', config.device)
    print('Train Data Size:', len(train_set))
    print('Valid Data Size:', len(val_set))
    print('Volume shape:', sample['input'].shape)
    

    # Train the network...
    optimizer = optim.Adam(params=model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    #criterion = pc_util.pcheatmap_loss
    criterion = torch.nn.MSELoss()
    print('Sample Loss:', criterion(sample['target'], torch.zeros(sample['target'].shape).cuda()))
    scheduler = None #torch.optim.lr_scheduler.MultiStepLR(optimizer, [30, 70], gamma=0.3)
    trainer = Trainer(config, model, optimizer, criterion, config.size_mm, metrics_func=metrics_func, scheduler=scheduler, wandb_run=None)
    trainer.train(train_loader, train_set, val_loader, val_set, savename)
    