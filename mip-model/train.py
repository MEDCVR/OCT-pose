import os
from dataclasses import dataclass, asdict
from functools import partial

import torch
import torch.nn as nn
import torch.optim as optim
import wandb
from torch.utils.data import DataLoader
from torch.utils.data import default_collate
from tqdm import tqdm

from config import BaseConfig
from datasets.real_dataset_mip import RealDatasetMIP
from datasets.stl_keypoints_dataset_v3 import STLKeypointsDatasetV3
from datasets.util import uniform_split
from lib.data_transforms import transform_keypoints, transform_regression
from lib.metrics import MetricsCalcKeypoints, MetricsCalcRegression, ResultsCollector, write_results_csv
from lib.mixup import Mixup
from lib.solver import train_epoch, val_epoch, test_epoch
from utils.augmentation import RandomFlip, RandomShift, RandomIntensity, RandomContrast, RandomOcclusion
from keypoints.keypoint_calculations import calc_targets_np


#######################################################################################
# Configurations
@dataclass(frozen=True)
class Config(BaseConfig):
    pass


if __name__ == '__main__':
    config = Config()
    print(asdict(config))

    run = wandb.init(
        project="pose",
        name="EffNet-MIP",
        config=asdict(config),
        tags=["EfficientNet", "Real", "pretrained" if config.is_model_pretrained else "not pretrained"],
        mode="online" if config.logging_enabled else "disabled",
    )

    #######################################################################################
    # Data, transform, dataset and loader

    # Data
    print('==> Preparing data ..')

    if not os.path.exists(config.checkpoint_dir):
        os.makedirs(config.checkpoint_dir)

    # Dataset and loader
    print(f'==> Preparing dataloaders with {config.loader_num_workers} workers ..')

    if config.is_data_real:
        print(f"==> Creating Real Dataset. Data Root: {config.data_root}")
        dataset = RealDatasetMIP(config.data_root, config.black_threshold, config.white_threshold)
        print("Dataset", len(dataset))
    else:
        print(f"==> Creating Synthetic Dataset STLs V3. Data Root: {config.data_root}")
        dataset = RealDatasetMIP(config.data_root)

    train_set, val_set = uniform_split(dataset, config.val_split, {})
    print(f"Train set size: {len(train_set)}, Val set size: {len(val_set)}")
    print(f"Train set indices: {train_set.indices}")
    print(f"Val set indices: {val_set.indices}")
    
    
    print(len(dataset)) # 16    
    volume, keypoints = train_set[15]
    print(volume.shape) # (224, 224, 3)
    
    position, orientation, theta1, theta2 = calc_targets_np(keypoints)
    
    print(position, orientation, theta1, theta2)
    
    
    RealDatasetMIP.visualize_mip_views(mip_stack=volume, save_path='mip_combined_resized.png')
    print(volume.shape, keypoints.shape) # (224, 224, 3) (6, 3)
    print(keypoints, type(keypoints))