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
from utils.util import pad_volume_until_divisible_by, rescale_keypoints, flip_keypoints
from mixup import Mixup
#from v2v_pose_net.src.coordinate_adjuster import CoordinateAdjuster
#from utils.vis_util import visualize_tensor_volume_with_bounding_boxes
from datasets.real_dataset import PointCloudDataset, RealDataset
from datasets.stl_keypoints_dataset_v2 import STLKeypointsDataset
from pointcloud.new_models.pointnet2_sem_seg_msg import get_model as PointNet2Seg
from pointcloud.new_models.pointnet2_cls_msg import get_model as PointNet2Class
import pointcloud.new_models.MedicalNetModified as MedNetMod
import pointcloud.new_models.MedicalNet as MedNet
import lib.metrics as metric_funcs
import utils.vis_util as vis 
import lib.data_transforms as trans
from lib.metrics import calc_error_from_heatmap





######################################################################################
# Configurations
@dataclass(frozen=True)
class Config(BaseConfig):
    pass


if __name__ == '__main__':
    config = Config()
    print(asdict(config))

    # Uncomment below if you would like to use wandb (I don't know how to set this up)

    run = wandb.init(
        project="pose",
        name=f"{'MedNet101_Mod' if config.keypoints else 'V2V Heatmap'} {config.date_time}",
        config=asdict(config),
        tags=["V2V Pose Net", "pretrained" if config.is_model_pretrained else "not pretrained"],
        mode="online" if config.logging_enabled else "disabled",
    )

    #######################################################################################
    # Data, transform, dataset and loader

    # Data
    print('==> Preparing data ..')

    #if not os.path.exists(config.checkpoint_dir):
    #    os.makedirs(config.checkpoint_dir)


    # Dataset and loader
    print(f'==> Preparing dataloaders with {config.loader_num_workers} workers ..')

    
    print(f"==> Creating Real Dataset. Data Root: {config.data_root}")
    dataset = RealDataset(config.data_root, config.label_root)
    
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
    

    train_set.dataset.transform = partial(trans.transform_MedNet_modified,
                                          config=config, augmentations=augmentations, cube=True)
    val_set.dataset.transform = partial(trans.transform_MedNet_modified,
                                        config=config, augmentations=augmentations, cube=True)
    

    if config.mixup:
        mixup = Mixup(config.mixup_alpha)
        collate = lambda batch: mixup(*default_collate(batch))
    else:
        collate = None


    # Visualize an example as sanity check
    sample = train_set[6]
    #vis.visualize_point_cloud_tensor(sample['input'], None)
    #vis.visualize_pcheatmap_tensor(sample['input'], sample['target'], sample['keypoints'], keypoint_num=3)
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

    # Load the model
    model = MedNetMod.resnet101(shortcut_type='B', sample_input_D=56, sample_input_H=56, sample_input_W=56, num_seg_classes=6).to(config.device)
    saved_model_path = "/home/polnirma/pose-estimation/MedicalNet_pytorch_files2/pretrain/resnet_101.pth" #'E:\\pose-estimation\\MedicalNet_pytorch_files2\\pretrain\\resnet_101.pth'
    load_backbone_weights(model, saved_model_path)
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
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, [20, 50, 100], gamma=0.5)
    trainer = Trainer(config, model, optimizer, criterion, config.size_mm, metrics_func=calc_error_from_heatmap, scheduler=scheduler, wandb_run=run)
    trainer.train(train_loader, train_set, val_loader, val_set, 'Medical Net Mod Cubic Pretrained')
    