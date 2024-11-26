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
from utils.util import pad_volume_until_divisible_by, rescale_keypoints, flip_keypoints
from mixup import Mixup
#from v2v_pose_net.src.coordinate_adjuster import CoordinateAdjuster
#from utils.vis_util import visualize_tensor_volume_with_bounding_boxes
from datasets.real_dataset import RealDataset
from datasets.stl_keypoints_dataset_v3 import STLKeypointsDatasetMinimal
from config import ModelZoo, RegressOutput
import lib.metrics as metric_funcs
import utils.vis_util as vis 
import lib.data_transforms as trans
from new_models.loss_funcs import FocalMSELoss, WeightedMSELoss
from utils.napari_visualization_test import visualize_in_napari
import lib.data_transforms as trans
import lib.metrics as metrics
from pointcloud.new_models.Attention_UNet3D.attention_unet_3d import UNet3D
import pointcloud.new_models.mednextv1.create_mednext_v1 as create_mednext
from pointcloud.new_models.pointnet2_sem_seg_msg import get_model as PointNet2Seg
from pointcloud.new_models.pointnet2_cls_msg import get_model as PointNet2Class
import pointcloud.new_models.MedicalNetReg as MedNetReg
from gessert.models.resnext import ResNeXt3D
from gessert.config.resnext_config import ResNeXtConfig


######################################################################################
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

    ####### ----- Load approprate model, transform function and metrics function ---- ####
    return_boxes = False
    if config.train_model == ModelZoo.AttentionUNet:
        transform_func = trans.transform_MedNeXt
        metrics_func = metrics.calc_error_from_heatmap
        model = UNet3D(in_channels=1, out_channels=6).to(config.device)
        savename = "AttentionUNet"
    elif config.train_model == ModelZoo.MedNeXt:
        transform_func = trans.transform_MedNeXt_big
        metrics_func = metrics.calc_error_from_heatmap
        model = create_mednext.create_mednext_v1(num_input_channels=1, num_classes=6, model_id='S').to(config.device)
        savename = "MedNeXt"
    elif config.train_model == ModelZoo.PointNetReg:
        transform_func = trans.transform_PointNet_regression
        if config.regress_output == RegressOutput.Keypoints:
            metrics_func = metrics.calc_errors_from_regr_kps
            model = PointNet2Class(num_class=6*3,normal_channel=False).to(config.device)
            savename = "PointNetRegKps" 
        elif config.regress_output == RegressOutput.PoseEuler:
            metrics_func = None
            model = PointNet2Class(num_class=8,normal_channel=False).to(config.device)
            savename = "PointNetRegEuler" 
        else:
            metrics_func = None
            model = None
    elif config.train_model == ModelZoo.PointNetHeatmap:
        transform_func = trans.transform_PointNet_heatmaps
        metrics_func = None #metrics.calc_error_from_pcheatmap_kps
        model = PointNet2Seg(num_classes=6).to(config.device)
        savename = "PointNetHeatmap" 
    elif config.train_model == ModelZoo.MedNetReg:
        if config.regress_output == RegressOutput.Keypoints:
            num_classes = 3 * 6
            savename = 'MedNetReg-KP'
        elif config.regress_output == RegressOutput.PoseEuler:
            num_classes = 8
            savename = 'MedNetReg-Euler'
        elif config.regress_output == RegressOutput.Pose6D:
            num_classes = 15
            savename = 'MedNetReg-6DRot'
        model = MedNetReg.resnet10(num_classes=num_classes)
        transform_func = trans.transform_MedNet_6Dangle_reg2
        metrics_func = metric_funcs.calc_error_from_regr_6D
        return_boxes = True
    elif config.train_model == ModelZoo.ResNeXt3D:
        if config.regress_output == RegressOutput.Keypoints:
            num_classes = 3 * 6
            savename = 'ResNext3D-KP'
        elif config.regress_output == RegressOutput.PoseEuler:
            num_classes = 8
            savename = 'ResNext3D-Euler'
        elif config.regress_output == RegressOutput.Pose6D:
            num_classes = 15
            savename = 'ResNext3D-6DRot'
            transform_func = trans.transform_MedNet_6Dangle_reg2
            metrics_func = metric_funcs.calc_error_from_regr_6D
        model = ResNeXt3D(1, num_classes, ResNeXtConfig())
        return_boxes = True
    else:
        model = None
        transform_func = None
        metrics_func = None

    if config.logging_enabled == False:
        metrics_func = None



    # Dataset and loader
    print(f'==> Preparing dataloaders with {config.loader_num_workers} workers ..')

    print(f"==> Creating Real Dataset. Data Root: {config.data_root}")
    if config.synthetic:
        dataset = STLKeypointsDatasetMinimal(config.data_root)
    else:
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
    
    assert(transform_func is not None, "No transform found, please adjust model choice!")

    train_set.dataset.transform = partial(transform_func, config=config, 
                                          augmentations=augmentations)
    val_set.dataset.transform = partial(transform_func, config=config, 
                                          augmentations=None)
    

    if config.mixup:
        mixup = Mixup(config.mixup_alpha)
        collate = lambda batch: mixup(*default_collate(batch))
    else:
        collate = None


    # Visualize an example as sanity check
    sample = train_set[2]
    if config.vis_model:
        if config.train_model == ModelZoo.PointNetReg:
            vis.visualize_point_cloud_tensor(sample['input'], None)
        elif config.train_model == ModelZoo.PointNetHeatmap:
            vis.visualize_pcheatmap_tensor(sample['input'], sample['target'], sample['keypoints'], keypoint_num=3)
        elif  config.train_model == ModelZoo.AttentionUNet or config.train_model == ModelZoo.MedNeXt:
            volume = sample['input'].detach().cpu().numpy().squeeze()
            scale_factor = np.multiply(np.array([15.876, 13.481, 9.375]), np.divide(np.array([1096, 1152, 1936]), (28, 64, 64)))
            vis.visualize_volume(volume, heatmaps=sample['target'].detach().cpu().numpy())
            visualize_in_napari(volume_data=volume, keypoints=sample['metrics_dict']['keypoints'], 
                                scale_factors=scale_factor) #, black_threshold=0, white_threshold=255)
        elif config.train_model == ModelZoo.MedNetReg:
            volume = sample['input'].detach().cpu().numpy().squeeze()
            scale_factor = np.multiply(np.array([15.876, 13.481, 9.375]), np.divide(np.array([1096, 1152, 1936]), volume.shape))
            orien_kps = sample["metrics_dict"]["orientation_kps"]
            for i in range(3):
                orien_kps[i*3+1, :] = (orien_kps[i*3+1, :] - orien_kps[i*3, :])*10 + orien_kps[i*3, :]
                orien_kps[i*3+2, :] = (orien_kps[i*3+2, :] - orien_kps[i*3, :])*10 + orien_kps[i*3, :]
            #vis.visualize_volume(volume, keypoints=orien_kps)
            visualize_in_napari(volume_data= volume *255, keypoints=sample['metrics_dict']['orientation_kps'], scale_factors=scale_factor)
    
    print('Visualized volume path:', sample['vol_path'])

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
    assert model is not None, "No Model Selected"
    model.train()
    model.to(config.device)
    
    #Remove this later!!

    # Some prints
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
    