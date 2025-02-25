from config_utils import ModelType, ModelZoo
import numpy as np
from datasets.real_dataset import RealDataset
from datasets.stl_keypoints_dataset_v3 import STLKeypointsDatasetMinimal
from train_utils.training_cfgs import training_cfg_list
from utils.util import uniform_split
from utils.augmentation import RandomFlip, RandomShift, RandomIntensity, RandomContrast, RandomOcclusion
from functools import partial
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from config import main_cfg as config
import wandb
from dataclasses import asdict
from utils.napari_visualization_test import visualize_in_napari
from train_utils.trainer import Trainer
from train_utils.trainer_voxelnext import Trainer as TrainerVoxelNeXt
from utils.visualize_mip import visualize_channels

if __name__ == '__main__':
    
    print(asdict(config))
    
    ######## Make training reproducible
    torch.manual_seed(0)

    # Data
    print('==> Preparing data ..')

    ####### ----- Load approprate model, transform function and metrics function ---- ####
    model_cfg = training_cfg_list[config.model.value]
    transform_func = model_cfg['transform_func']
    metrics_func = model_cfg['metrics_func']
    collate_func = model_cfg['collate_func']
    model = model_cfg['model'](**model_cfg['kwargs'])
    model_name = model_cfg['savename']
    model_type = model_cfg['model_type']

    ###### ------ wandb setup ------###
    if config.wandb:
        run = wandb.init(
            project=config.project_name,
            name=f"{model_name} -- {config.date_time}",
            config=asdict(config),
            tags=config.wandb_tags,
            mode="online",
        )
    else: 
        run = None


    #######################################################################################
    # Data, transform, dataset and loader
    print(f'==> Preparing dataloaders with {config.loader_num_workers} workers ..')

    print(f"==> Creating Real Dataset. Data Root: {config.data_root}")
    
    if config.is_data_real:
        dataset = RealDataset(config.data_root, config.label_root, return_boxes=config.estimate_euler_angles)
    else:
        dataset = STLKeypointsDatasetMinimal(config.data_root)
    
    train_set, val_set = uniform_split(dataset, config.val_split, {})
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
    


    # Visualize an example as sanity check
    sample = train_set[2]
    if config.visualize:
        import utils.vis_util as vis
        if model_type == ModelType.Dense:
            volume = sample['input'].detach().cpu().numpy().squeeze()
            scale_factor = np.multiply(np.array([15.876, 13.481, 9.375]), np.divide(np.array([1096, 1152, 1936]), (28, 64, 64)))
            visualize_in_napari(volume_data=volume, keypoints=sample['metrics_dict']['keypoints'], scale_factors=scale_factor)
        elif model_type == ModelType.Sparse:
            points = sample['metrics_dict']['coords'].detach().cpu().numpy()
            keypoints = sample['metrics_dict']['keypoints_vol']
            vis.visualize_point_cloud(points, keypoints)
        elif model_type == ModelType.MIP:
            path = sample[2]['volume_path']
            visualize_channels(path, num_channels_to_show=24)

        print('Visualized volume path:', sample['vol_path'])

    train_loader = DataLoader(train_set, batch_size=config.batch_size,
                              shuffle=True, num_workers=config.loader_num_workers, 
                              collate_fn=collate_func) 
    
    val_loader = DataLoader(val_set, batch_size=config.batch_size,
                            shuffle=False, num_workers=config.loader_num_workers, 
                            collate_fn=collate_func) 

    #######################################################################################
    # Model, criterion and optimizer
    print('================ Training ', model_name, '=================')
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
    if config.model == ModelZoo.SparseResNet:
        vol_shape = sample['input'].C.max(dim=0).values
    elif config.model == ModelZoo.AdaptedVoxelNeXt:
        vol_shape = sample['input'].spatial_shape 
    else:
        vol_shape = sample['input'].shape
    print('Volume shape:', vol_shape)
    

    # Train the network...
    optimizer = optim.Adam(params=model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    criterion = model_cfg['criterion']
    if not config.model == ModelZoo.AdaptedVoxelNeXt:
        print('Sample Loss:', criterion(sample['target'], torch.zeros(sample['target'].shape).cuda()))
    if config.use_scheduler:
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, config.scheduler_milstones, gamma=config.scheduler_gamma)
    else:
        scheduler = None
    
    trainer = model_cfg['trainer'](config, model, optimizer, criterion, metrics_func=metrics_func, scheduler=scheduler, wandb_run=run)
    trainer.train(train_loader, train_set, val_loader, val_set, model_cfg['savename'])