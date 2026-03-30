"""
Main training script for pose estimation models.
Configures and launches the training loop based on settings in config.py.
"""
import os
import torch
import torch.optim as optim
import numpy as np
import wandb
from dataclasses import asdict
from torch.utils.data import DataLoader
from functools import partial

# Configuration
from config import main_cfg
from config_utils import ModelZoo, ModelType
from train_utils.training_cfgs import training_cfg_list

# Data & Utils
from datasets.real_dataset import RealDataset
from utils.napari_visualization import visualize_in_napari
from utils.visualize_mip import visualize_multi_mip_views, visualize_mip_views
import lib.metrics as metr

def config_to_dict(config):
    """Convert config to a dictionary that wandb can handle"""
    config_dict = {}
    for field in dir(config):
        if field.startswith('_') or callable(getattr(config, field)):
            continue
        value = getattr(config, field)
        if isinstance(value, np.ndarray):
            config_dict[field] = value.tolist()
        elif isinstance(value, torch.device):
            config_dict[field] = str(value)
        elif field == 'dtype':
            config_dict[field] = str(value)
        elif field == 'model':
            config_dict[field] = value.name
        else:
            config_dict[field] = value
    return config_dict

def train():
    """Main training function."""
    config = main_cfg
    print(f"Configuration:\n{asdict(config)}")
    
    # 1. Reproducibility
    torch.manual_seed(0)
    os.environ['CUDA_LAUNCH_BLOCKING'] = "1"
    os.environ['TORCH_USE_CUDA_DSA'] = "1"

    # 2. Config & Model Setup
    print('==> Preparing training configuration ..')
    model_cfg = training_cfg_list[config.model.value]
    
    # Update kwargs for MIP models based on config
    if config.model in [ModelZoo.MultiViewMIP, ModelZoo.MIP]:
        model_cfg['kwargs']['num_views'] = config.num_views
        model_cfg['kwargs']['k_select'] = config.k_select
        
        # Configure output channels and loss based on regression type
        model_cfg['kwargs']['out_channels'] = 8 if config.mip_regression else config.num_keypoints * 3
        
        # Select loss function
        from models.loss_funcs import loss_keypoints, GripperPoseLoss
        loss_map = {
            0: loss_keypoints,
            1: GripperPoseLoss(),
            2: torch.nn.MSELoss(),
        }
        loss_fn = loss_map.get(config.mip_loss_fn, loss_keypoints)
        print(f"Using MIP loss function: {loss_fn}")
        model_cfg['kwargs']['mip_loss_fn'] = loss_fn
        
        # Select metrics function
        model_cfg['metrics_func'] = metr.calc_errors_from_regr_mip if config.mip_regression else metr.calc_errors_from_regr_kps

    # Extract components
    transform_func = model_cfg['transform_func']
    metrics_func = model_cfg['metrics_func']
    collate_func = model_cfg['collate_func']
    model_name = model_cfg['savename']
    model_type = model_cfg['model_type']

    # 3. WandB Initialization
    run = None
    if config.wandb:
        run = wandb.init(
            project=config.project_name,
            name=f"{model_name} -- {config.date_time}",
            config=config_to_dict(config),
            tags=config.wandb_tags,
            mode="online",
        )
        # Log model-specific config
        for key, value in model_cfg.items():
            if key not in ['model', 'transform_func', 'metrics_func', 'collate_func', 'criterion', 'trainer']:
                wandb.config.update({f"model_{key}": str(value)})

    # 4. Data Preparation
    print(f'==> Preparing dataloaders with {config.loader_num_workers} workers ..')
    print(f"Data Root: {config.train_root}")
    
    train_set = RealDataset(config.train_root, config, return_boxes=config.estimate_euler_angles)
    val_set = RealDataset(config.val_root, config, return_boxes=config.estimate_euler_angles)
    
    print(f"Train set size: {len(train_set)}, Val set size: {len(val_set)}")

    # Apply transforms
    train_set.transform = partial(transform_func, config=config, augmentations=None)
    val_set.transform = partial(transform_func, config=config, augmentations=None)

    # 5. Visualization (Sanity Check)
    if config.visualize and len(train_set) > 0:
        sample = train_set[2]
        print(f'Visualizing sample: {sample.get("vol_path", "unknown")}')
        
        if model_type == ModelType.Dense:
            volume = sample['input'].detach().cpu().numpy().squeeze()
            scale_factor = np.multiply(np.array([15.876, 9.375, 13.481]), 
                                     np.divide(np.array([1096, 1152, 1936]), (28, 64, 64)))
            visualize_in_napari(volume_data=volume, 
                              keypoints=sample['metrics_dict']['keypoints'], 
                              scale_factors=scale_factor)
                              
        elif model_type == ModelType.Sparse:
            volume = sample['metrics_dict']['vol_dense']
            keypoints = sample['metrics_dict']['keypoints_vol']
            scale_factor = np.multiply(np.array([15.876 * 39, 13.481, 9.375]), volume.shape)
            visualize_in_napari(volume_data=volume*255, 
                              keypoints=keypoints, 
                              scale_factors=scale_factor)
                              
        elif model_name in ["MIP", "MultiViewMIP"]:
            image_stack = sample['input']
            if model_name == "MIP":
                visualize_mip_views(image_stack)
            else:
                visualize_multi_mip_views(image_stack)

    # 6. Dataloaders
    train_loader = DataLoader(
        train_set, 
        batch_size=config.batch_size,
        shuffle=True, 
        num_workers=config.loader_num_workers, 
        collate_fn=collate_func, 
        drop_last=True
    )
    
    val_batch_size = 1 if config.val_single_batch else config.batch_size
    val_loader = DataLoader(
        val_set, 
        batch_size=val_batch_size,
        shuffle=False, 
        num_workers=config.loader_num_workers, 
        collate_fn=collate_func
    )

    # 7. Model Construction
    print(f'================ Training {model_name} =================')
    print('==> Constructing model ..')
    
    model = model_cfg['model'](**model_cfg['kwargs'])
    assert model is not None, "Failed to initialize model"
    
    model.train()
    model.to(config.device)
    print(f"Device: {config.device}")

    # 8. Optimization Setup
    optimizer = optim.Adam(
        params=model.parameters(), 
        lr=config.learning_rate, 
        weight_decay=config.weight_decay
    )
    
    criterion = model_cfg['criterion']
    
    # Schedulers
    scheduler = None
    if config.use_scheduler:
        scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer, 
            config.scheduler_milstones, 
            gamma=config.scheduler_gamma
        )
    
    # Overwrite optimizer/scheduler for MIP models if specific scheduling is requested
    if config.use_mip_scheduler and config.model in [ModelZoo.MIP, ModelZoo.MultiViewMIP]:
        print('Using OneCycleLR scheduler for MIP')
        optimizer = torch.optim.AdamW(
            model.parameters(), 
            lr=config.learning_rate, 
            weight_decay=config.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=3e-4,
            steps_per_epoch=len(train_loader),
            epochs=config.epochs_num,
            pct_start=0.1
        )

    # 9. Start Training
    TrainerClass = model_cfg['trainer']
    trainer = TrainerClass(
        config, model, optimizer, criterion, 
        metrics_func=metrics_func, 
        scheduler=scheduler, 
        wandb_run=run
    )
    
    trainer.train(train_loader, train_set, val_loader, val_set, model_cfg['savename'])

if __name__ == '__main__':
    train()
