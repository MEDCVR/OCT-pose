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
from config import main_cfg
from config import voxelnext_cfg as voxelnext_config
import wandb
from dataclasses import asdict, replace
from utils.napari_visualization_test import visualize_in_napari
from train_utils.trainer import Trainer
from train_utils.trainer_voxelnext import Trainer as TrainerVoxelNeXt
from utils.visualize_mip import visualize_multi_mip_views, visualize_mip_views
import argparse
from config_utils import ModelZoo
import lib.metrics as metr # Ensure metr is imported
from models.loss_funcs import loss_keypoints, loss_pose_vector, GripperPoseLoss

def config_to_dict(config):
    """Convert config to a dictionary that wandb can handle"""
    config_dict = {}
    
    # Get all attributes from the config
    for field in dir(config):
        # Skip private attributes and methods
        if field.startswith('_') or callable(getattr(config, field)):
            continue
            
        value = getattr(config, field)
        
        # Handle special types
        if isinstance(value, np.ndarray):
            config_dict[field] = value.tolist()  # Convert numpy arrays to lists
        elif isinstance(value, torch.device):
            config_dict[field] = str(value)      # Convert torch devices to strings
        elif field == 'dtype':
            config_dict[field] = str(value)      # Convert dtype to string
        elif field == 'model':
            config_dict[field] = value.name      # Convert enum to string
        else:
            config_dict[field] = value
            
    return config_dict

def str2bool(v):
    if isinstance(v, bool):
        return v
    v = v.lower()
    if v in ("yes", "true", "t", "1"):
        return True
    if v in ("no", "false", "f", "0"):
        return False
    raise argparse.ArgumentTypeError("Boolean value expected")


if __name__ == '__main__':
    # Create a working copy of the configs
    config = main_cfg
    voxelnext_cfg = voxelnext_config
    
    print(asdict(config))
    
    ######## Make training reproducible
    torch.manual_seed(0)
    import os
    os.environ['CUDA_LAUNCH_BLOCKING'] = "1"
    os.environ['TORCH_USE_CUDA_DSA'] = "1"


    # Data
    print('==> Preparing data ..')
    
    # Option to select model from command line
    parser = argparse.ArgumentParser(description="Train model with optional ModelZoo override")
    parser.add_argument("--model", type=str, default=None,
                        help="Optional: ModelZoo model name (e.g., DenseResNet, ResNeXt3D, V2VPoseNet, MedNeXt, AdaptedVoxelNeXt)")
    parser.add_argument("--batch_size", type=int, default=None,
                        help="Optional: Override batch_size parameter (default is 4)")
    parser.add_argument("--sparse_threshold", type=float, default=None,
                        help="Optional: Override sparse_threshold parameter (default is 0.5)")
    parser.add_argument("--downsample_factor", type=str, default=None,
                        help="Optional: Override downsample_factor parameter as comma-separated values (e.g., '0,5,8')")
    parser.add_argument("--gaussian_radius", type=int, default=None,
                        help="Optional: Override gaussian_radius parameter for VoxelNeXt models (default is 20)")
    parser.add_argument("--num_views", type=int, default=None,
                        help="Optional: Override num_views parameter for Multi-View MIP models (default is 4)")
    parser.add_argument("--image_size", type=int, default=None,
                        help="Optional: Override image_size parameter for Multi-View MIP models (default is 128)")
    parser.add_argument("--k_select", type=int, default=None,
                        help="Optional: Override k_select parameter for Multi-View MIP models (default is 8)")
    parser.add_argument("--mip_loss_fn", type=int, default=None,
                        help="Optional: Override mip_loss_fn parameter for Multi-View MIP models (default is 0=loss_keypoints, 1=GripperPoseLoss)")
    parser.add_argument("--loader_num_workers", type=int, default=None,
                        help="Optional: Override loader_num_workers parameter for Multi-View MIP and MIP models (default is 0)")
    parser.add_argument(
        "--scale_coords",
        type=str2bool,
        nargs="?",
        const=True,
        default=None,
        help="Override scale_coords (default: True)"
    )
    
    parser.add_argument(
        "--val_single_batch",
        type=str2bool,
        nargs="?",
        const=True,
        default=None,
        help="Override val_single_batch (default: True)"
    )
    
    parser.add_argument(
        "--mip_regression",
        type=str2bool,
        nargs="?",
        const=True,
        default=None,
        help="Override mip_regression (default: False)"
    )
    
    args = parser.parse_args()

    if args.model:
        try:
            model_value = getattr(ModelZoo, args.model)
            config = replace(config, model=model_value)
            print(f"Overriding config.model to: {model_value.name}")
        except AttributeError:
            raise ValueError(f"Invalid model name: {args.model}. Must be one of {[m.name for m in ModelZoo]}.")

    # Handle sparse_threshold override
    if args.sparse_threshold is not None:  # Use is not None because 0.0 is a valid value
        config = replace(config, sparse_threshold=args.sparse_threshold)
        print(f"Overriding config.sparse_threshold to: {config.sparse_threshold}")

    if args.batch_size is not None:  # Use is not None because 0 is a valid value
        config = replace(config, batch_size=args.batch_size)
        print(f"Overriding config.batch_size to: {config.batch_size}")
    
    if args.scale_coords is not None:  # Use is not None because 0 is a valid value
        config = replace(config, scale_coords=args.scale_coords)
        print(f"Overriding config.scale_coords to: {config.scale_coords}")
    
    if args.val_single_batch is not None:  # Use is not None because 0 is a valid value
        config = replace(config, val_single_batch=args.val_single_batch)
        print(f"Overriding config.val_single_batch to: {config.val_single_batch}")

    if args.image_size is not None:  # Use is not None because 0 is a valid value
        config = replace(config, image_size=args.image_size)
        print(f"Overriding config.image_size to: {config.image_size}")
    
    if args.num_views is not None:  # Use is not None because 0 is a valid value
        config = replace(config, num_views=args.num_views)
        print(f"Overriding config.num_views to: {config.num_views}")
    
    if args.mip_regression is not None:  # Use is not None because 0 is a valid value
        config = replace(config, mip_regression=args.mip_regression)
        print(f"Overriding config.mip_regression to: {config.mip_regression}")
    
    if args.k_select is not None:  # Use is not None because 0 is a valid value
        config = replace(config, k_select=args.k_select)
        print(f"Overriding config.k_select to: {config.k_select}")
    
    if args.mip_loss_fn is not None:  # Use is not None because 0 is a valid value
        config = replace(config, mip_loss_fn=args.mip_loss_fn)
        print(f"Overriding config.mip_loss_fn to: {config.mip_loss_fn}")
        
    if args.loader_num_workers is not None:  # Use is not None because 0 is a valid value
        config = replace(config, loader_num_workers=args.loader_num_workers)
        print(f"Overriding config.mip_loss_fn to: {config.loader_num_workers}")
        
    # Handle downsample_factor override
    if args.downsample_factor:
        try:
            downsample_values = [int(x) for x in args.downsample_factor.split(',')]
            if len(downsample_values) != 3:
                raise ValueError(f"downsample_factor must be 3 integers, got {len(downsample_values)}")
            config = replace(config, downsample_factor=np.array(downsample_values))
            print(f"Overriding config.downsample_factor to: {config.downsample_factor}")
        except Exception as e:
            raise ValueError(f"Invalid downsample_factor: {args.downsample_factor}. Must be comma-separated integers. Error: {e}")

    # Handle gaussian_radius override for VoxelNeXt
    if args.gaussian_radius is not None:
        # Create a new config with the updated value
        voxelnext_cfg = replace(voxelnext_cfg, gaussian_radius=args.gaussian_radius)
        print(f"Overriding voxelnext_cfg.gaussian_radius to: {args.gaussian_radius}")
        
        # Add gaussian_radius to wandb tags - safely handle the case
        try:
            current_tags = list(config.wandb_tags) if hasattr(config, 'wandb_tags') and config.wandb_tags is not None else []
            radius_tag = f"radius_{args.gaussian_radius}"
            if radius_tag not in current_tags:
                current_tags.append(radius_tag)
            # Create new config with updated tags
            config = replace(config, wandb_tags=current_tags)
            print(f"Added tag '{radius_tag}' to wandb_tags")
        except Exception as e:
            print(f"Warning: Could not add wandb tag: {e}")
        
    ####### ----- Load approprate model, transform function and metrics function ---- ####
    model_cfg = training_cfg_list[config.model.value]
    
    # Update model kwargs AND metrics_func based on potentially overridden config values
    if config.model == ModelZoo.MultiViewMIP or config.model == ModelZoo.MIP:
        model_cfg['kwargs']['num_views'] = config.num_views
        model_cfg['kwargs']['k_select'] = config.k_select

        # Update out_channels based on mip_regression override
        model_cfg['kwargs']['out_channels'] = 8 if config.mip_regression else config.num_keypoints * 3
        
        _mip_loss_map = {
            0: loss_keypoints,
            1: GripperPoseLoss(),
            2: torch.nn.MSELoss(),
        }
        print("Select MIP loss function based on mip_loss_fn=", _mip_loss_map.get(config.mip_loss_fn, loss_keypoints))
        model_cfg['kwargs']['mip_loss_fn'] = _mip_loss_map.get(config.mip_loss_fn, loss_keypoints)
        print(f"Updated MIP loss function based on mip_loss_fn={config.mip_loss_fn}")
        
        # Update metrics_func based on mip_regression override
        model_cfg['metrics_func'] = metr.calc_errors_from_regr_mip if config.mip_regression else metr.calc_errors_from_regr_kps
        print(f"Updated MIP kwargs: in_channels={model_cfg['kwargs']['num_views']}, out_channels={model_cfg['kwargs']['out_channels']}")
        print(f"Updated MIP kwargs: k_select={model_cfg['kwargs']['k_select']}")

        print(f"Updated MIP metrics_func based on mip_regression={config.mip_regression}")


    transform_func = model_cfg['transform_func']
    metrics_func = model_cfg['metrics_func'] # This will now use the potentially updated function
    collate_func = model_cfg['collate_func']
    model = model_cfg['model'](**model_cfg['kwargs'])
    model_name = model_cfg['savename']
    model_type = model_cfg['model_type']

    ###### ------ wandb setup ------###
    if config.wandb:
        run = wandb.init(
            project=config.project_name,
            name=f"{model_name} -- {config.date_time}",
            config=config_to_dict(config),  # Use our custom function
            tags=config.wandb_tags,
            mode="online",
        )
        
        # Additionally log model config
        for key, value in model_cfg.items():
            if key not in ['model', 'transform_func', 'metrics_func', 'collate_func', 'criterion', 'trainer']:
                try:
                    # Try to log directly first
                    wandb.config.update({f"model_{key}": value})
                except:
                    # If that fails, convert to string
                    wandb.config.update({f"model_{key}": str(value)})
    else: 
        run = None


    #######################################################################################
    # Data, transform, dataset and loader
    print(f'==> Preparing dataloaders with {config.loader_num_workers} workers ..')

    print(f"==> Creating Real Dataset. Data Root: {config.train_root}")
    
    
    train_set = RealDataset(config.train_root, config, return_boxes=config.estimate_euler_angles)
    val_set = RealDataset(config.val_root, config, return_boxes=config.estimate_euler_angles)

    # train_set, val_set = uniform_split(train_set, config.val_split, {})

    print(f"Train set size: {len(train_set)}, Val set size: {len(val_set)}")

    train_set.transform = partial(transform_func, config=config, augmentations=None)
    val_set.transform = partial(transform_func, config=config, augmentations=None)
    
    #train_set.transform = partial(transform_func, config=config, 
    #                                      augmentations=None)
    #val_set.transform = partial(transform_func, config=config, 
    #                                      augmentations=None)
    
    # Visualize an example as sanity check
    sample = train_set[2]
    if config.visualize:
        import utils.vis_util as vis
        if model_type == ModelType.Dense:
            volume = sample['input'].detach().cpu().numpy().squeeze()
            scale_factor = np.multiply(np.array([15.876, 9.375, 13.481]), np.divide(np.array([1096, 1152, 1936]), (28, 64, 64)))
            visualize_in_napari(volume_data=volume, keypoints=sample['metrics_dict']['keypoints'], scale_factors=scale_factor)
        elif model_type == ModelType.Sparse:
            volume = sample['metrics_dict']['vol_dense']
            keypoints = sample['metrics_dict']['keypoints_vol']
            scale_factor = np.multiply(np.array([15.876 * 39, 13.481, 9.375]), volume.shape)
            #vis.visualize_volume(volume.detach().cpu().numpy(), keypoints)
            visualize_in_napari(volume_data=volume*255, keypoints=keypoints, scale_factors=scale_factor)
        elif model_name == "MIP":
            image_stack = sample['input']
            print('Image stack shape:', image_stack.shape)
            visualize_mip_views(image_stack)
        elif model_name == "MultiViewMIP":
            image_stack = sample['input']
            print('Image stack shape:', image_stack.shape)
            visualize_multi_mip_views(image_stack)

        print('Visualized volume path:', sample['vol_path'])

    train_loader = DataLoader(train_set, batch_size=config.batch_size,
                              shuffle=True, num_workers=config.loader_num_workers, 
                              collate_fn=collate_func, drop_last=True) 
    val_batch_size = 1 if config.val_single_batch else config.batch_size
    val_loader = DataLoader(val_set, batch_size=val_batch_size,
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
        vol_shape = sample['input'].spatial_shape #C.max(dim=0).values
    elif config.model == ModelZoo.AdaptedVoxelNeXt:
        vol_shape = sample['input'].spatial_shape 
    else:
        vol_shape = sample['input'].shape
    print('Volume shape:', vol_shape)

    # Train the network...
    optimizer = optim.Adam(params=model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    criterion = model_cfg['criterion']
    if not config.model == ModelZoo.AdaptedVoxelNeXt and not config.model == ModelZoo.MultiViewMIP:
        print('Sample Target:', sample['target'].shape)
        print('Sample Loss:', criterion(sample['target'], torch.zeros(sample['target'].shape).cuda()))
    if config.use_scheduler:
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, config.scheduler_milstones, gamma=config.scheduler_gamma)
    else:
        scheduler = None
    
    if config.use_mip_scheduler and (config.model == ModelZoo.MIP or config.model == ModelZoo.MultiViewMIP):
        print('Using MIP scheduler')
        optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
                    optimizer,
                    max_lr=3e-4,
                    steps_per_epoch=len(train_loader),
                    epochs=config.epochs_num,
                    pct_start=0.1)
        print("Total steps =", scheduler.total_steps)   # should equal epochs*steps_per_epoch

        #scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.95)

    trainer = model_cfg['trainer'](config, model, optimizer, criterion, metrics_func=metrics_func, scheduler=scheduler, wandb_run=run)
    trainer.train(train_loader, train_set, val_loader, val_set, model_cfg['savename'])
