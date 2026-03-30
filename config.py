"""
Configuration file for pose estimation models.

This file contains all configuration dataclasses for training and model settings.
Edit MainConfig to adjust training parameters, paths, and model selection.
"""
import models
from easydict import EasyDict
from dataclasses import dataclass, field
import torch
import datetime
from config_utils import ModelZoo, EulerEstimation
import numpy as np
import models.loss_funcs as lf
import torch.nn as nn
from functools import partial


# =============================================================================
# MAIN CONFIGURATION
# =============================================================================

@dataclass(frozen=True)
class MainConfig():
    """Main configuration for training and evaluation."""
    
    # -------------------------------------------------------------------------
    # File Paths
    # -------------------------------------------------------------------------
    train_root: str = '/mnt/train_data'
    val_root: str = '/mnt/val_data'
    train_label_path: str = '/mnt/train_labels_all'
    val_label_path: str = '/mnt/val_labels_all'
    test_data_root: str = '/mnt/test_data'
    
    # Checkpointing
    save_checkpoint: bool = True
    checkpoint_interval: int = 1  # Save model every N epochs
    checkpoint_dir: str = '/mnt/saved_models'
    output_dir: str = '/mnt/saved_models/output_dir'
    load_checkpoint: str = None  # Set path to resume training from checkpoint
    
    # Testing - set path to model checkpoint for evaluation
    load_checkpoint_test: str = '/mnt/saved_models/test_models/VoxelNeXtOCT_200.pth'

    # -------------------------------------------------------------------------
    # Weights & Biases Logging
    # -------------------------------------------------------------------------
    wandb: bool = False  # Set True to enable W&B logging
    project_name: str = 'Pose_Estimation'
    wandb_tags: list = field(default_factory=lambda: [])

    # -------------------------------------------------------------------------
    # Model Selection (checkpoint should match model)
    # -------------------------------------------------------------------------
    # Available models: Inception3D, MedNeXt, ResNet, ResNeXt, V2VPoseNet, 
    #                   MIP, MultiViewMIP, SparseResNet, AdaptedVoxelNeXt
    model: ModelZoo = ModelZoo.AdaptedVoxelNeXt
    
    # Pose estimation settings
    estimate_euler_angles: bool = True
    regress_rot: bool = False  # VoxelNeXt only: True = regress rotation, False = use euler keypoints
    euler_kp_dist = None  # In voxels. None = helper keypoints at link edges
    num_keypoints: int = 11 if estimate_euler_angles and not (model == ModelZoo.AdaptedVoxelNeXt and regress_rot) else 6
    norm_fn: str = "Batch norm"

    # -------------------------------------------------------------------------
    # Training Parameters
    # -------------------------------------------------------------------------
    learning_rate: float = 3e-5 if model == ModelZoo.MIP or model == ModelZoo.MultiViewMIP else 5e-5
    batch_size: int = 8
    val_single_batch: bool = True
    epochs_num: int = 200
    weight_decay: float = 0
    
    # Learning rate scheduler
    use_scheduler: bool = True
    scheduler_milstones: list = field(default_factory=lambda: [130])
    scheduler_gamma: float = 0.2

    # -------------------------------------------------------------------------
    # MIP Model Settings (only applies to MIP and MultiViewMIP)
    # -------------------------------------------------------------------------
    mip_regression: bool = False  # True = direct pose regression, False = keypoint regression
    num_views: int = 25  # Number of MIP views (sqrt should be integer)
    image_size: int = 128  # MIP image size (square)
    k_select: int = 9  # Number of views to select
    use_mip_scheduler: bool = True
    backbone: list = field(default_factory=lambda: [3, 4, 6, 3])
    dropout_rate: float = 0.1
    mip_loss_fn: int = 0  # 0: loss_keypoints, 1: GripperPoseLoss, 2: MSELoss

    # -------------------------------------------------------------------------
    # Dataset Configuration
    # -------------------------------------------------------------------------
    val_split: float = 0.1
    is_data_real: bool = True
    size_mm: np.ndarray = field(default_factory=lambda: np.array([17.42624, 10.8288, 26.136]))
    loader_num_workers: int = 0
    
    # Downsample factor [depth, height, width] - model-specific recommendations:
    #   Sparse ResNet, VoxelNeXt: [0, 5, 8]
    #   MedNeXt:                  [0, 12, 20]
    #   ResNeXt3D:                [0, 5, 8]
    #   V2V-PoseNet:              [0, 5, 8]
    #   MIP (k=15):               [0, 9, 9]
    downsample_factor: list = field(default_factory=lambda: [0, 5, 8])
    
    slices28: bool = True  # Use 28-slice preview volumes
    sigma: float = 1.7  # Heatmap sigma (MedNeXt and V2V only)
    sparse_threshold: float = 0.55  # Sparsification threshold (sparse models only)
    scale_coords: bool = True  # Normalize coordinates (sparse models only)

    # -------------------------------------------------------------------------
    # Data Augmentation
    # -------------------------------------------------------------------------
    random_flip: bool = False
    random_shift: bool = False
    random_intensity: bool = False
    random_contrast: bool = False
    random_occlusion: bool = False
    random_downsample_offset: bool = False

    # -------------------------------------------------------------------------
    # Runtime Settings
    # -------------------------------------------------------------------------
    visualize: bool = False
    device: torch.device = field(default_factory=lambda: torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu'))
    dtype: torch.dtype = torch.float32
    date_time: str = field(default_factory=lambda: datetime.datetime.now().strftime("%d-%m-%Y_%H-%M-%S"))


# =============================================================================
# MODEL-SPECIFIC CONFIGURATIONS
# =============================================================================

@dataclass(frozen=True)
class InceptionConfig:
    """Configuration for Inception3D model."""
    num_inception_blocks: np.ndarray = field(default_factory=lambda: np.array([3, 4]))
    inception_dims: np.ndarray = field(default_factory=lambda: np.array([[30, 64, 64, 64, 64], [40, 86, 86, 86, 86]]))
    inception_block_scale: float = 0.8  # Residual connection scale inside inception block
    module_scale: float = 0.5  # Long-range residual connection scale


@dataclass(frozen=True)
class ResNeXtConfig:
    """Configuration for ResNeXt3D model."""
    ResNeXt3D_Size: np.ndarray = field(default_factory=lambda: np.array([4, 5]))  # Modules and blocks per module
    ResNeXt3D_Stride: np.ndarray = field(default_factory=lambda: np.array([2, 2]))  # Stride at beginning of each module
    ResNeXt3D_FM: int = 64  # Base number of feature maps
    ResNeXt3D_Red_FM: int = 12  # Bottleneck feature maps
    cardinality: int = 16
    use_group_conv: bool = True


@dataclass(frozen=True)
class MedNeXtConfig:
    """Configuration for MedNeXt model."""
    model_size: str = 'M'  # Model size variant
    kernel_size: int = 3
    deep_supervision: bool = False


@dataclass(frozen=True)
class MIPConfig:
    """Configuration for MIP model training schedule."""
    initial_freeze_epochs: int = 5
    gradual_unfreeze_epochs: int = 3
    stages_to_unfreeze: int = 3
    dropout_rate: float = 0.5
    weight_decay: float = 0.01
    lr_initial: float = 1e-4
    lr_finetune: float = 1e-5


@dataclass(frozen=True)
class DenseResNetConfig:
    """Configuration for Dense ResNet model."""
    # Options: ResNet14, ResNet18, ResNet34, ResNet50, ResNet101
    resnet_type: str = 'ResNet50'


@dataclass(frozen=True)
class SparseResNetConfig:
    """Configuration for Sparse ResNet model."""
    # Options: ResNet14, ResNet18, ResNet34, ResNet50, ResNet101
    resnet_type: str = 'ResNet50'
    normalize_target: bool = True  # Normalize target keypoints to [0, 1] range


@dataclass(frozen=True)
class VoxelNeXtOCTConfig:
    """Configuration for VoxelNeXt OCT model."""
    
    # Normalization function
    norm_fn = partial(nn.BatchNorm1d, eps=1e-5, momentum=0.1)
    
    @staticmethod
    def instance_norm_wrapper(num_channels, *args, **kwargs):
        """Alternative instance normalization wrapper."""
        instance_norm = nn.InstanceNorm1d(num_channels, eps=1e-5, momentum=0.1, affine=True)
        
        class CustomInstanceNorm(nn.Module):
            def __init__(self):
                super().__init__()
                self.norm = instance_norm
                
            def forward(self, x):
                x_t = x.transpose(0, 1)
                normalized = self.norm(x_t)
                return normalized.transpose(0, 1)
                
        return CustomInstanceNorm()

    # Architecture settings
    hm_layers: int = 2  # Heatmap prediction layers
    reg_layers: int = 2  # Regression layers
    k: int = 20  # Top-k predictions
    gaussian_radius: int = 20
    use_kp_as_hm_center: bool = True
    use_bev: bool = False
    dropout = None  # Set to float (e.g., 0.5) to enable dropout
    
    # Loss configuration
    # Heatmap loss options: KLDivLoss, FocalMSELoss, FocalLossSparse
    hm_loss = lf.KLDivLoss()
    # Regression loss options: L1, SmoothL1, MSELoss
    reg_loss = nn.SmoothL1Loss(beta=0.01)
    hm_weight: int = 2
    reg_weight: int = 1


# =============================================================================
# INSTANTIATE CONFIGURATIONS
# =============================================================================

main_cfg = MainConfig()

voxelnext_cfg = VoxelNeXtOCTConfig()
sparse_cfg = SparseResNetConfig()
dense_cfg = DenseResNetConfig()
mip_cfg = MIPConfig()
mednext_cfg = MedNeXtConfig()
resnext_cfg = ResNeXtConfig()
inception_cfg = InceptionConfig()
