from dataclasses import dataclass, field
import numpy as np
import models.loss_funcs as lf
import torch.nn as nn

@dataclass(frozen=True)
class InceptionConfig:
    # Number of normal inception blocks per module
    num_inception_blocks: np.ndarray = np.array([3, 4])
    # Parameters for the initial inception reduction block
    inception_dims: np.ndarray = np.array([[30, 64, 64, 64, 64], [40, 86, 86, 86, 86]])
    # Scale parameter for residual connection inside inception block
    inception_block_scale: float = 0.8
    # Scale parameter for long-range residual connection
    module_scale: float = 0.5

@dataclass(frozen=True)
class ResNeXtConfig:
    # Defines number of modules and blocks per module
    ResNeXt3D_Size: np.ndarray = np.array([4, 5])
    # Defines the stride that is used at the beginning of each module
    ResNeXt3D_Stride: np.ndarray = np.array([2, 2])
    # Defines the base number of feature maps
    ResNeXt3D_FM: int = 64
    # Defines the base number of feature maps for the bottleneck
    ResNeXt3D_Red_FM: int = 12
    # Cardinality, see paper for details
    cardinality: int = 16
    # Whether to use group convolutions
    use_group_conv: bool = True

@dataclass(frozen=True)
class MedNeXtConfig:
    model_size = 'M'
    kernel_size = 3
    deep_supervision = False

@dataclass(frozen=True)
class MIPConfig:
    initial_freeze_epochs: int = 5
    gradual_unfreeze_epochs: int = 3
    stages_to_unfreeze: int = 3
    dropout_rate: float = 0.5
    weight_decay: float = 0.01
    lr_initial: float = 1e-4
    lr_finetune: float = 1e-5

@dataclass(frozen=True)
class DenseResNetConfig:
    # Choose from ResNet14, 18, 34, 50, 101. Spelling must follow format: ResNetXX
    resnet_type = 'ResNet50'

@dataclass(frozen=True)
class SparseResNetConfig:
    # Choose from ResNet14, 18, 34, 50, 101. Spelling must follow format: ResNetXX
    resnet_type = 'ResNet50'

@dataclass(frozen=True)
class VoxelNeXtOCTConfig:
    hm_layers = 2
    reg_layers = 2
    k = 20
    gaussian_radius = 20
    use_kp_as_hm_center = False
    use_bev = False 
    # Set to None if you don't want dropout. If you want dropout, set to dropout probability (e.g., 0.5)
    dropout = None
    ### ------ Loss params -------
    # For HM Loss, chose between KLDivLoss, FocalMSELoss and FocalLossSparse. KLDivLoss works best, FocalLoss Sparse worst.
    # For FocalLossSparse to work at all, use_kp_as_hm_center needs to be set to False. Gamma can be tuned for FocalLoss Sparse
    # And FocalMSELoss.
    hm_loss = lf.KLDivLoss()
    # Use eihter L1, SmoothL1 or MSELoss for reg_loss. I've always used SmoothL1 (so do VoxelNeXt authors) 
    reg_loss = nn.SmoothL1Loss(beta=0.01)
    hm_weight = 2
    reg_weight = 1

        