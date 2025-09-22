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

@dataclass(frozen=True)
class MainConfig():
    #######------- File Paths---------######## 

    # train_root = '/workspaces/pose/Data/aug_train_data' #'/mnt/aug_train_data' 
    # val_root = '/workspaces/pose/Data/all_val_data' #'/mnt/val_data' #'E:\\pose-estimation\\samples\\val_data'
    # train_label_path = '/workspaces/pose/Data/aug_train_labels_all' #'/mnt/aug_train_labels_all' #'E:\\pose-estimation\\samples\\aug_train_labels_all' # 
    # val_label_path = '/workspaces/pose/Data/all_val_labels_all' #'/mnt/val_labels_all' #'E:\\pose-estimation\\samples\\val_labels'

    train_root = '/mnt/train_data' 
    val_root = '/mnt/val_data' #'E:\\pose-estimation\\samples\\val_data'
    train_label_path = '/mnt/train_labels_all' #'E:\\pose-estimation\\samples\\aug_train_labels_all' # 
    val_label_path = '/mnt/val_labels_all' #'E:\\pose-estimation\\samples\\val_labels'

    
    save_checkpoint: bool = True # Set true to save model
    checkpoint_interval: int = 1 # Save models after every ith epoch
    # Set directory to save model in below
    checkpoint_dir: str = '/workspaces/pose/checkpoints' 
    # Set directory to save graphs and results in below
    output_dir: str = '/workspaces/pose/checkpoints' # 
    # Specify dir to load model from for resuming training. If None, training will start from scratch.
    load_checkpoint: str = None #'/workspaces/pose/checkpoints/VoxelNeXtOCT/VoxelNeXtOCT_8BatchCluster_134.pth'
    ### Testing filepaths
    test_data_root = '/mnt/test_data' # Folder where test data is located
    # load_checkpoint_test = '/mnt/saved_models/test_models/ResNeXt_175.pth' 
    # load_checkpoint_test = '/mnt/saved_models/test_models/V2VPoseNet_69.pth' 
    # load_checkpoint_test = '/mnt/saved_models/test_models/Inception3D_96.pth' 
    # load_checkpoint_test = '/mnt/saved_models/test_models/MedNeXt_35.pth' 
    # load_checkpoint_test = '/mnt/saved_models/test_models/DenseResNet_184.pth' 
    # load_checkpoint_test = '/mnt/saved_models/test_models/VoxelNeXtOCT_200.pth'
    load_checkpoint_test = '/mnt/saved_models/test_models/MultiViewMIP_125.pth' # num_views=25, k=15
    load_checkpoint_test = '/mnt/saved_models/test_models/MultiViewMIP_131_k=21.pth' # num_views=25, k=21
    load_checkpoint_test = '/mnt/saved_models/test_models/MultiViewMIP_143_k=21.pth' # num_views=25, k=21
    load_checkpoint_test = '/mnt/saved_models/test_models/MultiViewMIP_94_k=21.pth' # num_views=25, k=21
    load_checkpoint_test = '/mnt/saved_models/test_models/MultiViewMIP_119_k=18.pth' # num_views=25, k=18
    load_checkpoint_test = '/mnt/saved_models/test_models/MultiViewMIP_136_k=18.pth' # num_views=25, k=18
    load_checkpoint_test = '/mnt/saved_models/test_models/MultiViewMIP_119_k=12.pth' # num_views=25, k=12
    load_checkpoint_test = '/mnt/saved_models/test_models/MultiViewMIP_162_k=6.pth' # num_views=25, k=6
    load_checkpoint_test = '/mnt/saved_models/test_models/MultiViewMIP_156_k=9.pth' # num_views=25, k=9
    load_checkpoint_test = '/mnt/saved_models/test_models/MultiViewMIP_164_k=9.pth' # num_views=25, k=9
    load_checkpoint_test = '/mnt/saved_models/test_models/MultiViewMIP_185_k=3.pth' # num_views=25, k=3
    # load_checkpoint_test = '/mnt/saved_models/test_models/MIP_130.pth'



    ######-------- Wandb Config -------######  
    wandb = False #Set true if you want to use wandb
    project_name = 'Final_Results'
    # wandb_tags: list = field(default_factory=list)  # Properly typed with default_factory
    wandb_tags: list = field(default_factory=lambda: ["k=15"])

    ########------ Pose Estimation Configs -----##########
    model: ModelZoo = ModelZoo.MultiViewMIP
    estimate_euler_angles = True # Set true if you want to estimate euler angles
    regress_rot = False # Relevant for VoxelNeXt only. If True, rotation is regressed directly. If False, euler keypoints are used
    euler_kp_dist = None # in voxels. Set to None if helper keypoints should be at link edges
    num_keypoints = 11 if estimate_euler_angles and not (model == ModelZoo.AdaptedVoxelNeXt and regress_rot) else 6
    norm_fn = "Batch norm"

    #######------- Training Params -----##########
    learning_rate = 3e-5 if model == ModelZoo.MIP or model == ModelZoo.MultiViewMIP else 5e-5
    batch_size: int = 8
    val_single_batch: bool = True
    epochs_num = 200
    weight_decay = 0
    use_scheduler = True
    scheduler_milstones = [130]
    scheduler_gamma = 0.2

    # For MIP ONLY
    mip_regression: bool = False # Set True for direct regression of pose vector, False for keypoint regression
    num_views: int = 25 # Number of MIP views. Square root should be integer.
    image_size: int = 128 # Image size for MIP views (square).
    k_select: int = 3 # Number of nearest neighbors to select for MIP
    use_mip_scheduler: bool = True # Set True to use scheduler for MIP
    backbone = [3, 4, 6, 3]
    dropout_rate: float = 0.1
    mip_loss_fn: int = 0 # 0: loss_keypoints, 1: GripperPoseLoss, 2: MSELoss

    
    ######-------- Dataset Configs ------########
    val_split: float = 0.1
    is_data_real = True
    size_mm = np.array([17.42624, 10.8288, 26.136])
    loader_num_workers: int = 0
    # For control code: [0, 5, 8] (sparse and normal resnet and VoxelNeXt)
    # For mednext, erik had: [0, 12, 20]
    #downsample_factor = [0, 4, 6] # Choose as desired [0, 4, 6] is for sparse resnet
    downsample_factor: list = field(default_factory=lambda: [0, 9, 9]) #[0, 5, 8] 
    slices28 = True
    sigma = 1.7 # MedNeXt and V2V only!! 
    sparse_threshold: float = 0.55 # Sparse models only
    scale_coords: bool = True # For sparse models only

    ######--------- Miscellaneous Configs ---------#############
    visualize = False
    device: torch.device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    dtype: torch.dtype = torch.float32
    date_time: str = datetime.datetime.now().strftime("%d-%m-%Y_%H-%M-%S")

    #####---------- Data Augmentation ----------############
    random_flip: bool = False # True
    random_shift: bool = False
    random_intensity: bool = False
    random_contrast: bool = False # True
    random_occlusion: bool = False # True
    random_downsample_offset: bool = False #True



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
    normalize_target = True # Set to True if you want to normalize the target keypoints to [0, 1] range.

@dataclass(frozen=True)
class VoxelNeXtOCTConfig:
    # Norm function
    
    norm_fn = partial(nn.BatchNorm1d, eps=1e-5, momentum=0.1)
    #norm_fn = staticmethod(lambda num_channels, *args, **kwargs: nn.GroupNorm(num_groups=8, num_channels=num_channels))
    @staticmethod
    def instance_norm_wrapper(num_channels, *args, **kwargs):
        instance_norm = nn.InstanceNorm1d(num_channels, eps=1e-5, momentum=0.1, affine=True)
        
        class CustomInstanceNorm(nn.Module):
            def __init__(self):
                super().__init__()
                self.norm = instance_norm
                
            def forward(self, x):
                # Transpose to [C, N]
                x_t = x.transpose(0, 1)
                # Apply instance norm
                normalized = self.norm(x_t)
                # Transpose back to [N, C]
                return normalized.transpose(0, 1)
                
        return CustomInstanceNorm()
        
    #norm_fn = instance_norm_wrapper


    # Other settings
    hm_layers = 2
    reg_layers = 2
    k = 20
    gaussian_radius: int = 20
    use_kp_as_hm_center = True
    use_bev = False 
    # Set to None if you don't want dropout. If you want dropout, set to dropout probability (e.g., 0.5)
    dropout = None
    ### ------ Loss params -------
    # For HM Loss, chose between KLDivLoss, FocalMSELoss and FocalLossSparse. 
    hm_loss = lf.KLDivLoss()
    # Use eihter L1, SmoothL1 or MSELoss for reg_loss. I've always used SmoothL1 (so do VoxelNeXt authors) 
    reg_loss = nn.SmoothL1Loss(beta=0.01)
    hm_weight = 2
    reg_weight = 1

        
main_cfg = MainConfig()

voxelnext_cfg = VoxelNeXtOCTConfig()
sparse_cfg = SparseResNetConfig()
dense_cfg = DenseResNetConfig()
mip_cfg = MIPConfig()
mednext_cfg = MedNeXtConfig()
resnext_cfg = ResNeXtConfig()
inception_cfg = InceptionConfig()
