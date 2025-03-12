import models
from easydict import EasyDict
from dataclasses import dataclass
import torch
import datetime
from config_utils import ModelZoo, EulerEstimation
import numpy as np

@dataclass(frozen=True)
class MainConfig():
    #######------- File Paths---------######## 
    train_root = 'E:\\pose-estimation\\data' #'/workspaces/pose/Data/pose-estimation/data'  #'/mnt/aug_train_data' #'E:\\pose-estimation\\samples\\aug_train_data' #
    val_root = '/mnt/val_data' #'E:\\pose-estimation\\samples\\val_data'
    train_label_path = '/workspaces/pose/Data/pose-estimation/labels_all' #'/mnt/aug_train_labels_all' #'E:\\pose-estimation\\samples\\aug_train_labels_all' # 
    val_label_path = '/mnt/val_labels_all' #'E:\\pose-estimation\\samples\\val_labels'
    
    save_checkpoint: bool = False # Set true to save model
    checkpoint_interval: int = 1 # Save models after every ith epoch
    # Set directory to save model in below
    checkpoint_dir: str = 'E:\\saved_models' #'/workspaces/pose/checkpoints/' #'/mnt/saved_models' #'/media/erik-fredin/Microl SSD/saved_models'
    # Set directory to save graphs and results in below
    output_dir: str = 'E:\\saved_models' #'/workspaces/pose/checkpoints/' #'/mnt/saved_models/output_dir' # 
    # Specify dir to load model from for resuming training. If None, training will start from scratch.
    load_checkpoint: str = None # '/workspaces/pose/checkpoints/VoxelNeXtOCT/07-03-2025_04-06-20/VoxelNeXtOCT_140.pth'
    ### Testing filepaths
    test_data_root = '/workspaces/pose/Data/MiniTest' # Folder where test data is located
    load_checkpoint_test = '/workspaces/pose/checkpoints/VoxelNeXtOCT/07-03-2025_04-06-20/VoxelNeXtOCT_140.pth' # File path model params for testing


    ######-------- Wandb Config -------######  
    wandb = False # Set true if you want to use wandb
    project_name = 'Minkowski-Pose-Estimation'
    wandb_tags = ["Finetune 07-03-2025_04-06-20 on new preproc order", "Scale coords during preproc", "k=20"] # Add tags here

    ########------ Pose Estimation Configs -----##########
    model = ModelZoo.AdaptedVoxelNeXt
    estimate_euler_angles = False # Set true if you want to estimate euler angles
    regress_rot = False # Relevant for VoxelNeXt only. If True, rotation is regressed directly. If False, euler keypoints are used
    euler_kp_dist = None # in voxels. Set to None if helper keypoints should be at link edges
    num_keypoints = 11 if estimate_euler_angles and not (model == ModelZoo.AdaptedVoxelNeXt and regress_rot) else 6

    #######------- Training Params -----##########
    learning_rate = 5e-5
    batch_size = 8
    epochs_num = 151
    weight_decay = 0
    use_scheduler = True
    scheduler_milstones = [130]
    scheduler_gamma = 0.2

    # For MIP ONLY
    lr_initial = 1e-4
    lr_finetune = 1e-5

    ######-------- Dataset Configs ------########
    val_split: float = 0.1
    is_data_real = True
    size_mm = np.array([17.42624, 10.8288, 26.136])
    loader_num_workers = 0
    # For control code: [0, 5, 8] (sparse and normal resnet and VoxelNeXt)
    # For mednext, erik had: [0, 12, 20]
    #downsample_factor = [0, 4, 6] # Choose as desired [0, 4, 6] is for sparse resnet
    downsample_factor = [0, 9, 9] #[0, 5, 8] 
    slices28 = True
    sigma = 4 # MedNeXt and V2V only!! 
    sparse_threshold = 0.55 # Sparse models only
    scale_coords = True # For sparse models only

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

main_cfg = MainConfig()