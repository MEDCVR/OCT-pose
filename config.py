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
    train_root = '/workspaces/pose/Data/pose-estimation/data' #'E:\\pose-estimation\\data' 
    val_root = ''
    train_label_path = '/workspaces/pose/Data/pose-estimation/labels_all' #'E:\\pose-estimation\\sampless\\aug_train_labels'
    val_label_path = ''
    save_checkpoint: bool = False # Set true to save model
    checkpoint_interval: int = 10 # Save models after every ith epoch
    # Set directory to save model in below
    checkpoint_dir: str = '/workspaces/pose/checkpoints' #'E:\\pose-estimation\\saved_models'
    # Set directory to save graphs and results in below
    output_dir: str = '/workspaces/pose/checkpoints' #'E:\\pose-estimation\\saved_models\\output_dir' 
    # Specify dir to load model from for resuming training. If None, training will start from scratch.
    load_checkpoint: str = None
    ### Testing filepaths
    test_data_root = '' # Folder where test data is located
    load_checkpoint_test = '' # File path model params for testing


    ######-------- Wandb Config -------######  
    wandb = False # Set true if you want to use wandb
    project_name = 'OCT Pose Estimation'
    wandb_tags = ["Higher batch size", "Focal Loss Multi Class", "K=20", "Binary HM targets"] # Add tags here

    ########------ Pose Estimation Configs -----##########
    model = ModelZoo.Inception3D
    estimate_euler_angles = False # Set true if you want to estimate euler angles
    euler_kp_dist = None # in voxels. Set to None if helper keypoints should be at link edges
    num_keypoints = 8 if estimate_euler_angles else 6

    #######------- Training Params -----##########
    learning_rate = 1e-5
    batch_size = 8
    epochs_num = 201
    weight_decay = 0
    use_scheduler = False
    scheduler_milstones = [80]
    scheduler_gamma = 0.5

    ######-------- Dataset Configs ------########
    val_split: float = 0.1
    is_data_real = True
    size_mm = np.array([17.42624, 10.8288, 26.136])
    loader_num_workers = 0
    # For control code: [0, 5, 8] (sparse and normal resnet and VoxelNeXt)
    # For mednext, erik had: [0, 12, 20]
    downsample_factor = [0, 4, 6] # Choose as desired [0, 4, 6] is for sparse resnet

    slices28 = True
    sigma = 4 # MedNeXt and V2V only!! 
    sparse_threshold = 0.5 # Sparse models only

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