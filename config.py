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
    data_root = 'C:\\Users\\Micro Lab ML\\Desktop\\Erik\\OCT Project\\pose\\Data\\pose-estimation\\data' 
    label_root = 'C:\\Users\\Micro Lab ML\\Desktop\\Erik\\OCT Project\\pose\\Data\\pose-estimation\\labels_all' 
    save_checkpoint: bool = False # Set true to save model
    checkpoint_interval: int = 10 # Save models after every ith epoch
    # Set directory to save model in below
    checkpoint_dir: str = 'E:\\saved_models' #'/media/erik-fredin/Microl SSD/saved_models' 
    # Specify dir to load model from for resuming training. If None, training will start from scratch.
    load_checkpoint: str = None
    ### Testing filepaths
    test_data_root = '' # Folder where test data is located
    load_checkpoint_test = '' # File path model params for testing


    ######-------- Wandb Config -------######  
    wandb = True # Set true if you want to use wandb
    project_name = 'OCT Pose Estimation'
    wandb_tags = [] # Add tags here

    ########------ Pose Estimation Configs -----##########
    model = ModelZoo.DenseResNet
    estimate_euler_angles = False # Set true if you want to estimate euler angles
    euler_kp_dist = 7 # in mm. Set to None if helper keypoints should be at link edges
    num_keypoints = 8 if estimate_euler_angles else 6

    #######------- Training Params -----##########
    learning_rate = 5e-5
    batch_size = 1
    epochs_num = 201
    weight_decay = 0
    use_scheduler = True
    scheduler_milstones = [130]
    scheduler_gamma = 0.2

    ######-------- Dataset Configs ------########
    val_split: float = 0.1
    is_data_real = True
    size_mm = np.array([17.42624, 10.8288, 26.136])
    loader_num_workers = 0
    downsample_factor = [0, 4, 6]
    slices28 = True
    sigma = 4

    ######--------- Miscellaneous Configs ---------#############
    visualize = False
    device: torch.device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    dtype: torch.dtype = torch.float32
    date_time: str = datetime.datetime.now().strftime("%d-%m-%Y_%H-%M-%S")

    #####---------- Data Augmentation ----------############
    random_flip: bool = True
    random_shift: bool = False
    random_intensity: bool = False
    random_contrast: bool = True
    random_occlusion: bool = True
    random_downsample_offset: bool = True

main_cfg = MainConfig()