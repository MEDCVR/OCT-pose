import datetime
import os
import platform
from dataclasses import dataclass
from pathlib import Path
import numpy as np
#import git
import torch
import torch.backends.cudnn as cudnn
from config_local import LocalConfig, parse_args
import yaml
from easydict import EasyDict


def merge_new_config(config, new_config):
    if '_BASE_CONFIG_' in new_config:
        with open(new_config['_BASE_CONFIG_'], 'r') as f:
            try:
                yaml_config = yaml.safe_load(f, Loader=yaml.FullLoader)
            except:
                yaml_config = yaml.safe_load(f)
        config.update(EasyDict(yaml_config))

    for key, val in new_config.items():
        if not isinstance(val, dict):
            config[key] = val
            continue
        if key not in config:
            config[key] = EasyDict()
        merge_new_config(config[key], val)

    return config

def cfg_from_yaml_file(cfg_file, config):
    with open(cfg_file, 'r') as f:
        try:
            new_config = yaml.safe_load(f, Loader=yaml.FullLoader)
        except:
            new_config = yaml.safe_load(f)

        merge_new_config(config=config, new_config=new_config)

    return config

def calculate_grid_size(point_cloud_range, voxel_size):
    grid_size = [
        int((point_cloud_range[3] - point_cloud_range[0]) / voxel_size[0]),
        int((point_cloud_range[4] - point_cloud_range[1]) / voxel_size[1]),
        int((point_cloud_range[5] - point_cloud_range[2]) / voxel_size[2])
    ]
    return np.array(grid_size)

# PcDet Model Config
pcdet_cfg_path : str = '/home/microlab/Erik/pose/pointcloud/cfg files/voxel_rcnn_car.yaml'
pcdet_cfg = EasyDict()
pcdet_cfg.ROOT_DIR = (Path(__file__).resolve().parent / '../').resolve()
pcdet_cfg.LOCAL_RANK = 0
#cfg_from_yaml_file(pcdet_cfg_path, pcdet_cfg)


class DataConfig():

    class_names: list = ['box0', 'box1', 'box2']
    num_point_features: int = 4
    point_cloud_range: np.ndarray = np.array([0, 0, 0, 27, 18, 11]) #200, 124, 300]) #voxels       #np.array([0, 0, 0, 17.43, 10.83, 26.14]) #mm
    voxel_size: np.ndarray = np.array([0.087, 0.087, 0.087]) #voxels                    #np.array([0.0159, 0.0094, 0.0135]) #mm
    depth_downsample_factor: float = None # This can just be set to None permanently
    grid_size: np.ndarray = calculate_grid_size(point_cloud_range, voxel_size)

@dataclass(frozen=True)
class BaseConfig(LocalConfig):

    date_time: str = datetime.datetime.now().strftime("%d-%m-%Y_%H-%M-%S")
    #commit_hash: str = git.Repo(search_parent_directories=True).head.object.hexsha

    device: torch.device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    dtype: torch.dtype = torch.float

    args = parse_args()
    resume_train: bool = args.resume >= 0
    resume_after_epoch: int = args.resume
    start_epoch: int = args.resume if args.resume > 0 else 0

    loader_num_workers: int = 0 # 4 if platform.system() != 'Windows' else 0

    is_data_real: bool = True
    keypoints: bool = True

    # "STLs for real data pretraining"
    data_root: str = 'F:\\pose-estimation\\data'
    #'D:\\UofT\\code libs\\pose\\Data\\ISMR OCT Data - 28 Slices'
    data_root: str = 'E:\\pose-estimation\\data' # 'D:\\UofT\\code libs\\pose\\Data\\ISMR OCT Data - 28 Slices'
    #'C:\\Users\\Micro Lab ML\\Desktop\\Erik\\OCT Project\\pose\\Data\\ISMR Data - 28 slice' # 
    
    label_root: str = 'F:\\pose-estimation\\labels_all'
    # 'D:\\UofT\\code libs\\pose\\Data\\ISMR OCT Data - 28 Slices\\labels all'
    label_root: str = 'E:\\pose-estimation\\labels all' # 'D:\\UofT\\code libs\\pose\\Data\\ISMR OCT Data - 28 Slices\\labels all'
    # 'C:\\Users\\Micro Lab ML\\Desktop\\Erik\\OCT Project\\pose\\Data\\ISMR Data - 28 slice\\labels all'
    output_dir = 'E:\\pose-estimation\\output' # 'D:\\UofT\\code libs\\pose\\output'
    # 'C:\\Users\\Micro Lab ML\\Desktop\\Erik\\OCT Project\\pose\\output'

    # For sim data
    sim_data_dir = 'C:\\Users\\Micro Lab ML\\Desktop\\Erik\\OCT Project\\pose\\Data\\CAD Data\\Train Data2'

    output_channels: int = 6 if keypoints else 8
    downsample_factor: int = 2 if is_data_real else 2
    slices28: bool = True  # Real-time OCT scanner will produce 28x1152x1936 volumes

    # Data Parameters
    size_voxels = np.array([200, 124, 300])
    size_mm = np.array([17.43, 10.83, 26.14])
    vox2mm = np.divide(size_mm, size_voxels)

    save_checkpoint: bool = True
    checkpoint_per_epochs: int = 100
    checkpoint_dir: str = 'E:\\pose-estimation\\checkpoints' # 'D:\\UofT\\code libs\\pose\\checkpoints'
    #'C:\\Users\\Micro Lab ML\\Desktop\\Erik\\OCT Project\\pose\\pointcloud\\saved_models' #

    is_model_pretrained: bool = False
    logging_enabled: bool = False

    # ./checkpoints/26-04-2024_17-23-15/epoch19.pth
    # ./checkpoints/keypoints-157x164x277/epoch14.pth
    load_checkpoint: str = None #"./checkpoints/keypoints-26-04-2024_17-23-15/epoch19.pth"
    checkpoint_interval: int = 50

    epochs_num: int = 202
    batch_size: int = 16
    lr: float = 1e-4
    val_split: float = 0.1
    weight_decay: float = 1e-3
    num_boxes: float = 3

    coordinate_adjuster_scale_factor: float = 1.2

    # Mixed Loss is only supported for the keypoints model.
    # It enables the model to predict not only the heatmap but also the keypoints (coordinates).
    # Then, the loss is calculated as a combination (mix) of the heatmap loss and the keypoint loss.
    mixed_loss: bool = False and keypoints
    softargmax_softmax_temperature_init: float = 1000.0
    one_hot_heatmap: bool = False and mixed_loss
    heatmap_weight: float = 1.0
    keypoint_weight: float = 0.0
    position_weight: float = 0.0
    orientation_weight: float = 0.0
    theta1_weight: float = 0.0
    theta2_weight: float = 0.0

    # Preprocessing to make data more realistic
    remove_bright_voxels: bool = True and not is_data_real
    signal_loss_depthwise: bool = True and not is_data_real
    gaussian_noise: bool = True and not is_data_real
    speckle_noise: bool = True and not is_data_real
    rescale_to_oct: bool = True and not is_data_real
    rescale_target_resolution: int = 277

    cache_dir: str = os.path.join(LocalConfig.data_directory, 'cache',
                                  f"{os.path.basename(data_root)}-{rescale_target_resolution}") \
        if not is_data_real and not LocalConfig.is_local_dev else None

    # Data Augmentation
    random_flip: bool = True
    random_shift: bool = False
    random_intensity: bool = False
    random_contrast: bool = False
    random_occlusion: bool = False
    random_downsample_offset: bool = False

    mixup: bool = False
    mixup_alpha: float = 0.2

    ## Point Cloud Model config 
    
    def __post_init__(self):
        if self.device == torch.device('cuda'):
            torch.backends.cudnn.enabled = True
            cudnn.benchmark = True
        print('cudnn.enabled: ', torch.backends.cudnn.enabled)
        print('cudnn.benchmark: ', cudnn.benchmark)