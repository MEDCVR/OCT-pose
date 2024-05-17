import argparse
import datetime
import platform
from dataclasses import dataclass

import git
import torch
import torch.backends.cudnn as cudnn
import os


@dataclass(frozen=True)
class BoxConfig:

    root_path: str = 'C:\\Users\\Micro Lab ML\\Desktop\\Erik\\OCT Project\\pose'
    data_root: str = os.path.join(root_path, 'CAD Data\\Train Data2')

    device: torch.device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    dtype: torch.dtype = torch.float

    loader_num_workers: int = 6 if platform.system() != 'Windows' else 0

    save_checkpoint: bool = True
    checkpoint_interval: int = 1 # Saves every nth interval
    checkpoint_dir: str = os.path.join(root_path, 'bounding_box_detection\\saved_models')
    load_checkpoint: str = None #os.path.join(checkpoint_dir, 'ResNet18-3D_He_8.pth')
    output_dir : str = os.path.join(root_path, 'bounding_box_detection\\Output')

    # Scan sizes
    voxel_volume_shape: tuple = (27, 223, 223)
    physical_volume_shape: tuple = (17.426, 26.136, 10.83)


    # Hyperparameters
    epochs_num: int = 40
    batch_size: int = 25
    lr: float = 1e-4
    val_split: float = 0.1

    # Preprocessing stuff
    input_size: int = 88
    resize_to_cube: bool = False
    coordinate_adjuster_scale_factor: float = 1.5
    num_boxes : int = 3

    # Data Augmentation and Preprocessing to make the data more realistic
    cache_dir: str = '/gpfs/space/home/zaliznyi/data/cache/STLs V3'
    random_flip: bool = False
    remove_bright_voxels: bool = False
    signal_loss_depthwise: bool = False
    gaussian_noise: bool = False
    speckle_noise: bool = False
    rescale_to_oct: bool = False

    def __post_init__(self):
        if self.device == torch.device('cuda'):
            torch.backends.cudnn.enabled = True
            cudnn.benchmark = True
        print('cudnn.enabled: ', torch.backends.cudnn.enabled)
        print('cudnn.benchmark: ', cudnn.benchmark)
