import argparse
import datetime
import platform
from dataclasses import dataclass

import git
import torch
import torch.backends.cudnn as cudnn


def parse_args():
    parser = argparse.ArgumentParser(description='Pose Estimation using OCT ICRA 2025')
    parser.add_argument('--resume', '-r', default=-1, type=int, help='resume after epoch')
    args = parser.parse_args()
    return args


@dataclass(frozen=True)
class BaseConfig:
    date_time: str = datetime.datetime.now().strftime("%d-%m-%Y_%H:%M:%S")
    commit_hash: str = git.Repo(search_parent_directories=True).head.object.hexsha

    data_root: str = "/gpfs/space/home/zaliznyi/data/ISMR OCT Data - Downsampled"
    # data_root: str = "C:/Data/OCT/ISMR OCT Data - Downsampled"

    device: torch.device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    dtype: torch.dtype = torch.float

    args = parse_args()
    resume_train: bool = args.resume >= 0
    resume_after_epoch: int = args.resume
    start_epoch: int = args.resume if args.resume > 0 else 0

    loader_num_workers: int = 6 if platform.system() != 'Windows' else 0

    is_data_real: bool = True
    keypoints: bool = True

    save_checkpoint: bool = True
    checkpoint_per_epochs: int = 1
    checkpoint_dir: str = r'./checkpoint/keypoints' if keypoints else r'./checkpoint/regression'

    epochs_num: int = 25
    batch_size: int = 25
    lr: float = 1e-4
    val_split: float = 0.2

    input_size: int = 88
    resize_to_cube: bool = False
    coordinate_adjuster_scale_factor: float = 1.0
    output_channels: int = 6 if keypoints else 8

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

    # Data Augmentation and Preprocessing to make the data more realistic
    cache_dir: str = '/gpfs/space/home/zaliznyi/data/cache/STLs V3' if not is_data_real else None
    remove_bright_voxels: bool = True and not is_data_real
    signal_loss_depthwise: bool = True and not is_data_real
    gaussian_noise: bool = True and not is_data_real
    speckle_noise: bool = True and not is_data_real
    rescale_to_oct: bool = True and not is_data_real

    random_flip: bool = True
    slices28: bool = True  # Real-time OCT scanner will produce 28x1152x1936 volumes

    def __post_init__(self):
        if self.device == torch.device('cuda'):
            torch.backends.cudnn.enabled = True
            cudnn.benchmark = True
        print('cudnn.enabled: ', torch.backends.cudnn.enabled)
        print('cudnn.benchmark: ', cudnn.benchmark)
