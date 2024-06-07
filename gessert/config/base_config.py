import datetime
import os
import platform
from dataclasses import dataclass
from typing import Union

import git
import numpy as np
import torch
import torch.backends.cudnn as cudnn

from config_local import LocalConfig, parse_args
from gessert.config.inception_config import InceptionConfig
from gessert.config.resnext_config import ResNeXtConfig


@dataclass(frozen=True)
class BaseConfig(LocalConfig):
    model_type: str = 'inception'  # 'inception', 'resnext'
    model_config: Union[InceptionConfig, ResNeXtConfig] = \
        InceptionConfig() if model_type == 'inception' else ResNeXtConfig()

    # datetime and commit hash are logged to keep track when and at what commit the model was trained.
    date_time: str = datetime.datetime.now().strftime("%d-%m-%Y_%H-%M-%S")
    commit_hash: str = git.Repo(search_parent_directories=True).head.object.hexsha

    device: torch.device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    dtype: torch.dtype = torch.float

    args = parse_args()
    resume_train: bool = args.resume >= 0
    resume_after_epoch: int = args.resume
    start_epoch: int = args.resume if args.resume > 0 else 0

    loader_num_workers: int = 12 if platform.system() != 'Windows' else 0  # number of workers for the data loader

    is_data_real: bool = True  # real or synthetic data?

    # "ISMR OCT Data - Downsampled"
    data_root: str = os.path.join(LocalConfig.data_directory, "STLs for real data pretraining")

    downsample_factor: int = 2  # downsample by taking every n-th slice
    # Real-time OCT scanner will produce 28x1152x1936 volumes,
    # so we need the first dimension of our data to have 28 slices
    slices28: bool = True

    save_checkpoint: bool = True
    checkpoint_per_epochs: int = 100
    checkpoint_dir: str = f'./checkpoints/{model_type}-{date_time}'

    # used when loading the pre-trained model. If you want to resume training, use resume_train above
    load_checkpoint: str = None

    epochs_num: int = 500
    # batch_size: int = 25 - defined in LocalConfig
    lr: float = 1e-4
    val_split: float = 0.2
    weight_decay: float = 0  # 1e-3

    # Preprocessing to make data more realistic. Disabled for real data.
    remove_bright_voxels: bool = True and not is_data_real
    signal_loss_depthwise: bool = True and not is_data_real
    gaussian_noise: bool = True and not is_data_real
    speckle_noise: bool = True and not is_data_real
    rescale_to_oct: bool = True and not is_data_real
    rescale_target_resolution: int = 277

    # Applying pre-processing to the data takes a significant amount of time, so the training becomes slow.
    # cache_dir can be used to store the pre-processed data, so that it doesn't have to be re-calculated every time.
    # Note that it effectively doubles the disk space required for the data.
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

    def __post_init__(self):
        if self.device == torch.device('cuda'):
            torch.backends.cudnn.enabled = True
            cudnn.benchmark = True
        print('cudnn.enabled: ', torch.backends.cudnn.enabled)
        print('cudnn.benchmark: ', cudnn.benchmark)
