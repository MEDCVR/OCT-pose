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
    target_range = np.array([0, 1, 2])

    model_type: str = 'inception'  # 'inception', 'resnext'
    model_config: Union[InceptionConfig, ResNeXtConfig] = \
        InceptionConfig() if model_type == 'inception' else ResNeXtConfig()

    date_time: str = datetime.datetime.now().strftime("%d-%m-%Y_%H-%M-%S")
    commit_hash: str = git.Repo(search_parent_directories=True).head.object.hexsha

    device: torch.device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    dtype: torch.dtype = torch.float

    args = parse_args()
    resume_train: bool = args.resume >= 0
    resume_after_epoch: int = args.resume
    start_epoch: int = args.resume if args.resume > 0 else 0

    loader_num_workers: int = 12 if platform.system() != 'Windows' else 0

    data_root: str = os.path.join(LocalConfig.data_directory, "ISMR OCT Data - Downsampled")

    downsample_factor: int = 2
    slices28: bool = True  # Real-time OCT scanner will produce 28x1152x1936 volumes

    save_checkpoint: bool = True
    checkpoint_per_epochs: int = 100
    checkpoint_dir: str = f'./checkpoints/gessert-{date_time}'

    load_checkpoint: str = None

    epochs_num: int = 500
    # batch_size: int = 25 - defined in LocalConfig
    lr: float = 1e-5
    val_split: float = 0.2
    weight_decay: float = 0  # 1e-3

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
