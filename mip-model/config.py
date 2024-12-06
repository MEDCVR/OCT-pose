import datetime
import os
import platform
from dataclasses import dataclass

import git
import torch
import torch.backends.cudnn as cudnn

from config_local import LocalConfig, parse_args


@dataclass(frozen=True)
class BaseConfig(LocalConfig):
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
    downsample_factor: int = 8 if is_data_real else 2

    # "STLs for real data pretraining"
    data_root: str = "/home/medcvr/nirmal/data-mip"
    black_threshold = 130/255
    white_threshold = 180/255
    multiview = True

    save_checkpoint: bool = True
    checkpoint_per_epochs: int = 20
    checkpoint_dir: str = f'./checkpoints/{date_time}'

    is_model_pretrained: bool = False
    logging_enabled: bool = True

    load_checkpoint: str = None  # "./checkpoints/keypoints-26-04-2024_17-23-15/epoch19.pth"

    epochs_num: int = 1000
    batch_size: int = 16
    lr: float = 1e-4
    val_split: float = 0.2
    
    # Training params
    initial_freeze_epochs: int = 5
    weight_decay: float = 0.01
    warmup_epochs: int = 3
    
    # Architecture params
    initial_freeze_epochs: int = 5
    gradual_unfreeze_epochs: int = 3
    stages_to_unfreeze: int = 3
    dropout_rate: float = 0.5
    weight_decay: float = 0.01
    lr_initial: float = 1e-4
    lr_finetune: float = 1e-5

    coordinate_adjuster_scale_factor: float = 1.2

    # Applying pre-processing to the data takes a significant amount of time, so the training becomes slow.
    # cache_dir can be used to store the pre-processed data, so that it doesn't have to be re-calculated every time.
    # Note that it effectively doubles the disk space required for the data.
    cache_dir: str = os.path.join(data_root, 'cache',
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
    
    def __post_init__(self):
        if self.device == torch.device('cuda'):
            torch.backends.cudnn.enabled = True
            cudnn.benchmark = True
        print('cudnn.enabled: ', torch.backends.cudnn.enabled)
        print('cudnn.benchmark: ', cudnn.benchmark)
