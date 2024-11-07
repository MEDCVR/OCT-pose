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
    keypoints: bool = True  # should V2V output keypoints and directly regress the target metrics (pos, ornt, angles)

    # "STLs for real data pretraining"
    data_root: str = 'C:\\Users\\Micro Lab ML\\Desktop\\Erik\\OCT Project\\ML Data for RaL paper\\pose-estimation\\data' 
    #"/home/polnirma/pose-estimation/data/" #E:\\pose-estimation\\data"

    output_channels: int = 6 if keypoints else 8

    # Real-time OCT scanner will produce (1, 28, 1936, 1152) volumes,
    # so we need the first dimension of our data to have 28 slices
    slices28: bool = True
    downsample_factor: int = 15 if is_data_real else 2

    save_checkpoint: bool = True
    checkpoint_per_epochs: int = 20
    checkpoint_dir: str = 'C:\\Users\\Micro Lab ML\\Desktop\\Erik\\OCT Project\\pose\\v2v_pose_net\\checkpoints\\V2V Full Dataset' #f'./checkpoints/{date_time}'

    is_model_pretrained: bool = False
    logging_enabled: bool = False

    # used when loading the pre-trained model. If you want to resume training, use resume_train above
    # ./checkpoints/26-04-2024_17-23-15/epoch19.pth
    # ./checkpoints/keypoints-157x164x277/epoch14.pth
    load_checkpoint: str = None  # "./checkpoints/keypoints-26-04-2024_17-23-15/epoch19.pth"

    epochs_num: int = 500
    batch_size: int = 1
    lr: float = 1e-5
    val_split: float = 0.2
    weight_decay: float = 0  # 1e-3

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
