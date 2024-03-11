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
    date_time = datetime.datetime.now().strftime("%d-%m-%Y_%H:%M:%S")
    commit_hash = git.Repo(search_parent_directories=True).head.object.hexsha

    # data_root = "/gpfs/space/home/zaliznyi/data/Synthetic OCT"
    data_root = "C:/Data/OCT/Synthetic OCT"

    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    dtype = torch.float

    args = parse_args()
    resume_train = args.resume >= 0
    resume_after_epoch = args.resume
    start_epoch = args.resume if args.resume > 0 else 0

    loader_num_workers = 6 if platform.system() != 'Windows' else 0

    keypoints = True

    save_checkpoint = True
    checkpoint_per_epochs = 5
    checkpoint_dir = r'./checkpoint/keypoints' if keypoints else r'./checkpoint/regression'

    epochs_num = 100
    batch_size = 25
    lr = 1e-4

    input_size = 88
    pool_factor = 2
    output_size = input_size // pool_factor
    output_channels = 6 if keypoints else 8

    # Mixed Loss is only supported for the keypoints model.
    # It enables the model to predict not only the heatmap but also the keypoints (coordinates).
    # Then, the loss is calculated as a combination (mix) of the heatmap loss and the keypoint loss.
    mixed_loss = False and keypoints
    one_hot_heatmap = False
    heatmap_weight = 0.3
    keypoint_weight = 0.3
    position_weight = 0.1
    orientation_weight = 0.1
    theta1_weight = 0.1
    theta2_weight = 0.1

    def __post_init__(self):
        if self.device == torch.device('cuda'):
            torch.backends.cudnn.enabled = True
            cudnn.benchmark = True
        print('cudnn.enabled: ', torch.backends.cudnn.enabled)
        print('cudnn.benchmark: ', cudnn.benchmark)
