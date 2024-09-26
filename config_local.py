import argparse
from dataclasses import dataclass


def parse_args():
    parser = argparse.ArgumentParser(description='Pose Estimation using OCT ICRA 2025')
    parser.add_argument('--resume', '-r', default=-1, type=int, help='resume after epoch')
    args = parser.parse_args()
    return args


# Local configuration for your machine
@dataclass(frozen=True)
class LocalConfig:
    is_local_dev: bool = True

    data_directory: str = "/home/erik-fredin/code-libs/pose/ISMR OCT Data - Downsampled x7"
    data_directory: str = "/Volumes/Crucial X9/pose-estimation/Gripper"

    batch_size: int = 2

    logging_enabled: bool = False

# # Remote configuration for the cluster training
# @dataclass(frozen=True)
# class LocalConfig:
#     is_local_dev: bool = False
#
#     data_directory: str = "/gpfs/space/home/zaliznyi/data/"
#
#     batch_size: int = 25
#
#     logging_enabled: bool = True
