import argparse
from dataclasses import dataclass
from enum import Enum

def parse_args():
    parser = argparse.ArgumentParser(description='Pose Estimation using OCT ICRA 2025')
    parser.add_argument('--resume', '-r', default=-1, type=int, help='resume after epoch')
    args = parser.parse_args()
    return args

class ModelZoo(Enum):
    MedNeXt = 0
    AttentionUNet = 1
    PointNetReg = 2
    PointNetHeatmap = 3
    MedNetReg = 4
    ResNeXt3D = 5

class RegressOutput(Enum):
    Keypoints = 0
    PoseEuler = 1
    Pose6D = 2

# Local configuration for your machine
@dataclass(frozen=True)
class LocalConfig:
    is_local_dev: bool = True

    data_root: str = "/workspaces/pose/Data/pose-estimation/data" # '/media/erik-fredin/Microl SSD/pose-estimation/data' # 
    synthetic = False # Set to true if using synthetic data generated using augmentation_framework.py

    batch_size: int = 1
    epochs_num: int = 201
    learning_rate: float = 5e-5

    # Select the model you'd like to train here. 
    train_model = ModelZoo.MedNeXt
    # Set the following to true if you want the volume to be a cube
    cube = False
    # Select whether you'd like to visualize a sample before training (not supported for all models)
    vis_model = True
    # If you selected a regression based model, select the ouput to be regressed (if you're using heatmap, ignore)
    regress_output = RegressOutput.Keypoints
    # Set this to true if you want metrics to be calculated during validation. 
    # (Note that this doesn't do wandb automatically, you'll still need to uncomment this in the train file)
    logging_enabled: bool = True
    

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
