import argparse
import os
import platform
from dataclasses import dataclass, asdict

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn
import torch.optim as optim
import wandb
from torch.utils.data import DataLoader
from tqdm import tqdm

from datasets.ismr_keypoints_dataset import ISMRKeypointsDataset
from utils.util import resize_volume_and_keypoints, compute_dist_acc
from v2v_pose_net.lib.solver import train_epoch
from v2v_pose_net.src.v2v_model import V2VModel
from v2v_pose_net.src.v2v_util import extract_coord_from_output


# TODO: support different input sizes (currently only 88x88x88 with an output of 44x44x44 is supported)
# TODO: after resizing, the volume is quite sparse, dilation?
# TODO: add weights monitoring to mitigate exploding/vanishing gradients

#######################################################################################
# Some helpers
def parse_args():
    parser = argparse.ArgumentParser(description='PyTorch Hand Keypoints Estimation Training')
    # parser.add_argument('--resume', 'r', action='store_true', help='resume from checkpoint')
    parser.add_argument('--resume', '-r', default=-1, type=int, help='resume after epoch')
    args = parser.parse_args()
    return args


# class CombinedToyDataLoss(nn.Module):
#     def __init__(self, pool_factor=2, *args, **kwargs):
#         super().__init__(*args, **kwargs)
#         self.mse = nn.MSELoss()
#         self.l1 = nn.L1Loss()
#         self.cosine = nn.CosineSimilarity()
#
#         self.pool_factor = pool_factor
#
#     # TODO: a lot of this has to be modified to support gradient flow.
#     #  For one, voxel coordinates calculation should be done using differentiable_argmax
#     def forward(self, outputs, targets):
#         keypoints = extract_coord_from_output(outputs)
#         keypoints *= self.pool_factor
#
#         target_heatmap, target_translation, target_orientation, target_angle = \
#             targets['heatmap'], targets['translation'], targets['orientation'], targets['angle']
#
#         translation = AngleDataset.calculate_parallelepipeds_translation(keypoints)
#         orientation = AngleDataset.calculate_parallelepipeds_orientation(keypoints)
#         angle = AngleDataset.calculate_parallelepipeds_angle(keypoints)
#
#         keypoint_loss = self.mse(outputs, target_heatmap)
#         translation_loss = self.l1(translation, target_translation)
#         orientation_loss = self.cosine(orientation, target_orientation)
#         angle_loss = self.mse(angle, target_angle)
#
#         return keypoint_loss + translation_loss + orientation_loss + angle_loss


def generate_heatmap(keypoint_coordinates, pool_factor, output_size, std):
    """
    Generate heatmap from keypoint coordinates
    :param keypoint_coordinates: [N, 3] array of keypoint coordinates
    :param pool_factor: int determines how output heatmap size is different from the input volume size
    (e.g. if volume is 88x88x88 and heatmap is 44x44x44, then pool_factor is 2)
    :param output_size: the size of the output heatmap
    :param std: used in the Gaussian function to control the spread of the heatmap around each keypoint.
    A smaller std value will result in a more concentrated heatmap around the keypoints, while
    a larger std value will spread the heatmap more widely.
    :return:
    """
    keypoint_coordinates /= pool_factor

    heatmap = np.zeros((keypoint_coordinates.shape[0], output_size, output_size, output_size))

    d3output_x, d3output_y, d3output_z = np.meshgrid(
        np.arange(output_size), np.arange(output_size), np.arange(output_size), indexing='ij')

    center_offset = 0.5  # use center of cell
    for i in range(keypoint_coordinates.shape[0]):
        xi, yi, zi = keypoint_coordinates[i]
        heatmap[i] = np.exp(-(
            np.power((d3output_x + center_offset - xi) / std, 2) / 2 +
            np.power((d3output_y + center_offset - yi) / std, 2) / 2 +
            np.power((d3output_z + center_offset - zi) / std, 2) / 2
        ))

    return heatmap


#######################################################################################
# Configurations
@dataclass
class Config:
    keypoints = True

    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    dtype = torch.float

    args = parse_args()
    resume_train = args.resume >= 0
    resume_after_epoch = args.resume

    save_checkpoint = True
    checkpoint_per_epochs = 5
    checkpoint_dir = r'./checkpoint/keypoints' if keypoints else r'./checkpoint/regression'

    start_epoch = resume_after_epoch if resume_train else 0
    epochs_num = 100

    batch_size = 25

    loader_num_workers = 6 if platform.system() != 'Windows' else 0

    output_channels = 6 if keypoints else 8


config = Config()

run = wandb.init(
    project="Pose Estimation using OCT ICRA 2025",
    name=f"{'Keypoints Synthetic' if config.keypoints else 'Regression Synthetic'}",
    config=asdict(config),
    tags=["synthetic-dataset", "V2V Pose Net"],
    # mode="disabled",
)

#######################################################################################
# Data, transform, dataset and loader

# Data
print('==> Preparing data ..')

if not os.path.exists(config.checkpoint_dir):
    os.makedirs(config.checkpoint_dir)


# Transform
def transform_keypoints(volume, keypoints, extras):
    volume = volume.astype(np.float64) * 255.0
    volume, keypoints = resize_volume_and_keypoints(volume, keypoints, (88, 88, 88))
    volume = np.clip(volume, 0.0, 255.0)
    volume = volume / 255.0
    volume = volume[np.newaxis, :]

    target = generate_heatmap(keypoints.astype(np.float64), pool_factor=2, output_size=44, std=1.7)

    return torch.from_numpy(volume), torch.from_numpy(target), extras


def transform_regression(volume, keypoints, extras):
    volume = volume.astype(np.float64) * 255.0
    volume, keypoints = resize_volume_and_keypoints(volume, keypoints, (88, 88, 88))
    volume = np.clip(volume, 0.0, 255.0)
    volume = volume / 255.0
    volume = volume[np.newaxis, :]

    position, orientation, theta1, theta2 = \
        extras["position"], extras["orientation"], extras["theta1"], extras["theta2"]

    target = np.zeros(8, dtype=np.float64)
    target[:3] = position
    target[3:6] = orientation
    target[6] = theta1
    target[7] = theta2

    return torch.from_numpy(volume), torch.from_numpy(target), extras


# Dataset and loader
print(f'==> Preparing dataloaders with {config.loader_num_workers} workers ..')

train_set = ISMRKeypointsDataset(root_dir="/gpfs/space/home/zaliznyi/data/Synthetic OCT",
                                 transform=transform_keypoints if config.keypoints else transform_regression)
train_loader = DataLoader(train_set, batch_size=config.batch_size, shuffle=False, num_workers=config.loader_num_workers)

#######################################################################################
# Model, criterion and optimizer
print('==> Constructing model ..')

net = V2VModel(input_channels=1, output_channels=config.output_channels, keypoints=config.keypoints, volume_size=88.0)
net = net.to(config.device, config.dtype)
if config.device == torch.device('cuda'):
    torch.backends.cudnn.enabled = True
    cudnn.benchmark = True
print('cudnn.enabled: ', torch.backends.cudnn.enabled)

criterion = nn.MSELoss()

optimizer = optim.Adam(net.parameters(), lr=1e-4)  # TODO LR decay

#######################################################################################
# Resume
if config.resume_train:
    # Load checkpoint
    epoch = config.resume_after_epoch
    checkpoint_file = os.path.join(config.checkpoint_dir, f'epoch{epoch}.pth')

    print('==> Resuming from checkpoint after epoch {} ..'.format(epoch))
    assert os.path.isdir(config.checkpoint_dir), 'Error: no checkpoint directory found!'
    assert os.path.isfile(checkpoint_file), 'Error: no checkpoint file of epoch {}'.format(epoch)

    checkpoint = torch.load(os.path.join(config.checkpoint_dir, f'epoch{epoch}.pth'))
    net.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    config.start_epoch = checkpoint['epoch'] + 1

#######################################################################################
# Train and Validate
print('==> Training ..')


class MetricsCalcKeypoints:
    def __init__(self, wandb_run):
        self.wandb_run = wandb_run
        self.epoch = 0

        self.position_errors = []
        self.orientation_errors = []
        self.theta1_errors = []
        self.theta2_errors = []

        self.distances = np.linspace(0, 500, 100)
        self.accuracies = None

    def __call__(self, outputs, targets, extras):
        target_position, target_orientation, target_theta1, target_theta2 = \
            extras["position"], extras["orientation"], extras["theta1"], extras["theta2"]
        target_position, target_orientation, target_theta1, target_theta2 = \
            target_position.detach().cpu().numpy(), target_orientation.detach().cpu().numpy(), \
            target_theta1.detach().cpu().numpy(), target_theta2.detach().cpu().numpy()

        outputs = outputs.detach().cpu().numpy()

        keypoints = extract_coord_from_output(outputs)
        keypoints *= 2  # pool factor

        position = ISMRKeypointsDataset.calc_position(keypoints)
        orientation = ISMRKeypointsDataset.calc_orientation(keypoints)
        theta1 = ISMRKeypointsDataset.calc_theta1(keypoints)
        theta2 = ISMRKeypointsDataset.calc_theta2(keypoints)

        position_avg_dist_error = np.mean(np.linalg.norm(position - target_position, axis=1))
        orientation_avg_error = np.mean(np.linalg.norm(orientation - target_orientation, axis=1))
        theta1_avg_error = np.mean(np.abs(theta1 - target_theta1))
        theta2_avg_error = np.mean(np.abs(theta2 - target_theta2))

        self.position_errors.append(position_avg_dist_error)
        self.orientation_errors.append(orientation_avg_error)
        self.theta1_errors.append(theta1_avg_error)
        self.theta2_errors.append(theta2_avg_error)

        target_keypoints = extras["keypoints"].detach().cpu().numpy()
        accuracies = compute_dist_acc(keypoints, target_keypoints, self.distances)
        if self.accuracies is None:
            self.accuracies = accuracies
        else:
            self.accuracies = np.mean(np.array([self.accuracies, accuracies]), axis=0)

        return {
            "position_avg_dist_error": position_avg_dist_error,
            "orientation_avg_error": orientation_avg_error,
            "theta1_avg_error": theta1_avg_error,
            "theta2_avg_error": theta2_avg_error,
        }

    def log_epoch(self):
        self.epoch += 1
        if self.epoch % 5 != 0:
            return

        wandb.log({
            "position_avg_dist_error": np.mean(self.position_errors),
            "orientation_avg_error": np.mean(self.orientation_errors),
            "theta1_avg_error": np.mean(self.theta1_errors),
            "theta2_avg_error": np.mean(self.theta2_errors),
        })

        self.position_errors = []
        self.orientation_errors = []
        self.theta1_errors = []
        self.theta2_errors = []

        _, ax = plt.subplots()
        for i in range(len(self.accuracies)):
            ax.plot(self.distances, self.accuracies[i], label=f"{i}")
        ax.legend()
        ax.set_xlabel('Maximum allowed distance to GT (mm)')
        ax.set_ylabel('Fraction of samples within distance')
        wandb.log({f"Distance Accuracies Epoch {self.epoch}": ax})

        self.accuracies = None


class MetricsCalcRegression:
    def __init__(self):
        pass

    def __call__(self, outputs, targets, extras):
        target_position, target_orientation, target_theta1, target_theta2 = \
            extras["position"], extras["orientation"], extras["theta1"], extras["theta2"]
        target_position, target_orientation, target_theta1, target_theta2 = \
            target_position.detach().cpu().numpy(), target_orientation.detach().cpu().numpy(), \
            target_theta1.detach().cpu().numpy(), target_theta2.detach().cpu().numpy()

        outputs = outputs.detach().cpu().numpy()

        position = outputs[:, :3]
        orientation = outputs[:, 3:6]
        theta1 = outputs[:, 6]
        theta2 = outputs[:, 7]

        position_avg_dist_error = np.mean(np.linalg.norm(position - target_position, axis=1))
        orientation_avg_error = np.mean(np.linalg.norm(orientation - target_orientation, axis=1))
        theta1_avg_error = np.mean(np.abs(theta1 - target_theta1))
        theta2_avg_error = np.mean(np.abs(theta2 - target_theta2))

        return {
            "position_avg_dist_error": position_avg_dist_error,
            "orientation_avg_error": orientation_avg_error,
            "theta1_avg_error": theta1_avg_error,
            "theta2_avg_error": theta2_avg_error,
        }

    def log_epoch(self):
        pass


metrics_calc = MetricsCalcKeypoints(run) if config.keypoints else MetricsCalcRegression()
for epoch in tqdm(range(config.start_epoch, config.start_epoch + config.epochs_num), desc="Epochs"):
    train_epoch(net, criterion, optimizer, train_loader, epoch, device=config.device, dtype=config.dtype,
                wandb_run=run, metrics_calc=metrics_calc)

    metrics_calc.log_epoch()

    if config.save_checkpoint and epoch % config.checkpoint_per_epochs == 0:
        checkpoint_file = os.path.join(config.checkpoint_dir, f'epoch{epoch}.pth')
        checkpoint = {
            'model_state_dict': net.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'epoch': epoch
        }
        torch.save(checkpoint, checkpoint_file)
