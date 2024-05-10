import os
from dataclasses import dataclass, asdict
from functools import partial

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import wandb
from torch.utils.data import DataLoader, Subset, random_split
from torch.utils.data import default_collate
from tqdm import tqdm

from config import BaseConfig
from datasets.real_dataset import RealDataset
from datasets.stl_keypoints_dataset_v3 import STLKeypointsDatasetV3
from keypoints.keypoint_calculations import calc_targets_np
from utils.augmentation import RandomFlip, RandomShift, RandomIntensity, RandomContrast, RandomOcclusion
from utils.preprocessing import synthetic_to_real, flip_volume_and_keypoints
from utils.util import pad_volume_until_divisible_by, rescale_keypoints
from v2v_pose_net.lib.metrics import MetricsCalcKeypoints, MetricsCalcRegression
from v2v_pose_net.lib.mixup import Mixup
from v2v_pose_net.lib.solver import train_epoch, val_epoch
from v2v_pose_net.src.coordinate_adjuster import CoordinateAdjuster
from v2v_pose_net.src.loss import MixedLoss
from v2v_pose_net.src.softargmax import SoftArgMaxHead
from v2v_pose_net.src.v2v_model import V2VModel
from v2v_pose_net.src.v2v_util import generate_heatmap, generate_heatmap_onehot, TensorDict


def uniform_split(dataset, validation_size, corrupt_indices=None):
    if validation_size == 0:
        empty_dataset = Subset(dataset, [])
        if corrupt_indices:
            return Subset(dataset, [idx for idx in range(len(dataset)) if idx not in corrupt_indices]), empty_dataset
        return dataset, empty_dataset

    train_indices = []
    val_indices = []

    total_size = len(dataset)
    val_size = int(total_size * validation_size)
    val_every_nth = total_size // val_size

    for idx in range(len(dataset)):
        if corrupt_indices and idx in corrupt_indices:
            continue  # Skip corrupt indices
        if idx % val_every_nth == 0:
            val_indices.append(idx)
        else:
            train_indices.append(idx)

    train_dataset = Subset(dataset, train_indices)
    val_dataset = Subset(dataset, val_indices)

    return train_dataset, val_dataset


def transform_keypoints(volume, keypoints, volume_path, config, augmentations):
    volume_old_shape = volume.shape

    # If the data is synthetic, apply the following preprocessing to make it more realistic
    volume = synthetic_to_real(
        volume, config.remove_bright_voxels, config.signal_loss_depthwise, config.gaussian_noise, config.speckle_noise,
        config.rescale_to_oct, rescale_target_resolution=config.rescale_target_resolution,
        cache_path=os.path.join(config.cache_dir, volume_path) if config.cache_dir else None
    )
    assert volume.shape[0] < volume.shape[1] < volume.shape[2], "Volume shape is NOT (width, height, depth)"

    # Downsample the volume
    if config.random_downsample_offset:
        xo, yo, zo = np.random.randint(0, config.downsample_factor, size=3)
    else:
        xo, yo, zo = 0, 0, 0

    if config.slices28:
        volume = volume[::int(volume.shape[0] / 28), yo::config.downsample_factor, zo::config.downsample_factor]
        volume = volume[:28, :, :]
    else:
        volume = volume[xo::config.downsample_factor, yo::config.downsample_factor, zo::config.downsample_factor]

    keypoints = rescale_keypoints(keypoints, np.array((0, 0, 0)), volume_old_shape, volume.shape)

    # Apply augmentations
    for augmentation in augmentations:
        volume, keypoints = augmentation(volume, keypoints)

    # V2V Network requires the input volume size to be divisible by 8
    volume = pad_volume_until_divisible_by(volume, 8)
    volume = volume[np.newaxis, :]

    volume_size = volume.shape[-3:]
    coordinate_adjuster = CoordinateAdjuster(volume_size, config.coordinate_adjuster_scale_factor)
    if config.one_hot_heatmap:
        heatmap = generate_heatmap_onehot(keypoints, volume_size, coordinate_adjuster)
    else:
        heatmap = generate_heatmap(keypoints, volume_size, coordinate_adjuster, std=1.7)

    position, orientation, theta1, theta2 = calc_targets_np(keypoints)

    if config.mixed_loss:
        # TensorDict extends built-in dict to add .to(device, type) function which is called in the training loop
        target = TensorDict({
            "heatmap": torch.from_numpy(heatmap),
            "keypoints": torch.from_numpy(keypoints),
            "position": torch.from_numpy(position),
            "orientation": torch.from_numpy(orientation),
            "theta1": torch.from_numpy(np.array(theta1)),
            "theta2": torch.from_numpy(np.array(theta2)),
        })
    else:
        target = torch.from_numpy(heatmap)

    return torch.from_numpy(volume), target, {
        "keypoints": keypoints,
        "position": position,
        "orientation": orientation,
        "theta1": theta1,
        "theta2": theta2,
    }


def transform_regression(volume, keypoints, volume_path, config):
    volume_old_shape = volume.shape
    volume = synthetic_to_real(
        volume, config.remove_bright_voxels, config.signal_loss_depthwise, config.gaussian_noise, config.speckle_noise,
        config.rescale_to_oct, rescale_target_resolution=config.rescale_target_resolution,
        cache_path=os.path.join(config.cache_dir, volume_path) if config.cache_dir else None)
    if config.slices28:
        volume = volume[::int(volume.shape[0] / 28), ::2, ::2]
        volume = volume[:28, :, :]
        # volume = zoom(volume, [28 / volume.shape[0], 1.0, 1.0], order=5)  # resize first dimension to 28 slices
    keypoints = rescale_keypoints(keypoints, np.array((0, 0, 0)), volume_old_shape, volume.shape)

    if config.random_flip:
        volume, keypoints = flip_volume_and_keypoints(volume, keypoints)

    # V2V Network requires the input volume size to be divisible by 8
    volume = pad_volume_until_divisible_by(volume, 8)
    volume = volume[np.newaxis, :]

    position, orientation, theta1, theta2 = calc_targets_np(keypoints)

    target = np.zeros(8, dtype=np.float64)
    target[:3] = position
    target[3:6] = orientation
    target[6] = theta1
    target[7] = theta2

    return torch.from_numpy(volume), torch.from_numpy(target), {
        "keypoints": keypoints,
        "position": position,
        "orientation": orientation,
        "theta1": theta1,
        "theta2": theta2,
    }


#######################################################################################
# Configurations
@dataclass(frozen=True)
class Config(BaseConfig):
    pass


if __name__ == '__main__':
    config = Config()
    print(asdict(config))

    run = wandb.init(
        project="Pose Estimation using OCT ICRA 2025",
        name=f"{'Keypoints Synthetic' if config.keypoints else 'Regression Synthetic'} {config.date_time}",
        config=asdict(config),
        tags=["synthetic-dataset", "V2V Pose Net"],
        mode="online" if config.logging_enabled else "disabled",
    )

    #######################################################################################
    # Data, transform, dataset and loader

    # Data
    print('==> Preparing data ..')

    if not os.path.exists(config.checkpoint_dir):
        os.makedirs(config.checkpoint_dir)

    # Dataset and loader
    print(f'==> Preparing dataloaders with {config.loader_num_workers} workers ..')

    if config.is_data_real:
        print(f"==> Creating Real Dataset. Data Root: {config.data_root}")
        dataset = RealDataset(config.data_root, labels_dir="keypoints_anton")
    else:
        print(f"==> Creating Synthetic Dataset STLs V3. Data Root: {config.data_root}")
        dataset = STLKeypointsDatasetV3(config.data_root)

    train_set, val_set = uniform_split(dataset, config.val_split, {})
    # train_set, val_set = random_split(dataset, [1 - config.val_split, config.val_split])
    print(f"Train set size: {len(train_set)}, Val set size: {len(val_set)}")
    print(f"Train set indices: {train_set.indices}")
    print(f"Val set indices: {val_set.indices}")

    augmentations = []
    if config.random_flip:
        augmentations.append(RandomFlip())
    if config.random_shift:
        augmentations.append(RandomShift(dataset.get_input_size()))
    if config.random_intensity:
        augmentations.append(RandomIntensity())
    if config.random_contrast:
        augmentations.append(RandomContrast())
    if config.random_occlusion:
        augmentations.append(RandomOcclusion())

    train_set.dataset.transform = partial(transform_keypoints if config.keypoints else transform_regression,
                                          config=config, augmentations=augmentations)
    val_set.dataset.transform = partial(transform_keypoints if config.keypoints else transform_regression,
                                        config=config, augmentations=[])

    if config.mixup:
        mixup = Mixup(config.mixup_alpha)
        collate = lambda batch: mixup(*default_collate(batch))
    else:
        collate = None

    train_loader = DataLoader(train_set, batch_size=config.batch_size,
                              shuffle=True, num_workers=config.loader_num_workers, collate_fn=collate)
    val_loader = DataLoader(val_set, batch_size=config.batch_size,
                            shuffle=False, num_workers=config.loader_num_workers)

    #######################################################################################
    # Model, criterion and optimizer
    print('==> Constructing model ..')

    coordinate_adjuster = CoordinateAdjuster(dataset.get_input_size(), config.coordinate_adjuster_scale_factor)

    net = V2VModel(input_channels=1, output_channels=config.output_channels, keypoints=config.keypoints)
    if config.mixed_loss:
        net = SoftArgMaxHead(net, config.output_channels, dataset.get_input_size(),
                             coordinate_adjuster, config.softargmax_softmax_temperature_init)
    net = net.to(config.device, config.dtype)

    if config.load_checkpoint is not None:
        checkpoint = torch.load(config.load_checkpoint)
        net.load_state_dict(checkpoint['model_state_dict'])

    if config.mixed_loss:
        criterion = MixedLoss(config.one_hot_heatmap, config.heatmap_weight, config.keypoint_weight,
                              config.position_weight, config.orientation_weight,
                              config.theta1_weight, config.theta2_weight)
    else:
        criterion = nn.MSELoss()

    optimizer = optim.Adam(net.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    # scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=1)
    # scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=5, eta_min=0)
    # scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1)

    #######################################################################################
    # Resume
    start_epoch = config.start_epoch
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
        start_epoch = checkpoint['epoch'] + 1

    #######################################################################################
    # Train and Validate
    print('==> Training ..')

    metrics_calc_train = MetricsCalcKeypoints(run, coordinate_adjuster, config.mixed_loss, "train") \
        if config.keypoints else MetricsCalcRegression("train")
    metrics_calc_val = MetricsCalcKeypoints(run, coordinate_adjuster, config.mixed_loss, "val") \
        if config.keypoints else MetricsCalcRegression("val")
    for epoch in tqdm(range(start_epoch, config.start_epoch + config.epochs_num), desc="Epochs"):
        train_epoch(net, criterion, optimizer, train_loader, epoch, device=config.device, dtype=config.dtype,
                    wandb_run=run, metrics_calc=metrics_calc_train if not config.mixup else None)
        metrics_calc_train.log_epoch()

        val_epoch(net, criterion, val_loader, epoch, device=config.device, dtype=config.dtype,
                  wandb_run=run, metrics_calc=metrics_calc_val)
        val_epoch_loss = metrics_calc_val.log_epoch()

        # scheduler.step(val_epoch_loss)
        # scheduler.step()
        # run.log({"lr": scheduler.get_last_lr()[-1]})

        if config.save_checkpoint and epoch % config.checkpoint_per_epochs == 0:
            checkpoint_file = os.path.join(config.checkpoint_dir, f'epoch{epoch}.pth')
            checkpoint = {
                'model_state_dict': net.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'epoch': epoch
            }
            torch.save(checkpoint, checkpoint_file)
