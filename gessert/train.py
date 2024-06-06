import os
from dataclasses import dataclass, asdict
from functools import partial

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import wandb
from torch.utils.data import DataLoader
from tqdm import tqdm

from datasets.real_dataset import RealDataset
from datasets.stl_keypoints_dataset_v3 import STLKeypointsDatasetV3
from datasets.util import uniform_split
from gessert.config.base_config import BaseConfig
from gessert.models.inception import Inception3D
from gessert.models.resnext import ResNeXt3D
from keypoints.keypoint_calculations import calc_targets_np
from lib.metrics import MetricsCalcRegression, ResultsCollector, write_results_csv
from lib.solver import train_epoch, val_epoch, test_epoch
from utils.augmentation import RandomFlip, RandomShift, RandomIntensity, RandomContrast, RandomOcclusion
from utils.preprocessing import synthetic_to_real
from utils.util import rescale_keypoints, pad_volume_until_divisible_by


def transform_regression(volume, keypoints, volume_path, config, augmentations):
    volume_old_shape = volume.shape  # (249, 154, 373) for synthetic data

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

    # Inception/ResNeXt requires the input volume size to be divisible by 8
    volume = pad_volume_until_divisible_by(volume, 8)
    volume = volume[np.newaxis, :]

    position, orientation, theta1, theta2 = calc_targets_np(keypoints)

    target = np.zeros(8, dtype=np.float64)
    target[:3] = position / volume.shape[-3:]  # normalized [[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]]
    target[3:6] = orientation  # already normalized unit vector
    target[6] = theta1 / 90.0  # normalized [-1.0, 1.0]
    target[7] = theta2 / 90.0  # normalized [0.0, 1.0]

    return torch.from_numpy(volume), target, {
        "keypoints": keypoints,
        "position": position,
        "orientation": orientation,
        "theta1": theta1,
        "theta2": theta2,
        "volume_size": volume.shape[-3:],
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
        name=f"{config.model_type} {config.date_time}",
        config=asdict(config),
        tags=["Gessert"],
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
        dataset = RealDataset(config.data_root, labels_dir="all")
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

    train_set.dataset.transform = partial(transform_regression, config=config, augmentations=augmentations)
    val_set.dataset.transform = partial(transform_regression, config=config, augmentations=[])

    train_loader = DataLoader(train_set, batch_size=config.batch_size,
                              shuffle=True, num_workers=config.loader_num_workers)
    val_loader = DataLoader(val_set, batch_size=config.batch_size,
                            shuffle=False, num_workers=config.loader_num_workers)

    #######################################################################################
    # Model, criterion and optimizer
    print('==> Constructing model ..')

    if config.model_type == 'inception':
        net = Inception3D(1, 8, config.model_config)
    elif config.model_type == 'resnext':
        net = ResNeXt3D(1, 8, config.model_config)
    else:
        raise ValueError(f"Invalid model type: {config.model_type}")
    net = net.to(config.device, config.dtype)

    if config.load_checkpoint is not None:
        checkpoint = torch.load(config.load_checkpoint)
        net.load_state_dict(checkpoint['model_state_dict'])

    criterion = nn.MSELoss()

    optimizer = optim.Adam(net.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    # scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=15)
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

    metrics_calc_train = MetricsCalcRegression(run, "train")
    metrics_calc_val = MetricsCalcRegression(run, "val")
    for epoch in tqdm(range(start_epoch, config.start_epoch + config.epochs_num), desc="Epochs"):
        train_epoch(net, criterion, optimizer, train_loader, device=config.device, dtype=config.dtype,
                    logger=metrics_calc_train)
        metrics_calc_train.log_epoch()

        val_epoch(net, criterion, val_loader, device=config.device, dtype=config.dtype,
                  logger=metrics_calc_val)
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

    #######################################################################################
    # Test
    print('==> Testing ..')

    # Training Set (Fitting)
    print('==> Testing on Training Set ..')
    collector = ResultsCollector(keypoints=False)
    test_epoch(net, train_loader, collector, device=config.device, dtype=config.dtype)
    write_results_csv(collector, os.path.join(config.checkpoint_dir, 'results_train_set.csv'))

    # Validation Set (Generalization)
    print('==> Testing on Validation Set ..')
    collector = ResultsCollector(keypoints=False)
    test_epoch(net, val_loader, collector, device=config.device, dtype=config.dtype)
    write_results_csv(collector, os.path.join(config.checkpoint_dir, 'results_test_set.csv'))

    print('==> All done.')
