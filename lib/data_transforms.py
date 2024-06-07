import os

import numpy as np
import torch

from keypoints.keypoint_calculations import calc_targets_np
from utils.preprocessing import synthetic_to_real
from utils.util import pad_volume_until_divisible_by, rescale_keypoints
from v2v_pose_net.src.coordinate_adjuster import CoordinateAdjuster
from v2v_pose_net.src.v2v_util import generate_heatmap, generate_heatmap_onehot, TensorDict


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


def transform_regression(volume, keypoints, volume_path, config, augmentations):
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

    # V2V/Inception/ResNeXt requires the input volume size to be divisible by 8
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
