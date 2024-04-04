from models import Pseudo3DResNet
import torch
import makepath
from datasets.stl_keypoints_dataset_v2 import STLBoundingBoxDataset
import numpy as np
from utils.vis_util import visualize_volume_with_bounding_boxes


def transform(volume, keypoints, config):
    volume_old_shape = volume.shape
    volume = synthetic_to_real(
        volume, config.remove_bright_voxels, config.signal_loss_depthwise, config.gaussian_noise, config.speckle_noise,
        config.rescale_to_oct, rescale_target_resolution=config.input_size)
    keypoints = rescale_keypoints(keypoints, np.array((0, 0, 0)), volume_old_shape, volume.shape)

    if config.random_flip:
        volume, keypoints = flip_volume_and_keypoints(volume, keypoints)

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

data_path = 'D:\\UofT\\code libs\\pose\\CAD Data\\Exported Data\\Test Samples 3'

train_data = STLBoundingBoxDataset(data_path, resize_to_cube=False) #size=(162, 101, 243)

example = train_data[0]
example_vol = torch.tensor(example[0], dtype=torch.float32).to('cuda')
example_label = torch.tensor(example[1], dtype=torch.float32).to('cuda')

visualize_volume_with_bounding_boxes(example[0], example[1])

'''
print(example_vol.shape)
print(example_label.shape)

pseudo3d = Pseudo3DResNet(28, 3)
pseudo3d.to('cuda')

# Unsqueeze to add channel and batch dims
example_vol = torch.unsqueeze(example_vol, dim=0)
example_vol = torch.unsqueeze(example_vol, dim=0)
out_tensor = pseudo3d(example_vol)
print(out_tensor.shape)
'''