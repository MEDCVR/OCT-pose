from models import Pseudo3DResNet
import torch
import makepath
from datasets.stl_keypoints_dataset_v2 import STLBoundingBoxDataset
import numpy as np
from utils.vis_util import visualize_volume_with_bounding_boxes
from utils.preprocessing import synthetic_to_real, flip_volume_and_keypoints
from utils.util import pad_volume_until_divisible_by, rescale_keypoints
from config import BaseConfig
from utils.labels_util import keypoints_to_parameterized_box
import math
from functools import partial

def transform(volume, keypoints, config):
    volume_old_shape = volume.shape
    volume = synthetic_to_real(
        volume, config.remove_bright_voxels, config.signal_loss_depthwise, config.gaussian_noise, config.speckle_noise,
        config.rescale_to_oct, rescale_target_resolution=config.input_size)
    keypoints = rescale_keypoints(keypoints, np.array((0, 0, 0)), volume_old_shape, volume.shape)

    if config.random_flip:
        volume, keypoints = flip_volume_and_keypoints(volume, keypoints)

    # Convert volume to tensor and set to device
    volume = torch.tensor(volume, dtype=config.dtype).to(config.device)
    # Add channel dimension
    volume = torch.unsqueeze(volume, dim=0)

    # Process keypoints to get parameterized bounding box
    param_box = keypoints_to_parameterized_box(keypoints)
    target = param_box.flatten()
    target = torch.tensor(target, dtype=config.dtype).to(config.device)

    # Calculate the "extra" parameters
    position = keypoints[0]
    orientation = param_box[1]
    theta1 = math.acos(np.dot(orientation, param_box[3])/(np.linalg.norm(orientation)*np.linalg.norm(param_box[3])))
    theta2 = math.acos(np.dot(param_box[5], param_box[3])/(np.linalg.norm(param_box[5])*np.linalg.norm(param_box[3])))

    return volume, target, {
        "position": position,
        "orientation": orientation,
        "theta1": theta1,
        "theta2": theta2,
    }

data_path = 'D:\\UofT\\code libs\\pose\\CAD Data\\Exported Data\\Test Samples 3'

config = BaseConfig()

box_transform = partial(transform, config=config)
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