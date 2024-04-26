import models
import torch
from torch.utils.data import DataLoader
#import makepath
from datasets.stl_keypoints_dataset_v2 import STLBoundingBoxDataset
import numpy as np
from utils.vis_util import visualize_tensor_volume_with_bounding_boxes
from utils.preprocessing import synthetic_to_real, flip_volume_and_keypoints
from utils.util import pad_volume_until_divisible_by, rescale_keypoints
from config import BoxConfig
from utils.labels_util import keypoints_to_parameterized_box
from math import acos, degrees
from functools import partial
from trainer import Trainer
import torch.nn.functional as F


def transform(volume, keypoints, keypoints_mm, box_points, config, is3DResNet=False):
    #volume_old_shape = volume.shape
    volume = synthetic_to_real(
        volume, config.remove_bright_voxels, config.signal_loss_depthwise, config.gaussian_noise, config.speckle_noise,
        config.rescale_to_oct, rescale_target_resolution=config.input_size)
    #keypoints = rescale_keypoints(keypoints, np.array((0, 0, 0)), volume_old_shape, volume.shape)

    if config.random_flip:
        volume, keypoints = flip_volume_and_keypoints(volume, keypoints)

    # Convert volume to tensor and set to device
    volume = torch.tensor(volume, dtype=config.dtype)
    # Add padding to volume along depth dim (only for 3D ResNet)
    if is3DResNet:
        padding = torch.zeros((14, 56, 56))
        volume = torch.concatenate((padding, volume, padding), dim=0)
        keypoints[:, 0] = keypoints[:, 0] + 14
        box_points[:, 0] = box_points[:, 0] + 14
        keypoints_mm[:, 0] = keypoints_mm[:, 0] + 14*(config.physical_volume_shape[0]/config.voxel_volume_shape[0])
    # Add channel dimension
    volume = torch.unsqueeze(volume, dim=0)

    # Process keypoints to get parameterized bounding box
    #param_box = keypoints_to_parameterized_box(keypoints)
    target = keypoints.flatten()
    target = torch.tensor(target, dtype=config.dtype)

    # Calculate the "extra" parameters
    position = keypoints_mm[0, :]
    l0 = keypoints_mm[1, :] - keypoints_mm[0, :]
    l1 = keypoints_mm[3, :] - keypoints_mm[2, :]
    l2 = keypoints_mm[5, :] - keypoints_mm[4, :]
    orientation = (l0)/np.linalg.norm(l0)
    theta1 = degrees(acos(np.dot(l0, l1)/(np.linalg.norm(l0)*np.linalg.norm(l1))))
    theta2 = degrees(acos(np.dot(l1, l2)/(np.linalg.norm(l1)*np.linalg.norm(l2))))
    if theta1 > 90:
        theta1 = 180 - theta1


    return {"volume" : volume.to(config.device), 
            "target" : target.to(config.device),
            "box points": box_points, 
            "position": position,
            "orientation": orientation,
            "theta1": theta1,
            "theta2": theta2,
    }

def uniform_split(dataset, validation_size, corrupt_indices=None):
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

    train_dataset = torch.utils.data.Subset(dataset, train_indices)
    val_dataset = torch.utils.data.Subset(dataset, val_indices)

    return train_dataset, val_dataset


if __name__=='__main__':
    config = BoxConfig()

    # Load data
    box_transform = partial(transform, config=config, is3DResNet=False)
    dataset = STLBoundingBoxDataset(config.data_root, size=(55, 55, 55), resize_to_cube=False, transform=box_transform) #size=(162, 101, 243)
    train_data, val_data = uniform_split(dataset, config.val_split)
    train_loader = DataLoader(train_data, batch_size=config.batch_size, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=config.batch_size, shuffle=True)


    example = train_data[0]
    visualize_tensor_volume_with_bounding_boxes(example['volume'], example['box points'])

    # Some prints
    print('Device:', config.device)
    print('Train Data Size:', len(train_data))
    print('Valid Data Size:', len(val_data))
    print('Volume shape:', example['volume'].shape)

    layers = models.get_resnet_layers('34')
    resblock = models.Contracting_Block
    model = models.ResNet3D(resblock, layers, num_classes=6*config.num_boxes)
    model.to(config.device)
    model.train()

    # Train the network...
    optimizer = torch.optim.Adam(params=model.parameters(), lr=config.lr)
    criterion = torch.nn.SmoothL1Loss()
    trainer = Trainer(config, model, optimizer, criterion, check_metrics=True)
    trainer.train(train_loader, train_data, val_loader, val_data, 'ResNet34_ContrBlock')
