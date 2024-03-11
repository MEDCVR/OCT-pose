import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from keypoints.keypoint_calculations import calc_targets


class VolumetricSoftmax(nn.Module):
    """
    Differentiable argmax in 3D space
    ref: https://gist.github.com/jeasinema/1cba9b40451236ba2cfb507687e08834

    x: (N, C, X, Y, Z)
    out: (N, C, 3)
    """

    def __init__(self, channels: int, sizes: tuple[int, int, int]):
        super(VolumetricSoftmax, self).__init__()
        self.channel = channels
        self.x_size, self.y_size, self.z_size = sizes[0], sizes[1], sizes[2]
        self.volume_size = self.x_size * self.y_size * self.z_size

        pos_x, pos_y, pos_z = np.meshgrid(
            np.arange(self.x_size), np.arange(self.y_size), np.arange(self.z_size), indexing='ij')

        pos_x = torch.from_numpy(pos_x.reshape((-1))).float()
        pos_y = torch.from_numpy(pos_y.reshape((-1))).float()
        pos_z = torch.from_numpy(pos_z.reshape((-1))).float()

        self.register_buffer('pos_x', pos_x)
        self.register_buffer('pos_y', pos_y)
        self.register_buffer('pos_z', pos_z)

    def forward(self, x):
        x = x.view(-1, self.volume_size)
        p = F.softmax(x, dim=1)

        expected_x = torch.sum(self.pos_x * p, dim=1, keepdim=True)
        expected_y = torch.sum(self.pos_y * p, dim=1, keepdim=True)
        expected_z = torch.sum(self.pos_z * p, dim=1, keepdim=True)

        expected_xyz = torch.cat([expected_x, expected_y, expected_z], 1)
        out = expected_xyz.view(-1, self.channel, 3)

        return out


class VolumetricSoftmaxWrapper(nn.Module):
    def __init__(self, model: nn.Module, out_channels: int, output_size: int):
        super(VolumetricSoftmaxWrapper, self).__init__()
        self.model = model
        self.spatial_softmax = VolumetricSoftmax(out_channels, (output_size, output_size, output_size))

    def forward(self, x):
        heatmap = self.model(x)
        keypoints = self.spatial_softmax(heatmap)
        position, orientation, theta1, theta2 = calc_targets(keypoints)

        output = {
            'heatmap': heatmap,
            'keypoints': keypoints,
            'position': position,
            'orientation': orientation,
            'theta1': theta1,
            'theta2': theta2,
        }

        return output
