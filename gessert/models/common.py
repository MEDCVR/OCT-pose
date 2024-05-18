import torch
import torch.nn as nn


def initial_layer(in_channels):
    return nn.Sequential(
        nn.Conv3d(in_channels, 48, kernel_size=3, stride=1, padding=1, bias=False),
        nn.BatchNorm3d(48),
        nn.ReLU(inplace=True),
        nn.Conv3d(48, 64, kernel_size=3, stride=2, padding=1, bias=False),
        nn.BatchNorm3d(64),
        nn.ReLU(inplace=True),
        nn.Conv3d(64, 64, kernel_size=3, stride=1, padding=1, bias=False),
        nn.BatchNorm3d(64),
        nn.ReLU(inplace=True),
        nn.Conv3d(64, 64, kernel_size=3, stride=1, padding=1, bias=False),
        nn.BatchNorm3d(64),
        nn.ReLU(inplace=True),
        nn.Conv3d(64, 64, kernel_size=3, stride=1, padding=1, bias=False),
        nn.BatchNorm3d(64),
        nn.ReLU(inplace=True)
    )


def truncated_normal_(tensor, mean=0.0, std=0.01):
    with torch.no_grad():
        size = tensor.shape
        tmp = tensor.new_empty(size + (4,)).normal_()
        valid = (tmp < 2) & (tmp > -2)
        ind = valid.max(-1, keepdim=True)[1]
        tensor.data.copy_(tmp.gather(-1, ind).squeeze(-1))
        tensor.data.mul_(std).add_(mean)
