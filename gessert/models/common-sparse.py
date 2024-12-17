import torch
import torch.nn as nn
import MinkowskiEngine as ME

def initial_layer(in_channels):
    """Initial sparse convolution layers"""
    return nn.Sequential(
        ME.MinkowskiConvolution(
            in_channels, 48, kernel_size=3, 
            stride=1, dimension=3),
        ME.MinkowskiBatchNorm(48),
        ME.MinkowskiReLU(inplace=True),
        
        ME.MinkowskiConvolution(
            48, 64, kernel_size=3, 
            stride=2, dimension=3),
        ME.MinkowskiBatchNorm(64),
        ME.MinkowskiReLU(inplace=True),
        
        ME.MinkowskiConvolution(
            64, 64, kernel_size=3, 
            stride=1, dimension=3),
        ME.MinkowskiBatchNorm(64),
        ME.MinkowskiReLU(inplace=True),
        
        ME.MinkowskiConvolution(
            64, 64, kernel_size=3, 
            stride=1, dimension=3),
        ME.MinkowskiBatchNorm(64),
        ME.MinkowskiReLU(inplace=True),
        
        ME.MinkowskiConvolution(
            64, 64, kernel_size=3, 
            stride=1, dimension=3),
        ME.MinkowskiBatchNorm(64),
        ME.MinkowskiReLU(inplace=True)
    )

def truncated_normal_(tensor, mean=0.0, std=0.01):
    """Initialize weights using truncated normal distribution"""
    with torch.no_grad():
        size = tensor.shape
        tmp = tensor.new_empty(size + (4,)).normal_()
        valid = (tmp < 2) & (tmp > -2)
        ind = valid.max(-1, keepdim=True)[1]
        tensor.data.copy_(tmp.gather(-1, ind).squeeze(-1))
        tensor.data.mul_(std).add_(mean)

def initialize_me_weights(module):
    """Initialize weights for MinkowskiEngine modules"""
    if isinstance(module, ME.MinkowskiConvolution):
        truncated_normal_(module.kernel, std=0.01)
    elif isinstance(module, ME.MinkowskiBatchNorm):
        nn.init.constant_(module.bn.weight, 1)
        nn.init.constant_(module.bn.bias, 0)
    elif isinstance(module, ME.MinkowskiLinear):
        truncated_normal_(module.linear.weight, std=0.01)
        if module.linear.bias is not None:
            nn.init.constant_(module.linear.bias, 0)