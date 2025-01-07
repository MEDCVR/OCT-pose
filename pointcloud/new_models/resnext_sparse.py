import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass, field
import numpy as np
import MinkowskiEngine as ME

def initial_layer(in_channels):
    return nn.Sequential(
        ME.MinkowskiConvolution(in_channels, 48, kernel_size=3, stride=1, bias=False, dimension=3),
        ME.MinkowskiBatchNorm(48),
        ME.MinkowskiReLU(inplace=True),
        ME.MinkowskiConvolution(48, 64, kernel_size=3, stride=2, bias=False, dimension=3),
        ME.MinkowskiBatchNorm(64),
        ME.MinkowskiReLU(inplace=True),
        ME.MinkowskiConvolution(64, 64, kernel_size=3, stride=1, bias=False, dimension=3),
        ME.MinkowskiBatchNorm(64),
        ME.MinkowskiReLU(inplace=True),
        ME.MinkowskiConvolution(64, 64, kernel_size=3, stride=1, bias=False, dimension=3),
        ME.MinkowskiBatchNorm(64),
        ME.MinkowskiReLU(inplace=True),
        ME.MinkowskiConvolution(64, 64, kernel_size=3, stride=1, bias=False, dimension=3),
        ME.MinkowskiBatchNorm(64),
        ME.MinkowskiReLU(inplace=True)
    )

def truncated_normal_(tensor, mean=0.0, std=0.01):
    with torch.no_grad():
        size = tensor.shape
        tmp = tensor.new_empty(size + (4,)).normal_()
        valid = (tmp < 2) & (tmp > -2)
        ind = valid.max(-1, keepdim=True)[1]
        tensor.data.copy_(tmp.gather(-1, ind).squeeze(-1))
        tensor.data.mul_(std).add_(mean)

@dataclass(frozen=True)
class ResNeXtConfig:
    # Defines number of modules and blocks per module
    ResNeXt3D_Size: np.ndarray = field(default_factory=lambda: np.array([4, 5]))
    # Defines the stride that is used at the beginning of each module
    ResNeXt3D_Stride: np.ndarray = field(default_factory=lambda: np.array([2, 2]))
    # Defines the base number of feature maps
    ResNeXt3D_FM: int = 64
    # Defines the base number of feature maps for the bottleneck
    ResNeXt3D_Red_FM: int = 12
    # Cardinality, see paper for details
    cardinality: int = 16
    # Whether to use group convolutions
    use_group_conv: bool = True

    @property
    def num_blocks(self):
        """For compatibility with sparse model"""
        return self.ResNeXt3D_Size

class SparseResNeXtBlock(ME.MinkowskiNetwork):
    def __init__(self, in_channels, out_channels, bottleneck_size, stride, cardinality):
        super(SparseResNeXtBlock, self).__init__(3)
        self.cardinality = cardinality
        self.stride = stride
        self.increase_dim = out_channels > in_channels
        self.bottleneck_size = bottleneck_size

        assert self.stride in [1, 2]

        self.paths = nn.ModuleList()
        for i in range(cardinality):
            self.paths.append(nn.Sequential(
                ME.MinkowskiConvolution(in_channels, bottleneck_size, kernel_size=1, stride=1, bias=False, dimension=3),
                ME.MinkowskiBatchNorm(bottleneck_size),
                ME.MinkowskiReLU(inplace=True),
                ME.MinkowskiConvolution(bottleneck_size, bottleneck_size, kernel_size=3, stride=stride, bias=False, dimension=3),
                ME.MinkowskiBatchNorm(bottleneck_size),
                ME.MinkowskiReLU(inplace=True)
            ))

        self.restore = ME.MinkowskiConvolution(bottleneck_size * cardinality, out_channels, kernel_size=1, stride=1, bias=False, dimension=3)
        self.bn_restore = ME.MinkowskiBatchNorm(out_channels)

        if self.increase_dim or stride != 1:
            self.adjusted_input = nn.Sequential(
                ME.MinkowskiConvolution(in_channels, in_channels, kernel_size=3, stride=2, bias=False, dimension=3),
                ME.MinkowskiBatchNorm(in_channels),
                ME.MinkowskiReLU(inplace=True),
                ME.MinkowskiConvolution(in_channels, out_channels, kernel_size=1, stride=1, bias=False, dimension=3),
                ME.MinkowskiBatchNorm(out_channels)
            )
        else:
            self.adjusted_input = nn.Identity()

    def forward(self, x):
        paths_out = [path(x) for path in self.paths]
        out = ME.cat(paths_out)
        out = self.restore(out)
        out = self.bn_restore(out)
        x_res = self.adjusted_input(x)
        out = out + x_res
        out = ME.MinkowskiReLU(inplace=True)(out)
        return out

class SparseResNeXtGroupConvBlock(ME.MinkowskiNetwork):
    def __init__(self, in_channels, out_channels, bottleneck_size, stride, cardinality):
        super(SparseResNeXtGroupConvBlock, self).__init__(3)
        self.cardinality = cardinality
        self.stride = stride
        self.increase_dim = out_channels > in_channels
        self.bottleneck_size = bottleneck_size

        assert self.stride in [1, 2]

        self.conv1 = ME.MinkowskiConvolution(in_channels, bottleneck_size * cardinality, kernel_size=1, stride=1, bias=False, dimension=3)
        self.bn1 = ME.MinkowskiBatchNorm(bottleneck_size * cardinality)

        self.conv2 = ME.MinkowskiConvolution(
            bottleneck_size * cardinality,
            bottleneck_size * cardinality,
            kernel_size=3,
            stride=stride,
            bias=False,
            dimension=3
        )

        self.bn2 = ME.MinkowskiBatchNorm(bottleneck_size * cardinality)

        self.conv3 = ME.MinkowskiConvolution(bottleneck_size * cardinality, out_channels, kernel_size=1, stride=1, bias=False, dimension=3)
        self.bn3 = ME.MinkowskiBatchNorm(out_channels)

        if self.increase_dim or stride != 1:
            self.adjusted_input = nn.Sequential(
                ME.MinkowskiConvolution(in_channels, in_channels, kernel_size=3, stride=2, bias=False, dimension=3),
                ME.MinkowskiBatchNorm(in_channels),
                ME.MinkowskiReLU(inplace=True),
                ME.MinkowskiConvolution(in_channels, out_channels, kernel_size=1, stride=1, bias=False, dimension=3),
                ME.MinkowskiBatchNorm(out_channels)
            )
        else:
            self.adjusted_input = nn.Identity()

    def forward(self, x):
        residual = self.adjusted_input(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = ME.MinkowskiReLU(inplace=True)(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = ME.MinkowskiReLU(inplace=True)(out)

        out = self.conv3(out)
        out = self.bn3(out)

        out = out + residual
        out = ME.MinkowskiReLU(inplace=True)(out)
        return out

class SparseResNeXt3D(ME.MinkowskiNetwork):
    def __init__(self, in_num, out_num, config = ResNeXtConfig()):
        super(SparseResNeXt3D, self).__init__(3)
        self.cardinality = config.cardinality

        block = SparseResNeXtGroupConvBlock if config.use_group_conv else SparseResNeXtBlock

        self.layers = nn.ModuleList()
        self.layers.append(initial_layer(in_num))

        output_fm = config.ResNeXt3D_FM
        reduced_fm = config.ResNeXt3D_Red_FM
        for i in range(len(config.ResNeXt3D_Size)):
            for j in range(config.ResNeXt3D_Size[i]):
                if j == 0:
                    output_fm *= 2
                    reduced_fm *= 2
                    block_stride = config.ResNeXt3D_Stride[i]
                else:
                    block_stride = 1
                self.layers.append(block(
                    output_fm // 2 if j == 0 else output_fm, output_fm, reduced_fm, block_stride, self.cardinality
                ))

        self.global_pool = ME.MinkowskiGlobalAvgPooling()
        self.fc = nn.Linear(output_fm, out_num)

        self._initialize_weights()

    def forward(self, x):
        sparse_x = x
        for layer in self.layers:
            sparse_x = layer(sparse_x)
        pooled = self.global_pool(sparse_x)
        return self.fc(pooled.F.squeeze(1))

    def _initialize_weights(self):
         for m in self.modules():
            if isinstance(m, ME.MinkowskiConvolution):
                truncated_normal_(m.kernel, std=0.01)
            elif isinstance(m, ME.MinkowskiBatchNorm):
                nn.init.constant_(m.bn.weight, 1)
                nn.init.constant_(m.bn.bias, 0)
            elif isinstance(m, nn.Linear):
                truncated_normal_(m.weight, std=0.01)
                nn.init.constant_(m.bias, 0)

if __name__ == '__main__':
    from time import time

    config = ResNeXtConfig()
    sparse_model = SparseResNeXt3D(1, 8, config)

    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    sparse_model.to(device)

    # Dummy input data with the specified volume shape
    B = 2
    C = 1
    D, H, W = 28, 288, 323
    num_points = 5000  # Example number of sparse points, adjust as needed

    coords_x = torch.randint(0, D, (B, num_points, 1)).float()
    coords_y = torch.randint(0, H, (B, num_points, 1)).float()
    coords_z = torch.randint(0, W, (B, num_points, 1)).float()
    coords = torch.cat((coords_x, coords_y, coords_z), dim=-1)

    # Add batch index
    coords_batch = torch.arange(B).unsqueeze(-1).unsqueeze(-1).repeat(1, num_points, 1).float()
    coords = torch.cat((coords_batch, coords), dim=-1)

    coords = coords.view(-1, 4).int()
    feats = torch.randn(B * num_points, C)

    sparse_input = (coords.to(device), feats.to(device))

    # Inference time measurement
    sparse_model.eval()
    with torch.no_grad():
        start_time = time()
        output = sparse_model(sparse_input)
        end_time = time()
    inference_time = end_time - start_time
    print(f"Sparse Inference Time: {inference_time:.4f} seconds")
    print(f"Sparse Output shape: {output.shape}")

    # Note: torchsummary doesn't directly support MinkowskiEngine models.
    # You can use ME.summary(sparse_model, sparse_input) if needed for debugging.
    # ME.summary(sparse_model, sparse_input)