import torch
import torch.nn as nn
import torch.nn.functional as F
import MinkowskiEngine as ME
from MinkowskiEngine import SparseTensor

from gessert.config.resnext_config import ResNeXtConfig
from gessert.models.common import initial_layer, truncated_normal_


class ResNeXtBlock(nn.Module):
    def __init__(self, in_channels, out_channels, bottleneck_size, stride, cardinality):
        super(ResNeXtBlock, self).__init__()
        self.cardinality = cardinality
        self.stride = stride
        self.increase_dim = out_channels > in_channels
        self.bottleneck_size = bottleneck_size

        assert self.stride in [1, 2]

        self.paths = nn.ModuleList()
        for i in range(cardinality):
            self.paths.append(nn.Sequential(
                nn.Conv3d(in_channels, bottleneck_size, kernel_size=1, stride=1, bias=False),
                nn.BatchNorm3d(bottleneck_size),
                nn.ReLU(inplace=True),
                nn.Conv3d(bottleneck_size, bottleneck_size, kernel_size=3, stride=stride, padding=1, bias=False),
                nn.BatchNorm3d(bottleneck_size),
                nn.ReLU(inplace=True)
            ))

        self.restore = nn.Conv3d(bottleneck_size * cardinality, out_channels, kernel_size=1, stride=1, bias=False)
        self.bn_restore = nn.BatchNorm3d(out_channels)

        if self.increase_dim or stride != 1:
            self.adjusted_input = nn.Sequential(
                nn.Conv3d(in_channels, in_channels, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm3d(in_channels),
                nn.ReLU(inplace=True),
                nn.Conv3d(in_channels, out_channels, kernel_size=1, stride=1, bias=False),
                nn.BatchNorm3d(out_channels)
            )
        else:
            self.adjusted_input = nn.Identity()

    def forward(self, x):
        paths_out = [path(x) for path in self.paths]
        out = torch.cat(paths_out, dim=1)
        out = self.restore(out)
        out = self.bn_restore(out)
        x = self.adjusted_input(x)
        out += x
        out = F.relu(out)
        return out


class ResNeXtGroupConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, bottleneck_size, stride, cardinality):
        super(ResNeXtGroupConvBlock, self).__init__()
        self.cardinality = cardinality
        self.stride = stride
        self.increase_dim = out_channels > in_channels
        self.bottleneck_size = bottleneck_size

        assert self.stride in [1, 2]

        self.conv1 = nn.Conv3d(in_channels, bottleneck_size * cardinality, kernel_size=1, stride=1, bias=False)
        self.bn1 = nn.BatchNorm3d(bottleneck_size * cardinality)

        self.conv2 = nn.Conv3d(bottleneck_size * cardinality, bottleneck_size * cardinality,
                               kernel_size=3, stride=stride, padding=1, groups=cardinality, bias=False)
        self.bn2 = nn.BatchNorm3d(bottleneck_size * cardinality)

        self.conv3 = nn.Conv3d(bottleneck_size * cardinality, out_channels, kernel_size=1, stride=1, bias=False)
        self.bn3 = nn.BatchNorm3d(out_channels)

        if self.increase_dim or stride != 1:
            self.adjusted_input = nn.Sequential(
                nn.Conv3d(in_channels, in_channels, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm3d(in_channels),
                nn.ReLU(inplace=True),
                nn.Conv3d(in_channels, out_channels, kernel_size=1, stride=1, bias=False),
                nn.BatchNorm3d(out_channels)
            )
        else:
            self.adjusted_input = nn.Identity()

    def forward(self, x):
        residual = self.adjusted_input(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = F.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = F.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        out += residual
        out = F.relu(out)
        return out


class SparseResNeXtBlock(nn.Module):
    def __init__(self, in_channels, out_channels, reduced_channels, stride, cardinality):
        super().__init__()
        
        self.conv1 = ME.MinkowskiConvolution(
            in_channels, reduced_channels, kernel_size=1, 
            stride=1, dimension=3)
        self.bn1 = ME.MinkowskiBatchNorm(reduced_channels)
        self.relu1 = ME.MinkowskiReLU(inplace=True)
        
        self.conv2 = ME.MinkowskiConvolution(
            reduced_channels, reduced_channels, kernel_size=3,
            stride=stride, dimension=3, groups=cardinality)
        self.bn2 = ME.MinkowskiBatchNorm(reduced_channels)
        self.relu2 = ME.MinkowskiReLU(inplace=True)
        
        self.conv3 = ME.MinkowskiConvolution(
            reduced_channels, out_channels, kernel_size=1,
            stride=1, dimension=3)
        self.bn3 = ME.MinkowskiBatchNorm(out_channels)
        
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                ME.MinkowskiConvolution(
                    in_channels, out_channels, kernel_size=1,
                    stride=stride, dimension=3),
                ME.MinkowskiBatchNorm(out_channels)
            )
        else:
            self.shortcut = None
            
        self.relu3 = ME.MinkowskiReLU(inplace=True)

    def forward(self, x):
        residual = self.shortcut(x) if self.shortcut else x
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu1(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu2(out)
        
        out = self.conv3(out)
        out = self.bn3(out)
        
        out += residual
        out = self.relu3(out)
        return out


class ResNeXt3D(nn.Module):
    def __init__(self, in_channels, out_num, config: ResNeXtConfig):
        super(ResNeXt3D, self).__init__()
        self.cardinality = config.cardinality

        block = ResNeXtGroupConvBlock if config.use_group_conv else ResNeXtBlock

        self.layers = nn.ModuleList()
        self.layers.append(initial_layer(in_channels))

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

        self.global_pool = nn.AdaptiveAvgPool3d(1)
        self.fc = nn.Linear(output_fm, out_num)

        self._initialize_weights()

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        x = self.global_pool(x)
        x = self.fc(x.view(x.size(0), -1))
        return x

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                truncated_normal_(m.weight, std=0.01)
            elif isinstance(m, nn.BatchNorm3d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                truncated_normal_(m.weight, std=0.01)
                nn.init.constant_(m.bias, 0)


class SparseResNeXt3D(nn.Module):
    def __init__(self, in_num, out_num, config):
        super().__init__()
        self.cardinality = config.cardinality
        
        # Initial convolution
        self.layers = nn.ModuleList([
            nn.Sequential(
                ME.MinkowskiConvolution(
                    in_num, 64, kernel_size=7, 
                    stride=2, dimension=3),
                ME.MinkowskiBatchNorm(64),
                ME.MinkowskiReLU(inplace=True),
                ME.MinkowskiMaxPooling(
                    kernel_size=3, stride=2, dimension=3)
            )
        ])
        
        # Add ResNeXt stages
        output_fm = 64
        for i, num_blocks in enumerate(config.num_blocks):
            if i > 0:
                output_fm *= 2
            reduced_fm = output_fm // 2
            
            for j in range(num_blocks):
                block_stride = 2 if j == 0 and i > 0 else 1
                self.layers.append(
                    SparseResNeXtBlock(
                        output_fm // 2 if j == 0 else output_fm,
                        output_fm, reduced_fm, block_stride,
                        self.cardinality
                    )
                )
        
        self.global_pool = ME.MinkowskiGlobalMaxPooling()
        self.fc = ME.MinkowskiLinear(output_fm, out_num)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        x = self.global_pool(x)
        x = self.fc(x)
        return x.F


if __name__ == '__main__':
    from utils.util import measure_inference_time
    measure_inference_time(ResNeXt3D(1, 8, ResNeXtConfig()))

    import torchsummary
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    model = ResNeXt3D(1, 8, ResNeXtConfig())
    model.to(device)
    torchsummary.summary(model, (1, 32, 88, 144))

    # Create random sparse input
    coords = torch.randint(0, 32, (1000, 4), dtype=torch.int32, device=device)
    feats = torch.randn(1000, 1, device=device)
    x = ME.SparseTensor(feats, coords)
    
    sparse_model = SparseResNeXt3D(1, 8, ResNeXtConfig())
    sparse_model.to(device)
    
    # Test forward pass
    with torch.no_grad():
        out = sparse_model(x)
        print(f"Output shape: {out.shape}")
