import torch
import torch.nn as nn
import torch.nn.functional as F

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
        volume_size = torch.tensor(x.shape[-3:], dtype=x.dtype, device=x.device)

        for layer in self.layers:
            x = layer(x)
        x = self.global_pool(x)
        x = self.fc(x.view(x.size(0), -1))

        position = F.sigmoid(x[:, :3]) * volume_size  # position must be within the volume
        orientation = F.normalize(x[:, 3:6], p=2, dim=-1)  # orientation is a normalized vector
        theta1 = F.tanh(x[:, 6]) * 90.0  # angle must be within range [-90, 90]
        theta2 = F.sigmoid(x[:, 7]) * 90.0  # angle must be within range [0, 90]
        x = torch.cat([position, orientation, theta1.unsqueeze(1), theta2.unsqueeze(1)], dim=1)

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


if __name__ == '__main__':
    from utils.util import measure_inference_time
    measure_inference_time(ResNeXt3D(1, 8, ResNeXtConfig()))

    # import torchsummary
    # device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    # model = ResNeXt3D(1, 8, ResNeXtConfig())
    # model.to(device)
    # torchsummary.summary(model, (1, 32, 88, 144))
