import torch
import torch.nn as nn
import torch.nn.functional as F

from gessert.config.inception_config import InceptionConfig
from gessert.models.common import initial_layer, truncated_normal_


class InceptionBlock(nn.Module):
    def __init__(self, in_channels, inception_dims, stride, scale):
        super(InceptionBlock, self).__init__()
        self.scale = scale
        self.stride = stride
        assert self.stride in [1, 2]

        self.conv1x1x1_1 = nn.Sequential(
            nn.Conv3d(in_channels, inception_dims[0], kernel_size=1, stride=stride, bias=False),
            nn.BatchNorm3d(inception_dims[0]),
            nn.ReLU(inplace=True)
        )

        self.conv1x1x1_2 = nn.Sequential(
            nn.Conv3d(in_channels, inception_dims[1], kernel_size=1, bias=False),
            nn.BatchNorm3d(inception_dims[1]),
            nn.ReLU(inplace=True)
        )
        self.conv3x3x3_2 = nn.Sequential(
            nn.Conv3d(inception_dims[1], inception_dims[2], kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm3d(inception_dims[2]),
            nn.ReLU(inplace=True)
        )

        self.conv1x1x1_3 = nn.Sequential(
            nn.Conv3d(in_channels, inception_dims[3], kernel_size=1, bias=False),
            nn.BatchNorm3d(inception_dims[3]),
            nn.ReLU(inplace=True)
        )
        self.conv3x3x3_3_1 = nn.Sequential(
            nn.Conv3d(inception_dims[3], inception_dims[4], kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(inception_dims[4]),
            nn.ReLU(inplace=True)
        )
        self.conv3x3x3_3_2 = nn.Sequential(
            nn.Conv3d(inception_dims[4], inception_dims[4], kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm3d(inception_dims[4]),
            nn.ReLU(inplace=True)
        )

        total_output_channels = inception_dims[0] + inception_dims[2] + inception_dims[4]
        if stride == 1:
            self.adjusted_input = nn.Sequential(
                nn.Conv3d(in_channels, total_output_channels, kernel_size=1, stride=1, bias=False),
                nn.BatchNorm3d(total_output_channels)
            )
        else:
            self.adjusted_input = nn.Sequential(
                nn.Conv3d(in_channels, in_channels, kernel_size=3, stride=stride, padding=1, bias=False),
                nn.BatchNorm3d(in_channels),
                nn.ReLU(inplace=True),
                nn.Conv3d(in_channels, total_output_channels, kernel_size=1, stride=1, bias=False),
                nn.BatchNorm3d(total_output_channels),
            )

    def forward(self, x):
        conv1x1x1_1 = self.conv1x1x1_1(x)
        conv3x3x3_2 = self.conv3x3x3_2(self.conv1x1x1_2(x))
        conv3x3x3_3_2 = self.conv3x3x3_3_2(self.conv3x3x3_3_1(self.conv1x1x1_3(x)))

        output = torch.cat([conv1x1x1_1, conv3x3x3_2, conv3x3x3_3_2], dim=1)

        x = self.adjusted_input(x)
        output = self.scale * output + x
        output = F.relu(output)

        return output


class InceptionModule(nn.Module):
    def __init__(self, in_channels, num_inception_blocks, inception_dims, inception_block_scale, module_scale):
        super(InceptionModule, self).__init__()
        self.residual_scale = module_scale

        self.layers = nn.ModuleList()

        self.layers.append(InceptionBlock(
            in_channels=in_channels,
            inception_dims=inception_dims,
            stride=2,
            scale=inception_block_scale
        ))

        total_output_channels = inception_dims[0] + inception_dims[2] + inception_dims[4]
        for j in range(num_inception_blocks):
            self.layers.append(InceptionBlock(
                in_channels=total_output_channels,
                inception_dims=inception_dims,
                stride=1,
                scale=inception_block_scale
            ))

        self.residual = nn.Sequential(
            nn.Conv3d(in_channels, in_channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm3d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(in_channels, total_output_channels, kernel_size=1, stride=1, bias=False),
            nn.BatchNorm3d(total_output_channels),
        )

    def forward(self, x):
        residual = self.residual(x)
        for layer in self.layers:
            x = layer(x)
        return x * self.residual_scale + residual


class Inception3D(nn.Module):
    def __init__(self, in_channels, out_num, config: InceptionConfig):
        super(Inception3D, self).__init__()

        self.layers = nn.ModuleList()
        self.layers.append(initial_layer(in_channels))

        for i in range(len(config.num_inception_blocks)):
            self.layers.append(InceptionModule(
                in_channels=64 if i == 0 else config.inception_dims[i - 1][0] +
                                              config.inception_dims[i - 1][2] +
                                              config.inception_dims[i - 1][4],
                num_inception_blocks=config.num_inception_blocks[i],
                inception_dims=config.inception_dims[i],
                inception_block_scale=config.inception_block_scale,
                module_scale=config.module_scale
            ))

        self.global_pool = nn.AdaptiveAvgPool3d(1)
        self.fc = nn.Linear(config.inception_dims[-1][0] +
                            config.inception_dims[-1][2] +
                            config.inception_dims[-1][4],
                            out_num)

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
    measure_inference_time(Inception3D(1, 8, InceptionConfig()))

    # import torchsummary
    # device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    # model = Inception3D(1, 8, InceptionConfig())
    # model.to(device)
    # torchsummary.summary(model, (1, 32, 88, 144))
