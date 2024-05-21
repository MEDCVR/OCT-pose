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


if __name__ == '__main__':
    import torch.backends.cudnn as cudnn
    from tqdm import tqdm
    import time

    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    dtype = torch.float32

    if device == torch.device('cuda'):
        torch.backends.cudnn.enabled = True
        cudnn.benchmark = True
    print('cudnn.enabled: ', torch.backends.cudnn.enabled)
    print('cudnn.benchmark: ', cudnn.benchmark)

    model = Inception3D(1, 3, InceptionConfig())
    model = model.to(device, dtype)
    model.eval()

    num_samples = 200
    time_accum = 0
    skip_first = True
    with torch.no_grad():
        for _ in tqdm(range(num_samples)):
            x = torch.randn(1, 1, 88, 88, 88, dtype=dtype)
            x = x.to(device, dtype)

            time_start = time.time()
            y = model(x)
            if skip_first:
                skip_first = False
                continue
            time_accum += time.time() - time_start
    print(f"Execution Time Average: {time_accum / num_samples}")  # 0.01791717290878296

    # import torchsummary
    # device = 'cuda' if torch.cuda.is_available() else 'cpu'
    # model = Inception3D(1, 3, InceptionConfig())
    # model.to(device)
    # print(model(torch.randn(1, 1, 32, 88, 144).to(device)))
    # torchsummary.summary(model, (1, 32, 88, 144))
