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


class ResNeXt3D(nn.Module):
    def __init__(self, in_channels, out_num, config: ResNeXtConfig):
        super(ResNeXt3D, self).__init__()
        self.cardinality = config.cardinality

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
                self.layers.append(ResNeXtBlock(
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

    model = ResNeXt3D(1, 3, ResNeXtConfig())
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
    print(f"Execution Time Average: {time_accum / num_samples}")  # 0.06024766683578491

    # import torchsummary
    # device = 'cuda' if torch.cuda.is_available() else 'cpu'
    # model = ResNeXt3D(1, 3, ResNeXtConfig())
    # model.to(device)
    # print(model(torch.randn(1, 1, 32, 88, 144).to(device)))
    # torchsummary.summary(model, (1, 32, 88, 144))
