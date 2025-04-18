import torch
import torch.nn as nn
import spconv.pytorch as spconv
from torch.nn.init import kaiming_normal_

class ResNetBase(nn.Module):
    BLOCK = None
    LAYERS = ()
    INIT_DIM = 64
    PLANES = (64, 128, 256, 512)

    def __init__(self, in_channels, out_channels, D=3, add_dense_deconv=False):
        super().__init__()
        self.D = D
        assert self.BLOCK is not None

        self.network_initialization(in_channels, out_channels, D, add_dense_deconv)
        self.weight_initialization()
        self.deconv = add_dense_deconv

    def network_initialization(self, in_channels, out_channels, D, dense_deconv=False):
        self.inplanes = self.INIT_DIM

        self.conv1 = spconv.SparseSequential(
            spconv.SubMConv3d(in_channels, self.inplanes, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm1d(self.inplanes),
            nn.ReLU(inplace=True),
            spconv.SparseMaxPool3d(kernel_size=2, stride=2),
        )

        self.layer1 = self._make_layer(self.BLOCK, self.PLANES[0], self.LAYERS[0], stride=2)
        self.layer2 = self._make_layer(self.BLOCK, self.PLANES[1], self.LAYERS[1], stride=2)
        self.layer3 = self._make_layer(self.BLOCK, self.PLANES[2], self.LAYERS[2], stride=2)
        self.layer4 = self._make_layer(self.BLOCK, self.PLANES[3], self.LAYERS[3], stride=2)

        self.conv5 = spconv.SparseSequential(
            nn.Dropout(p=0.3),
            spconv.SubMConv3d(self.inplanes, self.inplanes, kernel_size=3, stride=3, padding=1, bias=False),
            nn.BatchNorm1d(self.inplanes),
            nn.GELU(),
        )

        self.glob_pool = spconv.SparseGlobalMaxPool()
        self.final = nn.Linear(self.inplanes, out_channels, bias=True)

    def weight_initialization(self):
        for m in self.modules():
            if isinstance(m, spconv.SubMConv3d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_layer(self, block, planes, blocks, stride=1, dilation=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = spconv.SparseSequential(
                spconv.SubMConv3d(self.inplanes, planes * block.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(planes * block.expansion),
            )

        layers = []
        layers.append(block(self.inplanes, planes, stride=stride, dilation=dilation, downsample=downsample))
        self.inplanes = planes * block.expansion

        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes, stride=1, dilation=dilation))

        return spconv.SparseSequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.conv5(x)
        x = self.glob_pool(x)
        x = self.final(x)

        return x

# Define Residual Blocks for spconv
class BasicBlock(spconv.SparseModule):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, dilation=1, downsample=None):
        super().__init__()
        self.conv1 = spconv.SubMConv3d(inplanes, planes, kernel_size=3, stride=stride, padding=dilation, dilation=dilation, bias=False)
        self.bn1 = spconv.SparseBatchNorm(planes)
        self.relu = spconv.SparseReLU(inplace=True)
        self.conv2 = spconv.SubMConv3d(planes, planes, kernel_size=3, stride=1, padding=dilation, dilation=dilation, bias=False)
        self.bn2 = spconv.SparseBatchNorm(planes)
        self.downsample = downsample

    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out = out.replace_feature(out.features + identity.features)
        out = self.relu(out)
        return out

class Bottleneck(spconv.SparseModule):
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, dilation=1, downsample=None):
        super().__init__()
        self.conv1 = spconv.SubMConv3d(inplanes, planes, kernel_size=1, bias=False)
        self.bn1 = spconv.SparseBatchNorm(planes)
        self.conv2 = spconv.SubMConv3d(planes, planes, kernel_size=3, stride=stride, padding=dilation, dilation=dilation, bias=False)
        self.bn2 = spconv.SparseBatchNorm(planes)
        self.conv3 = spconv.SubMConv3d(planes, planes * self.expansion, kernel_size=1, bias=False)
        self.bn3 = spconv.SparseBatchNorm(planes * self.expansion)
        self.relu = spconv.SparseReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out = out.replace_feature(out.features + identity.features)
        out = self.relu(out)
        return out

# Define ResNet Variants
class ResNet14(ResNetBase):
    BLOCK = BasicBlock
    LAYERS = (1, 1, 1, 1)

class ResNet18(ResNetBase):
    BLOCK = BasicBlock
    LAYERS = (2, 2, 2, 2)

class ResNet34(ResNetBase):
    BLOCK = BasicBlock
    LAYERS = (3, 4, 6, 3)

class ResNet50(ResNetBase):
    BLOCK = Bottleneck
    LAYERS = (3, 4, 6, 3)

class ResNet101(ResNetBase):
    BLOCK = Bottleneck
    LAYERS = (3, 4, 23, 3)