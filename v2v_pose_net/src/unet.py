import torch
import torch.nn as nn
import torch.nn.functional as F

from v2v_pose_net.src.v2v_model import Upsample3DBlock, Pool3DBlock


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels, residual=False):
        super(DoubleConv, self).__init__()
        self.residual = residual

        self.conv = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_channels, out_channels, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm3d(out_channels),
        )

        if self.residual:
            if in_channels == out_channels:
                self.skip_con = nn.Identity()
            else:
                self.skip_con = nn.Sequential(
                    nn.Conv3d(in_channels, out_channels, kernel_size=1, stride=1, padding=0),
                    nn.BatchNorm3d(out_channels)
                )

    def forward(self, x):
        out = self.conv(x)
        if self.residual:
            out = out + self.skip_con(x)
        out = F.relu(out, True)
        return out


class UNet(nn.Module):
    def __init__(self, in_channels, out_channels, features=None):
        if features is None:
            features = [64, 128, 256, 512]

        super(UNet, self).__init__()
        self.ups = nn.ModuleList()
        self.downs = nn.ModuleList()

        # Encoder
        for feature in features:
            self.downs.append(DoubleConv(in_channels, feature))
            in_channels = feature

        # Decoder
        for feature in reversed(features):
            self.ups.append(
                Upsample3DBlock(
                    feature * 2, feature, kernel_size=2, stride=2,
                )
            )
            self.ups.append(DoubleConv(feature * 2, feature))

        self.pool = Pool3DBlock(2)
        self.bottleneck = DoubleConv(features[-1], features[-1] * 2)
        self.final_conv = nn.Conv3d(features[0], out_channels, kernel_size=1)

        self._initialize_weights()

    def forward(self, x):
        skip_connections = []

        for down in self.downs:
            x = down(x)
            skip_connections.append(x)
            x = self.pool(x)

        x = self.bottleneck(x)
        skip_connections = skip_connections[::-1]

        for idx in range(0, len(self.ups), 2):
            x = self.ups[idx](x)
            skip_connection = skip_connections[idx // 2]
            concat_skip = torch.cat([skip_connection, x], dim=1)
            x = self.ups[idx + 1](concat_skip)

        return self.final_conv(x)

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.normal_(m.weight, 0, 0.001)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.ConvTranspose3d):
                nn.init.normal_(m.weight, 0, 0.001)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.001)
                nn.init.constant_(m.bias, 0)


class UNetWrapper(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(UNetWrapper, self).__init__()

        self.front_layers = nn.Sequential(
            DoubleConv(in_channels, 16),
            Pool3DBlock(2),
            DoubleConv(16, 32),
            DoubleConv(32, 32),
            DoubleConv(32, 32)
        )
        self.unet = UNet(in_channels=32, out_channels=32, features=[64, 128])
        self.back_layers = nn.Sequential(
            DoubleConv(32, 32),
            DoubleConv(32, 32),
            DoubleConv(32, 16),
            Upsample3DBlock(16, 16, 2, 2),
            DoubleConv(16, 16),
        )
        self.output_layer = nn.Conv3d(16, out_channels, kernel_size=1, stride=1, padding=0)

        self._initialize_weights()

    def forward(self, x):
        x = self.front_layers(x)
        x = self.unet(x)
        x = self.back_layers(x)
        x = self.output_layer(x)
        return x

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.normal_(m.weight, 0, 0.001)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.ConvTranspose3d):
                nn.init.normal_(m.weight, 0, 0.001)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.001)
                nn.init.constant_(m.bias, 0)


if __name__ == "__main__":
    features = [20, 40, 80]

    from utils.util import measure_inference_time
    measure_inference_time(UNetWrapper(1, 6))

    import torchsummary
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    model = UNetWrapper(1, 8)
    model.to(device)
    torchsummary.summary(model, (1, 32, 88, 144))
