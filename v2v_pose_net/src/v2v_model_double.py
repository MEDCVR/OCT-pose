import torch
import torch.nn as nn
import torch.nn.functional as F


class Basic3DBlock(nn.Module):
    def __init__(self, in_planes, out_planes, kernel_size, dropout_rate=0.3): # Increased drop out rate to 0.3
        super(Basic3DBlock, self).__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_planes, out_planes, kernel_size=kernel_size, stride=1, padding=((kernel_size - 1) // 2)),
            nn.BatchNorm3d(out_planes),
            nn.ReLU(True),
            nn.Dropout(dropout_rate),
        )

    def forward(self, x):
        return self.block(x)


class Res3DBlock(nn.Module):
    def __init__(self, in_planes, out_planes, dropout_rate=0.3): # Increased drop out rate to 0.3
        super(Res3DBlock, self).__init__()
        self.res_branch = nn.Sequential(
            nn.Conv3d(in_planes, out_planes, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm3d(out_planes),
            nn.ReLU(True),
            nn.Dropout(dropout_rate),
            nn.Conv3d(out_planes, out_planes, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm3d(out_planes)
        )

        if in_planes == out_planes:
            self.skip_con = nn.Identity()
        else:
            self.skip_con = nn.Sequential(
                nn.Conv3d(in_planes, out_planes, kernel_size=1, stride=1, padding=0),
                nn.BatchNorm3d(out_planes)
            )

        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x):
        res = self.res_branch(x)
        skip = self.skip_con(x)
        out = F.relu(res + skip, True)
        out = self.dropout(out)
        return out


class Pool3DBlock(nn.Module):
    def __init__(self, pool_size):
        super(Pool3DBlock, self).__init__()
        self.pool_size = pool_size

    def forward(self, x):
        return F.max_pool3d(x, kernel_size=self.pool_size, stride=self.pool_size)

        # return F.max_pool3d(x, kernel_size=(1, self.pool_size, self.pool_size),
        #                     stride=(1, self.pool_size, self.pool_size))


class Upsample3DBlock(nn.Module):
    def __init__(self, in_planes, out_planes, kernel_size, stride):
        super(Upsample3DBlock, self).__init__()
        self.block = nn.ConvTranspose3d(
            in_planes, out_planes, kernel_size=kernel_size, stride=stride
        )
        self.norm = nn.BatchNorm3d(out_planes)
        self.relu = nn.ReLU(True)

    def forward(self, x, output_size=None):
        x = self.block(x, output_size=output_size)
        x = self.norm(x)
        x = self.relu(x)
        return x



class EncoderDecoder(nn.Module):
    def __init__(self, input_channels):
        super(EncoderDecoder, self).__init__()

        # Encoder
        self.encoder_pool1 = Pool3DBlock(2)
        self.encoder_res1 = Res3DBlock(input_channels, 64)
        self.encoder_pool2 = Pool3DBlock(2)
        self.encoder_res2 = Res3DBlock(64, 128)
        self.encoder_pool3 = Pool3DBlock(2)
        self.encoder_res3 = Res3DBlock(128, 256)

        self.mid_res = Res3DBlock(256, 256)

        # Decoder
        self.decoder_res3 = Res3DBlock(256, 256)
        self.decoder_upsample3 = Upsample3DBlock(256, 128, 2, 2)
        self.decoder_res2 = Res3DBlock(128, 128)
        self.decoder_upsample2 = Upsample3DBlock(128, 64, 2, 2)
        self.decoder_res1 = Res3DBlock(64, 64)
        self.decoder_upsample1 = Upsample3DBlock(64, 32, 2, 2)

        # Skip connections
        self.skip_res1 = Res3DBlock(input_channels, 32)
        self.skip_res2 = Res3DBlock(64, 64)
        self.skip_res3 = Res3DBlock(128, 128)

    def forward(self, x):
        input_shape = x.shape[-3:]  # Store original input dimensions

        # Skip connections for encoder
        skip_x1 = self.skip_res1(x)
        x = self.encoder_pool1(x)
        x = self.encoder_res1(x)

        skip_x2 = self.skip_res2(x)
        x = self.encoder_pool2(x)
        x = self.encoder_res2(x)

        skip_x3 = self.skip_res3(x)
        x = self.encoder_pool3(x)
        x = self.encoder_res3(x)

        # Bottleneck
        x = self.mid_res(x)

        # Decoder with skip connections
        x = self.decoder_res3(x)
        x = self.decoder_upsample3(x, output_size=skip_x3.shape)

        x = x + skip_x3
        x = self.decoder_res2(x)
        x = self.decoder_upsample2(x, output_size=skip_x2.shape)

        x = x + skip_x2
        x = self.decoder_res1(x)
        x = self.decoder_upsample1(x, output_size=skip_x1.shape)

        x = x + skip_x1

        # Ensure final shape matches input
        if x.shape[-3:] != input_shape:
            diff = [x.size(i) - input_shape[i - 2] for i in range(-3, 0)]
            x = F.pad(x, [0, -diff[2], 0, -diff[1], 0, -diff[0]])

        return x



class V2VModelDouble(nn.Module):
    def __init__(self, input_channels, output_channels, keypoints=True):
        super(V2VModelDouble, self).__init__()
        self.keypoints = keypoints

        # Front layers
        self.front_layers = nn.Sequential(
            Basic3DBlock(input_channels, 32, 9, dropout_rate=0.3),  # Kernel size increased to 9
            Pool3DBlock(2),
            Res3DBlock(32, 64, dropout_rate=0.3), # More dropout
            Res3DBlock(64, 64, dropout_rate=0.3),
            Res3DBlock(64, 128, dropout_rate=0.3)
        )

        self.encoder_decoder = EncoderDecoder(128)

        if self.keypoints:
            self.back_layers = nn.Sequential(
                Res3DBlock(32, 32, dropout_rate=0.3),
                Upsample3DBlock(32, 32, 2, 2),
                Basic3DBlock(32, 32, 1, dropout_rate=0.3),
                Basic3DBlock(32, 32, 1, dropout_rate=0.3),
            )

            self.output_layer = nn.Conv3d(32, output_channels, kernel_size=1, stride=1, padding=0)

        else: # Direct regression
            self.back_layers = nn.Sequential(
                Res3DBlock(32, 32, dropout_rate=0.3),
                Pool3DBlock(2),
                Basic3DBlock(32, 32, 1, dropout_rate=0.3),
                Pool3DBlock(2),
                Basic3DBlock(32, 32, 1, dropout_rate=0.3),
                Pool3DBlock(2),
                nn.Flatten(),
            )

            self.output_layer = nn.Linear(960, output_channels)

        self._initialize_weights()

    def forward(self, x):
        volume_size = torch.tensor(x.shape[-3:], dtype=x.dtype, device=x.device)
        assert volume_size[0] % 8 == 0 and volume_size[1] % 8 == 0 and volume_size[2] % 8 == 0, \
            "V2V Network requires the input volume size to be divisible by 8"

        x = self.front_layers(x)
        x = self.encoder_decoder(x)
        x = self.back_layers(x)
        x = self.output_layer(x)
        if not self.keypoints: # Direct regression
            position = F.sigmoid(x[:, :3]) * volume_size  # position must be within the volume
            orientation = F.normalize(x[:, 3:6], p=2, dim=-1)  # orientation is a normalized vector
            theta1 = F.tanh(x[:, 6]) * 90.0  # angle must be within range [-90, 90]
            theta2 = F.sigmoid(x[:, 7]) * 90.0  # angle must be within range [0, 90]
            x = torch.cat([position, orientation, theta1.unsqueeze(1), theta2.unsqueeze(1)], dim=1)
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


if __name__ == '__main__':
    from utils.util import measure_inference_time
    #measure_inference_time(V2VModel(1, 8, keypoints=True))

    import torchsummary
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    model = V2VModelDouble(1, 8, keypoints=True)
    model.to(device)
    torchsummary.summary(model, (1, 32, 144, 248))
