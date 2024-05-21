import torch
import torch.nn as nn
import torch.nn.functional as F


class Basic3DBlock(nn.Module):
    def __init__(self, in_planes, out_planes, kernel_size, dropout_rate=0.0):
        super(Basic3DBlock, self).__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_planes, out_planes, kernel_size=kernel_size, stride=1, padding=((kernel_size-1)//2)),
            nn.BatchNorm3d(out_planes),
            nn.ReLU(True),
            nn.Dropout(dropout_rate),
        )

    def forward(self, x):
        return self.block(x)


class Res3DBlock(nn.Module):
    def __init__(self, in_planes, out_planes, dropout_rate=0.0):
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
            self.skip_con = nn.Sequential()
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
        assert kernel_size == 2
        assert stride == 2
        self.block = nn.Sequential(
            nn.ConvTranspose3d(in_planes, out_planes, kernel_size=kernel_size, stride=stride, padding=0, output_padding=0),
            # nn.ConvTranspose3d(in_planes, out_planes,
            #                    kernel_size=(1, kernel_size, kernel_size), stride=(1, stride, stride),
            #                    padding=0, output_padding=0),
            nn.BatchNorm3d(out_planes),
            nn.ReLU(True)
        )

    def forward(self, x):
        return self.block(x)


class EncoderDecorder(nn.Module):
    def __init__(self):
        super(EncoderDecorder, self).__init__()

        self.encoder_pool1 = Pool3DBlock(2)
        self.encoder_res1 = Res3DBlock(32, 64)
        self.encoder_pool2 = Pool3DBlock(2)
        self.encoder_res2 = Res3DBlock(64, 128)

        self.mid_res = Res3DBlock(128, 128)

        self.decoder_res2 = Res3DBlock(128, 128)
        self.decoder_upsample2 = Upsample3DBlock(128, 64, 2, 2)
        self.decoder_res1 = Res3DBlock(64, 64)
        self.decoder_upsample1 = Upsample3DBlock(64, 32, 2, 2)

        self.skip_res1 = Res3DBlock(32, 32)
        self.skip_res2 = Res3DBlock(64, 64)

    def forward(self, x):
        skip_x1 = self.skip_res1(x)
        x = self.encoder_pool1(x)
        x = self.encoder_res1(x)
        skip_x2 = self.skip_res2(x)
        x = self.encoder_pool2(x)
        x = self.encoder_res2(x)

        x = self.mid_res(x)

        x = self.decoder_res2(x)
        x = self.decoder_upsample2(x)
        x = x + skip_x2
        x = self.decoder_res1(x)
        x = self.decoder_upsample1(x)
        x = x + skip_x1

        return x


class V2VModel(nn.Module):
    def __init__(self, input_channels, output_channels, keypoints=True):
        super(V2VModel, self).__init__()
        self.keypoints = keypoints

        self.front_layers = nn.Sequential(
            Basic3DBlock(input_channels, 16, 7),
            Pool3DBlock(2),
            Res3DBlock(16, 32),
            Res3DBlock(32, 32),
            Res3DBlock(32, 32)
        )

        self.encoder_decoder = EncoderDecorder()

        if self.keypoints:
            self.back_layers = nn.Sequential(
                Res3DBlock(32, 32),
                Upsample3DBlock(32, 32, 2, 2),
                # nn.Upsample(scale_factor=2, mode='nearest'),
                # nn.Upsample(scale_factor=(1, 2, 2), mode='nearest'),
                Basic3DBlock(32, 32, 1),
                Basic3DBlock(32, 32, 1),
            )

            self.output_layer = nn.Conv3d(32, output_channels, kernel_size=1, stride=1, padding=0)
        else:
            self.back_layers = nn.Sequential(
                Res3DBlock(32, 32),
                Pool3DBlock(2),
                Basic3DBlock(32, 32, 1),
                Pool3DBlock(2),
                Basic3DBlock(32, 32, 1),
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
        if not self.keypoints:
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

    model = V2VModel(input_channels=1, output_channels=8, keypoints=True)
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
    print(f"Execution Time Average: {time_accum / num_samples}")  # 0.006833250522613525

    # No Upsampling/DeConv
    # 88  - 0.008
    # 128 - 0.011
    # 256 - 0.010

    # Upsample
    # 88  - 0.009
    # 128 - 0.012
    # 256 - 0.012

    # DeConv
    # 88  - 0.010
    # 128 - 0.014
    # 256 - 0.012

    # import torchsummary
    # device = 'cuda' if torch.cuda.is_available() else 'cpu'
    # model = V2VModel(1, 8, keypoints=True)
    # model.to(device)
    # print(model(torch.randn(1, 1, 32, 88, 144).to(device)))
    # torchsummary.summary(model, (1, 32, 88, 144))
