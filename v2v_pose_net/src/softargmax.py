import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from keypoints.keypoint_calculations import calc_targets
from v2v_pose_net.src.coordinate_adjuster import CoordinateAdjuster


class SoftArgMax(nn.Module):
    """
    Differentiable argmax in 3D space
    ref: https://gist.github.com/jeasinema/1cba9b40451236ba2cfb507687e08834

    x: (N, C, X, Y, Z)
    out: (N, C, 3)
    """

    def __init__(self, channels: int, sizes: tuple[int, int, int], temperature_init: float = 1.0):
        super(SoftArgMax, self).__init__()
        self.channel = channels
        self.x_size, self.y_size, self.z_size = sizes[0], sizes[1], sizes[2]
        self.volume_size = self.x_size * self.y_size * self.z_size

        self.temperature = nn.Parameter(torch.tensor(temperature_init))

        pos_x, pos_y, pos_z = np.meshgrid(
            np.arange(self.x_size), np.arange(self.y_size), np.arange(self.z_size), indexing='ij')

        pos_x = torch.from_numpy(pos_x.reshape((-1))).float()
        pos_y = torch.from_numpy(pos_y.reshape((-1))).float()
        pos_z = torch.from_numpy(pos_z.reshape((-1))).float()

        self.register_buffer('pos_x', pos_x)
        self.register_buffer('pos_y', pos_y)
        self.register_buffer('pos_z', pos_z)

    def forward(self, x):
        x = x.view(-1, self.volume_size)
        # TODO: this can contribute to the vanishing gradients problem. If the temperature is very high, the predictions
        #  will be very 'confident'. Thus, even if the input changes a bit, the output of softmax would remain the same.
        #  This results in close to zero derivative and vanishing gradients.
        p = F.softmax(x * self.temperature, dim=1)

        expected_x = torch.sum(self.pos_x * p, dim=1, keepdim=True)
        expected_y = torch.sum(self.pos_y * p, dim=1, keepdim=True)
        expected_z = torch.sum(self.pos_z * p, dim=1, keepdim=True)

        expected_xyz = torch.cat([expected_x, expected_y, expected_z], 1)
        out = expected_xyz.view(-1, self.channel, 3)

        return out


class SoftArgMaxHead(nn.Module):
    def __init__(self, model: nn.Module, out_channels: int, output_size: int | tuple[int, int, int],
                 coordinate_adjuster: CoordinateAdjuster, softmax_temperature_init: float):
        super(SoftArgMaxHead, self).__init__()

        if isinstance(output_size, int):
            output_size = (output_size, output_size, output_size)

        self.model = model
        self.softargmax = SoftArgMax(out_channels, output_size, softmax_temperature_init)
        self.coordinate_adjuster = coordinate_adjuster

    def forward(self, x):
        heatmap = self.model(x)
        keypoints = self.coordinate_adjuster.unsqueeze(self.softargmax(heatmap))
        position, orientation, theta1, theta2 = calc_targets(keypoints)

        # from v2v_pose_net.src.v2v_util import extract_coord_from_output
        # coord_expected = extract_coord_from_output(heatmap.detach().cpu().numpy(), self.coordinate_adjuster)

        output = {
            'heatmap': heatmap,
            'keypoints': keypoints,
            'position': position,
            'orientation': orientation,
            'theta1': theta1,
            'theta2': theta2,
        }

        return output


if __name__ == "__main__":
    from v2v_pose_net.src.v2v_util import generate_heatmap
    from v2v_pose_net.src.coordinate_adjuster import CoordinateAdjuster
    
    adjuster = CoordinateAdjuster(44, 1.0)

    kps1 = np.array([[10.0, 10.0, 10.0]])
    hm1 = generate_heatmap(kps1, input_size=44, coordinate_adjuster=adjuster, std=1.7)

    kps2 = np.array([[20.0, 20.0, 20.0]])
    hm2 = generate_heatmap(kps2, input_size=44, coordinate_adjuster=adjuster, std=1.7)

    kps3 = np.array([[30.0, 30.0, 30.0]])
    hm3 = generate_heatmap(kps3, input_size=44, coordinate_adjuster=adjuster, std=1.7)

    kps4 = np.array([[40.0, 40.0, 40.0]])
    hm4 = generate_heatmap(kps4, input_size=44, coordinate_adjuster=adjuster, std=1.7)

    kps5 = np.array([[10.0, 25.0, 40.0]])
    hm5 = generate_heatmap(kps5, input_size=44, coordinate_adjuster=adjuster, std=1.7)

    kps6 = np.array([[40.0, 1.0, 23.0]])
    hm6 = generate_heatmap(kps6, input_size=44, coordinate_adjuster=adjuster, std=1.7)

    x = torch.from_numpy(np.concatenate([hm1, hm2, hm3, hm4, hm5, hm6], axis=0))
    x = x.unsqueeze(0).float()
    # x = x.to('cuda:0')

    model = SoftArgMax(x.shape[1], (44, 44, 44), temperature_init=100.0)
    print(model(x))

    # from utils.visualize_synthetic_OCT import visualize_volume
    # volume = np.zeros((44, 44, 44), dtype=np.int32)
    # volume[0, 0, 0] = 255
    # visualize_volume(volume, keypoints=np.array([
    #     [10.0, 10.0, 10.0], [20.0, 20.0, 20.0], [30.0, 30.0, 30.0], [40.0, 40.0, 40.0], [0.0, 20.0, 0.0]
    # ]))
