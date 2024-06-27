import numpy as np
import torch
from torch.backends import cudnn

from utils.util import pad_volume_until_divisible_by
from v2v_pose_net.src.coordinate_adjuster import CoordinateAdjuster
from v2v_pose_net.src.v2v_model import V2VModel
from v2v_pose_net.src.v2v_util import extract_coord_from_output


class Config:
    device: torch.device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    dtype: torch.dtype = torch.float

    keypoints: bool = True

    output_channels: int = 6
    downsample_factor: int = 2

    coordinate_adjuster_scale_factor: float = 1.2

    def __post_init__(self):
        if self.device == torch.device('cuda'):
            torch.backends.cudnn.enabled = True
            cudnn.benchmark = False
        print('cudnn.enabled: ', torch.backends.cudnn.enabled)
        print('cudnn.benchmark: ', cudnn.benchmark)


def predict(model_path, volume_path):
    config = Config()

    net = V2VModel(input_channels=1, output_channels=config.output_channels, keypoints=config.keypoints)
    checkpoint = torch.load(model_path)
    net.load_state_dict(checkpoint['model_state_dict'])
    net = net.to(config.device, config.dtype)
    net.eval()

    volume = np.load(volume_path)
    if len(volume.shape) > 3:
        volume = volume.squeeze()
    vol_shape = volume.shape
    if not(vol_shape[2] > vol_shape[1]):
        volume = np.transpose(volume, (0, 2, 1))
    else:
        volume = np.transpose(volume, (2, 0, 1))  # height, depth, width -> width, height, depth
    volume = np.flip(volume, axis=1)
    volume = volume / 255.0

    assert volume.shape[0] < volume.shape[1] < volume.shape[2], "Volume shape is NOT (width, height, depth)"
    volume = volume[::int(volume.shape[0] / 28), ::config.downsample_factor, ::config.downsample_factor]
    volume = volume[:28, :, :]

    original_volume_size = volume.shape

    # V2V Network requires the input volume size to be divisible by 8
    volume = pad_volume_until_divisible_by(volume, 8)
    volume = volume[np.newaxis, :]  # Add channel dimension

    volume_size = volume.shape[-3:]
    coordinate_adjuster = CoordinateAdjuster(volume_size, config.coordinate_adjuster_scale_factor)

    volume = volume[np.newaxis, :]  # Add batch dimension
    volume = torch.from_numpy(volume).to(config.device, config.dtype)
    with torch.no_grad():
        output = net(volume)
    output = output.detach().cpu().numpy()

    keypoints = extract_coord_from_output(output, coordinate_adjuster, center=True)

    return keypoints[0] / original_volume_size  # Normalize to [0, 1]


if __name__ == '__main__':
    from utils.vis_util import visualize_volume
    from datasets.real_dataset import RealDataset

    model_path = '../v2v_pose_net/checkpoints/epoch400.pth'
    volume_path = 'C:/Data/OCT/ISMR OCT Data - Downsampled/Bot1/set8_2.npy'
    labels_dir = 'all'

    volume, gt_keypoints = RealDataset(".", labels_dir).get_item(volume_path)

    pred_keypoints = predict(model_path, volume_path) * volume.shape

    distances = np.linalg.norm(gt_keypoints - pred_keypoints, axis=1)
    for i in range(len(distances)):
        print(f"Keypoint {i}: {distances[i]:.2f}")

    visualize_volume(volume, [(gt_keypoints, (0, 1, 0)), (pred_keypoints, (1, 0, 0))])
