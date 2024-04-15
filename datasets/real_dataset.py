import json
import os

import numpy as np
from scipy.ndimage import zoom
from stl import mesh as stl_mesh
from torch.utils.data import Dataset

from keypoints.keypoint_model import get_keypoints
from keypoints.keypoint_calculations import calc_targets_np
from utils.preprocessing import adjust_black_white_levels
from utils.util import rotate_3d_points
from utils.vis_util import visualize_volume


class RealDataset(Dataset):
    def __init__(self, data_root, labels_dir=None, transform=None, downsample_factor=2):
        self.data_root = data_root
        self.labels_dir = labels_dir
        self.transform = transform
        self.downsample_factor = downsample_factor

        self.data = []
        self._load_data()

    def __getitem__(self, idx):
        volume_path = self.data[idx]
        if self.labels_dir is not None:
            volume_dir = os.path.dirname(volume_path)
            volume_name = os.path.basename(volume_path)
            metadata_path = os.path.join(volume_dir, self.labels_dir, volume_name.replace(".npy", ".json"))
        else:
            metadata_path = volume_path.replace(".npy", ".json")

        volume = np.load(volume_path) / 255.0
        volume = np.transpose(volume, (2, 0, 1))  # height, depth, width -> width, height, depth
        volume = np.flip(volume, axis=1)

        # 157, 165, 277 -> 28, 82, 138
        volume = volume[::int(volume.shape[0] / 28), ::self.downsample_factor, ::self.downsample_factor]
        volume = volume[:28, :, :]

        with open(metadata_path, "r") as f:
            data_json = json.load(f)
            keypoints = np.array(data_json["keypoints"])
            keypoints = keypoints / data_json["volume_size"] * volume.shape

        if self.transform:
            return self.transform(volume, keypoints, os.path.basename(volume_path))
        return volume, keypoints

    def __len__(self):
        return len(self.data)

    def get_input_size(self):
        volume_shape = self.__getitem__(0)[0].shape
        return volume_shape[-3:]

    def _load_data(self):
        for root, dirs, files in os.walk(self.data_root):
            for file in files:
                if file.endswith('_1.npy'):
                    self.data.append(os.path.join(root, file))


if __name__ == '__main__':
    dataset = RealDataset(data_root='C:/Data/OCT/ISMR OCT Data - Downsampled', labels_dir='keypoints')

    volume, keypoints = dataset[10]
    print(volume.shape, keypoints.shape)

    volume = adjust_black_white_levels(volume * 255.0, 130, 160) / 255.0
    visualize_volume(volume, keypoints, adjust_black_white=False)
