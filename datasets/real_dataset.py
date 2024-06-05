import json
import os

import numpy as np
from torch.utils.data import Dataset


class RealDataset(Dataset):
    def __init__(self, data_root, labels_dir=None, transform=None):
        self.data_root = data_root
        self.labels_dir = labels_dir
        self.transform = transform

        self.data = []
        self._load_data()

    def __getitem__(self, idx):
        volume_path = self.data[idx]
        return self.get_item(volume_path)

    def get_item(self, volume_path):
        if self.labels_dir is not None:
            volume_dir = os.path.dirname(volume_path)
            volume_name = os.path.basename(volume_path)
            metadata_path = os.path.join(volume_dir, self.labels_dir, volume_name.replace(".npy", ".json"))
        else:
            metadata_path = volume_path.replace(".npy", ".json")

        volume = np.load(volume_path) / 255.0
        volume = np.transpose(volume, (2, 0, 1))  # height, depth, width -> width, height, depth
        # volume = np.transpose(volume[0], (0, 2, 1))  # for full-size volumes
        volume = np.flip(volume, axis=1)

        with open(metadata_path, "r") as f:
            data_json = json.load(f)
            keypoints = np.array(data_json["keypoints"])
            keypoints = keypoints / data_json["volume_size"] * volume.shape

        # Below is the conversion from volume to voxelized point-cloud and from volume to voxelized depth-map
        # from utils.preprocessing import adjust_black_white_levels, signal_loss_depthwise
        # volume = adjust_black_white_levels(volume * 255.0, 130, 160) / 255.0  # Volume to Point-Cloud
        # volume[:, -10:, :] = 0  # Remove the noise at the top of volume
        # Zero-out all voxels below the first bright voxel along the height axis
        # volume = signal_loss_depthwise(volume, threshold=0.0, base_attenuation_rate=0.0, depth_attenuation_factor=100)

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
                if file.endswith('.npy'):
                    self.data.append(os.path.join(root, file))


if __name__ == '__main__':
    from utils.preprocessing import adjust_black_white_levels
    from utils.vis_util import visualize_volume

    dataset = RealDataset(data_root='C:/Data/OCT/ISMR OCT Data - Downsampled', labels_dir='all')

    volume, keypoints = dataset[10]
    print(volume.shape, keypoints.shape)

    volume = adjust_black_white_levels(volume * 255.0, 130, 160) / 255.0
    visualize_volume(volume, keypoints, adjust_black_white=False)
