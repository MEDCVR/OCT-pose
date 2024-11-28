import json
import os

import numpy as np
from scipy.ndimage import zoom
from stl import mesh as stl_mesh
from torch.utils.data import Dataset

from keypoints.keypoint_model import get_keypoints
from keypoints.keypoint_calculations import calc_targets_np
from utils.util import rotate_3d_points


class STLKeypointsDatasetMinimal(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform

        self.data = []
        self._load_data()

    def __getitem__(self, idx):
        volume_name = self.data[idx]
        metadata_path = volume_name.replace(".npy", ".json")

        volume = np.load(os.path.join(self.root_dir, volume_name))
        with open(os.path.join(self.root_dir, metadata_path), "r") as f:
            keypoints = np.array(json.load(f)["keypoints"])

        if self.transform:
            return self.transform(volume, keypoints, volume_name)
        return volume, keypoints
    
    def __len__(self):
        return len(self.data)
    
    def _load_data(self):
        self.data = list(filter(lambda filename: filename.endswith(".npy"), os.listdir(self.root_dir)))

class STLKeypointsDatasetV3(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform

        self.data = []
        self._load_data()

    def __getitem__(self, idx):
        volume_name = self.data[idx]
        metadata_path = volume_name.replace(".npy", ".json")

        volume = np.load(os.path.join(self.root_dir, volume_name))
        with open(os.path.join(self.root_dir, metadata_path), "r") as f:
            keypoints = np.array(json.load(f)["keypoints"])

        keypoints[:, [1, 2]] = keypoints[:, [2, 1]]
        volume = np.transpose(volume, (0, 2, 1))
        if self.transform:
            return self.transform(volume, keypoints, volume_name)

        return volume, keypoints

    def get_stl_mesh(self, idx):
        volume_name = self.data[idx]
        mesh_path = volume_name.replace(".npy", ".STL")
        metadata_path = volume_name.replace(".npy", ".json")

        # noinspection PyTypeChecker
        mesh = stl_mesh.Mesh.from_file(os.path.join(self.root_dir, mesh_path))
        with open(os.path.join(self.root_dir, metadata_path), "r") as f:
            data = json.load(f)

            theta1, theta2 = data["theta1"], data["theta2"]
            gripper_origin = np.array(data["origin"])
            x, y, z = data["translation"]
            rx, ry, rz = data["rotation"]

            keypoints = get_keypoints(theta1, theta2)
            keypoints += gripper_origin
            keypoints = rotate_3d_points(keypoints, (rx, ry, rz), center=gripper_origin)
            keypoints += np.array([x, y, z])

        return mesh, keypoints

    def __len__(self):
        return len(self.data)

    def get_input_size(self):
        volume_shape = self.__getitem__(0)[0].shape
        return volume_shape[-3:]

    def check_angles(self, idx):
        volume_name = self.data[idx]
        metadata_path = volume_name.replace(".npy", ".json")

        with open(os.path.join(self.root_dir, metadata_path), "r") as f:
            data = json.load(f)
            theta1, theta2 = data["theta1"], data["theta2"]

        # _, keypoints = self.get_stl_mesh(idx)
        _, keypoints = self.__getitem__(idx)

        _, _, theta1_calc, theta2_calc = calc_targets_np(keypoints)
        if not np.isclose(theta1, theta1_calc, atol=1.5):
            print(f"[WARN] {idx} - theta1: {theta1}, theta1_calculated: {theta1_calc}")
        if not np.isclose(theta2, theta2_calc, atol=1.5):
            print(f"[WARN] {idx} - theta2: {theta2}, theta2_calculated: {theta2_calc}")

    @staticmethod
    def _resize(volume, size):
        volume = volume * 255.0
        # higher order -> better quality, slower
        volume = zoom(volume, np.array([size, size, size]) / np.array(volume.shape), order=3)
        volume = np.clip(volume, 0.0, 255.0)
        volume = volume / 255.0
        return volume

    def _load_data(self):
        self.data = list(filter(lambda filename: filename.endswith(".npy"), os.listdir(self.root_dir)))


if __name__ == '__main__':
    from utils.vis_util import visualize_stl, visualize_volume
    from utils.stl_to_oct import convert_stl_to_volume
    from utils.util import rescale_keypoints, calc_volume_size
    from CAD.augmentation_framework import generate_volume
    from tqdm import tqdm

    ds = STLKeypointsDatasetV3(root_dir="C:/Data/OCT/STLs V3")
    print(f"Len: {len(ds)}")

    idx = 400

    volume, keypoints = ds[idx]
    visualize_volume(volume, keypoints=keypoints, point_3d_mode="point")

    mesh, keypoints = ds.get_stl_mesh(idx)
    visualize_stl(mesh, keypoints=keypoints)

    # Manually convert STL to volume
    # target_size = calc_volume_size(88)
    # mesh_volume_size = np.array([17.5, 10.9, 26.2])
    # volume, keypoints = generate_volume(mesh, keypoints, mesh_volume_size=mesh_volume_size, target_size=target_size)

    volume = convert_stl_to_volume(mesh, resolution=88)
    keypoints = rescale_keypoints(keypoints, mesh.min_, mesh.max_, volume.shape)

    visualize_volume(volume, keypoints=keypoints, point_3d_mode="point")

    # # Test if the keypoints still have the same angles as the ones used to generate the synthetic data
    # for idx in tqdm(range(len(ds))):
    #     ds.check_angles(idx)

    # # Inspect all volumes
    # for idx in range(0, len(ds), 100):
    #     print(f"Index: {idx}")
    #     volume, keypoints = ds[idx]
    #     visualize_volume(volume, keypoints=keypoints, point_3d_mode="point")
