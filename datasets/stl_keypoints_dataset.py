import os

import numpy as np
from scipy.ndimage import zoom
from torch.utils.data import Dataset

from keypoints.keypoint_calculations import calc_targets_np
from keypoints.keypoint_model import get_keypoints
from utils.stl_to_oct import convert_stl_to_volume, convert_keypoints_stl_to_volume, remove_corner_cubes
from utils.util import rotate_3d_points, flip_keypoints


class STLKeypointsDataset(Dataset):
    def __init__(self, root_dir, size=None, resize_to_cube=True, transform=None):
        self.root_dir = root_dir
        self.size = size
        self.resize_to_cube = resize_to_cube
        self.transform = transform

        self.data = []

        self._load_data()

    def __getitem__(self, idx):
        mirror = False  # mirroring is used to create a volume with gripper bending right
        if idx >= len(self.data):
            idx -= len(self.data)
            mirror = True
        filepath, theta1, theta2 = self.get_item(idx)
        return self.prepare_item(filepath, theta1, theta2, mirror)

    def __len__(self):
        return len(self.data) * 2

    def get_item(self, idx):
        filepath = self.data[idx]

        filename = filepath.split(os.sep)[-1]
        filename = filename.split(".")[0]
        theta1, theta2 = filename.split("_")
        theta1, theta2 = int(theta1[1:]), int(theta2[1:])

        return filepath, theta1, theta2

    def prepare_item(self, filepath, theta1, theta2, mirror=False):
        volume = convert_stl_to_volume(filepath, resolution=self.size)
        volume = remove_corner_cubes(volume)
        if self.resize_to_cube:
            volume = STLKeypointsDataset._resize(volume, self.size)

        # gripper_origin = [2.0, 0.7, 3.2]  # make this a parameter?
        gripper_origin = [6.0, 2.0, 3.2]
        keypoints = get_keypoints(theta1, theta2)
        # keypoints = rotate_3d_points(keypoints, [0, 0, 180], gripper_origin)
        keypoints = keypoints + np.array(gripper_origin)
        keypoints = convert_keypoints_stl_to_volume(keypoints, filepath, volume.shape)

        if mirror:
            volume = np.flip(volume, axis=0).copy()  # copy to mitigate negative strides produced by flip
            keypoints = flip_keypoints(keypoints, volume.shape, axis=0)
            theta1 = -theta1

        position_calc, orientation_calc, theta1_calc, theta2_calc = calc_targets_np(keypoints)

        # @see keypoints/generate_annotations.py for details regarding why there is an error between the predicted
        #  and the ground-truth angles. Due to this error, we should use the calculated angles as the ground-truth
        #  for the model training.
        if not np.isclose(theta1, theta1_calc, atol=7.0):
            print(f"[WARN] {filepath} - theta1: {theta1}, theta1_calculated: {theta1_calc}")
        if not np.isclose(theta2, theta2_calc, atol=3.0):
            print(f"[WARN] {filepath} - theta2: {theta2}, theta2_calculated: {theta2_calc}")

        extras = {
            "position": position_calc,
            "orientation": orientation_calc,
            "theta1": theta1_calc,
            "theta2": theta2_calc,
            "keypoints": keypoints,
        }

        if self.transform:
            return self.transform(volume, keypoints, extras)
        return volume, keypoints, extras

    @staticmethod
    def _resize(volume, size):
        volume = volume * 255.0
        # higher order -> better quality, slower
        volume = zoom(volume, np.array([size, size, size]) / np.array(volume.shape), order=3)
        volume = np.clip(volume, 0.0, 255.0)
        volume = volume / 255.0
        return volume

    def _load_data(self):
        for filename in os.listdir(self.root_dir):
            if not filename.endswith(".STL"):
                continue
            filepath = os.path.join(self.root_dir, filename)
            self.data.append(filepath)


if __name__ == '__main__':
    from utils.visualize_synthetic_OCT import visualize_volume
    from utils.util import pad_volume_until_divisible_by

    # ds = STLKeypointsDataset(root_dir="C:/Data/SolidWorks/OCT Bounding Box Model/STLs", size=200)
    ds = STLKeypointsDataset(root_dir="C:/Data/OCT/STLs", size=200, resize_to_cube=False)
    print(f"Len: {len(ds)}")

    volume, keypoints, extras = ds[300 + 700]

    # theta1, theta2 = 30, 70
    # volume, keypoints, extras = ds.prepare_item(f"C:/Data/SolidWorks/OCT Bounding Box Model/STLs/w{theta1}_f{theta2}.STL", theta1, theta2, True)

    # volume = pad_volume_until_divisible_by(volume, 100)

    visualize_volume(volume, fake=True, loss_depthwise=False, keypoints=keypoints, point_3d_mode="point")
