import json

import numpy as np
from scipy.ndimage import zoom

from datasets.ismr_dataset import ISMRDataset, transform_ismr_angles
from keypoints.keypoint_calculations import calc_targets_np


class ISMRKeypointsDataset(ISMRDataset):
    def __init__(self, root_dir, size=None, transform=None):
        super(ISMRKeypointsDataset, self).__init__(root_dir, filter_f=lambda x: x.endswith('.npy'),
                                                   transform=transform_ismr_angles)
        self.size = size
        # Forgive the long name, but calling 'transform' is not possible because
        # super class already has a transform attribute
        self.ismr_keypoints_transform = transform

    def __getitem__(self, idx):
        (filepath, theta1, theta2), sample_type = super(ISMRKeypointsDataset, self).__getitem__(idx)
        return self.prepare_item(filepath, theta1, theta2)

    def prepare_item(self, filepath, theta1, theta2):
        volume = np.load(filepath).astype(np.float64)

        with open(filepath.replace('.npy', '.json')) as f:
            metadata = json.load(f)
        keypoints = np.array(metadata["keypoints"])

        if self.size is not None:
            volume, keypoints = ISMRKeypointsDataset._resize(volume, keypoints, self.size)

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

        if self.ismr_keypoints_transform:
            return self.ismr_keypoints_transform(volume, keypoints, extras)
        return volume, keypoints, extras

    @staticmethod
    def _resize(volume, keypoints, size):
        volume = volume * 255.0

        original_shape = np.array(volume.shape)
        new_shape = np.array((size, size, size))
        scaling_factors = new_shape / original_shape

        volume = zoom(volume, scaling_factors, order=3)  # higher order -> better quality, slower
        keypoints = (np.array(keypoints) * scaling_factors).astype(int)

        volume = np.clip(volume, 0.0, 255.0)
        volume = volume / 255.0
        return volume, keypoints


if __name__ == '__main__':
    from utils.visualize_synthetic_OCT import visualize_volume
    from keypoints.keypoint_model import get_keypoints
    from utils.util import rotate_3d_points

    ds = ISMRKeypointsDataset("C:/Data/OCT/Synthetic OCT", size=88)
    print(f"Len: {len(ds)}")

    volume, keypoints, extras = ds[80]
    print(extras)

    visualize_volume(volume, fake=True, loss_depthwise=False, keypoints=keypoints)

    # # Test the calculation assertions
    # for i in range(len(ds)):
    #     _ = ds[i]

    # # Test that the angle calculation for different bending directions are working correctly
    # keypoints = get_keypoints(-45, 0)
    # keypoints = rotate_3d_points(keypoints, [0, 0, 180], np.array([0.0, 0.0, 0.0]))
    # theta1_calculated = ISMRKeypointsDataset.calc_theta1(np.expand_dims(keypoints, axis=0))[0]
    # if not np.isclose(-45, theta1_calculated, atol=0.01):
    #     print(f"[WARN] theta1: {-45}, theta1_calculated: {theta1_calculated}")
    #
    # keypoints = get_keypoints(45, 0)
    # keypoints = rotate_3d_points(keypoints, [0, 0, 180], np.array([0.0, 0.0, 0.0]))
    # theta1_calculated = ISMRKeypointsDataset.calc_theta1(np.expand_dims(keypoints, axis=0))[0]
    # if not np.isclose(45, theta1_calculated, atol=0.01):
    #     print(f"[WARN] theta1: {45}, theta1_calculated: {theta1_calculated}")
