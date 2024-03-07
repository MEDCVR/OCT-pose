import json

import numpy as np

from datasets.ismr_dataset import ISMRDataset, ISMRSampleType, transform_ismr_angles
from utils.util import angle_between_vectors, resize_volume_and_keypoints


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

        position_calc, orientation_calc, theta1_calc, theta2_calc = ISMRKeypointsDataset.calc_targets(keypoints)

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
    def calc_targets(keypoints):
        dim_expanded = False  # calc functions below expect a batched input, so we need to expand the dimension
        if keypoints.ndim == 2:  # if no batch dimension, add one and remove later
            keypoints = np.expand_dims(keypoints, axis=0)
            dim_expanded = True

        position = ISMRKeypointsDataset.calc_position(keypoints)
        orientation = ISMRKeypointsDataset.calc_orientation(keypoints)
        theta1 = ISMRKeypointsDataset.calc_theta1(keypoints)
        theta2 = ISMRKeypointsDataset.calc_theta2(keypoints)

        if dim_expanded:
            position, orientation, theta1, theta2 = position[0], orientation[0], theta1[0], theta2[0]

        return position, orientation, theta1, theta2

    @staticmethod
    def calc_position(keypoints):
        return keypoints[:, 0]  # return the gripper base coordinate

    @staticmethod
    def calc_orientation(keypoints):
        base0 = keypoints[:, 0]
        base1 = keypoints[:, 1]

        vector = base1 - base0
        vector = vector / np.linalg.norm(vector, axis=1, keepdims=True)
        return vector

    @staticmethod
    def calc_theta1(keypoints):
        base0 = keypoints[:, 0]
        base1 = keypoints[:, 1]

        base_vector = base1 - base0
        base_vector = base_vector / np.linalg.norm(base_vector, axis=1, keepdims=True)

        part2 = keypoints[:, 2]
        part3 = keypoints[:, 3]

        part = part3 - part2
        part = part / np.linalg.norm(part, axis=1, keepdims=True)

        angles = []
        for i in range(len(base_vector)):
            angle = angle_between_vectors(base_vector[i], part[i])

            # Check if the cross product is positive or negative to determine the bending direction
            # If the gripper is bending left, the angle should be negative
            # [!] Make sure cross_product[1] actually represents the y-axis (height axis)
            # TODO: how do we know if this is the top or the bottom view of the gripper?
            cross_product = np.cross(base_vector[i], part[i])
            if cross_product[1] < 0:
                angle = -angle

            angles.append(angle)

        return np.array(angles)

    @staticmethod
    def calc_theta2(keypoints):
        part2 = keypoints[:, 2]
        part3 = keypoints[:, 3]

        part = part3 - part2
        part = part / np.linalg.norm(part, axis=1, keepdims=True)

        tip4 = keypoints[:, 4]
        tip5 = keypoints[:, 5]

        tip = tip5 - tip4
        tip = tip / np.linalg.norm(tip, axis=1, keepdims=True)

        angles = []
        for i in range(len(part)):
            angle = angle_between_vectors(part[i], tip[i])
            angles.append(angle)

        return np.array(angles)

    @staticmethod
    def _resize(volume, keypoints, size):
        volume = volume * 255.0
        volume, keypoints = resize_volume_and_keypoints(volume, keypoints, (size, size, size))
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
