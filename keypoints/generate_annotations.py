#######################################################################
# The script generates metadata files for the synthetic point clouds and
# their respective volumes. The metadata files are in json format and are
# generated for both point clouds and volumes. The metadata files contain
# a list of keypoints and their respective coordinates. Each metadata file
# is stored near the point cloud / volume file for which it was generated.
#######################################################################

import json

import numpy as np
import open3d as o3d
from tqdm import tqdm

from datasets.ismr_dataset import ISMRDataset, ISMRSampleType as Type, transform_ismr_angles
from datasets.ismr_keypoints_dataset import ISMRKeypointsDataset
from keypoints.keypoint_model import get_keypoints
from utils.pt_to_OCT import resize_ply_as_npy
from utils.util import rotate_3d_points
from utils.visualize_synthetic_OCT import visualize_point_cloud
from utils.visualize_synthetic_OCT import visualize_volume

path_point_clouds = "C:/Data/OCT/Synthetic Point Clouds"
path_oct_volumes = "C:/Data/OCT/Synthetic OCT"

gripper_origin = [0.0, 0.0, 0.0]
shape = (268, 145, 319)


def generate_metadata_files():
    ds = ISMRDataset(root_dir=path_point_clouds, transform=transform_ismr_angles, filter_f=lambda x: x.endswith('.ply'))
    for i in tqdm(range(len(ds))):
        (filepath, theta1, theta2), _ = ds[i]

        points = np.asarray(o3d.io.read_point_cloud(filepath).points)

        keypoints_pt = get_keypoints(theta1, theta2) + np.array(gripper_origin)
        keypoints_pt = rotate_3d_points(keypoints_pt, [0, 0, 180], gripper_origin)

        volume, keypoint_volume = resize_ply_as_npy(points, shape, keypoints=keypoints_pt)

        # TODO: non-uniform scaling does not preserve geometric properties (in our case, angles) which results in
        #  differences between the calculated (after scaling) and the ground-truth angles. During inference, we will
        #  downscale the volume and predict the angles. But those angles will not entirely correspond to the actual
        #  angles in the original volume. Thus, we need to track transformations (downscaling) and reverse them to
        #  go from predicted angles to the angles in the original volume.
        # theta1_calculated = ISMRKeypointsDataset.calc_theta1(np.expand_dims(keypoint_volume, axis=0))[0]
        # theta2_calculated = ISMRKeypointsDataset.calc_theta2(np.expand_dims(keypoint_volume, axis=0))[0]
        #
        # if not np.isclose(theta1, theta1_calculated, atol=0.01):
        #     print(f"[WARN] After resize theta1: {theta1}, theta1_calculated: {theta1_calculated}")
        # if not np.isclose(theta2, theta2_calculated, atol=0.01):
        #     print(f"[WARN] After resize theta2: {theta2}, theta2_calculated: {theta2_calculated}")

        # Save metadata for point cloud
        with open(filepath.replace('.ply', '.json'), 'w') as f:
            json.dump({
                "keypoints": keypoints_pt.tolist()
            }, f)

        # Save metadata for volume
        with open(filepath.replace(path_point_clouds, path_oct_volumes).replace('.ply', '.json'), 'w') as f:
            json.dump({
                "keypoints": keypoint_volume.tolist()
            }, f)


def visualize_pt(sample_type, idx):
    ds = ISMRDataset(root_dir=path_point_clouds, transform=transform_ismr_angles, filter_f=lambda x: x.endswith('.ply'))
    filepath, theta1, theta2 = ds.get_item(sample_type, idx)
    print(f"Filepath: {filepath}, theta1: {theta1}, theta2: {theta2}")

    with open(filepath.replace('.ply', '.json')) as f:
        metadata = json.load(f)

    points = np.asarray(o3d.io.read_point_cloud(filepath).points)
    keypoints = np.array(metadata["keypoints"])

    visualize_point_cloud(points, keypoint_coordinates=keypoints)


def visualize_vol(sample_type, idx):
    ds = ISMRDataset(root_dir=path_oct_volumes, transform=transform_ismr_angles, filter_f=lambda x: x.endswith('.npy'))
    filepath, theta1, theta2 = ds.get_item(sample_type, idx)
    print(f"Filepath: {filepath}, theta1: {theta1}, theta2: {theta2}")

    with open(filepath.replace('.npy', '.json')) as f:
        metadata = json.load(f)

    volume = np.load(filepath)
    keypoints = np.array(metadata["keypoints"])

    visualize_volume(volume, fake=True, loss_depthwise=False, keypoint_coordinates=keypoints, text=filepath)


if __name__ == "__main__":
    generate_metadata_files()

    sample_type, idx = Type.Bot1, 24
    visualize_pt(sample_type, idx)
    visualize_vol(sample_type, idx)
