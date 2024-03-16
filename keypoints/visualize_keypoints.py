import numpy as np
import open3d as o3d

from datasets.ismr_dataset import ISMRDataset, ISMRSampleType as Type, transform_ismr_angles
from keypoints.keypoint_model import get_keypoints
from utils.pt_to_OCT import resize_ply_as_npy
from utils.util import rotate_3d_points
from utils.visualize_synthetic_OCT import visualize_point_cloud
from utils.visualize_synthetic_OCT import visualize_volume

##########################################################
# The script visualizes the keypoints on the synthetic point
# cloud and the corresponding volume generated from that point cloud
##########################################################


if __name__ == "__main__":
    ds = ISMRDataset(root_dir="C:/Data/OCT/Synthetic Point Clouds", transform=transform_ismr_angles,
                     filter_f=lambda x: x.endswith('.ply'))
    filepath, theta1, theta2 = ds.get_item(Type.Bot1, 24)
    print(f"Filepath: {filepath}, theta1: {theta1}, theta2: {theta2}")

    # Bot1, Top2, Side1, Side2: [2.0, 2.5, 1.5] for Synthetic Point Clouds WITHOUT corner points
    gripper_origin = [0.0, 0.0, 0.0]  # for Synthetic Point Clouds WITH corner points
    shape = (268, 145, 319)

    points = np.asarray(o3d.io.read_point_cloud(filepath).points)

    keypoints = get_keypoints(theta1, theta2) + np.array(gripper_origin)
    keypoints = rotate_3d_points(keypoints, [0, 0, 180], gripper_origin)

    visualize_point_cloud(points, keypoint_coordinates=keypoints)

    new_volume, keypoint_coordinates = resize_ply_as_npy(points, shape, keypoints=keypoints)

    visualize_volume(new_volume, fake=True, loss_depthwise=False, keypoints=keypoint_coordinates, point_3d_mode="point")
