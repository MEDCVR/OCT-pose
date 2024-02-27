import numpy as np
import open3d as o3d

from datasets.ismr_dataset import ISMRDataset, ISMRSampleType as Type
from keypoints.keypoint_model import get_keypoints
from utils.pt_to_OCT import resize_ply_as_npy
from utils.util import rotate_3d_points
from utils.visualize_synthetic_OCT import visualize_point_cloud
from utils.visualize_synthetic_OCT import visualize_volume

##########################################################
# The script visualizes the keypoints on the synthetic point
# cloud and the corresponding volume generated from that point cloud
##########################################################


def transform(file_path, sample_type):
    theta1 = 0
    theta2 = 0

    type_str = sample_type if sample_type is str else sample_type.value

    angle = int(file_path.split('_')[-1].split('.')[0])
    if type_str == Type.Side1.value or type_str == Type.Side2.value:
        theta2 = angle
    else:
        theta1 = angle
    if type_str == Type.Bot1.value or type_str == Type.Top2.value:
        theta1 = 180 - theta1
    if type_str == Type.Bot2.value or type_str == Type.Top1.value:
        theta1 = -(180 + theta1)

    return file_path, theta1, theta2


def filter_f(x):
    return x.endswith('.ply')


if __name__ == "__main__":
    # Bot1, Top2, Side1, Side2: [2.0, 2.5, 1.5] for Synthetic Point Clouds WITHOUT corner points
    gripper_origin = [0.0, 0.0, 0.0]  # for Synthetic Point Clouds WITH corner points

    ds = ISMRDataset(root_dir="C:/Data/OCT/Synthetic Point Clouds", transform=transform, filter_f=filter_f)
    filepath, theta1, theta2 = ds.get_item(Type.Bot1, 24)
    print(f"Filepath: {filepath}, theta1: {theta1}, theta2: {theta2}")

    from_stl = True
    shape = (157, 277, 165)
    points = np.asarray(o3d.io.read_point_cloud(filepath).points)

    keypoints = get_keypoints(theta1, theta2) + np.array(gripper_origin)
    keypoints = rotate_3d_points(keypoints, [0, 0, 180], gripper_origin)

    visualize_point_cloud(points, keypoint_coordinates=keypoints)

    new_volume, keypoint_coordinates = resize_ply_as_npy(points, shape, from_stl=from_stl, keypoints=keypoints)

    visualize_volume(new_volume, fake=True, loss_depthwise=False, keypoints_coordinates=keypoint_coordinates)
