import numpy as np
import stltovoxel
from stl import mesh


def convert_stl_to_volume(input_file_path, resolution=100, voxel_size=None, parallel=False):
    """
    Convert STL to voxel volume. @see stltovoxel.convert_files for the original implementation.
    """
    meshes = []

    mesh_obj = mesh.Mesh.from_file(input_file_path)
    org_mesh = np.hstack((mesh_obj.v0[:, np.newaxis], mesh_obj.v1[:, np.newaxis], mesh_obj.v2[:, np.newaxis]))
    meshes.append(org_mesh)

    vol, scale, shift = stltovoxel.convert_meshes(meshes, resolution, voxel_size, parallel)

    vol = np.transpose(vol, (2, 1, 0))  # something under the hood of stltovoxel.convert_meshes swaps the axes
    return vol.astype(np.uint8)


def rescale_keypoints(keypoints, keypoints_min, keypoints_max, target_shape):
    keypoints = (keypoints - keypoints_min) / (keypoints_max - keypoints_min)  # normalize keypoints to range [0, 1]
    return keypoints * target_shape  # scale keypoints to the target shape


def convert_keypoints_stl_to_volume(keypoints, stl_file_path, target_shape):
    stl_mesh = mesh.Mesh.from_file(stl_file_path)
    return rescale_keypoints(keypoints, stl_mesh.min_, stl_mesh.max_, target_shape)


def remove_corner_cubes(volume, cube_size=8):
    volume[:cube_size, :cube_size, :cube_size] = 0
    volume[:cube_size, :cube_size, -cube_size:] = 0
    volume[:cube_size, -cube_size:, :cube_size] = 0
    volume[:cube_size, -cube_size:, -cube_size:] = 0
    volume[-cube_size:, :cube_size, :cube_size] = 0
    volume[-cube_size:, :cube_size, -cube_size:] = 0
    volume[-cube_size:, -cube_size:, :cube_size] = 0
    volume[-cube_size:, -cube_size:, -cube_size:] = 0
    return volume


if __name__ == "__main__":
    from keypoints.keypoint_model import get_keypoints
    from utils.visualize_synthetic_OCT import visualize_volume, visualize_stl
    from utils.util import rotate_3d_points

    filepath = "C:/Data/SolidWorks/OCT Bounding Box Model/STLs/STLsw50_f50.STL"

    gripper_origin = [2.0, 0.7, 3.2]
    keypoints = get_keypoints(50, 50)
    keypoints = rotate_3d_points(keypoints, [0, 0, 180], gripper_origin)
    keypoints = keypoints + np.array(gripper_origin)

    visualize_stl(filepath, keypoints=keypoints)

    volume = convert_stl_to_volume(filepath, resolution=200)
    volume = remove_corner_cubes(volume)
    keypoints = convert_keypoints_stl_to_volume(keypoints, filepath, volume.shape)

    visualize_volume(volume, keypoints=keypoints, fake=True, loss_depthwise=False, point_3d_mode="point")
