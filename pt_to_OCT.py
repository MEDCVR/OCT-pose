import open3d as o3d
import numpy as np
import os
import itertools


def list_ply_files(folder):
    ply_files = []
    for root, dirs, files in os.walk(folder):
        for file in files:
            if file.endswith(".ply"):
                ply_files.append(os.path.join(root, file))
    return ply_files


def resize_data(data, target_shape):

    # https://community.rstudio.com/t/resizing-3d-volumetric-images/50520/4

    initial_size_x = data.shape[0]
    initial_size_y = data.shape[1]
    initial_size_z = data.shape[2]

    new_size_x = target_shape[0]
    new_size_y = target_shape[1]
    new_size_z = target_shape[2]

    delta_x = initial_size_x / new_size_x
    delta_y = initial_size_y / new_size_y
    delta_z = initial_size_z / new_size_z

    new_data = np.zeros((new_size_x, new_size_y, new_size_z))

    for x, y, z in itertools.product(range(new_size_x),
                                     range(new_size_y),
                                     range(new_size_z)):
        new_data[x][y][z] = data[int(x * delta_x)][int(y * delta_y)][int(z * delta_z)]

    print("returning resized array")
    return new_data


def resize_and_save_ply_as_npy(ply_file, destination_folder, target_shape):
    """Converts a point cloud to volume

    Function assumes point clouds are properly scaled and there are
    corner points identifying the bounding box. It then normalizes the
    point cloud coordinates to 0-1 along each axis and multiplies them
    by the target shape dimensions and then voxelizes each point.

    Parameters
    ----------
    ply_file : string
        path to ply file
    destination_folder : string
        path to save converted .ply to .npy
    target_shape : tuple
        desired 3D volume dimensions (x, y, z)

    """

    point_cloud = o3d.io.read_point_cloud(ply_file)
    points = np.asarray(point_cloud.points)  # Shape of [points, 3]

    # Calculate the norms along each axis
    norms = np.max(points, axis=0)

    # Normalize each axis
    points = points / norms

    # Vector to multiply along each axis (shape[0] -1 since index starts at 0)
    scaling_vector = np.array([target_shape[0]-1,
                               target_shape[1]-1,
                               target_shape[2]-1])

    # Normalized points are scaled accordingly to meet target_shape dimensions
    points = points * scaling_vector

    # Round off the coordinates to get integer indices
    point_indices = np.round(points).astype(int)

    # print(point_indices)
    # print(point_indices.shape)
    # print(np.max(point_indices, axis=0))

    # Set values in the voxel grid to 1 at the indices
    # corresponding to the downsampled point cloud
    voxel_grid = np.zeros(target_shape, dtype=int)
    voxel_grid[point_indices[:, 0],
               point_indices[:, 1],
               point_indices[:, 2]] = 1

    # Save the downsampled voxel array as a numpy file
    npy_file = ply_file.replace('.ply', '.npy').replace("test_ply",
                                                        "test_npy")
    np.save(npy_file, voxel_grid)

    print(f"Saved {ply_file} to {npy_file} with shape {voxel_grid.shape}")


if __name__ == "__main__":

    source_ply_folder = '/Users/nirmal/Documents/Coding/xSEED/pose/test_ply/'
    destination_npy_folder = '/Users/nirmal/Documents/Coding/xSEED/pose/test_npy/'

    # List all .ply files in the source folder and its subfolders
    ply_files_list = list_ply_files(source_ply_folder)

    # Determine the maximum shape
    max_shape = (157, 277, 165) # Obtained from our real OCT volumes

    # Copy each .ply file to the corresponding folder in the destination directory
    for source_ply_file in ply_files_list:
        # Extract the relative path from the source folder
        relative_path = os.path.relpath(source_ply_file, source_ply_folder)

        # Construct the destination path
        destination_ply_file = os.path.join(destination_npy_folder, relative_path)

        # Ensure the destination folder exists
        os.makedirs(os.path.dirname(destination_ply_file), exist_ok=True)

        # Resize and save the .ply file as .npy
        resize_and_save_ply_as_npy(source_ply_file,
                                   destination_npy_folder,
                                   max_shape)
