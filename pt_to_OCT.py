import open3d as o3d
import numpy as np
import os

source_ply_folder = '/Users/nirmal/Documents/Coding/xSEED/pose/PointClouds/'
destination_base_folder = '/Users/nirmal/Documents/Coding/xSEED/pose/Synthetic_OCT/'
downsample_factor = 7


def list_ply_files(folder):
    ply_files = []
    for root, dirs, files in os.walk(folder):
        for file in files:
            if file.endswith(".ply"):
                ply_files.append(os.path.join(root, file))
    return ply_files


def resize_and_save_ply_as_npy(ply_file, destination_folder, max_shape):
    point_cloud = o3d.io.read_point_cloud(ply_file)

    # Get the coordinates of the points
    points = np.asarray(point_cloud.points) * 100

    # Find the minimum coordinates to make all values positive (if needed)
    min_coordinates = np.min(points, axis=0)
    points -= min_coordinates

    # Round off the coordinates to get integer indices
    point_indices = np.round(points).astype(int)

    # Reduce the size of the dimensions
    point_indices_downsampled = point_indices // downsample_factor

    # Create a voxel grid based on the maximum indices
    voxel_dimensions = np.max(point_indices_downsampled, axis=0) + 1
    max_shape = np.maximum(max_shape, voxel_dimensions)

    # Set values in the voxel grid to 1 at the indices
    # corresponding to the downsampled point cloud
    voxel_grid = np.zeros(max_shape, dtype=int)
    voxel_grid[point_indices_downsampled[:, 0],
               point_indices_downsampled[:, 1],
               point_indices_downsampled[:, 2]] = 1

    # Resize to the maximum shape
    voxel_grid_resized = np.zeros(max_shape, dtype=int)
    voxel_grid_resized[:voxel_grid.shape[0],
                       :voxel_grid.shape[1],
                       :voxel_grid.shape[2]] = voxel_grid

    # Save the downsampled voxel array as a numpy file
    destination_npy_file = ply_file.replace('.ply',
                                            '.npy').replace('PointClouds',
                                                            'Synthetic_OCT')
    np.save(destination_npy_file, voxel_grid_resized)

    print(f"Resized and saved {ply_file} to {destination_npy_file} with shape {voxel_grid_resized.shape}")


# List all .ply files in the source folder and its subfolders
ply_files_list = list_ply_files(source_ply_folder)

# Determine the maximum shape
max_shape = np.zeros(3, dtype=int)
for source_ply_file in ply_files_list:
    point_cloud = o3d.io.read_point_cloud(source_ply_file)
    points = np.asarray(point_cloud.points) * 100
    point_indices = np.round(points).astype(int) // downsample_factor
    max_shape = np.maximum(max_shape, np.max(point_indices, axis=0) + 1)

# Copy each .ply file to the corresponding folder in the destination directory
for source_ply_file in ply_files_list:
    # Extract the relative path from the source folder
    relative_path = os.path.relpath(source_ply_file, source_ply_folder)

    # Construct the destination path
    destination_ply_file = os.path.join(destination_base_folder, relative_path)

    # Ensure the destination folder exists
    os.makedirs(os.path.dirname(destination_ply_file), exist_ok=True)

    # Resize and save the .ply file as .npy
    resize_and_save_ply_as_npy(source_ply_file,
                               destination_base_folder,
                               max_shape)
