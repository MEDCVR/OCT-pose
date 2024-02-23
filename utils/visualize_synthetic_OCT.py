import SimpleITK as sitk
import numpy as np
from scipy.ndimage import binary_dilation
from .preprocessing import adjust_black_white_levels, signal_loss_depthwise
from .pt_to_OCT import resize_and_save_ply_as_npy
import os
from mayavi import mlab
import open3d as o3d


def visualize_volume(file_path: str, fake: bool,
                     loss_depthwise: bool = True):
    """Visualizes the 3D numpy OCT volume

    Volumes created from STL will have pixels below it turned off to simulate
    signal loss. Real OCT volumes will have the noise above and below
    removed which are at constant locations. Every voxel value > 0
    coordinate is identified and placed in a voxel grid for mayavi to
    visualize.

    Parameters
    ----------
    file_path : str
        Path to the file to visualize volume
    fake : bool
        Is the volume fake volume? Or real OCT volume from OCT machine?
    loss_depthwise : bool
        Do you want the synthetic volume to have pixels below another
        turned off to make it look more realistic?

    """
    # Visualize OCT volume in mayavi

    if fake:
        vol_np_original = np.load(file_path)
        vol_np_original = adjust_black_white_levels(vol_np_original,
                                                    black_threshold=0,
                                                    white_threshold=0.5)

        if loss_depthwise:
            vol_np_original = signal_loss_depthwise(vol_np_original)

    else:
        vol_np_original = np.load(file_path).transpose((2, 1, 0))
        # vol_np_original = vol_np_original[::slice_step, ::slice_step, ::slice_step]
        # vol_np_original = np.load(file_path)[0].transpose((2, 1, 0))
        vol_np_original = adjust_black_white_levels(vol_np_original,
                                                    black_threshold=135,
                                                    white_threshold=150)
        vol_np_original[:, :, :10] = 0  # Remove the noise at the top of volume
        # vol_np_original[:, :, 60:] = 0  # Remove the noise at the bot of volume

    white_voxel_coords = np.column_stack(np.where(vol_np_original > 0))
    print("Unique voxel values in 3D array:", np.unique(vol_np_original))
    print("Shape of 3D array:", vol_np_original.shape)
    print("Total number of elements in array:", white_voxel_coords.shape)

    # Visualize in 3D
    # vol = sitk.GetImageFromArray(vol_np_original)
    # sitk.Show(vol)

    s = np.arange(white_voxel_coords.shape[0])
    # Create and populate lookup table (the integer index in s corresponding
    # to the point will be used as the row in the lookup table
    lut = np.zeros((len(s), 4))

    for i in s:
        x = white_voxel_coords[i, 0]
        y = white_voxel_coords[i, 1]
        z = white_voxel_coords[i, 2]
        lut[i, :] = [vol_np_original[x, y, z],
                     vol_np_original[x, y, z],
                     vol_np_original[x, y, z], 255]


    fig = mlab.figure(bgcolor=(0, 0, 0), size=(600, 600))

    # Plot the points, update its lookup table
    p3d = mlab.points3d(white_voxel_coords[:, 0],
                        white_voxel_coords[:, 1],
                        white_voxel_coords[:, 2],
                        s, mode="point")

    p3d.module_manager.scalar_lut_manager.lut.number_of_colors = len(s)
    p3d.module_manager.scalar_lut_manager.lut.table = lut

    # Create an outline around the entire array
    mlab.outline(extent=[0, vol_np_original.shape[0],
                         0, vol_np_original.shape[1],
                         0, vol_np_original.shape[2]
                         ],
                 color=(1, 1, 1))

    # Use annotation to label the box
    mlab.text(0.5, 0.5, file_path, width=0.5, line_width=0.1, color=(1, 0, 0))
    # Set the default view along the -z axis
    mlab.view(azimuth=0, elevation=180)


    mlab.show()


def visualize_point_cloud(path):
    point_cloud_o3d = o3d.io.read_point_cloud(path)
    point_cloud = np.asarray(point_cloud_o3d.points)
    x, y, z = point_cloud.T
    figure = mlab.figure(bgcolor=(1, 1, 1), size=(800, 600))
    points = mlab.points3d(x, y, z, color=(0, 0, 1), mode='point')
    mlab.show()


if __name__ == "__main__":
    # file_path = './Synthetic_OCT/Side1/set8_2_44.npy'
    # file_path = './set6_3.npy'
    visualize_volume('./test_npy/set3_1_142.npy', True)
    # visualize_volume('./set6_3.npy', False)

    vol_np_original = np.load("./set6_3.npy")
    print(vol_np_original.dtype)
    vol_np_original = np.load("./Synthetic_OCT/Bot1/set8_1_110.npy")
    print(vol_np_original.dtype)

    ''' 
    # Loop through files in the directory
    directory_path = "./PointClouds/"

    max_shape = (157, 277, 165)  # Obtained from our real OCT volumes
    for root, dirs, files in os.walk(directory_path):
        for filename in files:
            ply_file_path = os.path.join(root, filename)

            # Resize and save the .ply file as .npy in corresponding folder
            resize_and_save_ply_as_npy(ply_file_path, max_shape, from_stl=True)

            # np_file_path = ply_file_path.replace('.ply', '.npy').replace("PointClouds", "Synthetic_OCT")
            # print("Visualizing converted point cloud")
            # visualize_volume(np_file_path, True)
    '''
