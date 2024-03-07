import numpy as np
from mayavi import mlab
from stl import mesh

from utils.preprocessing import adjust_black_white_levels, signal_loss_depthwise


def visualize_volume(vol_np_original: np.ndarray, fake: bool,
                     loss_depthwise: bool = True,
                     keypoints: np.ndarray | list = None,
                     text: str = None,
                     point_3d_mode: str = "point"):
    """Visualizes the 3D numpy OCT volume

    Volumes created from STL will have pixels below it turned off to simulate
    signal loss. Real OCT volumes will have the noise above and below
    removed which are at constant locations. Every voxel value > 0
    coordinate is identified and placed in a voxel grid for mayavi to
    visualize.

    Parameters
    ----------
    vol_np_original : np.ndarray
        3D numpy array of the OCT volume
    fake : bool
        Is the volume fake volume? Or real OCT volume from OCT machine?
    loss_depthwise : bool
        Do you want the synthetic volume to have pixels below another
        turned off to make it look more realistic?
    keypoints : np.ndarray | list
        3D coordinates of the keypoints to visualize.
        Supports a list of tuple(keypoints, color) (e.g. for GT and predicted keypoints visualization)
    text : str
        Text to display in the mayavi window (e.g. filepath of the volume)
    point_3d_mode : str
        points3d's mode of the glyphs. Options: "point", "cube", "sphere" etc
    """
    # Visualize OCT volume in mayavi
    if fake:
        vol_np_original = adjust_black_white_levels(vol_np_original,
                                                    black_threshold=0,
                                                    white_threshold=0.5)

        if loss_depthwise:
            vol_np_original = signal_loss_depthwise(vol_np_original)

    else:
        vol_np_original = vol_np_original.transpose((2, 1, 0))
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
                        # s,
                        mode=point_3d_mode)

    p3d.module_manager.scalar_lut_manager.lut.number_of_colors = len(s)
    p3d.module_manager.scalar_lut_manager.lut.table = lut

    # Plot the keypoints
    if keypoints is not None:
        if not isinstance(keypoints, list):
            keypoints = [(keypoints, (0, 1, 0))]

        scale = max(vol_np_original.shape) / 30

        for coordinates, color in keypoints:
            mlab.points3d(coordinates[:, 0],
                          coordinates[:, 1],
                          coordinates[:, 2],
                          color=color, scale_factor=scale, mode='sphere')

            for i, coord in enumerate(coordinates):
                mlab.text3d(coord[0], coord[1], coord[2], f"{i}", scale=scale, color=color)

    # Create an outline around the entire array
    mlab.outline(extent=[0, vol_np_original.shape[0],
                         0, vol_np_original.shape[1],
                         0, vol_np_original.shape[2]
                         ],
                 color=(1, 1, 1))

    # Use annotation to label the box
    if text is not None:
        mlab.text(0.01, 0.01, text, width=0.5, line_width=0.1, color=(0, 0, 1))

    # Set the default view along the -z axis
    mlab.view(azimuth=0, elevation=180)

    mlab.show()


def visualize_point_cloud(points: np.ndarray, keypoint_coordinates: np.ndarray = None):
    figure = mlab.figure(bgcolor=(1, 1, 1), size=(800, 600))
    x, y, z = points.T
    mlab.points3d(x, y, z, color=(0, 0, 1), mode='point')
    if keypoint_coordinates is not None:
        x_key, y_key, z_key = keypoint_coordinates.T
        mlab.points3d(x_key, y_key, z_key, color=(0, 1, 0), scale_factor=1.0, mode='sphere')
    mlab.show()


def visualize_stl(filepath, keypoints=None):
    stl_mesh_data = mesh.Mesh.from_file(filepath)
    vertices = stl_mesh_data.vectors.reshape((-1, 3))
    faces = np.arange(len(vertices)).reshape((-1, 3))

    figure = mlab.figure(bgcolor=(1, 1, 1), size=(800, 600))

    # Define the origin and base vectors
    origin = np.array([0, 0, 0])
    x_axis = np.array([1, 0, 0])
    y_axis = np.array([0, 1, 0])
    z_axis = np.array([0, 0, 1])

    # Scale factor for the base vectors
    scale_factor = 1.0

    # Display base vectors using quiver3d
    mlab.quiver3d(origin[0], origin[1], origin[2], x_axis[0], x_axis[1], x_axis[2], scale_factor=scale_factor,
                  color=(1, 0, 0), mode='arrow')
    mlab.quiver3d(origin[0], origin[1], origin[2], y_axis[0], y_axis[1], y_axis[2], scale_factor=scale_factor,
                  color=(0, 1, 0), mode='arrow')
    mlab.quiver3d(origin[0], origin[1], origin[2], z_axis[0], z_axis[1], z_axis[2], scale_factor=scale_factor,
                  color=(0, 0, 1), mode='arrow')

    mlab.triangular_mesh(vertices[:, 0], vertices[:, 1], vertices[:, 2], faces)

    if keypoints is not None:
        mlab.points3d(keypoints[:, 0], keypoints[:, 1], keypoints[:, 2], color=(1, 0, 0), scale_factor=1)

    mlab.show()


if __name__ == "__main__":
    pass

    # # Loop through files in the directory
    # directory_path = "./PointClouds/"
    #
    # max_shape = (157, 277, 165)  # Obtained from our real OCT volumes
    # for root, dirs, files in os.walk(directory_path):
    #     for filename in files:
    #         ply_file_path = os.path.join(root, filename)
    #
    #         # Resize and save the .ply file as .npy in corresponding folder
    #         resize_and_save_ply_as_npy(ply_file_path, max_shape, from_stl=True)
    #
    #         # np_file_path = ply_file_path.replace('.ply', '.npy').replace("PointClouds", "Synthetic_OCT")
    #         # print("Visualizing converted point cloud")
    #         # visualize_volume(np_file_path, True)
