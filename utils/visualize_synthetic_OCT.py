import numpy as np
import open3d as o3d
from mayavi import mlab

from utils.keypoint_model import get_keypoints
from utils.preprocessing import adjust_black_white_levels, signal_loss_depthwise
from utils.util import rotate_3d_points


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


def visualize_point_cloud(path, theta1=0, theta2=0, gripper_origin=None):
    if gripper_origin is None:
        gripper_origin = [0.0, 0.0, 0.0]  # it's not safe to use mutable default arguments

    keypoints = get_keypoints(theta1, theta2) + np.array(gripper_origin)
    keypoints = rotate_3d_points(keypoints, [0, 0, 180], gripper_origin)
    x_key, y_key, z_key = keypoints.T

    point_cloud_o3d = o3d.io.read_point_cloud(path)
    point_cloud = np.asarray(point_cloud_o3d.points)
    x, y, z = point_cloud.T
    figure = mlab.figure(bgcolor=(1, 1, 1), size=(800, 600))
    points = mlab.points3d(x, y, z, color=(0, 0, 1), mode='point')
    keypoints = mlab.points3d(x_key, y_key, z_key, color=(0, 1, 0), scale_factor=1.0, mode='sphere')
    mlab.show()


if __name__ == "__main__":
    from datasets.ismr_dataset import ISMRDataset, ISMRSampleType as Type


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


    # Bot1, Top2, Side1, Side2: [2.0, 2.5, 1.5]
    # For Bot2, Top1: [15.2, 2.5, 1.5]
    gripper_origin = [2.0, 2.5, 1.5]

    ds = ISMRDataset(root_dir="C:/Data/OCT/Synthetic Point Clouds", transform=transform)
    filepath, theta1, theta2 = ds.get_item(Type.Top1, 24)
    print(filepath, theta1, theta2)

    # visualize_point_cloud(filepath, theta1=theta1, theta2=theta2, gripper_origin=gripper_origin)
    # visualize_point_cloud('C:/Data/OCT/Synthetic Point Clouds/Bot1/set6_1_116.ply', theta1=180 - 116, theta2=0,
    #                       gripper_origin=gripper_origin)

    visualize_volume("C:/Data/OCT/Synthetic Point Clouds/Bot1/set9_2_100.npy", fake=True, loss_depthwise=False)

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
