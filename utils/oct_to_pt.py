import open3d
import numpy as np
from .preprocessing import adjust_black_white_levels


def createPointCloud(filename: str, arr: np.ndarray):
    """Generate points from volume

    Receives name of output file and array of points where voxel is
    nonzero to generate point cloud file

    Parameters
    ----------
    filename : str
        File name for saving point cloud
    arr : ndarray
        numpy array of x,y,z coord of non-zero voxels (shape = (points, 3)).

    """
    # open file and write boilerplate header
    file = open(filename, 'w')
    file.write("ply\n")
    file.write("format ascii 1.0\n")

    # count number of vertices
    num_verts = arr.shape[0]
    file.write("element vertex " + str(num_verts) + "\n")
    file.write("property float32 x\n")
    file.write("property float32 y\n")
    file.write("property float32 z\n")
    file.write("end_header\n")

    # write points
    point_count = 0
    for point in arr:
        # progress check
        point_count += 1
        if point_count % 1000 == 0:
            print("Point: " + str(point_count) + " of " + str(len(arr)))
        # create file string
        out_str = ""
        for axis in point:
            out_str += str(axis) + " "

        out_str = out_str[:-1]  # dump the extra space
        out_str += "\n"
        file.write(out_str)
    file.close()


def plot_point_clouds(filepath: str):
    """Plotting Point Clouds

    Uses Open3D to plot and display the point clouds

    Parameters
    ----------
    filepath : str
        path to point cloud file .ply

    """

    cloud = open3d.io.read_point_cloud(filepath)  # Read the point cloud
    open3d.visualization.draw_geometries([cloud])  # Visualize the point cloud


def octVolume_to_pointCloud(oct_volume: np.ndarray, output_filename: str,
                            display_point_cloud: bool, scale: bool = True):

    # 1152 (165) axis first, 1936 (277) axis second, and 1096 (157) axis third
    oct_volume = oct_volume.transpose((2, 1, 0))
    
    # Ensure furthest most corner is white so volume retains size
    oct_volume[-1, -1, -1] = 255
    
    # Identify coordinates of non-zero voxels from oct_volume
    non_zero_voxel_coords = np.transpose(np.nonzero(oct_volume))

    # Find the maximum values along each dimension (axis=0)
    max_values = np.max(non_zero_voxel_coords, axis=0)
    print("Maximum values along each dimension:", max_values)

    # Scale the OCT points to real-world dimensions.
    # The points should be scaled because CAD model points will be to scale.
    # It is expected that GAN will create the realistic unscaled OCT volume.
    if scale:
        scaled_coords = non_zero_voxel_coords * np.array([[15.9, 13.5, 9.4]])
        print("Scaling point clouds")
        createPointCloud(output_filename, scaled_coords)

    else:
        createPointCloud(output_filename, non_zero_voxel_coords)

    if display_point_cloud:
        plot_point_clouds(output_filename)


# Function to process a single .npy file
def process_npy_file(npy_file_path: str, save_pt_path: str,
                     display_point_cloud: bool):

    # Load the 3D OCT volume numpy array
    oct_volume = np.load(npy_file_path, allow_pickle=True)  # [0]

    # print(oct_volume.shape)

    # Add a corner voxel to mark shape of volume in pt_to_oct.py
    # oct_volume[-1:-1:-1] = 255
    oct_volume[:10, :, :] = 0  # Remove the noise at the top of the volume

    # Apply black and white level adjustments
    oct_volume = adjust_black_white_levels(oct_volume,
                                           black_threshold=135,
                                           white_threshold=150)

    octVolume_to_pointCloud(oct_volume, save_pt_path,
                            display_point_cloud)


if __name__ == "__main__":
    ply_file_path = "/Users/nirmal/Documents/Coding/xSEED/pose/test_ply/set3_1_142.ply"
    plot_point_clouds(ply_file_path)

    # npy_file_path = "/Users/nirmal/Documents/Coding/xSEED/pose/set6_3.npy"
    # save_pt_path = "/Users/nirmal/Documents/Coding/xSEED/pose/test_ply/real.ply"

    # process_npy_file(npy_file_path, save_pt_path, display_point_cloud=True)
