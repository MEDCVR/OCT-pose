import numpy as np
from mayavi import mlab
#from stl import mesh
import torch
from utils.preprocessing import adjust_black_white_levels
import json
from math import radians as rad
from annotation.util import load_npy
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
#import pointcloud.pcloud_util as pc_util
from datasets.util import farthest_point_sample, pc_normalize


def visualize_volume(vol_np_original: np.ndarray,
                     keypoints: np.ndarray | list = None, heatmaps: np.ndarray = None,
                     text: str = None, point_3d_mode: str = "point", adjust_black_white: bool = True, outline=True):
    """
    Visualizes the 3D numpy OCT volume using Mayavi. Additionally, it can visualize keypoints and heatmaps.
    Assumes the input volume is float32 in range [0, 1].

    Parameters
    ----------
    vol_np_original : np.ndarray
        3D numpy array of the OCT volume (float32, range [0, 1])
    keypoints : np.ndarray | list
        3D coordinates of the keypoints to visualize.
        Supports a list of tuple(keypoints, color) (e.g. for GT and predicted keypoints visualization)
    heatmaps : np.ndarray
        3D numpy array of the heatmaps to visualize
    text : str
        Text to display in the mayavi window (e.g. filepath of the volume)
    point_3d_mode : str
        points3d's mode of the glyphs. Options: "point", "cube", "sphere" etc
    adjust_black_white : bool
        Adjust the black and white levels of the volume to make it more visible
    outline : bool
        Draws an outline box representing the volume shape, and origin axes if set True
    """
    vol_np_original = (vol_np_original * 255).astype(np.uint8)
    if adjust_black_white:
        vol_np_original = adjust_black_white_levels(vol_np_original, black_threshold=130, white_threshold=160)

    white_voxel_coords = np.column_stack(np.where(vol_np_original > 0))
    print("Unique voxel values in 3D array:", np.unique(vol_np_original))
    print("Shape of 3D array:", vol_np_original.shape)
    print("Total number of elements in array:", white_voxel_coords.shape)

    mlab.figure(bgcolor=(0, 0, 0), size=(600, 600))

    # Plot the points, update its lookup table
    white_voxel_values = vol_np_original[white_voxel_coords[:, 0], white_voxel_coords[:, 1], white_voxel_coords[:, 2]]
    mlab.points3d(white_voxel_coords[:, 0], white_voxel_coords[:, 1], white_voxel_coords[:, 2], white_voxel_values,
                  mode=point_3d_mode)

    # Plot the keypoints
    if keypoints is not None:
        if not isinstance(keypoints, list):
            keypoints = [(keypoints, (0, 1, 0))]

        scale = max(vol_np_original.shape) / 60

        for coordinates, color in keypoints:
            mlab.points3d(coordinates[:, 0], coordinates[:, 1], coordinates[:, 2],
                          color=color, scale_factor=scale, mode='sphere')

            for i, coord in enumerate(coordinates):
                mlab.text3d(coord[0], coord[1], coord[2], f"{i}", scale=scale, color=color)

    # Plot the heatmaps
    if heatmaps is not None:
        for i in range(heatmaps.shape[0]):
            def colors(heatmap, x, y, z):
                colors = np.zeros((len(x), 4), dtype=np.uint8)
                colors[:, 0] = (heatmap[x, y, z] * 255.0).astype(np.uint8)
                colors[:, 1] = 0
                colors[:, 2] = 0
                colors[:, 3] = 255  # alpha
                return colors

            heatmap = heatmaps[i]
            x, y, z = np.where(heatmap > 0.1)
            assert len(x) > 0
            pts = mlab.points3d(x, y, z, np.arange(len(x)), scale_factor=1.0, mode='cube')
            pts.glyph.color_mode = 'color_by_scalar'  # scalars (4th argument) will be used to index lut table below
            pts.glyph.scale_mode = 'data_scaling_off'  # Disable scaling by scalar
            pts.module_manager.scalar_lut_manager.lut.table = colors(heatmap, x, y, z)

    # Create an outline around the entire array
    if outline:
        mlab.outline(extent=[0, vol_np_original.shape[0], 0, vol_np_original.shape[1], 0, vol_np_original.shape[2]],
                    color=(1, 1, 1))

    # Use annotation to label the box
    if text is not None:
        mlab.text(0.01, 0.01, text, width=0.5, line_width=0.1, color=(0, 0, 1))

    # Unit vectors
    if outline:
        mlab.quiver3d(0, 0, 0, 1, 0, 0, scale_factor=10, color=(1, 0, 0), mode='arrow')
        mlab.quiver3d(0, 0, 0, 0, 1, 0, scale_factor=10, color=(0, 1, 0), mode='arrow')
        mlab.quiver3d(0, 0, 0, 0, 0, 1, scale_factor=10, color=(0, 0, 1), mode='arrow')

    # Set the default view along the -z axis
    mlab.view(azimuth=0, elevation=180)

    mlab.show()



def rotation_matrix(rx, ry, rz):
    """Compute rotation matrix from Euler angles."""
    R_x = np.array([[1, 0, 0],
                    [0, np.cos(rx), -np.sin(rx)],
                    [0, np.sin(rx), np.cos(rx)]])
    
    R_y = np.array([[np.cos(ry), 0, np.sin(ry)],
                    [0, 1, 0],
                    [-np.sin(ry), 0, np.cos(ry)]])
    
    R_z = np.array([[np.cos(rz), -np.sin(rz), 0],
                    [np.sin(rz), np.cos(rz), 0],
                    [0, 0, 1]])
    
    R = np.dot(R_z, np.dot(R_y, R_x))
    return R

def create_bounding_box(box_params):
    """Create the vertices of the bounding box given its dimensions and rotation."""
    # Define the 8 vertices of the bounding box
    x, y, z, dx, dy, dz, rx, ry, rz = box_params
    vertices = np.array([[dx/2, dy/2, dz],
                         [-dx/2, dy/2, dz],
                         [-dx/2, -dy/2, dz],
                         [dx/2, -dy/2, dz],
                         [dx/2, dy/2, 0],
                         [-dx/2, dy/2, 0],
                         [-dx/2, -dy/2, 0],
                         [dx/2, -dy/2, 0]])
    
    # Create the rotation matrix
    R = rotation_matrix(rad(rx), rad(ry), rad(rz))
    
    # Rotate and translate the vertices
    rotated_vertices = np.dot(vertices, R.T) + np.array([x, y, z])
    
    return rotated_vertices

def plot_bounding_box(vertices):
    """Plot the bounding box using Mayavi."""
    edges = [[0, 1], [1, 2], [2, 3], [3, 0],
             [4, 5], [5, 6], [6, 7], [7, 4],
             [0, 4], [1, 5], [2, 6], [3, 7]]
    
    for edge in edges:
        p1 = vertices[edge[0]]
        p2 = vertices[edge[1]]
        mlab.plot3d([p1[0], p2[0]], [p1[1], p2[1]], [p1[2], p2[2]], color=(1, 0, 0), tube_radius=.5, line_width=1)


def box_plot_old(box_points):
    # Reshape box points to (num_points, 3)
        #box_points = box_points.reshape((-1, 3))
        num_boxes = int(box_points.shape[0]/8)
        # Iterate over boxes and plot
        for box in range(num_boxes):
            min_idx = box*8
            max_idx = box*8 + 8
            current_box = box_points[min_idx:max_idx, :]
            for i in range(8):
                p1 = current_box[i, :]
                if i < 3:
                    p2 = current_box[i+1, :]
                    mlab.plot3d([p1[0], p2[0]], [p1[1], p2[1]], [p1[2], p2[2]], color=(1, 0, 0), tube_radius=.5)
                    p2 = current_box[i+4, :]
                    mlab.plot3d([p1[0], p2[0]], [p1[1], p2[1]], [p1[2], p2[2]], color=(1, 0, 0), tube_radius=.5)
                elif i == 3:
                    p2 = current_box[0, :]
                    mlab.plot3d([p1[0], p2[0]], [p1[1], p2[1]], [p1[2], p2[2]], color=(1, 0, 0), tube_radius=.5)
                    p2 = current_box[i+4, :]
                    mlab.plot3d([p1[0], p2[0]], [p1[1], p2[1]], [p1[2], p2[2]], color=(1, 0, 0), tube_radius=.5)
                elif i > 3 and i < 7:
                    p2 = current_box[i+1, :]
                    mlab.plot3d([p1[0], p2[0]], [p1[1], p2[1]], [p1[2], p2[2]], color=(1, 0, 0), tube_radius=.5)
                elif i == 7:
                    p2 = current_box[4, :]
                    mlab.plot3d([p1[0], p2[0]], [p1[1], p2[1]], [p1[2], p2[2]], color=(1, 0, 0), tube_radius=.5)


def visualize_tensor_volume_with_bounding_boxes(vol_original: torch.tensor, box_points: np.ndarray):
    """
    Wrapper for visualize_volume_with_bounding_boxes that first converts from a tensor to a numpy array. 
    """
    vol_np = vol_original.detach().cpu().numpy()
    # Remove Channel dim
    vol_np = vol_np.squeeze()
    visualize_volume_with_bounding_boxes(vol_np, box_points)

def visualize_volume_with_bounding_boxes(vol_np_original: np.ndarray,
                     box_points: np.ndarray = None, point_3d_mode: str = "point", text: str = None, adjust_black_white: bool = True):
    """
    Visualizes the 3D numpy OCT volume using Mayavi. Additionally, it can visualize keypoints and heatmaps.
    Assumes the input volume is float32 in range [0, 1].

    Parameters
    ----------
    vol_np_original : np.ndarray
        3D numpy array of the OCT volume (float32, range [0, 1])
    keypoints : np.ndarray | list
        3D coordinates of the keypoints to visualize.
        Supports a list of tuple(keypoints, color) (e.g. for GT and predicted keypoints visualization)
    adjust_black_white : bool
        Adjust the black and white levels of the volume to make it more visible
    """
    vol_np_original = (vol_np_original * 255).astype(np.uint8)
    if adjust_black_white:
        vol_np_original = adjust_black_white_levels(vol_np_original, black_threshold=130, white_threshold=160)

    white_voxel_coords = np.column_stack(np.where(vol_np_original > 0))
    print("Unique voxel values in 3D array:", np.unique(vol_np_original))
    print("Shape of 3D array:", vol_np_original.shape)
    print("Total number of elements in array:", white_voxel_coords.shape)

    mlab.figure(bgcolor=(0, 0, 0), size=(600, 600))

    # Plot the points, update its lookup table
    white_voxel_values = vol_np_original[white_voxel_coords[:, 0], white_voxel_coords[:, 1], white_voxel_coords[:, 2]]
    mlab.points3d(white_voxel_coords[:, 0], white_voxel_coords[:, 1], white_voxel_coords[:, 2], white_voxel_values,
                  mode=point_3d_mode)

    # Plot the keypoints
    if box_points is not None:
        box0 = create_bounding_box(box_points[0, :])
        box1 = create_bounding_box(box_points[1, :])
        box2 = create_bounding_box(box_points[2, :])
        plot_bounding_box(box0)
        plot_bounding_box(box1)
        plot_bounding_box(box2)

    # Create an outline around the entire array
    mlab.outline(extent=[0, vol_np_original.shape[0], 0, vol_np_original.shape[1], 0, vol_np_original.shape[2]],
                 color=(1, 1, 1))

    # Use annotation to label the box
    if text is not None:
        mlab.text(0.01, 0.01, text, width=0.5, line_width=0.1, color=(0, 0, 1))

    # Unit vectors
    mlab.quiver3d(0, 0, 0, 1, 0, 0, scale_factor=10, color=(1, 0, 0), mode='arrow')
    mlab.quiver3d(0, 0, 0, 0, 1, 0, scale_factor=10, color=(0, 1, 0), mode='arrow')
    mlab.quiver3d(0, 0, 0, 0, 0, 1, scale_factor=10, color=(0, 0, 1), mode='arrow')

    # Set the default view along the -z axis
    mlab.view(azimuth=0, elevation=180)

    mlab.show()

def visualize_point_cloud(points: np.ndarray, keypoint_coordinates: np.ndarray = None, intensities : np.ndarray = None):
    mlab.figure(bgcolor=(1, 1, 1), size=(800, 600))
    points = points.T
    x, y, z = points
    if intensities is not None:
        mlab.points3d(x, y, z, intensities, mode='point', scale_factor=0.1)
    else:
        mlab.points3d(x, y, z, color=(0, 0, 1), mode='point', scale_factor=0.1)
    
    if keypoint_coordinates is not None:
        x_key, y_key, z_key = keypoint_coordinates.T
        mlab.points3d(x_key, y_key, z_key, color=(0, 1, 0), scale_factor=5, mode='sphere')
    mlab.show()

def visualize_point_cloud_tensor(points: torch.tensor, keypoint_coordinates: torch.tensor = None, scale=None):
    points = points.detach().cpu().numpy()
    
    #if keypoint_coordinates is not None:
    #    keypoint_coordinates = keypoint_coordinates.detach().cpu().numpy()
    #    keypoint_coordinates = np.reshape(keypoint_coordinates, (-1, 3))
    
    if scale is not None:
        points = points * scale
        if keypoint_coordinates is not None:
            keypoint_coordinates = keypoint_coordinates * scale

    visualize_point_cloud(points.T, keypoint_coordinates)

def visualize_vector_field_with_point_cloud(points, vectors, keypoints=None):
    """
    Visualizes a 3D vector field together with a point cloud using Mayavi.

    Parameters:
    - points: Nx3 array of point coordinates
    - vectors: Nx3 array of vector values
    """
    points = points.T
    # Create a point cloud
    mlab.points3d(points[:, 0], points[:, 1], points[:, 2], mode='point', scale_factor=0.1, color=(0, 0, 1))

    # Normalize vectors for better visualization
    #normalized_vectors = vectors / np.linalg.norm(vectors, axis=1)[:, np.newaxis]
    normalized_vectors = vectors

    # Create a quiver (vector field)
    start_points = points
    end_points = points + normalized_vectors * 0.1  # Scale vectors for better visibility

    mlab.quiver3d(start_points[:, 0], start_points[:, 1], start_points[:, 2],
                   normalized_vectors[:, 0], normalized_vectors[:, 1], normalized_vectors[:, 2],
                   scale_factor=0.01, color=(1, 0, 0))
    
    # Visualize keypoints as well if given
    if keypoints is not None:
        x_key, y_key, z_key = keypoints.T
        mlab.points3d(x_key, y_key, z_key, color=(0, 1, 0), scale_factor=0.05, mode='sphere')

    # Set axes and title
    mlab.axes(xlabel='X', ylabel='Y', zlabel='Z')
    mlab.title('3D Vector Field and Point Cloud')
    
    # Show the visualization
    mlab.show()

def visualize_pcheatmap_tensor(points : torch.tensor, heatmap : torch.tensor, keypoints : np.ndarray=None, keypoint_num : int = 3):
    '''Visualizes a heatmap for point clouds'''
    heatmap = heatmap.detach().cpu().numpy()
    if isinstance(points, torch.tensor):
        points = points.detach().cpu().numpy()
    num_keypoints = int(heatmap.shape[1]/4)
    visualize_point_cloud(points, keypoint_coordinates=keypoints, intensities=heatmap[:, keypoint_num])
    visualize_vector_field_with_point_cloud(points, heatmap[:, num_keypoints+keypoint_num*3:num_keypoints+keypoint_num*3+3], keypoints)


def visualize_stl(numpy_stl_mesh, keypoints=None):
    vertices = numpy_stl_mesh.vectors.reshape((-1, 3))
    faces = np.arange(len(vertices)).reshape((-1, 3))

    mlab.figure(bgcolor=(1, 1, 1), size=(800, 600))

    # Define the origin and base vectors
    origin = np.array([0, 0, 0])
    x_axis = np.array([1, 0, 0])
    y_axis = np.array([0, 1, 0])
    z_axis = np.array([0, 0, 1])

    # Scale factor for the base vectors
    scale_factor = 1.0

    # Display base vectors using quiver3d
    mlab.quiver3d(origin[0], origin[1], origin[2], x_axis[0], x_axis[1], x_axis[2],
                  scale_factor=scale_factor, color=(1, 0, 0), mode='arrow')
    mlab.quiver3d(origin[0], origin[1], origin[2], y_axis[0], y_axis[1], y_axis[2],
                  scale_factor=scale_factor, color=(0, 1, 0), mode='arrow')
    mlab.quiver3d(origin[0], origin[1], origin[2], z_axis[0], z_axis[1], z_axis[2],
                  scale_factor=scale_factor, color=(0, 0, 1), mode='arrow')

    mlab.triangular_mesh(vertices[:, 0], vertices[:, 1], vertices[:, 2], faces, opacity=0.5)

    if keypoints is not None:
        mlab.points3d(keypoints[:, 0], keypoints[:, 1], keypoints[:, 2], color=(1, 0, 0), scale_factor=0.5)

    mlab.show()

def get_box_params_from_json(json_path):
    f = open(label_path, "r")

    data_json = json.load(f)
    

    box_params = np.zeros((3, 9))
    for i in range(3):
        boxname = "bbox" + str(i)
        box = data_json[boxname]
        result = box.items()
        data = list(result)
        arr = np.array(data)
        box_params[i, :] = arr[:, 1].astype(np.float32)

    return box_params

if __name__ == "__main__":
    #pass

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

    # Visualize sample volume instead 
    vol_path = 'D:\\UofT\\code libs\\pose\\Data\\ISMR OCT Data - 28 Slices\\side_1\\set10_2_artprev.npy'
    label_path = 'D:\\UofT\\code libs\\pose\Data\\ISMR OCT Data - 28 Slices\\labels all\\side_1\\set10_2.json'

    # Load volume
    #vol = load_npy(vol_path)
    volume = np.load(vol_path) / 255.0
    volume = volume.squeeze()
    volume = np.transpose(volume, (0, 2, 1))
    volume = np.flip(volume, axis=1)

    #For point cloud
    vol_shape_orig = np.array(volume.shape)
    volume = volume[:, ::5, ::5]
    vol_shape_ds = np.array(volume.shape)
    point_set = pc_util.convert_volume_to_pcloud(volume, 0.6)
    npoints = 13000
    point_set = farthest_point_sample(point_set, npoints)
    point_set = point_set / vol_shape_ds[None, :]
    with open(label_path, "r") as f:
            data_json = json.load(f)
            keypoints = np.array(data_json["keypoints"])
            keypoints = keypoints / data_json["volume_size"]
    
    #box_params = get_box_params_from_json(label_path)
    #with open(label_path, "r") as f:
    #    data_json = json.load(f)
    #    keypoints = np.array(data_json["keypoints"])
    

    #visualize_volume_with_bounding_boxes(vol, box_params)
    #visualize_volume(vol, keypoints=None)
    visualize_point_cloud(point_set.T, keypoints)