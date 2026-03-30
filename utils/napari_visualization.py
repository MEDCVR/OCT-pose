import napari
import zarr
import dask.array as da
import numpy as np
import json
from config import main_cfg as config
from dataclasses import dataclass
from skimage import measure

def adjust_black_white_levels_dask(image: da.Array, black_threshold: int, white_threshold: int) -> da.Array:
    """Adjust black and white levels for contrast in dask array."""
    image = da.clip(image, black_threshold, white_threshold)
    image = (image - black_threshold) / (white_threshold - black_threshold)
    image = image * 255
    return image.astype(np.uint8)


def load_and_process_zarr(zarr_path: str, black_threshold: int, white_threshold: int) -> np.ndarray:
    """Load and process Zarr volume data with black and white level adjustment."""
    data = zarr.open(zarr_path, mode='r')
    data = da.from_zarr(data)  # Load as dask array for memory efficiency
    data = adjust_black_white_levels_dask(data, black_threshold, white_threshold)
    return data.compute()  # Return as numpy array


def create_keypoint_spheres(volume_shape, keypoints, radius=2, scale_factors=(1, 1, 1)):
    """Generate a binary volume with spherical regions at keypoint locations, considering scale factors."""
    labels = np.zeros(volume_shape, dtype=np.uint8)

    # Adjust the radius according to the scale factors
    scaled_radius = (
        radius / scale_factors[0],
        radius / scale_factors[1],
        radius / scale_factors[2]
    )

    for kp in keypoints:
        x, y, z = map(int, np.floor(kp))
        xs, ys, zs = np.ogrid[
                     -x:volume_shape[0] - x,
                     -y:volume_shape[1] - y,
                     -z:volume_shape[2] - z
                     ]
        mask = (
                       (xs * scale_factors[0]) ** 2 +
                       (ys * scale_factors[1]) ** 2 +
                       (zs * scale_factors[2]) ** 2
               ) <= radius ** 2
        labels[mask] = 1  # Mark sphere in label array
    return labels


def visualize_in_napari(volume_data: np.ndarray, keypoints: np.ndarray = None,
                        scale_factors=(1, 1, 1), sphere_radius=2,
                        black_threshold=130, white_threshold=160):
    """
    Visualizes a 3D volume with spherical markers for keypoints in Napari.

    Parameters
    ----------
    volume_data : np.ndarray
        3D numpy array of the volume data to visualize.
    keypoints : np.ndarray
        Nx3 numpy array of keypoint coordinates.
    scale_factors : tuple
        Scale factors for the axes to adjust the physical aspect ratio.
    sphere_radius : int
        Radius of spheres to place at keypoints.
    black_threshold : int
        Threshold for black level adjustment in volume data.
    white_threshold : int
        Threshold for white level adjustment in volume data.
    """
    # Adjust black and white levels if necessary
    data = da.from_array(volume_data, chunks=(137, 242, 144))
    volume_data = adjust_black_white_levels_dask(data, black_threshold, white_threshold).compute()
    #data = volume_data
    #volume_data = adjust_black_white_levels_dask(data, black_threshold, white_threshold)
    
    # Initialize the Napari viewer
    viewer = napari.Viewer()

    # Add the 3D volume layer
    layer = viewer.add_image(volume_data, name='Volume', scale=scale_factors, rgb=False)
    layer.rendering = 'attenuated_mip'
    layer.colormap = 'gray'
    layer.depiction = 'volume'
    layer.blending = 'additive'
    layer.interpolation3d = 'nearest'
    viewer.dims.ndisplay = 3

    # Create a label layer with spheres at keypoints
    if keypoints is not None:
        labels = create_keypoint_spheres(volume_data.shape, keypoints, radius=sphere_radius,
                                         scale_factors=scale_factors)
        viewer.add_labels(labels, name='Keypoints', scale=scale_factors, opacity=0.9)
                          #color={0: 'red', 1: (1, 0.1, 0.3, 1)})


    # Add a white wireframe cube showing the volume bounds
    from itertools import product

    # Volume shape in voxels
    z, y, x = volume_data.shape

    # Generate the 8 corners (0 or max in each dimension)
    corners = np.array(list(product([0, z], [0, y], [0, x])), dtype=float)
    # Convert to physical space
    corners *= scale_factors

    # Define the 12 edges as index pairs into corners
    edges = [
        (0,1), (0,2), (0,4),
        (1,3), (1,5),
        (2,3), (2,6),
        (3,7),
        (4,5), (4,6),
        (5,7),
        (6,7),
    ]

    # Build line segments
    lines = [[corners[start], corners[end]] for start, end in edges]

    # Draw the cube
    viewer.add_shapes(
        lines,
        shape_type='line',
        edge_color='white',
        edge_width=20,
        name='Volume Cube'
    )


    viewer.camera.angles = (45, 50, -35)
    viewer.camera.angles = (0, -45, -95)
    viewer.camera.zoom = 0.03

    # Start the Napari viewer
    napari.run()


# Example usage
if __name__ == "__main__":
    import lib.data_transforms as trans

    data_root = r"E:\pose-estimation\samples\train_data\July 5\other_objects\1_preview.npy"
    label_root = r"E:\pose-estimation\samples\train_labels\July 5\other_objects\1.json"

    #data_root = r"F:\pose-estimation\Gripper\July 25\mirror\1.npy"
    data_root = r"F:\pose-estimation\Gripper\July 5\other_objects\1.npy"
    #data_root = r"F:\pose-estimation\Gripper\July 17\occlusion\3.npy"
    #data_root = r"F:\pose-estimation\Gripper\Feb 14\ofv\1.npy"

    # Define scale factors based on your data properties
    scaling_factors = (15.876 * 40,  9.375, 13.481)
    scaling_factors = (15.876, 9.375, 13.481)

    # Set black and white threshold for contrast adjustment
    black_threshold = 130
    white_threshold = 160

    # Load data (using npy file here, replace with load_and_process_zarr if needed)
    data = np.load(data_root)[0]
    data = np.transpose(data, (0, 2, 1))
    data = np.flip(data, axis=1)

    # Remove noise in the volume
    data[:, -10:, :] = 0  # Remove the noise at the top of volume
    data[:, :60, :] = 0  # Remove the noise at the bottom of volume
    data[-20:, :, :] = 0  # Remove the noise at side of volume
    
    data[:, 630:640, :] = 0  # Remove the noise at the middle of volume


    # Load keypoints and adjust for the volume shape
    with open(label_root, "r") as f:
        data_json = json.load(f)
        keypoints = np.array(data_json["keypoints"])
        keypoints = keypoints / data_json["volume_size"] * data.shape
    
    #vol_dict = trans.transform_keypoints(data, keypoints, volume_path='', config=config, augmentations=[])
    #keypoints = vol_dict[2]["keypoints"]
    #data = vol_dict[0].detach().cpu().numpy().squeeze()
    #vol_dict = trans.transform_dense_heatmap(data, keypoints, '', config=config, augmentations=None, cube=False)
    #keypoints = vol_dict['keypoints']
    #data = vol_dict['input'].detach().cpu().numpy().squeeze()



    print('Vol_shape:', data.shape)
    # Visualize the volume with spherical keypoints in Napari
    # visualize_in_napari(data, keypoints=keypoints)
    visualize_in_napari(
       data,
       keypoints=keypoints,
       scale_factors=scaling_factors,
       sphere_radius=200,
       black_threshold=black_threshold,
       white_threshold=white_threshold
    )
