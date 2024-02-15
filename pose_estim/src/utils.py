import numpy as np
from scipy.ndimage import binary_erosion, binary_dilation
from mayavi import mlab
import torch

def adjust_black_white_levels(data: np.ndarray,
                              black_threshold: int,
                              white_threshold: int) -> np.ndarray:
    """
    Apply Black and White level thresholds.
    For testing to see optimal thresholds,
    only supply a few slices to speed up process.
    Args:
        data (array): Input 3D numpy array data of type uint8.
        black_threshold (int): Black level threshold in decibels.
        white_threshold (int): White level threshold in decibels.

    Returns:
        array: Adjusted image array of type uint8.
    """

    image = data.astype(np.float32)

    # Apply black and white level threshold
    # Equivalent to but faster than np.minimum(white_threshold,
    #                               np.maximum(image, black_threshold))
    image = np.clip(image, black_threshold, white_threshold)

    # Normalize the thresholded image to [0, 1] range
    image = (image - black_threshold) / (white_threshold - black_threshold)

    # Convert the normalized image back to the original [0, 255] range
    image = image * 255
    image = image.astype(np.uint8)

    return image


def visualize_scan(volume : np.array):
    vol_np_original = volume.transpose((2, 1, 0))
    vol_np_original = adjust_black_white_levels(vol_np_original,
                                                black_threshold=0,
                                                white_threshold=0.5)
    # Example: Apply 3D binary erosion
    erosion_radius = 1
    eroded_voxel_grid = binary_erosion(vol_np_original,
                                    iterations=erosion_radius)

    # Example: Apply 3D binary dilation
    dilation_radius = 1
    dilated_voxel_grid = binary_dilation(vol_np_original,
                                        iterations=dilation_radius
                                        ).astype(np.uint8)

    vol_np_original = np.where(dilated_voxel_grid > 0.5, 255, 0).astype(np.uint8)

    print("Unique voxel values in 3D array:", np.unique(vol_np_original))
    print("Shape of 3D array:", vol_np_original.shape)
    print("Total number of elements in array:", vol_np_original.size)

    # Visualize in 3D
    # vol = sitk.GetImageFromArray(vol_np_original)
    # sitk.Show(vol)


    # Visualize in 3D using mayavi
    # Get coordinates of white voxels
    white_voxel_coords = np.column_stack(np.where(vol_np_original > 0))

    fig = mlab.figure(bgcolor=(0, 0, 0), size=(600, 600))

    # Plot white voxels
    points = mlab.points3d(white_voxel_coords[:, 0], white_voxel_coords[:, 1],
                        white_voxel_coords[:, 2],
                        color=(1, 1, 1), mode='cube', scale_factor=1)

    # Create an outline around the entire array
    mlab.outline(extent=[0, vol_np_original.shape[0],
                        0, vol_np_original.shape[1],
                        0, vol_np_original.shape[2]],
                color=(1, 1, 1))

    mlab.show()


def visualize_scan_tensor(scan : torch.tensor):
    scan = scan.detach().cpu().numpy()
    visualize_scan(scan)