import numpy as np
from matplotlib import pyplot as plt
import open3d as o3d


def stl_to_ply(filepath: str):

    # https://github.com/isl-org/Open3D/issues/867

    mesh = o3d.io.read_triangle_mesh(filepath)
    pointcloud = mesh.sample_points_poisson_disk(10000)

    # you can plot and check
    # o3d.visualization.draw_geometries([mesh])
    o3d.visualization.draw_geometries([pointcloud])
    
    return pointcloud


# TODO: Adjust for appropriate sizing (1152, 1936, 28)
def signal_loss_depthwise(data: np.ndarray):
    """
    Remove white voxels below another in each column (depth-wise).

    * Note that an high-res OCT volume is of size (1152, 1936, 1096)
    where a B-scan is 1152 x 1936 and 1096 is the number of slices.

    * For ISMR we downsampled to (156, 277, 165).

    * Last two values are the OCT enface view.

    Parameters:
    - data: np.ndarray, 3D array with white or black voxels

    Returns:
    - processed_data: np.ndarray, array after removing white voxels below another
    """

    data = data
    
    # Iterate over each column (depth-wise)
    for i in range(data.shape[0]):
        # Find the index of the first white pixel in each column
        image_slice = data[i, :, :]

        image_slice = image_slice.transpose((1, 0))  # Slice is on its side
        # plt.imshow(image_slice, cmap='gray')
        # plt.show()

        first_white_pixel_indices = np.argmax(image_slice > 0.5, axis=0)

        # Set all rows below the first white pixel in each column to zero
        for col, first_white_row in enumerate(first_white_pixel_indices):
            image_slice[first_white_row + 1:, col] = 0

        image_slice = image_slice.transpose((1, 0))
        data[i, :, :] = image_slice

    return data


def adjust_black_white_levels(data: np.ndarray, black_threshold: int,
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


if __name__ == "__main__":
    stl_to_ply("./set1_2_176.STL")
