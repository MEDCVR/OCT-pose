import numpy as np
from matplotlib import pyplot as plt
from scipy.ndimage import zoom

from utils.util import flip_keypoints


def rescale_norm_to_oct(volume, target_depth_resolution=277):
    """
    Rescale the volume from Normalized voxel spacing (every voxel has an equal spacing) to OCT (real/distorted) voxel
    spacing. I.e. rescale the volume to match the voxel spacing (size) of the real OCT volume.
    The dimensions of the input volume must correspond to the following: width, height, depth (e.g. 1096x1152x1936).
    target_depth_resolution determines the resolution of the depth dimension in the resulting volume.
    @see rescale_norm_oct.jpg
    Note: keypoints can be re-scaled with rescale_keypoints(keypoints, np.array((0, 0, 0)), old_shape, new_shape)
    """
    VOXEL_WIDTH = 15.876
    VOXEL_HEIGHT = 9.375
    VOXEL_DEPTH = 13.481

    old_shape = np.array(volume.shape)
    new_shape = old_shape / np.array([VOXEL_WIDTH, VOXEL_HEIGHT, VOXEL_DEPTH])

    # new_shape now has the proper voxel spacing (voxel dimensions). We only need to upscale it to the
    # desired resolution which is determined by the target_depth_resolution.
    new_shape *= target_depth_resolution / new_shape[2]

    assert old_shape[1] < old_shape[0] < old_shape[2]
    assert new_shape[0] < new_shape[1] < new_shape[2]

    volume = zoom(volume, new_shape / old_shape, order=3)

    return volume


def rescale_oct_to_norm(volume, target_depth_resolution=300):
    """
    Rescale the volume from OCT (real/distorted) voxel spacing to Normalized voxel spacing (every voxel has an equal
    spacing). I.e. rescale the volume to remove distortions caused by unequal voxel spacing in the real OCT volume.
    The dimensions of the input volume must correspond to the following: width, height, depth
    target_depth_resolution determines the resolution of the depth dimension in the resulting volume.
    @see rescale_norm_oct.jpg
    Note: keypoints can be re-scaled with rescale_keypoints(keypoints, np.array((0, 0, 0)), old_shape, new_shape)
    """
    VOXEL_WIDTH = 15.876
    VOXEL_HEIGHT = 9.375
    VOXEL_DEPTH = 13.481

    old_shape = np.array(volume.shape)
    new_shape = old_shape * np.array([VOXEL_WIDTH, VOXEL_HEIGHT, VOXEL_DEPTH])

    # new_shape now has the proper voxel spacing (voxel dimensions). We only need to upscale it to the
    # desired resolution which is determined by the target_depth_resolution.
    new_shape /= new_shape[2] / target_depth_resolution

    assert old_shape[0] < old_shape[1] < old_shape[2]
    assert new_shape[1] < new_shape[0] < new_shape[2]

    volume = zoom(volume, new_shape / old_shape, order=3)

    return volume


def flip_volume_and_keypoints(volume, keypoints, theta1, flip_option=np.random.randint(4)):
    """
    Depending on the flip_option, volume and keypoints can be flipped along the x-axis (0), z-axis (1), or both (2).
    Otherwise, no flipping is done (3).
    """
    if flip_option == 0:
        volume = np.flip(volume, axis=0)  # horizontal flip
        keypoints = flip_keypoints(keypoints, volume.shape, axis=0)
        theta1 = -theta1
    elif flip_option == 1:
        volume = np.flip(volume, axis=2)  # vertical flip
        keypoints = flip_keypoints(keypoints, volume.shape, axis=2)
        theta1 = -theta1
    elif flip_option == 2:
        volume = np.flip(volume, axis=0)  # vertical flip
        volume = np.flip(volume, axis=2)  # horizontal flip
        keypoints = flip_keypoints(keypoints, volume.shape, axis=0)
        keypoints = flip_keypoints(keypoints, volume.shape, axis=2)
    else:
        pass  # no flip

    # After np.flip(), we need to copy the volume to mitigate negative strides produced by flip
    return volume.copy(), keypoints, theta1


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
    from utils.visualize_synthetic_OCT import visualize_volume
    from datasets.stl_keypoints_dataset import STLKeypointsDataset

    input_size = 256

    ds = STLKeypointsDataset(root_dir="C:/Data/OCT/STLs Limited Angles", size=input_size, resize_to_cube=False)
    volume, keypoints, extra = ds[400]

    # Test flipping
    theta1 = extra["theta1"]
    print("theta1:", theta1)
    volume, keypoints, theta1 = flip_volume_and_keypoints(volume, keypoints, theta1)
    print("theta1 after flip:", theta1)
    visualize_volume(volume, fake=True, loss_depthwise=False, keypoints=keypoints, point_3d_mode="point")

    # Test re-scaling
    volume, _, _ = ds.prepare_item("C:/Data/OCT/STLs Limited Angles/w30_f2.STL", 30, 2, False)
    volume = rescale_norm_to_oct(volume)
    volume = np.flip(volume, axis=1)

    visualize_volume(volume, fake=True, loss_depthwise=False, keypoints=None, point_3d_mode="point")

    volume = np.load("C:/Data/OCT/ISMR 2023-10-01/bot_1_downsample/set2_1_151.npy")
    volume = adjust_black_white_levels(volume, 130, 160)
    volume = np.transpose(volume, (2, 0, 1))
    volume = np.flip(volume, axis=1)

    visualize_volume(volume, fake=True, loss_depthwise=False, keypoints=None, point_3d_mode="point")

    volume = rescale_oct_to_norm(volume)

    visualize_volume(volume, fake=True, loss_depthwise=False, keypoints=None, point_3d_mode="point")
