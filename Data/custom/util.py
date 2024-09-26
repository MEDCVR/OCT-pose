import numpy as np



def rescale_oct_to_norm(volume, target_depth_resolution=300):
    """
    Rescale the volume from OCT (real/distorted) voxel spacing to Normalized voxel spacing (every voxel has an equal
    spacing). I.e. rescale the volume to remove distortions caused by unequal voxel spacing in the real OCT volume.
    The dimensions of the input volume must correspond to the following: width, height, depth
    target_depth_resolution determines the resolution of the depth dimension in the resulting volume.
    @see rescale_norm_oct.jpg
    Note 1: the input volume is expected to be in range [0, 1]
    Note 2: keypoints can be re-scaled with rescale_keypoints(keypoints, np.array((0, 0, 0)), old_shape, new_shape)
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

    #volume = zoom(volume, new_shape / old_shape, order=3)
    volume = np.clip(volume, 0.0, 1.0)

    return volume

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

def load_npy(data_path, downsample=False):
    vol_np = np.load(data_path)
    # Note: sometimes scans come out with an extra dimension. Squeeze if that's the case. //Erik
    
    if len(vol_np.shape) > 3:
        vol_np = vol_np.squeeze()
    vol_shape = vol_np.shape
    if not(vol_shape[2] > vol_shape[1]):
        vol_np = np.transpose(vol_np, (0, 2, 1))
    else:
        vol_np = np.transpose(vol_np, (2, 0, 1))  # height, depth, width -> width, height, depth

    if downsample:
        vol_np = vol_np[::7, ::7, ::7]
    vol_np = np.flip(vol_np, axis=1)

    vol_np = vol_np / 255.0
    vol_np = rescale_oct_to_norm(vol_np, target_depth_resolution=300)
    vol_np = (vol_np * 255.0).astype(np.uint8)

    vol_np = adjust_black_white_levels(vol_np, 130, 160)

    vol_np[:, -10:, :] = 0  # Remove the noise at the top of volume
    # vol_np[:, :60, :] = 0  # Remove the noise at the bot of volume

    return vol_np