import os

import numpy as np
from scipy.ndimage import zoom

from utils.util import flip_keypoints


def synthetic_to_real(volume, keypoints, remove_bright_voxels=True, signal_loss=True,
                      gaussian_noise=True, speckle_noise=True, add_mirror_artifact=True, mirror_portion=None, rescale_to_oct=True,
                      rescale_target_resolution=300, cache_path=None):
    all_true = all([remove_bright_voxels, signal_loss, gaussian_noise, speckle_noise, rescale_to_oct])
    if cache_path is not None and all_true and os.path.exists(cache_path):
        try:
            return np.load(cache_path)
        except ValueError:
            print(f"{cache_path} is corrupted. Removing...")
            os.remove(cache_path)
    if add_mirror_artifact:
        volume, keypoints = mirror_artifact(volume, keypoints, mirror_portion=mirror_portion)
    if remove_bright_voxels:
        volume = randomly_remove_voxels(volume, percentage=0.5, threshold=0.8)
    if signal_loss:
        volume = signal_loss_depthwise_V2(volume)
    if gaussian_noise:
        volume = add_gaussian_noise(volume, mean=0.5, std=0.1)
    if speckle_noise:
        volume = add_speckle_noise(volume, mean=0.6, std=0.1)
    #if rescale_to_oct:
    #    volume = rescale_norm_to_oct(volume, rescale_target_resolution)

    if cache_path is not None and all_true:
        np.save(cache_path, volume)

    return volume, keypoints


def rescale_norm_to_oct(volume, target_depth_resolution=277):
    """
    Rescale the volume from Normalized voxel spacing (every voxel has an equal spacing) to OCT (real/distorted) voxel
    spacing. I.e. rescale the volume to match the voxel spacing (size) of the real OCT volume.
    The dimensions of the input volume must correspond to the following: width, height, depth (e.g. 1096x1152x1936).
    target_depth_resolution determines the resolution of the depth dimension in the resulting volume.
    @see rescale_norm_oct.jpg
    Note 1: the input volume is expected to be in range [0, 1]
    Note 2: keypoints can be re-scaled with rescale_keypoints(keypoints, np.array((0, 0, 0)), old_shape, new_shape)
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
    volume = np.clip(volume, 0.0, 1.0)

    return volume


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

    volume = zoom(volume, new_shape / old_shape, order=3)
    volume = np.clip(volume, 0.0, 1.0)

    return volume


def flip_volume_and_keypoints(volume, keypoints, flip_option=np.random.randint(4)):
    """
    Depending on the flip_option, volume and keypoints can be flipped along the x-axis (0), z-axis (1), or both (2).
    Otherwise, no flipping is done (3).
    [IMPORTANT] Note that theta1 must be adjusted accordingly when flipping the volume. If the volume is flipped along
    the x-axis or z-axis (option 0 or 1), theta1 must be negated, otherwise it remains the same.
    """
    if flip_option == 0:
        volume = np.flip(volume, axis=0)  # horizontal flip
        keypoints = flip_keypoints(keypoints, volume.shape, axis=0)
    elif flip_option == 1:
        volume = np.flip(volume, axis=2)  # vertical flip
        keypoints = flip_keypoints(keypoints, volume.shape, axis=2)
    elif flip_option == 2:
        volume = np.flip(volume, axis=0)  # vertical flip
        volume = np.flip(volume, axis=2)  # horizontal flip
        keypoints = flip_keypoints(keypoints, volume.shape, axis=0)
        keypoints = flip_keypoints(keypoints, volume.shape, axis=2)
    else:
        pass  # no flip

    # After np.flip(), we need to copy the volume to mitigate negative strides produced by flip
    return volume.copy(), keypoints


def signal_loss_depthwise_V1(volume, threshold=0.8, base_attenuation_rate=0.1, depth_attenuation_factor=0.05):
    """
    Attenuate (gradually reduce) the intensity of voxels in the volume based on their depth.
    The attenuation rate is the rate at which the intensity of the voxels is reduced. The base_attenuation_rate is the
    initial attenuation rate. The depth_attenuation_factor determines how much the attenuation rate increases with depth.
    The attenuation rate increases with depth after the first bright voxel (determined by the threshold parameter) was
    encountered. The attenuation is applied as follows: new_intensity = old_intensity * (1 - attenuation_rate).
    [IMPORTANT] The input volume is expected to have shape (width, height, depth). Although counterintuitive, note that
    the height is considered the depth in this context. Thus, the voxels are attenuated along the height axis.
    TODO: different depth_attenuation_factor when encountering bright and dark voxels.
    """
    attenuated_volume = volume.copy()
    width, height, depth = volume.shape
    print("width, height, depth:", width, height, depth)

    for x in range(width):
        for z in range(depth):
            bright_voxel_found = False
            attenuation_rate = base_attenuation_rate
            for y in range(height - 1, -1, -1):
                if volume[x, y, z] > threshold:
                    bright_voxel_found = True
                if bright_voxel_found:
                    attenuated_volume[x, y, z] *= (1 - attenuation_rate)
                    attenuation_rate += depth_attenuation_factor
                attenuation_rate = min(attenuation_rate, 1.0)

    return attenuated_volume

def signal_loss_depthwise_V2(volume, I0 = 0.543, alpha = 0.000818, random_factor=10):
    """
    Apply depthwise signal loss to the synthetic 3D OCT volume using an exponential decay model 
    fitted using empirical model.
    
    Parameters:
        volume (numpy.ndarray): The synthetic 3D OCT volume with shape (1, num_depth_slices, height, width).
        I0 (float): The initial intensity value (fitted parameter).
        alpha (float): The exponential decay rate (fitted parameter).
        random_factor (float): A factor by which to randomly perturb I0 and alpha (default is 5%).
    
    Returns:
        numpy.ndarray: The modified volume with applied signal loss.
    """
    # Convert the volume to float for processing, ensuring we avoid integer overflow or truncation
    volume = volume.astype(np.float32)

    # Sort the dimensions of the volume by size (descending order)
    sorted_dims = sorted(volume.shape, reverse=True)

    # Assign width, height, and num_depth_slices based on the sorted dimensions
    width = sorted_dims[0]          # Largest dimension (width)
    height = sorted_dims[1]         # Second largest dimension (height)
    num_depth_slices = sorted_dims[2]  # Smallest dimension (number of depth slices)
    print("width, height, num_depth_slices:", width, height, num_depth_slices)
    # Randomize the parameters I0 and alpha within the given random_factor
    I0_randomized = I0 * (1 + np.random.uniform(0, random_factor))
    alpha_randomized = alpha * (1 + np.random.uniform(0, random_factor))
    
    # Apply the signal loss (exponential decay) to each row in each B-scan (along the height dimension)
    for i in range(num_depth_slices):
        # Apply decay across the height (rows) of the B-scan
        for j in range(height):
            
            decay_factor = np.exp(-alpha_randomized * j * 8)  # Apply exponential decay for the j-th row
            volume[i, :, j] *= decay_factor  # Apply decay to all pixels in this row
            #print(j, decay_factor)

        # After the decay, multiply by I0_randomized to scale the signal
        volume[i, :, :] *= I0_randomized  # Apply I0 to the entire B-scan
    
    # Optionally, normalize or clip values if they go out of range (e.g., for visual display)
    volume = np.clip(volume, 0, 1)  # Ensure the volume is within the range [0, 1]
    print("Signalwise depth loss model with (I0, alpha) values of :", I0_randomized, alpha_randomized)
    return volume


def mirror_artifact(volume, keypoints, mirror_portion=None):
    """
    Apply a mirror artifact effect to the synthetic 3D OCT volume. The mirror artifact effect is applied to the top
    portion of the volume, where the top portion is mirrored and max value is taken for the mirror region.

    Parameters:
        volume (numpy.ndarray): The synthetic 3D OCT volume with shape (num_depth_slices, height, width).
        mirror_portion (float): The portion of the height to apply the mirror artifact effect (default is None).
    """

    # Convert the volume to float for processing, ensuring we avoid integer overflow or truncation
    volume = volume.astype(np.float32)

    # Sort the dimensions of the volume by size (descending order)
    sorted_dims = sorted(volume.shape, reverse=True)

    # Assign width, height, and num_depth_slices based on the sorted dimensions
    width = sorted_dims[0]  # Largest dimension (width)
    height = sorted_dims[1]  # Second largest dimension (height)
    num_depth_slices = sorted_dims[2]  # Smallest dimension (number of depth slices)
    print("width, height, num_depth_slices:", width, height, num_depth_slices)

    # Define the upward shift in pixels
    if mirror_portion is not None:
        shift_amount = int(height * mirror_portion)
        print("mirror_portion:", mirror_portion)
        print("shift_amount:", shift_amount)
    else:
        shift_amount = int(height * np.random.uniform(0, 0.3))
        print("shift_amount:", shift_amount)

    # modified_volume now contains the synthetic OCT volume with the mirror artifact effect at the top.
    raised_volume = np.roll(volume, shift=-shift_amount, axis=2)

    # Extract the wrapped portion at the bottom
    wrapped_portion = raised_volume[:, :, -shift_amount:]

    # Flip each column in the wrapped portion along the height axis
    mirrored_portion = np.flip(wrapped_portion, axis=2)

    # Take the top portion of raised_volume to be combined with mirrored_portion
    top_portion = raised_volume[:, :, :shift_amount]

    # Compute the element-wise maximum
    max_top = np.maximum(top_portion, mirrored_portion)

    # Replace the top part of raised_volume with the averaged result
    modified_volume = raised_volume.copy()  # Make a copy to avoid modifying raised_volume
    modified_volume[:, :, :shift_amount] = max_top

    # Zero out the bottom portion of the volume where np.roll() wrapped the values
    modified_volume[:, :, -shift_amount:] = 0

    # Apply the shift to the z-axis (third column) of keypoints
    keypoints[:, 2] -= shift_amount
    return modified_volume, keypoints


def add_speckle_noise(volume, mean=0.5, std=0.1):
    speckle_noise = np.random.normal(loc=mean, scale=std, size=volume.shape)
    volume = volume * speckle_noise
    volume = np.clip(volume, 0.0, 1.0)
    return volume


def add_gaussian_noise(volume, mean=0.5, std=0.1):
    gaussian_noise = np.random.normal(loc=mean, scale=std, size=volume.shape)
    volume = volume + gaussian_noise
    volume = np.clip(volume, 0.0, 1.0)
    return volume


def randomly_remove_voxels(volume, percentage=0.5, threshold=0.8):
    """
    Randomly remove a percentage of voxels with intensity greater than the threshold.
    """
    high_intensity_indices = np.argwhere(volume > threshold)

    num_voxels_to_remove = int(len(high_intensity_indices) * percentage)

    # Shuffle the indices to randomly select voxels
    np.random.shuffle(high_intensity_indices)
    indices_to_remove = high_intensity_indices[:num_voxels_to_remove]

    volume[indices_to_remove[:, 0], indices_to_remove[:, 1], indices_to_remove[:, 2]] = 0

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


if __name__ == "__main__":
    from utils.vis_util import visualize_volume
    from keypoints.keypoint_calculations import calc_targets_np
    from datasets.stl_keypoints_dataset_v3 import STLKeypointsDatasetV3

    input_size = 256

    ds = STLKeypointsDatasetV3(root_dir="C:/Data/OCT/STLs for real data pretraining")

    # Test flipping ################################################################################
    volume, keypoints = ds[0]
    _, _, theta1, _ = calc_targets_np(keypoints)
    print("theta1:", theta1)
    volume, keypoints = flip_volume_and_keypoints(volume, keypoints)
    _, _, theta1, _ = calc_targets_np(keypoints)
    print("theta1 after flip:", theta1)
    visualize_volume(volume, keypoints=keypoints, point_3d_mode="point")
    ################################################################################################

    # Test re-scaling Normalized to OCT ###########################################################
    volume = rescale_norm_to_oct(volume)
    volume = np.flip(volume, axis=1)

    visualize_volume(volume, keypoints=None, point_3d_mode="point")

    # Test re-scaling OCT to Normalized
    volume = np.load("C:/Data/OCT/ISMR 2023-10-01/bot_1_downsample/set2_1_151.npy")
    volume = adjust_black_white_levels(volume, 130, 160)
    volume = np.transpose(volume, (2, 0, 1))
    volume = np.flip(volume, axis=1)
    volume = volume / 255.0

    visualize_volume(volume, keypoints=None, point_3d_mode="point")

    volume = rescale_oct_to_norm(volume)

    visualize_volume(volume, keypoints=None, point_3d_mode="point")
    ################################################################################################

    # Test synthetic to real #######################################################################
    volume, _ = ds[400]
    volume = synthetic_to_real(volume, remove_bright_voxels=False, signal_loss=False,
                               gaussian_noise=False, speckle_noise=False, rescale_to_oct=True)
    visualize_volume(volume, keypoints=None, point_3d_mode="point", adjust_black_white=False)
    ###############################################################################################
