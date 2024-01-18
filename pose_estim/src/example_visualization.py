import SimpleITK as sitk
import numpy as np

def adjust_black_white_levels(data: np.ndarray, black_threshold: int, white_threshold: int) -> np.ndarray:
    """
    Apply Black and White level thresholds. 
    For testing to see optimal thresholds, only supply a few slices to speed up process.

    Args:
        data (array): Input 3D numpy array data of type uint8.
        black_threshold (int): Black level threshold in decibels.
        white_threshold (int): White level threshold in decibels.

    Returns:
        array: Adjusted image array of type uint8.
    """

    image = data.astype(np.float32)

    # Apply black and white level threshold
    # Equivalent to but faster than np.minimum(white_threshold, np.maximum(image, black_threshold))
    image = np.clip(image, black_threshold, white_threshold)

    # Normalize the thresholded image to [0, 1] range
    image = (image - black_threshold) / (white_threshold - black_threshold)

    # Convert the normalized image back to the original [0, 255] range
    image = image * 255
    image = image.astype(np.uint8)

    return image

# Replace with the location of the numpy array file
vol_np_original = np.load(r"/Users/nirmal/Documents/Pose-Estimation/Summer2023/pose_estimation/2023-10-01/bot_1_downsample/set1_2_176.npy")
# vol_np_original = vol_np_original[::slice_step, ::slice_step, ::slice_step]

black_threshold, white_threshold = 130, 160
vol_np_original = adjust_black_white_levels(vol_np_original, black_threshold, white_threshold)

# --------------- Main Algo ---------------
# We must cast to a bigger type to avoid overflow
vol_np = vol_np_original.astype(np.float64)  # np.uint64

# Visualize in 3D
vol = sitk.GetImageFromArray(vol_np_original)
sitk.Show(vol)