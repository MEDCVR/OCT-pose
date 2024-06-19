import os
import numpy as np
import napari
from natsort import natsorted

def adjust_black_white_levels(data: np.ndarray, black_threshold: int, white_threshold: int) -> np.ndarray:
    '''
    Apply Black and White level thresholds.
    For testing to see optimal thresholds, only supply a few slices to speed up process.
    Args:
        data (array): Input 3D numpy array data of type uint8.
        black_threshold (int): Black level threshold in decibels.
        white_threshold (int): White level threshold in decibels.
    Returns:
        array: Adjusted image array of type uint8.
    '''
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

def load_npy_files_from_directory(directory, start_file=None, num_files_to_load=None, black_threshold=130, white_threshold=160):
    # List all files in the directory
    files = natsorted(sorted([os.path.join(directory, f) for f in os.listdir(directory) if f.endswith('.npy')]))
    print(files)
    # Determine the number of files to load
    if num_files_to_load is None:
        num_files = len(files)
        num_files_to_load = int(num_files)
    # Select a subset of the files
    selected_files = files[start_file:start_file+num_files_to_load]
    # Load, adjust levels, and stack arrays along a new axis
    arrays = []
    shapes = set()  # Track shapes for debug
    for file in selected_files:
        vol_np_original = np.load(file)[0]  # Assuming each file contains a 3D array
        vol_np_adjusted = adjust_black_white_levels(vol_np_original, black_threshold, white_threshold)
        print(vol_np_adjusted.shape)
        arrays.append(vol_np_adjusted)
        shapes.add(vol_np_adjusted.shape)
    if len(shapes) > 1:
        raise ValueError("Shapes of loaded arrays are not consistent!")
    stacked_array = np.stack(arrays, axis=0)  # Stack along the first dimension (time)
    return stacked_array


directory = r"F:\Mirror-Artifact\Tape1"
directory = r"F:\Scissors"

start_file = 0
num_files_to_load = 1  # Set this to the number of files you want to load for the time series
# Load the 4D array (time, z, y, x)
data = load_npy_files_from_directory(directory, start_file, num_files_to_load)
data_transposed = np.transpose(data, [1,2,3,0])
print(data_transposed.shape)  # (time, z, y, x)

# Define scaling factors for each dimension (z, y, x)
#scaling_factors = (26.136, 17.426*39, 10.829, 1)  # Replace with your actual scaling factors
scaling_factors = (26.136, 17.426, 10.829, 1)  # Replace with your actual scaling factors

viewer = napari.Viewer()
layer = viewer.add_image(data_transposed, name=f'time series', scale=scaling_factors, rgb=False)
layer.rendering = 'attenuated_mip'
#layer.blending = ‘translucent’  # Use ‘translucent’ blending mode
layer.depiction = 'volume'
layer.colormap = 'plasma'
viewer.dims.ndisplay = 3

napari.run()