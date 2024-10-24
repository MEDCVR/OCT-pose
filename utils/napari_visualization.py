import napari
import zarr
import dask.array as da
import numpy as np
import os
from natsort import natsorted

import platform
print(platform.architecture())

def adjust_black_white_levels_dask(image: da.Array, black_threshold: int, white_threshold: int) -> da.Array:
    image = da.clip(image, black_threshold, white_threshold)
    image = (image - black_threshold) / (white_threshold - black_threshold)
    image = image * 255
    return image.astype(np.uint8)

def load_and_process_zarr(zarr_path: str, black_threshold: int, white_threshold: int) -> np.ndarray:
    # Open the Zarr array in read mode
    data = zarr.open(zarr_path, mode='r')
    print(data[:5, :, :, :].shape)
    #data = da.from_zarr(data)
    print(data.shape)

    # Process each chunk independently
    #data = adjust_black_white_levels_dask(data, black_threshold, white_threshold)
    #data = data.compute()

    return data


def load_npy_files_from_directory(directory, start_file=0, num_files_to_load=1, black_threshold=130, white_threshold=160):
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

def get_volume_labels(zarr_path: str) -> dict:
    data = zarr.open(zarr_path, mode='r')
    labels = {f'label_{i}': data.attrs[f'label_{i}'] for i in range(len(data))}
    return labels


if __name__ == "__main__":

    np_path = r"F:\May 22 - Microrobot\out_of_view+occlusion+other_object\data.zarr"
    np_path = r"F:\doppler\speckle_result"

    black_threshold = 130
    white_threshold = 160

    #data = load_and_process_zarr(np_path, black_threshold, white_threshold)
    #volume_labels = get_volume_labels(np_path)

    #data = np.load(r"F:\doppler\speckle_result\speckle_variance.npy")
    #print(type(data))
    #print(data.dtype)

    #data = np.load(r"F:\SFE\sfe_calibration.npy")
    # Convert to float32
    #data = data.astype(np.float32)
    #print(type(data))
    #print(data.dtype)



    #data = np.load(r"set1_1_artprev.npy")#[:, :-1, :, :]
    data = np.load(r"E:\Github\pose\CAD\STLs Raw\0.npy").transpose(0, 2, 1).astype(np.uint8)*255

    scaling_factors = (1, 9.375, 15.876, 13.481)

    if data.shape[0] == 28:
        scaling_factors = (15.876 * 40, 13.481, 9.375)
        #data[0, -1:, :, :] = 0  # Create fake flyback signal

        data = da.from_array(data, chunks=(28, 242, 144))
        data = adjust_black_white_levels_dask(data, black_threshold=130, white_threshold=160)
        data = data.compute()  # This will now process the data chunk by chunk



    if data.shape[1] == 1096:
        scaling_factors = (1, 15.876, 13.481, 9.375)
        data = da.from_array(data, chunks=(1, 1096, 242, 144))
        data = adjust_black_white_levels_dask(data, black_threshold=130, white_threshold=160)
        data = data.compute()  # This will now process the data chunk by chunk

    # Stack data and data2 together so that the final volume has 2 channels
    #data = np.stack([data[0], data2[0]], axis=0)
    print(data.shape)

    viewer = napari.Viewer()
    layer = viewer.add_image(data, name='Image', scale=scaling_factors, rgb=False)
    layer.rendering = 'attenuated_mip'
    layer.depiction = 'volume'
    layer.blending = 'additive'
    layer.interpolation3d = 'nearest'
    viewer.dims.ndisplay = 3

    #layer.metadata = {'labels': volume_labels}

    #@viewer.bind_key('l')
    #def print_labels(viewer):
    #    print("Volume Labels:", layer.metadata['labels'])

    napari.run()
