import napari
import numpy as np
import dask.array as da
import matplotlib.pyplot as plt
import asyncio
import time
from concurrent.futures import ProcessPoolExecutor

# Function to adjust black and white levels using Dask
def adjust_black_white_levels_dask(data: da.Array, black_threshold: int, white_threshold: int) -> da.Array:
    image = data.astype(float)
    image = da.clip(image, black_threshold, white_threshold)
    image = (image - black_threshold) / (white_threshold - black_threshold)
    image = image * 255
    return image.astype(np.uint8)

# Function to capture and save screenshots from random angles
async def capture_and_save_images(viewer, angles, folder_name):
    for i, angle in enumerate(angles):
        viewer.camera.angles = angle
        viewer.camera.zoom = 0.01  # Zoom out a bit to avoid clipping the volume (adjust this value as needed)
        await asyncio.sleep(0)  # Allow event loop to process events
        image = viewer.screenshot()
        image = np.ascontiguousarray(image)  # Ensure image is C-contiguous
        plt.imsave(f'{folder_name}/image_{str(angle)}.jpeg', image)

# Function to process data and take screenshots
async def process_and_capture_images(data_path, folder_name, scaling_factors, num_views=10):
    data = np.load(data_path)
    black_threshold = 130
    white_threshold = 160
    data = adjust_black_white_levels_dask(data, black_threshold, white_threshold)
    data[0, :, :, :100] = 0  # Remove the noise at the top of volume

    # Generate a list of angles to capture
    # Covers the 1/2 of the upper hemisphere
    angles = ([(0, x, 0) for x in range(0, -91, -10)]
              + [(0, 0, y) for y in range(-90, 91, 10)]
              + [(0, x, y) for x in range(0, -91, -10) for y in range(-90, 91, 10)])

    # Create Napari viewer context in headless mode
    viewer = napari.Viewer()
    layer = viewer.add_image(data, name='Image', scale=scaling_factors, rgb=False)
    layer.rendering = 'attenuated_mip'
    layer.depiction = 'volume'
    layer.colormap = 'gray'
    layer.blending = 'additive'
    layer.interpolation3d = 'nearest'
    viewer.dims.ndisplay = 3

    # Capture and save images
    start = time.time()
    await capture_and_save_images(viewer, angles, folder_name)
    print(f"Time taken for {data_path}: {time.time() - start:.2f} seconds")
    viewer.close()

# Function to run Napari and capture images in a separate process
def run_napari_process(data_path, folder_name, scaling_factors):
    asyncio.run(process_and_capture_images(data_path, folder_name, scaling_factors))

# Main block to run the script
if __name__ == '__main__':
    # Example usage for two arrays
    scaling = (1, 15.876 * 40, 13.481, 9.375)  # Adjust scaling factors as needed

    # Use ProcessPoolExecutor to run both instances in parallel
    with ProcessPoolExecutor() as executor:
        # Submit the two processes for parallel execution
        executor.submit(run_napari_process, 'set1_1_artprev.npy', 'random_views_set1', scaling)
        executor.submit(run_napari_process, 'set1_2_artprev.npy', 'random_views_set2', scaling)