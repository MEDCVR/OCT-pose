import napari
import numpy as np
import dask.array as da
import matplotlib
matplotlib.use('Agg')  # Use Agg backend to avoid Qt issues
import matplotlib.pyplot as plt
import asyncio
import time
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from PIL import Image


# Function to adjust black and white levels using Dask
def adjust_black_white_levels_dask(data: da.Array, black_threshold: int, white_threshold: int) -> da.Array:
    image = data.astype(float)
    image = da.clip(image, black_threshold, white_threshold)
    image = (image - black_threshold) / (white_threshold - black_threshold)
    image = image * 255
    return image.astype(np.uint8)

async def capture_and_save_images(viewer, angles, folder_name, target_size=(224, 224)):
    os.makedirs(folder_name, exist_ok=True)
    
    for i, angle in enumerate(angles):
        try:
            # Set camera angle and wait
            viewer.camera.angles = angle
            viewer.camera.zoom = 0.05
            await asyncio.sleep(0)
            
            # Capture image
            image = viewer.screenshot()
            print(f"Image shape: {image.shape}, dtype: {image.dtype}")
            print(f"Image max: {image.max()}, Image min: {image.min()}", end='\r')
            
            # Convert to uint8 if floating point
            if image.dtype == np.float64 or image.dtype == np.float32:
                image = (image * 255).astype(np.uint8)
            
            # Convert to PIL Image
            pil_image = Image.fromarray(image)
            
            # Convert RGBA to RGB if needed
            if pil_image.mode == 'RGBA':
                pil_image = pil_image.convert('RGB')
            
            # Resize image
            pil_image = pil_image.resize(target_size, Image.Resampling.LANCZOS)
            
            # Save image
            output_path = f'{folder_name}/image_{str(angle)}.jpeg'
            pil_image.save(output_path, 'JPEG')
            print(f"Saved {output_path}")
            
        except Exception as e:
            print(f"Error processing angle {angle}: {e}")
            continue

async def capture_and_save_images_as_numpy(viewer, angles, output_path, target_size=(224, 224)):
    images = []
    for i, angle in enumerate(angles):
        try:
            # Set camera angle and wait 
            viewer.camera.angles = angle
            viewer.camera.zoom = 0.05
            await asyncio.sleep(0.1)

            # Capture image
            image = viewer.screenshot()
            # print(f"Captured image {i}, shape: {image.shape}")

            # Convert to uint8 if floating point
            if image.dtype == np.float64 or image.dtype == np.float32:
                image = (image * 255).astype(np.uint8)
            
            # Convert to PIL Image and handle RGBA
            pil_image = Image.fromarray(image)
            if pil_image.mode == 'RGBA':
                pil_image = pil_image.convert('L')
            
            # Resize
            pil_image = pil_image.resize(target_size, Image.Resampling.LANCZOS)
            
            # Convert back to numpy and append
            np_image = np.array(pil_image)
            images.append(np_image)
            
            #print(f"Processed image {i}/{len(angles)}, shape: {np_image.shape}", end='\r')
            
        except Exception as e:
            print(f"Error processing angle {angle}: {e}")
            continue

    if images:
        # Stack along last axis (channels)
        stacked_images = np.stack(images, axis=-1)
        print(f"\nFinal stack shape: {stacked_images.shape}")
        np.save(output_path, stacked_images)
        print(f"Saved to {output_path}")
    else:
        print("No images were processed successfully")

# Example usage:
# await capture_and_save_images_as_numpy(viewer, angles, "stacked_images.npy")
# Function to process data and take screenshots
async def process_and_capture_images(data_path, folder_name, scaling_factors, downsample_factor):
    data = np.load(data_path)
    black_threshold = 130
    white_threshold = 160
    data = adjust_black_white_levels_dask(data, black_threshold, white_threshold)
    data[0, :, :, :100] = 0  # Remove the noise at the top of volume
    data = data[:, :, ::downsample_factor, ::downsample_factor]

    # Generate a list of angles to capture
    # Covers the 1/2 of the upper hemisphere
    step_size = 30
    angles = ([(0, x, 0) for x in range(0, -91, -step_size)]
              + [(0, 0, y) for y in range(0, 91, step_size)]
              + [(0, x, y) for x in range(0, -91, -step_size) for y in range(0, 91, step_size)])
    angles = list(set(angles)) # Ensure unique angles
    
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
    await capture_and_save_images_as_numpy(viewer, angles, folder_name)
    print(f"Time taken for {data_path}: {time.time() - start:.2f} seconds")
    viewer.close()

# Function to run Napari and capture images in a separate process
def run_napari_process(data_path, folder_name, scaling_factors, downsample_factor):
    asyncio.run(process_and_capture_images(data_path, folder_name, scaling_factors, downsample_factor))


def process_all_npy_files(source_root, target_root, scaling, downsample_factor):
    Path(target_root).mkdir(parents=True, exist_ok=True)
    
    with ProcessPoolExecutor(max_workers=4) as executor:
        for root, dirs, files in os.walk(source_root):
            rel_path = os.path.relpath(root, source_root)
            target_dir = os.path.join(target_root, rel_path)
            Path(target_dir).mkdir(parents=True, exist_ok=True)
            
            for file in files:
                if file.endswith('.npy'):
                    source_file = os.path.join(root, file)
                    target_subdir = os.path.join(target_dir, file[:-4])
                    
                    executor.submit(
                        run_napari_process,
                        source_file,
                        target_subdir,
                        scaling,
                        downsample_factor
                    )
                    
# Main block to run the script
if __name__ == '__main__':

    downsample_factor = 1
    scaling = (1, 15.876 * 40, 13.481*downsample_factor, 9.375*downsample_factor)  # Adjust scaling factors as needed

    source_root = '/home/medcvr/nirmal/data'
    target_root = '/home/medcvr/nirmal/data-mip'
    
    # source_root = '/home/medcvr/nirmal/data/July 2/mirror+occlusion/2_preview.npy'
    # target_root = '/home/medcvr/nirmal/test.npy'
    # run_napari_process(source_root, target_root, scaling, downsample_factor)
    
    process_all_npy_files(source_root, target_root, scaling, downsample_factor)
    
    # Use ProcessPoolExecutor to run both instances in parallel
    # with ProcessPoolExecutor() as executor:
    #     # Submit the two processes for parallel execution
    #     executor.submit(run_napari_process, 'set1_1_artprev.npy', 'random_views_set1', scaling, downsample_factor)
    #     executor.submit(run_napari_process, 'set1_1_artprev.npy', 'random_views_set2', scaling, downsample_factor)