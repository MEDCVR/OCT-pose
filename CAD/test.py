import os
import numpy as np
import json
from datetime import datetime

from mayavi.tools.camera import world_to_display

from utils.preprocessing import synthetic_to_real
from augmentation_framework import generate_sample
from utils.util import calc_volume_size
from functools import partial
from utils.vis_util import visualize_volume, visualize_stl
import git
import napari
from utils.napari_visualization_test import visualize_in_napari

is_data_real = False

cache_dir: str = os.path.join("/home/medcvr/nirmal/", 'cache')
        
remove_bright_voxels: bool = False and not is_data_real
signal_loss_depthwise: bool = True and not is_data_real
gaussian_noise: bool = False and not is_data_real
speckle_noise: bool = False and not is_data_real
rescale_to_oct: bool = False and not is_data_real
add_mirror_artifact: bool = True and not is_data_real
mirror_portion = 0.2

##### GENERATE SAMPLE #####
directory = "E:\\Github\\pose\\CAD\\STLs Raw\\" #/home/medcvr/nirmal/STLs Raw/
#
# input_dir = directory #/home/medcvr/nirmal/STLs Raw/
# output_dir = directory #/home/medcvr/nirmal/STLs Raw/
# num_generations_per_sample = 1  # how many random samples to generate per single STL mesh file.
# target_size = calc_volume_size(1936)  # generated volume size
# date_time: str = datetime.now().strftime("%d-%m-%Y_%H:%M:%S")
# commit_hash: str = git.Repo(search_parent_directories=True).head.object.hexsha
#
# generate_sample_partial = partial(generate_sample, target_size=target_size, input_dir=input_dir,
#                                     output_dir=output_dir, date_time=date_time, commit_hash=commit_hash)
#
# generate_sample_partial(os.path.join(input_dir, "w30_f50.STL"), 0)


##### PREPROCESSING #####
volume = np.load(directory+"0.npy")
print("Synthetic data loaded, shape:", volume.shape)
print("Max and min values:", volume.max(), volume.min())

volume_path = "0.npy"
volume = volume[::, ::8, ::8]

metadata_path = directory+"0.json"

with open(metadata_path, "r") as f:
    metadata = json.load(f)  # Load the JSON data into a dictionary

keypoints = np.array(metadata["keypoints"])
volume_size = np.array(metadata["volume_size"])
keypoints = keypoints / volume_size * np.array(volume.shape)

# If the data is synthetic, apply the following preprocessing to make it more realistic
volume, keypoints, logs = synthetic_to_real(
    volume, keypoints, remove_bright_voxels, signal_loss_depthwise, gaussian_noise, speckle_noise, add_mirror_artifact, mirror_portion,
    rescale_to_oct, cache_path=os.path.join(cache_dir, volume_path) if cache_dir else None
)

# Update metadata
metadata["keypoints"] = keypoints.tolist()
metadata["logs"] = logs

# Save updated metadata
with open(metadata_path, "w") as f:
    json.dump(metadata, f, indent=4)

print("Processed synthetic data, shape:", volume.shape)
print("Max and min values:", volume.max(), volume.min())

#visualize_volume(volume, keypoints=keypoints, point_3d_mode="point")

visualize_in_napari(volume, keypoints=keypoints, scale_factors=(15.876 * 40, 13.481*8, 9.375*8), sphere_radius=300, black_threshold=0, white_threshold=1)
swapped_volume = volume.transpose(0, 2, 1)  # Changes shape to (28, 1152, 1936)