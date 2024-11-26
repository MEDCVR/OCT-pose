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
from utils.util import ensure_keypoints_within_OCT_vol

# Ensure logs are JSON-serializable
def make_json_serializable(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, (np.float32, np.float64)):
        return float(obj)  # Convert NumPy float to Python float
    elif isinstance(obj, (np.int32, np.int64)):
        return int(obj)  # Convert NumPy int to Python int
    elif isinstance(obj, dict):
        return {k: make_json_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [make_json_serializable(x) for x in obj]
    else:
        return obj

            
surface_only: bool = True 
remove_bright_voxels: bool = True 
occlusion: bool = True
signal_loss_depthwise: bool = True
add_mirror_artifact: bool = True
mirror_portion = None

gaussian_noise: bool = True
oct_noise: bool = True

##### GENERATE SAMPLE #####
directory = "/home/medcvr/nirmal/synthetic_data/" #"E:\\Github\\pose\\CAD\\STLs Raw\\" #/home/medcvr/nirmal/STLs Raw/
# #
# input_dir = directory #/home/medcvr/nirmal/STLs Raw/
# output_dir = directory #/home/medcvr/nirmal/STLs Raw/
# num_generations_per_sample = 1  # how many random samples to generate per single STL mesh file.
# target_size = calc_volume_size(242)  # generated volume size
# date_time: str = datetime.now().strftime("%d-%m-%Y_%H:%M:%S")
# commit_hash: str = git.Repo(search_parent_directories=True).head.object.hexsha

# generate_sample_partial = partial(generate_sample, target_size=target_size, input_dir=input_dir,
#                                     output_dir=output_dir, date_time=date_time, commit_hash=commit_hash)

# generate_sample_partial(os.path.join(input_dir, "w30_f50.STL"), 0)


##### PREPROCESSING #####
file_num = "2"
volume = np.load(directory+file_num+".npy")
print("Synthetic data loaded, shape:", volume.shape)
print("Max and min values:", volume.max(), volume.min())

metadata_path = directory+file_num+".json"

with open(metadata_path, "r") as f:
    metadata = json.load(f)  # Load the JSON data into a dictionary

keypoints = np.array(metadata["keypoints"])
volume_size = np.array(metadata["volume_size"])
#keypoints = keypoints / volume_size * np.array(volume.shape)

# If the data is synthetic, apply the following preprocessing to make it more realistic
# volume, keypoints, logs = synthetic_to_real(
#     volume, keypoints, remove_bright_voxels,
#     signal_loss_depthwise, gaussian_noise, oct_noise, surface_only,
#     add_mirror_artifact, mirror_portion, occlusion
# )

# keypoints = ensure_keypoints_within_OCT_vol(keypoints, volume.shape, stepsize=1)

# Update metadata
# metadata["keypoints"] = keypoints.tolist()
# metadata["logs"] =  make_json_serializable(logs)
# print("Updated metadata:", metadata)
# # Save updated metadata
# with open(metadata_path, "w") as f:
#     json.dump(metadata, f, indent=4)

print("Processed synthetic data, shape:", volume.shape)
print("Max and min values:", volume.max(), volume.min())

#visualize_volume(volume, keypoints=keypoints, point_3d_mode="point")

swapped_volume = volume.transpose(0, 2, 1)  # Changes shape to (28, 1152, 1936)
swapped_keypoints = keypoints[:, [0, 2, 1]]
visualize_in_napari(swapped_volume, keypoints=swapped_keypoints, scale_factors=(15.876 * 40, 9.375*8, 13.481*8), sphere_radius=300, black_threshold=0, white_threshold=255)
