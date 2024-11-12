import os
import numpy as np
import json
from datetime import datetime
from utils.preprocessing import synthetic_to_real
from augmentation_framework import generate_sample
from utils.util import calc_volume_size
from functools import partial
from utils.vis_util import visualize_volume, visualize_stl
import git
import napari


is_data_real = False

cache_dir: str = os.path.join("/home/medcvr/nirmal/", 'cache')
        
remove_bright_voxels: bool = False and not is_data_real
signal_loss_depthwise: bool = True and not is_data_real
gaussian_noise: bool = False and not is_data_real
speckle_noise: bool = False and not is_data_real
rescale_to_oct: bool = False and not is_data_real


##### GENERATE SAMPLE #####

# input_dir = "/home/medcvr/nirmal/STLs Raw/"
# output_dir = "/home/medcvr/nirmal/STLs Raw/"
# num_generations_per_sample = 1  # how many random samples to generate per single STL mesh file.
# target_size = calc_volume_size(1936)  # generated volume size
# date_time: str = datetime.now().strftime("%d-%m-%Y_%H:%M:%S")
# commit_hash: str = git.Repo(search_parent_directories=True).head.object.hexsha

# generate_sample_partial = partial(generate_sample, target_size=target_size, input_dir=input_dir,
#                                     output_dir=output_dir, date_time=date_time, commit_hash=commit_hash)

# generate_sample_partial(os.path.join(input_dir, "w30_f50.STL"), 0)


##### PREPROCESSING #####
volume = np.load("/home/medcvr/nirmal/STLs Raw/0.npy")
print("Synthetic data loaded, shape:", volume.shape)
print("Max and min values:", volume.max(), volume.min())

volume_path = "0.npy"

metadata_path = "/home/medcvr/nirmal/STLs Raw/0.json"

with open(metadata_path, "r") as f:
    keypoints = np.array(json.load(f)["keypoints"])
    
# Visualize voxel volume
volume = np.repeat(volume, 8, axis=0) # this is mainly for scaling the 28 slices up so its easier to visualize
volume = volume[::, ::8, ::8]
keypoints[:, 0] *= 8
keypoints[:, 1] /= 8
keypoints[:, 2] /= 8

# If the data is synthetic, apply the following preprocessing to make it more realistic
volume = synthetic_to_real(
    volume, remove_bright_voxels, signal_loss_depthwise, gaussian_noise, speckle_noise,
    rescale_to_oct, cache_path=os.path.join(cache_dir, volume_path) if cache_dir else None
)
print("Processed synthetic data, shape:", volume.shape)
print("Max and min values:", volume.max(), volume.min())

#visualize_volume(volume, keypoints=keypoints, point_3d_mode="point")

viewer = napari.Viewer()
layer = viewer.add_image(volume, name='Image', scale=(1,1,1), rgb=False)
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