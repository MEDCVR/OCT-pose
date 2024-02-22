import SimpleITK as sitk
import numpy as np
from scipy.ndimage import binary_dilation
from utils.preprocessing import adjust_black_white_levels, signal_loss_depthwise
from utils.pt_to_OCT import resize_and_save_ply_as_npy
from utils.visualize_synthetic_OCT import visualize_volume
import os


###############################################################################
# Convert the /PointCloud/ directory of .ply to /Synthetic_OCT of .npy files
###############################################################################

# Loop through files in the directory
directory_path = "./PointClouds/"

max_shape = (157, 277, 165)  # Obtained from our real OCT volumes
for root, dirs, files in os.walk(directory_path):
    for filename in files:
        ply_file_path = os.path.join(root, filename)

        # Resize and save the .ply file as .npy in corresponding folder
        # PointClouds/Bot1/set9_1_100.ply -> Synthetic_OCT/Bot1/set9_1_100.npy
        resize_and_save_ply_as_npy(ply_file_path, max_shape, from_stl=True)

        np_file_path = ply_file_path.replace('.ply', '.npy').replace("PointClouds", "Synthetic_OCT")
        #print("Visualizing converted point cloud")
        #visualize_volume(np_file_path, True)
